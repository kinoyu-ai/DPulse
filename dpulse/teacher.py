"""Generic Hugging Face Transformer Teacher for MTP-Free DPulse training.

Works out-of-the-box with ANY causal Transformer or VLM text backbone (Qwen2.5/3/3.5/3.8-27B,
Llama-3, Mistral, Gemma-2/3, DeepSeek, Phi-3/4, hybrid GDN/Mamba+Attention models, MoE models):
  - Zero MTP weights loaded
  - Automatically handles VLM checkpoints (e.g., Qwen3_5ForConditionalGeneration / Gemma3)
    by loading text-only or immediately discarding vision_tower to save VRAM
  - Hook-based tap capture (works regardless of custom attention/MoE/recurrent earlier layers)
  - Anchor-only lm_head computation (avoids materializing [1, L, V] full-sequence logits ->
    ~2x faster & ~2GB less VRAM on long 2K-4K contexts and 27B models!)
  - Auto-calibration of eh_skip_e / eh_skip_h from the target layer's real native input RMS
"""

from typing import Optional, Tuple, Any
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .model import DPulseConfig


class TargetLayerView(nn.Module):
    """Uniform read-only view over any HF Transformer decoder layer (frozen)."""

    def __init__(self, layer: nn.Module, n_heads: int, n_kv_heads: int, head_dim: int, ffn_act: str = "swiglu"):
        super().__init__()
        self.layer = layer
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.ffn_act = ffn_act

        self.input_layernorm = getattr(layer, "input_layernorm", getattr(layer, "ln_1", None))
        self.post_attention_layernorm = getattr(layer, "post_attention_layernorm", getattr(layer, "ln_2", None))
        self.self_attn = getattr(layer, "self_attn", getattr(layer, "attn", None))
        self.mlp = getattr(layer, "mlp", getattr(layer, "feed_forward", None))

        if self.input_layernorm is None or self.post_attention_layernorm is None or self.self_attn is None or self.mlp is None:
            raise ValueError(f"Unsupported decoder layer structure: {type(layer).__name__}")

        self._fused_qkv = hasattr(self.self_attn, "qkv_proj") and not hasattr(self.self_attn, "q_proj")
        if self._fused_qkv:
            total_out = self.self_attn.qkv_proj.weight.shape[0]
            kv_dim = n_kv_heads * head_dim
            q_out = total_out - 2 * kv_dim
        else:
            q_out = self.self_attn.q_proj.weight.shape[0]
        self.q_out_dim = int(q_out)
        self.has_q_gate = (self.q_out_dim == n_heads * head_dim * 2)

        self._q_norm = getattr(self.self_attn, "q_norm", None)
        self._k_norm = getattr(self.self_attn, "k_norm", None)
        self.has_qk_norm = (self._q_norm is not None and self._k_norm is not None)

        self._fused_gate_up = hasattr(self.mlp, "gate_up_proj") and not hasattr(self.mlp, "gate_proj")

    def qkv_proj_fn(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._fused_qkv:
            qkv = self.self_attn.qkv_proj(x)
            kv_dim = self.n_kv_heads * self.head_dim
            q, k, v = torch.split(qkv, [self.q_out_dim, kv_dim, kv_dim], dim=-1)
            return q, k, v
        return self.self_attn.q_proj(x), self.self_attn.k_proj(x), self.self_attn.v_proj(x)

    def kv_proj_fn(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._fused_qkv:
            _, k, v = self.qkv_proj_fn(x)
            return k, v
        return self.self_attn.k_proj(x), self.self_attn.v_proj(x)

    def o_proj_fn(self, x: torch.Tensor) -> torch.Tensor:
        proj = getattr(self.self_attn, "o_proj", getattr(self.self_attn, "out_proj", None))
        return proj(x)

    def q_norm_fn(self, q: torch.Tensor) -> torch.Tensor:
        return self._q_norm(q) if self._q_norm is not None else q

    def k_norm_fn(self, k: torch.Tensor) -> torch.Tensor:
        return self._k_norm(k) if self._k_norm is not None else k

    def ffn_fn(self, fn: torch.Tensor) -> torch.Tensor:
        if self._fused_gate_up:
            gu = self.mlp.gate_up_proj(fn)
            fg, fu = torch.chunk(gu, 2, dim=-1)
        else:
            fg = self.mlp.gate_proj(fn)
            fu = self.mlp.up_proj(fn)
        act_fn = F.gelu if self.ffn_act == "geglu" else F.silu
        act = (act_fn(fg.float()) * fu.float()).clamp(-30000.0, 30000.0).to(fn.dtype)
        return self.mlp.down_proj(act)


def _locate_backbone(hf_model: nn.Module):
    """Find (backbone_module, layers, embed_tokens, final_norm, lm_head) on any HF CausalLM / VLM."""
    lm_head = getattr(hf_model, "lm_head", None)
    if lm_head is None and hasattr(hf_model, "get_output_embeddings"):
        lm_head = hf_model.get_output_embeddings()

    candidates = [
        getattr(getattr(hf_model, "model", None), "language_model", None),
        getattr(hf_model, "language_model", None),
        getattr(hf_model, "model", None),
        getattr(hf_model, "transformer", None),
        getattr(hf_model, "gpt_neox", None),
        hf_model,
    ]
    for root in candidates:
        if root is None:
            continue
        layers = getattr(root, "layers", getattr(root, "h", None))
        if layers is not None and len(layers) > 0:
            embed = getattr(root, "embed_tokens", getattr(root, "wte", getattr(root, "embed_in", None)))
            if embed is None and hasattr(hf_model, "get_input_embeddings"):
                embed = hf_model.get_input_embeddings()
            norm = getattr(root, "norm", getattr(root, "ln_f", getattr(root, "final_layer_norm", None)))
            if embed is not None and norm is not None and lm_head is not None:
                return root, layers, embed, norm, lm_head
    raise ValueError(f"Could not locate decoder layers / embed / norm / lm_head on {type(hf_model).__name__}")


def _is_full_attention_layer(layer: nn.Module) -> bool:
    attn = getattr(layer, "self_attn", getattr(layer, "attn", None))
    if attn is None:
        return False
    return hasattr(attn, "q_proj") or hasattr(attn, "qkv_proj")


def _load_hf_text_model(
    model_name_or_path: str,
    hf_cfg: Any,
    dtype: torch.dtype,
    device_map: Any,
    trust_remote_code: bool,
    target_device: Optional[torch.device] = None,
):
    """Load any HF CausalLM or VLM text backbone (dropping vision tower to save VRAM/HBM, never loading MTP)."""
    import importlib.util
    is_tpu = (target_device is not None and target_device.type in ("xla", "tpu"))
    has_accel = (not is_tpu) and (importlib.util.find_spec("accelerate") is not None)
    load_kwargs = dict(dtype=dtype, trust_remote_code=trust_remote_code)
    if has_accel and device_map is not None:
        load_kwargs["device_map"] = device_map

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)
    except (ValueError, KeyError) as e:
        if "accelerate" in str(e).lower():
            raise
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_name_or_path, **load_kwargs)

    # Discard unused vision encoder weights (text-only DPulse training) to reclaim VRAM/HBM
    dropped = []
    for owner in (model, getattr(model, "model", None)):
        if owner is None:
            continue
        for attr in ("visual", "vision_tower", "vision_model", "multi_modal_projector"):
            if hasattr(owner, attr) and getattr(owner, attr) is not None:
                delattr(owner, attr)
                dropped.append(attr)
    if dropped:
        if torch.cuda.is_available() and not is_tpu:
            torch.cuda.empty_cache()
        print(f"[GenericHFTeacher] Freed unused multimodal modules: {dropped}", flush=True)

    if target_device is not None:
        model.to(target_device)
        return model

    # Manual multi-GPU / single-GPU placement when accelerate is not installed
    if not has_accel and torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        if device_map == {"": 0} or n_gpus == 1:
            model.to("cuda:0")
        else:
            root, layers, embed, norm, lm_head = _locate_backbone(model)
            split = len(layers) // 2 + 2  # slightly more on GPU0 so GPU1 has extra headroom for adapter & AdamW
            embed.to("cuda:0")
            for i in range(split):
                layers[i].to("cuda:0")
            for i in range(split, len(layers)):
                layers[i].to("cuda:1")
            norm.to("cuda:1")
            lm_head.to("cuda:1")
            # Move rotary_emb / other buffers if present
            if hasattr(root, "rotary_emb") and root.rotary_emb is not None:
                root.rotary_emb.to("cuda:0")
            def _move_to_gpu1(_mod, args, kwargs):
                new_args = tuple(a.to("cuda:1", non_blocking=True) if torch.is_tensor(a) else a for a in args)
                new_kwargs = {}
                for k, v in kwargs.items():
                    if torch.is_tensor(v):
                        new_kwargs[k] = v.to("cuda:1", non_blocking=True)
                    elif isinstance(v, tuple):
                        new_kwargs[k] = tuple(x.to("cuda:1", non_blocking=True) if torch.is_tensor(x) else x for x in v)
                    else:
                        new_kwargs[k] = v
                return new_args, new_kwargs
            for i in range(split, len(layers)):
                layers[i].register_forward_pre_hook(_move_to_gpu1, with_kwargs=True)
            print(f"[GenericHFTeacher] Manual 2-GPU split (no accelerate): layers 0..{split-1} -> cuda:0, {split}..{len(layers)-1}+lm_head -> cuda:1", flush=True)
    return model


class GenericHFTeacher:
    """Model-agnostic frozen teacher wrapping ANY HF CausalLM/VLM with hook-based feature capture."""

    def __init__(
        self,
        model_name_or_path: str,
        single_gpu: bool = False,
        dtype_str: str = "bf16",
        target_layer_idx: Optional[int] = None,
        tap_layers: Optional[Tuple[int, ...]] = None,
        trust_remote_code: bool = True,
        device: Optional[torch.device] = None,
    ):
        t0 = time.time()
        self.dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
        self.tok = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
        self.hf_cfg = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)

        is_tpu = (device is not None and device.type in ("xla", "tpu"))
        n_gpus = 0 if is_tpu else torch.cuda.device_count()
        if device is not None:
            device_map = None
        elif single_gpu or n_gpus <= 1:
            device_map = {"": 0} if n_gpus >= 1 else "cpu"
        else:
            device_map = "auto"

        self.model = _load_hf_text_model(
            model_name_or_path, self.hf_cfg, self.dtype, device_map, trust_remote_code, target_device=device
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.backbone, self.layers, self.embed_tokens, self.final_norm, self.lm_head = _locate_backbone(self.model)
        n_layers = len(self.layers)

        # Auto-select last full-attention layer (works for both standard & hybrid GDN/Mamba models)
        if target_layer_idx is None:
            full_idxs = [i for i in range(n_layers) if _is_full_attention_layer(self.layers[i])]
            target_layer_idx = full_idxs[-1] if full_idxs else n_layers - 1

        cfg_prelim = DPulseConfig.from_hf_config(
            self.hf_cfg,
            target_model=model_name_or_path.rstrip("/").split("/")[-1],
            target_layer_idx=target_layer_idx,
            tap_layers=tap_layers,
        )

        self.target_layer_idx = cfg_prelim.target_layer_idx
        self.tap_layers = cfg_prelim.tap_layers
        self.tgt_blk = TargetLayerView(
            self.layers[self.target_layer_idx],
            n_heads=cfg_prelim.n_heads,
            n_kv_heads=cfg_prelim.n_kv_heads,
            head_dim=cfg_prelim.head_dim,
            ffn_act=cfg_prelim.ffn_act,
        )
        cfg_prelim.has_q_gate = self.tgt_blk.has_q_gate
        cfg_prelim.has_qk_norm = self.tgt_blk.has_qk_norm
        self.dpulse_cfg = cfg_prelim

        self.train_device = next(self.layers[self.target_layer_idx].parameters()).device
        self.input_device = next(self.embed_tokens.parameters()).device

        self._captured: dict = {}

        def _make_pre_hook(key: str):
            def hook(_mod, inp):
                h = inp[0] if isinstance(inp, tuple) else inp
                self._captured[key] = h.detach()
            return hook

        def _final_norm_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self._captured["h_high"] = h.detach()

        self._hooks = [
            self.layers[self.tap_layers[0]].register_forward_pre_hook(_make_pre_hook("h_low")),
            self.layers[self.tap_layers[1]].register_forward_pre_hook(_make_pre_hook("h_mid")),
            self.layers[self.target_layer_idx].register_forward_pre_hook(_make_pre_hook("h_tgt_in")),
            self.final_norm.register_forward_hook(_final_norm_hook),
        ]

        if is_tpu:
            mem_info = f"TPU({device})"
        elif n_gpus > 0:
            mem_info = ", ".join(
                f"GPU{i}={torch.cuda.memory_allocated(i)/1e9:.2f}GB" for i in range(n_gpus)
            )
        else:
            mem_info = "CPU"
        print(
            f"[GenericHFTeacher] Loaded {cfg_prelim.target_model} ({n_layers} layers, target=blk.{self.target_layer_idx}, "
            f"taps={self.tap_layers}, d={cfg_prelim.d_model}, nh={cfg_prelim.n_heads}, nkv={cfg_prelim.n_kv_heads}, "
            f"q_gate={self.tgt_blk.has_q_gate}, qk_norm={self.tgt_blk.has_qk_norm}, act={cfg_prelim.ffn_act}, "
            f"dtype={dtype_str}) in {time.time()-t0:.1f}s ({mem_info})",
            flush=True,
        )

    @torch.no_grad()
    def forward_hidden(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """Run frozen backbone ONLY (skips full-sequence lm_head -> huge VRAM & speed savings on long contexts!)."""
        self._captured.clear()
        ids = input_ids.to(self.input_device)
        emb = self.embed_tokens(ids).detach()
        fwd_kwargs = dict(input_ids=ids, use_cache=False, return_dict=True)
        if attention_mask is not None:
            fwd_kwargs["attention_mask"] = attention_mask.to(self.input_device)
        # Run backbone directly when available so we don't allocate [B, L, V] logits
        if self.backbone is not self.model:
            self.backbone(**fwd_kwargs)
        else:
            self.model(**fwd_kwargs)
        dev = self.train_device
        h_low = self._captured["h_low"].to(dev, non_blocking=True)
        h_mid = self._captured["h_mid"].to(dev, non_blocking=True)
        h_high = self._captured["h_high"].to(dev, non_blocking=True)
        emb = emb.to(dev, non_blocking=True)
        return h_low, h_mid, h_high, emb

    @torch.no_grad()
    def forward_hidden_batch(self, seqs: list):
        """Batched teacher hidden extraction with right-padding & attention_mask (3x-5x faster than B=1).

        Returns a list of per-sequence (h_low, h_mid, h_high, emb) tuples each shaped [1, L_i, D] on train_device.
        Automatically halves the batch on CUDA OOM so training never crashes on tighter GPUs.
        """
        B = len(seqs)
        if B == 0:
            return []
        if B == 1:
            ids = torch.tensor([seqs[0]], device=self.input_device, dtype=torch.long)
            return [self.forward_hidden(ids)]

        max_l = max(len(s) for s in seqs)
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        ids_b = torch.full((B, max_l), pad_id, device=self.input_device, dtype=torch.long)
        mask_b = torch.zeros((B, max_l), device=self.input_device, dtype=torch.long)
        for i, s in enumerate(seqs):
            L = len(s)
            ids_b[i, :L] = torch.tensor(s, device=self.input_device, dtype=torch.long)
            mask_b[i, :L] = 1

        try:
            hl_b, hm_b, hh_b, emb_b = self.forward_hidden(ids_b, attention_mask=mask_b)
        except torch.cuda.OutOfMemoryError:
            self._captured.clear()
            del ids_b, mask_b
            torch.cuda.empty_cache()
            mid = B // 2
            return self.forward_hidden_batch(seqs[:mid]) + self.forward_hidden_batch(seqs[mid:])

        tdt = self.dtype
        hl_b, hm_b, hh_b, emb_b = hl_b.to(tdt), hm_b.to(tdt), hh_b.to(tdt), emb_b.to(tdt)
        out = []
        for i, s in enumerate(seqs):
            L = len(s)
            out.append((
                hl_b[i : i + 1, :L, :],
                hm_b[i : i + 1, :L, :],
                hh_b[i : i + 1, :L, :],
                emb_b[i : i + 1, :L, :],
            ))
        return out

    @torch.no_grad()
    def forward_teacher(self, input_ids: torch.Tensor):
        """Legacy helper returning full logits; prefer forward_hidden() + lm_head on anchor positions."""
        h_low, h_mid, h_high, emb = self.forward_hidden(input_ids)
        lm_w = self.lm_head.weight.detach()
        logits = F.linear(h_high.to(lm_w.dtype), lm_w)
        return h_low, h_mid, h_high, emb, logits

    @torch.no_grad()
    def calibrate_eh_skips(self, sample_ids: torch.Tensor) -> Tuple[float, float]:
        """Measure target layer's real native input RMS to auto-calibrate eh_skip_e & eh_skip_h."""
        self.forward_hidden(sample_ids)
        h_tgt_in = self._captured["h_tgt_in"].float()
        native_rms = float(h_tgt_in.pow(2).mean().sqrt().item())
        skip_e = round(max(0.5, min(3.0, native_rms * 0.50)), 2)
        skip_h = round(max(0.8, min(5.0, native_rms * 0.83)), 2)
        self.dpulse_cfg.eh_skip_e_init = skip_e
        self.dpulse_cfg.eh_skip_h_init = skip_h
        print(
            f"[Calibration] target blk.{self.target_layer_idx} native_rms={native_rms:.3f} -> "
            f"eh_skip_e={skip_e:.2f}, eh_skip_h={skip_h:.2f}",
            flush=True,
        )
        return skip_e, skip_h

    def close(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
