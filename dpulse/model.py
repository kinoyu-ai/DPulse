"""DPulse: Model-Agnostic, MTP-Free Hierarchical Autoregressive Speculative Draft Adapter (v3.5+).

Inspired by hierarchical autoregressive language modeling (PHOTON, arXiv:2512.20687):
Reuses ONLY the original base model's own layers (NO MTP / NextN layer required!) and works
across any causal Transformer architecture (Qwen3/3.5, Llama-3, Mistral, Gemma-2/3, DeepSeek, Phi, etc.):
  1. Multi-Scale Target Feature Fusion over two intermediate backbone tap layers + final hidden state
  2. Nonlinear Gated EH Fusion (Linear + F32 Residual Skips + SwiGLU refinement)
  3. Low-Rate Context Chunker (C_enc=4) + Compact Coarse Context Encoder (F16 KV: 0.125 KB/tok)
     + Context Converter expanding coarse latent state -> R=4 prefix vectors
  4. Bounded Top-Down Recursive Latent Decoder (RecGen) reusing the ORIGINAL model's
     final full-attention layer augmented with Attention LoRA and a Parallel SwiGLU FFN Adapter
     over a fixed W=64 local window
  5. Single batched lm_head projection (shared frozen target output_norm + lm_head)
"""

from dataclasses import dataclass, asdict, fields
from typing import Optional, Tuple, List, Dict, Any
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DPulseConfig:
    target_model: str = "Qwen3.5-9B"
    target_layer_idx: int = 31
    tap_layers: Tuple[int, ...] = (8, 20)  # layer_inp indices (e.g. post blk.7, post blk.19)
    d_model: int = 4096
    d_fuse: int = 512
    eh_ff_dim: int = 1024                  # nonlinear SwiGLU refinement on EH fusion
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 256
    ff_dim: int = 12288
    n_rot: int = 64
    target_rope_theta: float = 10000000.0
    # Target layer architectural traits (auto-detected by GenericHFTeacher / from_hf_config)
    has_q_gate: bool = True                # True for Qwen3.5 gated Q; False for Llama/Qwen3/Mistral/Gemma
    has_qk_norm: bool = True               # True for Qwen3/3.5, Gemma-3; False for Llama-3, Mistral
    ffn_act: str = "swiglu"                # "swiglu" (Qwen/Llama/Mistral/DeepSeek) or "geglu" (Gemma-2/3)
    eh_skip_e_init: float = 1.5            # Auto-calibrated to match target_layer native input RMS
    eh_skip_h_init: float = 2.5
    # Hierarchical coarse encoder (compact, 0.125 KB/tok in F16 = 32x smaller than MTP KV)
    d_coarse: int = 512
    coarse_heads: int = 8
    coarse_kv_heads: int = 2
    coarse_head_dim: int = 64
    coarse_ff_dim: int = 1024
    n_coarse_layers: int = 1
    chunk_size_enc: int = 4
    prefix_len: int = 4
    local_win: int = 64
    coarse_rope_theta: float = 10000.0
    coarse_attn_bias_init: float = -4.0    # Use -1.0 for new long-context training (20x stronger coarse gradients!)
    # Recursive latent decoder adapter over frozen original target layer
    max_draft_k: int = 4
    latent_ff_dim: int = 1536
    lora_r_lat: int = 192                  # Attention LoRA rank (Q, K, V, O)
    lora_alpha: float = 96.0
    ffn_adapt_dim: int = 3072              # Parallel SwiGLU FFN Adapter on target layer
    rms_norm_eps: float = 1e-6

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["tap_layers"] = list(self.tap_layers)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DPulseConfig":
        valid = {f.name for f in fields(cls)}
        clean = {k: v for k, v in d.items() if k in valid}
        if "tap_layers" in clean and isinstance(clean["tap_layers"], list):
            clean["tap_layers"] = tuple(int(x) for x in clean["tap_layers"])
        return cls(**clean)

    @classmethod
    def from_hf_config(
        cls,
        hf_cfg: Any,
        target_model: str = "",
        target_layer_idx: Optional[int] = None,
        tap_layers: Optional[Tuple[int, ...]] = None,
        has_q_gate: Optional[bool] = None,
        has_qk_norm: Optional[bool] = None,
        **overrides: Any,
    ) -> "DPulseConfig":
        """Auto-build DPulseConfig from ANY Hugging Face PretrainedConfig (Llama, Qwen2/3/3.5, Mistral, Gemma, Phi, DeepSeek)."""
        tcfg = getattr(hf_cfg, "text_config", hf_cfg)
        n_layers = int(getattr(tcfg, "num_hidden_layers", getattr(tcfg, "n_layer", 32)))
        d_model = int(getattr(tcfg, "hidden_size", getattr(tcfg, "n_embd", 4096)))
        n_heads = int(getattr(tcfg, "num_attention_heads", getattr(tcfg, "n_head", 32)))
        n_kv_heads = int(getattr(tcfg, "num_key_value_heads", n_heads))
        head_dim = int(getattr(tcfg, "head_dim", d_model // n_heads))
        ff_dim = int(getattr(tcfg, "intermediate_size", d_model * 3))
        eps = float(getattr(tcfg, "rms_norm_eps", getattr(tcfg, "layer_norm_epsilon", 1e-6)))

        # RoPE theta & partial rotary dimension
        rope_params = getattr(tcfg, "rope_parameters", None) or {}
        if isinstance(rope_params, dict):
            rope_theta = float(rope_params.get("rope_theta", getattr(tcfg, "rope_theta", 1000000.0)))
            partial_rot = float(rope_params.get("partial_rotary_factor", getattr(tcfg, "partial_rotary_factor", 1.0)))
        else:
            rope_theta = float(getattr(tcfg, "rope_theta", 1000000.0))
            partial_rot = float(getattr(tcfg, "partial_rotary_factor", 1.0))
        n_rot = max(16, int(round(head_dim * partial_rot)))

        # Target layer (default: last full-attention layer)
        if target_layer_idx is None:
            layer_types = getattr(tcfg, "layer_types", None)
            if isinstance(layer_types, (list, tuple)) and len(layer_types) == n_layers:
                full_idxs = [i for i, lt in enumerate(layer_types) if "full" in str(lt).lower() or "attention" in str(lt).lower()]
                target_layer_idx = full_idxs[-1] if full_idxs else n_layers - 1
            else:
                target_layer_idx = n_layers - 1

        # Tap layers: two balanced intermediate layers (~25% and ~62.5% depth)
        if tap_layers is None:
            t0 = max(1, n_layers // 4)
            t1 = max(t0 + 1, min(target_layer_idx - 1, (5 * n_layers) // 8))
            tap_layers = (t0, t1)

        mtype = str(getattr(tcfg, "model_type", getattr(hf_cfg, "model_type", ""))).lower()
        if has_q_gate is None:
            has_q_gate = "qwen3_5" in mtype or "qwen3.5" in mtype
        if has_qk_norm is None:
            has_qk_norm = any(k in mtype for k in ("qwen3", "gemma3", "olmo2"))
        act_str = str(getattr(tcfg, "hidden_act", "silu")).lower()
        ffn_act = "geglu" if "gelu" in act_str else "swiglu"

        # Scale adapter dims sensibly with d_model while keeping Qwen3.5-9B (d=4096) exact defaults
        ffn_adapt_dim = max(1536, min(4096, int(round(d_model * 0.75 / 256) * 256)))
        eh_ff_dim = max(512, min(2048, int(round(d_model * 0.25 / 256) * 256)))
        latent_ff_dim = max(768, min(2048, int(round(d_model * 0.375 / 256) * 256)))
        lora_r = 192 if d_model >= 3072 else 128

        kwargs = dict(
            target_model=target_model or getattr(hf_cfg, "_name_or_path", mtype or "transformer"),
            target_layer_idx=int(target_layer_idx),
            tap_layers=tuple(int(x) for x in tap_layers),
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            ff_dim=ff_dim,
            n_rot=n_rot,
            target_rope_theta=rope_theta,
            has_q_gate=bool(has_q_gate),
            has_qk_norm=bool(has_qk_norm),
            ffn_act=ffn_act,
            eh_ff_dim=eh_ff_dim,
            latent_ff_dim=latent_ff_dim,
            lora_r_lat=lora_r,
            lora_alpha=float(lora_r) * 0.5,
            ffn_adapt_dim=ffn_adapt_dim,
            local_win=256,
            coarse_rope_theta=500000.0,
            coarse_attn_bias_init=-1.0,
            rms_norm_eps=eps,
        )
        kwargs.update(overrides)
        return cls(**kwargs)


_HAS_F_RMS_NORM = hasattr(F, "rms_norm")
_ROPE_INV_FREQ_CACHE: Dict[Tuple[int, float, str, int], torch.Tensor] = {}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        if _HAS_F_RMS_NORM and x.device.type not in ("xla", "tpu"):
            return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(orig)
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(orig)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    hd = x.shape[-1]
    return torch.cat((-x[..., hd // 2 :], x[..., : hd // 2]), dim=-1)


def _get_inv_freq(n_rot: int, theta: float, device: torch.device) -> torch.Tensor:
    key = (n_rot, float(theta), device.type, device.index if device.index is not None else -1)
    inv_freq = _ROPE_INV_FREQ_CACHE.get(key)
    if inv_freq is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, n_rot, 2, device=device, dtype=torch.float32) / n_rot))
        _ROPE_INV_FREQ_CACHE[key] = inv_freq
    return inv_freq


def apply_partial_rope_neox(x: torch.Tensor, pos: torch.Tensor, n_rot: int, theta: float) -> torch.Tensor:
    x_rot = x[..., :n_rot]
    x_pass = x[..., n_rot:]
    inv_freq = _get_inv_freq(n_rot, theta, x.device)
    p = pos.to(device=x.device, dtype=torch.float32)
    if p.ndim == 1:
        freqs = torch.outer(p, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)[None, None, :, :]
    else:
        freqs = p.unsqueeze(-1) * inv_freq[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)[:, None, :, :]
    cos = emb.cos().to(x.dtype)
    sin = emb.sin().to(x.dtype)
    out_rot = (x_rot * cos) + (rotate_half(x_rot) * sin)
    return torch.cat((out_rot, x_pass), dim=-1) if n_rot < x.shape[-1] else out_rot


class CoarseBlock(nn.Module):
    def __init__(self, cfg: DPulseConfig):
        super().__init__()
        d = cfg.d_coarse
        self.nh = cfg.coarse_heads
        self.nkv = cfg.coarse_kv_heads
        self.hd = cfg.coarse_head_dim
        self.n_rep = self.nh // self.nkv
        self.theta = cfg.coarse_rope_theta

        self.attn_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.wq = nn.Linear(d, self.nh * self.hd, bias=False)
        self.wk = nn.Linear(d, self.nkv * self.hd, bias=False)
        self.wv = nn.Linear(d, self.nkv * self.hd, bias=False)
        self.wo = nn.Linear(self.nh * self.hd, d, bias=False)
        self.q_norm = RMSNorm(self.hd, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.hd, cfg.rms_norm_eps)

        self.ffn_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.w_gate = nn.Linear(d, cfg.coarse_ff_dim, bias=False)
        self.w_up = nn.Linear(d, cfg.coarse_ff_dim, bias=False)
        self.w_down = nn.Linear(cfg.coarse_ff_dim, d, bias=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        B, L, _ = x.shape
        h = self.attn_norm(x)
        q = self.q_norm(self.wq(h).view(B, L, self.nh, self.hd)).transpose(1, 2)
        k = self.k_norm(self.wk(h).view(B, L, self.nkv, self.hd)).transpose(1, 2)
        v = self.wv(h).view(B, L, self.nkv, self.hd).transpose(1, 2)
        q = apply_partial_rope_neox(q, pos, self.hd, self.theta)
        k = apply_partial_rope_neox(k, pos, self.hd, self.theta)
        if self.n_rep > 1:
            k = k[:, :, None, :, :].expand(B, self.nkv, self.n_rep, L, self.hd).reshape(B, self.nh, L, self.hd)
            v = v[:, :, None, :, :].expand(B, self.nkv, self.n_rep, L, self.hd).reshape(B, self.nh, L, self.hd)
        if q.device.type in ("xla", "tpu"):
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.hd))
            if mask is True:
                cmask = torch.triu(torch.full((1, 1, L, L), float("-inf"), device=q.device, dtype=torch.float32), diagonal=1)
                scores = scores + cmask
            elif isinstance(mask, torch.Tensor):
                scores = scores + mask.float()
            attn = torch.matmul(F.softmax(scores, dim=-1).to(v.dtype), v)
        elif mask is None:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        elif isinstance(mask, bool):
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=mask)
        else:
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype), is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(B, L, self.nh * self.hd)
        x = x + self.wo(attn)
        fn = self.ffn_norm(x)
        act = (F.silu(self.w_gate(fn).float()) * self.w_up(fn).float()).to(x.dtype)
        x = x + self.w_down(act)
        return x


class LoRALinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, r: int, alpha: float):
        super().__init__()
        self.scale = alpha / r
        self.down = nn.Linear(in_dim, r, bias=False)
        self.up = nn.Linear(r, out_dim, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x)) * self.scale


def _tgt_qkv(tgt_blk, x: torch.Tensor):
    """Unified Q/K/V projection supporting both TargetLayerView and standard HF decoder layers."""
    if hasattr(tgt_blk, "qkv_proj_fn"):
        return tgt_blk.qkv_proj_fn(x)
    attn = tgt_blk.self_attn
    return attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)


def _tgt_kv(tgt_blk, x: torch.Tensor):
    if hasattr(tgt_blk, "kv_proj_fn"):
        return tgt_blk.kv_proj_fn(x)
    attn = tgt_blk.self_attn
    return attn.k_proj(x), attn.v_proj(x)


def _tgt_o(tgt_blk, x: torch.Tensor):
    if hasattr(tgt_blk, "o_proj_fn"):
        return tgt_blk.o_proj_fn(x)
    return tgt_blk.self_attn.o_proj(x)


def _tgt_q_norm(tgt_blk, q: torch.Tensor, enabled: bool):
    if not enabled:
        return q
    if hasattr(tgt_blk, "q_norm_fn"):
        return tgt_blk.q_norm_fn(q)
    qn = getattr(tgt_blk.self_attn, "q_norm", None)
    return qn(q) if qn is not None else q


def _tgt_k_norm(tgt_blk, k: torch.Tensor, enabled: bool):
    if not enabled:
        return k
    if hasattr(tgt_blk, "k_norm_fn"):
        return tgt_blk.k_norm_fn(k)
    kn = getattr(tgt_blk.self_attn, "k_norm", None)
    return kn(k) if kn is not None else k


def _tgt_ffn(tgt_blk, fn: torch.Tensor, ffn_act: str) -> torch.Tensor:
    if hasattr(tgt_blk, "ffn_fn"):
        return tgt_blk.ffn_fn(fn)
    mlp = tgt_blk.mlp
    fg = mlp.gate_proj(fn).float()
    fu = mlp.up_proj(fn).float()
    act_fn = F.gelu if ffn_act == "geglu" else F.silu
    act = (act_fn(fg) * fu).clamp(-30000.0, 30000.0).to(fn.dtype)
    return mlp.down_proj(act)


class DPulseAdapter(nn.Module):
    """Model-Agnostic, MTP-Free DPulse Adapter (v3.5+) reusing the original model's frozen target layer."""

    def __init__(self, cfg: DPulseConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        Dc = cfg.d_coarse
        Df = cfg.d_fuse
        assert len(cfg.tap_layers) == 2

        # 1. Multi-Scale Target Feature Fusion: [h_low, h_mid, h_high] -> f_t
        self.fh_norm_0 = RMSNorm(D, cfg.rms_norm_eps)
        self.fh_norm_1 = RMSNorm(D, cfg.rms_norm_eps)
        self.fh_norm_h = RMSNorm(D, cfg.rms_norm_eps)
        self.fh_norm_res = RMSNorm(D, cfg.rms_norm_eps)
        self.fh_w0 = nn.Linear(D, Df, bias=False)
        self.fh_w1 = nn.Linear(D, Df, bias=False)
        self.fh_wh = nn.Linear(D, Df, bias=False)
        self.fh_up = nn.Linear(Df, D, bias=False)
        nn.init.zeros_(self.fh_up.weight)

        # 2. Nonlinear Gated EH Fusion (MTP-free; residual skips calibrated to target layer native RMS)
        self.eh_enorm = RMSNorm(D, cfg.rms_norm_eps)
        self.eh_hnorm = RMSNorm(D, cfg.rms_norm_eps)
        self.eh_proj = nn.Linear(D * 2, D, bias=False)
        nn.init.normal_(self.eh_proj.weight, std=0.01)
        self.eh_skip_e = nn.Parameter(torch.full((D,), cfg.eh_skip_e_init))
        self.eh_skip_h = nn.Parameter(torch.full((D,), cfg.eh_skip_h_init))
        self.eh_ff_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.eh_ff_gate = nn.Linear(D, cfg.eh_ff_dim, bias=False)
        self.eh_ff_up = nn.Linear(D, cfg.eh_ff_dim, bias=False)
        self.eh_ff_down = nn.Linear(cfg.eh_ff_dim, D, bias=False)
        nn.init.zeros_(self.eh_ff_down.weight)

        # 3. Context Chunker & Low-Rate Coarse Context Encoder (1/4 rate)
        self.eh_down_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.eh_down = nn.Linear(D, Dc // 2, bias=False)
        self.chunker_proj = nn.Linear(cfg.chunk_size_enc * (Dc // 2), Dc, bias=False)
        self.chunker_norm = RMSNorm(Dc, cfg.rms_norm_eps)
        self.coarse_init = nn.Parameter(torch.zeros(Dc))

        self.coarse_layers = nn.ModuleList([CoarseBlock(cfg) for _ in range(cfg.n_coarse_layers)])

        # 4. Context Converter (R=4 prefix vectors)
        self.conv_in_norm = RMSNorm(Dc, cfg.rms_norm_eps)
        self.conv_proj = nn.Linear(Dc, cfg.prefix_len * D, bias=False)
        self.conv_out_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.coarse_attn_bias = nn.Parameter(torch.full((cfg.n_heads,), cfg.coarse_attn_bias_init))

        # 5. Recursive Latent Embedding Predictor (RecGen)
        self.lat_in_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.lat_gate = nn.Linear(D, cfg.latent_ff_dim, bias=False)
        self.lat_up = nn.Linear(D, cfg.latent_ff_dim, bias=False)
        self.lat_down = nn.Linear(cfg.latent_ff_dim, D, bias=False)
        nn.init.normal_(self.lat_down.weight, std=0.005)
        self.lat_slot_emb = nn.Parameter(torch.randn(cfg.max_draft_k, D) * 0.01)
        self.eh_slot_bias = nn.Parameter(torch.zeros(cfg.max_draft_k, D))

        # 6. Attention LoRA (Q, K, V, O) + Parallel SwiGLU FFN Adapter on frozen original target layer
        r, a = cfg.lora_r_lat, cfg.lora_alpha
        q_out_dim = cfg.n_heads * cfg.head_dim * (2 if cfg.has_q_gate else 1)
        self.lora_q = LoRALinear(D, q_out_dim, r, a)
        self.lora_k = LoRALinear(D, cfg.n_kv_heads * cfg.head_dim, r, a)
        self.lora_v = LoRALinear(D, cfg.n_kv_heads * cfg.head_dim, r, a)
        self.lora_o = LoRALinear(cfg.n_heads * cfg.head_dim, D, r, a)
        self.lora_slot_gate = nn.Parameter(torch.ones(cfg.max_draft_k))

        self.ffn_ad_gate = nn.Linear(D, cfg.ffn_adapt_dim, bias=False)
        self.ffn_ad_up = nn.Linear(D, cfg.ffn_adapt_dim, bias=False)
        self.ffn_ad_down = nn.Linear(cfg.ffn_adapt_dim, D, bias=False)
        nn.init.zeros_(self.ffn_ad_down.weight)

    def fuse_target_hidden(self, h_low: torch.Tensor, h_mid: torch.Tensor, h_high: torch.Tensor) -> torch.Tensor:
        z = (
            self.fh_w0(self.fh_norm_0(h_low))
            + self.fh_w1(self.fh_norm_1(h_mid))
            + self.fh_wh(self.fh_norm_h(h_high))
        )
        return self.fh_norm_res(h_high) + self.fh_up(F.silu(z.float()).to(h_high.dtype))

    def fuse_eh(self, e: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        en = self.eh_enorm(e)
        hn = self.eh_hnorm(h)
        out = self.eh_proj(torch.cat([en, hn], dim=-1))
        out = out + en * self.eh_skip_e.to(en.dtype) + hn * self.eh_skip_h.to(hn.dtype)
        fn = self.eh_ff_norm(out)
        act = (F.silu(self.eh_ff_gate(fn).float()) * self.eh_ff_up(fn).float()).clamp(-30000.0, 30000.0).to(out.dtype)
        return out + self.eh_ff_down(act)

    def encode_coarse_sequence(self, eh_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = eh_seq.shape
        Dc = self.cfg.d_coarse
        C_enc = self.cfg.chunk_size_enc
        M = T // C_enc
        x0 = self.coarse_init.view(1, 1, Dc).expand(B, 1, Dc).to(eh_seq.dtype)
        if M == 0:
            return x0
        comp = self.eh_down(self.eh_down_norm(eh_seq[:, : M * C_enc, :]))
        chunks = comp.reshape(B, M, C_enc * (Dc // 2))
        h = self.chunker_norm(self.chunker_proj(chunks))
        pos = torch.arange(M, device=eh_seq.device)
        for blk in self.coarse_layers:
            h = blk(h, pos, True)
        return torch.cat([x0, h], dim=1)

    def convert_coarse(self, x_coarse: torch.Tensor) -> torch.Tensor:
        orig = x_coarse.shape[:-1]
        h = self.conv_proj(self.conv_in_norm(x_coarse))
        return self.conv_out_norm(h.view(*orig, self.cfg.prefix_len, self.cfg.d_model))

    def predict_latent_emb(self, h_j: torch.Tensor, slot_idx: int) -> torch.Tensor:
        if h_j.device.type == "cuda":
            with torch.amp.autocast("cuda", enabled=False):
                x = self.lat_in_norm(h_j.float()) + self.lat_slot_emb[slot_idx].float()
                act = F.silu(F.linear(x, self.lat_gate.weight.float())) * F.linear(x, self.lat_up.weight.float())
                return F.linear(act, self.lat_down.weight.float()).to(h_j.dtype)
        x = self.lat_in_norm(h_j.float()) + self.lat_slot_emb[slot_idx].float()
        act = F.silu(F.linear(x, self.lat_gate.weight.float())) * F.linear(x, self.lat_up.weight.float())
        return F.linear(act, self.lat_down.weight.float()).to(h_j.dtype)

    def target_blk_kv_pre_rope(self, x: torch.Tensor, tgt_blk) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        cfg = self.cfg
        an = tgt_blk.input_layernorm(x)
        k_base, v_base = _tgt_kv(tgt_blk, an)
        k = (k_base + self.lora_k(an)).view(B, L, cfg.n_kv_heads, cfg.head_dim)
        v = (v_base + self.lora_v(an)).view(B, L, cfg.n_kv_heads, cfg.head_dim)
        k = _tgt_k_norm(tgt_blk, k, cfg.has_qk_norm).transpose(1, 2)
        v = v.transpose(1, 2)
        return k, v

    def target_blk_kv_project(self, x: torch.Tensor, pos: torch.Tensor, tgt_blk) -> Tuple[torch.Tensor, torch.Tensor]:
        k, v = self.target_blk_kv_pre_rope(x, tgt_blk)
        k = apply_partial_rope_neox(k, pos, self.cfg.n_rot, self.cfg.target_rope_theta)
        return k, v

    def target_blk_step_with_lora(self, x_q, pos_q, k_ctx, v_ctx, ctx_mask, slot_idx, tgt_blk, out_norm):
        B = x_q.shape[0]
        cfg = self.cfg
        g = self.lora_slot_gate[slot_idx].to(x_q.dtype)
        an = tgt_blk.input_layernorm(x_q)

        q_base, k_base, v_base = _tgt_qkv(tgt_blk, an)
        q_full = q_base + g * self.lora_q(an)
        k_cur  = k_base + g * self.lora_k(an)
        v_cur  = v_base + g * self.lora_v(an)

        if cfg.has_q_gate:
            q_full = q_full.view(B, 1, cfg.n_heads, cfg.head_dim * 2)
            q, gate = torch.chunk(q_full, 2, dim=-1)
            gate = gate.reshape(B, 1, cfg.n_heads * cfg.head_dim)
        else:
            q = q_full.view(B, 1, cfg.n_heads, cfg.head_dim)
            gate = None

        q = _tgt_q_norm(tgt_blk, q, cfg.has_qk_norm).transpose(1, 2)
        k_cur = _tgt_k_norm(tgt_blk, k_cur.view(B, 1, cfg.n_kv_heads, cfg.head_dim), cfg.has_qk_norm).transpose(1, 2)
        v_cur = v_cur.view(B, 1, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)

        q = apply_partial_rope_neox(q, pos_q, cfg.n_rot, cfg.target_rope_theta)
        k_cur = apply_partial_rope_neox(k_cur, pos_q, cfg.n_rot, cfg.target_rope_theta)

        k_all = torch.cat([k_ctx, k_cur], dim=2)
        v_all = torch.cat([v_ctx, v_cur], dim=2)
        Lall = k_all.shape[2]
        n_rep = cfg.n_heads // cfg.n_kv_heads
        if n_rep > 1:
            k_exp = k_all[:, :, None, :, :].expand(B, cfg.n_kv_heads, n_rep, Lall, cfg.head_dim).reshape(B, cfg.n_heads, Lall, cfg.head_dim)
            v_exp = v_all[:, :, None, :, :].expand(B, cfg.n_kv_heads, n_rep, Lall, cfg.head_dim).reshape(B, cfg.n_heads, Lall, cfg.head_dim)
        else:
            k_exp, v_exp = k_all, v_all

        scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * (1.0 / math.sqrt(cfg.head_dim))
        self_zero = torch.zeros((B, ctx_mask.shape[1], 1, 1), device=scores.device, dtype=torch.float32)
        scores = scores + torch.cat([ctx_mask.float(), self_zero], dim=-1)

        attn = torch.matmul(F.softmax(scores, dim=-1).to(v_exp.dtype), v_exp)
        attn = attn.transpose(1, 2).contiguous().view(B, 1, cfg.n_heads * cfg.head_dim)
        if gate is not None:
            attn = attn * torch.sigmoid(gate.float()).to(attn.dtype)

        h = x_q + (_tgt_o(tgt_blk, attn) + g * self.lora_o(attn))
        fn = tgt_blk.post_attention_layernorm(h)

        # Frozen original target-layer FFN + Parallel Trainable SwiGLU FFN Adapter
        fd_base = _tgt_ffn(tgt_blk, fn, cfg.ffn_act)
        ad_act = (F.silu(self.ffn_ad_gate(fn).float()) * self.ffn_ad_up(fn).float()).clamp(-30000.0, 30000.0).to(x_q.dtype)
        fd_ad = self.ffn_ad_down(ad_act)

        h = h + fd_base + fd_ad
        return out_norm(h).squeeze(1), k_cur, v_cur

    def forward_anchors(
        self,
        h_low: torch.Tensor,
        h_mid: torch.Tensor,
        h_high: torch.Tensor,
        emb_seq: torch.Tensor,
        anchors: List[int],
        k_draft: int,
        tgt_blk,
        out_norm,
    ):
        cfg = self.cfg
        R, W, C_enc = cfg.prefix_len, cfg.local_win, cfg.chunk_size_enc
        device, dtype = h_high.device, h_high.dtype
        Na = len(anchors)

        f_seq = self.fuse_target_hidden(h_low, h_mid, h_high)
        eh_seq = self.fuse_eh(emb_seq[:, 1:, :], f_seq[:, :-1, :])

        k_eh_all, v_eh_all = self.target_blk_kv_pre_rope(eh_seq, tgt_blk)

        x_coarse_all = self.encode_coarse_sequence(eh_seq)
        anc_t = torch.tensor(anchors, device=device, dtype=torch.long)  # [Na]
        n_hist = anc_t - 1                                              # [Na]
        g_idx = n_hist // C_enc                                         # [Na]

        # Single batched Context Converter call instead of Na sequential calls
        u_stack = self.convert_coarse(x_coarse_all[0, g_idx])           # [Na, R, D]
        pos_u = torch.arange(R, device=device, dtype=torch.long)
        k_u, v_u = self.target_blk_kv_project(u_stack, pos_u, tgt_blk)

        # Vectorized sliding-window KV gather + mask construction (bit-identical to per-anchor loop)
        w_cur = n_hist.clamp(max=W)                                     # [Na]
        w_start = n_hist - w_cur                                        # [Na] (>= 0)
        w_offsets = torch.arange(W, device=device, dtype=torch.long)    # [W]
        valid = w_offsets[None, :] < w_cur[:, None]                     # [Na, W]
        T_eh = k_eh_all.shape[2]
        gather_idx = (w_start[:, None] + w_offsets[None, :]).clamp(max=max(0, T_eh - 1))  # [Na, W]

        # k_eh_all / v_eh_all: [1, nkv, T_eh, hd] -> [Na, nkv, W, hd]
        k_win = k_eh_all[0, :, gather_idx, :].permute(1, 0, 2, 3)
        v_win = v_eh_all[0, :, gather_idx, :].permute(1, 0, 2, 3)
        valid_kv = valid[:, None, :, None]
        k_win = torch.where(valid_kv, k_win, torch.zeros((), device=device, dtype=k_win.dtype))
        v_win = torch.where(valid_kv, v_win, torch.zeros((), device=device, dtype=v_win.dtype))

        pos_win = torch.arange(R, R + W, device=device, dtype=torch.long)
        k_win = apply_partial_rope_neox(k_win, pos_win, cfg.n_rot, cfg.target_rope_theta)

        k_ctx = torch.cat([k_u, k_win], dim=2)
        v_ctx = torch.cat([v_u, v_win], dim=2)

        m_coarse = self.coarse_attn_bias.float().view(1, cfg.n_heads, 1, 1).expand(Na, cfg.n_heads, 1, R)
        m_win = torch.where(
            valid[:, None, None, :],
            torch.zeros((), device=device, dtype=torch.float32),
            torch.full((), float("-inf"), device=device, dtype=torch.float32),
        ).expand(Na, cfg.n_heads, 1, W)
        ctx_mask = torch.cat([m_coarse, m_win], dim=-1)

        base_q_pos = R + w_cur                                          # [Na]
        e_cur = emb_seq[0, anc_t, :]
        h_cur = f_seq[0, anc_t - 1, :]

        h_preds, e_hats = [], []
        for j in range(k_draft):
            if j > 0:
                e_cur = self.predict_latent_emb(h_cur, j)
                e_hats.append(e_cur)
            eh_j = self.fuse_eh(e_cur, h_cur) + self.eh_slot_bias[j].to(h_cur.dtype)
            h_next, k_s, v_s = self.target_blk_step_with_lora(
                eh_j.unsqueeze(1), (base_q_pos + j).unsqueeze(1), k_ctx, v_ctx, ctx_mask, j, tgt_blk, out_norm
            )
            h_preds.append(h_next)
            k_ctx = torch.cat([k_ctx, k_s], dim=2)
            v_ctx = torch.cat([v_ctx, v_s], dim=2)
            ctx_mask = torch.cat([ctx_mask, torch.zeros((Na, cfg.n_heads, 1, 1), device=device, dtype=torch.float32)], dim=-1)
            h_cur = h_next

        h_preds_t = torch.stack(h_preds, dim=1)
        e_hats_t = torch.stack(e_hats, dim=1) if e_hats else torch.zeros((Na, 0, cfg.d_model), device=device, dtype=dtype)
        return h_preds_t, e_hats_t
