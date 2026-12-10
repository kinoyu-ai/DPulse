"""Standalone PyTorch Reference Inference Engine for DPulse (v4 / MTP-Free).

This file is the canonical, engine-agnostic reference implementation of the DPulse
drafting state machine. Any inference engine (vLLM, SGLang, TensorRT-LLM, MLX, Candle,
llama.cpp) can port DPulse by implementing the exact 4-method contract below:

    1. reset(seq_id)
    2. ingest(seq_id, h_tap0, h_tap1, h_final, token_ids)
    3. draft(seq_id, anchor_token, k, p_min=0.0) -> (draft_tokens, draft_probs)
    4. step(seq_id, h_tap0, h_tap1, h_final, ingest_tokens, anchor_token, k, p_min=0.0)

Target Engine Hooks Required (ZERO MTP layer required):
    Hook A: Capture input hidden states to `cfg.tap_layers` (two intermediate layers)
    Hook B: Capture final post-norm hidden state (`output_norm(last_layer_out)`)
    Shared: Read-only access to `embed_tokens`, `layers[cfg.target_layer_idx]`, `output_norm`, `lm_head`.

KV Memory Footprint:
    - Coarse KV cache (F16): 2 * n_coarse_layers * coarse_kv_heads * coarse_head_dim * 2 bytes / C_enc
      For default config (1 layer, 2 kv_heads, hd=64, C_enc=4): 0.125 KB / token (32x smaller than MTP KV).
    - Local KV ring buffer: fixed W=64 slots (O(1) constant memory regardless of context length!).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import math
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .model import DPulseConfig, DPulseAdapter, apply_partial_rope_neox, _tgt_qkv, _tgt_kv, _tgt_o, _tgt_q_norm, _tgt_k_norm, _tgt_ffn


@dataclass
class DPulseSeqState:
    """Per-sequence incremental state (O(T/C_enc) F16 coarse KV + O(1) fixed local window)."""
    k_eh_win: Optional[torch.Tensor] = None       # [1, n_kv, w_cur, hd] pre-RoPE local KV
    v_eh_win: Optional[torch.Tensor] = None       # [1, n_kv, w_cur, hd]
    pending: Optional[torch.Tensor] = None        # [1, p_cur, d_coarse//2]
    coarse_k: List[Optional[torch.Tensor]] = field(default_factory=list)  # per coarse layer [1, c_kv, n_c, c_hd] FP16
    coarse_v: List[Optional[torch.Tensor]] = field(default_factory=list)
    k_u_prefix: Optional[torch.Tensor] = None     # [1, n_kv, R, hd] RoPE'd at [0..R-1]
    v_u_prefix: Optional[torch.Tensor] = None     # [1, n_kv, R, hd]
    h_last: Optional[torch.Tensor] = None         # [1, 1, D]
    n_coarse: int = 0


class DPulseInferenceEngine:
    """Reference incremental speculative draft engine for any causal Transformer."""

    def __init__(
        self,
        adapter: DPulseAdapter,
        tgt_blk,
        out_norm,
        embed_tokens,
        lm_head,
        d2t: Optional[torch.Tensor] = None,
    ):
        self.adapter = adapter.eval()
        self.cfg = adapter.cfg
        self.tgt_blk = tgt_blk
        self.out_norm = out_norm
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.device = next(adapter.parameters()).device
        self.dtype = next(adapter.parameters()).dtype
        self.seqs: Dict[int, DPulseSeqState] = {}

        if d2t is not None and len(d2t) > 0:
            self.d2t = d2t.to(device=self.device, dtype=torch.long)
            self.lm_head_sub = lm_head.weight.index_select(0, self.d2t).detach()
        else:
            self.d2t = None
            self.lm_head_sub = None

    @classmethod
    def from_safetensors(
        cls,
        bundle_dir: str,
        tgt_blk,
        out_norm,
        embed_tokens,
        lm_head,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "DPulseInferenceEngine":
        """Load an exported SafeTensors bundle (`dpulse_config.json` + `dpulse_adapter.safetensors`)."""
        p = Path(bundle_dir)
        meta = json.loads((p / "dpulse_config.json").read_text(encoding="utf-8"))
        cfg = DPulseConfig.from_dict(meta["config"])
        raw = load_file(str(p / "dpulse_adapter.safetensors"))
        adapter = DPulseAdapter(cfg)
        fused = meta.get("fused_projections", True)
        prefolded = meta.get("lora_scale_prefolded", True)

        def cp(param: torch.nn.Parameter, name: str):
            param.data.copy_(raw[name].to(param.dtype))

        # 1. Feature fusion
        cp(adapter.fh_norm_0.weight, "dpulse.fh.norm_0.weight")
        cp(adapter.fh_norm_1.weight, "dpulse.fh.norm_1.weight")
        cp(adapter.fh_norm_h.weight, "dpulse.fh.norm_h.weight")
        cp(adapter.fh_norm_res.weight, "dpulse.fh.norm_res.weight")
        cp(adapter.fh_w0.weight, "dpulse.fh.w0.weight")
        cp(adapter.fh_w1.weight, "dpulse.fh.w1.weight")
        cp(adapter.fh_wh.weight, "dpulse.fh.wh.weight")
        cp(adapter.fh_up.weight, "dpulse.fh.up.weight")

        # 2. EH fusion
        cp(adapter.eh_enorm.weight, "dpulse.eh.enorm.weight")
        cp(adapter.eh_hnorm.weight, "dpulse.eh.hnorm.weight")
        cp(adapter.eh_proj.weight, "dpulse.eh.proj.weight")
        cp(adapter.eh_skip_e, "dpulse.eh.skip_e")
        cp(adapter.eh_skip_h, "dpulse.eh.skip_h")
        cp(adapter.eh_ff_norm.weight, "dpulse.eh.ff_norm.weight")
        if fused and "dpulse.eh.ff_gu.weight" in raw:
            g, u = torch.chunk(raw["dpulse.eh.ff_gu.weight"], 2, dim=0)
            adapter.eh_ff_gate.weight.data.copy_(g)
            adapter.eh_ff_up.weight.data.copy_(u)
        else:
            cp(adapter.eh_ff_gate.weight, "dpulse.eh.ff_gate.weight")
            cp(adapter.eh_ff_up.weight, "dpulse.eh.ff_up.weight")
        cp(adapter.eh_ff_down.weight, "dpulse.eh.ff_down.weight")

        # 3. Chunker & coarse encoder
        cp(adapter.eh_down_norm.weight, "dpulse.eh_down_norm.weight")
        cp(adapter.eh_down.weight, "dpulse.eh_down.weight")
        cp(adapter.chunker_proj.weight, "dpulse.chunker.proj.weight")
        cp(adapter.chunker_norm.weight, "dpulse.chunker.norm.weight")
        cp(adapter.coarse_init, "dpulse.coarse_init")
        for l, blk in enumerate(adapter.coarse_layers):
            pre = f"dpulse.coarse.{l}."
            cp(blk.attn_norm.weight, pre + "attn_norm.weight")
            cp(blk.wq.weight, pre + "wq.weight")
            cp(blk.wk.weight, pre + "wk.weight")
            cp(blk.wv.weight, pre + "wv.weight")
            cp(blk.wo.weight, pre + "wo.weight")
            cp(blk.q_norm.weight, pre + "q_norm.weight")
            cp(blk.k_norm.weight, pre + "k_norm.weight")
            cp(blk.ffn_norm.weight, pre + "ffn_norm.weight")
            cp(blk.w_gate.weight, pre + "w_gate.weight")
            cp(blk.w_up.weight, pre + "w_up.weight")
            cp(blk.w_down.weight, pre + "w_down.weight")

        # 4. Converter
        cp(adapter.conv_in_norm.weight, "dpulse.conv.in_norm.weight")
        cp(adapter.conv_proj.weight, "dpulse.conv.proj.weight")
        cp(adapter.conv_out_norm.weight, "dpulse.conv.out_norm.weight")
        cp(adapter.coarse_attn_bias, "dpulse.coarse_attn_bias")

        # 5. RecGen latent predictor
        cp(adapter.lat_in_norm.weight, "dpulse.lat.in_norm.weight")
        if fused and "dpulse.lat.gu.weight" in raw:
            g, u = torch.chunk(raw["dpulse.lat.gu.weight"], 2, dim=0)
            adapter.lat_gate.weight.data.copy_(g)
            adapter.lat_up.weight.data.copy_(u)
        else:
            cp(adapter.lat_gate.weight, "dpulse.lat.gate.weight")
            cp(adapter.lat_up.weight, "dpulse.lat.up.weight")
        cp(adapter.lat_down.weight, "dpulse.lat.down.weight")
        cp(adapter.lat_slot_emb, "dpulse.lat.slot_emb.weight")
        cp(adapter.eh_slot_bias, "dpulse.eh_slot_bias")

        # 6. Attention LoRA + Parallel SwiGLU FFN Adapter
        if fused and "dpulse.lora.qkv.down.weight" in raw:
            qd, kd, vd = torch.chunk(raw["dpulse.lora.qkv.down.weight"], 3, dim=0)
            adapter.lora_q.down.weight.data.copy_(qd)
            adapter.lora_k.down.weight.data.copy_(kd)
            adapter.lora_v.down.weight.data.copy_(vd)
        else:
            cp(adapter.lora_q.down.weight, "dpulse.lora.q.down.weight")
            cp(adapter.lora_k.down.weight, "dpulse.lora.k.down.weight")
            cp(adapter.lora_v.down.weight, "dpulse.lora.v.down.weight")
        cp(adapter.lora_q.up.weight, "dpulse.lora.q.up.weight")
        cp(adapter.lora_k.up.weight, "dpulse.lora.k.up.weight")
        cp(adapter.lora_v.up.weight, "dpulse.lora.v.up.weight")
        cp(adapter.lora_o.down.weight, "dpulse.lora.o.down.weight")
        cp(adapter.lora_o.up.weight, "dpulse.lora.o.up.weight")
        if prefolded:
            for m in (adapter.lora_q, adapter.lora_k, adapter.lora_v, adapter.lora_o):
                m.scale = 1.0
        cp(adapter.lora_slot_gate, "dpulse.lora.slot_gate")

        if fused and "dpulse.ffn_ad.gu.weight" in raw:
            g, u = torch.chunk(raw["dpulse.ffn_ad.gu.weight"], 2, dim=0)
            adapter.ffn_ad_gate.weight.data.copy_(g)
            adapter.ffn_ad_up.weight.data.copy_(u)
        else:
            cp(adapter.ffn_ad_gate.weight, "dpulse.ffn_ad.gate.weight")
            cp(adapter.ffn_ad_up.weight, "dpulse.ffn_ad.up.weight")
        cp(adapter.ffn_ad_down.weight, "dpulse.ffn_ad.down.weight")

        if device is not None or dtype is not None:
            adapter = adapter.to(device=device, dtype=dtype)
        d2t = raw.get("dpulse.d2t", None)
        return cls(adapter, tgt_blk, out_norm, embed_tokens, lm_head, d2t=d2t)

    def _get_seq(self, seq_id: int) -> DPulseSeqState:
        if seq_id not in self.seqs:
            self.reset(seq_id)
        return self.seqs[seq_id]

    @torch.no_grad()
    def reset(self, seq_id: int = 0) -> None:
        """Initialize or clear all DPulse caches for `seq_id`."""
        cfg = self.cfg
        st = DPulseSeqState(
            coarse_k=[None] * cfg.n_coarse_layers,
            coarse_v=[None] * cfg.n_coarse_layers,
        )
        u0 = self.adapter.convert_coarse(self.adapter.coarse_init.view(1, cfg.d_coarse).to(self.dtype))
        pos_u = torch.arange(cfg.prefix_len, device=self.device, dtype=torch.long)
        st.k_u_prefix, st.v_u_prefix = self.adapter.target_blk_kv_project(u0, pos_u, self.tgt_blk)
        self.seqs[seq_id] = st

    @torch.no_grad()
    def _coarse_step(self, st: DPulseSeqState, chunks: torch.Tensor) -> torch.Tensor:
        """Advance low-rate F16 Coarse KV cache by `m` chunks (`chunks`: [1, m, C_enc*(Dc//2)])."""
        m = chunks.shape[1]
        h = self.adapter.chunker_norm(self.adapter.chunker_proj(chunks))
        pos = torch.arange(st.n_coarse, st.n_coarse + m, device=self.device, dtype=torch.long)

        for l, blk in enumerate(self.adapter.coarse_layers):
            an = blk.attn_norm(h)
            q = blk.q_norm(blk.wq(an).view(1, m, blk.nh, blk.hd)).transpose(1, 2)
            k = blk.k_norm(blk.wk(an).view(1, m, blk.nkv, blk.hd)).transpose(1, 2)
            v = blk.wv(an).view(1, m, blk.nkv, blk.hd).transpose(1, 2)
            q = apply_partial_rope_neox(q, pos, blk.hd, blk.theta)
            k = apply_partial_rope_neox(k, pos, blk.hd, blk.theta)

            k_f16, v_f16 = k.half(), v.half()
            if st.coarse_k[l] is None:
                st.coarse_k[l], st.coarse_v[l] = k_f16, v_f16
            else:
                st.coarse_k[l] = torch.cat([st.coarse_k[l], k_f16], dim=2)
                st.coarse_v[l] = torch.cat([st.coarse_v[l], v_f16], dim=2)

            k_all = st.coarse_k[l].to(q.dtype)
            v_all = st.coarse_v[l].to(q.dtype)
            L_tot = k_all.shape[2]
            if blk.n_rep > 1:
                k_all = k_all[:, :, None, :, :].expand(1, blk.nkv, blk.n_rep, L_tot, blk.hd).reshape(1, blk.nh, L_tot, blk.hd)
                v_all = v_all[:, :, None, :, :].expand(1, blk.nkv, blk.n_rep, L_tot, blk.hd).reshape(1, blk.nh, L_tot, blk.hd)
            scores = torch.matmul(q.float(), k_all.float().transpose(-2, -1)) * (1.0 / math.sqrt(blk.hd))
            if m > 1:
                past = L_tot - m
                causal = torch.triu(torch.full((m, m), float("-inf"), device=self.device), diagonal=1)
                mask = torch.cat([torch.zeros((m, past), device=self.device), causal], dim=-1)
                scores = scores + mask[None, None, :, :]
            attn = torch.matmul(F.softmax(scores, dim=-1).to(v_all.dtype), v_all)
            attn = attn.transpose(1, 2).contiguous().view(1, m, blk.nh * blk.hd)
            h = h + blk.wo(attn)
            fn = blk.ffn_norm(h)
            act = (F.silu(blk.w_gate(fn).float()) * blk.w_up(fn).float()).to(h.dtype)
            h = h + blk.w_down(act)

        st.n_coarse += m
        return h[:, -1:, :]

    @torch.no_grad()
    def ingest(
        self,
        seq_id: int,
        h_tap0: torch.Tensor,
        h_tap1: torch.Tensor,
        h_final: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> None:
        """Ingest N verified target tokens ([N, D] hidden states & [N] token_ids)."""
        st = self._get_seq(seq_id)
        cfg = self.cfg
        N = token_ids.shape[0]
        if N <= 0:
            return

        h0 = h_tap0.view(1, N, cfg.d_model).to(self.device, self.dtype)
        h1 = h_tap1.view(1, N, cfg.d_model).to(self.device, self.dtype)
        hh = h_final.view(1, N, cfg.d_model).to(self.device, self.dtype)
        f_seq = self.adapter.fuse_target_hidden(h0, h1, hh)  # [1, N, D]

        # Build aligned (emb[t], f[t-1]) pairs across prefill or decode boundary
        if st.h_last is not None:
            h_prev = torch.cat([st.h_last, f_seq[:, :-1, :]], dim=1)
            tok_eh = token_ids.to(self.device)
        elif N > 1:
            h_prev = f_seq[:, :-1, :]
            tok_eh = token_ids[1:].to(self.device)
        else:
            h_prev = None
            tok_eh = None

        if h_prev is not None and tok_eh is not None and tok_eh.numel() > 0:
            e_eh = self.embed_tokens(tok_eh.unsqueeze(0)).to(self.device, self.dtype)
            eh_new = self.adapter.fuse_eh(e_eh, h_prev)

            # 1. Update fixed W=64 local pre-RoPE KV window
            k_new, v_new = self.adapter.target_blk_kv_pre_rope(eh_new, self.tgt_blk)
            if st.k_eh_win is None:
                st.k_eh_win, st.v_eh_win = k_new, v_new
            else:
                st.k_eh_win = torch.cat([st.k_eh_win, k_new], dim=2)
                st.v_eh_win = torch.cat([st.v_eh_win, v_new], dim=2)
            if st.k_eh_win.shape[2] > cfg.local_win:
                st.k_eh_win = st.k_eh_win[:, :, -cfg.local_win :, :].contiguous()
                st.v_eh_win = st.v_eh_win[:, :, -cfg.local_win :, :].contiguous()

            # 2. Update low-rate coarse encoder (1 step per C_enc=4 tokens)
            comp = self.adapter.eh_down(self.adapter.eh_down_norm(eh_new))
            pend = comp if st.pending is None else torch.cat([st.pending, comp], dim=1)
            m_chunks = pend.shape[1] // cfg.chunk_size_enc
            if m_chunks > 0:
                used = m_chunks * cfg.chunk_size_enc
                chunks = pend[:, :used, :].reshape(1, m_chunks, cfg.chunk_size_enc * (cfg.d_coarse // 2))
                x_last = self._coarse_step(st, chunks)
                u_new = self.adapter.convert_coarse(x_last.squeeze(1))
                pos_u = torch.arange(cfg.prefix_len, device=self.device, dtype=torch.long)
                st.k_u_prefix, st.v_u_prefix = self.adapter.target_blk_kv_project(u_new, pos_u, self.tgt_blk)
                st.pending = pend[:, used:, :].contiguous() if used < pend.shape[1] else None
            else:
                st.pending = pend.contiguous()

        st.h_last = f_seq[:, -1:, :].contiguous()

    @torch.no_grad()
    def draft(
        self,
        seq_id: int,
        anchor_token: int,
        k: int = 2,
        p_min: float = 0.0,
    ) -> Tuple[List[int], List[float]]:
        """Generate up to `k` speculative draft tokens + confidences in one batched lm_head call."""
        st = self._get_seq(seq_id)
        if st.h_last is None:
            return [], []
        cfg = self.cfg
        K = min(k, cfg.max_draft_k)
        R = cfg.prefix_len

        w_cur = 0 if st.k_eh_win is None else st.k_eh_win.shape[2]
        if w_cur > 0:
            pos_eh = torch.arange(R, R + w_cur, device=self.device, dtype=torch.long)
            k_eh_r = apply_partial_rope_neox(st.k_eh_win, pos_eh, cfg.n_rot, cfg.target_rope_theta)
            k_ctx = torch.cat([st.k_u_prefix, k_eh_r], dim=2)
            v_ctx = torch.cat([st.v_u_prefix, st.v_eh_win], dim=2)
        else:
            k_ctx, v_ctx = st.k_u_prefix, st.v_u_prefix

        Lctx = R + w_cur
        ctx_mask = torch.zeros((1, cfg.n_heads, 1, Lctx), device=self.device, dtype=torch.float32)
        ctx_mask[:, :, :, :R] = self.adapter.coarse_attn_bias.view(1, cfg.n_heads, 1, 1).float()

        anc_t = torch.tensor([[anchor_token]], device=self.device, dtype=torch.long)
        e_cur = self.embed_tokens(anc_t).squeeze(1).to(self.device, self.dtype)
        h_cur = st.h_last.squeeze(1)

        h_outs = []
        for j in range(K):
            if j > 0:
                e_cur = self.adapter.predict_latent_emb(h_cur, j)
            eh_j = self.adapter.fuse_eh(e_cur, h_cur) + self.adapter.eh_slot_bias[j].to(h_cur.dtype)
            pos_q = torch.tensor([[Lctx + j]], device=self.device, dtype=torch.long)
            h_next, k_s, v_s = self.adapter.target_blk_step_with_lora(
                eh_j.unsqueeze(1), pos_q, k_ctx, v_ctx, ctx_mask, j, self.tgt_blk, self.out_norm
            )
            h_outs.append(h_next)
            k_ctx = torch.cat([k_ctx, k_s], dim=2)
            v_ctx = torch.cat([v_ctx, v_s], dim=2)
            ctx_mask = torch.cat([ctx_mask, torch.zeros((1, cfg.n_heads, 1, 1), device=self.device, dtype=torch.float32)], dim=-1)
            h_cur = h_next

        h_all = torch.stack(h_outs, dim=1)  # [1, K, D]
        if self.lm_head_sub is not None:
            logits = F.linear(h_all.to(self.lm_head_sub.dtype), self.lm_head_sub)[0]  # [K, V_sub]
        else:
            logits = self.lm_head(h_all)[0]  # [K, V]

        probs_all = F.softmax(logits.float(), dim=-1)
        top_p, top_i = probs_all.max(dim=-1)

        out_toks: List[int] = []
        out_probs: List[float] = []
        for j in range(K):
            p_val = float(top_p[j].item())
            if p_min > 0.0 and p_val < p_min:
                break
            idx = int(top_i[j].item())
            tok = int(self.d2t[idx].item()) if self.d2t is not None else idx
            out_toks.append(tok)
            out_probs.append(p_val)
        return out_toks, out_probs

    @torch.no_grad()
    def step(
        self,
        seq_id: int,
        h_tap0: torch.Tensor,
        h_tap1: torch.Tensor,
        h_final: torch.Tensor,
        ingest_tokens: torch.Tensor,
        anchor_token: int,
        k: int = 2,
        p_min: float = 0.0,
    ) -> Tuple[List[int], List[float]]:
        """Combined ingest + draft (mirrors `llama_dpulse_step`)."""
        self.ingest(seq_id, h_tap0, h_tap1, h_final, ingest_tokens)
        return self.draft(seq_id, anchor_token, k=k, p_min=p_min)
