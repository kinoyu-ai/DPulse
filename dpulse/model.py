"""DPulse-v2: Hierarchical Context Encoder + Recursive Latent Top-Down Adapter over Shared Qwen3.5 blk.32."""

from dataclasses import dataclass
from typing import Optional, Tuple, List
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DPulseV2Config:
    target_model: str = "Qwen3.5-9B"
    d_model: int = 4096
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 256
    ff_dim: int = 12288
    n_rot: int = 64
    target_rope_theta: float = 10000000.0
    # Hierarchical coarse encoder
    d_coarse: int = 1024
    coarse_heads: int = 8
    coarse_kv_heads: int = 4
    coarse_head_dim: int = 128
    coarse_ff_dim: int = 2048
    n_coarse_layers: int = 1
    chunk_size_enc: int = 4
    prefix_len: int = 4
    local_win: int = 64
    coarse_rope_theta: float = 10000.0
    # Recursive latent decoder adapter
    max_draft_k: int = 4
    latent_ff_dim: int = 2048
    lora_r_lat: int = 64
    lora_alpha: float = 64.0
    rms_norm_eps: float = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(orig)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    hd = x.shape[-1]
    return torch.cat((-x[..., hd // 2 :], x[..., : hd // 2]), dim=-1)


def apply_partial_rope_neox(x: torch.Tensor, pos: torch.Tensor, n_rot: int, theta: float) -> torch.Tensor:
    x_rot = x[..., :n_rot]
    x_pass = x[..., n_rot:]
    inv_freq = 1.0 / (theta ** (torch.arange(0, n_rot, 2, device=x.device, dtype=torch.float32) / n_rot))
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
    def __init__(self, cfg: DPulseV2Config):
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
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.hd))
        if mask is not None:
            scores = scores + mask.float()
        attn = torch.matmul(F.softmax(scores, dim=-1).to(v.dtype), v)
        attn = attn.transpose(1, 2).contiguous().view(B, L, self.nh * self.hd)
        x = x + self.wo(attn)
        fn = self.ffn_norm(x)
        x = x + self.w_down(F.silu(self.w_gate(fn)) * self.w_up(fn))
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


class DPulseV2Adapter(nn.Module):
    def __init__(self, cfg: DPulseV2Config):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        Dc = cfg.d_coarse

        self.eh_down_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.eh_down = nn.Linear(D, Dc // 2, bias=False)
        self.chunker_proj = nn.Linear(cfg.chunk_size_enc * (Dc // 2), Dc, bias=False)
        self.chunker_norm = RMSNorm(Dc, cfg.rms_norm_eps)
        self.coarse_init = nn.Parameter(torch.zeros(Dc))

        self.coarse_layers = nn.ModuleList([CoarseBlock(cfg) for _ in range(cfg.n_coarse_layers)])

        self.conv_in_norm = RMSNorm(Dc, cfg.rms_norm_eps)
        self.conv_proj = nn.Linear(Dc, cfg.prefix_len * D, bias=False)
        self.conv_out_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.coarse_attn_bias = nn.Parameter(torch.full((cfg.n_heads,), -4.0))

        self.lat_in_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.lat_gate = nn.Linear(D, cfg.latent_ff_dim, bias=False)
        self.lat_up = nn.Linear(D, cfg.latent_ff_dim, bias=False)
        self.lat_down = nn.Linear(cfg.latent_ff_dim, D, bias=False)
        self.lat_slot_emb = nn.Parameter(torch.randn(cfg.max_draft_k, D) * 0.01)
        self.eh_slot_bias = nn.Parameter(torch.zeros(cfg.max_draft_k, D))

        r, a = cfg.lora_r_lat, cfg.lora_alpha
        self.lora_q = LoRALinear(D, cfg.n_heads * cfg.head_dim * 2, r, a)
        self.lora_k = LoRALinear(D, cfg.n_kv_heads * cfg.head_dim, r, a)
        self.lora_v = LoRALinear(D, cfg.n_kv_heads * cfg.head_dim, r, a)
        self.lora_o = LoRALinear(cfg.n_heads * cfg.head_dim, D, r, a)
        self.lora_gate = LoRALinear(D, cfg.ff_dim, r, a)
        self.lora_up = LoRALinear(D, cfg.ff_dim, r, a)
        self.lora_down = LoRALinear(cfg.ff_dim, D, r, a)
        self.lora_slot_gate = nn.Parameter(torch.tensor([0.0] + [1.0] * (cfg.max_draft_k - 1)))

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
        mask = torch.triu(torch.full((1, 1, M, M), float("-inf"), device=eh_seq.device), diagonal=1)
        for blk in self.coarse_layers:
            h = blk(h, pos, mask)
        return torch.cat([x0, h], dim=1)

    def convert_coarse(self, x_coarse: torch.Tensor) -> torch.Tensor:
        orig = x_coarse.shape[:-1]
        h = self.conv_proj(self.conv_in_norm(x_coarse))
        return self.conv_out_norm(h.view(*orig, self.cfg.prefix_len, self.cfg.d_model))

    def predict_latent_emb(self, h_j: torch.Tensor, slot_idx: int) -> torch.Tensor:
        x = self.lat_in_norm(h_j) + self.lat_slot_emb[slot_idx].to(h_j.dtype)
        return self.lat_down(F.silu(self.lat_gate(x)) * self.lat_up(x))

    def blk32_kv_project(self, x: torch.Tensor, pos: torch.Tensor, mtp_blk) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        cfg = self.cfg
        an = mtp_blk.input_layernorm(x)
        k = mtp_blk.self_attn.k_proj(an).view(B, L, cfg.n_kv_heads, cfg.head_dim)
        v = mtp_blk.self_attn.v_proj(an).view(B, L, cfg.n_kv_heads, cfg.head_dim)
        k = mtp_blk.self_attn.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        k = apply_partial_rope_neox(k, pos, cfg.n_rot, cfg.target_rope_theta)
        return k, v

    def blk32_step_with_lora(self, x_q, pos_q, k_ctx, v_ctx, ctx_mask, slot_idx, mtp_blk, mtp_norm):
        B = x_q.shape[0]
        cfg = self.cfg
        g = self.lora_slot_gate[slot_idx].to(x_q.dtype)
        an = mtp_blk.input_layernorm(x_q)

        q_full = mtp_blk.self_attn.q_proj(an) + g * self.lora_q(an)
        k_cur  = mtp_blk.self_attn.k_proj(an) + g * self.lora_k(an)
        v_cur  = mtp_blk.self_attn.v_proj(an) + g * self.lora_v(an)

        q_full = q_full.view(B, 1, cfg.n_heads, cfg.head_dim * 2)
        q, gate = torch.chunk(q_full, 2, dim=-1)
        gate = gate.reshape(B, 1, cfg.n_heads * cfg.head_dim)

        q = mtp_blk.self_attn.q_norm(q).transpose(1, 2)
        k_cur = mtp_blk.self_attn.k_norm(k_cur.view(B, 1, cfg.n_kv_heads, cfg.head_dim)).transpose(1, 2)
        v_cur = v_cur.view(B, 1, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)

        q = apply_partial_rope_neox(q, pos_q, cfg.n_rot, cfg.target_rope_theta)
        k_cur = apply_partial_rope_neox(k_cur, pos_q, cfg.n_rot, cfg.target_rope_theta)

        k_all = torch.cat([k_ctx, k_cur], dim=2)
        v_all = torch.cat([v_ctx, v_cur], dim=2)
        Lall = k_all.shape[2]
        n_rep = cfg.n_heads // cfg.n_kv_heads
        k_exp = k_all[:, :, None, :, :].expand(B, cfg.n_kv_heads, n_rep, Lall, cfg.head_dim).reshape(B, cfg.n_heads, Lall, cfg.head_dim)
        v_exp = v_all[:, :, None, :, :].expand(B, cfg.n_kv_heads, n_rep, Lall, cfg.head_dim).reshape(B, cfg.n_heads, Lall, cfg.head_dim)

        scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * (1.0 / math.sqrt(cfg.head_dim))
        self_zero = torch.zeros((B, ctx_mask.shape[1], 1, 1), device=scores.device, dtype=torch.float32)
        scores = scores + torch.cat([ctx_mask.float(), self_zero], dim=-1)

        attn = torch.matmul(F.softmax(scores, dim=-1).to(v_exp.dtype), v_exp)
        attn = attn.transpose(1, 2).contiguous().view(B, 1, cfg.n_heads * cfg.head_dim)
        attn = attn * torch.sigmoid(gate)

        h = x_q + (mtp_blk.self_attn.o_proj(attn) + g * self.lora_o(attn))
        fn = mtp_blk.post_attention_layernorm(h)
        fg = mtp_blk.mlp.gate_proj(fn) + g * self.lora_gate(fn)
        fu = mtp_blk.mlp.up_proj(fn)   + g * self.lora_up(fn)
        act = F.silu(fg) * fu
        h = h + (mtp_blk.mlp.down_proj(act) + g * self.lora_down(act))
        return mtp_norm(h).squeeze(1), k_cur, v_cur

    def forward_anchors(self, eh_seq, h_tgt, emb_seq, anchors: List[int], k_draft: int,
                        mtp_blk, mtp_fc, mtp_enorm, mtp_hnorm, mtp_norm):
        cfg = self.cfg
        R, W, C_enc = cfg.prefix_len, cfg.local_win, cfg.chunk_size_enc
        device, dtype = eh_seq.device, eh_seq.dtype
        Na = len(anchors)

        x_coarse_all = self.encode_coarse_sequence(eh_seq)
        u_list, win_list, pos_kv_list, mask_list = [], [], [], []
        for p in anchors:
            n_hist = p - 1
            g = n_hist // C_enc
            u_list.append(self.convert_coarse(x_coarse_all[0, g]))
            w_cur = min(n_hist, W)
            w_slice = eh_seq[0, n_hist - w_cur : n_hist, :] if w_cur > 0 else torch.zeros((0, cfg.d_model), device=device, dtype=dtype)
            w_pad = torch.cat([w_slice, torch.zeros((W - w_cur, cfg.d_model), device=device, dtype=dtype)], dim=0) if w_cur < W else w_slice
            win_list.append(w_pad)
            pos_kv_list.append(list(range(R + W)))
            m = torch.full((cfg.n_heads, 1, R + W), float("-inf"), device=device, dtype=torch.float32)
            m[:, :, :R] = self.coarse_attn_bias.view(cfg.n_heads, 1, 1).float()
            if w_cur > 0:
                m[:, :, R : R + w_cur] = 0.0
            mask_list.append(m)

        ctx_x = torch.cat([torch.stack(u_list, dim=0), torch.stack(win_list, dim=0)], dim=1)
        pos_kv = torch.tensor(pos_kv_list, device=device, dtype=torch.long)
        ctx_mask = torch.stack(mask_list, dim=0)
        k_ctx, v_ctx = self.blk32_kv_project(ctx_x, pos_kv, mtp_blk)

        base_q_pos = torch.tensor([R + min(p - 1, W) for p in anchors], device=device, dtype=torch.long)
        anc_t = torch.tensor(anchors, device=device, dtype=torch.long)
        e_cur = emb_seq[0, anc_t, :]
        h_cur = h_tgt[0, anc_t - 1, :]

        h_preds, e_hats = [], []
        for j in range(k_draft):
            if j > 0:
                e_cur = self.predict_latent_emb(h_cur, j)
                e_hats.append(e_cur)
            eh_j = mtp_fc(torch.cat([mtp_enorm(e_cur), mtp_hnorm(h_cur)], dim=-1)) + self.eh_slot_bias[j].to(h_cur.dtype)
            h_next, k_s, v_s = self.blk32_step_with_lora(
                eh_j.unsqueeze(1), (base_q_pos + j).unsqueeze(1), k_ctx, v_ctx, ctx_mask, j, mtp_blk, mtp_norm
            )
            h_preds.append(h_next)
            k_ctx = torch.cat([k_ctx, k_s], dim=2)
            v_ctx = torch.cat([v_ctx, v_s], dim=2)
            ctx_mask = torch.cat([ctx_mask, torch.zeros((Na, cfg.n_heads, 1, 1), device=device, dtype=torch.float32)], dim=-1)
            h_cur = h_next

        h_preds_t = torch.stack(h_preds, dim=1)
        e_hats_t = torch.stack(e_hats, dim=1) if e_hats else torch.zeros((Na, 0, cfg.d_model), device=device, dtype=dtype)
        return h_preds_t, e_hats_t
