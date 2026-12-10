"""Automated portability & numerical parity test suite for DPulse (v4 / MTP-Free).

Verifies:
  1. Model-agnostic architecture support across 4 distinct Transformer families:
     - Qwen3.5-style (gated Q, QK-norm, partial RoPE, SwiGLU)
     - Llama-3 / Qwen2.5 / Mistral-style (ungated Q, no QK-norm, full RoPE, SwiGLU)
     - Qwen3 / Gemma-3-style (ungated Q, QK-norm, GeGLU)
     - Phi-3/4-style (fused qkv_proj + fused gate_up_proj)
  2. Round-trip SafeTensors + JSON export & reload via DPulseInferenceEngine.from_safetensors()
  3. Exact token & probability parity between batch training forward_anchors() and
     incremental runtime_ref (prefill + chunk boundary crossing + local window eviction)
"""

import pathlib
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpulse.model import DPulseConfig, DPulseAdapter, RMSNorm
from dpulse.teacher import TargetLayerView
from dpulse.export_safetensors import export_safetensors
from dpulse.runtime_ref import DPulseInferenceEngine


class SyntheticAttn(nn.Module):
    def __init__(self, d, nh, nkv, hd, has_q_gate=False, has_qk_norm=False, fused_qkv=False):
        super().__init__()
        q_out = nh * hd * (2 if has_q_gate else 1)
        kv_out = nkv * hd
        if fused_qkv:
            self.qkv_proj = nn.Linear(d, q_out + 2 * kv_out, bias=False)
        else:
            self.q_proj = nn.Linear(d, q_out, bias=False)
            self.k_proj = nn.Linear(d, kv_out, bias=False)
            self.v_proj = nn.Linear(d, kv_out, bias=False)
        self.o_proj = nn.Linear(nh * hd, d, bias=False)
        if has_qk_norm:
            self.q_norm = RMSNorm(hd)
            self.k_norm = RMSNorm(hd)


class SyntheticMLP(nn.Module):
    def __init__(self, d, ff, fused_gu=False):
        super().__init__()
        if fused_gu:
            self.gate_up_proj = nn.Linear(d, ff * 2, bias=False)
        else:
            self.gate_proj = nn.Linear(d, ff, bias=False)
            self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)


class SyntheticDecoderLayer(nn.Module):
    def __init__(self, d, nh, nkv, hd, ff, has_q_gate=False, has_qk_norm=False, fused_qkv=False, fused_gu=False):
        super().__init__()
        self.input_layernorm = RMSNorm(d)
        self.post_attention_layernorm = RMSNorm(d)
        self.self_attn = SyntheticAttn(d, nh, nkv, hd, has_q_gate, has_qk_norm, fused_qkv)
        self.mlp = SyntheticMLP(d, ff, fused_gu)


def run_family_test(name: str, hf_cfg: SimpleNamespace, fused_qkv: bool = False, fused_gu: bool = False, fused_export: bool = True):
    torch.manual_seed(42)
    cfg = DPulseConfig.from_hf_config(
        hf_cfg,
        target_model=name,
        d_fuse=32,
        eh_ff_dim=64,
        d_coarse=64,
        coarse_heads=4,
        coarse_kv_heads=2,
        coarse_head_dim=16,
        coarse_ff_dim=64,
        local_win=8,      # small window so eviction is exercised!
        chunk_size_enc=4,
        prefix_len=4,
        latent_ff_dim=64,
        lora_r_lat=16,
        lora_alpha=8.0,
        ffn_adapt_dim=64,
    )
    D, V = cfg.d_model, 256
    layer = SyntheticDecoderLayer(
        D, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.ff_dim,
        has_q_gate=cfg.has_q_gate, has_qk_norm=cfg.has_qk_norm,
        fused_qkv=fused_qkv, fused_gu=fused_gu,
    ).eval()
    tgt_view = TargetLayerView(layer, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.ffn_act)
    assert tgt_view.has_q_gate == cfg.has_q_gate, f"{name}: has_q_gate mismatch"
    assert tgt_view.has_qk_norm == cfg.has_qk_norm, f"{name}: has_qk_norm mismatch"

    out_norm = RMSNorm(D).eval()
    embed = nn.Embedding(V, D).eval()
    lm_head = nn.Linear(D, V, bias=False).eval()

    adapter = DPulseAdapter(cfg).eval()
    # Non-zero init on zero-initialized projections so all branches are genuinely tested!
    with torch.no_grad():
        for p in adapter.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.02)

    d2t = np.arange(0, 128, dtype=np.int32)
    with tempfile.TemporaryDirectory() as tmp:
        export_safetensors(adapter, tmp, dtype="fp32", fused=fused_export, d2t=d2t)
        engine = DPulseInferenceEngine.from_safetensors(
            tmp, tgt_view, out_norm, embed, lm_head, device=torch.device("cpu"), dtype=torch.float32
        )

        # Build a 20-token sequence (crosses 4 chunks AND exceeds W=8 local window!)
        T = 20
        toks = torch.randint(0, 120, (1, T))
        h_low = torch.randn(1, T, D)
        h_mid = torch.randn(1, T, D)
        h_high = torch.randn(1, T, D)
        emb_seq = embed(toks)

        # Batch reference at anchor p = 15 (uses tokens 0..14 as history, anchor token = toks[0, 15])
        p = 15
        with torch.no_grad():
            h_preds, _ = adapter.forward_anchors(h_low, h_mid, h_high, emb_seq, [p], 3, tgt_view, out_norm)
            logits_ref = F.linear(h_preds[0], lm_head.weight[d2t])
            probs_ref = F.softmax(logits_ref, dim=-1)
            ref_p, ref_i = probs_ref.max(dim=-1)
            ref_toks = [int(d2t[i]) for i in ref_i.tolist()]
            ref_probs = [float(x) for x in ref_p.tolist()]

        # Incremental engine: prefill 0..10 (11 tokens), then ingest 11..14 (4 tokens), then draft with anchor toks[0, 15]
        engine.reset(0)
        engine.ingest(0, h_low[0, :11], h_mid[0, :11], h_high[0, :11], toks[0, :11])
        inc_toks, inc_probs = engine.step(
            0, h_low[0, 11:15], h_mid[0, 11:15], h_high[0, 11:15], toks[0, 11:15], int(toks[0, 15].item()), k=3
        )

        max_p_diff = max(abs(a - b) for a, b in zip(ref_probs, inc_probs))
        assert inc_toks == ref_toks, f"{name}: token mismatch inc={inc_toks} vs ref={ref_toks}"
        assert max_p_diff < 5e-4, f"{name}: prob diff too high ({max_p_diff:.6f})"
        print(f"  [PASS] {name:26s} | q_gate={str(cfg.has_q_gate):5s} qk_norm={str(cfg.has_qk_norm):5s} act={cfg.ffn_act:6s} "
              f"fused_export={str(fused_export):5s} | toks={inc_toks} | max_prob_diff={max_p_diff:.2e}")


def main():
    print("=== DPulse Model-Agnostic Portability & SafeTensors Parity Suite ===")
    # 1. Qwen3.5-style
    run_family_test("Qwen3.5-style (gated)", SimpleNamespace(
        model_type="qwen3_5", num_hidden_layers=32, hidden_size=128, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, intermediate_size=256, rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}, hidden_act="silu",
    ), fused_export=True)

    # 2. Llama-3 / Qwen2.5 / Mistral-style
    run_family_test("Llama-3 / Mistral-style", SimpleNamespace(
        model_type="llama", num_hidden_layers=32, hidden_size=128, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, intermediate_size=256, rms_norm_eps=1e-5,
        rope_theta=500000.0, hidden_act="silu",
    ), fused_export=True)

    # 3. Qwen3 / Gemma-3-style (QK-norm + GeGLU + unfused SafeTensors)
    run_family_test("Gemma-3 / Qwen3-style", SimpleNamespace(
        model_type="gemma3", num_hidden_layers=26, hidden_size=128, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, intermediate_size=256, rms_norm_eps=1e-6,
        rope_theta=1000000.0, hidden_act="gelu_pytorch_tanh",
    ), fused_export=False)

    # 4. Phi-3/4-style (fused qkv_proj + fused gate_up_proj)
    run_family_test("Phi-3/4-style (fused)", SimpleNamespace(
        model_type="phi3", num_hidden_layers=32, hidden_size=128, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, intermediate_size=256, rms_norm_eps=1e-5,
        rope_theta=10000.0, hidden_act="silu",
    ), fused_qkv=True, fused_gu=True, fused_export=True)

    print("ALL 4 TRANSFORMER FAMILIES PASSED WITH EXACT PARITY!")


if __name__ == "__main__":
    main()
