"""Export trained MTP-Free DPulse adapter (v3.5) to GGUF (Q8_0, Q4_0, F16, or F32) with ZERO base model weights."""
import argparse, os, pathlib, sys
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import gguf
from dpulse.model import DPulseConfig, DPulseAdapter


def export_v3(model: DPulseAdapter, out_path: str, quant: str = "q4_0", d2t: np.ndarray = None):
    cfg = model.cfg
    w = gguf.GGUFWriter(out_path, arch="dpulse")
    w.add_name("DPulse")
    w.add_int32("dpulse.version", 4)  # v4 = MTP-Free v3.5 (Nonlinear EH SwiGLU + Attn LoRA + Parallel SwiGLU FFN)
    w.add_string("dpulse.target_model", cfg.target_model)
    w.add_int32("dpulse.target_layer_idx", cfg.target_layer_idx)
    w.add_int32("dpulse.n_tap_layers", len(cfg.tap_layers))
    for i, lid in enumerate(cfg.tap_layers):
        w.add_int32(f"dpulse.tap_layer_{i}", int(lid))
    w.add_int32("dpulse.d_model", cfg.d_model)
    w.add_int32("dpulse.d_fuse", cfg.d_fuse)
    w.add_int32("dpulse.eh_ff_dim", cfg.eh_ff_dim)
    w.add_int32("dpulse.n_heads", cfg.n_heads)
    w.add_int32("dpulse.n_kv_heads", cfg.n_kv_heads)
    w.add_int32("dpulse.head_dim", cfg.head_dim)
    w.add_int32("dpulse.ff_dim", cfg.ff_dim)
    w.add_int32("dpulse.n_rot", cfg.n_rot)
    w.add_float32("dpulse.target_rope_theta", cfg.target_rope_theta)
    w.add_bool("dpulse.has_q_gate", bool(cfg.has_q_gate))
    w.add_bool("dpulse.has_qk_norm", bool(cfg.has_qk_norm))
    w.add_string("dpulse.ffn_act", str(cfg.ffn_act))
    w.add_int32("dpulse.d_coarse", cfg.d_coarse)
    w.add_int32("dpulse.coarse_heads", cfg.coarse_heads)
    w.add_int32("dpulse.coarse_kv_heads", cfg.coarse_kv_heads)
    w.add_int32("dpulse.coarse_head_dim", cfg.coarse_head_dim)
    w.add_int32("dpulse.coarse_ff_dim", cfg.coarse_ff_dim)
    w.add_int32("dpulse.n_coarse_layers", cfg.n_coarse_layers)
    w.add_int32("dpulse.chunk_size_enc", cfg.chunk_size_enc)
    w.add_int32("dpulse.prefix_len", cfg.prefix_len)
    w.add_int32("dpulse.local_win", cfg.local_win)
    w.add_float32("dpulse.coarse_rope_theta", cfg.coarse_rope_theta)
    w.add_int32("dpulse.max_draft_k", cfg.max_draft_k)
    w.add_int32("dpulse.latent_ff_dim", cfg.latent_ff_dim)
    w.add_int32("dpulse.lora_r_lat", cfg.lora_r_lat)
    w.add_float32("dpulse.lora_alpha", cfg.lora_alpha)
    w.add_int32("dpulse.ffn_adapt_dim", cfg.ffn_adapt_dim)
    w.add_float32("dpulse.rms_norm_eps", cfg.rms_norm_eps)

    def add_f32(name: str, t: torch.Tensor):
        w.add_tensor(name, t.detach().cpu().float().numpy())

    def add_mat(name: str, t: torch.Tensor, scale: float = 1.0):
        arr = (t.detach().cpu().float() * scale).numpy()
        if quant == "q8_0" and arr.ndim == 2 and arr.shape[-1] % 32 == 0:
            qdata = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(name, qdata, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        elif quant == "q4_0" and arr.ndim == 2 and arr.shape[-1] % 32 == 0:
            qdata = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q4_0)
            w.add_tensor(name, qdata, raw_dtype=gguf.GGMLQuantizationType.Q4_0)
        elif quant == "f16":
            w.add_tensor(name, arr.astype(np.float16))
        else:
            w.add_tensor(name, arr.astype(np.float32))

    # 1. Multi-scale target feature fusion
    add_f32("dpulse.fh.norm_0.weight", model.fh_norm_0.weight)
    add_f32("dpulse.fh.norm_1.weight", model.fh_norm_1.weight)
    add_f32("dpulse.fh.norm_h.weight", model.fh_norm_h.weight)
    add_f32("dpulse.fh.norm_res.weight", model.fh_norm_res.weight)
    add_mat("dpulse.fh.w0.weight", model.fh_w0.weight)
    add_mat("dpulse.fh.w1.weight", model.fh_w1.weight)
    add_mat("dpulse.fh.wh.weight", model.fh_wh.weight)
    add_mat("dpulse.fh.up.weight", model.fh_up.weight)

    # 2. Nonlinear Gated EH fusion (MTP-free; fuse gate+up for 1x GEMV + ggml_swiglu)
    add_f32("dpulse.eh.enorm.weight", model.eh_enorm.weight)
    add_f32("dpulse.eh.hnorm.weight", model.eh_hnorm.weight)
    add_mat("dpulse.eh.proj.weight", model.eh_proj.weight)
    add_f32("dpulse.eh.skip_e", model.eh_skip_e)
    add_f32("dpulse.eh.skip_h", model.eh_skip_h)
    add_f32("dpulse.eh.ff_norm.weight", model.eh_ff_norm.weight)
    add_mat("dpulse.eh.ff_gu.weight", torch.cat([model.eh_ff_gate.weight, model.eh_ff_up.weight], dim=0))
    add_mat("dpulse.eh.ff_down.weight", model.eh_ff_down.weight)

    # 3. Context chunker
    add_f32("dpulse.eh_down_norm.weight", model.eh_down_norm.weight)
    add_mat("dpulse.eh_down.weight", model.eh_down.weight)
    add_mat("dpulse.chunker.proj.weight", model.chunker_proj.weight)
    add_f32("dpulse.chunker.norm.weight", model.chunker_norm.weight)
    add_f32("dpulse.coarse_init", model.coarse_init)

    # 4. Coarse context encoder layers
    for l, blk in enumerate(model.coarse_layers):
        p = f"dpulse.coarse.{l}."
        add_f32(p + "attn_norm.weight", blk.attn_norm.weight)
        add_mat(p + "wq.weight", blk.wq.weight)
        add_mat(p + "wk.weight", blk.wk.weight)
        add_mat(p + "wv.weight", blk.wv.weight)
        add_mat(p + "wo.weight", blk.wo.weight)
        add_f32(p + "q_norm.weight", blk.q_norm.weight)
        add_f32(p + "k_norm.weight", blk.k_norm.weight)
        add_f32(p + "ffn_norm.weight", blk.ffn_norm.weight)
        add_mat(p + "w_gate.weight", blk.w_gate.weight)
        add_mat(p + "w_up.weight", blk.w_up.weight)
        add_mat(p + "w_down.weight", blk.w_down.weight)

    # 5. Context converter
    add_f32("dpulse.conv.in_norm.weight", model.conv_in_norm.weight)
    add_mat("dpulse.conv.proj.weight", model.conv_proj.weight)
    add_f32("dpulse.conv.out_norm.weight", model.conv_out_norm.weight)
    add_f32("dpulse.coarse_attn_bias", model.coarse_attn_bias)

    # 6. Latent embedding predictor (RecGen; fused gate+up)
    add_f32("dpulse.lat.in_norm.weight", model.lat_in_norm.weight)
    add_mat("dpulse.lat.gu.weight", torch.cat([model.lat_gate.weight, model.lat_up.weight], dim=0))
    add_mat("dpulse.lat.down.weight", model.lat_down.weight)
    add_f32("dpulse.lat.slot_emb.weight", model.lat_slot_emb)
    add_f32("dpulse.eh_slot_bias", model.eh_slot_bias)

    # 7. Attention LoRA (fused QKV down + separate K,V,Q,O ups; pre-folded scale) + Parallel SwiGLU FFN Adapter
    add_mat("dpulse.lora.qkv.down.weight", torch.cat([
        model.lora_q.down.weight, model.lora_k.down.weight, model.lora_v.down.weight
    ], dim=0))
    add_mat("dpulse.lora.q.up.weight", model.lora_q.up.weight, scale=model.lora_q.scale)
    add_mat("dpulse.lora.k.up.weight", model.lora_k.up.weight, scale=model.lora_k.scale)
    add_mat("dpulse.lora.v.up.weight", model.lora_v.up.weight, scale=model.lora_v.scale)
    add_mat("dpulse.lora.o.down.weight", model.lora_o.down.weight)
    add_mat("dpulse.lora.o.up.weight", model.lora_o.up.weight, scale=model.lora_o.scale)
    add_f32("dpulse.lora.slot_gate", model.lora_slot_gate)

    add_mat("dpulse.ffn_ad.gu.weight", torch.cat([model.ffn_ad_gate.weight, model.ffn_ad_up.weight], dim=0))
    add_mat("dpulse.ffn_ad.down.weight", model.ffn_ad_down.weight)

    if d2t is not None:
        w.add_tensor("dpulse.d2t", np.ascontiguousarray(d2t, dtype=np.int32))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"Exported DPulse-v4 (MTP-Free Parallel-FFN) GGUF ({quant}) -> {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default="q4_0", choices=["q8_0", "q4_0", "f16", "f32"])
    ap.add_argument("--d2t-npy", default="")
    args = ap.parse_args()

    if args.ckpt:
        st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = DPulseConfig.from_dict(st["config"])
        model = DPulseAdapter(cfg)
        model.load_state_dict(st["model"])
    else:
        cfg = DPulseConfig()
        torch.manual_seed(42)
        model = DPulseAdapter(cfg)

    d2t = np.load(args.d2t_npy).astype(np.int32) if args.d2t_npy else None
    export_v3(model, args.out, quant=args.quant, d2t=d2t)


if __name__ == "__main__":
    main()
