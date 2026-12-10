"""Export trained DPulse adapter to engine-agnostic SafeTensors + JSON bundle.

Intended for direct loading by vLLM, SGLang, TensorRT-LLM, PyTorch, MLX, Candle,
or any custom speculative decoding runtime without requiring GGUF parsing.
Contains ONLY DPulse adapter weights (zero base model weights).
"""

import argparse
import json
import os
import pathlib
import sys
from typing import Optional
import numpy as np
import torch
from safetensors.torch import save_file

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dpulse.model import DPulseConfig, DPulseAdapter


def export_safetensors(
    model: DPulseAdapter,
    out_dir: str,
    dtype: str = "bf16",
    fused: bool = True,
    d2t: Optional[np.ndarray] = None,
):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = model.cfg
    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]

    tensors = {}

    def put_f32(name: str, t: torch.Tensor):
        tensors[name] = t.detach().cpu().float().contiguous()

    def put_mat(name: str, t: torch.Tensor, scale: float = 1.0):
        tensors[name] = (t.detach().cpu().float() * scale).to(dt).contiguous()

    # 1. Multi-scale target feature fusion
    put_f32("dpulse.fh.norm_0.weight", model.fh_norm_0.weight)
    put_f32("dpulse.fh.norm_1.weight", model.fh_norm_1.weight)
    put_f32("dpulse.fh.norm_h.weight", model.fh_norm_h.weight)
    put_f32("dpulse.fh.norm_res.weight", model.fh_norm_res.weight)
    put_mat("dpulse.fh.w0.weight", model.fh_w0.weight)
    put_mat("dpulse.fh.w1.weight", model.fh_w1.weight)
    put_mat("dpulse.fh.wh.weight", model.fh_wh.weight)
    put_mat("dpulse.fh.up.weight", model.fh_up.weight)

    # 2. Nonlinear Gated EH fusion
    put_f32("dpulse.eh.enorm.weight", model.eh_enorm.weight)
    put_f32("dpulse.eh.hnorm.weight", model.eh_hnorm.weight)
    put_mat("dpulse.eh.proj.weight", model.eh_proj.weight)
    put_f32("dpulse.eh.skip_e", model.eh_skip_e)
    put_f32("dpulse.eh.skip_h", model.eh_skip_h)
    put_f32("dpulse.eh.ff_norm.weight", model.eh_ff_norm.weight)
    if fused:
        put_mat("dpulse.eh.ff_gu.weight", torch.cat([model.eh_ff_gate.weight, model.eh_ff_up.weight], dim=0))
    else:
        put_mat("dpulse.eh.ff_gate.weight", model.eh_ff_gate.weight)
        put_mat("dpulse.eh.ff_up.weight", model.eh_ff_up.weight)
    put_mat("dpulse.eh.ff_down.weight", model.eh_ff_down.weight)

    # 3. Context chunker
    put_f32("dpulse.eh_down_norm.weight", model.eh_down_norm.weight)
    put_mat("dpulse.eh_down.weight", model.eh_down.weight)
    put_mat("dpulse.chunker.proj.weight", model.chunker_proj.weight)
    put_f32("dpulse.chunker.norm.weight", model.chunker_norm.weight)
    put_f32("dpulse.coarse_init", model.coarse_init)

    # 4. Coarse context encoder layers
    for l, blk in enumerate(model.coarse_layers):
        p = f"dpulse.coarse.{l}."
        put_f32(p + "attn_norm.weight", blk.attn_norm.weight)
        put_mat(p + "wq.weight", blk.wq.weight)
        put_mat(p + "wk.weight", blk.wk.weight)
        put_mat(p + "wv.weight", blk.wv.weight)
        put_mat(p + "wo.weight", blk.wo.weight)
        put_f32(p + "q_norm.weight", blk.q_norm.weight)
        put_f32(p + "k_norm.weight", blk.k_norm.weight)
        put_f32(p + "ffn_norm.weight", blk.ffn_norm.weight)
        put_mat(p + "w_gate.weight", blk.w_gate.weight)
        put_mat(p + "w_up.weight", blk.w_up.weight)
        put_mat(p + "w_down.weight", blk.w_down.weight)

    # 5. Context converter
    put_f32("dpulse.conv.in_norm.weight", model.conv_in_norm.weight)
    put_mat("dpulse.conv.proj.weight", model.conv_proj.weight)
    put_f32("dpulse.conv.out_norm.weight", model.conv_out_norm.weight)
    put_f32("dpulse.coarse_attn_bias", model.coarse_attn_bias)

    # 6. Latent embedding predictor (RecGen)
    put_f32("dpulse.lat.in_norm.weight", model.lat_in_norm.weight)
    if fused:
        put_mat("dpulse.lat.gu.weight", torch.cat([model.lat_gate.weight, model.lat_up.weight], dim=0))
    else:
        put_mat("dpulse.lat.gate.weight", model.lat_gate.weight)
        put_mat("dpulse.lat.up.weight", model.lat_up.weight)
    put_mat("dpulse.lat.down.weight", model.lat_down.weight)
    put_f32("dpulse.lat.slot_emb.weight", model.lat_slot_emb)
    put_f32("dpulse.eh_slot_bias", model.eh_slot_bias)

    # 7. Attention LoRA (pre-folded alpha/r into up weights) + Parallel SwiGLU FFN Adapter
    if fused:
        put_mat("dpulse.lora.qkv.down.weight", torch.cat([
            model.lora_q.down.weight, model.lora_k.down.weight, model.lora_v.down.weight
        ], dim=0))
    else:
        put_mat("dpulse.lora.q.down.weight", model.lora_q.down.weight)
        put_mat("dpulse.lora.k.down.weight", model.lora_k.down.weight)
        put_mat("dpulse.lora.v.down.weight", model.lora_v.down.weight)
    put_mat("dpulse.lora.q.up.weight", model.lora_q.up.weight, scale=model.lora_q.scale)
    put_mat("dpulse.lora.k.up.weight", model.lora_k.up.weight, scale=model.lora_k.scale)
    put_mat("dpulse.lora.v.up.weight", model.lora_v.up.weight, scale=model.lora_v.scale)
    put_mat("dpulse.lora.o.down.weight", model.lora_o.down.weight)
    put_mat("dpulse.lora.o.up.weight", model.lora_o.up.weight, scale=model.lora_o.scale)
    put_f32("dpulse.lora.slot_gate", model.lora_slot_gate)

    if fused:
        put_mat("dpulse.ffn_ad.gu.weight", torch.cat([model.ffn_ad_gate.weight, model.ffn_ad_up.weight], dim=0))
    else:
        put_mat("dpulse.ffn_ad.gate.weight", model.ffn_ad_gate.weight)
        put_mat("dpulse.ffn_ad.up.weight", model.ffn_ad_up.weight)
    put_mat("dpulse.ffn_ad.down.weight", model.ffn_ad_down.weight)

    if d2t is not None:
        d2t_arr = np.ascontiguousarray(d2t, dtype=np.int32)
        tensors["dpulse.d2t"] = torch.from_numpy(d2t_arr)
        np.save(out / "d2t.npy", d2t_arr)

    st_path = out / "dpulse_adapter.safetensors"
    save_file(tensors, str(st_path))

    meta = {
        "schema": "dpulse.adapter.v4",
        "format": "safetensors",
        "weight_dtype": dtype,
        "fused_projections": bool(fused),
        "lora_scale_prefolded": True,
        "d2t_size": int(len(d2t)) if d2t is not None else 0,
        "config": cfg.to_dict(),
        "target_hooks": {
            "tap_layer_inputs": list(cfg.tap_layers),
            "final_post_norm_hidden": True,
            "reused_target_layer": cfg.target_layer_idx,
            "requires_mtp_layer": False,
        },
        "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")} for k, v in tensors.items()},
    }
    cfg_path = out / "dpulse_config.json"
    cfg_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported DPulse-v4 SafeTensors ({dtype}, fused={fused}) -> {out} ({os.path.getsize(st_path)/1e6:.2f} MB)")
    return str(st_path), str(cfg_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--unfused", action="store_true")
    ap.add_argument("--d2t-npy", default="")
    args = ap.parse_args()

    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = DPulseConfig.from_dict(st["config"])
    model = DPulseAdapter(cfg)
    model.load_state_dict(st["model"])
    d2t = np.load(args.d2t_npy).astype(np.int32) if args.d2t_npy else None
    export_safetensors(model, args.out_dir, dtype=args.dtype, fused=not args.unfused, d2t=d2t)


if __name__ == "__main__":
    main()
