"""Model-Agnostic DPulse Adapter Trainer (MTP-Free, works on ANY HF CausalLM).

Supports Qwen2.5/3/3.5, Llama-3, Mistral, Gemma-2/3, DeepSeek, Phi-3/4, hybrid
GDN/Mamba+Attention models, and MoE models with ZERO MTP weights required.

Example (1x A100 80GB / 1x RTX Pro 6000 96GB / H100):
    python scripts/train_dpulse.py \\
        --model Qwen/Qwen3-8B \\
        --train-data data/train_onpolicy.jsonl \\
        --val-data data/val_onpolicy.jsonl \\
        --single-gpu --dtype bf16 \\
        --epochs 2 --lr 2.5e-4 --run-name dpulse_qwen3_8b
"""

import argparse
import json
import math
import pathlib
import random
import sys
import time
from typing import List, Tuple, Optional

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpulse.model import DPulseConfig, DPulseAdapter
from dpulse.teacher import GenericHFTeacher


def load_sequences(path: str, tok, max_len: int = 512) -> List[Tuple[str, List[int]]]:
    seqs: List[Tuple[str, List[int]]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            dom = obj.get("domain", "unk")
            if "tokens" in obj and isinstance(obj["tokens"], list) and len(obj["tokens"]) >= 24:
                ids = obj["tokens"][:max_len]
            else:
                text = obj.get("text")
                if not text:
                    text = obj.get("prompt", "") + obj.get("completion", "")
                ids = tok.encode(text, add_special_tokens=False)[:max_len]
            if len(ids) >= 24:
                seqs.append((dom, ids))
    return seqs


def sample_anchors(seq_len: int, n_anchors: int, k_draft: int, rng: random.Random, long_anchor_bias: bool = True) -> List[int]:
    max_p = seq_len - k_draft - 1
    if max_p <= 2:
        return []
    cand = list(range(2, max_p + 1))
    if len(cand) <= n_anchors:
        return cand
    if long_anchor_bias and max_p > 512:
        # Ensure strong gradient coverage on long-context coarse encoder positions (>512) while keeping short-context coverage
        long_cand = [p for p in cand if p > 512]
        short_cand = [p for p in cand if p <= 512]
        n_long = min(len(long_cand), max(n_anchors // 2, int(n_anchors * 0.65)))
        n_short = min(len(short_cand), n_anchors - n_long)
        chosen = rng.sample(long_cand, n_long) + rng.sample(short_cand, n_short)
        return sorted(chosen)
    return sorted(rng.sample(cand, n_anchors))


def compute_batch_loss(
    adapter: DPulseAdapter,
    teacher: GenericHFTeacher,
    ids_list: List[int],
    anchors: List[int],
    k_draft: int,
    slot_w: torch.Tensor,
    beta_emb: float,
    alpha_rec: float,
):
    dev = teacher.train_device
    ids = torch.tensor([ids_list], device=dev, dtype=torch.long)
    # Anchor-only lm_head: skip materializing [1, L, V] full logits -> ~2x faster & ~2GB less VRAM on 2K-4K & 27B!
    h_low, h_mid, h_high, emb = teacher.forward_hidden(ids)
    tdt = teacher.dtype
    h_low, h_mid, h_high, emb = h_low.to(tdt), h_mid.to(tdt), h_high.to(tdt), emb.to(tdt)

    h_preds, e_hats = adapter.forward_anchors(
        h_low, h_mid, h_high, emb, anchors, k_draft, teacher.tgt_blk, teacher.final_norm
    )

    anc_t = torch.tensor(anchors, device=dev, dtype=torch.long)
    lm_w = teacher.lm_head.weight.detach()
    draft_logits = F.linear(h_preds.to(lm_w.dtype), lm_w).float()  # [Na, K, V]

    kl_total = torch.tensor(0.0, device=dev)
    slot_accs = []
    for j in range(k_draft):
        t_pos = anc_t + j
        with torch.no_grad():
            t_log = F.linear(h_high[0, t_pos, :].to(lm_w.dtype), lm_w).float()
            t_prob = F.softmax(t_log, dim=-1)
            t_logp = F.log_softmax(t_log, dim=-1)
        d_logp = F.log_softmax(draft_logits[:, j, :], dim=-1)
        kl_j = (t_prob * (t_logp - d_logp)).sum(dim=-1).mean()
        kl_total = kl_total + slot_w[j] * kl_j
        with torch.no_grad():
            acc_j = (draft_logits[:, j, :].argmax(dim=-1) == t_log.argmax(dim=-1)).float().mean().item()
            slot_accs.append(acc_j)
    kl_loss = kl_total / slot_w.sum()

    # Fixed-norm embedding cosine/MSE alignment for RecGen latent embeddings (j >= 1)
    emb_loss = torch.tensor(0.0, device=dev)
    if k_draft > 1 and e_hats.shape[1] > 0:
        for j in range(1, k_draft):
            e_tgt = emb[0, anc_t + j, :].float()
            e_hat = e_hats[:, j - 1, :].float()
            e_tgt_n = F.rms_norm(e_tgt, (e_tgt.shape[-1],), eps=1e-6)
            e_hat_n = F.rms_norm(e_hat, (e_hat.shape[-1],), eps=1e-6)
            emb_loss = emb_loss + F.mse_loss(e_hat_n, e_tgt_n)
        emb_loss = emb_loss / (k_draft - 1)

    # Hidden state cosine alignment (RecGen stability)
    rec_loss = torch.tensor(0.0, device=dev)
    for j in range(k_draft):
        h_t = h_high[0, anc_t + j, :].float()
        h_p = h_preds[:, j, :].float()
        rec_loss = rec_loss + (1.0 - F.cosine_similarity(h_p, h_t, dim=-1)).mean()
    rec_loss = rec_loss / k_draft

    loss = kl_loss + beta_emb * emb_loss + alpha_rec * rec_loss
    return loss, kl_loss.item(), emb_loss.item(), rec_loss.item(), slot_accs


@torch.no_grad()
def evaluate(
    adapter: DPulseAdapter,
    teacher: GenericHFTeacher,
    val_seqs: List[Tuple[str, List[int]]],
    k_draft: int,
    n_anchors: int,
    slot_w: torch.Tensor,
):
    adapter.eval()
    rng = random.Random(12345)
    kls = []
    accs = [[] for _ in range(k_draft)]
    dom_accs = {}
    for dom, ids in val_seqs:
        anchors = sample_anchors(len(ids), n_anchors, k_draft, rng)
        if not anchors:
            continue
        with torch.amp.autocast("cuda", dtype=teacher.dtype, enabled=teacher.train_device.type == "cuda"):
            _, kl_v, _, _, sa = compute_batch_loss(
                adapter, teacher, ids, anchors, k_draft, slot_w, 0.0, 0.0
            )
        kls.append(kl_v)
        for j, a in enumerate(sa):
            accs[j].append(a)
        dom_accs.setdefault(dom, [[] for _ in range(k_draft)])
        for j, a in enumerate(sa):
            dom_accs[dom][j].append(a)
    adapter.train()

    avg_kl = sum(kls) / max(1, len(kls))
    avg_a = [sum(xs) / max(1, len(xs)) for xs in accs]
    # Geometric-chain expected accept length under independent-slot approx
    est_als = []
    for k in (2, 3, 4):
        al = 1.0
        prod = 1.0
        for j in range(min(k, len(avg_a))):
            prod *= avg_a[j]
            al += prod
        est_als.append(al)
    dom_str = " | ".join(
        f"{d}:" + "/".join(f"{sum(dom_accs[d][j])/max(1,len(dom_accs[d][j]))*100:.0f}" for j in range(min(3, k_draft))) + "%"
        for d in sorted(dom_accs.keys())
    )
    return avg_kl, avg_a, est_als, dom_str


def main():
    ap = argparse.ArgumentParser(description="Train a model-agnostic MTP-free DPulse draft adapter.")
    ap.add_argument("--model", "--teacher-snapshot", dest="model", required=True,
                    help="HF model ID or local snapshot directory (e.g. Qwen/Qwen3-8B, meta-llama/Llama-3.1-8B-Instruct)")
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--val-data", required=True)
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--run-name", default="dpulse_adapter")
    ap.add_argument("--target-layer", default="auto", help="Layer index to reuse, or 'auto' (last full-attention layer)")
    ap.add_argument("--tap-layers", default="auto", help="Two comma-separated tap layer indices, or 'auto'")
    ap.add_argument("--max-draft-k", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--n-anchors", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--beta-emb", type=float, default=2.0)
    ap.add_argument("--alpha-rec", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--slot-weights", default="1.6,1.4,0.8,0.4")
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--lora-r", type=int, default=0, help="Override Attention LoRA rank (0 = auto)")
    ap.add_argument("--lora-alpha", type=float, default=0.0, help="Override LoRA alpha (0 = r/2)")
    ap.add_argument("--ffn-adapt-dim", type=int, default=0, help="Override Parallel SwiGLU FFN dim (0 = auto)")
    ap.add_argument("--eh-ff-dim", type=int, default=0, help="Override EH SwiGLU dim (0 = auto)")
    ap.add_argument("--coarse-rope-theta", type=float, default=500000.0,
                    help="Coarse encoder RoPE base theta (500000.0 recommended for 2K-128K long context)")
    ap.add_argument("--local-win", type=int, default=0,
                    help="Override local sliding window W (0 = keep config default; e.g. 256 for long context)")
    ap.add_argument("--reset-coarse-bias", type=float, default=None,
                    help="If set (e.g. -1.0), re-initialize coarse_attn_bias even when warm-starting from --init-ckpt")
    ap.add_argument("--coarse-lr-mult", type=float, default=1.0,
                    help="Learning rate multiplier for coarse encoder / converter / coarse_attn_bias parameters")
    ap.add_argument("--single-gpu", action="store_true", help="Place teacher and adapter on cuda:0 (for 48-96GB GPUs)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--no-calibrate-skips", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tgt_layer = None if args.target_layer == "auto" else int(args.target_layer)
    tap_layers = None if args.tap_layers == "auto" else tuple(int(x) for x in args.tap_layers.split(","))

    teacher = GenericHFTeacher(
        args.model,
        single_gpu=args.single_gpu,
        dtype_str=args.dtype,
        target_layer_idx=tgt_layer,
        tap_layers=tap_layers,
    )

    train_seqs = load_sequences(args.train_data, teacher.tok, max_len=args.max_len)
    val_seqs = load_sequences(args.val_data, teacher.tok, max_len=args.max_len)
    print(f"[Data] train_seqs={len(train_seqs)}, val_seqs={len(val_seqs)}, max_len={args.max_len}", flush=True)
    if not train_seqs:
        raise RuntimeError(f"No valid training sequences (>=24 tokens) loaded from {args.train_data}")

    if not args.init_ckpt and not args.no_calibrate_skips:
        sample = torch.tensor([train_seqs[0][1][:128]], device=teacher.train_device, dtype=torch.long)
        teacher.calibrate_eh_skips(sample)

    cfg = teacher.dpulse_cfg
    cfg.max_draft_k = args.max_draft_k
    if args.lora_r > 0:
        cfg.lora_r_lat = args.lora_r
        cfg.lora_alpha = args.lora_alpha if args.lora_alpha > 0 else float(args.lora_r) * 0.5
    if args.ffn_adapt_dim > 0:
        cfg.ffn_adapt_dim = args.ffn_adapt_dim
    if args.eh_ff_dim > 0:
        cfg.eh_ff_dim = args.eh_ff_dim

    torch.manual_seed(args.seed)
    adapter_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    if args.init_ckpt:
        st = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        cfg = DPulseConfig.from_dict(st["config"])
        if args.coarse_rope_theta > 0:
            cfg.coarse_rope_theta = args.coarse_rope_theta
        if args.local_win > 0:
            cfg.local_win = args.local_win
        adapter = DPulseAdapter(cfg).to(device=teacher.train_device, dtype=torch.float32)
        adapter.load_state_dict(st["model"])
        if args.reset_coarse_bias is not None:
            with torch.no_grad():
                adapter.coarse_attn_bias.fill_(float(args.reset_coarse_bias))
        print(
            f"[Init] Warm-started from {args.init_ckpt} (W={cfg.local_win}, "
            f"coarse_rope_theta={cfg.coarse_rope_theta}, coarse_bias={adapter.coarse_attn_bias.mean().item():.2f})",
            flush=True,
        )
    else:
        if args.coarse_rope_theta > 0:
            cfg.coarse_rope_theta = args.coarse_rope_theta
        if args.local_win > 0:
            cfg.local_win = args.local_win
        if args.reset_coarse_bias is not None:
            cfg.coarse_attn_bias_init = float(args.reset_coarse_bias)
        adapter = DPulseAdapter(cfg).to(device=teacher.train_device, dtype=torch.float32)

    n_params = sum(p.numel() for p in adapter.parameters())
    print(f"[Model] {args.run_name}: {n_params/1e6:.2f}M trainable params (MTP-FREE, reusing blk.{cfg.target_layer_idx})", flush=True)

    sw_list = [float(x) for x in args.slot_weights.split(",")][: args.max_draft_k]
    while len(sw_list) < args.max_draft_k:
        sw_list.append(sw_list[-1] * 0.6)
    slot_w = torch.tensor(sw_list, device=teacher.train_device, dtype=torch.float32)

    coarse_prefixes = ("eh_down", "chunker", "coarse_", "conv_")
    coarse_params, base_params = [], []
    for n, p in adapter.named_parameters():
        if not p.requires_grad:
            continue
        if any(n.startswith(pre) for pre in coarse_prefixes):
            coarse_params.append(p)
        else:
            base_params.append(p)
    param_groups = [
        {"params": base_params, "lr": args.lr, "lr_mult": 1.0},
        {"params": coarse_params, "lr": args.lr * args.coarse_lr_mult, "lr_mult": args.coarse_lr_mult},
    ]
    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    use_scaler = (args.dtype == "fp16")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    total_steps = max(1, (len(train_seqs) * args.epochs) // args.grad_accum)
    warmup_steps = max(20, int(0.05 * total_steps))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    def save_ckpt(name: str, step: int, val_kl: float):
        torch.save(
            {"config": cfg.to_dict(), "model": {k: v.detach().cpu() for k, v in adapter.state_dict().items()}, "step": step, "val_kl": val_kl},
            out_dir / f"{args.run_name}_{name}.pt",
        )

    best_kl = 1e9
    best_k2 = 0.0
    if val_seqs:
        vkl, va, vals, dstr = evaluate(adapter, teacher, val_seqs, args.max_draft_k, args.n_anchors, slot_w)
        print(f"[Val step=0] kl={vkl:.4f} accs={[round(x*100,1) for x in va]} est_al(K2/3/4)={vals[0]:.2f}/{vals[1]:.2f}/{vals[2]:.2f} | {dstr}", flush=True)
        best_kl, best_k2 = vkl, vals[0]

    rng = random.Random(args.seed)
    t_start = time.time()
    step = 0
    opt.zero_grad(set_to_none=True)

    for ep in range(1, args.epochs + 1):
        order = list(range(len(train_seqs)))
        rng.shuffle(order)
        accum = 0
        kl_acc = emb_acc = rec_acc = 0.0
        acc_sum = [0.0] * args.max_draft_k

        for idx in order:
            _, ids = train_seqs[idx]
            anchors = sample_anchors(len(ids), args.n_anchors, args.max_draft_k, rng)
            if not anchors:
                continue

            with torch.amp.autocast("cuda", dtype=adapter_dtype, enabled=teacher.train_device.type == "cuda"):
                loss, kl_v, emb_v, rec_v, sa = compute_batch_loss(
                    adapter, teacher, ids, anchors, args.max_draft_k, slot_w, args.beta_emb, args.alpha_rec
                )
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                accum = 0
                continue

            scaled = loss / args.grad_accum
            if use_scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            kl_acc += kl_v
            emb_acc += emb_v
            rec_acc += rec_v
            for j, a in enumerate(sa):
                acc_sum[j] += a
            accum += 1

            if accum >= args.grad_accum:
                step += 1
                lr_now = get_lr(step)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now * pg.get("lr_mult", 1.0)
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                if use_scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)

                if step == 1 or step % 10 == 0:
                    avg_sa = [round(x / accum * 100, 1) for x in acc_sum]
                    print(
                        f"[ep={ep}/{args.epochs} step={step}/{total_steps}] lr={lr_now:.2e} "
                        f"kl={kl_acc/accum:.4f} emb={emb_acc/accum:.4f} rec={rec_acc/accum:.4f} "
                        f"train_acc={avg_sa} elapsed={(time.time()-t_start)/60:.1f}m",
                        flush=True,
                    )

                accum = 0
                kl_acc = emb_acc = rec_acc = 0.0
                acc_sum = [0.0] * args.max_draft_k

                if val_seqs and step % args.eval_every == 0:
                    vkl, va, vals, dstr = evaluate(adapter, teacher, val_seqs, args.max_draft_k, args.n_anchors, slot_w)
                    print(f"[Val step={step}] kl={vkl:.4f} accs={[round(x*100,1) for x in va]} est_al(K2/3/4)={vals[0]:.2f}/{vals[1]:.2f}/{vals[2]:.2f} | {dstr}", flush=True)
                    save_ckpt("latest", step, vkl)
                    if vkl < best_kl:
                        best_kl = vkl
                        save_ckpt("best", step, vkl)
                    if vals[0] > best_k2:
                        best_k2 = vals[0]
                        save_ckpt("best_k2", step, vkl)

    save_ckpt("final", step, best_kl)
    teacher.close()
    print(f"[Done] Saved final checkpoint to {out_dir / f'{args.run_name}_final.pt'}", flush=True)


if __name__ == "__main__":
    main()
