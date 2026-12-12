"""Fixed-Bucket, Zero-Recompile TPU (torch_xla) DPulse Trainer with Full Drive Auto-Resume.

Designed for Google Colab TPU v6e-1 (32 GB HBM3e, ~918 TFLOPS BF16) with Qwen3.5-9B (~18 GB BF16):
  - Strictly static sequence buckets L in {512, 1024, 2048, 3072} with matched batch sizes
    (B = {512: 8, 1024: 4, 2048: 2, 3072: 1}) -> XLA compiles ONLY 4 graphs total!
  - Fixed n_anchors per sequence (pads with replacement only for ultra-short sequences)
  - Passes full fixed-bucket [1, bucket_L, D] slice into DPulseAdapter.forward_anchors()
    (100% mathematically identical because all anchors < L_i & all attention is strictly causal,
    while eliminating ALL dynamic-shape XLA recompilations!)
  - XLA-safe fused CE KL distillation (exact KL & gradients, 4x lower peak logit HBM)
  - Full resumable checkpointing (resume_state.pt: adapter + optimizer + epoch + batch_idx + step)
    every --eval-every steps -> survives 12h Colab session disconnects with ZERO lost CU!
  - Supports warm-start from SafeTensors bundle (e.g. HF Kinoyu-ai/DPulse qwen3.5-9b/safetensors-bf16)
    or .pt checkpoint on Session 1, and auto-resumes from resume_state.pt on Session 2+.
"""

import argparse
import json
import math
import pathlib
import random
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
_COLAB_DIR = pathlib.Path(__file__).resolve().parent
for _p in (str(ROOT), str(_COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dpulse.model import DPulseConfig, DPulseAdapter
from dpulse.teacher import GenericHFTeacher
from scripts.train_dpulse import load_sequences, load_warm_start
from hf_sync import sync_files

try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    _HAS_XLA = True
except ImportError:
    torch_xla = None
    xm = None
    _HAS_XLA = False


def xla_sync():
    if _HAS_XLA:
        if hasattr(torch_xla, "sync"):
            torch_xla.sync()
        else:
            xm.mark_step()


def get_device(device_str: str) -> torch.device:
    if device_str == "tpu" or (device_str == "auto" and _HAS_XLA):
        if not _HAS_XLA:
            raise RuntimeError("torch_xla is not installed. Select a TPU runtime in Colab.")
        return torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
    if device_str == "cuda" or (device_str == "auto" and torch.cuda.is_available()):
        return torch.device("cuda:0")
    return torch.device("cpu")


def autocast_ctx(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=dtype)
    if device.type == "xla":
        return torch.amp.autocast("xla", dtype=torch.bfloat16)
    return torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=(dtype == torch.bfloat16))


def rms_norm_xla_safe(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def sample_fixed_anchors(seq_len: int, n_anchors: int, k_draft: int, rng: random.Random, long_anchor_bias: bool = True) -> List[int]:
    """Always returns EXACTLY n_anchors positions in [2, seq_len - k_draft - 1] so XLA tensor shapes stay static."""
    max_p = seq_len - k_draft - 1
    if max_p <= 2:
        return []
    cand = list(range(2, max_p + 1))
    if len(cand) < n_anchors:
        # Rare short sequence: pad with replacement so shape is strictly [n_anchors]
        return sorted(cand + rng.choices(cand, k=n_anchors - len(cand)))
    if long_anchor_bias and max_p > 512:
        long_cand = [p for p in cand if p > 512]
        short_cand = [p for p in cand if p <= 512]
        n_long = min(len(long_cand), max(n_anchors // 2, int(n_anchors * 0.65)))
        n_short = min(len(short_cand), n_anchors - n_long)
        chosen = rng.sample(long_cand, n_long) + rng.sample(short_cand, n_short)
        return sorted(chosen)
    return sorted(rng.sample(cand, n_anchors))


def parse_bucket_spec(spec: str) -> List[Tuple[int, int]]:
    """Parse '512:8,1024:4,2048:2,3072:1' -> sorted list of (bucket_len, batch_size)."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        l_s, b_s = part.split(":")
        out.append((int(l_s), int(b_s)))
    return sorted(out, key=lambda x: x[0])


def build_static_bucket_batches(
    seqs: List[Tuple[str, List[int]]],
    buckets: List[Tuple[int, int]],
    rng: random.Random,
) -> List[Tuple[int, int, List[int]]]:
    """Group sequence indices into strictly static (bucket_len, batch_size, idxs) batches and shuffle globally."""
    by_bucket: Dict[int, List[int]] = {bl: [] for bl, _ in buckets}
    max_bl = buckets[-1][0]
    for idx, (_, ids) in enumerate(seqs):
        L = len(ids)
        placed = False
        for bl, _ in buckets:
            if L <= bl:
                by_bucket[bl].append(idx)
                placed = True
                break
        if not placed:
            by_bucket[max_bl].append(idx)

    bs_map = dict(buckets)
    batches: List[Tuple[int, int, List[int]]] = []
    for bl, idxs in by_bucket.items():
        if not idxs:
            continue
        rng.shuffle(idxs)
        bs = bs_map[bl]
        for i in range(0, len(idxs), bs):
            chunk = idxs[i : i + bs]
            # Pad partial tail batch with random samples from same bucket so shape [bs, bl] is 100% static
            if len(chunk) < bs:
                chunk = chunk + rng.choices(idxs, k=bs - len(chunk))
            batches.append((bl, bs, chunk))
    rng.shuffle(batches)
    return batches


def compute_loss_static(
    adapter: DPulseAdapter,
    teacher: GenericHFTeacher,
    h_low: torch.Tensor,
    h_mid: torch.Tensor,
    h_high: torch.Tensor,
    emb: torch.Tensor,
    anchors: List[int],
    k_draft: int,
    slot_w: torch.Tensor,
    beta_emb: float,
    alpha_rec: float,
):
    """Static-shape loss over fixed [1, bucket_L, D] hidden states & fixed [Na] anchors (returns device tensors)."""
    dev = teacher.train_device
    tdt = teacher.dtype
    if h_low.dtype != tdt:
        h_low, h_mid, h_high, emb = h_low.to(tdt), h_mid.to(tdt), h_high.to(tdt), emb.to(tdt)

    h_preds, e_hats = adapter.forward_anchors(
        h_low, h_mid, h_high, emb, anchors, k_draft, teacher.tgt_blk, teacher.final_norm
    )

    anc_t = torch.tensor(anchors, device=dev, dtype=torch.long)
    lm_w = teacher.lm_head.weight.detach()

    kl_total = torch.zeros((), device=dev, dtype=torch.float32)
    slot_accs = []
    for j in range(k_draft):
        t_pos = anc_t + j
        with torch.no_grad():
            t_log = F.linear(h_high[0, t_pos, :].to(lm_w.dtype), lm_w).float()
            t_logp = F.log_softmax(t_log, dim=-1)
            t_prob = t_logp.exp()
            t_ent = -(t_prob * t_logp).sum(dim=-1).mean()
            t_top1 = t_log.argmax(dim=-1)
            del t_log, t_logp
        d_log = F.linear(h_preds[:, j, :].to(lm_w.dtype), lm_w).float()
        kl_j = F.cross_entropy(d_log, t_prob) - t_ent
        kl_total = kl_total + slot_w[j] * kl_j
        with torch.no_grad():
            slot_accs.append((d_log.argmax(dim=-1) == t_top1).float().mean())
        del d_log, t_prob
    kl_loss = kl_total / slot_w.sum()

    emb_loss = torch.zeros((), device=dev, dtype=torch.float32)
    if k_draft > 1 and e_hats.shape[1] > 0:
        for j in range(1, k_draft):
            e_tgt = rms_norm_xla_safe(emb[0, anc_t + j, :])
            e_hat = rms_norm_xla_safe(e_hats[:, j - 1, :])
            emb_loss = emb_loss + F.mse_loss(e_hat, e_tgt)
        emb_loss = emb_loss / (k_draft - 1)

    rec_loss = torch.zeros((), device=dev, dtype=torch.float32)
    for j in range(k_draft):
        h_t = h_high[0, anc_t + j, :].float()
        h_p = h_preds[:, j, :].float()
        rec_loss = rec_loss + (1.0 - F.cosine_similarity(h_p, h_t, dim=-1)).mean()
    rec_loss = rec_loss / k_draft

    loss = kl_loss + beta_emb * emb_loss + alpha_rec * rec_loss
    return loss, kl_loss.detach(), emb_loss.detach(), rec_loss.detach(), slot_accs


@torch.no_grad()
def evaluate_static(
    adapter: DPulseAdapter,
    teacher: GenericHFTeacher,
    val_seqs: List[Tuple[str, List[int]]],
    buckets: List[Tuple[int, int]],
    k_draft: int,
    n_anchors: int,
    slot_w: torch.Tensor,
):
    adapter.eval()
    dev = teacher.train_device
    is_xla = (dev.type == "xla")
    pad_id = teacher.tok.pad_token_id if teacher.tok.pad_token_id is not None else 0
    rng = random.Random(12345)
    val_anchors = [sample_fixed_anchors(len(ids), n_anchors, k_draft, rng) for _, ids in val_seqs]
    valid = [(i, val_seqs[i][0], val_seqs[i][1], val_anchors[i]) for i in range(len(val_seqs)) if val_anchors[i]]

    kls = []
    accs = [[] for _ in range(k_draft)]
    dom_accs: Dict[str, List[List[float]]] = {}

    # Run validation in the same static buckets to reuse compiled XLA graphs!
    max_bl = buckets[-1][0]
    bs_map = dict(buckets)
    by_b: Dict[int, list] = {bl: [] for bl, _ in buckets}
    for row in valid:
        L = len(row[2])
        placed = False
        for bl, _ in buckets:
            if L <= bl:
                by_b[bl].append(row)
                placed = True
                break
        if not placed:
            by_b[max_bl].append(row)

    for bl, rows in by_b.items():
        if not rows:
            continue
        bs = bs_map[bl]
        for start in range(0, len(rows), bs):
            chunk = rows[start : start + bs]
            real_n = len(chunk)
            padded = chunk + [chunk[-1]] * (bs - real_n)
            ids_b = torch.full((bs, bl), pad_id, device=dev, dtype=torch.long)
            mask_b = torch.zeros((bs, bl), device=dev, dtype=torch.long)
            for b_i, (_, _, ids, _) in enumerate(padded):
                L = min(len(ids), bl)
                ids_b[b_i, :L] = torch.tensor(ids[:L], device=dev, dtype=torch.long)
                mask_b[b_i, :L] = 1
            hl_b, hm_b, hh_b, emb_b = teacher.forward_hidden(ids_b, attention_mask=mask_b)
            if is_xla:
                xla_sync()
            for b_i in range(real_n):
                _, dom, _, anc = chunk[b_i]
                with autocast_ctx(dev, teacher.dtype):
                    _, kl_t, _, _, sa_t = compute_loss_static(
                        adapter, teacher,
                        hl_b[b_i : b_i + 1], hm_b[b_i : b_i + 1], hh_b[b_i : b_i + 1], emb_b[b_i : b_i + 1],
                        anc, k_draft, slot_w, 0.0, 0.0,
                    )
                if is_xla:
                    xla_sync()
                kls.append(float(kl_t.item()))
                dom_accs.setdefault(dom, [[] for _ in range(k_draft)])
                for j, a in enumerate(sa_t):
                    v = float(a.item())
                    accs[j].append(v)
                    dom_accs[dom][j].append(v)
            del hl_b, hm_b, hh_b, emb_b

    adapter.train()
    avg_kl = sum(kls) / max(1, len(kls))
    avg_a = [sum(xs) / max(1, len(xs)) for xs in accs]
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
    ap = argparse.ArgumentParser(description="Static-bucket TPU (torch_xla) DPulse trainer with full auto-resume.")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--val-data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-name", default="dpulse_qwen35_9b_tpu")
    ap.add_argument("--device", default="auto", choices=["auto", "tpu", "cuda", "cpu"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--buckets", default="512:8,1024:4,2048:2,3072:1",
                    help="Fixed XLA buckets as 'L:B,...' (keeps HBM <= 28GB on TPU v6e-1 32GB)")
    ap.add_argument("--max-draft-k", type=int, default=4)
    ap.add_argument("--n-anchors", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--min-lr", type=float, default=5.0e-6)
    ap.add_argument("--beta-emb", type=float, default=2.0)
    ap.add_argument("--alpha-rec", type=float, default=0.5)
    ap.add_argument("--slot-weights", default="1.6,1.4,0.8,0.4")
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--local-win", type=int, default=256)
    ap.add_argument("--coarse-rope-theta", type=float, default=500000.0)
    ap.add_argument("--coarse-lr-mult", type=float, default=2.0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--init-ckpt", default="", help="Warm-start .pt or SafeTensors directory (used only if no resume_state.pt)")
    ap.add_argument("--max-hours", type=float, default=0.0, help="Gracefully save & exit after N hours (0 = unlimited)")
    ap.add_argument("--hf-sync-repo", default="", help="Optional private HF dataset repo to sync checkpoints/resume state")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = get_device(args.device)
    is_xla = (device.type == "xla")
    buckets = parse_bucket_spec(args.buckets)
    max_len = buckets[-1][0]

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = out_dir / f"{args.run_name}_resume_state.pt"

    teacher = GenericHFTeacher(
        args.model,
        single_gpu=(device.type == "cuda"),
        dtype_str=args.dtype,
        device=device if is_xla else None,
    )
    train_seqs = load_sequences(args.train_data, teacher.tok, max_len=max_len)
    val_seqs = load_sequences(args.val_data, teacher.tok, max_len=max_len)
    print(f"[TPU-Train] device={device}, train={len(train_seqs)}, val={len(val_seqs)}, buckets={buckets}", flush=True)
    if not train_seqs:
        raise RuntimeError(f"No valid training sequences loaded from {args.train_data}")

    # Initialize or warm-start adapter
    torch.manual_seed(args.seed)
    resume_state = None
    if resume_path.is_file():
        resume_state = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        cfg = DPulseConfig.from_dict(resume_state["config"])
        adapter = DPulseAdapter(cfg).to(device=teacher.train_device, dtype=torch.float32)
        adapter.load_state_dict(resume_state["model"])
        print(
            f"[Resume] Loaded full state from {resume_path} "
            f"(ep={resume_state['epoch']}, batch_idx={resume_state['batch_idx']}, step={resume_state['step']}, best_kl={resume_state['best_kl']:.4f})",
            flush=True,
        )
    elif args.init_ckpt:
        cfg_dict, sd = load_warm_start(args.init_ckpt)
        cfg = DPulseConfig.from_dict(cfg_dict)
        if args.coarse_rope_theta > 0:
            cfg.coarse_rope_theta = args.coarse_rope_theta
        if args.local_win > 0:
            cfg.local_win = args.local_win
        adapter = DPulseAdapter(cfg).to(device=teacher.train_device, dtype=torch.float32)
        adapter.load_state_dict(sd)
        print(f"[Init] Warm-started from {args.init_ckpt} (W={cfg.local_win}, theta={cfg.coarse_rope_theta})", flush=True)
    else:
        sample = torch.tensor([train_seqs[0][1][:128]], device=teacher.train_device, dtype=torch.long)
        teacher.calibrate_eh_skips(sample)
        cfg = teacher.dpulse_cfg
        cfg.max_draft_k = args.max_draft_k
        cfg.local_win = args.local_win
        cfg.coarse_rope_theta = args.coarse_rope_theta
        adapter = DPulseAdapter(cfg).to(device=teacher.train_device, dtype=torch.float32)

    n_params = sum(p.numel() for p in adapter.parameters())
    print(f"[Model] {args.run_name}: {n_params/1e6:.2f}M trainable params (reusing blk.{cfg.target_layer_idx})", flush=True)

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
    # Standard AdamW (never fused=True on XLA)
    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    # Pre-estimate total steps across epochs
    sample_batches = build_static_bucket_batches(train_seqs, buckets, random.Random(args.seed))
    seqs_per_epoch = sum(bs for _, bs, _ in sample_batches)
    total_steps = max(1, (seqs_per_epoch * args.epochs) // args.grad_accum)
    warmup_steps = max(20, int(0.05 * total_steps))

    def get_lr(s: int) -> float:
        if s < warmup_steps:
            return args.lr * (s + 1) / warmup_steps
        prog = min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    def save_ckpt(name: str, step_now: int, val_kl: float):
        if is_xla:
            xla_sync()
        tmp = out_dir / f"{args.run_name}_{name}.pt.tmp"
        dst = out_dir / f"{args.run_name}_{name}.pt"
        torch.save(
            {
                "config": cfg.to_dict(),
                "model": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                "step": step_now,
                "val_kl": val_kl,
            },
            str(tmp),
        )
        tmp.replace(dst)

    def save_resume(ep_now: int, batch_idx_now: int, step_now: int, best_kl_now: float, best_k2_now: float):
        if is_xla:
            xla_sync()
        tmp = out_dir / f"{args.run_name}_resume_state.pt.tmp"
        # Move optimizer state tensors to CPU safely for Drive persistence
        opt_sd = opt.state_dict()
        cpu_opt_state = {}
        for k, v in opt_sd["state"].items():
            cpu_opt_state[k] = {sk: (sv.detach().cpu() if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
        opt_sd["state"] = cpu_opt_state
        torch.save(
            {
                "config": cfg.to_dict(),
                "model": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                "optimizer": opt_sd,
                "epoch": ep_now,
                "batch_idx": batch_idx_now,
                "step": step_now,
                "best_kl": best_kl_now,
                "best_k2": best_k2_now,
            },
            str(tmp),
        )
        tmp.replace(resume_path)
        if args.hf_sync_repo:
            work_root = out_dir.parent
            cand_names = [
                f"{args.run_name}_resume_state.pt",
                f"{args.run_name}_latest.pt",
                f"{args.run_name}_best.pt",
                f"{args.run_name}_best_k2.pt",
                f"{args.run_name}_final.pt",
            ]
            rels = [str((out_dir / fn).relative_to(work_root)) for fn in cand_names if (out_dir / fn).is_file()]
            sync_files(args.hf_sync_repo, work_root, rels, f"train ep={ep_now} step={step_now} best_kl={best_kl_now:.4f}")

    start_ep = 1
    start_bidx = 0
    step = 0
    best_kl = 1e9
    best_k2 = 0.0
    if resume_state is not None:
        opt.load_state_dict(resume_state["optimizer"])
        start_ep = int(resume_state["epoch"])
        start_bidx = int(resume_state["batch_idx"])
        step = int(resume_state["step"])
        best_kl = float(resume_state["best_kl"])
        best_k2 = float(resume_state["best_k2"])
        del resume_state
    elif val_seqs:
        vkl, va, vals, dstr = evaluate_static(adapter, teacher, val_seqs, buckets, args.max_draft_k, args.n_anchors, slot_w)
        print(f"[Val step=0] kl={vkl:.4f} accs={[round(x*100,1) for x in va]} est_al(K2/3/4)={vals[0]:.2f}/{vals[1]:.2f}/{vals[2]:.2f} | {dstr}", flush=True)
        best_kl, best_k2 = vkl, vals[0]

    pad_id = teacher.tok.pad_token_id if teacher.tok.pad_token_id is not None else 0
    dev = teacher.train_device
    t_start = time.time()
    t_deadline = (t_start + args.max_hours * 3600.0) if args.max_hours > 0 else 0.0
    opt.zero_grad(set_to_none=True)

    for ep in range(start_ep, args.epochs + 1):
        ep_rng = random.Random(args.seed + ep * 1009)
        batches = build_static_bucket_batches(train_seqs, buckets, ep_rng)
        anc_rng = random.Random(args.seed + ep * 7919)

        accum = 0
        kl_acc = torch.zeros((), device=dev)
        emb_acc = torch.zeros((), device=dev)
        rec_acc = torch.zeros((), device=dev)
        acc_sum = [torch.zeros((), device=dev) for _ in range(args.max_draft_k)]

        for b_idx, (bl, bs, idxs) in enumerate(batches):
            if ep == start_ep and b_idx < start_bidx:
                continue
            if t_deadline > 0 and time.time() >= t_deadline:
                print(f"[TPU-Train] Reached max_hours at ep={ep}, batch={b_idx}, step={step}; saving resume state.", flush=True)
                save_resume(ep, b_idx, step, best_kl, best_k2)
                return

            # Build fixed-shape [bs, bl] teacher input
            ids_b = torch.full((bs, bl), pad_id, device=dev, dtype=torch.long)
            mask_b = torch.zeros((bs, bl), device=dev, dtype=torch.long)
            b_anchors = []
            for i, s_idx in enumerate(idxs):
                ids = train_seqs[s_idx][1]
                L = min(len(ids), bl)
                ids_b[i, :L] = torch.tensor(ids[:L], device=dev, dtype=torch.long)
                mask_b[i, :L] = 1
                b_anchors.append(sample_fixed_anchors(L, args.n_anchors, args.max_draft_k, anc_rng))

            hl_b, hm_b, hh_b, emb_b = teacher.forward_hidden(ids_b, attention_mask=mask_b)
            if is_xla:
                xla_sync()

            for i in range(bs):
                anc = b_anchors[i]
                if not anc:
                    continue
                with autocast_ctx(dev, teacher.dtype):
                    loss, kl_t, emb_t, rec_t, sa_t = compute_loss_static(
                        adapter, teacher,
                        hl_b[i : i + 1], hm_b[i : i + 1], hh_b[i : i + 1], emb_b[i : i + 1],
                        anc, args.max_draft_k, slot_w, args.beta_emb, args.alpha_rec,
                    )

                (loss / args.grad_accum).backward()
                kl_acc = kl_acc + kl_t
                emb_acc = emb_acc + emb_t
                rec_acc = rec_acc + rec_t
                for j, a in enumerate(sa_t):
                    acc_sum[j] = acc_sum[j] + a
                accum += 1
                if is_xla:
                    xla_sync()

                if accum >= args.grad_accum:
                    step += 1
                    lr_now = get_lr(step)
                    for pg in opt.param_groups:
                        pg["lr"] = lr_now * pg.get("lr_mult", 1.0)
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if is_xla:
                        xla_sync()

                    if step == 1 or step % 10 == 0:
                        kl_v = float(kl_acc.item()) / accum
                        emb_v = float(emb_acc.item()) / accum
                        rec_v = float(rec_acc.item()) / accum
                        avg_sa = [round(float(x.item()) / accum * 100.0, 1) for x in acc_sum]
                        print(
                            f"[ep={ep}/{args.epochs} step={step}/{total_steps} L={bl}] lr={lr_now:.2e} "
                            f"kl={kl_v:.4f} emb={emb_v:.4f} rec={rec_v:.4f} "
                            f"train_acc={avg_sa} elapsed={(time.time()-t_start)/60:.1f}m",
                            flush=True,
                        )

                    accum = 0
                    kl_acc = torch.zeros((), device=dev)
                    emb_acc = torch.zeros((), device=dev)
                    rec_acc = torch.zeros((), device=dev)
                    acc_sum = [torch.zeros((), device=dev) for _ in range(args.max_draft_k)]

                    if val_seqs and step % args.eval_every == 0:
                        vkl, va, vals, dstr = evaluate_static(
                            adapter, teacher, val_seqs, buckets, args.max_draft_k, args.n_anchors, slot_w
                        )
                        print(
                            f"[Val step={step}] kl={vkl:.4f} accs={[round(x*100,1) for x in va]} "
                            f"est_al(K2/3/4)={vals[0]:.2f}/{vals[1]:.2f}/{vals[2]:.2f} | {dstr}",
                            flush=True,
                        )
                        save_ckpt("latest", step, vkl)
                        if vkl < best_kl:
                            best_kl = vkl
                            save_ckpt("best", step, vkl)
                        if vals[0] > best_k2:
                            best_k2 = vals[0]
                            save_ckpt("best_k2", step, vkl)
                        save_resume(ep, b_idx + 1, step, best_kl, best_k2)

            del hl_b, hm_b, hh_b, emb_b

        start_bidx = 0
        save_resume(ep + 1, 0, step, best_kl, best_k2)

    save_ckpt("final", step, best_kl)
    if args.hf_sync_repo:
        work_root = out_dir.parent
        cand_names = [
            f"{args.run_name}_final.pt",
            f"{args.run_name}_best.pt",
            f"{args.run_name}_best_k2.pt",
            f"{args.run_name}_latest.pt",
        ]
        rels = [str((out_dir / fn).relative_to(work_root)) for fn in cand_names if (out_dir / fn).is_file()]
        sync_files(args.hf_sync_repo, work_root, rels, f"train final step={step} best_kl={best_kl:.4f}")
    teacher.close()
    print(f"[Done] Saved final checkpoint to {out_dir / f'{args.run_name}_final.pt'} (best_kl={best_kl:.4f}, best_k2={best_k2:.2f})", flush=True)


if __name__ == "__main__":
    main()
