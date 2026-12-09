"""Train DPulse-v2 (Hierarchical Context + Recursive Latent Top-Down Adapter over shared frozen Qwen3.5 blk.32)."""

import argparse, glob, json, math, os, random, sys, time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
import transformers.models.qwen3_5.modeling_qwen3_5 as q35

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dpulse.model import DPulseV2Config, DPulseV2Adapter


class Qwen35TeacherWithMTP:
    def __init__(self, snap_dir: str):
        self.cfg = AutoConfig.from_pretrained(snap_dir)
        self.tcfg = self.cfg.text_config
        self.tok = AutoTokenizer.from_pretrained(snap_dir)

        t0 = time.time()
        with torch.device("meta"):
            self.lm = q35.Qwen3_5TextModel(self.tcfg)
            self.lm_head = nn.Linear(self.tcfg.hidden_size, self.tcfg.vocab_size, bias=False)
            self.mtp_blk = q35.Qwen3_5DecoderLayer(self.tcfg, layer_idx=3)
            self.mtp_fc = nn.Linear(self.tcfg.hidden_size * 2, self.tcfg.hidden_size, bias=False)
            self.mtp_enorm = q35.Qwen3_5RMSNorm(self.tcfg.hidden_size, eps=self.tcfg.rms_norm_eps)
            self.mtp_hnorm = q35.Qwen3_5RMSNorm(self.tcfg.hidden_size, eps=self.tcfg.rms_norm_eps)
            self.mtp_norm = q35.Qwen3_5RMSNorm(self.tcfg.hidden_size, eps=self.tcfg.rms_norm_eps)

        self.lm = self.lm.to_empty(device="cpu")
        self.lm_head = self.lm_head.to_empty(device="cpu")
        self.mtp_blk = self.mtp_blk.to_empty(device="cpu")
        self.mtp_fc = self.mtp_fc.to_empty(device="cpu")
        self.mtp_enorm = self.mtp_enorm.to_empty(device="cpu")
        self.mtp_hnorm = self.mtp_hnorm.to_empty(device="cpu")
        self.mtp_norm = self.mtp_norm.to_empty(device="cpu")

        self.lm.embed_tokens.to("cuda:0", dtype=torch.float16)
        for i in range(18):
            self.lm.layers[i].to("cuda:0", dtype=torch.float16)
        for i in range(18, 32):
            self.lm.layers[i].to("cuda:1", dtype=torch.float16)
        self.lm.norm.to("cuda:1", dtype=torch.float16)
        self.lm_head.to("cuda:1", dtype=torch.float16)
        for m in (self.mtp_blk, self.mtp_fc, self.mtp_enorm, self.mtp_hnorm, self.mtp_norm):
            m.to("cuda:1", dtype=torch.float16)

        mtp_map = {
            "mtp.fc.weight": self.mtp_fc.weight,
            "mtp.pre_fc_norm_embedding.weight": self.mtp_enorm.weight,
            "mtp.pre_fc_norm_hidden.weight": self.mtp_hnorm.weight,
            "mtp.norm.weight": self.mtp_norm.weight,
        }
        for name, p in self.mtp_blk.named_parameters():
            mtp_map["mtp.layers.0." + name] = p

        idx = json.load(open(os.path.join(snap_dir, "model.safetensors.index.json")))["weight_map"]
        lm_sd = dict(self.lm.named_parameters())
        lm_buf = dict(self.lm.named_buffers())
        shards: Dict[str, List[str]] = {}
        for k, fname in idx.items():
            if k.startswith("model.language_model.") or k == "lm_head.weight" or k in mtp_map:
                shards.setdefault(fname, []).append(k)

        for fname, keys in shards.items():
            with safe_open(os.path.join(snap_dir, fname), framework="pt", device="cpu") as f:
                for k in keys:
                    w = f.get_tensor(k)
                    if k == "lm_head.weight":
                        self.lm_head.weight.data.copy_(w.to("cuda:1", dtype=torch.float16))
                    elif k in mtp_map:
                        mtp_map[k].data.copy_(w.to("cuda:1", dtype=torch.float16))
                    else:
                        sub = k[len("model.language_model."):]
                        if sub in lm_sd:
                            lm_sd[sub].data.copy_(w.to(lm_sd[sub].device, dtype=lm_sd[sub].dtype))
                        elif sub in lm_buf:
                            lm_buf[sub].data.copy_(w.to(lm_buf[sub].device, dtype=lm_buf[sub].dtype))

        self.rot0 = q35.Qwen3_5TextRotaryEmbedding(self.tcfg).to("cuda:0")
        self.rot1 = q35.Qwen3_5TextRotaryEmbedding(self.tcfg).to("cuda:1")
        for m in (self.lm, self.lm_head, self.mtp_blk, self.mtp_fc, self.mtp_enorm, self.mtp_hnorm, self.mtp_norm):
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()

        print(f"[Teacher+MTP] Loaded in {time.time()-t0:.1f}s "
              f"(GPU0={torch.cuda.memory_allocated(0)/1e9:.2f}GB, GPU1={torch.cuda.memory_allocated(1)/1e9:.2f}GB)",
              flush=True)

    @torch.no_grad()
    def extract(self, input_ids: torch.Tensor):
        B, T = input_ids.shape
        h = self.lm.embed_tokens(input_ids)
        emb0 = h.detach()
        p0 = torch.arange(T, device="cuda:0").view(1, 1, T).expand(3, B, T)
        pe0 = self.rot0(h, p0)
        cm0 = torch.triu(torch.full((1, 1, T, T), float("-inf"), device="cuda:0", dtype=h.dtype), diagonal=1)
        for i in range(18):
            h = self.lm.layers[i](h, position_embeddings=pe0,
                                  attention_mask=(cm0 if self.tcfg.layer_types[i] == "full_attention" else None))
            if isinstance(h, tuple):
                h = h[0]
        h = h.to("cuda:1", non_blocking=True)
        p1 = p0.to("cuda:1", non_blocking=True)
        pe1 = self.rot1(h, p1)
        cm1 = cm0.to("cuda:1", non_blocking=True)
        for i in range(18, 32):
            h = self.lm.layers[i](h, position_embeddings=pe1,
                                  attention_mask=(cm1 if self.tcfg.layer_types[i] == "full_attention" else None))
            if isinstance(h, tuple):
                h = h[0]
        h_tgt = self.lm.norm(h).detach()
        emb1 = emb0.to("cuda:1", non_blocking=True)
        eh_seq = self.mtp_fc(torch.cat([self.mtp_enorm(emb1[:, 1:, :]), self.mtp_hnorm(h_tgt[:, :-1, :])], dim=-1)).detach()
        return eh_seq, h_tgt, emb1


def load_sequences(jsonl_path: str, tok, max_len: int = 512, min_len: int = 64):
    seqs = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            p_ids = tok.encode(row["prompt"], add_special_tokens=False)
            c_ids = tok.encode(row.get("completion", ""), add_special_tokens=False)
            ids = (p_ids + c_ids)[:max_len]
            plen = min(len(p_ids), len(ids) - 16)
            if len(ids) >= min_len:
                seqs.append((row.get("domain", "unk"), ids, max(4, plen)))
    return seqs


def compute_chunked_kl_and_acc(student_h, teacher_hn, slot_weights, lm_head, chunk_sz: int = 32):
    N = student_h.shape[0]
    total_kl = student_h.new_zeros((), dtype=torch.float32)
    total_w = slot_weights.sum().clamp_min(1e-6)
    matches = []
    top1s = []
    for s in range(0, N, chunk_sz):
        e = min(N, s + chunk_sz)
        s_logits = lm_head(student_h[s:e].to(torch.float16)).float()
        with torch.no_grad():
            t_logits = lm_head(teacher_hn[s:e]).float()
            t_probs = F.softmax(t_logits, dim=-1)
            t_logp = F.log_softmax(t_logits, dim=-1)
            t_top1 = t_logits.argmax(dim=-1)
            top1s.append(t_top1)
        s_logp = F.log_softmax(s_logits, dim=-1)
        kl_row = (t_probs * (t_logp - s_logp)).sum(dim=-1)
        total_kl = total_kl + (kl_row * slot_weights[s:e]).sum()
        with torch.no_grad():
            matches.append(s_logits.argmax(dim=-1) == t_top1)
    return total_kl / total_w, torch.cat(matches, dim=0), torch.cat(top1s, dim=0)


def evaluate(model: DPulseV2Adapter, teacher: Qwen35TeacherWithMTP, val_seqs, k_draft: int, n_anc: int = 32):
    model.eval()
    rng = random.Random(12345)
    slot_hits = np.zeros(k_draft, dtype=np.float64)
    slot_cnt = 0
    dom_hits: Dict[str, np.ndarray] = {}
    dom_cnt: Dict[str, int] = {}
    tot_kl = 0.0
    n_seq = 0
    w_base = torch.tensor([math.exp(-0.15 * j) for j in range(k_draft)], device="cuda:1", dtype=torch.float32)

    with torch.no_grad():
        for dom, ids, plen in val_seqs:
            T = len(ids)
            if T < plen + k_draft + 4:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            eh_seq, h_tgt, emb = teacher.extract(inp)
            cand = list(range(max(4, plen), T - k_draft))
            if not cand:
                continue
            anchors = sorted(rng.sample(cand, min(n_anc, len(cand))))
            with torch.amp.autocast("cuda", dtype=torch.float16):
                h_preds, _ = model.forward_anchors(
                    eh_seq, h_tgt, emb, anchors, k_draft,
                    teacher.mtp_blk, teacher.mtp_fc, teacher.mtp_enorm, teacher.mtp_hnorm, teacher.mtp_norm
                )
            Na = len(anchors)
            tgt_pos = []
            for p in anchors:
                tgt_pos.extend(range(p, p + k_draft))
            tgt_idx = torch.tensor(tgt_pos, device="cuda:1", dtype=torch.long)
            kl, match, _ = compute_chunked_kl_and_acc(
                h_preds.reshape(Na * k_draft, -1), h_tgt[0, tgt_idx, :], w_base.repeat(Na), teacher.lm_head, chunk_sz=32
            )
            tot_kl += kl.item()
            n_seq += 1
            m2 = match.view(Na, k_draft).float().cpu().numpy()
            slot_hits += m2.sum(axis=0)
            slot_cnt += Na
            dom_hits.setdefault(dom, np.zeros(k_draft, dtype=np.float64))
            dom_cnt[dom] = dom_cnt.get(dom, 0) + Na
            dom_hits[dom] += m2.sum(axis=0)

    model.train()
    avg_accs = slot_hits / max(1, slot_cnt)
    def exp_al(k):
        al, prod = 1.0, 1.0
        for a in avg_accs[:k]:
            prod *= a
            al += prod
        return al
    dom_str = " | ".join(
        f"{d}:{'/'.join(f'{x*100:.0f}' for x in (dom_hits[d]/max(1,dom_cnt[d]))[:3])}%"
        for d in sorted(dom_hits.keys())
    )
    return tot_kl / max(1, n_seq), avg_accs, (exp_al(2), exp_al(3), exp_al(min(4, k_draft))), dom_str


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--val-data", required=True)
    ap.add_argument("--teacher-snapshot", required=True, help="Local HF snapshot directory of Qwen/Qwen3.5-9B safetensors")
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--run-name", default="dpulse_k4")
    ap.add_argument("--max-draft-k", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--n-anchors", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--beta-emb", type=float, default=2.0)
    ap.add_argument("--alpha-rec", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--slot-weights", default="")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    teacher = Qwen35TeacherWithMTP(args.teacher_snapshot)

    train_seqs = load_sequences(args.train_data, teacher.tok, max_len=args.max_len)
    val_seqs = load_sequences(args.val_data, teacher.tok, max_len=args.max_len)
    print(f"[Data] train_seqs={len(train_seqs)}, val_seqs={len(val_seqs)}", flush=True)

    cfg = DPulseV2Config(max_draft_k=args.max_draft_k)
    torch.manual_seed(42)
    model = DPulseV2Adapter(cfg).to("cuda:1")
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cuda:1", weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"[Init] Warm-started from {args.init_ckpt} (step={ck.get('step')})", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] {args.run_name}: {n_params/1e6:.2f}M trainable params | GPU1 alloc={torch.cuda.memory_allocated(1)/1e9:.2f}GB", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda")

    total_opt_steps = max(1, (len(train_seqs) * args.epochs) // args.grad_accum)
    warmup_steps = max(15, int(0.05 * total_opt_steps))
    if args.slot_weights:
        sw = [float(x) for x in args.slot_weights.split(",")]
        assert len(sw) == args.max_draft_k, f"slot_weights len {len(sw)} != K={args.max_draft_k}"
        w_base = torch.tensor(sw, device="cuda:1", dtype=torch.float32)
    else:
        w_base = torch.tensor([math.exp(-0.15 * j) for j in range(args.max_draft_k)], device="cuda:1", dtype=torch.float32)
    print(f"[Loss] slot_weights={w_base.tolist()} wd={args.weight_decay}", flush=True)

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_opt_steps - warmup_steps))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    vkl, vaccs, vals_al, vdom = evaluate(model, teacher, val_seqs, args.max_draft_k)
    print(f"[Val step=0] kl={vkl:.4f} accs={[round(float(x)*100,1) for x in vaccs]} "
          f"est_al(K2/3/4)={vals_al[0]:.2f}/{vals_al[1]:.2f}/{vals_al[2]:.2f} | {vdom}", flush=True)

    rng = random.Random(42)
    opt_step = 0
    best_score = vals_al[2]
    best_k2 = vals_al[0]
    t_start = time.time()
    acc_kl = acc_emb = acc_rec = 0.0
    acc_hits = np.zeros(args.max_draft_k, dtype=np.float64)
    acc_cnt = 0
    acc_micro = 0
    micro = 0
    opt.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        order = list(range(len(train_seqs)))
        rng.shuffle(order)
        for idx in order:
            dom, ids, plen = train_seqs[idx]
            T = len(ids)
            K = args.max_draft_k
            hi = T - K
            if hi <= 4:
                continue
            comp_cands = list(range(max(4, plen), hi))
            early_cands = list(range(4, min(max(4, plen), hi)))
            n_comp = min(len(comp_cands), max(1, int(args.n_anchors * 0.85)))
            n_early = min(len(early_cands), args.n_anchors - n_comp)
            anchors = []
            if n_comp > 0:
                anchors.extend(rng.sample(comp_cands, n_comp))
            if n_early > 0:
                anchors.extend(rng.sample(early_cands, n_early))
            anchors = sorted(anchors)
            Na = len(anchors)
            if Na == 0:
                continue

            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            eh_seq, h_tgt, emb = teacher.extract(inp)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                h_preds, e_hats = model.forward_anchors(
                    eh_seq, h_tgt, emb, anchors, K,
                    teacher.mtp_blk, teacher.mtp_fc, teacher.mtp_enorm, teacher.mtp_hnorm, teacher.mtp_norm
                )

            tgt_pos, emb_pos = [], []
            for p in anchors:
                tgt_pos.extend(range(p, p + K))
                emb_pos.extend(range(p + 1, p + K))
            tgt_idx = torch.tensor(tgt_pos, device="cuda:1", dtype=torch.long)
            emb_idx = torch.tensor(emb_pos, device="cuda:1", dtype=torch.long)

            kl_loss, match, t_top1 = compute_chunked_kl_and_acc(
                h_preds.reshape(Na * K, -1), h_tgt[0, tgt_idx, :], w_base.repeat(Na), teacher.lm_head, chunk_sz=32
            )

            if K > 1:
                e_gt = emb[0, emb_idx, :].detach()
                with torch.no_grad():
                    t_top1_prev = t_top1.view(Na, K)[:, :-1].reshape(-1)
                    e_top1 = teacher.lm.embed_tokens(t_top1_prev.to("cuda:0")).to("cuda:1", non_blocking=True).detach()
                e_hat_flat = e_hats.reshape(Na * (K - 1), -1)
                en_hat = teacher.mtp_enorm(e_hat_flat.to(torch.float16)).float()
                en_gt = teacher.mtp_enorm(e_gt).float()
                en_top1 = teacher.mtp_enorm(e_top1).float()
                loss_gt = F.mse_loss(en_hat, en_gt) + (1.0 - F.cosine_similarity(e_hat_flat.float(), e_gt.float(), dim=-1)).mean()
                loss_t1 = F.mse_loss(en_hat, en_top1) + (1.0 - F.cosine_similarity(e_hat_flat.float(), e_top1.float(), dim=-1)).mean()
                emb_loss = 0.5 * loss_gt + 0.5 * loss_t1
            else:
                emb_loss = kl_loss.new_zeros(())

            rec_loss = (1.0 - F.cosine_similarity(
                h_preds.reshape(Na * K, -1).float(),
                h_tgt[0, tgt_idx, :].detach().float(),
                dim=-1,
            )).mean()

            loss = (kl_loss + args.beta_emb * emb_loss + args.alpha_rec * rec_loss) / args.grad_accum
            scaler.scale(loss).backward()

            acc_kl += kl_loss.item()
            acc_emb += emb_loss.item()
            acc_rec += rec_loss.item()
            acc_hits += match.view(Na, K).float().cpu().numpy().sum(axis=0)
            acc_cnt += Na
            acc_micro += 1
            micro += 1

            if micro % args.grad_accum == 0:
                opt_step += 1
                lr_now = get_lr(opt_step)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

                if opt_step % 10 == 0 or opt_step == 1:
                    elapsed = time.time() - t_start
                    tr_accs = [round(float(x) * 100, 1) for x in (acc_hits / max(1, acc_cnt))]
                    print(
                        f"[ep={epoch+1}/{args.epochs} step={opt_step}/{total_opt_steps}] "
                        f"lr={lr_now:.2e} kl={acc_kl/max(1,acc_micro):.4f} "
                        f"emb={acc_emb/max(1,acc_micro):.4f} rec={acc_rec/max(1,acc_micro):.4f} "
                        f"train_acc={tr_accs} elapsed={elapsed/60:.1f}m",
                        flush=True,
                    )
                    acc_kl = acc_emb = acc_rec = 0.0
                    acc_hits[:] = 0.0
                    acc_cnt = 0
                    acc_micro = 0

                if opt_step % args.eval_every == 0:
                    vkl, vaccs, vals_al, vdom = evaluate(model, teacher, val_seqs, K)
                    print(
                        f"[Val step={opt_step}] kl={vkl:.4f} accs={[round(float(x)*100,1) for x in vaccs]} "
                        f"est_al(K2/3/4)={vals_al[0]:.2f}/{vals_al[1]:.2f}/{vals_al[2]:.2f} | {vdom}",
                        flush=True,
                    )
                    ckpt_path = os.path.join(args.out_dir, f"{args.run_name}_latest.pt")
                    torch.save({"config": asdict(cfg), "model": model.state_dict(), "step": opt_step, "val_al": vals_al}, ckpt_path)
                    if vals_al[0] > best_k2:
                        best_k2 = vals_al[0]
                        torch.save({"config": asdict(cfg), "model": model.state_dict(), "step": opt_step, "val_al": vals_al},
                                   os.path.join(args.out_dir, f"{args.run_name}_best_k2.pt"))
                        print(f"  -> New best K2 saved! est_al(K2)={best_k2:.3f}", flush=True)
                    if vals_al[2] > best_score:
                        best_score = vals_al[2]
                        best_path = os.path.join(args.out_dir, f"{args.run_name}_best.pt")
                        torch.save({"config": asdict(cfg), "model": model.state_dict(), "step": opt_step, "val_al": vals_al}, best_path)
                        print(f"  -> New best DPulse-v2 saved! est_al(K4)={best_score:.3f}", flush=True)

    vkl, vaccs, vals_al, vdom = evaluate(model, teacher, val_seqs, args.max_draft_k)
    print(f"[Final Val step={opt_step}] kl={vkl:.4f} accs={[round(float(x)*100,1) for x in vaccs]} "
          f"est_al(K2/3/4)={vals_al[0]:.2f}/{vals_al[1]:.2f}/{vals_al[2]:.2f} | {vdom}", flush=True)
    torch.save({"config": asdict(cfg), "model": model.state_dict(), "step": opt_step, "val_al": vals_al},
               os.path.join(args.out_dir, f"{args.run_name}_final.pt"))
    if vals_al[2] >= best_score:
        torch.save({"config": asdict(cfg), "model": model.state_dict(), "step": opt_step, "val_al": vals_al},
                   os.path.join(args.out_dir, f"{args.run_name}_best.pt"))


if __name__ == "__main__":
    main()
