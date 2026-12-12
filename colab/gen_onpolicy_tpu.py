"""Static-Shape, Zero-Recompile TPU (torch_xla) Pure On-Policy Generator for DPulse.

Designed for Google Colab TPU v6e-1 (32 GB HBM, Trillium) with Qwen3.5-9B (BF16 ~18 GB),
and also runs seamlessly on CUDA GPUs for testing.

Key XLA optimizations:
  - Uses transformers StaticCache (supports Qwen3.5 hybrid LinearAttentionLayer + StaticLayer)
  - Fixed prompt bucket lengths (P=512 for short, P=2560 for long) and fixed batch sizes
    (B=32 for short, B=8 for long) -> XLA compiles ONLY ONCE per job!
  - Zero per-token host-device sync: runs all GEN steps with xm.mark_step() and copies
    token IDs back to CPU once per batch.
  - 100% resumable on Google Drive: tracks exact cursor & appends completed rows every batch
    so Colab disconnects lose ZERO progress.
"""

import argparse
import json
import pathlib
import sys
import time
from typing import List

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, StaticCache

_COLAB_DIR = pathlib.Path(__file__).resolve().parent
if str(_COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(_COLAB_DIR))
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


def format_prompt(raw: str, idx: int) -> str:
    # Balanced: 40% chat-thinking, 40% chat-direct, 20% raw completion
    r = idx % 5
    if r in (0, 1):
        return f"<|im_start|>user\n{raw}<|im_end|>\n<|im_start|>assistant\n"
    if r in (2, 3):
        return f"<|im_start|>user\n{raw}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    return raw


def load_text_only_model(model_id: str, device: torch.device, dtype: torch.dtype):
    load_kwargs = dict(dtype=dtype, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)

    # Drop vision tower so Qwen3.5-9B fits cleanly in ~18 GB HBM on TPU v6e-1 (32 GB)
    dropped = []
    for owner in (model, getattr(model, "model", None)):
        if owner is None:
            continue
        for attr in ("visual", "vision_tower", "vision_model", "multi_modal_projector"):
            if hasattr(owner, attr) and getattr(owner, attr) is not None:
                delattr(owner, attr)
                dropped.append(attr)
    if dropped:
        print(f"[TPU-Gen] Dropped unused multimodal modules: {dropped}", flush=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    xla_sync()
    return model


def read_cursor(cursor_path: pathlib.Path) -> int:
    if cursor_path.is_file():
        try:
            return int(cursor_path.read_text(encoding="utf-8").strip())
        except Exception:
            return 0
    return 0


def write_cursor(cursor_path: pathlib.Path, idx: int):
    cursor_path.write_text(str(idx), encoding="utf-8")


@torch.no_grad()
def run_job(
    model,
    tok,
    device: torch.device,
    work_root: pathlib.Path,
    in_path: pathlib.Path,
    out_path: pathlib.Path,
    prompt_len: int,
    gen_len: int,
    batch_size: int,
    t_deadline: float,
    hf_sync_repo: str = "",
    hf_sync_minutes: float = 15.0,
):
    if not in_path.is_file():
        print(f"[TPU-Gen] Missing {in_path}, skipping.", flush=True)
        return True

    items = [json.loads(l) for l in in_path.open(encoding="utf-8") if l.strip()]
    total = len(items)
    cursor_path = out_path.with_suffix(out_path.suffix + ".cursor")
    start_idx = read_cursor(cursor_path)
    if start_idx >= total:
        print(f"[TPU-Gen] {out_path.name} already complete ({start_idx}/{total}); skipping.", flush=True)
        return True

    tcfg = getattr(model.config, "text_config", model.config)
    eos_ids = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    for extra_tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    cache_len = prompt_len + gen_len
    is_xla = (device.type == "xla")
    prefill_pos = torch.arange(prompt_len, device=device, dtype=torch.long)
    decode_positions = [torch.tensor([prompt_len + s], device=device, dtype=torch.long) for s in range(gen_len)]

    print(
        f"[TPU-Gen] {out_path.name}: resuming at {start_idx}/{total} "
        f"(B={batch_size}, P={prompt_len}, GEN={gen_len}, device={device})",
        flush=True,
    )
    t_job = time.time()
    t_last_sync = t_job
    kept_run = 0
    done_run = 0

    def _do_hf_sync(cursor_val: int):
        if not hf_sync_repo:
            return
        rels = [
            str(out_path.relative_to(work_root)),
            str(cursor_path.relative_to(work_root)),
        ]
        sync_files(hf_sync_repo, work_root, rels, f"gen {out_path.name} cursor={cursor_val}")

    with out_path.open("a", encoding="utf-8") as fout:
        for b0 in range(start_idx, total, batch_size):
            if t_deadline > 0 and time.time() >= t_deadline:
                print(f"[TPU-Gen] Reached time budget at {b0}/{total}; saved cursor cleanly.", flush=True)
                _do_hf_sync(b0)
                return False

            chunk = items[b0 : b0 + batch_size]
            real_b = len(chunk)
            formatted = [format_prompt(it["prompt"], b0 + i) for i, it in enumerate(chunk)]

            # Pad partial tail batch to exact static batch_size so XLA never recompiles on final batch
            pad_prompts = formatted + [formatted[-1]] * (batch_size - real_b)
            enc = tok(
                pad_prompts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=prompt_len,
            )
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)

            # Fresh StaticCache per batch (exact fixed shapes: [B, nkv, P+GEN, hd] + fixed GDN state)
            cache = StaticCache(config=tcfg, max_cache_len=cache_len)

            t_b = time.time()
            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                past_key_values=cache,
                cache_position=prefill_pos,
                use_cache=True,
            )
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_steps: List[torch.Tensor] = [next_tok]

            full_mask = torch.zeros((batch_size, cache_len), device=device, dtype=attn_mask.dtype)
            full_mask[:, :prompt_len] = attn_mask
            if is_xla:
                xla_sync()

            for s in range(gen_len - 1):
                full_mask[:, prompt_len + s] = 1
                out = model(
                    input_ids=next_tok,
                    attention_mask=full_mask,
                    past_key_values=cache,
                    cache_position=decode_positions[s],
                    use_cache=True,
                )
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen_steps.append(next_tok)
                if is_xla:
                    xla_sync()

            gen_cpu = torch.cat(gen_steps, dim=1)[:real_b].cpu().tolist()
            del cache, out, full_mask, input_ids, attn_mask, gen_steps

            batch_kept = 0
            for i in range(real_b):
                tids = gen_cpu[i]
                # Truncate at first EOS / im_end token
                cut = len(tids)
                for k, tid in enumerate(tids):
                    if tid in eos_ids:
                        cut = k
                        break
                comp = tok.decode(tids[:cut], skip_special_tokens=True)
                if comp and "\ufffd" not in comp and len(comp) >= 24:
                    # Decode exact truncated prompt so prompt+completion matches true teacher input
                    p_ids = enc["input_ids"][i][enc["attention_mask"][i].bool()].tolist()
                    p_text = tok.decode(p_ids, skip_special_tokens=False)
                    fout.write(
                        json.dumps({"domain": chunk[i]["domain"], "prompt": p_text, "completion": comp}, ensure_ascii=False)
                        + "\n"
                    )
                    batch_kept += 1

            fout.flush()
            new_cursor = b0 + real_b
            write_cursor(cursor_path, new_cursor)

            kept_run += batch_kept
            done_run += real_b
            dt_b = time.time() - t_b
            dt_tot = time.time() - t_job
            tok_s = (real_b * gen_len) / max(1e-6, dt_b)
            seq_s = done_run / max(1e-6, dt_tot)
            eta_m = (total - new_cursor) / max(1e-6, seq_s) / 60.0
            print(
                f"  [{out_path.name}] {new_cursor:6d}/{total} | kept={batch_kept}/{real_b} | "
                f"batch={dt_b:5.1f}s ({tok_s:6.0f} tok/s) | avg={seq_s:4.2f} seq/s | ETA={eta_m:5.1f}m",
                flush=True,
            )
            if hf_sync_repo and hf_sync_minutes > 0 and (time.time() - t_last_sync) >= hf_sync_minutes * 60.0:
                _do_hf_sync(new_cursor)
                t_last_sync = time.time()

    _do_hf_sync(total)
    print(f"[TPU-Gen] Completed {out_path.name}: +{kept_run} seqs kept in {(time.time()-t_job)/60:.1f}m.", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser(description="Static-shape TPU On-Policy generator for DPulse.")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "tpu", "cuda", "cpu"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--short-prompt-len", type=int, default=512)
    ap.add_argument("--short-gen-len", type=int, default=320)
    ap.add_argument("--short-batch", type=int, default=32)
    ap.add_argument("--long-prompt-len", type=int, default=2560)
    ap.add_argument("--long-gen-len", type=int, default=256)
    ap.add_argument("--long-batch", type=int, default=8)
    ap.add_argument("--max-hours", type=float, default=0.0, help="Stop gracefully after N hours (0 = run until finished)")
    ap.add_argument("--hf-sync-repo", default="", help="Optional private HF dataset repo for periodic auto-backup")
    ap.add_argument("--hf-sync-minutes", type=float, default=15.0, help="Upload progress to HF every N minutes")
    args = ap.parse_args()

    device = get_device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    work_root = pathlib.Path(args.work_dir)
    work = work_root / "data"
    work.mkdir(parents=True, exist_ok=True)

    print(f"[TPU-Gen] Loading {args.model} on {device} ({args.dtype})...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = load_text_only_model(args.model, device, dtype)
    print(f"[TPU-Gen] Model ready in {time.time() - t0:.1f}s.", flush=True)

    t_deadline = (time.time() + args.max_hours * 3600.0) if args.max_hours > 0 else 0.0

    jobs = [
        ("prompts_short_val.jsonl",   "val_short_onpolicy.jsonl",   args.short_prompt_len, args.short_gen_len, min(16, args.short_batch)),
        ("prompts_long_val.jsonl",    "val_long_onpolicy.jsonl",    args.long_prompt_len,  args.long_gen_len,  min(8, args.long_batch)),
        ("prompts_short_train.jsonl", "train_short_onpolicy.jsonl", args.short_prompt_len, args.short_gen_len, args.short_batch),
        ("prompts_long_train.jsonl",  "train_long_onpolicy.jsonl",  args.long_prompt_len,  args.long_gen_len,  args.long_batch),
    ]
    for inp, out, plen, glen, bs in jobs:
        ok = run_job(
            model, tok, device, work_root, work / inp, work / out, plen, glen, bs, t_deadline,
            hf_sync_repo=args.hf_sync_repo, hf_sync_minutes=args.hf_sync_minutes,
        )
        if not ok:
            print("[TPU-Gen] Stopped cleanly at time budget; re-run cell to continue.", flush=True)
            break


if __name__ == "__main__":
    main()
