"""Fast single-load vLLM pure On-Policy generator for DPulse RunPod pipeline.

Optimizations (100% lossless pure On-Policy BF16):
  - Length-sorted prompt ordering for maximal continuous-batching utilization
  - Prefix caching + chunked prefill enabled
  - Balanced prompt formatting (40% chat-thinking + 40% chat-direct + 20% raw)
    to maximize valid completion yield (~95%+) and cover both thinking & non-thinking modes
"""

import argparse
import json
import pathlib
import time


def load_prompts(in_path: pathlib.Path, mode: str = "balanced"):
    items = [json.loads(l) for l in in_path.open(encoding="utf-8") if l.strip()]
    prompts = []
    for idx, it in enumerate(items):
        raw = it["prompt"]
        if mode == "legacy":
            if idx % 2 == 1:
                prompts.append(f"<|im_start|>user\n{raw}<|im_end|>\n<|im_start|>assistant\n")
            else:
                prompts.append(raw)
        else:
            # 40% thinking chat, 40% direct non-thinking chat, 20% raw completion
            r = idx % 5
            if r in (0, 1):
                prompts.append(f"<|im_start|>user\n{raw}<|im_end|>\n<|im_start|>assistant\n")
            elif r in (2, 3):
                prompts.append(f"<|im_start|>user\n{raw}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n")
            else:
                prompts.append(raw)
    return items, prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--gpu-mem-util", type=float, default=0.92)
    ap.add_argument("--prompt-mode", choices=["balanced", "legacy"], default="balanced")
    args = ap.parse_args()

    work = pathlib.Path(args.work_dir) / "data"
    jobs = [
        ("prompts_short_val.jsonl", "val_short_onpolicy.jsonl", 320),
        ("prompts_long_val.jsonl", "val_long_onpolicy.jsonl", 280),
        ("prompts_short_train.jsonl", "train_short_onpolicy.jsonl", 320),
        ("prompts_long_train.jsonl", "train_long_onpolicy.jsonl", 280),
    ]
    todo = [
        (work / inp, work / out, mt)
        for inp, out, mt in jobs
        if not (work / out).is_file() or (work / out).stat().st_size == 0
    ]
    if not todo:
        print("[vLLM] All On-Policy files already exist; skipping.", flush=True)
        return

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(
        f"[vLLM] Loading {args.model} ONCE (max_model_len={args.max_model_len}, max_num_seqs={args.max_num_seqs}, "
        f"bf16, prefix_caching=True, chunked_prefill=True)...",
        flush=True,
    )
    t0 = time.time()
    llm_kwargs = dict(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        llm_kwargs.pop("enable_chunked_prefill", None)
        llm = LLM(**llm_kwargs)
    print(f"[vLLM] Model ready in {time.time() - t0:.1f}s.", flush=True)

    for in_path, out_path, max_tok in todo:
        items, prompts = load_prompts(in_path, mode=args.prompt_mode)
        max_prompt_tok = args.max_model_len - max_tok - 16
        safe_records = []
        for it, p in zip(items, prompts):
            ids = tok.encode(p, add_special_tokens=False)
            if len(ids) > max_prompt_tok:
                ids = ids[:max_prompt_tok]
                p = tok.decode(ids, skip_special_tokens=False)
            safe_records.append((len(ids), it, p))

        # Length-sort for higher continuous-batching throughput & minimal KV fragmentation
        safe_records.sort(key=lambda x: x[0])
        safe_prompts = [r[2] for r in safe_records]

        print(f"[vLLM] Generating {len(safe_prompts)} seqs -> {out_path.name} (max_tokens={max_tok})...", flush=True)
        tg = time.time()
        sp = SamplingParams(temperature=0.0, max_tokens=max_tok, repetition_penalty=1.0)
        outs = llm.generate(safe_prompts, sp)
        kept = 0
        tmp_path = out_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            for (_, it, p), o in zip(safe_records, outs):
                comp = o.outputs[0].text
                if comp and "\ufffd" not in comp and len(comp) >= 24:
                    f.write(json.dumps({"domain": it["domain"], "prompt": p, "completion": comp}, ensure_ascii=False) + "\n")
                    kept += 1
        tmp_path.replace(out_path)
        dt = max(1e-6, time.time() - tg)
        print(f"[vLLM] Done {out_path.name}: {kept}/{len(items)} kept in {dt:.1f}s ({kept/dt:.1f} seq/s).", flush=True)


if __name__ == "__main__":
    main()
