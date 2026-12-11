"""Fast single-load vLLM pure On-Policy generator for DPulse RunPod pipeline.

Runs as a real .py module (required by vLLM spawn multiprocessing) and loads
the target model ONCE with max_model_len=4096 to generate all short + long
train/val On-Policy completions cleanly.
"""

import argparse
import json
import pathlib
import time


def load_prompts(in_path: pathlib.Path):
    items = [json.loads(l) for l in in_path.open(encoding="utf-8") if l.strip()]
    prompts = []
    for idx, it in enumerate(items):
        raw = it["prompt"]
        # Mix 50% chat template + 50% raw completion for strong generalization
        if idx % 2 == 1:
            prompts.append(f"<|im_start|>user\n{raw}<|im_end|>\n<|im_start|>assistant\n")
        else:
            prompts.append(raw)
    return items, prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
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
    print(f"[vLLM] Loading {args.model} ONCE (max_model_len={args.max_model_len}, bf16, text-only)...", flush=True)
    t0 = time.time()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        max_num_seqs=256,
        gpu_memory_utilization=args.gpu_mem_util,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    print(f"[vLLM] Model ready in {time.time() - t0:.1f}s.", flush=True)

    for in_path, out_path, max_tok in todo:
        items, prompts = load_prompts(in_path)
        # Ensure every prompt fits within max_model_len - max_tok - 16
        max_prompt_tok = args.max_model_len - max_tok - 16
        safe_prompts = []
        for p in prompts:
            ids = tok.encode(p, add_special_tokens=False)
            if len(ids) > max_prompt_tok:
                p = tok.decode(ids[:max_prompt_tok], skip_special_tokens=False)
            safe_prompts.append(p)

        print(f"[vLLM] Generating {len(safe_prompts)} seqs -> {out_path.name} (max_tokens={max_tok})...", flush=True)
        tg = time.time()
        sp = SamplingParams(temperature=0.0, max_tokens=max_tok, repetition_penalty=1.0)
        outs = llm.generate(safe_prompts, sp)
        kept = 0
        tmp_path = out_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            for it, p, o in zip(items, safe_prompts, outs):
                comp = o.outputs[0].text
                if comp and "\ufffd" not in comp and len(comp) >= 24:
                    f.write(json.dumps({"domain": it["domain"], "prompt": p, "completion": comp}, ensure_ascii=False) + "\n")
                    kept += 1
        tmp_path.replace(out_path)
        print(f"[vLLM] Done {out_path.name}: {kept}/{len(items)} kept in {time.time() - tg:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
