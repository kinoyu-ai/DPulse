"""One-Command Turnkey DPulse Pipeline for ANY Hugging Face Causal Transformer.

Given ANY HF model ID/path and GPU compute (e.g. RunPod 1x A100 80GB, 1x RTX Pro 6000 96GB,
2x V100), runs the complete end-to-end workflow automatically:
  1. Generate clean 4-domain On-Policy completions (vLLM if installed, else HF generate)
  2. Build frequency-sorted D2T vocabulary shortlist
  3. Train MTP-Free DPulse adapter with auto-detected config & auto-calibrated residual skips
  4. Export to BOTH SafeTensors+JSON (vLLM/SGLang/TRT-LLM/MLX/PyTorch) AND GGUF (llama.cpp)

Example:
    python scripts/run_dpulse_pipeline.py \\
        --model Qwen/Qwen3-8B \\
        --work-dir ./runs/qwen3_8b \\
        --num-samples 4000 \\
        --single-gpu --dtype bf16
"""

import argparse
import json
import pathlib
import subprocess
import sys
from typing import List, Dict

ROOT = pathlib.Path(__file__).resolve().parent.parent


SEED_PROMPTS: List[Dict[str, str]] = [
    {"domain": "code", "prompt": "Write a clean Python implementation of an LRU cache with O(1) get and put operations and unit tests."},
    {"domain": "code", "prompt": "Implement a lock-free ring buffer in C++20 with acquire-release memory ordering and explain each barrier."},
    {"domain": "code", "prompt": "Write a TypeScript async task scheduler with concurrency limit, exponential backoff retries, and cancellation."},
    {"domain": "code", "prompt": "Implement Dijkstra's shortest path and A* search in Rust over an adjacency list graph."},
    {"domain": "math", "prompt": "Prove that there are infinitely many primes congruent to 3 modulo 4, and verify the first five cases."},
    {"domain": "math", "prompt": "Derive the closed-form solution to the recurrence a_n = 5 a_{n-1} - 6 a_{n-2} with a_0 = 2, a_1 = 5."},
    {"domain": "math", "prompt": "Compute the eigenvalues and eigenvectors of [[4, 1], [2, 3]] and use them to compute A^5."},
    {"domain": "math", "prompt": "Prove the Cauchy-Schwarz inequality in an inner product space and characterize when equality holds."},
    {"domain": "en",   "prompt": "Explain how modern NVMe SSDs implement wear leveling, garbage collection, and flash translation layers."},
    {"domain": "en",   "prompt": "Compare Raft and Multi-Paxos consensus protocols in terms of leader election, log compaction, and failure modes."},
    {"domain": "en",   "prompt": "Explain how HTTP/3 over QUIC eliminates TCP head-of-line blocking and improves mobile connection migration."},
    {"domain": "en",   "prompt": "Describe how B+ trees and LSM trees trade off point lookup latency, range scan speed, and write amplification."},
    {"domain": "ja",   "prompt": "分散データベースにおける強一貫性と結果整合性のトレードオフを、CAP定理とPACELC定理を踏まえて解説してください。"},
    {"domain": "ja",   "prompt": "現代のCPUにおける分岐予測・アウトオブオーダ実行・投機的実行の仕組みと、性能への影響を分かりやすく説明してください。"},
    {"domain": "ja",   "prompt": "TransformerにおけるKVキャッシュのメモリ計算量と、GQA・MQA・PagedAttentionによる削減手法を比較解説してください。"},
    {"domain": "ja",   "prompt": "Kubernetesのスケジューラとオートスケーリング（HPA/VPA/Cluster Autoscaler）の連携設計について具体的に説明してください。"},
]


def run_step(cmd: List[str], label: str):
    print(f"\n=== [Pipeline] {label} ===\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"Step failed ({label}) with exit code {r.returncode}")


def generate_onpolicy_hf(model_id: str, prompts_path: pathlib.Path, out_path: pathlib.Path,
                         n_predict: int, dtype: str, batch_size: int = 8):
    """Portable On-Policy generator: uses vLLM if installed, else Hugging Face transformers."""
    items = [json.loads(l) for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = [it["prompt"] for it in items]

    try:
        from vllm import LLM, SamplingParams
        print(f"[Gen] Using vLLM backend for {len(prompts)} prompts...", flush=True)
        llm = LLM(model=model_id, dtype="bfloat16" if dtype == "bf16" else "float16", trust_remote_code=True)
        sp = SamplingParams(temperature=0.0, max_tokens=n_predict)
        outs = llm.generate(prompts, sp)
        with out_path.open("w", encoding="utf-8") as f:
            for it, o in zip(items, outs):
                comp = o.outputs[0].text
                f.write(json.dumps({"domain": it["domain"], "prompt": it["prompt"], "completion": comp}, ensure_ascii=False) + "\n")
        return
    except ImportError:
        pass

    print(f"[Gen] vLLM not found; falling back to HF transformers.generate for {len(prompts)} prompts...", flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    dt = torch.bfloat16 if dtype == "bf16" else torch.float16
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dt, device_map="auto", trust_remote_code=True).eval()
    dev = next(mdl.parameters()).device

    with out_path.open("w", encoding="utf-8") as f:
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            enc = tok([b["prompt"] for b in batch], return_tensors="pt", padding=True).to(dev)
            with torch.no_grad():
                gen = mdl.generate(**enc, max_new_tokens=n_predict, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc["input_ids"].shape[1]
            for b, g in zip(batch, gen):
                comp = tok.decode(g[in_len:], skip_special_tokens=True)
                f.write(json.dumps({"domain": b["domain"], "prompt": b["prompt"], "completion": comp}, ensure_ascii=False) + "\n")
            if (i // batch_size) % 10 == 0:
                print(f"[Gen] {min(i+batch_size, len(items))}/{len(items)} done", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Turnkey DPulse training & export pipeline for any HF Transformer.")
    ap.add_argument("--model", required=True, help="HF model ID or local path (e.g. Qwen/Qwen3-8B)")
    ap.add_argument("--work-dir", required=True, help="Output directory for data, checkpoints, and exports")
    ap.add_argument("--train-prompts", default="", help="Optional JSONL of {'domain','prompt'} for On-Policy generation")
    ap.add_argument("--train-data", default="", help="Skip generation and use existing On-Policy JSONL directly")
    ap.add_argument("--val-data", default="", help="Optional validation On-Policy JSONL")
    ap.add_argument("--n-predict", type=int, default=320)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--d2t-size", type=int, default=49152)
    ap.add_argument("--single-gpu", action="store_true")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--export-formats", default="safetensors,gguf")
    ap.add_argument("--gguf-quant", default="q4_0", choices=["q4_0", "q8_0", "f16", "f32"])
    args = ap.parse_args()

    work = pathlib.Path(args.work_dir)
    (work / "data").mkdir(parents=True, exist_ok=True)
    (work / "checkpoints").mkdir(parents=True, exist_ok=True)
    (work / "exports").mkdir(parents=True, exist_ok=True)

    # Stage 1: On-Policy Data
    train_data = pathlib.Path(args.train_data) if args.train_data else (work / "data" / "train_onpolicy.jsonl")
    val_data = pathlib.Path(args.val_data) if args.val_data else (work / "data" / "val_onpolicy.jsonl")

    if not args.train_data:
        prompts_file = pathlib.Path(args.train_prompts) if args.train_prompts else (work / "data" / "seed_prompts.jsonl")
        if not args.train_prompts:
            prompts_file.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in SEED_PROMPTS) + "\n", encoding="utf-8")
            print(f"[Info] No --train-prompts provided; wrote {len(SEED_PROMPTS)} smoke prompts to {prompts_file}. "
                  f"Pass a 4,000-10,000 prompt JSONL for production quality.", flush=True)
        generate_onpolicy_hf(args.model, prompts_file, train_data, args.n_predict, args.dtype)

    if not val_data.exists():
        lines = [l for l in train_data.read_text(encoding="utf-8").splitlines() if l.strip()]
        n_val = max(4, min(32, len(lines) // 10))
        val_data.write_text("\n".join(lines[-n_val:]) + "\n", encoding="utf-8")
        if not args.train_data and len(lines) > n_val + 8:
            train_data.write_text("\n".join(lines[:-n_val]) + "\n", encoding="utf-8")

    # Stage 2: D2T Vocabulary Shortlist
    d2t_path = work / "data" / f"d2t_{args.d2t_size}.npy"
    if args.d2t_size > 0:
        run_step([
            sys.executable, str(ROOT / "scripts" / "build_d2t.py"),
            "--model-id", args.model,
            "--data", str(train_data), "--vocab-size", str(args.d2t_size), "--out", str(d2t_path),
        ], "Build D2T Vocabulary Shortlist")

    # Stage 3: Train MTP-Free DPulse Adapter
    run_name = "dpulse_" + args.model.rstrip("/").split("/")[-1].lower().replace(".", "_").replace("-", "_")
    train_cmd = [
        sys.executable, str(ROOT / "scripts" / "train_dpulse.py"),
        "--model", args.model,
        "--train-data", str(train_data),
        "--val-data", str(val_data),
        "--out-dir", str(work / "checkpoints"),
        "--run-name", run_name,
        "--max-len", str(args.max_len),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--dtype", args.dtype,
    ]
    if args.single_gpu:
        train_cmd.append("--single-gpu")
    run_step(train_cmd, "Train MTP-Free DPulse Adapter")

    best_ckpt = work / "checkpoints" / f"{run_name}_best_k2.pt"
    if not best_ckpt.exists():
        best_ckpt = work / "checkpoints" / f"{run_name}_final.pt"

    # Stage 4: Export Portable Formats
    fmts = {x.strip().lower() for x in args.export_formats.split(",") if x.strip()}
    if "safetensors" in fmts:
        cmd = [
            sys.executable, str(ROOT / "dpulse" / "export_safetensors.py"),
            "--ckpt", str(best_ckpt), "--out-dir", str(work / "exports" / "safetensors"), "--dtype", args.dtype,
        ]
        if d2t_path.exists():
            cmd += ["--d2t-npy", str(d2t_path)]
        run_step(cmd, "Export SafeTensors + JSON Bundle")

    if "gguf" in fmts:
        gguf_out = work / "exports" / f"{run_name}_{args.gguf_quant}.gguf"
        cmd = [
            sys.executable, str(ROOT / "dpulse" / "export_gguf.py"),
            "--ckpt", str(best_ckpt), "--out", str(gguf_out), "--quant", args.gguf_quant,
        ]
        if d2t_path.exists():
            cmd += ["--d2t-npy", str(d2t_path)]
        run_step(cmd, f"Export GGUF ({args.gguf_quant})")

    print(f"\n[Pipeline Complete] All artifacts saved under {work / 'exports'}", flush=True)


if __name__ == "__main__":
    main()
