"""Generate clean UTF-8 on-policy completions from Qwen3.5-9B via llama-server."""
import argparse, concurrent.futures, json, os, subprocess, time, urllib.request
from pathlib import Path


def wait_server(port: int, timeout: float = 90.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"llama-server on port {port} failed to become healthy")


def complete_one(port: int, prompt: str, n_predict: int, temp: float):
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temp,
        "top_p": 0.95 if temp > 0 else 1.0,
        "repeat_penalty": 1.0,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.loads(r.read().decode("utf-8"))
    return res.get("content", ""), res.get("tokens_predicted", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", required=True, help="Path to llama-server binary")
    ap.add_argument("--model", required=True, help="Path to Qwen3.5-9B GGUF model")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=1600)
    ap.add_argument("--n-predict", type=int, default=352)
    ap.add_argument("--slots-per-gpu", type=int, default=4)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--mix-chat", action="store_true")
    ap.add_argument("--ctx-per-slot", type=int, default=2048)
    ap.add_argument("--max-prompt-chars", type=int, default=1500)
    args = ap.parse_args()

    items = []
    with open(args.prompts, encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    items = items[: args.limit]

    # Resume support if output file already exists
    done_idx = set()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        with open(out_p, encoding="utf-8") as f:
            for line in f:
                try:
                    done_idx.add(json.loads(line)["idx"])
                except Exception:
                    pass
    todo = [(i, it) for i, it in enumerate(items) if i not in done_idx]
    print(f"[Gen] Total={len(items)}, already_done={len(done_idx)}, todo={len(todo)}", flush=True)
    if not todo:
        return

    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    ports = [8100 + idx for idx in range(len(gpu_ids))]
    procs = []
    try:
        for g, port in zip(gpu_ids, ports):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = g
            cmd = [
                args.server_bin,
                "-m", args.model,
                "-ngl", "99",
                "-c", str(args.ctx_per_slot * args.slots_per_gpu),
                "-np", str(args.slots_per_gpu),
                "--port", str(port),
                "--host", "127.0.0.1",
                "--no-webui",
            ]
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            procs.append(p)
        for port in ports:
            wait_server(port)
        print(f"[Gen] {len(ports)} llama-server instances healthy on ports {ports}", flush=True)

        t0 = time.time()
        tot_tok = 0
        written = 0
        with open(out_p, "a", encoding="utf-8") as fout:
            def worker(task):
                idx, it = task
                port = ports[idx % len(ports)]
                raw_p = it["prompt"]
                if args.mix_chat and (idx % 2 == 1):
                    prompt = f"<|im_start|>user\n{raw_p}<|im_end|>\n<|im_start|>assistant\n"
                else:
                    prompt = raw_p
                # Mix 75% greedy (exact match to greedy eval) + 25% temp=0.6 (richer token diversity)
                temp = 0.0 if (idx % 4 != 3) else 0.6
                p_cut = prompt[: args.max_prompt_chars]
                try:
                    comp, ntok = complete_one(port, p_cut, args.n_predict, temp)
                    return idx, it["domain"], p_cut, comp, ntok
                except Exception as e:
                    print(f"[Gen warn] idx={idx} skipped: {e}", flush=True)
                    return idx, it["domain"], p_cut, "", 0

            max_workers = len(ports) * args.slots_per_gpu
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                for res in ex.map(worker, todo):
                    idx, dom, prompt, comp, ntok = res
                    if not comp or "\ufffd" in comp or ntok < 24:
                        continue
                    rec = {
                        "idx": idx,
                        "domain": dom,
                        "prompt": prompt,
                        "completion": comp,
                        "n_comp_tok": ntok,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    tot_tok += ntok
                    written += 1
                    if written % 50 == 0 or written == len(todo):
                        dt = max(1e-3, time.time() - t0)
                        print(f"[Gen] {written}/{len(todo)} seqs | {tot_tok:,} tok | {tot_tok/dt:.1f} tok/s | {dt/60:.1f}m", flush=True)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()


if __name__ == "__main__":
    main()
