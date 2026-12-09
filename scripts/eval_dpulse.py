"""Clean 4-domain (code/math/en/ja) UTF-8 benchmark & lossless exact-match verifier."""
import argparse, json, os, re, statistics, subprocess


def run_cmd(cmd, gpu="0"):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    return r.returncode, r.stdout, r.stderr


def clean_gen(out: str, prompt: str) -> str:
    gen = out
    idx_p = gen.find(prompt)
    if idx_p >= 0:
        gen = gen[idx_p + len(prompt):]
    # Remove any trailing llama.cpp special end marker printed by completion
    gen = re.sub(r"\[end of text\]\s*$", "", gen)
    return gen.strip()


def run_base(bin_comp, model, prompt, n_predict, gpu="0"):
    cmd = [
        bin_comp, "-m", model, "-ngl", "99", "-c", "4096", "-n", str(n_predict),
        "--temp", "0", "--seed", "42", "--repeat-penalty", "1.0",
        "--no-conversation", "--no-jinja", "--simple-io", "--no-display-prompt",
        "-p", prompt,
    ]
    rc, out, err = run_cmd(cmd, gpu)
    txt = err + "\n" + out
    m = re.search(r"eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?([\d.]+)\s*tokens per second", txt)
    tps = float(m.group(3)) if m else 0.0
    return tps, clean_gen(out, prompt), err


def run_spec(bin_spec, model, prompt, n_predict, spec_type, draft_k, draft_min=1,
             dpulse_path=None, p_min=0.0, gpu="0"):
    cmd = [
        bin_spec, "-m", model, "-ngl", "99", "-c", "4096", "-n", str(n_predict),
        "--temp", "0", "--seed", "42", "--repeat-penalty", "1.0",
        "--spec-type", spec_type,
        "--spec-draft-n-max", str(draft_k),
        "--spec-draft-n-min", str(draft_min),
        "-p", prompt,
    ]
    if p_min > 0:
        cmd.extend(["--spec-draft-p-min", f"{p_min:.3f}"])
    if dpulse_path:
        cmd.extend(["--dpulse-draft", dpulse_path])
    rc, out, err = run_cmd(cmd, gpu)
    txt = err + "\n" + out
    m_tps = re.search(r"decoded\s+(\d+)\s+tokens in\s+([\d.]+)\s+seconds,\s+speed:\s+([\d.]+)\s+t/s", txt)
    m_acc = re.search(r"n_drafted\s*=\s*(\d+).*?n_accept\s*=\s*(\d+).*?accept\s*=\s*([\d.]+)%", txt, re.S)
    m_brk = re.search(r"DPulse breakdown.*?ingest=([\d.]+) ms \(([\d.]+) ms/call.*?draft=([\d.]+) ms \(([\d.]+) ms/round\), avg_emit=([\d.]+)", txt)
    tps = float(m_tps.group(3)) if m_tps else 0.0
    n_pred = int(m_tps.group(1)) if m_tps else 0
    n_dft = int(m_acc.group(1)) if m_acc else 0
    n_acc = int(m_acc.group(2)) if m_acc else 0
    acc_pct = float(m_acc.group(3)) if m_acc else 0.0
    n_rounds = max(1, n_pred - n_acc)
    acc_len = n_pred / n_rounds if n_pred > 0 else 0.0
    ingest_ms = float(m_brk.group(2)) if m_brk else 0.0
    draft_ms = float(m_brk.group(4)) if m_brk else 0.0
    avg_emit = float(m_brk.group(5)) if m_brk else float(draft_k)
    return {
        "rc": rc, "tps": tps, "n_pred": n_pred, "n_dft": n_dft, "n_acc": n_acc,
        "acc_pct": acc_pct, "acc_len": acc_len, "ingest_ms": ingest_ms,
        "draft_ms": draft_ms, "avg_emit": avg_emit, "text": clean_gen(out, prompt), "err_tail": err[-600:],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", required=True, help="Path to llama.cpp build/bin directory")
    ap.add_argument("--model", required=True, help="Path to Qwen3.5-9B GGUF model")
    ap.add_argument("--prompts", default="eval/eval_prompts.json", help="Prompts JSON or JSONL file")
    ap.add_argument("--dpulse", required=True, help="Path to trained DPulse GGUF adapter")
    ap.add_argument("--k-list", default="2")
    ap.add_argument("--pmin-list", default="0.0")
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--per-domain-summary", action="store_true")
    args = ap.parse_args()

    bin_comp = os.path.join(args.bin_dir, "llama-completion")
    bin_spec = os.path.join(args.bin_dir, "llama-speculative-simple")

    with open(args.prompts, encoding="utf-8") as f:
        prompts = [json.loads(line) for line in f if line.strip()] if args.prompts.endswith(".jsonl") else json.load(f)

    base_texts, mtp_texts = {}, {}
    base_tps, mtp_tps, mtp_al = [], [], []
    dom_base, dom_mtp = {}, {}
    if not args.skip_baselines:
        print("=== Running Base & Native MTP K=2 Reference ===", flush=True)
        for i, item in enumerate(prompts):
            d, p = item["domain"], item["prompt"]
            bt, btxt, _ = run_base(bin_comp, args.model, p, args.n_predict, args.gpu)
            mr = run_spec(bin_spec, args.model, p, args.n_predict, "draft-mtp", 2, 1, None, 0.0, args.gpu)
            base_texts[i] = btxt
            mtp_texts[i] = mr["text"]
            base_tps.append(bt)
            mtp_tps.append(mr["tps"])
            mtp_al.append(mr["acc_len"])
            dom_base.setdefault(d, []).append(bt)
            dom_mtp.setdefault(d, []).append(mr["tps"])
            ml = min(len(btxt), len(mr["text"]))
            exact_bm = (ml > 50 and btxt[:ml] == mr["text"][:ml])
            print(f"  [{i:2d} {d:4s}] Base={bt:6.2f} t/s | MTP(K=2)={mr['tps']:6.2f} t/s (acc_len={mr['acc_len']:.2f}, acc={mr['acc_pct']:.1f}%) | base==mtp:{exact_bm}", flush=True)
        ab, am = statistics.mean(base_tps), statistics.mean(mtp_tps)
        print(f"  -> AVG Base={ab:.2f} t/s | AVG MTP(K=2)={am:.2f} t/s (acc_len={statistics.mean(mtp_al):.2f}, gain=+{am-ab:.2f}, 90% target={ab+0.9*(am-ab):.2f} t/s)\n", flush=True)

    for k in [int(x) for x in args.k_list.split(",") if x.strip()]:
        for pmin in [float(x) for x in args.pmin_list.split(",") if x.strip()]:
            print(f"=== DPulse ({os.path.basename(args.dpulse)}) K={k}, p_min={pmin:.2f} ===", flush=True)
            tps_list, al_list, dms_list, ims_list = [], [], [], []
            dom_dp = {}
            n_exact_b, n_exact_m = 0, 0
            for i, item in enumerate(prompts):
                d, p = item["domain"], item["prompt"]
                r = run_spec(bin_spec, args.model, p, args.n_predict, "draft-dpulse", k, 0 if pmin > 0 else 1,
                             args.dpulse, pmin, args.gpu)
                ex_b, ex_m = True, True
                if i in base_texts:
                    ml = min(len(base_texts[i]), len(r["text"]))
                    ex_b = (ml > 50 and base_texts[i][:ml] == r["text"][:ml])
                if i in mtp_texts:
                    ml = min(len(mtp_texts[i]), len(r["text"]))
                    ex_m = (ml > 50 and mtp_texts[i][:ml] == r["text"][:ml])
                if ex_b: n_exact_b += 1
                if ex_m: n_exact_m += 1
                tps_list.append(r["tps"])
                al_list.append(r["acc_len"])
                dms_list.append(r["draft_ms"])
                ims_list.append(r["ingest_ms"])
                dom_dp.setdefault(d, []).append((r["tps"], r["acc_len"]))
                print(f"  [{i:2d} {d:4s}] {r['tps']:6.2f} t/s | acc_len={r['acc_len']:.2f} ({r['acc_pct']:5.1f}%) | "
                      f"step={r['draft_ms']:.3f}ms | exact_base={ex_b} exact_mtp={ex_m}", flush=True)
                if r["rc"] != 0 or r["tps"] == 0:
                    print("    ERR:", r["err_tail"], flush=True)
            avg_t, avg_al, avg_d = statistics.mean(tps_list), statistics.mean(al_list), statistics.mean(dms_list)
            extra = ""
            if base_tps and mtp_tps:
                ab, am = statistics.mean(base_tps), statistics.mean(mtp_tps)
                ratio = (avg_t - ab) / max(1e-6, am - ab) * 100.0
                extra = f" | vsBase=+{avg_t-ab:.2f} t/s | MTP_gain_ratio={ratio:.1f}%"
            print(f"  -> AVG={avg_t:.2f} t/s | acc_len={avg_al:.2f} | step={avg_d:.3f}ms | exact_base={n_exact_b}/{len(prompts)} exact_mtp={n_exact_m}/{len(prompts)}{extra}", flush=True)
            if args.per_domain_summary:
                for d in sorted(dom_dp.keys()):
                    dt = statistics.mean(x[0] for x in dom_dp[d])
                    da = statistics.mean(x[1] for x in dom_dp[d])
                    b_str = f"Base={statistics.mean(dom_base[d]):.2f} " if d in dom_base else ""
                    m_str = f"MTP={statistics.mean(dom_mtp[d]):.2f} " if d in dom_mtp else ""
                    print(f"     [{d:4s}] {b_str}{m_str}DPulse={dt:.2f} t/s (acc_len={da:.2f})", flush=True)
            print("", flush=True)


if __name__ == "__main__":
    main()
