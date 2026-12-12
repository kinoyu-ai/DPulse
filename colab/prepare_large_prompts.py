"""Prepare large-scale (up to 100K+) clean UTF-8 4-domain short + long prompt pools for Colab TPU DPulse scaling.

Sources (all downloaded directly via huggingface_hub.hf_hub_download, zero datasets-server 429 limits):
  - EN   : yahma/alpaca-cleaned (~50K)
  - JA   : kunishou/databricks-dolly-15k-ja (~15K) + izumi-lab/llm-japanese-dataset (data-cc-by-sa.jsonl)
  - MATH : meta-math/MetaMathQA (MetaMathQA-395K.json)
  - CODE : ise-uiuc/Magicoder-OSS-Instruct-75K (data-oss_instruct-decontaminated.jsonl)

Long prompts mix multi-document synthesis, code refactoring, and technical QA at ~1.8K-2.6K tokens
specifically to strengthen DPulse's Coarse Context Encoder and long-context acceptance length.
"""

import argparse
import json
import pathlib
import random
from huggingface_hub import hf_hub_download


def clean_utf8(s: str) -> bool:
    return bool(s) and ("\ufffd" not in s) and len(s.strip()) >= 20


def load_domain_pools(max_per_domain: int = 35000):
    pools = {"en": [], "ja": [], "code": [], "math": []}

    # 1. EN: yahma/alpaca-cleaned
    p_en = hf_hub_download("yahma/alpaca-cleaned", "alpaca_data_cleaned.json", repo_type="dataset")
    for row in json.load(open(p_en, encoding="utf-8")):
        inst = row.get("instruction", "").strip()
        inp = row.get("input", "").strip()
        out = row.get("output", "").strip()
        pr = f"{inst}\n\n{inp}" if inp else inst
        if clean_utf8(pr) and len(pr) <= 1400 and clean_utf8(out):
            pools["en"].append((pr, out))
            if len(pools["en"]) >= max_per_domain:
                break

    # 2. JA: databricks-dolly-15k-ja + izumi-lab/llm-japanese-dataset
    p_ja1 = hf_hub_download("kunishou/databricks-dolly-15k-ja", "databricks-dolly-15k-ja.json", repo_type="dataset")
    for row in json.load(open(p_ja1, encoding="utf-8")):
        inst = row.get("instruction", "").strip()
        ctx = row.get("input", "").strip()
        out = row.get("output", "").strip()
        pr = f"{inst}\n\n{ctx}" if ctx else inst
        if clean_utf8(pr) and len(pr) <= 900 and clean_utf8(out):
            pools["ja"].append((pr, out))

    if len(pools["ja"]) < max_per_domain:
        try:
            p_ja2 = hf_hub_download("izumi-lab/llm-japanese-dataset", "data-cc-by-sa.jsonl", repo_type="dataset")
            with open(p_ja2, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    inst = str(row.get("instruction", "")).strip()
                    ctx = str(row.get("input", "")).strip()
                    out = str(row.get("output", "")).strip()
                    pr = f"{inst}\n\n{ctx}" if ctx else inst
                    if clean_utf8(pr) and 25 <= len(pr) <= 900 and clean_utf8(out):
                        pools["ja"].append((pr, out))
                        if len(pools["ja"]) >= max_per_domain:
                            break
        except Exception as e:
            print(f"[Warn] Extra JA dataset skipped ({e}); continuing with {len(pools['ja'])} JA prompts.", flush=True)

    # 3. MATH: meta-math/MetaMathQA
    p_math = hf_hub_download("meta-math/MetaMathQA", "MetaMathQA-395K.json", repo_type="dataset")
    for row in json.load(open(p_math, encoding="utf-8")):
        q = row.get("query", "").strip()
        a = row.get("response", "").strip()
        if clean_utf8(q) and len(q) <= 1200 and clean_utf8(a):
            pools["math"].append((q, a))
            if len(pools["math"]) >= max_per_domain:
                break

    # 4. CODE: ise-uiuc/Magicoder-OSS-Instruct-75K
    p_code = hf_hub_download("ise-uiuc/Magicoder-OSS-Instruct-75K", "data-oss_instruct-decontaminated.jsonl", repo_type="dataset")
    with open(p_code, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            q = row.get("problem", "").strip()
            a = row.get("solution", "").strip()
            if clean_utf8(q) and len(q) <= 1500 and clean_utf8(a):
                pools["code"].append((q, a))
                if len(pools["code"]) >= max_per_domain:
                    break

    return pools


def make_long_prompt(dom: str, pool, idx: int, target_chars: int, rng: random.Random):
    n = len(pool)
    refs = []
    cur_len = 0
    k = 1
    while cur_len < target_chars and k < 14:
        rp, rc = pool[(idx * 11 + k * 29 + rng.randint(0, 17)) % n]
        sn = f"[Reference {k}]\n{rp}\n{rc[:1400]}\n"
        refs.append(sn)
        cur_len += len(sn)
        k += 1

    task_p, _ = pool[(idx * 11) % n]
    mode = idx % 3
    if dom == "ja":
        if mode == 0:
            sep = "\n---\n以上の参考文書を踏まえ、次の課題に詳しく回答してください：\n"
            q = task_p
        elif mode == 1:
            sep = "\n---\n上記の参考情報から重要な定義・手順・数値を正確に整理し、構造化してまとめてください。\n"
            q = ""
        else:
            sep = "\n---\n上記の内容を比較・分析したうえで、次の問いに具体的に答えてください：\n"
            q = task_p
    elif dom == "code":
        if mode == 0:
            sep = "\n---\nUsing the code context above as reference, solve the following programming task cleanly:\n"
            q = task_p
        elif mode == 1:
            sep = "\n---\nReview the code snippets above, identify edge cases or bugs, and write a clean refactored implementation with type hints:\n"
            q = ""
        else:
            sep = "\n---\nTaking the APIs and patterns above into account, implement the following:\n"
            q = task_p
    else:
        if mode == 0:
            sep = "\n---\nTaking the context above into account, now solve the following task thoroughly and independently:\n"
            q = task_p
        elif mode == 1:
            sep = "\n---\nSynthesize the key equations, definitions, and conclusions from the references above into a clear step-by-step summary:\n"
            q = ""
        else:
            sep = "\n---\nReferencing the material above where helpful, answer the following question in detail:\n"
            q = task_p

    return {"domain": dom, "prompt": "\n".join(refs) + sep + q}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--short-per-domain", type=int, default=15000, help="15,000 x 4 = 60,000 short prompts")
    ap.add_argument("--long-per-domain", type=int, default=5000, help="5,000 x 4 = 20,000 long (2K-3K) prompts")
    ap.add_argument("--seed", type=int, default=20260)
    args = ap.parse_args()

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    pools = load_domain_pools(max_per_domain=max(args.short_per_domain + 512, 35000))

    short_tr, short_va, long_tr, long_va = [], [], [], []
    for dom in ("code", "math", "en", "ja"):
        pool = pools[dom]
        rng.shuffle(pool)
        print(f"[Prompts] {dom}: {len(pool)} clean candidates", flush=True)
        val_pool = pool[:96]
        tr_pool = pool[96:]

        for p, _ in val_pool[:12]:
            short_va.append({"domain": dom, "prompt": p})
        n_short = min(len(tr_pool), args.short_per_domain)
        for i in range(args.short_per_domain):
            p, _ = tr_pool[i % n_short]
            short_tr.append({"domain": dom, "prompt": p})

        c_min, c_max = (3200, 4800) if dom == "ja" else (7200, 10400)
        for i in range(6):
            long_va.append(make_long_prompt(dom, val_pool[12:], i, (c_min + c_max) // 2, rng))
        for i in range(args.long_per_domain):
            long_tr.append(make_long_prompt(dom, tr_pool, i, rng.randint(c_min, c_max), rng))

    rng.shuffle(short_tr)
    rng.shuffle(long_tr)

    def dump(path: pathlib.Path, rows):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows):6d} -> {path}", flush=True)

    dump(out / "prompts_short_train.jsonl", short_tr)
    dump(out / "prompts_short_val.jsonl", short_va)
    dump(out / "prompts_long_train.jsonl", long_tr)
    dump(out / "prompts_long_val.jsonl", long_va)


if __name__ == "__main__":
    main()
