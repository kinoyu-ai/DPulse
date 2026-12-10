"""Prepare clean UTF-8 4-domain (code/math/en/ja) short + long prompt sets for DPulse training on RunPod.

Uses direct huggingface_hub.hf_hub_download (avoids datasets-server HTTP 429 rate limits).
Outputs:
  - <out_dir>/prompts_short_train.jsonl  (default 6,000 prompts: 1,500 per domain)
  - <out_dir>/prompts_short_val.jsonl    (32 prompts: 8 per domain, strictly disjoint)
  - <out_dir>/prompts_long_train.jsonl   (default 1,600 long prompts ~1.5K-2.4K tok: 400 per domain)
  - <out_dir>/prompts_long_val.jsonl     (16 long prompts: 4 per domain, strictly disjoint)
"""

import argparse
import json
import pathlib
import random
from huggingface_hub import hf_hub_download


def clean_utf8(s: str) -> bool:
    return bool(s) and ("\ufffd" not in s) and len(s.strip()) >= 20


def load_domain_pools():
    pools = {"en": [], "ja": [], "code": [], "math": []}

    # 1. EN: yahma/alpaca-cleaned
    p_en = hf_hub_download("yahma/alpaca-cleaned", "alpaca_data_cleaned.json", repo_type="dataset")
    for row in json.load(open(p_en, encoding="utf-8")):
        inst = row.get("instruction", "").strip()
        inp = row.get("input", "").strip()
        out = row.get("output", "").strip()
        pr = f"{inst}\n\n{inp}" if inp else inst
        if clean_utf8(pr) and len(pr) <= 1200 and clean_utf8(out):
            pools["en"].append((pr, out))

    # 2. JA: kunishou/databricks-dolly-15k-ja
    p_ja = hf_hub_download("kunishou/databricks-dolly-15k-ja", "databricks-dolly-15k-ja.json", repo_type="dataset")
    for row in json.load(open(p_ja, encoding="utf-8")):
        inst = row.get("instruction", "").strip()
        ctx = row.get("input", "").strip()
        out = row.get("output", "").strip()
        pr = f"{inst}\n\n{ctx}" if ctx else inst
        if clean_utf8(pr) and len(pr) <= 800 and clean_utf8(out):
            pools["ja"].append((pr, out))

    # 3. MATH: meta-math/MetaMathQA
    p_math = hf_hub_download("meta-math/MetaMathQA", "MetaMathQA-395K.json", repo_type="dataset")
    for row in json.load(open(p_math, encoding="utf-8"))[:20000]:
        q = row.get("query", "").strip()
        a = row.get("response", "").strip()
        if clean_utf8(q) and len(q) <= 1000 and clean_utf8(a):
            pools["math"].append((q, a))

    # 4. CODE: ise-uiuc/Magicoder-OSS-Instruct-75K
    p_code = hf_hub_download("ise-uiuc/Magicoder-OSS-Instruct-75K", "data-oss_instruct-decontaminated.jsonl", repo_type="dataset")
    with open(p_code, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 20000:
                break
            row = json.loads(line)
            q = row.get("problem", "").strip()
            a = row.get("solution", "").strip()
            if clean_utf8(q) and len(q) <= 1400 and clean_utf8(a):
                pools["code"].append((q, a))

    return pools


def make_long_prompt(dom: str, pool, idx: int, target_chars: int):
    n = len(pool)
    refs = []
    cur_len = 0
    k = 1
    while cur_len < target_chars and k < 10:
        rp, rc = pool[(idx * 7 + k * 13) % n]
        sn = f"[Reference {k}]\n{rp}\n{rc[:1200]}\n"
        refs.append(sn)
        cur_len += len(sn)
        k += 1
    task_p, _ = pool[(idx * 7) % n]
    if dom == "ja":
        sep = "\n---\n以上の参考情報を踏まえたうえで、次の新しい課題に独立して詳しく回答してください：\n"
    else:
        sep = "\n---\nTaking the context above into account, now solve the following task thoroughly and independently:\n"
    return {"domain": dom, "prompt": "\n".join(refs) + sep + task_p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--short-per-domain", type=int, default=1500)
    ap.add_argument("--long-per-domain", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    pools = load_domain_pools()

    short_tr, short_va, long_tr, long_va = [], [], [], []
    for dom in ("code", "math", "en", "ja"):
        pool = pools[dom]
        rng.shuffle(pool)
        print(f"[Prompts] {dom}: {len(pool)} clean candidates", flush=True)
        # Strictly reserve first 64 for val (8 short + 4 long built from disjoint pool)
        val_pool = pool[:64]
        tr_pool = pool[64:]

        for p, _ in val_pool[:8]:
            short_va.append({"domain": dom, "prompt": p})
        for p, _ in tr_pool[: args.short_per_domain]:
            short_tr.append({"domain": dom, "prompt": p})

        c_min, c_max = (2400, 3600) if dom == "ja" else (5500, 8200)
        for i in range(4):
            long_va.append(make_long_prompt(dom, val_pool[8:], i, (c_min + c_max) // 2))
        for i in range(args.long_per_domain):
            long_tr.append(make_long_prompt(dom, tr_pool, i, rng.randint(c_min, c_max)))

    rng.shuffle(short_tr)
    rng.shuffle(long_tr)

    def dump(path: pathlib.Path, rows):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows):5d} -> {path}", flush=True)

    dump(out / "prompts_short_train.jsonl", short_tr)
    dump(out / "prompts_short_val.jsonl", short_va)
    dump(out / "prompts_long_train.jsonl", long_tr)
    dump(out / "prompts_long_val.jsonl", long_va)


if __name__ == "__main__":
    main()
