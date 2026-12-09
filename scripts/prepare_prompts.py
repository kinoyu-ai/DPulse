"""Fetch diverse clean UTF-8 4-domain (code/math/en/ja) training and disjoint validation prompts from public HF datasets."""
import argparse, hashlib, json, pathlib, random, urllib.parse, urllib.request


def fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int = 100):
    url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode({
        "dataset": dataset, "config": config, "split": split, "offset": offset, "length": length,
    })
    req = urllib.request.Request(url, headers={"User-Agent": "DPulse-DatasetFetcher/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [r["row"] for r in data.get("rows", [])]


def is_clean_utf8(s: str, min_len: int = 20, max_len: int = 1800) -> bool:
    if not isinstance(s, str):
        return False
    s = s.strip()
    if len(s) < min_len or len(s) > max_len:
        return False
    if "\ufffd" in s or "\x00" in s:
        return False
    try:
        s.encode("utf-8").decode("utf-8")
    except Exception:
        return False
    return True


def sha1(s: str) -> str:
    return hashlib.sha1(s.strip().encode("utf-8")).hexdigest()


def collect_domain(domain: str, sources, target_n: int, forbidden: set):
    seen = set(forbidden)
    items = []
    for ds, cfg, split, fn, max_pages in sources:
        for page in range(max_pages):
            if len(items) >= target_n:
                break
            try:
                rows = fetch_hf_rows(ds, cfg, split, offset=page * 100, length=100)
                if not rows:
                    break
                for row in rows:
                    txt = fn(row)
                    if not is_clean_utf8(txt):
                        continue
                    txt = txt.strip()
                    if domain == "ja" and not any("\u3040" <= c <= "\u30ff" or "\u4e00" <= c <= "\u9fff" for c in txt):
                        continue
                    h = sha1(txt)
                    if h in seen:
                        continue
                    seen.add(h)
                    items.append({"domain": domain, "source": ds, "prompt": txt})
                    if len(items) >= target_n:
                        break
            except Exception as e:
                print(f"  [warn] {ds} page {page}: {e}")
                break
        if len(items) >= target_n:
            break
    print(f"Domain {domain:4s}: collected {len(items)} clean UTF-8 prompts")
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data", help="Output directory for train_prompts.jsonl and val_prompts.jsonl")
    ap.add_argument("--exclude-eval", default="eval/eval_prompts.json", help="Eval JSON file to exclude from train/val")
    ap.add_argument("--per-domain", type=int, default=1008, help="Total prompts per domain (val + train)")
    ap.add_argument("--val-per-domain", type=int, default=8, help="Disjoint validation prompts per domain")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    forbidden = set()
    excl = pathlib.Path(args.exclude_eval)
    if excl.exists():
        for it in json.load(open(excl, encoding="utf-8")):
            forbidden.add(sha1(it["prompt"]))

    sources = {
        "code": [
            ("ise-uiuc/Magicoder-Evol-Instruct-110K", "default", "train", lambda r: r.get("instruction", ""), 16),
            ("sahil2801/CodeAlpaca-20k", "default", "train",
             lambda r: (r.get("instruction", "") + ("\n" + r.get("input", "") if r.get("input") else "")), 16),
        ],
        "math": [
            ("openai/gsm8k", "main", "train", lambda r: r.get("question", ""), 16),
            ("meta-math/MetaMathQA", "default", "train", lambda r: r.get("query", ""), 16),
        ],
        "en": [
            ("HuggingFaceH4/ultrachat_200k", "default", "train_sft", lambda r: r.get("prompt", ""), 16),
            ("tatsu-lab/alpaca", "default", "train",
             lambda r: (r.get("instruction", "") + ("\n" + r.get("input", "") if r.get("input") else "")), 16),
        ],
        "ja": [
            ("kunishou/databricks-dolly-15k-ja", "default", "train",
             lambda r: (r.get("instruction", "") + ("\n" + r.get("input", "") if r.get("input") else "")), 16),
            ("llm-jp/oasst2-21k-ja", "default", "train",
             lambda r: (r.get("conversations", [{}])[0].get("value", "") if isinstance(r.get("conversations"), list) and r.get("conversations") else ""), 16),
            ("izumi-lab/llm-japanese-dataset", "default", "train",
             lambda r: (r.get("instruction", "") + ("\n" + r.get("input", "") if r.get("input") else "")), 16),
        ],
    }

    rng = random.Random(2026)
    all_train, all_val = [], []
    for dom, srcs in sources.items():
        items = collect_domain(dom, srcs, args.per_domain, forbidden)
        rng.shuffle(items)
        all_val.extend(items[: args.val_per_domain])
        all_train.extend(items[args.val_per_domain :])

    rng.shuffle(all_train)
    with open(out_dir / "train_prompts.jsonl", "w", encoding="utf-8") as f:
        for it in all_train:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(out_dir / "val_prompts.jsonl", "w", encoding="utf-8") as f:
        for it in all_val:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Saved {len(all_train)} train prompts and {len(all_val)} disjoint val prompts to {out_dir}")


if __name__ == "__main__":
    main()
