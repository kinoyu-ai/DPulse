"""Build a clean multilingual (en + ja + code + math) top-V_sub draft-vocab index table (int32 IDs only, zero model weights)."""
import argparse, collections, glob, json
import numpy as np
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="On-policy JSONL file")
    ap.add_argument("--out", required=True, help="Output .npy int32 array")
    ap.add_argument("--vocab-size", type=int, default=49152)
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-9B", help="HF model ID or local snapshot path for tokenizer")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    max_vocab = max(int(getattr(tok, "vocab_size", 0) or 0), len(tok))
    v_sub = min(args.vocab_size, max_vocab)

    cnt = collections.Counter()
    tot = 0
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ids = tok.encode(r.get("text") or (r["prompt"] + r.get("completion", "")), add_special_tokens=False)
            cnt.update(ids)
            tot += len(ids)

    # Always include byte-level / ASCII / special control tokens (0..255 + EOS)
    selected = [tid for tid, _ in cnt.most_common(v_sub)]
    sel_set = set(selected)
    for tid in range(min(2048, max_vocab)):
        if len(selected) >= v_sub:
            break
        if tid not in sel_set:
            selected.append(tid)
            sel_set.add(tid)
    # Pad with sequential low-ID BPE merges up to v_sub
    tid = 0
    while len(selected) < v_sub and tid < max_vocab:
        if tid not in sel_set:
            selected.append(tid)
            sel_set.add(tid)
        tid += 1

    arr = np.array(sorted(selected[: v_sub]), dtype=np.int32)
    covered = sum(c for k, c in cnt.items() if k in sel_set)
    np.save(args.out, arr)
    print(f"Saved d2t ({len(arr)} ids) -> {args.out} | Corpus token coverage: {covered/max(1,tot)*100:.3f}% ({len(cnt)} unique seen)")


if __name__ == "__main__":
    main()
