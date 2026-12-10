#!/usr/bin/env bash
# Turnkey MTP-Free DPulse v4 Training & Export for Qwen3.8-27B (or any 27B/32B HF Transformer)
# Tuned for 1x NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7) on RunPod.
#
# VRAM Budget on 1x RTX PRO 6000 96GB (BF16, text-only, anchor-only lm_head):
#   - Frozen 27B text backbone (zero vision tower, zero MTP): ~54 GB
#   - DPulse adapter (~195M params, FP32 weights + AdamW):     ~3.1 GB
#   - Activations (max_len=2048, anchor-only lm_head):         ~4-6 GB
#   -> Peak VRAM: ~62-64 GB / 96 GB (30+ GB headroom!)
#
# Usage:
#   export MODEL_ID="Qwen/Qwen3.5-27B"          # or your Qwen3.8-27B HF repo / local path
#   export HF_TOKEN="hf_..."                    # if private/gated model
#   bash runpod/train_27b_pro6000.sh
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:$PYTHONPATH}"
export WORK_DIR="${WORK_DIR:-/workspace/dpulse_27b}"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER=1

MODEL_ID="${MODEL_ID:?Set MODEL_ID to your Qwen3.8-27B Hugging Face repo ID or local path}"
RUN_NAME="${RUN_NAME:-dpulse_qwen38_27b_v4}"
SHORT_PER_DOM="${SHORT_PER_DOM:-1500}"    # 1500 x 4 = 6,000 short On-Policy seqs
LONG_PER_DOM="${LONG_PER_DOM:-400}"       #  400 x 4 = 1,600 long (1.5K-2.4K) On-Policy seqs
EPOCHS="${EPOCHS:-2}"
LR="${LR:-2.0e-4}"
MIN_LR="${MIN_LR:-1.5e-5}"

mkdir -p "${WORK_DIR}/data" "${WORK_DIR}/checkpoints" "${WORK_DIR}/exports" "${WORK_DIR}/logs"

echo "================================================================="
echo "  DPulse v4 (MTP-Free + Long-Context) 27B Pipeline (RTX PRO 6000)"
echo "  MODEL_ID : ${MODEL_ID}"
echo "  WORK_DIR : ${WORK_DIR}"
echo "  RUN_NAME : ${RUN_NAME}"
echo "================================================================="

# ------------------------------------------------------------------
# Stage 1: Prepare 4-Domain Short + Long Prompt Pools
# ------------------------------------------------------------------
if [[ ! -f "${WORK_DIR}/data/prompts_short_train.jsonl" ]]; then
    echo "=== [Stage 1/5] Preparing clean UTF-8 4-domain short + long prompts ==="
    python3 -u "${SCRIPT_DIR}/runpod/prepare_4domain_prompts.py" \
        --out-dir "${WORK_DIR}/data" \
        --short-per-domain "${SHORT_PER_DOM}" \
        --long-per-domain "${LONG_PER_DOM}"
fi

# ------------------------------------------------------------------
# Stage 2: Fast Pure On-Policy Generation via vLLM (BF16 on 96GB)
# ------------------------------------------------------------------
gen_onpolicy() {
    local in_file="$1"
    local out_file="$2"
    local max_tok="$3"
    local max_model_len="$4"
    if [[ -f "${out_file}" ]]; then
        echo "[Skip] ${out_file} already exists ($(wc -l < "${out_file}") lines)."
        return
    fi
    python3 -u - "${MODEL_ID}" "${in_file}" "${out_file}" "${max_tok}" "${max_model_len}" <<'PY'
import json, sys
model_id, in_path, out_path, max_tok, max_len = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
items = [json.loads(l) for l in open(in_path, encoding="utf-8") if l.strip()]
prompts = []
for idx, it in enumerate(items):
    raw = it["prompt"]
    # Mix 50% chat template + 50% raw completion for strong generalization across both modes
    if idx % 2 == 1:
        prompts.append(f"<|im_start|>user\n{raw}<|im_end|>\n<|im_start|>assistant\n")
    else:
        prompts.append(raw)

try:
    from vllm import LLM, SamplingParams
    print(f"[vLLM] Generating {len(prompts)} pure On-Policy completions (max_tokens={max_tok}, max_model_len={max_len})...", flush=True)
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=max_len,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    sp = SamplingParams(temperature=0.0, max_tokens=max_tok, repetition_penalty=1.0)
    outs = llm.generate(prompts, sp)
    with open(out_path, "w", encoding="utf-8") as f:
        for it, p, o in zip(items, prompts, outs):
            comp = o.outputs[0].text
            if comp and "\ufffd" not in comp and len(comp) >= 24:
                f.write(json.dumps({"domain": it["domain"], "prompt": p, "completion": comp}, ensure_ascii=False) + "\n")
except Exception as e:
    print(f"[Fallback] vLLM failed ({e}); falling back to HF transformers.generate...", flush=True)
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    try:
        mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True).eval()
    except Exception:
        from transformers import AutoModelForImageTextToText
        mdl = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True).eval()
    bs = 8 if max_len <= 1024 else 2
    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(0, len(items), bs):
            b_it, b_pr = items[i:i+bs], prompts[i:i+bs]
            enc = tok(b_pr, return_tensors="pt", padding=True, truncation=True, max_length=max_len - max_tok).to("cuda:0")
            with torch.no_grad():
                gen = mdl.generate(**enc, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.pad_token_id)
            in_l = enc["input_ids"].shape[1]
            for it, p, g in zip(b_it, b_pr, gen):
                comp = tok.decode(g[in_l:], skip_special_tokens=True)
                if comp and "\ufffd" not in comp and len(comp) >= 24:
                    f.write(json.dumps({"domain": it["domain"], "prompt": p, "completion": comp}, ensure_ascii=False) + "\n")
            if (i // bs) % 20 == 0:
                print(f"[HF Gen] {min(i+bs, len(items))}/{len(items)}", flush=True)
PY
}

echo "=== [Stage 2/5] Generating Pure On-Policy Short + Long Corpora ==="
gen_onpolicy "${WORK_DIR}/data/prompts_short_val.jsonl"   "${WORK_DIR}/data/val_short_onpolicy.jsonl"   320 2048
gen_onpolicy "${WORK_DIR}/data/prompts_long_val.jsonl"    "${WORK_DIR}/data/val_long_onpolicy.jsonl"    280 4096
gen_onpolicy "${WORK_DIR}/data/prompts_short_train.jsonl" "${WORK_DIR}/data/train_short_onpolicy.jsonl" 320 2048
gen_onpolicy "${WORK_DIR}/data/prompts_long_train.jsonl"  "${WORK_DIR}/data/train_long_onpolicy.jsonl"  280 4096

cat "${WORK_DIR}/data/train_short_onpolicy.jsonl" "${WORK_DIR}/data/train_long_onpolicy.jsonl" > "${WORK_DIR}/data/train_all_onpolicy.jsonl"
cat "${WORK_DIR}/data/val_short_onpolicy.jsonl"   "${WORK_DIR}/data/val_long_onpolicy.jsonl"   > "${WORK_DIR}/data/val_all_onpolicy.jsonl"
echo "[Data] Combined train=$(wc -l < "${WORK_DIR}/data/train_all_onpolicy.jsonl"), val=$(wc -l < "${WORK_DIR}/data/val_all_onpolicy.jsonl")"

# ------------------------------------------------------------------
# Stage 3: Build D2T Vocabulary Shortlists (49,152 & 32,768)
# ------------------------------------------------------------------
echo "=== [Stage 3/5] Building D2T Vocabulary Tables ==="
python3 -u "${SCRIPT_DIR}/scripts/build_d2t.py" \
    --model-id "${MODEL_ID}" \
    --data "${WORK_DIR}/data/train_all_onpolicy.jsonl" \
    --vocab-size 49152 \
    --out "${WORK_DIR}/data/d2t_49152.npy"

python3 -u "${SCRIPT_DIR}/scripts/build_d2t.py" \
    --model-id "${MODEL_ID}" \
    --data "${WORK_DIR}/data/train_all_onpolicy.jsonl" \
    --vocab-size 32768 \
    --out "${WORK_DIR}/data/d2t_32768.npy"

# ------------------------------------------------------------------
# Stage 4: Train MTP-Free DPulse v4 Adapter (Short + Long Curriculum)
# ------------------------------------------------------------------
echo "=== [Stage 4/5] Training MTP-Free DPulse v4 on 1x RTX PRO 6000 96GB (BF16) ==="
python3 -u "${SCRIPT_DIR}/scripts/train_dpulse.py" \
    --model "${MODEL_ID}" \
    --train-data "${WORK_DIR}/data/train_all_onpolicy.jsonl" \
    --val-data "${WORK_DIR}/data/val_all_onpolicy.jsonl" \
    --out-dir "${WORK_DIR}/checkpoints" \
    --run-name "${RUN_NAME}" \
    --single-gpu --dtype bf16 \
    --max-len 2560 \
    --n-anchors 48 \
    --epochs "${EPOCHS}" \
    --grad-accum 8 \
    --lr "${LR}" \
    --min-lr "${MIN_LR}" \
    --weight-decay 0.02 \
    --slot-weights "1.6,1.4,0.8,0.4" \
    --local-win 256 \
    --coarse-rope-theta 500000.0 \
    --coarse-lr-mult 2.0 \
    --eval-every 100 \
    2>&1 | tee "${WORK_DIR}/logs/${RUN_NAME}.log"

BEST_CKPT="${WORK_DIR}/checkpoints/${RUN_NAME}_best_k2.pt"
[[ -f "${BEST_CKPT}" ]] || BEST_CKPT="${WORK_DIR}/checkpoints/${RUN_NAME}_final.pt"

# ------------------------------------------------------------------
# Stage 5: Export Portable GGUFs (llama.cpp) + SafeTensors (vLLM/SGLang/TRT-LLM)
# ------------------------------------------------------------------
echo "=== [Stage 5/5] Exporting GGUF & SafeTensors Bundles ==="
python3 -u "${SCRIPT_DIR}/dpulse/export_gguf.py" \
    --ckpt "${BEST_CKPT}" --d2t-npy "${WORK_DIR}/data/d2t_49152.npy" --quant q4_0 \
    --out "${WORK_DIR}/exports/${RUN_NAME}_d2t49k_q4_0.gguf"

python3 -u "${SCRIPT_DIR}/dpulse/export_gguf.py" \
    --ckpt "${BEST_CKPT}" --d2t-npy "${WORK_DIR}/data/d2t_32768.npy" --quant q4_0 \
    --out "${WORK_DIR}/exports/${RUN_NAME}_d2t32k_q4_0.gguf"

python3 -u "${SCRIPT_DIR}/dpulse/export_gguf.py" \
    --ckpt "${BEST_CKPT}" --quant q4_0 \
    --out "${WORK_DIR}/exports/${RUN_NAME}_full_q4_0.gguf"

python3 -u "${SCRIPT_DIR}/dpulse/export_gguf.py" \
    --ckpt "${BEST_CKPT}" --d2t-npy "${WORK_DIR}/data/d2t_49152.npy" --quant q8_0 \
    --out "${WORK_DIR}/exports/${RUN_NAME}_d2t49k_q8_0.gguf"

python3 -u "${SCRIPT_DIR}/dpulse/export_safetensors.py" \
    --ckpt "${BEST_CKPT}" --d2t-npy "${WORK_DIR}/data/d2t_49152.npy" --dtype bf16 \
    --out-dir "${WORK_DIR}/exports/safetensors_d2t49k_bf16"

ls -lh "${WORK_DIR}/exports/" "${WORK_DIR}/exports/safetensors_d2t49k_bf16/"

if [[ -n "${HF_UPLOAD_REPO:-}" ]]; then
    echo "=== Uploading DPulse adapter artifacts (ZERO base weights) to ${HF_UPLOAD_REPO} ==="
    python3 -u - "${HF_UPLOAD_REPO}" "${WORK_DIR}/exports" <<'PY'
import sys
from huggingface_hub import HfApi
repo_id, exp_dir = sys.argv[1], sys.argv[2]
api = HfApi()
api.create_repo(repo_id, private=True, exist_ok=True)
api.upload_folder(folder_path=exp_dir, repo_id=repo_id, path_in_repo="qwen3.8-27b")
print(f"[Uploaded] {exp_dir} -> https://huggingface.co/{repo_id} (private)")
PY
fi

echo ""
echo "[DONE] DPulse v4 27B training & export complete -> ${WORK_DIR}/exports/"
