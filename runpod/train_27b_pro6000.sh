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
RUN_NAME="${RUN_NAME:-dpulse_qwen38_27b}"
SHORT_PER_DOM="${SHORT_PER_DOM:-1500}"    # 1500 x 4 = 6,000 short On-Policy seqs
LONG_PER_DOM="${LONG_PER_DOM:-400}"       #  400 x 4 = 1,600 long (1.5K-2.4K) On-Policy seqs
EPOCHS="${EPOCHS:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LR="${LR:-2.0e-4}"
MIN_LR="${MIN_LR:-1.5e-5}"
MAX_LEN="${MAX_LEN:-3072}"
N_ANCHORS="${N_ANCHORS:-64}"
TEACHER_BATCH_TOKENS="${TEACHER_BATCH_TOKENS:-6144}"
TEACHER_MAX_BATCH="${TEACHER_MAX_BATCH:-4}"
INIT_CKPT="${INIT_CKPT:-}"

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
# Stage 2: Fast Single-Load Pure On-Policy Generation via vLLM (BF16 on 96GB)
# ------------------------------------------------------------------
echo "=== [Stage 2/5] Generating Pure On-Policy Short + Long Corpora (vLLM single-load) ==="
python3 -u "${SCRIPT_DIR}/runpod/gen_onpolicy_vllm.py" \
    --model "${MODEL_ID}" \
    --work-dir "${WORK_DIR}" \
    --max-model-len 4096 \
    --gpu-mem-util 0.90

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
# Stage 4: Train DPulse Adapter (Batched Teacher + Vectorized + Fused KL)
# ------------------------------------------------------------------
echo "=== [Stage 4/5] Training DPulse on 1x RTX PRO 6000 96GB (BF16, batched teacher) ==="
INIT_ARGS=()
if [[ -n "${INIT_CKPT}" ]]; then
    INIT_ARGS=(--init-ckpt "${INIT_CKPT}")
fi
python3 -u "${SCRIPT_DIR}/scripts/train_dpulse.py" \
    --model "${MODEL_ID}" \
    --train-data "${WORK_DIR}/data/train_all_onpolicy.jsonl" \
    --val-data "${WORK_DIR}/data/val_all_onpolicy.jsonl" \
    --out-dir "${WORK_DIR}/checkpoints" \
    --run-name "${RUN_NAME}" \
    --single-gpu --dtype bf16 \
    --max-len "${MAX_LEN}" \
    --n-anchors "${N_ANCHORS}" \
    --teacher-batch-tokens "${TEACHER_BATCH_TOKENS}" \
    --teacher-max-batch "${TEACHER_MAX_BATCH}" \
    --epochs "${EPOCHS}" \
    --grad-accum "${GRAD_ACCUM}" \
    --lr "${LR}" \
    --min-lr "${MIN_LR}" \
    --weight-decay 0.02 \
    --slot-weights "1.6,1.4,0.8,0.4" \
    --local-win 256 \
    --coarse-rope-theta 500000.0 \
    --coarse-lr-mult 2.0 \
    --eval-every 200 \
    "${INIT_ARGS[@]}" \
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
