#!/usr/bin/env bash
# DPulse RunPod Bootstrap Script for 1x RTX PRO 6000 Blackwell (96GB GDDR7, sm_120)
# Usage: bash runpod/setup_runpod.sh
set -Eeuo pipefail

echo "=== [1/4] Checking GPU & Disk ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h / /workspace || df -h /

export WORK_ROOT="${WORK_ROOT:-/workspace}"
export HF_HOME="${WORK_ROOT}/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER=1
export PIP_CACHE_DIR="${WORK_ROOT}/pip_cache"
mkdir -p "${HF_HOME}" "${PIP_CACHE_DIR}"

echo "=== [2/4] Verifying Python & PyTorch (CUDA 12.8+ for Blackwell sm_120) ==="
python3 -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'Arch:', torch.cuda.get_device_capability(0))" || {
    echo "Installing PyTorch cu128..."
    pip install --upgrade pip
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
}

echo "=== [3/4] Installing DPulse dependencies (transformers, vllm, safetensors, gguf, hf_transfer) ==="
pip install --upgrade \
    "transformers>=4.57.0" \
    "accelerate>=1.0.0" \
    "safetensors>=0.4.5" \
    "gguf>=0.14.0" \
    "huggingface_hub[hf_transfer]>=0.28.0" \
    "numpy>=1.26.0" \
    "tqdm"

# Install vLLM for fast batched On-Policy generation (optional: script falls back to HF generate if unavailable)
pip install --upgrade "vllm>=0.8.0" || echo "[Warn] vLLM install failed; pipeline will fall back to HF generate."

# Optional speedup for Qwen3.5 / Qwen3.8 GatedDeltaNet linear-attention layers
pip install --no-build-isolation "causal-conv1d" "flash-linear-attention" || \
    echo "[Info] Optional FLA/causal-conv1d not installed (PyTorch fallback works cleanly on RTX PRO 6000)."

echo "=== [4/4] Verifying DPulse portability self-test ==="
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "${SCRIPT_DIR}/tests/test_portability.py"

echo ""
echo "[OK] RunPod RTX PRO 6000 environment ready!"
echo "     Next: export MODEL_ID='<HF_REPO_OR_LOCAL_PATH>' && bash runpod/train_27b_pro6000.sh"
