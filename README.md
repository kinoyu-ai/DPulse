# DPulse

**DPulse** is a lightweight hierarchical autoregressive speculative decoding adapter and `llama.cpp` runtime for **`Qwen/Qwen3.5-9B`**.

Inspired by hierarchical autoregressive language modeling (arXiv:2512.20687), DPulse separates token generation into a **low-rate coarse context encoder** (operating at 1/4 token frequency), a **context converter** projecting coarse states into prefix memory vectors, and a **recursive latent top-down decoder** over a bounded local fine window (`W=64`). All `K` draft tokens are predicted in a single recursive latent pass followed by **one batched `lm_head` projection**, completely eliminating sequential `lm_head` calls per draft token.

- **Adapter size**: `60.74M` trainable parameters (`64.9 MB` in `Q8_0` / `34.5 MB` in `Q4_0`) — **contains zero `Qwen3.5-9B` base model weights**.
- **Lossless quality**: Every drafted token is verified by the unmodified `Qwen3.5-9B` target model via standard speculative decoding verification (exact greedy output parity).
- **Backend-agnostic `llama.cpp` runtime**: Built strictly with standard GGML tensor operations (no hardware-specific custom kernels), with cached sliding-window K/V projections and fused `ingest + draft` graph execution (`~2.30–2.34 ms/round` at `K=2` on 1x Tesla V100).
- **License**: **CC BY-NC 4.0** (Non-Commercial — commercial use is strictly prohibited; see [LICENSE](LICENSE)).

---

## Benchmarks (1x Tesla V100 16GB, `llama.cpp` Standard CUDA Backend)

Target model: `Qwen3.5-9B-Q4_K_M.gguf` (`-ngl 99 -c 4096 -n 256 --temp 0 --repeat-penalty 1.0`), evaluated on clean UTF-8 prompts across four domains (`code`, `math`, `en`, `ja`).

### 1. Held-Out Disjoint Validation Suite (32 prompts: 8 per domain)

| Method | Adapter Size | Overall (`t/s`) | `code` (8) | `math` (8) | `en` (8) | `ja` (8) | Gain vs Base | MTP Gain Ratio | `acc_len` | Fused Step (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3.5-9B-Q4_K_M`) | — | 94.45 | 94.46 | 94.50 | 94.52 | 94.32 | — | 0.0% | 1.00 | — |
| Native MTP (`K=2`) | built-in | 128.80 | 130.42 | 138.05 | 118.78 | 127.97 | +34.36 t/s | 100.0% | 2.57 | — |
| **DPulse (`d2t49k-q8_0`, `K=2`)** | **64.9 MB** | **133.56** | **131.22** | **146.80** | **120.33** | **135.91** | **+39.12 t/s** | **113.9%** | **2.39** | **2.342 ms** |

- **1.414×** speedup over base `Qwen3.5-9B` and **+4.76 t/s faster than Native MTP** overall, outperforming Native MTP across **all 4 domains** (`code`, `math`, `en`, `ja`).
- Exact output match vs Native MTP: **31/32** prompts 100% character-for-character identical (1,196/1,197 chars identical on the 32nd due to standard CUDA batch-size FP tie-breaking).

### 2. Clean 4-Domain Quick Suite (`eval/eval_prompts.json`, 4 prompts)

| Method | Adapter Size | Overall (`t/s`) | `code` | `math` | `en` | `ja` | Gain vs Base | MTP Gain Ratio | `acc_len` | Fused Step (`ms`) | Exact vs MTP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3.5-9B-Q4_K_M`) | — | 94.64 | 94.77 | 94.63 | 94.52 | 94.63 | — | 0.0% | 1.00 | — | — |
| Native MTP (`K=2`) | built-in | 128.46 | 122.32 | 142.65 | 117.89 | 130.99 | +33.82 t/s | 100.0% | 2.55 | — | — |
| DPulse (`d2t49k-q8_0`, `K=1`) | 64.9 MB | 124.60 | 121.80 | 130.64 | 121.46 | 124.50 | +29.96 t/s | 88.6% | 1.82 | 1.386 ms | 4/4 |
| **DPulse (`d2t49k-q4_0`, `K=2`)** | **34.5 MB** | **126.49** | **122.41** | **140.97** | **115.80** | **126.76** | **+31.85 t/s** | **94.2%** | **2.25** | **2.304 ms** | **4/4** |
| **DPulse (`d2t49k-q8_0`, `K=2`)** | **64.9 MB** | **125.58** | **122.85** | **140.26** | **116.04** | **123.18** | **+30.95 t/s** | **91.5%** | **2.25** | **2.455 ms** | **4/4** |
| DPulse (`full-q8_0`, `K=2`) | 64.7 MB | 121.19 | 118.55 | 134.26 | 111.62 | 120.33 | +26.55 t/s | 78.5% | 2.30 | 3.360 ms | 4/4 |
| Zero-adapter hierarchical baseline | dummy | — | — | — | — | — | — | — | 1.00 (0.0% acc) | 1.69 ms | — |

---

## Architecture

DPulse (`dpulse/model.py`, `llama_cpp/src/llama-dpulse.cpp`) reuses the target model's frozen `tok_embd`, NextN/MTP full-attention layer (`blk.32`), `output_norm`, and `output` projection at runtime, adding only a lightweight `60.74M`-parameter hierarchical adapter:

1. **Context Chunker (`C_enc = 4`) & Coarse Context Encoder**: Compresses verified target `(e, h)` states (`4096 -> 512`), groups every 4 tokens into a coarse chunk (`2048 -> 1024`), and encodes long-range history with a 1-layer causal GQA Transformer at 1/4 token rate.
2. **Context Converter (`R = 4`)**: Maps the latest coarse state into `R = 4` 4096-dim prefix vectors with learned per-head attention bias (`coarse_attn_bias`).
3. **Bounded Local Fine Window (`W = 64`) with Cached K/V**: Maintains a sliding window of the most recent 64 verified tokens; keys and values (`k_eh_win`, `v_eh_win`) and pre-RoPE'd prefix states (`k_u_prefix`, `v_u_prefix`) are cached incrementally on device during `ingest`, eliminating per-round context K/V re-projection.
4. **Recursive Latent Top-Down Decoder (RecGen)**: For draft slot `j = 0`, feeds the exact verified anchor token embedding `e(t_p)`. For slots `j >= 1`, a SwiGLU **Latent Embedding Predictor** (`4096 -> 2048 -> 4096`) predicts the next latent token embedding directly from `h_{j-1}` without calling `lm_head`, paired with slot-gated LoRA (`r = 64`) on `blk.32`.
5. **Single Batched `lm_head` + Optional Runtime `d2t` Slicing**: Projects all `K` hidden states `[h_0, ..., h_{K-1}]` in a single batched `ggml_mul_mat` + GPU `argmax`. When `dpulse.d2t` (a 49,152-entry `int32` multilingual token ID index table covering `98.55%` of held-out 4-domain tokens) is present in the adapter GGUF, `llama.cpp` slices `model.output` on device once at load time — zero base weights are stored in the adapter file.

---

## Repository Structure

```text
DPulse/
├── LICENSE                             # CC BY-NC 4.0 (Non-Commercial)
├── README.md
├── requirements.txt
├── dpulse/
│   ├── __init__.py
│   ├── model.py                        # DPulseV2Config & DPulseV2Adapter (PyTorch)
│   └── export_gguf.py                  # Export adapter to GGUF (Q8_0 / Q4_0 / F16, zero base weights)
├── scripts/
│   ├── prepare_prompts.py              # Clean UTF-8 4-domain public HF prompt collector
│   ├── gen_onpolicy.py                 # On-policy Qwen3.5-9B data generator via llama-server
│   ├── build_d2t.py                    # Multilingual draft-vocab index table builder (int32 IDs only)
│   ├── train_dpulse.py                 # Online 248K full-vocab KL + latent embedding + RecGen trainer
│   └── eval_dpulse.py                  # 4-domain benchmark & lossless exact-match verifier
├── eval/
│   ├── eval_prompts.json               # 4-domain clean UTF-8 evaluation prompts
│   └── val_prompts.jsonl               # 32 disjoint held-out validation prompts (8 per domain)
└── llama_cpp/
    ├── src/llama-dpulse.cpp            # Fused KV-cached GGML backend-agnostic DPulse runtime
    ├── common/speculative-dpulse.h     # GGUF adapter loader header
    ├── common/speculative-dpulse.cpp   # GGUF adapter loader implementation
    └── patches/dpulse_hooks_reference.txt  # Exact integration hooks for llama.cpp
```

---

## Quickstart & Reproduction

### 1. Integrate DPulse into `llama.cpp` and Build

Copy `llama_cpp/src/llama-dpulse.cpp`, `llama_cpp/common/speculative-dpulse.h`, and `llama_cpp/common/speculative-dpulse.cpp` into your `llama.cpp` checkout (with Qwen3.5 MTP/NextN support), apply the hooks listed in `llama_cpp/patches/dpulse_hooks_reference.txt`, and build:

```bash
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-speculative-simple llama-completion llama-server -j$(nproc)
```

### 2. Run Inference with Trained DPulse Adapter

Download a trained DPulse adapter GGUF (e.g. `dpulse-qwen3.5-9b-d2t49k-q8_0.gguf`) and run lossless speculative decoding alongside `Qwen3.5-9B-Q4_K_M.gguf`:

```bash
./build/bin/llama-speculative-simple \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  -ngl 99 -c 4096 -n 256 --temp 0 --repeat-penalty 1.0 \
  --spec-type draft-dpulse \
  --spec-draft-n-max 2 --spec-draft-n-min 1 \
  --dpulse-draft /path/to/dpulse-qwen3.5-9b-d2t49k-q8_0.gguf \
  -p "Write a thread-safe LRU cache with TTL in Python."
```

### 3. Reproduce Training & Evaluation from Scratch

```bash
pip install -r requirements.txt

# 1. Collect clean UTF-8 4-domain prompts (code / math / en / ja)
python scripts/prepare_prompts.py --out-dir data --exclude-eval eval/eval_prompts.json

# 2. Generate on-policy completions from Qwen3.5-9B
python scripts/gen_onpolicy.py \
  --server-bin /path/to/llama-server \
  --model /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --prompts data/train_prompts.jsonl --out data/train_onpolicy.jsonl \
  --limit 3200 --n-predict 320 --slots-per-gpu 8 --gpus 0,1 --mix-chat

python scripts/gen_onpolicy.py \
  --server-bin /path/to/llama-server \
  --model /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --prompts data/val_prompts.jsonl --out data/val_onpolicy.jsonl \
  --limit 32 --n-predict 352 --slots-per-gpu 4 --gpus 0,1

# 3. Build multilingual draft-vocab index table (int32 IDs only, zero model weights)
python scripts/build_d2t.py --data data/train_onpolicy.jsonl --out data/d2t_49152.npy --vocab-size 49152

# 4. Train DPulse adapter (2x 16GB GPUs: Stage 1 + Stage 2 slot-focused refinement)
python scripts/train_dpulse.py \
  --train-data data/train_onpolicy.jsonl --val-data data/val_onpolicy.jsonl \
  --teacher-snapshot /path/to/Qwen3.5-9B-hf-snapshot \
  --out-dir checkpoints --run-name dpulse_k4 \
  --max-draft-k 4 --epochs 2 --grad-accum 8 \
  --lr 2.0e-4 --min-lr 1.0e-5 --weight-decay 0.03 \
  --slot-weights 0.7,1.45,1.15,0.75 --beta-emb 2.5 --alpha-rec 0.5

# 5. Export GGUF adapter (zero base model weights)
python dpulse/export_gguf.py \
  --ckpt checkpoints/dpulse_k4_final.pt \
  --out checkpoints/dpulse-qwen3.5-9b-d2t49k-q8_0.gguf \
  --quant q8_0 --d2t-npy data/d2t_49152.npy

# 6. Evaluate throughput & lossless exact parity across all 4 domains
python scripts/eval_dpulse.py \
  --bin-dir /path/to/llama.cpp/build/bin \
  --model /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --prompts eval/val_prompts.jsonl \
  --dpulse checkpoints/dpulse-qwen3.5-9b-d2t49k-q8_0.gguf \
  --k-list 2 --per-domain-summary
```

---

## License

This project is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)**. Commercial use of the code, trained adapter weights, or derivative works is prohibited. See [LICENSE](LICENSE) for full details.

---

## References

- Fujitsu Research, *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, arXiv:2512.20687 (ACL 2026). https://arxiv.org/abs/2512.20687
