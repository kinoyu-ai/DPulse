<div align="center">

# DPulse

**Ultra-Low-VRAM Hierarchical Speculative Decoding for Large Language Models**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Kinoyu--ai%2FDPulse-blue)](https://huggingface.co/Kinoyu-ai/DPulse)
[![llama.cpp](https://img.shields.io/badge/Runtime-llama.cpp--dpulse-orange)](https://github.com/kinoyu-ai/llama.cpp-dpulse)
[![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)
[![Reference](https://img.shields.io/badge/Inspired%20by-arXiv%3A2512.20687-b31b1b.svg)](https://arxiv.org/abs/2512.20687)

</div>

**DPulse** is a memory-efficient, lossless speculative decoding adapter and runtime designed to accelerate LLM inference with **minimal VRAM overhead** — **`73 MB`** for 9B models and **`110 MB`** for 27B models (**10×–12× smaller** than typical MTP heads or standalone draft models).

Inspired by hierarchical autoregressive modeling (*PHOTON*, arXiv:2512.20687), DPulse shares the target model's frozen embeddings, final full-attention layer, and `lm_head` while bounding its own draft KV cache to a fixed local window (`W = 256`) plus a 1/4-rate compressed coarse context (`R = 4` prefix slots). This delivers **1.3×–1.74× lossless speedups** with **O(1) constant draft latency (`1.65–2.8 ms/round`)** across short and long contexts (`12K+` tokens) — even on VRAM-constrained 8 GB and 16 GB GPUs.

> **Availability Notice:** This repository (including code, documentation, and associated checkpoints) may be made private or taken offline at any time without prior notice.

---

## News

- **[2026-12]** **4× Scaled `Qwen/Qwen3.8-27B` Adapter (`~29.2K` On-Policy Seqs)**: Continued training with our optimized batched-teacher pipeline (`val_kl: 1.616 → 1.330`, slot accuracies `[80.1, 67.3, 57.0, 49.6]%`) at the same **`110.5 MB`** footprint — lifting 2x Tesla V100 multi-GPU performance across every suite (`Held-Out 12`: `DP_K2` **`56.71 t/s`** / `84.6%` MTP gain, `NG6_M16+DP_K2` **`58.32 t/s`** / **`91.7%` MTP gain**; `16K` Unseen Long: **`50.42 t/s`** / **`1.45×`** / `73.6%` MTP gain, **28/28 exact match**).
- **[2026-12]** **O(1) `ngram-mod` + DPulse Hybrid Mode (Zero Retraining)**: Updated `llama.cpp-dpulse` with lossless composite `--spec-type ngram-mod,draft-dpulse` support for **both `Qwen3.8-27B` and `Qwen3.5-9B`** (`+16 MB` CPU RAM, `O(1)` `< 0.001 ms/round` lookup, `O(1)` VRAM). On 1x Tesla V100 (`Qwen3.5-9B`), `NG6_M16 + DPulse (K=2)` reaches **`141.88 t/s`** (`139.2%` MTP gain) on Held-Out 12 and **`115.46–144.54 t/s`** (**`142.5%–166.7%` MTP gain**, `τ` up to `5.09`) across `2K–16K` unseen long contexts and copy/edit tasks.
- **[2026-12]** **4× Scaled `Qwen/Qwen3.5-9B` Adapter**: Retrained on **`17,992` pure On-Policy sequences** (`max_len = 3072`, `val_kl: 1.546 → 1.406`) with the same **`73.2 MB`** footprint — boosting Held-Out 12 (`K=2`) to **`129.06 t/s`** (`98.6%` MTP gain on V100) and **`109.73 t/s`** (`99.9%` MTP gain on idle RTX 3060 Ti 8GB).
- **[2026-12]** Released **Model-Agnostic Training & Dual Export** (`GGUF` + `SafeTensors/JSON`), a standalone PyTorch reference engine (`dpulse/runtime_ref.py`), and portability tests verified across 4 Transformer families (`Qwen3.5/3.8`, `Llama-3/Mistral`, `Gemma-3/Qwen3`, `Phi-3/4`).

---

## Why DPulse? (Memory & VRAM Efficiency)

Conventional speculative decoding adds substantial weight and KV-cache overhead that often pushes quantized models over 8 GB / 16 GB / 24 GB VRAM boundaries or forces shorter context lengths. DPulse minimizes both **weight VRAM** and **draft KV VRAM**:

| Speculative Method | Extra Weight VRAM (9B / 27B) | Total Extra VRAM @ 16K (9B) | Draft KV / Latency Scaling | Lossless? |
| :--- | :---: | :---: | :---: | :---: |
| Standalone Draft LLM *(0.5B–3B)* | ~350 MB – 2.0 GB | ~1.0 – 1.8 GB | `O(L)` KV / grows with `L` | Yes |
| Native MTP Head *(Qwen3.5 / 3.8)* | ~160 MB (Q4) – 770 MB / 1,300 MB | ~640 MiB *(~1.4 GiB @ 200K)* | `O(L)` KV / grows with `L` | Yes |
| **DPulse (`K=2`, Ours)** | **73.2 MB / 110.5 MB** | **~134 MiB** *(flat @ 200K)* | **Fixed `O(1)`** | **Yes** |
| **O(1) `ngram-mod` + DPulse (`K=2`)** | **73.2 MB / 110.5 MB** *(+16 MB CPU)* | **~152 MiB** *(flat @ 200K)* | **Fixed `O(1)`** | **Yes** |

### Core Design
1. **Zero Duplicate Backbone Weights**: Shares the target model's frozen `tok_embd`, final full-attention layer (`blk.31` on 9B, `blk.63` on 27B), and `lm_head` — no separate billion-parameter draft model or extra prediction head weights needed.
2. **Dual-Rate Hierarchical Context**: Compresses history at `1/4` token frequency (`C_enc = 4`) into `R = 4` coarse prefix vectors (`RoPE θ = 500,000`) while maintaining a bounded `W = 256` local ring KV cache.
3. **Single-Pass Recursive Latent Drafting (`RecGen`)**: Generates `K` draft hidden states in latent space via slot-gated attention LoRA + a parallel SwiGLU FFN adapter, followed by **one batched `lm_head` projection** using a compact multilingual vocabulary shortlist (`d2t`: 49K or 32K tokens).
4. **100% Lossless Verification**: Every drafted sequence is verified by the unmodified target model, preserving exact target outputs.

<p align="center">
  <img src="assets/dpulse-architecture.png" alt="DPulse Architecture" width="100%" />
</p>

---

## Model Zoo

Pre-trained DPulse adapters are hosted on Hugging Face at **[Kinoyu-ai/DPulse](https://huggingface.co/Kinoyu-ai/DPulse)**. All files contain **only DPulse adapter weights** (zero base model weights) and must be paired with their matching target model.

| Target Model | Checkpoint Folder | Extra Weight VRAM (`Q4_0`) | VRAM Reduction vs MTP | Precision Variants | Shared Layer |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** | `qwen3.8-27b/` | **110.5 MB** | **11.8× smaller** *(vs 1,300 MB)* | `Q4_0` (`49K`/`32K`/`full`), `Q8_0` (`208 MB`), `BF16 SafeTensors` | `blk.63` |
| **[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)** | `qwen3.5-9b/` | **73.2 MB** | **10.5× smaller** *(vs ~770 MB)* | `Q4_0` (`49K`/`32K`/`full`), `Q8_0` (`138 MB`), `BF16 SafeTensors` | `blk.31` |

---

## Quick Start

### 1. Build `llama.cpp-dpulse` (CUDA / ROCm / Metal / Vulkan / CPU)

```bash
git clone https://github.com/kinoyu-ai/llama.cpp-dpulse
cd llama.cpp-dpulse

cmake -B build -DGGML_CUDA=ON      # NVIDIA CUDA
# cmake -B build -DGGML_HIP=ON     # AMD ROCm / HIP
# cmake -B build -DGGML_METAL=ON   # Apple Silicon Metal
# cmake -B build -DGGML_VULKAN=ON  # Vulkan

cmake --build build --target llama-speculative-simple llama-cli llama-server -j
```

### 2. Run Speculative Decoding

**Recommended Hybrid Mode — `O(1) ngram-mod` + DPulse (Zero Retraining, Works on Both 27B & 9B):**
Combines a fixed `16 MB` CPU hash table (`0 MB` extra model VRAM, `< 0.001 ms/round` O(1) lookup) with DPulse for best-in-class long-context & structured-generation speedups:

```bash
# Qwen3.8-27B (+110.5 MB adapter VRAM, works out-of-the-box with zero retraining)
./build/bin/llama-speculative-simple \
  -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --spec-type ngram-mod,draft-dpulse \
  --dpulse-draft /path/to/dpulse-qwen3.8-27b-d2t49k-q4_0.gguf \
  --spec-draft-n-max 2 --spec-draft-n-min 1 \
  --spec-ngram-mod-n-match 6 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 16 \
  -ngl 99 --fit off -c 16384 -n 256 --temp 0 --repeat-penalty 1.0 \
  -p "Refactor the specification above..."

# Qwen3.5-9B OpenAI-compatible server (+73.2 MB adapter VRAM — fits comfortably on 8 GB GPUs)
./build/bin/llama-server \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --spec-type ngram-mod,draft-dpulse \
  --dpulse-draft /path/to/dpulse-qwen3.5-9b-d2t49k-q4_0.gguf \
  --spec-draft-n-max 2 \
  --spec-ngram-mod-n-match 6 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 16 \
  -ngl 99 -c 16384 --port 8080
```

**Standalone DPulse Mode (no `ngram-mod`):**

```bash
# Interactive CLI (Qwen3.5-9B)
./build/bin/llama-cli \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --spec-type draft-dpulse \
  --dpulse-draft /path/to/dpulse-qwen3.5-9b-d2t49k-q4_0.gguf \
  --spec-draft-n-max 2 -ngl 99 -c 8192
```

### 3. Standalone PyTorch Reference / Custom Engines (SafeTensors)

```python
import torch
from dpulse.runtime_ref import DPulseInferenceEngine

engine = DPulseInferenceEngine.from_safetensors(
    adapter_dir="safetensors-bf16/",
    target_layer_view=target_layer,
    embed_weight=model.get_input_embeddings().weight,
    final_norm_weight=final_norm.weight,
    lm_head_weight=model.lm_head.weight,
    device="cuda",
    dtype=torch.bfloat16,
)

engine.reset()
engine.ingest(tokens=prompt_ids, tap_hiddens=taps, last_hidden=h_last)
draft_tokens = engine.draft(anchor_token=next_token, k=2)
```

---

## Benchmarks

Evaluated with `llama.cpp-dpulse` (`-ngl 99 --fit off --temp 0 --repeat-penalty 1.0`, `K = 2`) on clean UTF-8 4-domain suites (`code`, `math`, `en`, `ja`) and unseen long contexts (`2K`–`12.4K` tokens) using standard backend kernels.

### `Qwen/Qwen3.8-27B` — 2x Tesla V100 16GB (`Q4_K_M`, 4× Scaled `~29.2K` Seqs, `-sm layer`)

Evaluated on the upgraded 4×-scaled `dpulse-qwen3.8-27b-d2t49k-q4_0.gguf` (`110.5 MB`, `val_kl = 1.3300`, 28/28 exact match across `DP_K2` and `DP_K3`):

| Benchmark Suite | Base (`t/s`) | Native MTP (`K=2`) | **DPulse (`K=2`)** | O(1) `NG6_M16` + DPulse (`K=2`) | Best Speedup / MTP Gain | `τ` (`DP_K2` / `Hybrid`) | Draft / Round |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| Short 4-Domain (`c=2048`) | 37.86 | 61.34 | **52.93** | 50.95 | **1.40×** / 64.2% | 2.06 / 2.08 | 3.22 ms |
| **Held-Out 12** (`c=2048`) | 37.67 | 60.19 | 56.71 *(84.6%)* | **58.32** | **1.55× / 91.7%** | 2.23 / **2.64** | **3.15 ms** |
| **Unseen Long 2K** (`c=4096`, chat) | 36.96 | 63.10 | **54.80** | 51.20 | **1.48×** / 68.2% | 2.18 / 2.30 | 3.16 ms |
| **Unseen Long 9K–13K** (`c=16384`, chat) | 34.67 | 56.08 | **50.42** | 46.64 | **1.45× / 73.6%** | 2.18 / 2.27 | **3.23 ms** |
| Copy/Edit (`c=16384`, direct) | 35.24 | 58.18 | **48.11** | 44.31 | **1.37×** / 56.1% | 2.04 / 2.24 | **3.05 ms** |

### `Qwen/Qwen3.8-27B` — 1x NVIDIA RTX PRO 6000 96GB (`Q4_K_M`, Initial `7.4K` Checkpoint)

| Benchmark Suite | Base (`t/s`) | Native MTP *(+1,300 MB)* | **DPulse *(+110.5 MB)*** | Speedup vs Base | Mean Accept Length (`τ`) | Draft / Round |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-Out 12** (`c=2048`) | 76.78 | 147.87 | **133.65** *(peak `158.89`)* | **1.74×** | 2.26 | **1.65 ms** |
| Short 4-Domain (`Q8_0`, `K=2`) | 76.99 | 138.38 | **113.70** *(math `138.77`)* | 1.48× | 1.90 | 1.77 ms |
| Short 4-Domain (`Q4_0`, `K=3`) | 76.88 | 154.47 | **116.46** *(math `146.07`)* | 1.51× | 2.04 | 2.14 ms |
| **Unseen Long 2K** (`ja`, `2,161` tok) | 76.12 | 140.67 | **112.97** | 1.48× | 1.95 | **1.69 ms** |
| **Unseen Long 5K** (`en`, `5,015` tok) | 75.37 | 142.89 | **112.83** | 1.50× | 2.04 | **1.71 ms** |
| **Unseen Long 4.6K** (`ja`, `4,596` tok) | 75.92 | 128.75 | **108.90** | 1.43× | 1.98 | **1.73 ms** |
| **Unseen Long 9.5K** (`ja`, `9,501` tok) | 74.90 | 120.91 | **99.29** | 1.33× | 1.89 | **1.69 ms** |

### `Qwen/Qwen3.5-9B` — `O(1) ngram-mod` + DPulse Hybrid Benchmarks (`Q4_K_M`, 1x Tesla V100 16GB)

Evaluated on the 4× scaled `dpulse-qwen3.5-9b-d2t49k-q4_0.gguf` (`73.2 MB`, `17,992` On-Policy sequences). `NG6_M16 + DP_K2` uses `--spec-type ngram-mod,draft-dpulse --spec-draft-n-max 2 --spec-ngram-mod-n-match 6 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 16` (`+16 MB` CPU RAM, `~152 MiB` total extra GPU VRAM at 16K vs `~640 MiB` for Native MTP, strictly `O(1)` lookup & VRAM):

| Benchmark Suite | Base (`t/s`) | Native MTP (`K=2`) | DPulse (`K=2`) | DPulse (`K=3`) | **O(1) `NG6_M16` + DPulse (`K=2`)** | Hybrid vs Base / MTP Gain | Hybrid `τ` (`ng%`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Short 4-Domain (`c=2048`) | 94.63 | 126.69 | **117.92** | 108.51 | 114.03 | 1.20× / 60.5% | 2.19 (2.6%) |
| **Held-Out 12** (`c=2048`) | 93.43 | 128.25 | 125.19 | 126.76 | **141.88** | **1.52× / 139.2%** | **3.27** (6.5%) |
| **Unseen Long 2K** (`c=4096`) | 92.23 | 123.61 | 106.53 | 94.90 | **144.54** | **1.57× / 166.7%** | **4.18** (8.5%) |
| **Unseen Long 4K–6K** (`c=8192`) | 90.20 | 117.88 | 99.17 | 90.51 | **130.43** | **1.45× / 145.3%** | **4.17** (6.5%) |
| **Unseen Long 9K–13K** (`c=16384`) | 84.71 | 106.29 | 94.17 | 84.80 | **115.46** | **1.36× / 142.5%** | **4.45** (9.0%) |
| **Long-Context Copy/Edit** (`c=16384`) | 84.82 | 114.13 | 93.93 | 84.52 | **127.06** | **1.50× / 144.1%** | **5.09** (14.0%) |

### `Qwen/Qwen3.5-9B` — Standalone DPulse Cross-GPU Benchmarks (`Q4_K_M`, CUDA & ROCm)

| GPU / Backend | Benchmark Suite (`K=2`) | Base (`t/s`) | Native MTP | **DPulse *(+73.2 MB)*** | MTP Gain Ratio | `τ` (`acc_len`) | Draft / Round |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1x Tesla V100 16GB**<br>*(CUDA)* | **Held-Out 12** (`c=2048`) | 94.45 | 129.13 | **129.06** *(`K=3`: `129.58`)* | **99.8%** *(101.3%)* | 2.39 | 2.75 ms |
| | Unseen Long 2K / 4K–6K / 9K–13K | 93.1 / 90.2 / 84.7 | 124.9 / 117.9 / 106.3 | **106.8 / 100.7 / 99.7** | 43.1 / 37.9 / 69.5% | 1.98 / 1.92 / 2.02 | **2.68 ms** |
| **1x RTX 3060 Ti 8GB**<br>*(CUDA, idle desktop)* | **Held-Out 12** (`c=2048`) | 63.30 | 109.78 | **109.73** | **99.9%** | 2.41 | 3.34 ms |
| | Short 4-Domain / Unseen Long 2K | 64.9 / 62.5 | 106.6 / 104.2 | **103.1 / 92.0** | **91.5 / 70.7%** | 2.16 / 2.02 | 3.38 ms |
| **1x RX 9060 XT 16GB**<br>*(ROCm)* | **Short 4-Domain** (`c=2048`) | 49.59 | 61.51 | **62.81** | **110.9%** | 2.16 | 4.15 ms |
| | **Unseen Long 2K** (`c=4096`) | 47.25 | 67.03 | **66.00** | **94.8%** | 2.00 | 4.20 ms |
| | **Unseen Long 9K–13K** (`c=16384`) | 46.83 | 70.45 | **63.74** | **71.6%** | 2.03 | **4.25 ms** |

---

## Training on Any Transformer

DPulse auto-detects any Hugging Face CausalLM / VLM geometry (`GQA`, `QK-Norm`, `Q-gate`, `SwiGLU`/`GeGLU`, fused `qkv_proj`/`gate_up_proj`) via `GenericHFTeacher` and `DPulseConfig.from_hf_config()`.

```bash
pip install -r requirements.txt

# Verify 4-family Transformer compatibility (Qwen3.5/3.8, Llama-3/Mistral, Gemma-3/Qwen3, Phi-3/4)
python tests/test_portability.py

# Train & dual-export (GGUF + SafeTensors) for any Hugging Face model
python scripts/run_dpulse_pipeline.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --work-dir work/llama31_8b \
  --quant q4_0 --d2t-size 49152

# Turnkey 27B/32B training on 1x RTX PRO 6000 96GB (~60 min, ~60 GB VRAM)
bash runpod/setup_runpod.sh
MODEL_ID="Qwen/Qwen3.8-27B" bash runpod/train_27b_pro6000.sh
```

See [docs/PORTING_SPEC.md](docs/PORTING_SPEC.md) for integrating DPulse into **vLLM**, **SGLang**, **TensorRT-LLM**, **MLX**, or **Candle**, and [runpod/README_RUNPOD.md](runpod/README_RUNPOD.md) for cloud training details.

---

## Repository Structure

```text
DPulse/
├── LICENSE                             # CC BY-NC 4.0 (Non-Commercial)
├── README.md                           # Overview, Model Zoo, Quick Start, Benchmarks
├── docs/
│   ├── PORTING_SPEC.md                 # Mathematical & tensor spec for engine porting
│   └── HF_MODEL_CARD.md                # Hugging Face Hub Model Card
├── dpulse/
│   ├── model.py                        # Model-agnostic DPulseConfig & DPulseAdapter
│   ├── teacher.py                      # GenericHFTeacher (CausalLM & VLM text-only)
│   ├── runtime_ref.py                  # Standalone PyTorch reference engine
│   ├── export_gguf.py                  # GGUF exporter (Q4_0 / Q8_0 / F16)
│   └── export_safetensors.py           # SafeTensors + JSON exporter
├── scripts/                            # Training, data generation, D2T, and eval scripts
├── runpod/                             # 1x RTX PRO 6000 96GB training & vLLM scripts
├── tests/test_portability.py           # 4-family Transformer parity test suite
└── llama_cpp/                          # Synced GGML runtime sources
```

## Notes

- **AMD ROCm**: Leave `HSA_ENABLE_SDMA` unset (default `1`) on single-GPU ROCm setups to keep HIP Graphs active during speculative verification.
- **Draft Length (`K`)**: `K = 2` is the fastest default across `Q4_K_M` targets (both standalone and paired with `ngram-mod`); `K = 3, 4` increase acceptance length slightly (`τ`) but add draft and verify latency on most suites.
- **O(1) Hybrid Mode (`ngram-mod,draft-dpulse`)**: Recommended for long contexts, RAG, coding, editing, and structured generation on **both `Qwen3.8-27B` and `Qwen3.5-9B`** (zero retraining required). Use `--spec-ngram-mod-n-match 6 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 16`.

---

## License

This code and all released DPulse adapter weights are licensed under **CC BY-NC 4.0** ([LICENSE](LICENSE)). Commercial use is prohibited. Base model weights (`Qwen3.5-9B`, `Qwen3.8-27B`) are not included and remain subject to their respective licenses.

## References & Citation

DPulse's dual-rate coarse-encoder and bounded top-down local decoder design is inspired by:

- Fujitsu Research, *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, arXiv:2512.20687 (ACL 2026). https://arxiv.org/abs/2512.20687

```bibtex
@misc{dpulse2026,
  title  = {DPulse: Ultra-Low-VRAM Hierarchical Speculative Decoding Adapters},
  author = {Kinoyu-ai},
  year   = {2026},
  url    = {https://github.com/kinoyu-ai/DPulse}
}
```
