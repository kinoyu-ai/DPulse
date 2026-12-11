---
license: cc-by-nc-4.0
library_name: gguf
pipeline_tag: text-generation
base_model:
  - Qwen/Qwen3.5-9B
  - Qwen/Qwen3.8-27B
tags:
  - speculative-decoding
  - dpulse
  - low-vram
  - memory-efficient
  - gguf
  - safetensors
  - llama-cpp
  - qwen3.5
  - qwen3.8
---

# DPulse — Ultra-Low-VRAM Speculative Decoding Adapters

[![GitHub](https://img.shields.io/badge/GitHub-kinoyu--ai%2FDPulse-181717?logo=github)](https://github.com/kinoyu-ai/DPulse)
[![Runtime](https://img.shields.io/badge/llama.cpp-kinoyu--ai%2Fllama.cpp--dpulse-orange)](https://github.com/kinoyu-ai/llama.cpp-dpulse)
[![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)
[![Reference](https://img.shields.io/badge/Inspired%20by-arXiv%3A2512.20687-b31b1b.svg)](https://arxiv.org/abs/2512.20687)

> **Note — Draft Adapter Only (Not a Standalone Model)**  
> This repository provides **lightweight DPulse speculative decoding draft adapters** only (**zero base model weights**). Load an adapter alongside its matching target model (`Qwen/Qwen3.8-27B` or `Qwen/Qwen3.5-9B`) in **[kinoyu-ai/llama.cpp-dpulse](https://github.com/kinoyu-ai/llama.cpp-dpulse)** or the reference PyTorch runtime in **[kinoyu-ai/DPulse](https://github.com/kinoyu-ai/DPulse)**.  
> **Availability Notice:** This repository and its hosted checkpoints may be made private or removed at any time without prior notice.

## Model Summary

**DPulse** is an ultra-low-VRAM, lossless speculative decoding draft adapter inspired by hierarchical autoregressive modeling (*PHOTON*, arXiv:2512.20687).

Rather than loading a separate 0.5B–3B draft model or a `770 MB – 1.3 GB` MTP module with a full-length KV cache, DPulse **shares the target model's frozen embeddings, final full-attention layer, and `lm_head`**, adding only a compact dual-rate hierarchical adapter (`W = 256` bounded local KV window + `1/4`-rate coarse context encoder):

- **Ultra-Low `O(1)` VRAM Footprint**: **`110.5 MB`** for 27B and **`73.2 MB`** for 9B (~**10×–12× smaller** than standalone draft LLMs / DFlash, and **~4×–9× smaller total extra VRAM** than Native MTP at `16K–200K` contexts: `~134–152 MiB` flat `O(1)` vs `~640 MiB–1.4 GiB` `O(L)`).
- **Zero-Retraining `O(1) ngram-mod` + DPulse Hybrid Mode**: Works out-of-the-box on **both `Qwen3.8-27B` and `Qwen3.5-9B`** via `llama.cpp-dpulse` (`+16 MB` CPU RAM, `< 0.001 ms/round` O(1) lookup). On 1x Tesla V100 (`Qwen3.5-9B`), `NG6_M16 + DPulse (K=2)` achieves **`141.88 t/s`** (`139.2%` MTP gain) on Held-Out 12 and **`115.46–144.54 t/s`** (**`142.5%–166.7%` MTP gain**, `τ` up to **`5.09`**) across `2K–16K` unseen long contexts & copy/edit tasks.
- **Constant `O(1)` Draft Latency & Bounded KV Memory**: Flat **`1.65–1.73 ms/round`** (27B) and **`2.6–3.4 ms/round`** (9B) from short prompts up to `16K+` tokens.
- **100% Lossless Acceleration**: Verified by the unmodified target model, achieving up to **`1.74×` speedup** on `Qwen3.8-27B` (`133.65 t/s` avg / `158.89 t/s` peak) and up to **`1.57×` (`144.54 t/s`)** on `Qwen3.5-9B` (V100) / **`109.73 t/s`** (`99.9%` MTP gain on idle RTX 3060 Ti 8GB).
- **Portable Formats**: Dual-exported as **GGUF** (`llama.cpp` CUDA / ROCm / Metal / Vulkan / CPU) and **SafeTensors + JSON** (`BF16`, for PyTorch / vLLM / SGLang / TensorRT-LLM / MLX / Candle).

<p align="center">
  <img src="assets/dpulse-architecture.png" alt="DPulse Architecture" width="100%" />
</p>

---

## Available Checkpoints

### `qwen3.8-27b/` — Target: [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)
*Shares frozen `blk.63`, `195.5M` adapter params, `W = 256`, `Coarse RoPE θ = 500,000`.*

| File | Format | Extra VRAM / Size | Draft Vocab (`d2t`) | Notes |
| :--- | :---: | ---: | :---: | :--- |
| `dpulse-qwen3.8-27b-d2t49k-q4_0.gguf` | GGUF `Q4_0` | **110.5 MB** | 49,152 | **Recommended default** (`11.8×` smaller than 1.3 GB MTP) |
| `dpulse-qwen3.8-27b-d2t32k-q4_0.gguf` | GGUF `Q4_0` | 110.5 MB | 32,768 | Fastest draft (`1.60 ms/round`) |
| `dpulse-qwen3.8-27b-full-q4_0.gguf` | GGUF `Q4_0` | 110.4 MB | Full (248,320) | Full vocabulary coverage |
| `dpulse-qwen3.8-27b-d2t49k-q8_0.gguf` | GGUF `Q8_0` | 208.3 MB | 49,152 | Near-FP16 adapter precision |
| `safetensors-bf16/` | SafeTensors `BF16` | 391.5 MB | 49,152 | PyTorch / vLLM / SGLang / TRT-LLM / MLX |

### `qwen3.5-9b/` — Target: [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B)
*Shares frozen `blk.31`, `126.0M` adapter params, `W = 256`, `Coarse RoPE θ = 500,000`.*

| File | Format | Extra VRAM / Size | Draft Vocab (`d2t`) | Notes |
| :--- | :---: | ---: | :---: | :--- |
| `dpulse-qwen3.5-9b-d2t49k-q4_0.gguf` | GGUF `Q4_0` | **73.2 MB** | 49,152 | **Recommended default** (`10.5×` smaller than 770 MB MTP) |
| `dpulse-qwen3.5-9b-d2t32k-q4_0.gguf` | GGUF `Q4_0` | 73.2 MB | 32,768 | Lowest draft latency |
| `dpulse-qwen3.5-9b-full-q4_0.gguf` | GGUF `Q4_0` | 73.0 MB | Full (248,320) | Full vocabulary coverage |
| `dpulse-qwen3.5-9b-d2t49k-q8_0.gguf` | GGUF `Q8_0` | 137.9 MB | 49,152 | Higher precision GGUF |
| `safetensors-bf16/` | SafeTensors `BF16` | 259.0 MB | 49,152 | PyTorch / vLLM / SGLang / TRT-LLM / MLX |

---

## Quick Start

### Download

```bash
pip install -U huggingface_hub

# Download Qwen3.8-27B DPulse adapter (110.5 MB)
hf download Kinoyu-ai/DPulse \
  qwen3.8-27b/dpulse-qwen3.8-27b-d2t49k-q4_0.gguf \
  --local-dir ./dpulse-adapters
```

### Run with `llama.cpp-dpulse`

Build **[kinoyu-ai/llama.cpp-dpulse](https://github.com/kinoyu-ai/llama.cpp-dpulse)** (`-DGGML_CUDA=ON`, `-DGGML_HIP=ON`, `-DGGML_METAL=ON`, or `-DGGML_VULKAN=ON`):

```bash
# Recommended O(1) Hybrid Mode — Qwen3.8-27B (+110.5 MB VRAM, zero retraining)
./build/bin/llama-speculative-simple \
  -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --spec-type ngram-mod,draft-dpulse \
  --dpulse-draft ./dpulse-adapters/qwen3.8-27b/dpulse-qwen3.8-27b-d2t49k-q4_0.gguf \
  --spec-draft-n-max 2 --spec-draft-n-min 1 \
  --spec-ngram-mod-n-match 6 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 16 \
  -ngl 99 --fit off -c 16384 -n 256 --temp 0 --repeat-penalty 1.0 \
  -p "Write a thread-safe LRU cache with TTL in Python."

# OpenAI-compatible server — Qwen3.5-9B (+73.2 MB VRAM, O(1) hybrid)
./build/bin/llama-server \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --spec-type ngram-mod,draft-dpulse \
  --dpulse-draft ./dpulse-adapters/qwen3.5-9b/dpulse-qwen3.5-9b-d2t49k-q4_0.gguf \
  --spec-draft-n-max 2 \
  --spec-ngram-mod-n-match 6 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 16 \
  -ngl 99 -c 16384 --port 8080
```

*(Use `--spec-type draft-dpulse` for standalone DPulse without `ngram-mod`. AMD ROCm single-GPU users: leave `HSA_ENABLE_SDMA` unset/default so HIP Graphs remain enabled.)*

---

## Benchmarks (`K = 2`, Greedy Lossless Verification)

### `Qwen/Qwen3.8-27B` (`Q4_K_M`, 2x Tesla V100 16GB — 4× Scaled `~29.2K` Seqs, `-sm layer`)

| Benchmark Suite | Base (`t/s`) | Native MTP (`K=2`) | **DPulse (`K=2`)** | O(1) `NG6_M16` + DPulse (`K=2`) | Best Speedup / MTP Gain | `τ` (`DP_K2` / `Hybrid`) | Draft / Round |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| Short 4-Domain (`c=2048`) | 37.86 | 61.34 | **52.93** | 50.95 | **1.40×** / 64.2% | 2.06 / 2.08 | 3.22 ms |
| **Held-Out 12** (`c=2048`) | 37.67 | 60.19 | 56.71 *(84.6%)* | **58.32** | **1.55× / 91.7%** | 2.23 / **2.64** | **3.15 ms** |
| **Unseen Long 2K** (`c=4096`, chat) | 36.96 | 63.10 | **54.80** | 51.20 | **1.48×** / 68.2% | 2.18 / 2.30 | 3.16 ms |
| **Unseen Long 9K–13K** (`c=16384`, chat) | 34.67 | 56.08 | **50.42** | 46.64 | **1.45× / 73.6%** | 2.18 / 2.27 | **3.23 ms** |
| Copy/Edit (`c=16384`, direct) | 35.24 | 58.18 | **48.11** | 44.31 | **1.37×** / 56.1% | 2.04 / 2.24 | **3.05 ms** |

### `Qwen/Qwen3.8-27B` (`Q4_K_M`, 1x NVIDIA RTX PRO 6000 96GB — Initial `7.4K` Checkpoint)

| Benchmark Suite | Base (`t/s`) | Native MTP *(+1,300 MB)* | **DPulse *(+110.5 MB)*** | Speedup | Mean Accept (`τ`) | Draft / Round |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-Out 12** (`c=2048`) | 76.78 | 147.87 | **133.65** *(peak `158.89`)* | **1.74×** | 2.26 | **1.65 ms** |
| Short 4-Domain (`Q8_0`) | 76.99 | 138.38 | **113.70** *(math `138.77`)* | 1.48× | 1.90 | 1.77 ms |
| Unseen Long 2K (`ja`, `2,161` tok) | 76.12 | 140.67 | **112.97** | 1.48× | 1.95 | **1.69 ms** |
| Unseen Long 5K (`en`, `5,015` tok) | 75.37 | 142.89 | **112.83** | 1.50× | 2.04 | **1.71 ms** |
| Unseen Long 4.6K (`ja`, `4,596` tok) | 75.92 | 128.75 | **108.90** | 1.43× | 1.98 | **1.73 ms** |
| Unseen Long 9.5K (`ja`, `9,501` tok) | 74.90 | 120.91 | **99.29** | 1.33× | 1.89 | **1.69 ms** |

### `Qwen/Qwen3.5-9B` — `O(1) ngram-mod` + DPulse Hybrid (`Q4_K_M`, 1x Tesla V100 16GB)

| Suite | Base (`t/s`) | Native MTP (`K=2`) | DPulse (`K=2`) | **O(1) `NG6_M16` + DPulse (`K=2`)** | Hybrid vs Base / MTP Gain | Hybrid `τ` (`ng%`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| Short 4-Domain (`c=2048`) | 94.63 | 126.69 | **117.92** | 114.03 | 1.20× / 60.5% | 2.19 (2.6%) |
| **Held-Out 12** (`c=2048`) | 93.43 | 128.25 | 125.19 | **141.88** | **1.52× / 139.2%** | **3.27** (6.5%) |
| **Unseen Long 2K** (`c=4096`) | 92.23 | 123.61 | 106.53 | **144.54** | **1.57× / 166.7%** | **4.18** (8.5%) |
| **Unseen Long 4K–6K** (`c=8192`) | 90.20 | 117.88 | 99.17 | **130.43** | **1.45× / 145.3%** | **4.17** (6.5%) |
| **Unseen Long 9K–13K** (`c=16384`) | 84.71 | 106.29 | 94.17 | **115.46** | **1.36× / 142.5%** | **4.45** (9.0%) |
| **Long-Context Copy/Edit** (`c=16384`) | 84.82 | 114.13 | 93.93 | **127.06** | **1.50× / 144.1%** | **5.09** (14.0%) |

### `Qwen/Qwen3.5-9B` — Standalone DPulse Cross-GPU (`Q4_K_M`, 1x V100 / 1x RTX 3060 Ti / 1x RX 9060 XT)

| GPU / Backend | Suite (`K=2`) | Base (`t/s`) | Native MTP | **DPulse *(+73.2 MB)*** | MTP Gain Ratio | `τ` | Draft / Round |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1x Tesla V100 16GB** *(CUDA)* | **Held-Out 12** | 94.45 | 129.13 | **129.06** *(`K=3`: `129.58`)* | **99.8%** *(101.3%)* | 2.39 | 2.75 ms |
| | Unseen Long 2K / 4K–6K / 9K–13K | 93.1 / 90.2 / 84.7 | 124.9 / 117.9 / 106.3 | **106.8 / 100.7 / 99.7** | 43.1 / 37.9 / 69.5% | 1.98 / 1.92 / 2.02 | **2.68 ms** |
| **1x RTX 3060 Ti 8GB** *(CUDA, idle)* | **Held-Out 12** | 63.30 | 109.78 | **109.73** | **99.9%** | 2.41 | 3.34 ms |
| | Short 4 / Unseen Long 2K | 64.9 / 62.5 | 106.6 / 104.2 | **103.1 / 92.0** | **91.5 / 70.7%** | 2.16 / 2.02 | 3.38 ms |
| **1x RX 9060 XT 16GB** *(ROCm)* | **Short 4-Domain** | 49.59 | 61.51 | **62.81** | **110.9%** | 2.16 | 4.15 ms |
| | **Unseen Long 2K / 9K–13K** | 47.3 / 46.8 | 67.0 / 70.5 | **66.0 / 63.7** | **94.8 / 71.6%** | 2.00 / 2.03 | **4.25 ms** |

---

## Training Summary

- **On-Policy Data**: Clean UTF-8 4-domain (`code`, `math`, `en`, `ja`) short + long (`1.5K–3K`) completions generated directly by the target model (50% chat template + 50% raw completion).
  - `Qwen3.8-27B`: **`~29,181` cumulative pure On-Policy sequences** (`7,425` initial 2-epoch BF16 on 1x RTX PRO 6000 + `21,756` new balanced thinking/direct/raw sequences, `n_anchors = 96`, batched BF16 on 1x A100-SXM4-80GB, **`val_kl = 1.3300`**, slot accs `[80.1, 67.3, 57.0, 49.6]%`).
  - `Qwen3.5-9B`: **`17,992` pure On-Policy sequences** (`max_len = 3072`, `n_anchors = 64`), 2 epochs FP16 on 2x Tesla V100 (`val_kl = 1.4060`).
- **Objective**: Full-vocabulary anchor KL distillation + latent embedding alignment + recursive top-down slot supervision (`K = 4`), with target weights strictly frozen.

## License

Released under **[CC BY-NC 4.0](LICENSE)** (Non-Commercial). Commercial use of these adapter weights or derivative works is prohibited.

## References

- Fujitsu Research, *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, arXiv:2512.20687 (ACL 2026). https://arxiv.org/abs/2512.20687
