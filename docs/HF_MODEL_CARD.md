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

- **10×–12× Smaller VRAM Footprint**: **`110.5 MB`** for 27B (vs `1,300 MB` Native MTP) and **`73.2 MB`** for 9B (vs `~770 MB` Native MTP), leaving VRAM free for longer contexts on 8 GB / 16 GB / 24 GB GPUs.
- **Constant `O(1)` Draft Latency & Bounded KV Memory**: Flat **`1.65–1.73 ms/round`** (27B) and **`2.6–4.3 ms/round`** (9B) from short prompts up to `12K+` tokens.
- **100% Lossless Acceleration**: Verified by the unmodified target model, achieving up to **`1.74×` speedup** on `Qwen3.8-27B` (`133.65 t/s` avg / `158.89 t/s` peak) and up to **`1.65×` (`110.36 t/s`)** on `Qwen3.5-9B` (RTX 3060 Ti 8GB).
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
# Speculative decoding CLI / benchmark (Qwen3.8-27B, +110.5 MB VRAM)
./build/bin/llama-speculative-simple \
  -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --spec-type draft-dpulse \
  --dpulse-draft ./dpulse-adapters/qwen3.8-27b/dpulse-qwen3.8-27b-d2t49k-q4_0.gguf \
  --spec-draft-n-max 2 --spec-draft-n-min 1 \
  -ngl 99 --fit off -c 4096 -n 256 --temp 0 --repeat-penalty 1.0 \
  -p "Write a thread-safe LRU cache with TTL in Python."

# OpenAI-compatible server (Qwen3.5-9B, +73.2 MB VRAM)
./build/bin/llama-server \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --spec-type draft-dpulse \
  --dpulse-draft ./dpulse-adapters/qwen3.5-9b/dpulse-qwen3.5-9b-d2t49k-q4_0.gguf \
  --spec-draft-n-max 2 -ngl 99 -c 8192 --port 8080
```

*(AMD ROCm single-GPU users: leave `HSA_ENABLE_SDMA` unset/default so HIP Graphs remain enabled.)*

---

## Benchmarks (`K = 2`, Greedy Lossless Verification)

### `Qwen/Qwen3.8-27B` (`Q4_K_M`, 1x NVIDIA RTX PRO 6000 96GB)

| Benchmark Suite | Base (`t/s`) | Native MTP *(+1,300 MB)* | **DPulse *(+110.5 MB)*** | Speedup | Mean Accept (`τ`) | Draft / Round |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-Out 12** (`c=2048`) | 76.78 | 147.87 | **133.65** *(peak `158.89`)* | **1.74×** | 2.26 | **1.65 ms** |
| Short 4-Domain (`Q8_0`) | 76.99 | 138.38 | **113.70** *(math `138.77`)* | 1.48× | 1.90 | 1.77 ms |
| Unseen Long 2K (`ja`, `2,161` tok) | 76.12 | 140.67 | **112.97** | 1.48× | 1.95 | **1.69 ms** |
| Unseen Long 5K (`en`, `5,015` tok) | 75.37 | 142.89 | **112.83** | 1.50× | 2.04 | **1.71 ms** |
| Unseen Long 4.6K (`ja`, `4,596` tok) | 75.92 | 128.75 | **108.90** | 1.43× | 1.98 | **1.73 ms** |
| Unseen Long 9.5K (`ja`, `9,501` tok) | 74.90 | 120.91 | **99.29** | 1.33× | 1.89 | **1.69 ms** |

### `Qwen/Qwen3.5-9B` (`Q4_K_M`, 1x V100 / 1x RTX 3060 Ti / 1x RX 9060 XT)

| GPU / Backend | Suite (`K=2`) | Base (`t/s`) | Native MTP *(+770 MB)* | **DPulse *(+73.2 MB)*** | MTP Gain Ratio | `τ` | Draft / Round |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1x Tesla V100 16GB** *(CUDA)* | Short 4-Domain | 95.12 | 129.08 | **118.15** | 67.8% | 2.13 | 2.79 ms |
| | **Held-Out 12** | 94.66 | 130.76 | **124.62** *(peak `149.24`)* | **83.0%** | 2.27 | 2.79 ms |
| | Unseen Long 2K / 4K–6K / 9K–13K | 93.5 / 91.7 / 89.4 | 125.8 / 121.0 / 114.2 | **105.0 / 98.4 / 98.4** | 35.7 / 22.8 / 36.6% | 1.91 / 1.84 / 1.97 | **2.60 ms** |
| **1x RTX 3060 Ti 8GB** *(CUDA)* | **Held-Out 12*** | 30.13* | 86.54* | **86.35*** *(4/12 beat MTP)* | **99.7%** | 2.28 | 4.34 ms |
| | Short 4 / Long 2K / Long 4K–6K* | 31.7 / 45.9 / 51.6* | 84.5 / 85.7 / 85.5* | **76.3 / 69.6 / 65.0*** | **84.5 / 59.5 / 39.6%** | 2.11 / 1.95 / 1.91 | 4.35 ms |
| **1x RX 9060 XT 16GB** *(ROCm)* | **Short 4-Domain** | 49.59 | 61.51 | **61.28** *(math `81.66`)* | **98.1%** | 2.07 | 4.15 ms |
| | **Unseen Long 2K** | 47.25 | 67.03 | **63.13** | **80.3%** | 1.89 | 4.23 ms |
| | **Unseen Long 9K–13K** | 46.83 | 70.45 | **61.84** *(12.4K math `72.93`)* | **63.6%** | 1.95 | **4.29 ms** |

*\* Recorded under concurrent Windows desktop GPU load scaling Base/MTP/DPulse proportionally; on an idle RTX 3060 Ti 8GB desktop, DPulse reaches `110.36 t/s` vs `108.43 t/s` Native MTP (`104.6%`).*

---

## Training Summary

- **On-Policy Data**: Clean UTF-8 4-domain (`code`, `math`, `en`, `ja`) short + long (`1.5K–2.4K`) completions generated directly by the target model (50% chat template + 50% raw completion).
  - `Qwen3.8-27B`: `7,425` On-Policy sequences, 2 epochs BF16 on 1x RTX PRO 6000 96GB (`~60 min`, `val_kl = 1.7753`).
  - `Qwen3.5-9B`: `5,516` On-Policy sequences, 2 epochs FP16 on 2x Tesla V100 (`~135 min`, `val_kl = 1.4967`).
- **Objective**: Full-vocabulary anchor KL distillation + latent embedding alignment + recursive top-down slot supervision (`K = 4`), with target weights strictly frozen.

## License

Released under **[CC BY-NC 4.0](LICENSE)** (Non-Commercial). Commercial use of these adapter weights or derivative works is prohibited.

## References

- Fujitsu Research, *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, arXiv:2512.20687 (ACL 2026). https://arxiv.org/abs/2512.20687
