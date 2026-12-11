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

---

## News

- **[2026-12]** Initial release of **DPulse** low-VRAM speculative decoding adapters for **`Qwen/Qwen3.8-27B`** (`110.5 MB` Q4_0, up to **`158.9 t/s`** / **`1.74×`** lossless speedup on 1x RTX PRO 6000) and **`Qwen/Qwen3.5-9B`** (`73.2 MB` Q4_0, verified on Tesla V100 16GB, RTX 3060 Ti 8GB, and RX 9060 XT 16GB).
- **[2026-12]** Released **Model-Agnostic Training & Dual Export** (`GGUF` + `SafeTensors/JSON`), a standalone PyTorch reference engine (`dpulse/runtime_ref.py`), and portability tests verified across 4 Transformer families (`Qwen3.5/3.8`, `Llama-3/Mistral`, `Gemma-3/Qwen3`, `Phi-3/4`).
- **[2026-12]** Long-context architecture (`W = 256`, `Coarse RoPE θ = 500,000`) keeps both draft VRAM and per-round draft latency flat through `12K+` tokens.

---

## Why DPulse? (Memory & VRAM Efficiency)

Conventional speculative decoding adds substantial weight and KV-cache overhead that often pushes quantized models over 8 GB / 16 GB / 24 GB VRAM boundaries or forces shorter context lengths. DPulse minimizes both **weight VRAM** and **draft KV VRAM**:

| Speculative Method | Extra Weight VRAM (9B / 27B) | Draft KV Cache Scaling | Draft Latency Scaling | Lossless? |
| :--- | :---: | :---: | :---: | :---: |
| Standalone Draft LLM *(0.5B–3B)* | ~350 MB – 2.0 GB | `O(L)` full sequence | Grows with `L` | Yes |
| Native MTP Head *(Qwen3.5 / 3.8)* | ~770 MB / ~1,300 MB | `O(L)` full sequence | Grows with `L` | Yes |
| **DPulse (Ours)** | **73.2 MB / 110.5 MB** | **Fixed `W=256` + `L/4` coarse** | **Constant `O(1)`** | **Yes** |

### Core Design
1. **Zero Duplicate Backbone Weights**: Shares the target model's frozen `tok_embd`, final full-attention layer (`blk.31` on 9B, `blk.63` on 27B), and `lm_head` — no separate billion-parameter draft model or extra prediction head weights needed.
2. **Dual-Rate Hierarchical Context**: Compresses history at `1/4` token frequency (`C_enc = 4`) into `R = 4` coarse prefix vectors (`RoPE θ = 500,000`) while maintaining a bounded `W = 256` local ring KV cache.
3. **Single-Pass Recursive Latent Drafting (`RecGen`)**: Generates `K` draft hidden states in latent space via slot-gated attention LoRA + a parallel SwiGLU FFN adapter, followed by **one batched `lm_head` projection** using a compact multilingual vocabulary shortlist (`d2t`: 49K or 32K tokens).
4. **100% Lossless Verification**: Every drafted sequence is verified by the unmodified target model, preserving exact target outputs.

```mermaid
flowchart LR
    subgraph Target["Frozen Target LLM (Shared Weights)"]
        T1["Target Verify (K+1 tokens)"] --> T2["Multi-Scale Taps + Final Hidden h"]
        T3["Frozen tok_embd"]
        T4["Frozen Final Full-Attn Layer"]
        T5["Frozen lm_head (d2t sliced)"]
    end

    subgraph DPulse["DPulse Adapter (73 MB / 110 MB VRAM)"]
        EH["Gated EH Feature Fusion"]
        COARSE["1/4-Rate Coarse Encoder<br/>(C_enc=4 → R=4 prefix KV)"]
        LOCAL["Fixed Local Ring KV<br/>(W=256, O(1) VRAM)"]
        RECGEN["Recursive Latent Decoder<br/>(Slot LoRA + Parallel SwiGLU)"]
        HEAD["1× Batched lm_head + Argmax"]
    end

    T2 --> EH
    T3 --> EH
    EH --> COARSE --> RECGEN
    EH --> LOCAL --> RECGEN
    T4 -. shared .-> RECGEN
    RECGEN --> HEAD
    T5 -. shared .-> HEAD
    HEAD -->|"K Draft Tokens"| T1
```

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

**`Qwen3.8-27B` (`+110.5 MB` VRAM overhead):**

```bash
./build/bin/llama-speculative-simple \
  -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --spec-type draft-dpulse \
  --dpulse-draft /path/to/dpulse-qwen3.8-27b-d2t49k-q4_0.gguf \
  --spec-draft-n-max 2 --spec-draft-n-min 1 \
  -ngl 99 --fit off -c 4096 -n 256 --temp 0 --repeat-penalty 1.0 \
  -p "Write a thread-safe LRU cache with TTL in Python."
```

**`Qwen3.5-9B` (`+73.2 MB` VRAM overhead — fits comfortably on 8 GB GPUs):**

```bash
# OpenAI-compatible server
./build/bin/llama-server \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --spec-type draft-dpulse \
  --dpulse-draft /path/to/dpulse-qwen3.5-9b-d2t49k-q4_0.gguf \
  --spec-draft-n-max 2 -ngl 99 -c 8192 --port 8080

# Interactive CLI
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

### `Qwen/Qwen3.8-27B` — 1x NVIDIA RTX PRO 6000 96GB (`Q4_K_M`)

| Benchmark Suite | Base (`t/s`) | Native MTP *(+1,300 MB)* | **DPulse *(+110.5 MB)*** | Speedup vs Base | Mean Accept Length (`τ`) | Draft / Round |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-Out 12** (`c=2048`) | 76.78 | 147.87 | **133.65** *(peak `158.89`)* | **1.74×** | 2.26 | **1.65 ms** |
| Short 4-Domain (`Q8_0`, `K=2`) | 76.99 | 138.38 | **113.70** *(math `138.77`)* | 1.48× | 1.90 | 1.77 ms |
| Short 4-Domain (`Q4_0`, `K=3`) | 76.88 | 154.47 | **116.46** *(math `146.07`)* | 1.51× | 2.04 | 2.14 ms |
| **Unseen Long 2K** (`ja`, `2,161` tok) | 76.12 | 140.67 | **112.97** | 1.48× | 1.95 | **1.69 ms** |
| **Unseen Long 5K** (`en`, `5,015` tok) | 75.37 | 142.89 | **112.83** | 1.50× | 2.04 | **1.71 ms** |
| **Unseen Long 4.6K** (`ja`, `4,596` tok) | 75.92 | 128.75 | **108.90** | 1.43× | 1.98 | **1.73 ms** |
| **Unseen Long 9.5K** (`ja`, `9,501` tok) | 74.90 | 120.91 | **99.29** | 1.33× | 1.89 | **1.69 ms** |

### `Qwen/Qwen3.5-9B` — Cross-GPU Benchmarks (`Q4_K_M`, CUDA & ROCm)

| GPU / Backend | Benchmark Suite (`K=2`) | Base (`t/s`) | Native MTP *(+770 MB)* | **DPulse *(+73.2 MB)*** | MTP Gain Ratio | `τ` (`acc_len`) | Draft / Round |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1x Tesla V100 16GB**<br>*(CUDA)* | Short 4-Domain (`c=2048`) | 95.12 | 129.08 | **118.15** | 67.8% | 2.13 | 2.79 ms |
| | **Held-Out 12** (`c=2048`) | 94.66 | 130.76 | **124.62** *(peak `149.24`)* | **83.0%** | 2.27 | 2.79 ms |
| | Unseen Long 2K / 4K–6K / 9K–13K | 93.5 / 91.7 / 89.4 | 125.8 / 121.0 / 114.2 | **105.0 / 98.4 / 98.4** | 35.7 / 22.8 / 36.6% | 1.91 / 1.84 / 1.97 | **2.60 ms** |
| **1x RTX 3060 Ti 8GB**<br>*(CUDA)* | **Held-Out 12** (`c=2048`)* | 30.13* | 86.54* | **86.35*** *(4/12 beat MTP)* | **99.7%** | 2.28 | 4.34 ms |
| | Short 4-Domain (`c=2048`)* | 31.66* | 84.51* | **76.33*** | **84.5%** | 2.11 | 4.42 ms |
| | Unseen Long 2K / 4K–6K* | 45.9 / 51.6* | 85.7 / 85.5* | **69.6 / 65.0*** | 59.5 / 39.6% | 1.95 / 1.91 | 4.32 ms |
| **1x RX 9060 XT 16GB**<br>*(ROCm)* | **Short 4-Domain** (`c=2048`) | 49.59 | 61.51 | **61.28** *(math `81.66`)* | **98.1%** | 2.07 | 4.15 ms |
| | **Unseen Long 2K** (`c=4096`) | 47.25 | 67.03 | **63.13** | **80.3%** | 1.89 | 4.23 ms |
| | **Unseen Long 9K–13K** (`c=16384`) | 46.83 | 70.45 | **61.84** *(12.4K math `72.93`)* | **63.6%** | 1.95 | **4.29 ms** |

*\* RTX 3060 Ti benchmarks above were recorded under concurrent Windows desktop GPU load, scaling Base/MTP/DPulse proportionally; on an idle RTX 3060 Ti 8GB desktop, DPulse reaches `110.36 t/s` vs `108.43 t/s` Native MTP (`104.6%` gain ratio, `3.34 ms/round`).*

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
- **Draft Length (`K`)**: `K = 2` offers the best general speed/latency balance on `Q4_K_M` targets; `K = 3` boosts structured domains such as math and code.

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
