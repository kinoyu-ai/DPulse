# DPulse (v4 — 100% MTP-Free, Model-Agnostic & Engine-Portable)

**DPulse** is a lightweight, **100% MTP-free** hierarchical autoregressive speculative decoding adapter and backend-agnostic runtime that works on **any** Hugging Face CausalLM / VLM Transformer (verified across **Qwen3.5 / Qwen3.8**, **Llama-3 / Mistral**, **Gemma-3 / Qwen3**, and **Phi-3 / Phi-4**).

Inspired by hierarchical autoregressive language modeling (*PHOTON*, arXiv:2512.20687), DPulse replaces heavy Multi-Token Prediction (MTP) draft heads (`770 MB–1.3 GB+` + full-sequence KV cache) with an ultra-compact hierarchical adapter (**`73 MB`** for 9B / **`110.5 MB`** for 27B — **10×–12× smaller than Native MTP**) that **reuses the target model's own frozen final full-attention Transformer layer** (`blk.31` on `Qwen3.5-9B`, `blk.63` on `Qwen3.8-27B`) with **zero MTP weights and zero MTP KV cache**:

1. **Multi-Scale Feature Fusion + Nonlinear Gated EH Adapter**: Fuses mid/deep target hidden taps (`taps`) with the current verified token embedding via a learned SwiGLU EH module — no MTP projection required.
2. **Low-Rate Coarse Context Encoder (`C_enc = 4`, `R = 4` prefix slots, `RoPE θ = 500,000`)**: Compresses long-range history at **1/4 token frequency** into `R = 4` global memory vectors.
3. **Bounded-Window Recursive Latent Top-Down Decoder (`W = 256` local sliding KV window)**: Reuses the target model's frozen final full-attention block augmented with slot-gated attention LoRA + a parallel SwiGLU FFN adapter to generate all `K` draft tokens in a single latent pass followed by **one batched `lm_head` projection** (sliced to `49,152` or `32,768` multilingual tokens via `d2t`).

- **Zero MTP Dependency & Massive VRAM Reduction**:
  - `Qwen/Qwen3.5-9B`: **`73.24 MB`** (`Q4_0` GGUF, `126M` params) vs Native MTP `~770 MB` (**10.5× smaller**)
  - `Qwen/Qwen3.8-27B`: **`110.55 MB`** (`Q4_0` GGUF, `195.5M` params) vs Native MTP `~1,300 MB` (**11.8× smaller**)
- **Lossless Output**: Verified by the unmodified target model via standard speculative verification.
- **Runs Everywhere**:
  - **`llama.cpp` fork**: **[kinoyu-ai/llama.cpp-dpulse](https://github.com/kinoyu-ai/llama.cpp-dpulse)** (100% standard GGML ops → NVIDIA CUDA, AMD ROCm/HIP, Apple Metal, Vulkan, SYCL, CPU).
  - **Portable SafeTensors + Reference Engine**: Dual export (`GGUF v4` + `SafeTensors/JSON`), standalone PyTorch reference runtime ([dpulse/runtime_ref.py](dpulse/runtime_ref.py)), and complete porting blueprint ([docs/PORTING_SPEC.md](docs/PORTING_SPEC.md)) for **vLLM**, **SGLang**, **TensorRT-LLM**, **MLX**, and **Candle**.
- **License**: **CC BY-NC 4.0** (Non-Commercial — commercial use is strictly prohibited; see [LICENSE](LICENSE)).

---

## Benchmarks (100% MTP-Free DPulse v4, `K = 2`)

Clean UTF-8 4-domain suites (`code`, `math`, `en`, `ja`), `-ngl 99 --fit off --temp 0 --repeat-penalty 1.0`, zero hardware-specific custom kernels.

### 1. `Qwen/Qwen3.8-27B` (`Qwen3.8-27B-UD-Q4_K_M.gguf`, 1x NVIDIA RTX PRO 6000 96GB)

Adapter: `dpulse_qwen38_27b_v4_d2t49k_q4_0.gguf` (**`110.55 MB`** vs Native MTP `1,300 MB`), trained from scratch in 60 min on 7,425 pure On-Policy BF16 sequences (`val_kl = 1.7753`, `est_al(K2/3/4) = 2.18 / 2.39 / 2.47`).

| Benchmark Suite (`K = 2`) | Base (`t/s`) | Native MTP (`t/s`) | **DPulse v4 (`t/s`)** | Speedup vs Base | **MTP Gain Ratio** | `acc_len` | Draft (`ms/rnd`) | Exact vs MTP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Held-Out 12** (`c=2048`) | 76.78 | 147.87 | **133.65** *(peak `158.89`)* | **1.74×** | **80.0%** | 2.26 | **1.65 ms** | **12/12** |
| Short 4-Domain (`d2t49k Q8_0`) | 76.99 | 138.38 | **113.70** *(math `138.77`)* | 1.48× | 59.8% | 1.90 | 1.77 ms | 3/4 |
| Short 4-Domain (`d2t32k Q4_0`) | 76.88 | 138.60 | **112.89** *(math `137.82`)* | 1.47× | 58.3% | 1.87 | **1.60 ms** | 3/4 |
| Short 4-Domain (`K = 3`, `d2t49k Q4_0`) | 76.88 | 154.47 | **116.46** *(math `146.07`)* | 1.51× | 51.0% | 2.04 | 2.14 ms | **4/4** |
| **Unseen Long 2K** (`ja`, `in=2,161`) | 76.12 | 140.67 | **112.97** | 1.48× | 57.1% | 1.95 | **1.69 ms** | Exact |
| **Unseen Long 5K** (`en`, `in=5,015`) | 75.37 | 142.89 | **112.83** | 1.50× | 55.5% | 2.04 | **1.71 ms** | Exact |
| **Unseen Long 4.6K** (`ja`, `in=4,596`) | 75.92 | 128.75 | **108.90** | 1.43× | 62.4% | 1.98 | **1.73 ms** | Exact |
| **Unseen Long 9.5K** (`ja`, `in=9,501`) | 74.90 | 120.91 | **99.29** | 1.33× | 53.0% | 1.89 | **1.69 ms** | Exact |

*(Per-round draft latency stays flat at **`1.65–1.73 ms`** from 40 tokens all the way to 9,501 tokens!)*

### 2. `Qwen/Qwen3.5-9B` (`Qwen3.5-9B-Q4_K_M.gguf`, 3 GPUs: CUDA & ROCm)

Adapter: `dpulse_v4_w256_d2t49k_q4_0.gguf` (**`73.24 MB`** vs Native MTP `~770 MB`, `W = 256`, `coarse_rope_theta = 500,000`, `val_kl = 1.4967`, `est_al(K2/3/4) = 2.23 / 2.45 / 2.53`).

| GPU / Backend | Benchmark Suite (`K = 2`) | Base (`t/s`) | Native MTP (`t/s`) | **DPulse v4 (`t/s`)** | **MTP Gain Ratio** | `acc_len` | Draft (`ms/rnd`) | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **1x Tesla V100 16GB**<br>*(CUDA `sm_70`)* | Short 4-Domain (`c=2048`) | 95.12 | 129.08 | **118.15** | 67.8% | 2.13 | 2.79 ms | **4/4** |
| | **Held-Out 12** (`c=2048`) | 94.66 | 130.76 | **124.62** *(peak `149.24`)* | **83.0%** | 2.27 | 2.79 ms | **12/12** |
| | Unseen Long 2K (`c=4096`) | 93.47 | 125.76 | **105.00** | 35.7% | 1.91 | 2.60 ms | **4/4** |
| | Unseen Long 4K–6K (`c=8192`) | 91.69 | 121.01 | **98.38** | 22.8% | 1.84 | 2.56 ms | **4/4** |
| | Unseen Long 9K–13K (`c=16384`) | 89.37 | 114.16 | **98.44** *(12.4K math `117.57`)* | 36.6% | 1.97 | 2.63 ms | **4/4** |
| **1x RTX 3060 Ti 8GB**<br>*(CUDA `sm_86`)* | **Held-Out 12** (`c=2048`) | 30.13* | 86.54* | **86.35*** *(4/12 beat MTP)* | **99.7%** | 2.28 | 4.34 ms | **12/12** |
| | Short 4-Domain (`c=2048`) | 31.66* | 84.51* | **76.33*** | **84.5%** | 2.11 | 4.42 ms | **4/4** |
| | Unseen Long 2K (`c=4096`) | 45.89* | 85.69* | **69.56*** | 59.5% | 1.95 | 4.26 ms | **4/4** |
| | Unseen Long 4K–6K (`c=8192`) | 51.59* | 85.49* | **65.02*** | 39.6% | 1.91 | 4.38 ms | **4/4** |
| **1x RX 9060 XT 16GB**<br>*(ROCm `gfx1200`)* | **Short 4-Domain** (`c=2048`) | 49.59 | 61.51 | **61.28** *(math `81.66`)* | **98.1%** | 2.07 | 4.15 ms† | **4/4** |
| | **Unseen Long 2K** (`c=4096`) | 47.25 | 67.03 | **63.13** | **80.3%** | 1.89 | 4.23 ms | **4/4** |
| | Unseen Long 4K–6K (`c=8192`) | 48.33 | 73.07 | **62.00** | 55.2% | 1.89 | 4.28 ms | 3/4 |
| | **Unseen Long 9K–13K** (`c=16384`) | 46.83 | 70.45 | **61.84** *(12.4K math `72.93`)* | **63.6%** | 1.95 | 4.29 ms | **4/4** |

*\* On an idle RTX 3060 Ti desktop, Held-Out 12 reached `110.36 t/s` vs `108.43 t/s` Native MTP (`104.6%` MTP gain, `draft=3.34 ms`); the `v4_w256` run had concurrent desktop GPU load scaling Base/MTP/DPulse together while retaining `99.7%` relative MTP gain and higher `acc_len` across all long suites.*  
*† Warmed steady-state `draft_ms`; note on AMD ROCm leave `HSA_ENABLE_SDMA` unset (default `1`).*

---

## Quickstart (`llama.cpp-dpulse`)

```bash
git clone https://github.com/kinoyu-ai/llama.cpp-dpulse
cd llama.cpp-dpulse
cmake -B build -DGGML_CUDA=ON   # or -DGGML_HIP=ON / -DGGML_METAL=ON / -DGGML_VULKAN=ON
cmake --build build --target llama-speculative-simple llama-cli llama-server -j

# Run Qwen3.8-27B with 110.5 MB MTP-free DPulse v4
./build/bin/llama-speculative-simple \
  -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --spec-type draft-dpulse \
  --dpulse-draft /path/to/dpulse_qwen38_27b_v4_d2t49k_q4_0.gguf \
  --spec-draft-n-max 2 --spec-draft-n-min 1 \
  -ngl 99 --fit off -c 4096 -n 256 --temp 0 --repeat-penalty 1.0 \
  -p "Write a thread-safe LRU cache with TTL in Python."
```

---

## Train DPulse on Any Transformer Model

DPulse auto-detects target Transformer geometry (`GQA`, `QK-Norm`, `Q-gate`, `SwiGLU`/`GeGLU`, fused `qkv_proj`/`gate_up_proj`, VLM text backbones) via `GenericHFTeacher` and `DPulseConfig.from_hf_config()`:

```bash
# Single-command pipeline for any HF CausalLM / VLM
python scripts/run_dpulse_pipeline.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --work-dir work/llama31_8b \
  --quant q4_0 --d2t-size 49152

# Turnkey RunPod 1x RTX PRO 6000 (96GB) kit for 27B/32B models (BF16 vLLM + BF16 training)
bash runpod/setup_runpod.sh
MODEL_ID="Qwen/Qwen3.8-27B" bash runpod/train_27b_pro6000.sh

# Verify portability across 4 Transformer families (Qwen3.5/3.8, Llama-3, Gemma-3/Qwen3, Phi-3/4)
python tests/test_portability.py
```

See [docs/PORTING_SPEC.md](docs/PORTING_SPEC.md) for the full tensor layout, equations, and integration guide for vLLM / SGLang / TensorRT-LLM / MLX / Candle, and [runpod/README_RUNPOD.md](runpod/README_RUNPOD.md) for cloud training instructions.

---

## Repository Structure

```text
DPulse/
├── LICENSE                             # CC BY-NC 4.0 (Non-Commercial)
├── README.md                           # Benchmarks, quickstart, and overview
├── docs/PORTING_SPEC.md                # Engine-agnostic runtime & tensor specification
├── dpulse/
│   ├── model.py                        # Model-agnostic DPulseConfig & DPulseAdapter (v4, MTP-free)
│   ├── teacher.py                      # GenericHFTeacher (CausalLM & VLM text-only, zero MTP)
│   ├── runtime_ref.py                  # Standalone ~260-line PyTorch reference engine
│   ├── export_gguf.py                  # Export adapter to GGUF v4 (Q4_0 / Q8_0 / F16, zero base weights)
│   └── export_safetensors.py           # Export adapter to SafeTensors + JSON (vLLM/SGLang/TRT-LLM/MLX)
├── scripts/
│   ├── run_dpulse_pipeline.py          # One-command train + dual export pipeline for any HF model
│   ├── train_dpulse.py                 # Generic online KL + latent embedding + RecGen trainer
│   ├── build_d2t.py                    # Multilingual draft-vocab index table builder
│   ├── prepare_prompts.py              # Clean UTF-8 4-domain prompt collector
│   ├── gen_onpolicy.py                 # On-policy generator via llama-server
│   └── eval_dpulse.py                  # Benchmark & lossless exact-match verifier
├── runpod/
│   ├── setup_runpod.sh                 # RunPod RTX PRO 6000 (96GB) bootstrap
│   ├── prepare_4domain_prompts.py      # Short + long 4-domain prompt builder
│   ├── gen_onpolicy_vllm.py            # Single-load BF16 vLLM On-Policy generator
│   ├── train_27b_pro6000.sh            # Turnkey 27B/32B training & dual export script
│   └── README_RUNPOD.md
├── tests/test_portability.py           # 4-family Transformer parity test suite (<= 2e-8 diff)
└── llama_cpp/                          # Synced backend-agnostic GGML runtime sources
```

---

## License

This project is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)**. Commercial use of the code, trained adapter weights, or derivative works is prohibited. See [LICENSE](LICENSE) for full details.

---

## References

- Fujitsu Research, *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, arXiv:2512.20687 (ACL 2026). https://arxiv.org/abs/2512.20687
