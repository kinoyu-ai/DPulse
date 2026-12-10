# DPulse Inference Engine Porting Specification (v4 / MTP-Free)

This document defines the minimal contract required to integrate **DPulse** speculative decoding into any LLM inference engine (**vLLM**, **SGLang**, **TensorRT-LLM**, **MLX**, **Candle**, **`llama.cpp`**, etc.) for **any causal Transformer model** (Qwen2.5/3/3.5, Llama-3, Mistral, Gemma-2/3, DeepSeek, Phi-3/4, hybrid GDN/Mamba+Attention models, and MoE models).

> **Reference Citation**: DPulse's low-rate coarse encoder + bounded top-down local decoder design is inspired by *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation* (arXiv:2512.20687).

---

## 1. Zero-MTP Principle & Target Engine Hooks

DPulse requires **no separate draft model** and **no MTP / NextN layer**. It reuses the base model's own frozen final full-attention layer (`layers[target_layer_idx]`), `embed_tokens`, `output_norm`, and `lm_head`.

A host inference engine only needs **2 read-only activation hooks** on the target forward pass:

| Hook | Tensor Captured | Shape (for `N` verified tokens) | Location |
|---|---|---|---|
| **Hook A** | `h_tap0`, `h_tap1` | `[N, D]` each | **Input** to `layers[tap_layers[0]]` and `layers[tap_layers[1]]` (e.g., layers `8, 20` on 32-layer models) |
| **Hook B** | `h_final` | `[N, D]` | **Output** of final `output_norm` (immediately before `lm_head`) |

And **4 read-only weight references** from the already-loaded target model:
1. `embed_tokens` (`[V, D]`)
2. `layers[target_layer_idx]` (`input_layernorm`, `q/k/v/o_proj`, optional `q/k_norm`, `post_attention_layernorm`, `gate/up/down_proj`)
3. `output_norm` (`[D]`)
4. `lm_head` (`[V, D]`, optionally row-sliced once at load time via `dpulse.d2t` to `[V_sub, D]`)

---

## 2. Four-Method Runtime Contract

See the executable PyTorch reference implementation in [`dpulse/runtime_ref.py`](../dpulse/runtime_ref.py):

```python
class DPulseEngine:
    def reset(self, seq_id: int) -> None: ...
    def ingest(self, seq_id: int, h_tap0, h_tap1, h_final, token_ids) -> None: ...
    def draft(self, seq_id: int, anchor_token: int, k: int = 2, p_min: float = 0.0) -> tuple[list[int], list[float]]: ...
    def step(self, seq_id: int, h_tap0, h_tap1, h_final, ingest_tokens, anchor_token: int, k: int = 2, p_min: float = 0.0): ...
```

### Speculative Loop Alignment
1. **Prefill** prompt `[t_0, ..., t_{L-1}]` on target model → sample `t_L` → call `ingest(seq, h_tap0, h_tap1, h_final, [t_0..t_{L-1}])` → call `draft(seq, anchor_token=t_L, k=K)`.
2. **Verify** `[t_L, d_1, ..., d_K]` in one target forward pass → accept `a` draft tokens (`0 <= a <= K`) plus bonus token `t_{next}` (total `a + 1` verified tokens).
3. **Combined Step** (`step()`): Pass the `a + 1` accepted rows (`h_tap0[:a+1]`, `h_tap1[:a+1]`, `h_final[:a+1]`, `tokens=[t_L, d_1..d_a]`) AND `anchor_token=t_{next}` to emit the next `K` draft tokens in a single graph launch.
4. **No KV Rollback Needed**: Because DPulse only ingests **already-verified** tokens, rejected draft tokens never enter the Coarse KV cache or the Local KV window!

---

## 3. State & Memory Layout (O(1) Local + 0.125 KB/tok Coarse)

| Per-Sequence State | Shape / Dtype | Memory Footprint |
|---|---|---|
| `k_eh_win`, `v_eh_win` | `[n_kv_heads, W=64, head_dim]` (F16/F32) | Fixed constant `O(1)` (~1 MB/seq at F32, ~0.5 MB at F16) |
| `pending` | `[C_enc=4, d_coarse/2]` | Negligible (~4 KB) |
| `coarse_k`, `coarse_v` | `[n_coarse_layers, coarse_kv_heads, T/C_enc, coarse_head_dim]` (**F16**) | **`0.125 KB / token`** (32× smaller than full-layer KV) |
| `k_u_prefix`, `v_u_prefix` | `[n_kv_heads, R=4, head_dim]` | Negligible (~64 KB) |
| `h_last` | `[D]` | Negligible (~16 KB) |

---

## 4. Portable Weight Formats

DPulse exports to **two standard formats** with identical tensor names and zero base model weights:

1. **SafeTensors + JSON (`dpulse/export_safetensors.py`)** — recommended for **vLLM, SGLang, TensorRT-LLM, PyTorch, MLX, Candle**:
   - `dpulse_config.json`: full model architecture traits (`has_q_gate`, `has_qk_norm`, `ffn_act`, `target_layer_idx`, `tap_layers`, `n_rot`, `target_rope_theta`, `fused_projections`, `lora_scale_prefolded`).
   - `dpulse_adapter.safetensors`: all adapter weights (optionally fused `eh.ff_gu`, `lat.gu`, `ffn_ad.gu`, `lora.qkv.down` with `alpha/r` pre-folded into `lora.*.up`).
   - `d2t.npy` / `dpulse.d2t`: optional `int32` vocabulary shortlist mapping draft token ID → target token ID.
2. **GGUF (`dpulse/export_gguf.py`)** — recommended for **`llama.cpp` / `ggml` / Ollama / LM Studio**:
   - `general.architecture = "dpulse"`, `dpulse.version = 4`, quantized (`Q4_0` ~73 MB or `Q8_0` ~138 MB).

---

## 5. Engine-Specific Integration Blueprints

### vLLM / SGLang (`SpecDecodeWorker` / `EAGLEProposer`-style plugin)
1. Register two lightweight forward hooks (or return `aux_hidden_states` like vLLM's EAGLE-3 `extract_hidden_states` interface!) on `model.layers[tap_layers[0]]`, `model.layers[tap_layers[1]]`, and `model.norm`.
2. Load `dpulse_config.json` + `dpulse_adapter.safetensors` into a `DPulseProposer` module holding direct references to the target worker's `model.layers[target_layer_idx]`, `embed_tokens`, `norm`, and `lm_head` (for TP > 1, shard `lora_q/k/v/o` and `ffn_ad_gu/down` identically to the target layer!).
3. Capture the `draft()` loop inside a **CUDA Graph** (fixed `Lctx = R + W` with masked padding for steady-state decode) — eliminates Python dispatch overhead and yields `~1.0–1.5 ms/round` on A100/H100/RTX Pro 6000.

### TensorRT-LLM / MLX / Candle
1. Load `dpulse_config.json` + `dpulse_adapter.safetensors` directly (native SafeTensors support in all three engines).
2. Wire `has_q_gate` and `has_qk_norm` from `dpulse_config.json` (or auto-detect from `q_proj` output dim and presence of `q_norm`/`k_norm`).
3. Keep `eh_ff`, `lat`, and `ffn_ad` SwiGLU activations in FP32 when running in FP16 to guarantee numerical stability; BF16 runs natively.

### `llama.cpp` (`llama.cpp-dpulse`)
- Already implemented in [`src/llama-dpulse.cpp`](../llama_cpp/llama-dpulse.cpp) and [`common/speculative-dpulse.cpp`](../llama_cpp/speculative-dpulse.cpp).
- Auto-detects `has_q_gate` and `has_qk_norm` from the loaded target GGUF, runs entirely on the target GPU backend (`CUDA`, `ROCm`, `Metal`, `Vulkan`, `SYCL`, `CPU`), and skips loading `blk.32.*` (MTP) completely.

---

## 6. Training DPulse for a New Transformer Model (1 Command)

Given any Hugging Face model ID and GPU compute (e.g. RunPod 1x A100 80GB or 1x RTX Pro 6000 96GB):

```bash
python scripts/run_dpulse_pipeline.py \
    --model Qwen/Qwen3-8B \
    --work-dir ./runs/qwen3_8b \
    --train-prompts ./data/my_4domain_prompts.jsonl \
    --max-len 1024 \
    --epochs 2 \
    --single-gpu --dtype bf16 \
    --export-formats safetensors,gguf
```

The pipeline automatically detects the model architecture, selects the last full-attention layer and tap layers, auto-calibrates residual scales (`eh_skip_e/h`), generates On-Policy completions (via vLLM if installed, else HF `generate`), builds the D2T table, trains the adapter, and exports both SafeTensors and GGUF.
