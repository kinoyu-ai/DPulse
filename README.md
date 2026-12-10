# DPulse

**DPulse** is a lightweight (`60.74M` trainable parameters) **hierarchical autoregressive speculative decoding adapter** and backend-agnostic runtime for **`Qwen/Qwen3.5-9B`**.

Inspired by hierarchical autoregressive language modeling (arXiv:2512.20687), DPulse separates draft token generation into two frequency domains:
1. A **low-rate Coarse Context Encoder** operating at **1/4 token frequency** (`C_enc = 4`) that compresses long-range history into `R = 4` prefix memory vectors via a **Context Converter**.
2. A **bounded-window Recursive Latent Top-Down Decoder (RecGen)** operating over a fixed `W = 64` sliding local KV window and reusing the target model's frozen `tok_embd`, NextN/MTP full-attention layer (`blk.32`), `output_norm`, and `lm_head` (`output`) weights.

All `K` draft tokens are generated inside a single recursive latent pass followed by **one batched `lm_head` projection**, completely eliminating sequential `lm_head` calls per draft token and keeping per-round draft latency **O(1) constant** from short prompts up to 8K+ contexts.

- **Adapter size**: `60.74M` trainable parameters (`64.9 MB` in `Q8_0` / `34.5 MB` in `Q4_0`) — **contains zero `Qwen3.5-9B` base model weights**.
- **Lossless output**: Every drafted token is verified by the unmodified `Qwen3.5-9B` target model via standard speculative verification (exact greedy parity).
- **Runs everywhere**: Official ready-to-build fork at **[kinoyu-ai/llama.cpp-dpulse](https://github.com/kinoyu-ai/llama.cpp-dpulse)** using 100% standard GGML ops — automatically targets **NVIDIA CUDA**, **AMD ROCm/HIP**, **Apple Metal**, **Vulkan**, **Intel SYCL**, **OpenCL**, **CPU-only (`-ngl 0`)**, and **multi-GPU** across `llama-server`, `llama-cli`, and `llama-speculative-simple`.
- **Engine-portable**: Self-contained GGUF format, 4-method runtime interface (`reset`, `ingest`, `step`, `free`), and complete math/tensor specification below for porting to **vLLM**, **SGLang**, **TensorRT-LLM**, **MLX**, **Candle**, or custom PyTorch engines.
- **License**: **CC BY-NC 4.0** (Non-Commercial — commercial use is strictly prohibited; see [LICENSE](LICENSE)).

---

## Benchmarks (Native Backends Across 3 GPUs, Short & Long Contexts)

Target model: `Qwen3.5-9B-Q4_K_M.gguf` (`-ngl 99 --temp 0 --repeat-penalty 1.0`), clean UTF-8 4-domain prompts (`code`, `math`, `en`, `ja`), `K = 2`, default backend settings (no hardware-specific custom kernels).

| GPU / Native Backend | Benchmark Suite | Base (`t/s`) | Native MTP `K=2` (`t/s`) | **DPulse `K=2` (`t/s`)** | Speedup vs Base | **MTP Gain Ratio** | DPulse `acc_len` | DPulse Step (`ms`) | Exact vs MTP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **1x Tesla V100 16GB**<br>*(CUDA `sm_70`)* | Short 4-Domain → 256 (`Q8_0`) | 94.64 | 128.46 | **125.58** | 1.33× | **91.5%** | 2.25 | 2.46 ms | 4/4 |
| | Short 4-Domain → 256 (`Q4_0`) | 94.64 | 128.46 | **126.49** | 1.34× | **94.2%** | 2.25 | 2.30 ms | 4/4 |
| | Held-Out Val 32 Prompts → 256 (`Q8_0`) | 94.45 | 128.80 | **133.56** | 1.41× | **113.9%** | 2.39 | 2.34 ms | 31/32* |
| | **Long-Context 2K → 256** (`c=4096`) | 87.20 | 127.06 | **130.47** | 1.50× | **108.6%** | 2.37 | 2.34 ms | 4/4 |
| | **Long-Context 4K → 256** (`c=8192`) | 92.61 | 130.25 | **135.82** | 1.47× | **114.8%** | 2.58 | 2.39 ms | 4/4 |
| | **Long-Context 8K → 256** (`c=12288`) | 90.80 | 118.99 | **120.35** | 1.33× | **104.8%** | 2.38 | 2.39 ms | 4/4 |
| | **Long-Gen Short → 1024** (`c=4096`) | 94.08 | 128.46 | **130.73** | 1.39× | **106.6%** | 2.31 | 2.26 ms | 4/4 |
| **1x RTX 3060 Ti 8GB**<br>*(CUDA `sm_86`)* | Short 4-Domain → 256 (`Q8_0`) | 66.83 | 107.01 | **112.28** | 1.68× | **113.1%** | 2.27 | 2.90 ms | 4/4 |
| | Short 4-Domain → 256 (`Q4_0`) | 68.22 | 107.18 | **112.76** | 1.65× | **114.3%** | 2.27 | 2.83 ms | 4/4 |
| | **Long-Context 2K → 256** (`c=3072`) | 66.76 | 109.69 | **114.21** | 1.71× | **110.5%** | 2.34 | 2.91 ms | 2/4† |
| | **Long-Context 4K → 256** (`c=5120`) | 62.75 | 113.75 | **124.43** | **1.98×** | **120.9%** | 2.59 | 2.89 ms | 4/4 |
| | **Long-Context 8K → 256** (`c=9216`) | 64.97 | 102.69 | **106.67** | 1.64× | **110.5%** | 2.28 | 3.00 ms | 4/4 |
| | **Long-Gen Short → 1024** (`c=4096`) | 67.60 | 107.54 | **114.75** | 1.70× | **118.1%** | 2.33 | 2.84 ms | 2/4† |
| **1x RX 9060 XT 16GB**<br>*(ROCm `gfx1200`)* | Short 4-Domain → 256 (`Q8_0`) | 47.02 | 68.09 | **66.91** | 1.42× | **94.4%** | 2.25 | 5.38 ms | 4/4 |
| | Short 4-Domain → 256 (`Q4_0`) | 46.90 | 66.80 | **66.31** | 1.41× | **97.5%** | 2.24 | 5.28 ms | 4/4 |
| | **Long-Context 2K → 256** (`c=4096`) | 46.54 | 73.05 | **67.58** | 1.45× | 79.4% | 2.36 | 4.93 ms | 4/4 |
| | **Long-Context 4K → 256** (`c=8192`) | 46.12 | 71.63 | **76.15** | **1.65×** | **117.7%** | 2.57 | 4.84 ms | 4/4 |
| | **Long-Context 8K → 256** (`c=12288`) | 45.19 | 59.12 | **61.02** | 1.35× | **113.7%** | 2.20 | 4.81 ms | 4/4 |
| | **Long-Gen Short → 1024** (`c=4096`) | 46.98 | 71.79 | **72.83** | 1.55× | **104.2%** | 2.28 | 4.29 ms | 4/4 |

\* V100 held-out 32-prompt validation: 31/32 exact match (1,196/1,197 chars identical on the 32nd due to standard CUDA batch-size FP tie-breaking).  
† 3060 Ti 2K/1024-gen: occasional single-token FP tie-break between batch sizes at `temp=0`. RX 9060 XT ROCm achieved 24/24 exact parity.

**Why DPulse scales cleanly to 8K+ contexts**: Because the local fine window is capped at `W = 64` tokens and global history is compressed into `R = 4` prefix vectors updated only every `C_enc = 4` tokens, DPulse's per-round draft cost stays **O(1) constant** (`2.34 → 2.39 ms` on V100, `2.90 → 3.00 ms` on 3060 Ti, `4.93 → 4.81 ms` on 9060 XT) regardless of prompt length.

---

## Architecture & Detailed Mechanism

### 1. System Architecture Diagram

```mermaid
flowchart TB
    subgraph Target["Target Model (Frozen Qwen3.5-9B)"]
        T_FWD["Target Forward / Parallel Verify (K+1 tokens)"]
        T_H["Pre-Norm Last Hidden States h_nextn (D=4096)"]
        T_EMB["Frozen tok_embd (V x 4096)"]
        T_BLK["Frozen NextN/MTP Layer blk.32 (GQA + SwiGLU)"]
        T_LM["Frozen lm_head (248K -> Sliced 49K via d2t)"]
        T_FWD --> T_H
    end

    subgraph Ingest["Stage A: Dual-Rate Context Ingest (Verified Tokens Only)"]
        EH["EH Fusion: eh_t = W_eh [RMSNorm(e_t) || RMSNorm(h_{t-1})]"]
        T_EMB --> EH
        T_H --> EH

        subgraph LocalPath["Fast Local Fine Path (Window W=64)"]
            L_KV["Incremental K/V Projection via frozen blk.32 W_k, W_v + k_norm (pre-RoPE)"]
            L_BUF["Sliding Ring Cache: k_eh_win, v_eh_win (max 64 tokens)"]
            L_KV --> L_BUF
        end

        subgraph CoarsePath["Low-Rate Coarse Path (1/4 Rate, C_enc=4)"]
            C_DOWN["Compress: 4096 -> 512 (eh_down)"]
            C_PEND["Pending Buffer (0..3 tokens) -> Flush every 4 tokens"]
            C_CHK["Context Chunker: concat 4x512 -> 1024 (chunker_proj + norm)"]
            C_ENC["Coarse Context Encoder: 1-Layer Causal GQA (d=1024, H=8, H_kv=4, RoPE 1e4)"]
            C_KV["Coarse KV Cache (max_ctx / 4 entries)"]
            C_CONV["Context Converter: 1024 -> R=4 x 4096 prefix vectors"]
            C_PKV["Pre-RoPE'd Prefix KV Cache: k_u_prefix, v_u_prefix (pos 0..R-1)"]
            C_DOWN --> C_PEND --> C_CHK --> C_ENC
            C_ENC <--> C_KV
            C_ENC --> C_CONV --> C_PKV
        end

        EH --> L_KV
        EH --> C_DOWN
    end

    subgraph Draft["Stage B: Bounded Top-Down Recursive Latent Decoder (RecGen, j = 0..K-1)"]
        KV_ASM["Zero-Projection Context KV Assembly: concat(k_u_prefix[0..3], RoPE(k_eh_win)[4..67])"]
        L_BUF --> KV_ASM
        C_PKV --> KV_ASM

        S0["Slot j=0: e^(0) = tok_embd[anchor_tok], h^(0) = h_last"]
        SJ["Slot j>=1: Latent Emb Predictor e^(j) = SwiGLU(RMSNorm(h^(j-1)) + slot_emb[j])"]
        DEC["Frozen blk.32 + Slot-Gated LoRA (r=64, gate g_j) + Coarse Attn Bias"]
        KV_APP["Append (k_cur, v_cur) at pos R + w_cur + j for next slot"]

        KV_ASM --> DEC
        S0 --> DEC
        DEC -->|"h^(j-1) (No lm_head!)"| SJ
        SJ --> DEC
        DEC --> KV_APP
        KV_APP --> DEC
    end

    subgraph Head["Stage C: Single Batched Projection & Verification"]
        STACK["Stack [h^(0), ..., h^(K-1)] (K x 4096)"]
        LM["1x Batched lm_head (49K via d2t) + Backend Argmax"]
        MAP["Map idx -> target vocab ID via d2t[idx]"]
        DEC --> STACK --> LM --> MAP
        T_LM -.-> LM
        T_BLK -.-> DEC
    end

    MAP -->|"K draft tokens"| T_FWD
```

### 2. Per-Round Speculative Execution & State Lifecycle

```mermaid
sequenceDiagram
    participant Host as Inference Engine (Server/CLI)
    participant Target as Target Model (Qwen3.5-9B)
    participant DP as DPulse Runtime (seq_id)

    Note over Host,DP: 1. Prefill Phase (or Slot Reset on pos == 0)
    Host->>DP: reset(seq_id) -> project coarse_init into k_u_prefix / v_u_prefix
    Host->>Target: decode(prompt tokens [0 .. N-1]) -> produces h_nextn[0 .. N-1]
    Host->>DP: ingest(seq_id, h_nextn[0..N-1], tokens[0..N-1])
    Note right of DP: Updates k_eh_win/v_eh_win (tail 64),<br/>coarse_k/coarse_v (every 4 tok),<br/>k_u_prefix/v_u_prefix, and h_last

    Note over Host,DP: 2. Decode Loop (Fused Single-Graph Step per Round)
    loop Until EOS or max_tokens
        Host->>DP: step(seq_id, pending_accepted_rows, anchor_tok, K)
        Note right of DP: Single fused graph:<br/>(a) Ingest n_acc+1 newly verified tokens<br/>(b) RecGen slots j=0..K-1 (no intermediate lm_head)<br/>(c) 1x batched lm_head + argmax -> K draft tokens
        DP-->>Host: draft_tokens[0 .. K-1]
        Host->>Target: decode([anchor_tok, draft_0, ..., draft_{K-1}]) (K+1 tokens in parallel)
        Target-->>Host: logits[0..K] + h_nextn[0..K]
        Host->>Host: Standard lossless verify -> accept n_acc in [0..K], sample bonus token
        Note right of Host: Deferred commit: pass n_acc+1 verified rows<br/>into next round's fused step() (zero extra graph launch!)
    end
```

---

### 3. Exact Mathematical Specification (For Re-Implementation & Porting)

Let $D = 4096$ (`d_model`), $H = 16$ (`n_heads`), $H_{kv} = 4$ (`n_kv_heads`), $d_h = 256$ (`head_dim`), $n_{\text{rot}} = 64$, $\theta_{\text{tgt}} = 10^7$, $\epsilon = 10^{-6}$, $D_c = 1024$ (`d_coarse`), $C_{\text{enc}} = 4$, $R = 4$ (`prefix_len`), $W = 64$ (`local_win`), $K_{\max} = 4$.

#### Step 1: Target Hidden-Token Fusion (`eh`)
Given a verified token $x_t$ with frozen target embedding $e_t = \text{tok\_embd}[x_t] \in \mathbb{R}^{D}$ and the previous position's pre-norm final-layer hidden state $h_{t-1} \in \mathbb{R}^{D}$:
$$\text{eh}_t = W_{\text{eh}} \Big[\text{RMSNorm}(e_t, w_{\text{enorm}}) \;\|\; \text{RMSNorm}(h_{t-1}, w_{\text{hnorm}})\Big] \in \mathbb{R}^{D}$$
where $w_{\text{enorm}}, w_{\text{hnorm}}, W_{\text{eh}}$ are the frozen target `blk.32.nextn.{enorm, hnorm, eh_proj}` weights.

> **Important indexing convention**: The first prompt token $x_0$ has no $h_{-1}$, so for a sequence of $N$ tokens $[x_0, \dots, x_{N-1}]$ and hidden states $[h_0, \dots, h_{N-1}]$, the `eh` sequence has $N - 1$ pairs: $(e_1, h_0), (e_2, h_1), \dots, (e_{N-1}, h_{N-2})$, while $h_{N-1}$ is stored in `h_last` to pair with the next anchor token $x_N$.

#### Step 2: Fast Local Sliding Window Cache ($W = 64$)
For the tail $\min(n_{\text{eh}}, W)$ newly ingested $\text{eh}$ vectors, project once through the frozen target `blk.32` attention norm and $W_K, W_V$:
$$\tilde{a}_t = \text{RMSNorm}(\text{eh}_t, w_{\text{attn\_norm}})$$
$$k_t^{\text{pre}} = \text{RMSNorm}\big(\text{reshape}(W_K \tilde{a}_t, [H_{kv}, d_h]), w_{k\_\text{norm}}\big), \qquad v_t = \text{reshape}(W_V \tilde{a}_t, [H_{kv}, d_h])$$
Append $(k_t^{\text{pre}}, v_t)$ to the fixed-size ring/sliding buffer (`k_eh_win`, `v_eh_win`), retaining at most the last $W = 64$ entries. **Notice `k_eh_win` is stored pre-RoPE**, so at draft time it only needs a cheap elementwise RoPE rotation at positions $[R, R + w_{\text{cur}} - 1]$ with zero matrix multiplications!

#### Step 3: Low-Rate Context Chunker & Coarse Context Encoder ($C_{\text{enc}} = 4$)
Every ingested $\text{eh}_t$ is compressed to $D_c / 2 = 512$:
$$c_t = W_{\text{eh\_down}}\,\text{RMSNorm}(\text{eh}_t, w_{\text{eh\_down\_norm}}) \in \mathbb{R}^{512}$$
Vectors $c_t$ accumulate in a tiny pending buffer (`0..3` entries). Whenever 4 vectors form a full chunk $m$:
$$z_m = \text{RMSNorm}\Big(W_{\text{chunker}}\,[c_{4m} \| c_{4m+1} \| c_{4m+2} \| c_{4m+3}],\; w_{\text{chunker\_norm}}\Big) \in \mathbb{R}^{1024}$$
The chunk $z_m$ passes through a **1-layer causal GQA Transformer** (`d_coarse=1024`, `H=8`, `H_kv=4`, `d_h=128`, `d_ff=2048`, QK-RMSNorm, full NeoX RoPE with $\theta_c = 10000$, SwiGLU FFN) maintaining its own compact KV cache of length $\lfloor T / 4 \rfloor$. Before any complete 4-token chunk exists ($m = 0$), the coarse state defaults to the learned vector `coarse_init` $\in \mathbb{R}^{1024}$.

#### Step 4: Context Converter ($R = 4$ Prefix Vectors)
Whenever the coarse state updates to $x_{\text{coarse}} \in \mathbb{R}^{1024}$ (at reset or every 4 tokens), convert it into $R = 4$ target-space prefix vectors and pre-project + pre-RoPE their K/V cache at positions $0 \dots R-1$:
$$U = \text{RMSNorm}_{\text{out}}\Big(\text{reshape}\big(W_{\text{conv}}\,\text{RMSNorm}_{\text{in}}(x_{\text{coarse}}),\; [R, D]\big)\Big) \in \mathbb{R}^{R \times D}$$
$$K_U = \text{RoPE}_{\text{NeoX}}\big(\text{RMSNorm}(W_K\,\text{RMSNorm}(U)),\; \text{pos}=[0..R-1],\; n_{\text{rot}}=64,\; \theta=10^7\big)$$
$$V_U = W_V\,\text{RMSNorm}(U)$$

#### Step 5: Recursive Latent Top-Down Decoder (RecGen, Slots $j = 0 \dots K-1$)
Assemble context K/V of length $L_{\text{ctx}} = R + w_{\text{cur}} \le 68$:
$$K_{\text{ctx}} = \big[K_U \;\|\; \text{RoPE}_{\text{NeoX}}(K_{\text{eh\_win}}, \text{pos}=[R..R+w_{\text{cur}}-1])\big], \qquad V_{\text{ctx}} = \big[V_U \;\|\; V_{\text{eh\_win}}\big]$$
Set $h^{(-1)} = h_{\text{last}}$. For each draft slot $j = 0, \dots, K-1$:
1. **Token / Latent Embedding**:
   - If $j = 0$: $e^{(0)} = \text{tok\_embd}[t_{\text{anchor}}]$ (exact verified token embedding).
   - If $j \ge 1$: predict the next latent embedding directly from $h^{(j-1)}$ via the **SwiGLU Latent Embedding Predictor** (no `lm_head` call!):
     $$\tilde{x}^{(j)} = \text{RMSNorm}(h^{(j-1)}, w_{\text{lat\_in\_norm}}) + \text{lat\_slot\_emb}[j]$$
     $$e^{(j)} = W_{\text{lat\_down}}\Big(\text{SiLU}(W_{\text{lat\_gate}}\tilde{x}^{(j)}) \odot (W_{\text{lat\_up}}\tilde{x}^{(j)})\Big)$$
2. **Slot-Biased Fusion**:
   $$x_q^{(j)} = \text{eh}\big(e^{(j)}, h^{(j-1)}\big) + \text{eh\_slot\_bias}[j]$$
3. **Frozen `blk.32` + Slot-Gated LoRA ($r = 64$)**:
   Let scalar gate $g_j = \text{lora\_slot\_gate}[j]$ (trained near $g_0 \approx 0$ to preserve exact slot-0 MTP accuracy, and $g_{j \ge 1} \approx 1$ to adapt `blk.32` to latent inputs). Every linear layer $W \in \{W_Q, W_K, W_V, W_O, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}\}$ computes:
   $$y = W x + g_j \cdot W_{\text{up}}^{\text{lora}} \big(W_{\text{down}}^{\text{lora}} x\big)$$
   *(Note: $\text{scale} = \alpha / r$ is already pre-folded into `dpulse.lora.*.up.weight` during GGUF export!)*
4. **Qwen3.5 Gated Full-Attention**:
   - $Q_{\text{full}} \in \mathbb{R}^{H \times 2 d_h}$ is split **per head** into $Q \in \mathbb{R}^{H \times d_h}$ and $\text{gate} \in \mathbb{R}^{H \times d_h}$.
   - Apply `attn_q_norm` to $Q$, `attn_k_norm` to $k_{\text{cur}}$, and partial NeoX RoPE ($n_{\text{rot}}=64, \theta=10^7$) at position $p_j = L_{\text{ctx}} + j$.
   - Append $(k_{\text{cur}}, v_{\text{cur}})$ to $(K_{\text{ctx}}, V_{\text{ctx}})$.
   - Attention logits add per-head bias $b_h = \text{coarse\_attn\_bias}[h]$ on prefix columns $0 \dots R-1$, and $0.0$ on local window and draft columns $R \dots L_{\text{ctx}} + j$.
   - Multiply attention output by $\sigma(\text{gate})$ before $W_O$, then apply residual + `attn_post_norm` + SwiGLU FFN + residual + final `head_norm` (`shared_head_norm` or `output_norm`) to obtain $h^{(j)}$.

#### Step 6: Single Batched `lm_head` + Optional Runtime `d2t` Slicing
Stack $H_{\text{all}} = [h^{(0)}, \dots, h^{(K-1)}] \in \mathbb{R}^{K \times D}$ and run **one batched matrix multiplication**:
$$Z = W_{\text{out,sub}}\,H_{\text{all}}^\top \in \mathbb{R}^{V_{\text{eff}} \times K}, \qquad \hat{i}_j = \arg\max_v Z_{v,j}$$
If the optional `int32` index table `dpulse.d2t` ($V_{\text{eff}} = 49152$) is present in the adapter GGUF:
- **At load time (once)**: slice rows `W_out_sub[i] = model.output[d2t[i]]` on device (no base weights stored in the adapter file!).
- **At draft time**: map each argmax index back to the target vocabulary: $\hat{t}_j = \text{d2t}[\hat{i}_j]$.

---

## GGUF Adapter Binary Format Specification

Every DPulse adapter is a standalone GGUF file with `general.architecture = "dpulse"` (zero base model weights).

### Required Metadata KV Keys

| GGUF Key | Type | Qwen3.5-9B Value | Description |
| :--- | :---: | :---: | :--- |
| `general.architecture` | string | `"dpulse"` | Architecture identifier (used for auto-detection via `-md`) |
| `dpulse.version` | int32 | `2` | Format version |
| `dpulse.target_model` | string | `"Qwen3.5-9B"` | Target model family |
| `dpulse.d_model` | int32 | `4096` | Target hidden size $D$ |
| `dpulse.n_heads` / `dpulse.n_kv_heads` / `dpulse.head_dim` | int32 | `16` / `4` / `256` | Target `blk.32` GQA geometry |
| `dpulse.ff_dim` | int32 | `12288` | Target `blk.32` SwiGLU hidden dim |
| `dpulse.n_rot` / `dpulse.target_rope_theta` | int32 / f32 | `64` / `10000000.0` | Target partial NeoX RoPE params |
| `dpulse.d_coarse` | int32 | `1024` | Coarse encoder hidden size $D_c$ |
| `dpulse.coarse_heads` / `coarse_kv_heads` / `coarse_head_dim` | int32 | `8` / `4` / `128` | Coarse encoder GQA geometry |
| `dpulse.coarse_ff_dim` / `dpulse.n_coarse_layers` | int32 | `2048` / `1` | Coarse FFN dim & layer count |
| `dpulse.chunk_size_enc` / `dpulse.prefix_len` / `dpulse.local_win` | int32 | `4` / `4` / `64` | $C_{\text{enc}}$, $R$, $W$ |
| `dpulse.coarse_rope_theta` | f32 | `10000.0` | Coarse NeoX RoPE base |
| `dpulse.max_draft_k` / `dpulse.latent_ff_dim` | int32 | `4` / `2048` | Max draft slots & RecGen FFN dim |
| `dpulse.lora_r_lat` / `dpulse.lora_alpha` | int32 / f32 | `64` / `64.0` | LoRA rank & alpha (scale pre-folded into `up.weight`) |
| `dpulse.rms_norm_eps` | f32 | `1e-6` | RMSNorm epsilon |

### Tensor Layout Table

*(PyTorch `[out, in]` shape; GGML stores column-major `[in, out]`.)*

| Module | GGUF Tensor Name | PyTorch Shape | Stored Dtype | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **Chunker** | `dpulse.eh_down_norm.weight` | `[4096]` | `F32` | Pre-compression RMSNorm |
| | `dpulse.eh_down.weight` | `[512, 4096]` | `Q8_0`/`Q4_0`/`F16` | Compress $\text{eh}_t$ to $D_c/2$ |
| | `dpulse.chunker.proj.weight` | `[1024, 2048]` | `Q8_0`/`Q4_0`/`F16` | $C_{\text{enc}} \cdot (D_c/2) \to D_c$ |
| | `dpulse.chunker.norm.weight` | `[1024]` | `F32` | Post-chunker RMSNorm |
| | `dpulse.coarse_init` | `[1024]` | `F32` | Initial coarse state before chunk 0 |
| **Coarse Layer `l`** | `dpulse.coarse.{l}.attn_norm.weight` | `[1024]` | `F32` | Pre-attention RMSNorm |
| | `dpulse.coarse.{l}.wq.weight` | `[1024, 1024]` | `Q8_0`/`Q4_0`/`F16` | Coarse Q projection |
| | `dpulse.coarse.{l}.wk.weight`, `wv.weight` | `[512, 1024]` | `Q8_0`/`Q4_0`/`F16` | Coarse K, V projections |
| | `dpulse.coarse.{l}.wo.weight` | `[1024, 1024]` | `Q8_0`/`Q4_0`/`F16` | Coarse O projection |
| | `dpulse.coarse.{l}.q_norm.weight`, `k_norm.weight` | `[128]` | `F32` | Per-head QK-RMSNorm |
| | `dpulse.coarse.{l}.ffn_norm.weight` | `[1024]` | `F32` | Pre-FFN RMSNorm |
| | `dpulse.coarse.{l}.w_gate.weight`, `w_up.weight` | `[2048, 1024]` | `Q8_0`/`Q4_0`/`F16` | Coarse SwiGLU gate/up |
| | `dpulse.coarse.{l}.w_down.weight` | `[1024, 2048]` | `Q8_0`/`Q4_0`/`F16` | Coarse SwiGLU down |
| **Converter** | `dpulse.conv.in_norm.weight` | `[1024]` | `F32` | Pre-converter RMSNorm |
| | `dpulse.conv.proj.weight` | `[16384, 1024]` | `Q8_0`/`Q4_0`/`F16` | $D_c \to R \cdot D$ |
| | `dpulse.conv.out_norm.weight` | `[4096]` | `F32` | Per-prefix-token RMSNorm |
| | `dpulse.coarse_attn_bias` | `[16]` | `F32` | Learned attention bias on prefix cols `0..R-1` |
| **RecGen** | `dpulse.lat.in_norm.weight` | `[4096]` | `F32` | Pre-latent-predictor RMSNorm |
| | `dpulse.lat.gate.weight`, `dpulse.lat.up.weight` | `[2048, 4096]` | `Q8_0`/`Q4_0`/`F16` | Latent SwiGLU gate/up |
| | `dpulse.lat.down.weight` | `[4096, 2048]` | `Q8_0`/`Q4_0`/`F16` | Latent SwiGLU down |
| | `dpulse.lat.slot_emb.weight` | `[4, 4096]` | `F32` | Per-slot latent conditioning |
| | `dpulse.eh_slot_bias` | `[4, 4096]` | `F32` | Per-slot additive bias on $\text{eh}_j$ |
| **LoRA (`blk.32`)** | `dpulse.lora.q.{down,up}.weight` | `[64, 4096]`, `[8192, 64]` | `Q8_0`/`Q4_0`/`F16` | Note: `q_proj` is `2 * 4096 = 8192` (`Q \|\| gate`) |
| | `dpulse.lora.{k,v}.{down,up}.weight` | `[64, 4096]`, `[1024, 64]` | `Q8_0`/`Q4_0`/`F16` | Scale $\alpha/r$ pre-folded into `up.weight` |
| | `dpulse.lora.o.{down,up}.weight` | `[64, 4096]`, `[4096, 64]` | `Q8_0`/`Q4_0`/`F16` | Output projection LoRA |
| | `dpulse.lora.{gate,up}.{down,up}.weight` | `[64, 4096]`, `[12288, 64]` | `Q8_0`/`Q4_0`/`F16` | FFN gate/up LoRA |
| | `dpulse.lora.down.{down,up}.weight` | `[64, 12288]`, `[4096, 64]` | `Q8_0`/`Q4_0`/`F16` | FFN down LoRA |
| | `dpulse.lora.slot_gate` | `[4]` | `F32` | Scalar gate $g_j$ per draft slot (`g_0 ~ 0`) |
| **Vocab Map** | `dpulse.d2t` *(optional)* | `[49152]` | `I32` | Target token IDs for runtime `lm_head` slicing |

---

## Porting Guide for Other Inference Engines (vLLM / SGLang / TensorRT-LLM / MLX / Candle)

DPulse is intentionally designed so any LLM engine with speculative decoding support can adopt it in **~250–400 lines of code** without modifying a single target-model kernel:

### 1. Five Frozen Target Tensors Required
Expose read-only references to:
1. `tok_embd` (`[V, D]`)
2. Target NextN/MTP layer `blk.32`: `nextn.{enorm, hnorm, eh_proj}`, `attn_norm`, `wq` (`[2*H*d_h, D]`), `wk`, `wv`, `wo`, `attn_q_norm`, `attn_k_norm`, `attn_post_norm`, `ffn_gate`, `ffn_up`, `ffn_down`, and `nextn.shared_head_norm` (or `output_norm`)
3. `lm_head` (`output`, or tied `tok_embd`) — sliced once at startup using `dpulse.d2t` if present
4. Pre-norm final-layer hidden states `h_nextn` (`[n_tokens, D]`, already extracted for Eagle3 / MTP in vLLM, SGLang, and `llama.cpp`)

### 2. Minimal 4-Method Engine Interface

```python
class DPulseProposer:
    def reset(self, seq_id: int) -> None:
        """Clear local window (W=64), pending chunk buffer (0..3), coarse KV cache,
        and project coarse_init -> k_u_prefix, v_u_prefix (pos 0..R-1)."""

    def ingest(self, seq_id: int, h_rows: Tensor, token_ids: list[int]) -> None:
        """Called after prefill (or standalone catch-up). Pairs (e[t], h[t-1]),
        updates sliding k_eh_win/v_eh_win (tail W), flushes full C_enc=4 chunks
        through the 1-layer coarse encoder -> converter, and stores h_last."""

    def step(self, seq_id: int, accept_h_rows: Tensor, accept_token_ids: list[int],
             anchor_tok: int, K: int) -> list[int]:
        """Fused per-round call: ingest newly accepted tokens (n_acc + 1),
        run K recursive latent steps over blk.32 + slot-gated LoRA,
        execute 1x batched lm_head (+ d2t mapping) -> return K draft token IDs."""

    def free(self, seq_id: int) -> None:
        """Release per-sequence buffers when a request finishes."""
```

### 3. Porting Checklist & Common Pitfalls
- **NeoX RoPE half-split**: Both the coarse encoder (`n_rot=128, theta=1e4`) and `blk.32` (`n_rot=64, theta=1e7`) use **NeoX** (`rotate_half`: first half / second half of `n_rot`), NOT interleaved GPT-J pairs.
- **Qwen3.5 `q_proj` gate layout**: `q_proj` outputs `[H, 2 * d_h]` where for **each head** the first `d_h=256` dims are `Q` and the second `d_h=256` dims are `gate` (interleaved per head, NOT `[H*d_h || H*d_h]`).
- **Pre-folded LoRA scale**: `export_gguf.py` folds `lora_alpha / lora_r_lat` into `dpulse.lora.*.up.weight`. Do **not** multiply by `alpha / r` a second time when loading from GGUF — multiply only by `lora_slot_gate[j]` (skipping the LoRA matmul completely when `|g_j| < 1e-6`, which saves ~40% compute on slot `j = 0`).
- **Pre-RoPE `k_eh_win` caching**: Cache `k_eh_win` **after** `attn_k_norm` and **before** RoPE. At draft time, apply RoPE at positions `[R .. R + w_cur - 1]` so window slides require zero re-projection through `W_K / W_V`.
- **Parity Verification**: Verify your port against `dpulse/model.py` (`DPulseV2Adapter.forward_anchors`) on a 64-token prompt — all `K` draft token IDs should match 100% identically.

---

## Quickstart (Ready-to-Use `llama.cpp` Fork)

Clone **[kinoyu-ai/llama.cpp-dpulse](https://github.com/kinoyu-ai/llama.cpp-dpulse)** — DPulse is natively integrated and works across **CUDA, ROCm, Metal, Vulkan, SYCL, and CPU**:

```bash
git clone https://github.com/kinoyu-ai/llama.cpp-dpulse.git
cd llama.cpp-dpulse

# Choose your backend:
# NVIDIA CUDA:   cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
# AMD ROCm/HIP:  cmake -B build -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1200 -DCMAKE_BUILD_TYPE=Release
# Apple Metal:   cmake -B build -G Ninja -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
# Vulkan:        cmake -B build -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
# Intel SYCL:    cmake -B build -G Ninja -DGGML_SYCL=ON -DCMAKE_BUILD_TYPE=Release
# CPU-only:      cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release

cmake --build build --target llama-server llama-cli llama-speculative-simple -j
```

### Run OpenAI-Compatible Server (`llama-server`), CLI (`llama-cli`), or Benchmark (`llama-speculative-simple`)

Passing `--dpulse-draft` (or simply `-md <dpulse.gguf>`, auto-detected via `general.architecture = "dpulse"`) automatically enables `draft-dpulse`, loads `blk.32`, and places DPulse on the target model's exact backend:

```bash
# OpenAI-compatible API server + WebUI
./build/bin/llama-server \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --dpulse-draft /path/to/dpulse-qwen3.5-9b-d2t49k-q8_0.gguf \
  --spec-draft-n-max 2 -ngl 99 -c 8192 --port 8080

# Interactive CLI chat
./build/bin/llama-cli \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  -md /path/to/dpulse-qwen3.5-9b-d2t49k-q8_0.gguf \
  --spec-draft-n-max 2 -ngl 99 -c 4096

# Speculative decoding benchmark
./build/bin/llama-speculative-simple \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --dpulse-draft /path/to/dpulse-qwen3.5-9b-d2t49k-q8_0.gguf \
  --spec-draft-n-max 2 --spec-draft-n-min 1 \
  -ngl 99 -c 4096 -n 256 --temp 0 --repeat-penalty 1.0 \
  -p "Write a thread-safe LRU cache with TTL in Python."
```

*(Note for AMD ROCm single-GPU users: leave `HSA_ENABLE_SDMA` unset/default (`1`) — setting `HSA_ENABLE_SDMA=0` stalls HIP Graphs during speculative verification.)*

---

## Repository Structure

```text
DPulse/
├── LICENSE                             # CC BY-NC 4.0 (Non-Commercial)
├── README.md                           # Architecture diagrams, math spec, GGUF layout, porting guide
├── requirements.txt
├── dpulse/
│   ├── __init__.py
│   ├── model.py                        # DPulseV2Config & DPulseV2Adapter (PyTorch reference)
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
    ├── src/llama-dpulse.cpp            # Universal backend-agnostic GGML DPulse runtime
    ├── common/speculative-dpulse.h     # GGUF adapter loader header
    ├── common/speculative-dpulse.cpp   # GGUF adapter loader implementation
    └── patches/dpulse_hooks_reference.txt
```

---

## Reproduce Training & Export from Scratch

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

# 4. Train DPulse adapter (2x 16GB GPUs)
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
```

---

## License

This project is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)**. Commercial use of the code, trained adapter weights, or derivative works is prohibited. See [LICENSE](LICENSE) for full details.

---

## References

- Fujitsu Research, *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, arXiv:2512.20687 (ACL 2026). https://arxiv.org/abs/2512.20687
