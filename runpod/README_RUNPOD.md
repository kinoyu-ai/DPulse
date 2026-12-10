# RunPod 1x RTX PRO 6000 (96GB) — Qwen3.8-27B DPulse v4 学習・書き出しガイド

**1x NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7)** 上で、完全 MTP-free・長文対応の **DPulse v4** アダプター（`Qwen3.8-27B` / `Qwen3.5-27B` 等）をワンストップで学習・エクスポートする手順です。

---

## 1. RunPod ポッド作成時の推奨設定

| 項目 | 推奨設定 |
|---|---|
| **GPU** | **1x RTX PRO 6000 Blackwell (96 GB)** |
| **Template** | PyTorch 2.6+ / CUDA 12.8 (`runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04` 等) |
| **Container Disk** | `40 GB` |
| **Volume Disk (`/workspace`)** | **`200 GB` 以上**（27B BF16 モデル ~56 GB + キャッシュ + チェックポイント用） |
| **Environment Variables** | `HF_TOKEN=<あなたの Hugging Face Token>`（プライベートモデルや HF アップロードを使う場合） |

### 27B モデルでの VRAM 内訳（1x RTX PRO 6000 96GB / BF16）
- 凍結ベースモデル本体（64 層、`d_model=5120`、**Vision Tower 破棄・MTP `blk.64` 未ロード**）: **~54 GB**
- DPulse アダプター（~195M params、FP32 重み + AdamW 状態）: **~3.1 GB**
- 活性値（`max_len=2560`、**アンカー位置限定 `lm_head`** により全系列 `[1, L, 248320]` ロジット生成を回避）: **~4〜6 GB**
- **ピーク合計: ~62〜64 GB / 96 GB**（30 GB 以上の余裕で OOM なし）

### 自動設定される Qwen3.8-27B 構成（`DPulseConfig.from_hf_config`）
- `target_layer_idx = 63`（最終 Full-Attention 層を再利用、MTP `blk.64` は完全不使用）
- `tap_layers = (16, 40)`
- `d_model = 5120`, `n_heads = 24`, `n_kv_heads = 4`, `head_dim = 256`, `has_q_gate = True`, `has_qk_norm = True`
- `eh_ff_dim = 1280`, `ffn_adapt_dim = 3840`, `lora_r = 192`, `coarse_rope_theta = 500000.0`（2K〜128K 長文対応）
- 量子化後 GGUF サイズ: **`Q4_0` 約 110 MB**（27B Native MTP `blk.64` 約 290 MB の半分以下）

---

## 2. SSH 接続後の実行コマンド（コピペ 2 ステップ）

### Step 1: リポジトリ取得 & 環境セットアップ（約 3〜5 分）
```bash
cd /workspace
git clone https://github.com/kinoyu-ai/DPulse.git
cd DPulse
bash runpod/setup_runpod.sh
```
*(ローカルから直接転送する場合は `scp -r DPulse root@<RUNPOD_IP>:/workspace/` でも可)*

### Step 2: 27B 純 On-Policy 生成（短文 6,000＋長文 1,600）→ 学習 → GGUF & SafeTensors 書き出し
```bash
export MODEL_ID="<Qwen3.8-27B の HF Repo ID または /workspace/models/... パス>"
# 例: export MODEL_ID="Qwen/Qwen3.5-27B"
export HF_TOKEN="hf_..."

# 学習後に Private HF へ自動アップロードする場合（任意・ベースモデル重みは一切含まれません）:
# export HF_UPLOAD_REPO="kinoyu-ai/DPulse"

nohup bash runpod/train_27b_pro6000.sh > /workspace/dpulse_27b_master.log 2>&1 &
tail -f /workspace/dpulse_27b_master.log
```

### 所要時間・コスト目安（1x RTX PRO 6000 96GB）
| ステージ | 内容 | 目安時間 |
|---|---|---|
| Stage 1–2 | 4 ドメイン短文 6,000 件＋長文 1,600 件の純 On-Policy 生成（vLLM BF16） | 約 15〜25 分 |
| Stage 3 | D2T 語彙テーブル生成（49,152 / 32,768） | 約 30 秒 |
| Stage 4 | DPulse v4 学習（7,600 件 × 2 epoch, `max_len=2560`, BF16） | 約 1.5〜2.5 時間 |
| Stage 5 | GGUF (`Q4_0`/`Q8_0`) ＋ SafeTensors + JSON エクスポート | 約 1 分 |
| **合計** | **全自動ワンストップ** | **約 2〜3 時間** |

---

## 3. 出力ファイル一覧（`/workspace/dpulse_27b/exports/`）
- `dpulse_qwen38_27b_v4_d2t49k_q4_0.gguf`（`llama.cpp` 推奨・最速 `Q4_0`）
- `dpulse_qwen38_27b_v4_d2t32k_q4_0.gguf`（超低 VRAM `Q4_0`）
- `dpulse_qwen38_27b_v4_full_q4_0.gguf`（D2T なし・最小 VRAM `Q4_0`）
- `dpulse_qwen38_27b_v4_d2t49k_q8_0.gguf`（高精度 `Q8_0`）
- `safetensors_d2t49k_bf16/`（`dpulse_adapter.safetensors` + `dpulse_config.json` + `d2t.npy` — vLLM / SGLang / TensorRT-LLM / MLX 向け）
