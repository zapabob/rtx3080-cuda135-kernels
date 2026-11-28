# RTX 3080 (`sm_86`) × CUDA 13.5 Kernel Optimization & Blackwell NVFP4 / Tensor Core Compat Suite

![RTX 3080 x CUDA 13.5 Promo Banner](docs/rtx3080_cuda135_promo_nanobanana.jpg)

![RTX 3080 x CUDA 13.5 Benchmark Summary](docs/rtx3080_cuda135_twitter_card.png)

NVIDIA **GeForce RTX 3080 (`sm_86`)** を **CUDA Toolkit 13.5** でカーネル最適化レベルまで引き上げ、さらに **Blackwell (`sm_120a`) NVFP4 / 5th-Gen Tensor Core** および **サーバー向け Tesla T4 (`sm_75`) / Tesla V100 (`sm_70`, CUDA 12.8)** との互換性まで統合した C++20 / CUDA 20 カーネルスイートです。

## マルチ GPU・サーバー機サポートマトリクス

| GPU / アーキテクチャ | Compute Capability | CUDA 13.5 対応 | Tensor Core / NVFP4 実行パス | 備考 |
|---|---:|:---:|---|---|
| **RTX 5060 Ti / 50-series** (Blackwell) | `sm_120a` | **完全対応** | 5th-Gen TC + **ネイティブ HW `cvt.rn.f16x2.e2m1x2`** | デフォルト fatbin 収録 (`36.64 TFLOPS` 実測) |
| **RTX 3080 / 3080 Ti** (Ampere GA102) | `sm_86` | **完全対応** | 3rd-Gen TC + **3段 `cp.async`** + オンザフライ NVFP4/INT4 展開 | デフォルト fatbin 収録 (`0 spills` 監査済) |
| **Tesla T4** (Turing サーバー機) | `sm_75` | **完全対応** | 2nd-Gen TC + 同期 128-bit コピー + オンザフライ NVFP4/INT4 展開 | CUDA 13.5 最小サポート世代・デフォルト収録 |
| **Tesla V100** (Volta サーバー機) | `sm_70` | **CUDA 13 で廃止** | 1st-Gen TC + オンザフライ NVFP4/INT4 展開 (**CUDA 12.8 レガシービルド**) | `-DRTX3080_ENABLE_VOLTA_V100=ON` + CUDA 12.8 で対応 |

> **なぜ V100 (`sm_70`) だけ CUDA 12.8 が必要なのか**: NVIDIA CUDA 13.0 以降、`nvcc` は Volta (`sm_70`) 以前のサポートを削除し、`compute_75` (Turing T4) が最小ターゲットになりました。本リポジトリは `CMakeLists.txt` の `-DRTX3080_ENABLE_VOLTA_V100=ON` により、CUDA 12.8 ツールチェインでの V100 ビルドもサポートしています。

## 収録カーネル一覧

| ファイル | 最適化ポイント |
|---|---|
| `src/gemm_ampere_wmma_async.cu` | Ampere 3rd-Gen Tensor Core (`wmma::mma_sync`) + 3段 `cp.async.cg.shared.global` パイプライン + バンクコンフリクト回避パディング |
| `src/w4a16_gemm_ampere.cu` | W4A16 グループ量子化 INT4 重み × FP16 Tensor Core GEMM（GDDR6X / T4 メモリ帯域を 1/4 圧縮） |
| `src/flash_attention2_ampere.cu` | Causal FlashAttention-2 タイルカーネル（O(N) メモリ、サブワープ 8 スレッド・レジスタ常駐 Q/O） |
| `src/memory_bound_ampere.cu` | 64 KB Shared Memory opt-in (`>48 KB`) + 128-bit `float4` コアレッシング + L2 Persisting (`cudaAccessPolicyWindow`) 融合 Softmax+RMSNorm |
| `src/warp_compute_cuda135.cu` | CUDA 13.5 `__sincos2pif` 組込み関数（CUDA 12.x は `sincospif` 自動フォールバック）+ ネイティブ Warp-Aggregated Atomics |
| `src/nvfp4_bridge_blackwell.cu` | Blackwell NVFP4 (`E2M1` + 16要素 FP8 `E4M3` ブロックスケール) 双方向変換 (`FP16 ↔ NVFP4`, SQNR `20.44 dB`, `397.2 GB/s`) |
| `src/tensorcore_compat_nvfp4.cu` | Ampere `sm_86` / Turing `sm_75` ↔ Blackwell `sm_120a` NVFP4 互換 Tensor Core GEMM（単一チェックポイント＆単一 API） |
| `src/tensorcore_rate_probe.cu` | FP16/BF16/TF32 (FP32累積) Tensor Core 飽和プローブ（`gpu-unlock` 適用前後の 0.5×→1.0× 解放状態を自動判定） |
| `third_party/gpu-unlock` | [`zapabob/gpu-unlock`](https://github.com/zapabob/gpu-unlock) サブモジュール（Linux 専用 DKMS / GPL-2.0-only。GeForce RTX 20/30/40 の FP32 累積 Tensor Core 2× 解放） |

詳細は [docs/GPU_UNLOCK_INTEGRATION.md](docs/GPU_UNLOCK_INTEGRATION.md) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

## ビルド・検証手順

```powershell
# 1. CUDA 13.5 並列ビルド (sm_75 + sm_86 + sm_120a) + PTX 監査 + 全8ベンチマーク検証
.\scripts\build-and-verify.ps1

# 2. RTX 3080 (sm_86) 専用ビルド
.\scripts\build-and-verify.ps1 -StrictSm86Only

# 3. Tesla V100 (sm_70) 向け CUDA 12.8 レガシービルド
cmake -S . -B build-v100 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin/nvcc.exe" `
  -DRTX3080_ENABLE_VOLTA_V100=ON
cmake --build build-v100 --parallel 12

# 4. 実測 JSON から Twitter (X) 向け 16:9 画像を再生成
uv run --with matplotlib .\scripts\generate_twitter_card.py
```

## License
MIT License ([LICENSE](LICENSE))
