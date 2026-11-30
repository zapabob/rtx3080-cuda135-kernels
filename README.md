# RTX 3080 (`sm_86`) × CUDA 13.5 Kernel Optimization & Blackwell NVFP4 / Tensor Core Compat Suite

![RTX 3080 x CUDA 13.5 Promo Banner](docs/rtx3080_cuda135_promo_nanobanana.jpg)

![RTX 3080 x CUDA 13.5 Benchmark Summary](docs/rtx3080_cuda135_twitter_card.png)

## Windows / PowerShell から使う

ZIP は「すべて展開」した後、`Start-GpuWorkstation.cmd` をダブルクリックするとメニューが開きます。終了後も画面を残すため、起動エラーを確認できます。

```powershell
# 設定・診断・ビルド・GPU 別検証・ローカル LLM 起動のメニュー
.\Start-GpuWorkstation.ps1

# 直接実行する場合
.\Start-GpuWorkstation.ps1 -Action Configure
.\Start-GpuWorkstation.ps1 -Action Doctor
.\Start-GpuWorkstation.ps1 -Action Build
.\Start-GpuWorkstation.ps1 -Action Verify -Gpu 'RTX 3080'
.\Start-GpuWorkstation.ps1 -Action Llm -Profile Single -DryRun
```

**[Windows 日常運用ガイド](docs/WINDOWS_DAILY_USE.md)** — PowerShell 5.1 / 7 用。GPU を UUID で選択し、`Single` / `Dual` / `VRChat` の設定で既存の CUDA 版 `llama-server` を起動できます。`-DryRun` で対象 GPU とコマンドを事前確認できます。ローカル設定・ログ・レポートは Git 対象外です。

このランチャーは LLM プロセスの GPU 割り当てと本スイートの検証を支援します。**既存 LLM の内部カーネル置換や VRChat の描画高速化は行いません。** カーネル統合と実機での速度・精度検証は別途必要です。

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
| `scripts/gpu_unlock_readiness.py` | RTX 3080 のPCI IDがgpu-unlock対応か判定し、Windowsのソフトウェア等価フルレート経路の倍率を実測 |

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

## 進化チューナー（マルチGPU並列・CUDA 13.5）

`scripts/evo_cuda_search.py` は可視GPUすべてに1プロセスずつ割り当て、`--only evo_swizzle` で対象カーネルだけを測定します。RTX 3080 (`sm_86`) と RTX 5060 Ti (`sm_120`) は別アーキテクチャなので、最適 genome はGPUごとに保存されます。

```powershell
# 全GPUを並列に使う（推奨）
uv run python .\scripts\evo_cuda_search.py --exe .\build-cuda135-multigpu\rtx3080_kernel_suite.exe

# 検索空間を全通り網羅し、中央値+MADで選択して証明書を残す
uv run python .\scripts\evo_cuda_search.py --mode exact --repeats 5 --workers 2

# カーネル側でリピートをまとめる場合（--mode exact は内部で自動使用）
.\build-cuda135-multigpu\rtx3080_kernel_suite.exe --evo-sweep --evo-repeat 5 --report sweep5.json

# 特定GPUだけ／旧方式の全ベンチマーク評価
uv run python .\scripts\evo_cuda_search.py --gpus 0 --workers 1
uv run python .\scripts\evo_cuda_search.py --only "" --workers 1
```

結果は `evo_search_summary.json` に `per_device_best`、各評価の wall time、`speedup_vs_sequential` として保存されます。`--mode exact` は `--evo-sweep` で4 genome を、さらに `--evo-repeat N` でその N 回分を1プロセスにまとめます。CUDA コンテキスト起動はGPU1台あたり探索1回＋勝者再検証1回のみで、`--repeats` を増やしても起動回数は増えません。入力生成・参照 GEMM・デバイスバッファもリピート間で共有し、各サンプルの計測と誤差判定は個別に行います。`exact_optimality_certificate.json` に全候補のサンプル・MAD・勝者の再検証結果を残します。RH真・P=NP真は設計上の作業仮定であり、証明を主張するものではありません（[ADR](./_docs/ADR-2026-11-30-exact-evolutionary-search.md) 参照）。

カーネルスイート側の CLI は `--device` / `--list-devices` / `--only` / `--evo-sweep` / `--evo-repeat N` / `--probe-only` に加え、旧デュアルGPU版との互換として `--device-pci ADDRESS` / `--list-kernels` / `--kernel NAME` も受け付けます。`--evo-repeat` は `--evo-sweep` または `--only/--kernel evo_swizzle` と併用し、1〜64 の範囲で指定します。`--kernel NAME` は内部で対応する `--only` トークンへ変換されます。

GPUドライバ設定のスナップショットと適用・復元は次のスクリプトで行います。変更前に `_docs/gpu-tuning-baseline.json` を必ず書き出し、`-Restore` で元に戻せます。

```powershell
# 通常適用（非管理者では電力上限変更は unsupported となる）
.\scripts\optimize-gpu-multigpu.ps1 -Apply -AllowActiveProcesses

# UAC昇格して RTX 3080 を 350W に設定（プロンプトを承認してください）
Start-Process powershell.exe -Verb RunAs -ArgumentList @(
  '-NoProfile','-ExecutionPolicy','Bypass',
  '-File',(Resolve-Path .\scripts\optimize-gpu-multigpu.ps1).Path,
  '-Apply','-AllowActiveProcesses','-TargetPowerWatts','350'
) -Wait

.\scripts\optimize-gpu-multigpu.ps1 -Restore
```

## A/B 性能測定（揺れと電力制限の検証）

`scripts/ab_performance_study.py` は、 genome 間の差が測定ノイズかどうかと、350W の効果が温度・負荷依存かどうかを統計的に判定します。nvidia-smi の温度・クロック・消費電力・使用率を同時サンプリングし、使用率が閾値を超えたサンプルは除外します。

```powershell
# genome の交互反復測定（外れ値・外負荷を除外、中央値と paired bootstrap/sign test）
uv run python .\scripts\ab_performance_study.py --study genome --repeats 16 --max-util 85

# 320W / 350W の ABBA 比較（UAC昇格が必要。終了時に初期電力へ戻す）
$repo = (Resolve-Path .).Path
$script = Join-Path $repo 'scripts\ab_performance_study.py'
$cmd = "Set-Location '$repo'; uv run python '$script' --study power --gpus 0 --levels 320,350 --blocks 8 --sweeps-per-block 2 --smi-map 1,0 --work-dir logs\ab_power"
Start-Process powershell.exe -Verb RunAs -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-Command',$cmd) -Wait -PassThru
```

レポートは `logs/ab_power/ab_power_report.json` 等に保存されます。外部負荷で汚染されたサンプルは事後的に除外して再解析できます。

```powershell
uv run python .\scripts\analyze_power_report.py logs\ab_power\ab_power_report.json --device 0 --min-ratio 0.8
```

## License
MIT License ([LICENSE](LICENSE))
