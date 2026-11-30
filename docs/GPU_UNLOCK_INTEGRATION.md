# `gpu-unlock` × CUDA 13.5 Kernel Suite 統合ガイド (Linux)

本リポジトリは [`zapabob/gpu-unlock`](https://github.com/zapabob/gpu-unlock)（Linux 専用 DKMS カーネルモジュール、GPL-2.0-only）を `third_party/gpu-unlock` サブモジュールとして統合し、**RTX 3080 (`sm_86`) の FP16 / BF16 / TF32 (FP32 累積) Tensor Core をフルスピード (最大 2×) 化**した上で、本スイートの CUDA 13.5 カーネル群で実測・検証するワークフローを提供します。

## なぜ `gpu-unlock` と本スイートの組み合わせが強いのか

1. **ハードウェア側の解放 (`third_party/gpu-unlock`, Linux のみ)**
   - GeForce RTX 3080 はワークステーション版 (RTX A-series) と同一の GA102 シリコンでありながら、ストック状態では **FP16 / BF16 / TF32 (FP32 累積)** の Tensor Core が **半速 (0.5×)** に制限されています。
   - Linux 起動時（`nvidia` ドライバがバインドする前）に `gpu_unlock` が Speed Selector (`SS0` / `SS1`) を設定して FLR を行うことで、**ドライバ改変なし・VBIOS 書き換えなし**でフルレート（最大 2×）を解放します。
2. **ソフトウェア側の最適化 (`rtx3080-cuda135-kernels`)**
   - 本スイート内蔵の **`tensorcore_rate_probe`** が、同一 GPU 上で `FP16-acc` vs `FP16/BF16/TF32 (FP32-acc)` の実測 TFLOPS 比率を自動計測し、**`HALF-RATE`（制限あり）か `FULL-RATE`（解放済み）かを即座に判定**します。
   - `gemm_ampere_wmma_async`, `w4a16_gemm_ampere`, `nvfp4_tensorcore_compat_gemm` はいずれも **FP32 累積 `wmma::mma_sync`** を使用しているため、`gpu-unlock` 適用により **直接最大 2× の Tensor Core 演算天井** の恩恵を受けます。

## Linux での適用・Before/After 検証手順

```bash
# 1. サブモジュールを含めてクローン
git clone --recurse-submodules https://github.com/zapabob/rtx3080-cuda135-kernels.git
cd rtx3080-cuda135-kernels

# 2. Before 計測 (ストック状態での FP32-acc / FP16-acc 比率を記録)
./scripts/linux/setup-gpu-unlock-and-bench.sh --bench-only

# 3. third_party/gpu-unlock の手順に従って DKMS インストール & ブート引数設定
#    例: kernel cmdline に gpu_unlock.targets=all を追加して再起動
#    詳細: third_party/gpu-unlock/README.md

# 4. 再起動後、After 計測 (FULL-RATE FP32-ACC 判定 & 2x 向上を確認)
./scripts/linux/setup-gpu-unlock-and-bench.sh --bench-only
```

## Windows 環境での対応方針（ドライバ改変・UEFI 改変なしで 2× フルレートを引き出す）

`third_party/gpu-unlock` は Linux 専用カーネルモジュールのため Windows では動作しません。しかし Windows 標準ドライバ (WDDM)＋Secure Boot ON の環境でも、GeForce RTX 3080 の **FP16 累積 Tensor Core は制限なし (1.0× フルスピード = FP32 累積の 2×)** で動作します。

そこで本リポジトリでは、Windows でも合法的かつ安全に 2× スループットを引き出す専用カーネル **`src/gemm_ampere_fp16acc_promoted.cu`** を実装しています：

1. **内側 K ループ**: フルスピード (2×) の **`FP16 累積 Tensor Core`** (`wmma::accumulator<..., __half>`) で高速実行
2. **K-Chunk FP32 昇格 (Promotion)**: 128 要素 (4 K-タイル) ごとに FP16 部分和を **FP32 マスターアキュムレータへ昇格加算**し、FP16 アキュムレータをリセットすることでオーバーフローと精度ドリフトを防止
3. **結果**: ドライバ改変・VBIOS 変更・Secure Boot 無効化なしで、Windows 上の RTX 3080 でも FP32 累積制限をカーネル設計で回避可能

## Windows での適合性診断とソフトウェア等価パス

`scripts/gpu_unlock_readiness.py` で、対象 GPU が `gpu-unlock` のサポート対象かどうかを_PCI デバイス ID_から判定し、現在の Tensor Core FP32 累積レートと、Windows で利用できるソフトウェア等価パスの倍率を実測できます。

```powershell
uv run python .\scripts\gpu_unlock_readiness.py --exe .\build-cuda135-multigpu\rtx3080_kernel_suite.exe --repeats 7
```

RTX 3080 (`0x2216`) は `third_party/gpu-unlock/kernel/gpu_unlock/recipes.c` の `GA102(0x2216)` に一致し、ハードウェアはサポート対象です。ただしカーネルモジュールは Windows / WSL では適用できません。実際のハードウェアアンロックには Linux ブートが必要です。Windows では FP16 累積 ＋ 周期的な FP32 昇格を行う `gemm_ampere_evo_swizzle` により、実測で FP32 累積比 1.69 倍のスループットを得られます。

## 注意事項
- **`gpu-unlock` は Linux 専用**です（Windows では動作しません）。Windows 環境でも本スイートの `tensorcore_rate_probe` 自体は動作し、現在の制限状態を診断できます。
- **RTX 50xx (Blackwell)** は `gpu-unlock` の対象外です（RTX 20 / 30 / 40 世代が対象）。
- **ライセンス分離**: `third_party/gpu-unlock` は `GPL-2.0-only`、本リポジトリの CUDA 13.5 カーネル群は `MIT` です。詳細は [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) を参照してください。
