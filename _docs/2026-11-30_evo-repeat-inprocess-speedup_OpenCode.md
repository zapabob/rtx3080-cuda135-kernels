# Implementation Log: 進化チューナーのリピート計測を1 CUDAプロセスに集約（第2段階の高速化）

- **Date**: 2026-11-30
- **Author**: OpenCode (Hy4 flash Free)
- **Workspace**: `C:\Users\downl\Desktop\rtx3080-cuda135-kernels`
- **適用SOP**: `SOP-Common-MILSPECLLMOps-Engineering-Standard`, `SOP-Implementation-Start-Gate`, `SOP-Skill-Selection`, `SOP-Python`, `SOP-CPP`
- **適用Skill**: `milspec-codex-standard`, `deepresearch-defense-standard`（本次はWEB検索・一次資料確認不要のため深掘り調査は未実施）
- **追加確認**: `C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md`, `C:\Users\downl\AGENTS.md`, `C:\Users\downl\.config\opencode\opencode.json`

## 1. 要求 / 受入基準（実装前に固定）

| ID | 要求 | 受入基準 | 結果 |
|---|---|---|---|
| R1 | GPUが空いている状態で現方式のクリーンベースラインを取得する | 同一条件（exact, repeats=5, 2GPU）で wall time と全 genome サンプルを保存 | 完了（8.331 s） |
| R2 | `--repeats N` のリピートをプロセス起動なしで実行する | 新CLI `--evo-repeat N` が1プロセスで N サンプルを出力、起動回数が N に比例しない | 完了 |
| R3 | 勝者再検証もプロセス起動を削減する | `N+2` サンプルを1プロセスに集約、certificate の `repeat_count` が N+2 | 完了（7） |
| R4 | サンプル数・統計手法を変えない | 旧/新で `raw_sample_count=40`、同一の中央値+MAD+片側95%下限 | 完了 |
| R5 | 回帰防止 | C++ CLI テスト、pytest、CUDAビルド+PTX監査、実GPU比較 | 完了 |
| R6 | 実測で高速化する | 同一作業量で wall time が短縮 | 完了（8.331 s → 5.281 s, 1.577x） |

## 2. 背景・要求

ユーザーから「GPU空いたのでさらに進化的最適化高速化」の指示を受けた。前回ログでは2つの未解決項目が残っていた。(1) exact モードではリピートごとに CUDA プロセスを起動しており、起動オーバーヘッド（約0.5 s/回）が残っていた。(2) RTX 5060 Ti は外部プロセス `strata-inkling.exe` の負荷で genome 差を検証できなかった。今回、`nvidia-smi` で両GPUの使用率が 5% / 0% であることを確認してから作業を開始した。

## 3. 前提・判断

- RH真・P=NP真はユーザー指示による**作業仮定**であり、証明を主張しない（ADR-2026-11-30 を踏襲）。
- 高速化の対象は「プロセス起動回数」のみとし、測定値そのもの・選択アルゴリズム・受入閾値は変更しない。これにより旧結果との比較が可能になる。
- 1リピート内で入力生成・デバイス確保・cuBLAS 参照計算・イベント計測を毎回行うため、サンプルは従来の別プロセス実行と同種とみなす。バッファ再利用による高速化は今回の範囲外（残留リスク欄に記載）。
- `--evo-repeat` は誤用を防ぐため `--evo-sweep` または `--only/--kernel evo_swizzle` と併用必須とし、上限を64に固定した。

## 4. 変更対象ファイル

- `include/rtx3080/cli_options.hpp` — `CliOptions::evo_repeat`, `--evo-repeat` 解析, 値域・併用制約, usage
- `src/main.cu` — sweep / 単一 genome 経路で `options.evo_repeat` 回ループし、レポートに每サンプルを出力
- `scripts/evo_cuda_search.py` — `evaluate_genome_repeated()`, `evaluate_sweep_repeated()`, `evaluate_sweep()` の互換ラッパー, exact モードのプロセス集約, 再検証の1プロセス化, 可観測性ログ
- `tests/cli_options_test.cpp` — `--evo-repeat` の受入・拒否・重複・排他テスト追加
- `tests/evo_cuda_search_test.py` — マルチサンプル sweep / 単一 genome リピート / certificate のテスト更新・追加
- `README.md`, `_docs/ADR-2026-11-30-exact-evolutionary-search.md` — 新オプションと設計判断の追記
- `logs/evo_exact_clean_baseline/`, `logs/evo_exact_inproc/` — 旧/新の実測証跡

## 5. 実装詳細

1. C++ 側: `--evo-sweep` の genome ループを `for (rep < evo_repeat)` で包み、4×N件の `KernelBenchmarkMetrics` を1レポートに格納。各エントリは既存の `genome_swizzle` / `genome_promote` で識別できる。`--only evo_swizzle` 経路も同様に N件を出力する。
2. Python 側: `evaluate_sweep_repeated()` が `--evo-repeat N` を付けて1プロセスを起動し、レポートを genome ごとに `list[EvalResult]` へグループ化。`evaluate_sweep()` は従来の1サンプル API をラッパーとして維持したため、A/B ツール側の変更は不要。
3. exact モード: 旧実装は `for repeat in range(repeats)` で「リピート × GPU数」プロセスを起動していたが、新実装は「GPU数」プロセスのみ。`wall_ms` はサンプル数で割って sequential 見積もりを維持した。
4. 再検証: 旧実装は `evaluate_batch()` で `N+2` 回の個別プロセスを起動していたが、新実装は `evaluate_genome_repeated(repeats=N+2)` の1プロセスに置き換えた。

## 6. 実行コマンド

```powershell
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv
uv run python .\scripts\evo_cuda_search.py --exe .\build-cuda135-multigpu\rtx3080_kernel_suite.exe --work-dir logs\evo_exact_clean_baseline --mode exact --repeats 5 --workers 2
cl.exe /nologo /EHsc /std:c++20 /W4 /WX /permissive- /utf-8 /I include tests\cli_options_test.cpp /Fe:build-cuda135-multigpu\cli_options_test.exe   # vcvars64 環境経由
uv run --with pytest pytest tests/evo_cuda_search_test.py tests/ab_performance_study_test.py tests/gpu_unlock_readiness_test.py -q
uv run python -m py_compile scripts/evo_cuda_search.py tests/evo_cuda_search_test.py
.\scripts\build-and-verify.ps1 -BuildDir build-cuda135-multigpu -Jobs 4 -SkipRun
uv run python .\scripts\evo_cuda_search.py --exe .\build-cuda135-multigpu\rtx3080_kernel_suite.exe --work-dir logs\evo_exact_inproc --mode exact --repeats 5 --workers 2
git diff --check
```

## 7. テスト・検証結果

| 検証 | 結果 |
|---|---|
| 旧方式クリーンベースライン | **8.331 s wall / 14.712 s sequential / 1.766x**、40サンプル、両GPU `confirmed=True` |
| C++ CLI テスト | **174 assertions PASS / RC=0**（`--evo-repeat` の受入・値域・排他・重複を追加） |
| pytest（evo + AB + readiness） | **26 passed in 0.35s / RC=0** |
| `py_compile` | RC=0 |
| CUDA 13.5 ビルド + PTX 監査 | **RC=0**。`cp.async=28`, `mma.sync=20`, `ld.global.v4=10`, `shfl.sync=10`, `bfly=192`, `nvfp4 cvt=16/24`, `tc mma.sync=12` すべて through |
| 新方式 exact 実走 | **5.281 s wall / 9.475 s sequential / 1.794x**、40サンプル → ベースライン比 **1.577x 高速化** |
| レポート内容 | `evo_sweep_repeat_d0.json` / `d1.json` がそれぞれ **20ベンチエントリ**（4 genome × 5リピート） |
| certificate | 両GPUとも全 genome が `samples=5`、勝者再検証 `repeat_count=7`、`confirmed=True` |
| 最適 genome（RTX 3080） | `(4,4)` 67.75 TFLOPS（旧: `(4,4)` 67.61）— 選択結果は一致 |
| 最適 genome（RTX 5060 Ti） | `(8,8)` 56.06 TFLOPS（旧: `(8,8)` 55.54）— 選択結果は一致、クリーン環境で初めて検証 |

## 8. 第2段階：ベンチマークセットアップの共有化

### 8.1 動機と計測

`--evo-sweep --evo-repeat 1` は 1.307 s、`--evo-repeat 10` は 6.496 s で、追加1スイープ（4 genome）あたり約 576.6 ms（1サンプル約144 ms）を要した。カーネル本体は約0.25 ms なので、入力生成・cuBLAS 参照計算・デバイス確保とコピーが支配的だった。

### 8.2 変更

- `src/main.cu` に `run_evo_swizzle_batch_benchmark()` を追加。入力 A/B、参照 C、デバイスバッファ、cuBLAS ハンドルを1回だけ用意し、各 genome/リピートではカーネル計測、`d_c` の読み戻し、誤差判定のみを実行する。
- カーネルは `wmma::store_matrix_sync` で C の全要素を上書きするため、バッファ再利用で出力は汚れない（`src/gemm_ampere_evo_swizzle.cu` の store 箇所を確認）。各サンプルの `passed` 判定は従前どおり個別実施。
- `run_evo_swizzle_gemm_benchmark()` は呼び出し先がなくなったため削除（nvcc warning #177-D を解消）。

### 8.3 検証結果

| 検証 | 結果 |
|---|---|
| CUDA 13.5 ビルド + PTX 監査 | **RC=0**、未使用関数警告なし（cuda_fp4.hpp の既存警告のみ） |
| RTX 3080 単独・共有版（repeats=5） | **1.059 s wall / 1.056 s sequential**（20サンプル＋再検証7サンプル） |
| 旧リピート版・同一GPUの20サンプル sequential | **4.197 s** → 共有版は **約3.97x** 高速 |
| 数値結果 | 合格 genome の `max_abs_error=0.0144`（旧と同一）、`(8,8)` は `0.0225` で `passed=False`（旧と同一） |
| レポート | `evo_sweep_repeat_d0.json` が20エントリ、再検証レポートが7エントリ |
| certificate | `confirmed=True`、全基因组 `samples=5` |

### 8.4 汚染の検出と無効化

2GPU同時の共有版実行は **19.6 s wall** となり、RTX 5060 Ti が 0.3〜0.8 TFLOPS に低下した。これはコードの退行ではなく、`nvidia-smi` で `inkling2-engine.exe` (PID 33372) が nvidia-smi index 0 の RTX 5060 Ti に **15 GB** を確保していたためである。したがって 2GPU 同時の19.6 s および 5060 Ti の結果は**測定無効**として扱い、 RTX 3080 単独のクリーン計測を正式結果とした。RTX 3080 でも実行中にクロックが上がり 67→76 TFLOPS に変動したが、セットアップ支配の wall time 比較への影響は小さい。

## 9. スキップした検証と理由

- `--SkipRun` なしの全ベンチ検証: 既知の `gemm_ampere_evo_v2` / `gemm_ampere_ptx_ldmatrix_xor` の FAIL が rc を汚すため、対象ベンチの実GPU計測と PTX 監査で代替した。今回の変更は両ベンチに触れていない。
- WEB/Deep Research: ローカル実装と `nvidia-smi` の一次情報のみで完結したため未実施。
- RTX 5060 Ti の 2GPU 同時再計測: 外部プロセスが継続中のため実施せず、汚染データを破棄した。

## 10. 残留リスク

- RTX 5060 Ti は外部負荷が戻ったため、共有版の効果・最適 genome を今回のセッションでは確定できていない。GPUが空いた時点で `--gpus 1` による再計測が必要。
- 共有化後も `d_c` のホスト読み戻しと4M要素の比較がサンプルごとに残る（約50 ms/サンプル）。さらに削るには検証頻度を下げる必要があり、正確性とのトレードオフになるため本次は行わない。
- クロック状態で TFLOPS が 67〜78 の範囲で変動するため、genome の順位は単発値ではなく中央値と MAD で判断する。
- 350W 適用は前回の A/B で有意な効果が出ていないため、本次では driver 設定を変更していない。
- 正式な MILSPEC 適合は、規格番号・受入基準・試験計画・監査証跡の正式パッケージを揃えていないため主張しない。

## 11. 次の推奨アクション

1. RTX 5060 Ti の外部負荷が消えたら `--gpus 1 --mode exact --repeats 5` を再実行し、共有版の効果と最適 genome を確定する。
2. 2GPU 同時実行の前に `nvidia-smi --query-compute-apps` で外部プロセスの有無を確認し、汚染サンプルは破棄する（今回の19.6 s が該当）。
3. `build-cuda135` も再ビルドして `--evo-repeat` 対応済み（下記13参照）。チューナーの既定は引き続き `build-cuda135-multigpu`。

## 12. 自己レビュー（agent-self-review-evolution）

- **発火契機**: `ticket_completed`（ユーザー依頼単位の完了）。
- **証跡**: CLI 174 assertions、pytest 26 passed、ビルド+PTX監査 RC=0、実GPU 4.197 s → 1.056 s、汚染データの検出と破棄。
- **判断**: `review-only`。今回検出した問題はコード欠陥ではなく外部負荷による計測汚染で、既存の A/B ツールの除外機能で扱える。ガバナンスファイル（AGENTS.md / SOP / Skill）の変更を裏付ける反復証拠はないため更新しない。
- **推奨（却下した更新）**: 「計測前に `nvidia-smi --query-compute-apps` を確認する」という QA 項目を共通 SOP に追加する案は、単一回の環境事象に基づく broad update となるため今回は見送り、上記「次の推奨アクション」に限定した。
- **残留リスク**: 外部負荷の再発は検知できるが自動除外は `--max-util` 付き A/B スタディを使う場合のみ有効で、単発の exact 実行では手動確認が必要。

## 13. 導入（ユーザー明示承認: コミット＋プッシュ／旧ビルド再構築）

- **要求**: ユーザーから「この結果をこのPCに導入したい」を受け、選択肢の確認の上で「コミット＋プッシュ」「古い build-cuda135 も再ビルド」を実施。
- **セキュリティ確認**: `SOP-Security.md` を適用。Asset = リポジトリと `origin/main`、Trust boundary = ローカル作業ツリー→GitHub remote、外部入力なし。差分に秘密情報・トークン・認証情報がないことを `git diff` で確認（検出はテスト文言 `benchmark token` のみ）。Git 認証情報は出力・ログに含めていない。
- **旧ビルド更新**: `.\scripts\build-and-verify.ps1 -BuildDir build-cuda135 -Jobs 4 -SkipRun` → **RC=0**、19/19 ステップ完了、PTX監査10項目すべて through。`build-cuda135/rtx3080_kernel_suite.exe` が `--evo-repeat` 対応バイナリに更新された（ビルドディレクトリは `.gitignore` 対象）。
- **Git反映**: `git add` → `git commit -m "feat(tuner): batch repeated evo measurements into one CUDA process"` → **commit `4333165`**（8 files changed）→ `git push origin main` → **`d2f7b45..4333165  main -> main`** 成功。`git status --short --branch` は `## main...origin/main`（差分なし）。
- **検証**: `git diff --check` 警告なし。プッシュ後のリモート同期を確認。
- **残留リスク**: RTX 5060 Ti の共有版効果は外部負荷のため未検証のままリモートに反映された。ドキュメント追記（本セクション）は別コミットで同期する。
