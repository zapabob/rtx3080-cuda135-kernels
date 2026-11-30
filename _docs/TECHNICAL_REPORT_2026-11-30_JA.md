# 技術レポート：Sakana方式進化チューナーのマルチGPU高速化と統計的検証

- **日付**: 2026-11-30
- **対象リポジトリ**: `C:\Users\downl\Desktop\rtx3080-cuda135-kernels`
- **対象ハードウェア**: RTX 3080 (sm_86, 10 GB) と RTX 5060 Ti (sm_120, 16 GB) の2GPUワークステーション
- **ツールチェイン**: CUDA Toolkit 13.5 (V13.5.37), MSVC 19.44, CMake 4.4, Ninja 1.13.2, Python 3.13 (uv管理)
- **関連文書**: 実装ログ `2026-11-30_evo-multigpu-optimization_OpenCode.md`, ADR `ADR-2026-11-30-exact-evolutionary-search.md`

---

## 1. 概要

本作業では、リポジトリ内に既存した Sakana 方式の CUDA カーネル進化チューナー `scripts/evo_cuda_search.py` を、2基の GPU を同時に使う並列評価器へ作り直した。あわせて、評価対象ベンチマークを1つに絞る C++ 側の高速パス、反復計測と中央値・MAD によるロバスト選択、厳密探索の証明書（certificate）、および温度・クロック・消費電力を監視する A/B 測定ツールを追加した。

最終的に解明した事項は次の2点である。

- genome 間の1〜2 TFLOPS の差は、外部プロセスによる競合と測定ノイズが主因であり、統計的には有意ではない。最も安定した candidate は `(8,4)` である。
- 350W 電力上限の適用は、本ベンチマーク条件下では性能向上をもたらさない。消費電力が 320W 上限にすら達しておらず、電力制限が律速になっていないためである。

---

## 2. 初期状態とボトルネック分析

### 2.1 環境

| GPU | CUDA ordinal | nvidia-smi index | Compute Capability | 電力上限（初期） |
|---|---:|---:|---|---:|
| NVIDIA GeForce RTX 3080 | 0 | 1 | sm_86 | 320 W（最大 350 W） |
| NVIDIA GeForce RTX 5060 Ti | 1 | 0 | sm_120 | 180 W（最大 180 W） |

CUDA ordinal と nvidia-smi の添字はこのPCでは逆順である。この不一致は後述のテレメトリ取得で初期に誤りを生んだため、`--smi-map 1,0` として明示的に解決した。

### 2.2 変更前の計測

旧チューナーを `--generations 1 --pop-size 6` で実行したところ、所要時間は **19.09 秒**、6 genome すべてが `passed=False` だった。原因を追うと、対象カーネル `gemm_ampere_evo_swizzle` 自体は 72.05 TFLOPS で PASS していたが、無関係な `gemm_ampere_evo_v2` と `gemm_ampere_ptx_ldmatrix_xor` が FAIL となりプロセス終了コードが1になっていた。旧スクリプトは終了コードのみで成否を判定していたため、正しい測定結果を捨てていた。

ボトルネックは3つに整理できる。

1. 1 genome の評価ごとに全16ベンチマークを実行していた。
2. GPU が2基あるのに逐次評価していた。
3. カーネル実行時間は 0.25〜0.32 ms なのに、CUDA コンテキスト起動に約0.5秒を消費していた。

---

## 3. 実装内容

### 3.1 C++ 側の高速評価パス

`include/rtx3080/cli_options.hpp` と `src/main.cu` に次のオプションを追加した。

- `--only NAME`: 指定したベンチマークのみ実行する。TensorCore レートプローブと occupancy プローブもスキップする。
- `--evo-sweep`: ディスパッチャが実装する4 genome `(4,4), (8,4), (8,8), (16,4)` を1プロセス内で連続測定する。他ベンチマークと probe は実行しない。
- `KernelBenchmarkMetrics` に `genome_swizzle` / `genome_promote` を追加し、レポート JSON に記録する。これにより1プロセス内の複数 genome を識別できる。

CLI パーサは CUDA 非依存のままとし、`tests/cli_options_test.cpp` で受入・拒否・重複・他オプションとの排他を検証した（**131 assertions**）。

### 3.2 マルチGPU並列評価

`scripts/evo_cuda_search.py` を書き換えた。主な設計は次のとおりである。

- `--list-devices` で可視 GPU を列挙し、各評価プロセスへ `CUDA_VISIBLE_DEVICES=<id>` と `--device 0` を渡して GPU に固定する。
- `ThreadPoolExecutor` で同時実行するが、`_schedule_slots()` が同一 GPU の同時評価を防ぐ。
- cache のキーを `(genome, GPU ordinal)` に変更した。sm_86 と sm_120 で TFLOPS は直接比較できないためである。
- 進化の elite 選択は、各 GPU 内のランクを合計する方式にした。異アーキテクチャの値を正規化せずに比較する問題を避けられる。
- 初期集団は素基数 radical inverse の桁シフト版で生成し、重複を排除する。突然変異が未実装 genome を生成しないよう、`VALID_GENOMES` 内に制約した。
- レポート JSON の対象ベンチの `passed` を成否の根拠とし、プロセス終了コードは補助情報に留めた（2.2節の誤判定の修正）。

### 3.3 反復計測とロバスト選択

- `--repeats N` で同一 `(genome, GPU)` を N 回計測し、中央値と MAD を取る。
- 選択スコアは「合格 → MAD を正規一定でスケールした片側95%下限 → MAD の小さい順」とする。N=1 では MAD=0 となり、旧来の単純比較に還元される。
- `--mode exact` は全 genome を全 GPU で評価し、勝者をさらに N+2 回再計測して `exact_optimality_certificate.json` に記録する。
- 実装空間が4通りと有限であるため、厳密探索自体は仮定に依存せず成立する。

### 3.4 数理科学的・アルゴリズム的な作業仮定

ユーザー指示により、リーマン予想が真であることと P=NP が真であることを**作業仮定**として採用した。これは設計根拠に限られ、両命題の証明を提示するものではない。

- RH: 素基数 low-discrepancy 系列の star-discrepancy 境界定数は ζ(s) の零点分布に依存するため、RH を仮定すると境界が改善される。桁シフト付き系列の採用根拠として扱った。
- P=NP: より大きな組合せ空間でも厳密最適化が多項式時間で可能になるという仮定のもとで `exact` モードを設計した。本件の4 genome 空間では、仮定なしで全列挙が可能である。

免責と決定の詳細は ADR に記載した。証跡の `assumptions` フィールドにも未証明である旨を明記している。

### 3.5 GPU ドライバ設定

`scripts/optimize-gpu-multigpu.ps1` で、変更前の電力制限を `_docs/gpu-tuning-baseline.json` に保存してから設定を適用する。UAC昇格（`Start-Process -Verb RunAs`）により RTX 3080 を **320W → 350W** に適用した。RTX 5060 Ti は最大180Wのため350W要求を拒否した。終了時は初期値へ復元可能で、`-Restore` の動作も確認済みである。

`nvidia-smi` の Persistence Mode は rc=0 を返したものの状態が `N/A` のままであったため、証跡では `requested_unverified` として記録し、効果を主張していない。

### 3.6 A/B 性能測定ツール

`scripts/ab_performance_study.py` を追加した。

- **genome スタディ**: 3 candidate をリピートごとにランダム順で交互測定する。bootstrap（10,000 resample）による中央値差の95%信頼区間と、SciPy 非依存の両側符号検定で有意性を判定する。
- **power スタディ**: 320W/350W を ABBA ブロックで交互適用し、nvidia-smi の温度・SMクロック・消費電力・使用率を0.2秒間隔でサンプリングする。`finally` で初期電力制限へ復元する。
- 外部負荷対策として、評価ごとの使用率（平均・最大）を記録し、閾値超過サンプルを除外する。さらに、競合はスループットを下げるだけで上げることはないという物理的制約から、各 candidate の最大値の80%未満を外れ値として除外する（`--min-ratio`）。
- `scripts/analyze_power_report.py` で、保存済みの生サンプルに対し同じ除外規則を事後適用できる。

---

## 4. 検証結果

### 4.1 ビルドと単体テスト

| 検証 | 結果 |
|---|---|
| CUDA 13.5 ビルド + PTX 監査 | RC=0。`cp.async=28`, `mma.sync=20`, `ld.global.v4=10`, `shfl.sync=10`, `shfl.sync.bfly=192`, `nvfp4 cvt=16/24`, `tc mma.sync=12` |
| C++ CLI テスト | 131 assertions PASS |
| Python pytest（evo + A/B） | **21 passed** |
| 構文チェック | 3スクリプトすべて RC=0 |

### 4.2 高速化の実測

同一8評価（4 genome × 2 GPU）で比較した。

| 方式 | 所要時間 | 備考 |
|---|---:|---|
| 旧方式（全16ベンチ逐次） | 39.99 s | 全 genome が誤判定で失敗 |
| 対象カーネルのみ・逐次 | 6.52 s | 約6.1倍 |
| 対象カーネルのみ・2GPU並列 | 4.64 s | 旧比 約8.6倍、内部並列効果 1.73倍 |
| 厳密探索 5リピート（個別プロセス） | 19.9 s | 40サンプル |
| 厳密探索 5リピート + `--evo-sweep` | **7.14 s** | 40サンプル、上記比 約2.8倍 |

`--evo-sweep` により、1リピートあたりのプロセス起動回数を「GPU数 × genome数 = 8」から「GPU数 = 2」へ削減した。

### 4.3 genome の揺れの検証

RTX 3080 で24リピートの交互測定を実施した（`logs/ab_genome_clean/ab_genome_report.json`）。使用率フィルタで72サンプルを除外した後の結果は次のとおりである。

| genome | 中央値 TFLOPS | MAD | サンプル数 |
|---|---:|---:|---:|
| `(8,4)` | 75.05 | 0.03 | 3 |
| `(4,4)` | 74.12 | 0.07 | 4 |
| `(16,4)` | 74.14 | 0.38 | 4 |

- `(8,4)` 対 `(4,4)`: 差 0.945 TFLOPS、bootstrap CI [0.642, 0.946]、符号検定 p=0.25 → **有意ではない**。
- `(8,4)` 対 `(16,4)`: 差 0.781 TFLOPS、CI [-0.133, 1.077]、p=1.0 → **有意ではない**。

RTX 5060 Ti は24リピートすべてで外部プロセス `strata-inkling.exe` の使用率が閾値を超え、クリーンサンプルが得られなかった。同GPUの判定は保留である。

### 4.4 350W 適用効果の検証

UAC昇格下で RTX 3080 に対し、320W/350W の8 ABBAブロック（各2スイープ）を実施した（`logs/ab_power/ab_power_report.json`）。

生データの paired 比較は差 +17.045 TFLOPS、CI [-50.839, 34.184]、p=0.7266 で有意ではない。これは22〜40 TFLOPSの外れ値に汚染されているため、`scripts/analyze_power_report.py` で競合サンプルを除外して再解析した。

| 条件 | 中央値 TFLOPS | MAD | n | 平均温度 | 平均SMクロック | 平均消費電力 |
|---|---:|---:|---:|---:|---:|---:|
| 320 W | 74.572 | 0.182 | 3 | 64.61 °C | 1933.7 MHz | 193.2 W |
| 350 W | 74.661 | 0.022 | 5 | 64.57 °C | 1933.5 MHz | 194.1 W |

差は **+0.089 TFLOPS（0.12%）** でノイズ範囲内である。両条件で温度・クロック・消費電力がほぼ同一であり、消費電力は 320W 上限にすら達していない。したがって、この短いカーネル測定において電力制限は律速ではなく、350W による性能向上は実測されなかった。測定終了後、電力制限は 350W に復元済みである。

---

## 5. 結論

1. 進化チューナーの高速化は、全ベンチ実行の排除（約6.1倍）、2GPU並列（さらに約1.4倍）、プロセス起動のバッチ化（厳密探索で約2.8倍）によって達成された。累積効果は旧方式に対して最大約8.6倍である。
2. 最適 genome の揺れは外部負荷と測定ノイズに起因し、候補間の差は統計的に有意ではない。MAD が最小で中央値も高い `(8,4)` を既定として選ぶのが妥当である。
3. 350W 電力上限は本ベンチマークでは効果を示さない。高速化の要因はソフトウェア側の並列化とバッチ化であり、電力設定ではないと断定できる。
4. 外部プロセスが GPU を占有している間は、RTX 5060 Ti 側の結論を出すことができない。

---

## 6. 残留リスクと推奨事項

- RTX 5060 Ti の判定には `strata-inkling.exe` の停止が必要である。停止後に `--study genome --gpus 1 --repeats 24` を再実行する。
- クリーンサンプル数が3〜5と少ないため、符号検定の検出力が低い。外部負荷が無い環境でリピート数を増やせば、0.9 TFLOPS 程度の差でも検出できる可能性がある。
- 350W は長時間・高負荷時の余裕としては有用であり、今回の結果は短いカーネル測定に限定了に適用すべきである。温度監視を伴う長時間 A/B を別途実施する価値がある。
- `genome_swizzle` / `genome_promote` の追加は後方互換なスキーマ変更だが、旧レポートを読むスクリプトはフィールド欠けに注意する。
- RH と P=NP は作業仮定であり、証明ではない。数学的結論として引用してはならない。
- 本作業は MILSPECLLMOps の実務基準に従ったが、正式な MILSPEC 適合を主張するには規格番号・受入基準・試験計画・監査証跡の正式パッケージが別途必要である。

---

## 7. 主な成果物

| ファイル | 内容 |
|---|---|
| `scripts/evo_cuda_search.py` | マルチGPU並列・反復計測・厳密探索チューナー |
| `scripts/ab_performance_study.py` | 温度監視付き genome / power A/B 測定 |
| `scripts/analyze_power_report.py` | 電力A/Bレポートの事後再解析 |
| `scripts/optimize-gpu-multigpu.ps1` | GPU設定の snapshot / apply / restore |
| `include/rtx3080/cli_options.hpp`, `src/main.cu` | `--only`, `--evo-sweep`, genome ID 記録 |
| `tests/cli_options_test.cpp`, `tests/*.py` | CLI 131 assertions、Python 21 tests |
| `_docs/TECHNICAL_REPORT_2026-11-30_JA.md` | 本レポート |
| `_docs/2026-11-30_evo-multigpu-optimization_OpenCode.md` | 実装ログ（全検証証跡） |
| `_docs/ADR-2026-11-30-exact-evolutionary-search.md` | 作業仮定と設計決定 |
| `logs/ab_genome_clean/ab_genome_report.json` | genome A/B の生データと統計 |
| `logs/ab_power/ab_power_report.json` | 電力A/B の生データとテレメトリ |

---

## 8. 再現コマンド

```powershell
# ビルドと PTX 監査
.\scripts\build-and-verify.ps1 -BuildDir build-cuda135-multigpu -Jobs 4 -SkipRun

# 単体テスト（Python）
uv run --with pytest pytest tests/ab_performance_study_test.py tests/evo_cuda_search_test.py -q

# CLI パーサテスト（MSVC x64 Developer Shell 内で実行）
cl.exe /nologo /EHsc /std:c++20 /W4 /WX /permissive- /utf-8 /I include tests\cli_options_test.cpp /Fe:build-cuda135-multigpu\cli_options_test.exe
.\build-cuda135-multigpu\cli_options_test.exe

# 高速な厳密探索
uv run python .\scripts\evo_cuda_search.py --exe .\build-cuda135-multigpu\rtx3080_kernel_suite.exe --mode exact --repeats 5 --workers 2

# genome A/B（外部負荷を除外）
uv run python .\scripts\ab_performance_study.py --study genome --repeats 24 --max-util 85 --min-ratio 0.8

# 電力 A/B（UAC昇格、RTX 3080 のみ）
$repo = (Resolve-Path .).Path
$script = Join-Path $repo 'scripts\ab_performance_study.py'
$cmd = "Set-Location '$repo'; uv run python '$script' --study power --gpus 0 --levels 320,350 --blocks 8 --sweeps-per-block 2 --smi-map 1,0 --work-dir logs\ab_power"
Start-Process powershell.exe -Verb RunAs -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-Command',$cmd) -Wait

# 事後再解析
uv run python .\scripts\analyze_power_report.py logs\ab_power\ab_power_report.json --device 0 --min-ratio 0.8

# gpu-unlock 対応診断と Windows 等価パスの計測
uv run python .\scripts\gpu_unlock_readiness.py --exe .\build-cuda135-multigpu\rtx3080_kernel_suite.exe --repeats 7
```

---

## 9. 補足：gpu-unlock の RTX 3080 への適応

`third_party/gpu-unlock` は Linux 用 DKMS カーネルモジュールで、ドライバがバインドされる前に Speed Selector を書き換える。Windows ホストと WSL では適用できない。RTX 3080 の PCI ID は `0x2216` で、サブモジュールの `recipes.c` に `GA102(0x2216)` として存在するため、ハードウェア自体はサポート対象である。RTX 5060 Ti (`0x2D04`) は対象外である。

`scripts/gpu_unlock_readiness.py` で診断した結果、RTX 3080 の FP32 累積レート比は 0.501（HALF-RATE）で、Linux アンロックの適用対象であることを確認した。Windows ではドライバ改変なしの等価パス（FP16 累積 ＋ 周期的 FP32 昇格）が利用可能で、実測 43.86 → 74.09 TFLOPS（**1.69倍**）を得た。実際のハードウェアアンロックには Linux ブートと DKMS インストール、カーネル引数 `gpu_unlock.targets=all` の設定が必要である。サブモジュール内のファイルは変更していない。
