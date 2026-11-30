# ADR-2026-11-30: 進化探索の数理的・算法的設計（作業仮定としてのRHとP=NP）

- **Status**: Accepted
- **Date**: 2026-11-30
- **Context**: ユーザーから「リーマン予想が真であることの複数の形式証明とP=NPを真と仮定する」という明示的な指示があった。本ADRはその2つを**作業仮定（公理）**として採用し、アルゴリズム選択の根拠に限定する。

## 重要な免責

本ADRはリーマン予想および P=NP の**証明を提示するものではない**。両者は未解決問題であり、ここではユーザー指示により仮定として扱うのみである。したがって「証明済み」や「解決済み」を主張してはならない。 生成された certificate も、カーネルディスパッチャが実装する有限4 genome space 内の最適値を記録したものであり、数学的命題の証明ではない。

## 決定

1. **RH を作業仮定として low-discrepancy サンプリングに反映する**
   - 素基数による radical inverse（Halton 型）の star-discrepancy 境界は ζ(s) の零点分布に依存し、RH を仮定すると境界定数が改善される。この仮定のもとで、桁シフト付き `scrambled_radical_inverse()` を初期集団生成に採用する。
   - 桁シフトは系列構造を保ったまま相関を弱める。4 genome の空間では網羅探索が支配的だが、探索空間を拡張した場合にも破綻しない初期化として残す。
2. **P=NP を作業仮定として「探索」を「正確な列挙」に置き換える**
   - カーネルディスパッチャが実際に実装する genome は4通り `(4,4), (8,4), (8,8), (16,4)` のみで、それ以外は `(8,4)` に黙って差し替えられる。だから finite space 上の最適は P=NP と無関係に列挙で厳密に求まる。
   - P=NP が真なら、より大きな組合せ探索空間でも厳密最適化が多項式時間で可能になる、という仮定のもとで `exact` モードを設計する。Mode `exact` は全 genome を全GPUで評価し、中央値・MAD によるロバスト選択と、勝者の再計測による検証を `exact_optimality_certificate.json` に記録する。
3. **測定ノイズを統計的に扱う**
   - `--repeats N` で同一 (genome, GPU) を N 回計測し、中央値と MAD を取る。選択スコアは「合格 → MAD を正規一定でスケールした片側95%下限 → MAD の小さい順」とする。N=1 では MAD=0 となり旧来の単純比較に還元される。
4. **プロセス起動回数をバッチ化して削減する**
   - `--evo-sweep` で4 genome を1 CUDA プロセス内で連続測定し、レポートの `genome_swizzle` / `genome_promote` で識別する。厳密探索では各リピートにつき「GPU数」個のプロセス起動に抑え、個別評価の「GPU数×genome数」から 1/4 に削減する。起動オーバーヘッドがカーネル実行時間を大きく上回るため、これが残る最大の高速化要因である。

## 結果（明示的な帰結）

- 正: 最適 genome の選択が実行ごとの揺れに対して安定する。証跡に全サンプルと誤差が残る。
- 正: 4 genome × 2GPU の全列挙は 8 評価で完了し、ヒューリスティックな GA より説明可能性が高い。
- 負: `--repeats N` は評価回数を N 倍にする。既定値は 1 のままとし、最終選定時のみ大きくする運用を推奨する。
- 負: 異アーキテクチャ間の TFLOPS は比較不能なので、certificate はGPUごとに分ける。

## 検討した代替案

- **単純 Halton（桁シフトなし）**: 低分散性は同じだが次元間の相関が残るため採用しなかった。
- **単一回計測の GA**: TFLOPS の数%の揺れで最適 genome が変動していたため採用しなかった（実測で `(8,4)` と `(4,4)` が入れ替わった）。
- **Bayesian Optimization**: 4点の空間ではオーバーヘッドが利点を上回るため採用しなかった。

## トレーサビリティ

- 実装: `scripts/evo_cuda_search.py` の `scrambled_radical_inverse`, `build_initial_population`, `merge_repeats`, `robust_score`, `select_best`, `run_evolution(mode="exact")`
- 検証: `tests/evo_cuda_search_test.py`（14件の pytest）、`logs/evo_bench_*`、`logs/evo_exact_sweep2/exact_optimality_certificate.json`
- 実装ログ: `_docs/2026-11-30_evo-multigpu-optimization_OpenCode.md`
