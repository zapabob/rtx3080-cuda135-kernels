# Windows: PowerShell で GPU を選んで使う

`Start-GpuWorkstation.ps1` は、このリポジトリのビルド・カーネル検証と、手元にある CUDA 版 `llama-server` の起動をまとめる入口です。Windows PowerShell 5.1 / PowerShell 7 を対象にしています。実行を確認した範囲は末尾の「検証範囲」を参照してください。

**このランチャーが行うこと**は、GPU の識別、子プロセスへの GPU 割り当て、設定の保存、実行結果の記録です。既存の `llama-server`、Strata、LM Studio の内部カーネルを置き換える処理は含みません。カーネルスイートの検証と、LLM サーバーの起動は独立した機能です。

## 1. 最初の起動

このPCでStrataを使うときは、ゲーム中は `Start-Strata.ps1 Game`、VRChat終了後に2枚を使うときは `Start-Strata.ps1 Dual` を選びます。
どちらも同じSQ-10モデルを読み込み、`http://127.0.0.1:18086` でチャットを開けます。モードを切り替える前に、動作中のモードに `-Stop` を付けて終了してください。

```powershell
.\Start-Strata.ps1 Game
.\Start-Strata.ps1 Game -Stop
.\Start-Strata.ps1 Dual
.\Start-Strata.ps1 Dual -Stop
```

`Start-GpuWorkstation.cmd` のメニューでは、P でプロファイルを選び、7 でStrataを起動、8 で停止できます。
Strata用の Single と VRChat は登録済みの `workstation-vrchat`（RTX 3080）、Dual は `workstation-dual`（RTX 5060 TiとRTX 3080）を選びます。
起動時のWindowsメモリ回収にはStrataの標準の自動設定を使用します。

ZIP を使う場合は、まず「すべて展開」を行い、展開先の **`Start-GpuWorkstation.cmd` をダブルクリック**してください。同じフォルダーの PowerShell スクリプトを絶対パスで呼び出し、終了後も画面を残します。実行に失敗した場合は、その画面の `ERROR` 以降をコピーするか、スクリーンショットを共有してください。

PowerShell を直接使う場合は、`Start-GpuWorkstation.ps1` があるフォルダーで開きます。

```powershell
.\Start-GpuWorkstation.ps1
```

メニューから設定、環境診断、ビルド、検証、ベンチマーク、LLM 起動を選べます。スクリプトの実行ポリシーで起動できない場合は、確認したローカルスクリプトを専用プロセスで実行できます。ユーザー全体のポリシーは変更しません。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start-GpuWorkstation.ps1
```

管理者権限は不要です。電源制限、ドライバー、レジストリ、自動起動、VRChat クライアントには変更を加えません。

## 2. 設定と診断

```powershell
.\Start-GpuWorkstation.ps1 -Action Configure
.\Start-GpuWorkstation.ps1 -Action Doctor
```

設定は `gpu-workstation.local.json` に保存します。モデルや実行ファイルのパス、GPU の UUID は各 PC 固有なので、このファイルは Git の対象外です。再設定時に既存設定を確認してください。設定例は [`config/gpu-workstation.example.json`](../config/gpu-workstation.example.json) です。

設定する項目は次のとおりです。

| 項目 | 内容 |
|---|---|
| `Llama.ServerPath` | CUDA 対応の `llama-server.exe` の実際のパス |
| `Llama.ModelPath` | 普段使う GGUF のパス |
| `Llama.ContextSize` | 共通のコンテキスト長。初期値は 4,096 |
| `Profiles.*.ContextSize` | 必要なプロファイルだけ共通値を上書き。VRChat は初期値 2,048 |
| `Profiles.VRChat.ModelPath` | VRChat 併用時に AI 用 GPU に収まる GGUF のパス |
| `Profiles.*.Gpus` | そのプロファイルの AI 用 GPU |
| `Profiles.*.ReservedGpus` | AI に使用させない GPU |
| `Build.CudaRoot` | CUDA Toolkit の場所。空欄では自動検出 |
| `Build.Jobs` | 並列ビルド数。初期値は 4 |

相対パスは設定ファイルのあるディレクトリを基準にします。GPU は名前、`nvidia-smi` の番号、UUID で指定できます。名前が複数の GPU に一致した場合や、対象の GPU がない場合は起動を止めます。常用する設定には診断画面の UUID を保存するのがおすすめです。

設定欄のパスは、引用符なし・`'...'`・`"..."` のいずれでも受け付けます。外側の引用符はパスの一部として保存・解釈しません。既存設定に外側の引用符が残っている場合も、読み込み時に処理します。

`nvidia-smi` に表示される「CUDA Version」は、インストール済み Toolkit のバージョンと同じ意味ではありません。**ビルドに必要なのは対応する `nvcc`、Visual Studio の C++ x64 ツールセット、CMake、Ninja** です。既存の LLM 実行ファイルを起動するだけなら、このリポジトリのビルドは不要です。

## 3. GPU プロファイル

初期設定は次のとおりです。物理的な接続位置と VRAM 容量に合わせて変更できます。

| プロファイル | LLM に使う GPU | 予約する GPU | 用途 |
|---|---|---|---|
| `Single` | RTX 5060 Ti | なし | 普段のローカル LLM |
| `Dual` | RTX 5060 Ti と RTX 3080 | なし | 2 枚へレイヤーを分割する LLM |
| `VRChat` | RTX 3080 | RTX 5060 Ti | 5060 Ti で VRChat を使いながら別 GPU で LLM |

`VRChat` は **LLM 側の GPU 使用を制限するプロファイル**です。VRChat / SteamVR の描画 GPU を強制変更したり、実行中のモデルを別 GPU に移動したりする機能ではありません。描画用 GPU は Windows のアプリ別グラフィックス設定、ヘッドセットの接続先、実際の GPU 使用状況で確認してください。

設定を逆にすれば、3080 を描画に、5060 Ti を AI に割り当てることもできます。別プロセスで既に動いている LLM の GPU 使用は変更されません。切替前に自分でサーバーを終了してください。

## 4. カーネルスイートをビルドする

```powershell
.\Start-GpuWorkstation.ps1 -Action Build
```

ビルドの前にコマンドだけ確認できます。

```powershell
.\Start-GpuWorkstation.ps1 -Action Build -DryRun
```

従来のビルドスクリプトも使用できます。

```powershell
.\scripts\build-and-verify.ps1 -SkipRun -Jobs 4

# Toolkit の場所を明示する例
.\scripts\build-and-verify.ps1 -SkipRun -Jobs 4 `
  -CudaRoot 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5'

# RTX 3080 用のみを生成する場合
.\scripts\build-and-verify.ps1 -StrictSm86Only -SkipRun
```

2 枚を検証する場合は通常のビルドを使います。`StrictSm86Only` は T4 と Blackwell のビルド対象・PTX 監査対象も外します。コンパイル先のアーキテクチャ指定と、実行時の GPU 選択は別です。

コンパイル、PTX の必要命令の確認、検証プロセスのどれかが失敗した場合はエラーとして扱います。ビルド中の CUDA / Visual Studio 環境変更は、終了時に呼び出し元へ残さないよう復元します。

## 5. RTX 3080 を明示して検証する

```powershell
.\Start-GpuWorkstation.ps1 -Action Verify -Gpu 'RTX 3080' -DryRun
.\Start-GpuWorkstation.ps1 -Action Verify -Gpu 'RTX 3080'
.\Start-GpuWorkstation.ps1 -Action Benchmark -Gpu 'RTX 3080'

# 両方の GPU を順番に検証
.\Start-GpuWorkstation.ps1 -Action Verify -Profile Dual
```

`Verify` は小さい入力での正しさの確認、`Benchmark` は通常の計測です。出力に実際の GPU 名と選択された CUDA デバイス番号が表示されます。各 GPU を UUID で限定するため、子プロセス内での番号は `0` になります。`nvidia-smi` が表示する物理 GPU 番号とは一致しない場合があります。

実行ログは `logs/`、ベンチマーク JSON は `reports/` に保存します。JSON の `verify_only`、`device.index`、`device.name` を使って、小規模検証と本計測、3080 と 5060 Ti の結果を区別してください。検証失敗でも JSON が出力される場合があります。ファイルの存在だけで合格とは判断せず、終了結果と各 `passed` を確認します。

実行ファイルを直接使うこともできます。

```powershell
.\build-cuda135\rtx3080_kernel_suite.exe --help
.\build-cuda135\rtx3080_kernel_suite.exe --list-devices
.\build-cuda135\rtx3080_kernel_suite.exe --device 1 --verify-only
```

最後の `1` は `--list-devices` で確認した **CUDA の可視デバイス番号**へ置き換えてください。無効な番号や未知のオプションはエラーになります。

## 6. ローカル LLM を起動する

設定した単一 GPU で起動します。

```powershell
.\Start-GpuWorkstation.ps1 -Action Llm -Profile Single -DryRun
.\Start-GpuWorkstation.ps1 -Action Llm -Profile Single
```

今回だけモデルや GPU を変えることもできます。

```powershell
.\Start-GpuWorkstation.ps1 -Action Llm -Profile Single `
  -Gpu 'RTX 3080' -ModelPath 'H:\Models\small-model.gguf'
```

初期コンテキスト長は 4,096 です。モデルの重みだけでなく KV キャッシュと作業領域も VRAM を使います。まず小さい設定で起動を確認し、設定ファイルの `Llama.ContextSize` を調整してください。プロファイルごとに変えたい場合は、そのプロファイルに `ContextSize` を追加して共通値を上書きできます。65K や 131K の成立はモデルとランタイムごとの実測で判断します。

サーバーは初期設定で `127.0.0.1:8080` を使用します。起動後にサーバーの準備完了表示を確認し、対応するフロントエンドの API 接続先を `http://127.0.0.1:8080/v1` に設定できます。終了は起動した端末で `Ctrl+C` です。

### 2 枚に分割する

```powershell
.\Start-GpuWorkstation.ps1 -Action Llm -Profile Dual -DryRun
.\Start-GpuWorkstation.ps1 -Action Llm -Profile Dual
```

2 枚を同じ CUDA 子プロセスへ UUID の順番で公開し、`--device CUDA0,CUDA1 --split-mode layer` を指定します。初期設定では `--tensor-split` を渡さず、ランタイムに配分を任せます。固定比率を試す場合は `Profiles.Dual.TensorSplit` を `[16,10]` などに変更します。この値は **配分比率**であり、確保できる GiB の保証ではありません。実際の GPU 容量・空き容量・モデルに合わせて調整してください。

合計 VRAM が単一 GPU の共有メモリになるわけではありません。特に M.2 ライザー等の接続では、GPU 間転送の影響で単一 GPU より遅くなる場合もあります。同じモデル・コンテキスト長で、最初の応答時間と生成速度を比較してください。

### VRChat と併用する

```powershell
.\Start-GpuWorkstation.ps1 -Action Llm -Profile VRChat -DryRun
.\Start-GpuWorkstation.ps1 -Action Llm -Profile VRChat
```

初期設定では 3080 だけを AI プロセスに公開し、5060 Ti を予約します。VRChat 用のモデルを設定していない場合は、明示的な `-ModelPath` が必要です。16 GB 向けの普段のモデルをそのまま 3080 へ読み込むことを避けるためです。初期コンテキスト長は 2,048 にしています。

予約 GPU と AI 用 GPU が重なる設定はエラーになります。ランチャーは VRChat を終了せず、VRChat の改変や自動起動も行いません。LLM を起動する前後で VRChat のフレームタイムを比較してください。

## 7. トラブル時

| 表示・症状 | 確認すること |
|---|---|
| コマンドが見つからない／一瞬で閉じる | ZIP 全体を展開し、展開先の `Start-GpuWorkstation.cmd` から起動してエラーを確認 |
| `No interactive input is available` | 対話入力できる端末で起動。エディターの出力専用パネルではなく PowerShell / Windows Terminal を使用 |
| `nvidia-smi` が見つからない | NVIDIA ドライバーと PATH。Toolkit の有無とは別に確認 |
| GPU が見つからない | `nvidia-smi -L`。未認識のカードへソフトウェアだけで割り当てることはできません |
| GPU 名が複数一致する | 名前の代わりに完全な UUID を設定 |
| `nvcc` / CMake / Ninja / C++ ツールセット不足 | `Doctor` の結果を確認し、ビルドに必要なものを導入 |
| LLM 起動時の不明なオプション | 使用中の `llama-server.exe --help` と CUDA バックエンドを確認 |
| `CUDA0` が見つからない | CUDA 版サーバーか、起動ログで GPU が認識されているか確認 |
| OOM / VRAM 不足 | 対象 GPU、モデル、`ContextSize`、GPU レイヤー数、他プロセスの使用量を確認 |
| ポート競合 | 既存サーバーを自分で終了するか、`Llama.Port` を変更 |
| 起動コマンドを確認したい | `-DryRun`。モデルもベンチマークも開始しません |

`CUDA_VISIBLE_DEVICES` は子プロセスだけに設定します。端末全体の環境や、すでに起動している CUDA アプリは変更されません。

## 8. 検証範囲

GPU を持たない開発・CI 環境では、PowerShell の構文、GPU 選択ロジック、引数の受け渡し、dry run、子プロセス環境、失敗時の処理と C++ 引数解析を検証します。これらは CUDA カーネルが実機で正しいことや、3080 で速度が改善することの証明にはなりません。Windows / MSVC / CUDA と両 GPU による実行結果は、手元の `Verify` と `Benchmark` で記録してください。

## 参考

- [NVIDIA: CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)
- [llama.cpp: server arguments](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [llama.cpp: multiple GPUs](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md)
