# PowerShell 版の使い方と変更内容

この ZIP は `zapabob/rtx3080-cuda135-kernels` の改修済みソースです。

- 元のコミット: `13c077106166a89f92adc3a19916a05bb6579c97`
- 改修コミット: ZIP に含まれる `VERSION.txt` を参照してください。
- ローカル作業ブランチ: `feat/powershell-gpu-workflows`
- GitHub への反映: 未実施。連携アプリのブランチ作成が HTTP 403 `Resource not accessible by integration` となりました。

## 最初に行うこと

1. ZIP を新しいフォルダーへ展開します。
2. 展開先の **`Start-GpuWorkstation.cmd` をダブルクリック**します。
3. 終了後も画面が残ります。エラーが出た場合はその全文かスクリーンショットを共有してください。

PowerShell から直接実行する場合は、`Start-GpuWorkstation.ps1` があるフォルダーで次のコマンドを使います。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start-GpuWorkstation.ps1
```

メニューの `1 Configure` で GPU、既存の CUDA 版 `llama-server.exe`、ローカル GGUF のパスを登録し、`2 Doctor` で確認してください。モデルや LLM 実行ファイルはこの ZIP に含まれません。初回設定後は `6 Local LLM` から起動できます。`P Profile` で Single / Dual / VRChat を選びます。

## 今回の起動修正

- 入力欄に `'...'` で囲んだパスを入れると、引用符が残ってファイルを見つけられない問題を修正しました。旧設定に残った外側の引用符も処理します。
- 標準入力が閉じた状態でメニューが無限に表示される問題を修正しました。入力できる端末での起動を案内して停止します。
- 必要ファイルの欠落やモジュール読み込みエラーも、PowerShell バージョンとエラー位置を表示するようにしました。
- Windows 用 `.cmd` 起動入口を追加しました。相対パスを入力する必要がなく、終了後も画面を残します。

これらは開発環境で再現した問題の修正です。ユーザー環境で起きたエラーの原因は、エラー表示を確認するまで未特定です。

既存の CUDA 版 llama-server を起動するだけなら、このリポジトリのカーネルスイートをビルドする必要はありません。カーネルスイートのビルドには CUDA Toolkit 13.5、Visual Studio の C++ x64 ツールセットと Windows SDK、CMake 3.28 以降、Ninja が必要です。

## コマンドで実行する

```powershell
.\Start-GpuWorkstation.ps1 -Action Configure
.\Start-GpuWorkstation.ps1 -Action Doctor
.\Start-GpuWorkstation.ps1 -Action Llm -Profile Single -DryRun
.\Start-GpuWorkstation.ps1 -Action Llm -Profile Single

# カーネル検証
.\Start-GpuWorkstation.ps1 -Action Build
.\Start-GpuWorkstation.ps1 -Action Verify -Gpu 'RTX 3080'

# VRChat 併用: 初期設定では 3080 が LLM、5060 Ti が予約 GPU
.\Start-GpuWorkstation.ps1 -Action Llm -Profile VRChat -DryRun
```

VRChat プロファイルには、その GPU に収まるモデルを別途指定します。描画 GPU は VRChat / SteamVR 側で確認してください。ランチャーは LLM プロセスの GPU 選択を行い、VRChat の描画先は変更しません。

この変更は、リポジトリの独自 CUDA カーネルを llama-server / LM Studio / VRChat に自動組み込みするものではありません。詳しい設定とトラブル対応は `docs/WINDOWS_DAILY_USE.md` にあります。

## 確認した範囲

- PowerShell 7.7（Linux）: 回帰テスト 117 assertions が成功。
- CPU の C++ 引数解析テスト: 100 assertions が成功。
- ビルド処理: 代替コマンドによる 20 ケースで、失敗検出、PTX 検査、環境と作業ディレクトリの復元などを確認。
- Windows PowerShell 5.1 / PowerShell 7 用 CI 定義を追加。ただし GitHub に反映できていないため、CI は未実行。
- cmd.exe / Windows 実機、実 GPU、実 CUDA / MSVC ビルド、実 llama-server とモデル、VRChat 併用は未検証。

## 既存の Git チェックアウトへ取り込む場合

別途配布した `powershell-gpu-workflows.patch` は上記の元コミットに対する変更です。作業中の変更がある場合は先に自分のブランチへ保存し、パッチとの競合を確認してください。強制上書きはしません。

リポジトリ内で、パッチの実際の保存先へ書き換えて実行します。

```powershell
$updatePatch = Join-Path $env:USERPROFILE 'Downloads\powershell-gpu-workflows.patch'
git apply --check $updatePatch
if ($LASTEXITCODE -ne 0) { throw 'Patch check failed; inspect the reported conflicts before applying.' }
git apply $updatePatch
if ($LASTEXITCODE -ne 0) { throw 'Patch application failed.' }
```

通常のカーネルビルドとこのランチャーには `third_party/gpu-unlock` サブモジュールは不要です。ZIP はその外部サブモジュールの内容を含みません。
