# Deep Research: サードパーティ Windows GPU-UNLOCK ポートの RTX 3080 への適用可能性

- **日付**: 2026-11-30
- **適用基準**: `deepresearch-defense-standard` → `milspec-codex-standard`
- **対象**: 上流 `Zagitta/gpu-unlock` README が言及する `impacifist/Windows-GPU-UNLOCK`
- **調査ソース**: 公式 GitHub リポジトリの README / docs / proven.json / issue、およびこのPCの読み取り専用インベントリ
- **実行した変更**: ソースの shallow clone と読み取り専用 `collect_compatibility.py` の実行のみ。EFI 書き込み、ブート設定変更、ドライバ置換は行っていない。

## 1. 結論（先に要約）

**このPCには適用できません。** 判断はユーザー側の環境変更・承認が必要なため、ここで停止します。

根拠は3つです。

1. この移植の LOCAL プロファイル生成が受け付ける PCI デバイス ID に `2216`（RTX 3080 10GB）が含まれていません。受け付けられるのは `2204`, `2203`, `2487`, `2504`, `2484`, `24c9`, `220a` のみで、オーバーライド手段はありません。
2. LOCAL 生成は「NVIDIA ディスプレイコントローラが1つだけ」を要求します。このPCは RTX 3080 と RTX 5060 Ti の2基が NVIDIA ディスプレイとして列挙され、条件を満たしません。
3. `2216` の成功報告は他人の1台のプライベートビルド（Maxsun B760M D4 / i5-12490F / subsystem `7377:2000` / driver 617.14）のみで、作者自身が「一般の3080サポートではない。チェックを外して通すな」と明言しています。このPCは subsystem `10b0:2216`、ASRock B550M WiFi BIOS P3.90、Ryzen 5 4500、driver 621.40 で一致しません。

## 2. ファクト（一次情報）

### 2.1 プロジェクトの性質

公式 README は、この移植を「Experimental UEFI GPU unlock and direct Windows handoff」と位置づけ、最新タグ v0.3.1 を**ソースのみのプレリリース**と明記しています。ファームウェア資産と私的でパーティション固有の EFI バイナリは同梱されません。成功報告は GPU 型番単位ではなく、マザーボード・BIOS・カード・ドライバ・表示経路を含む**個別マシン単位**です。

> 出典: https://github.com/impacifist/Windows-GPU-UNLOCK （README.md, 2026-11-30 時点）

### 2.2 固定プロファイル

公式 `docs/COMPATIBILITY.en.md` に記載された6プロファイルは次のとおりで、RTX 3080 10GB (`2216`) は含まれません。

| プロファイル | プラットフォーム / GPU |
|---|---|
| `b650m-3090fe` | ASUS TUF B650M-PLUS WIFI 3057 / Ryzen 7 7800X3D / RTX 3090 FE |
| `b660m-3070ti` | ASUS TUF B660M-E D4 4003 / i7-12700F / RTX 3070 Ti |
| `x870-3090ti` | Gigabyte X870 AORUS ELITE WIFI7 F13d / RTX 3090 Ti |
| `b660plus-3060` | ASUS PRIME B660-PLUS D4 3010 / RTX 3060 12GB |
| `h610m-3060` | Gigabyte H610M H FC / RTX 3060 12GB GA106 |
| `b660m-3090ti` | ASUS TUF B660M-E D4 4003 / RTX 3090 Ti |

> 出典: https://raw.githubusercontent.com/impacifist/Windows-GPU-UNLOCK/main/docs/COMPATIBILITY.en.md

`internal-boot/unlock/machine-profile.h` をローカルで確認しても、`GU_PROFILE_B650M_3090FE`, `B660M_3070TI`, `B660M_3090TI`, `X870_3090TI`, `B660PLUS_3060`, `LOCAL`, `H610M_3060` のみで、`2216` 用プロファイルは存在しません。

### 2.3 LOCAL 生成の受入条件

clone したコミット `88961cc79ff0baf907c8f5b00d42ab0064496f01` の `research/profile/proven.json` では、`probe_device_ids` が `220410de`, `220310de`, `248710de`, `250410de`, `248410de`, `24c910de`, `220a10de` です。`221610de` は含まれません。公式 `docs/NEW-MACHINE.en.md` は「Generator refuses anything outside proven.json. There is no override flag」と明記しています。

同ドキュメントはさらに、LOCAL 生成が「exactly one NVIDIA display controller」「at least two complete captures from separate full shutdowns, all agreeing」「GPU in its power-on state at every capture」「PROM.BIN matches the captured hash」を要求します。複数 NVIDIA ディスプレイはインベントリのみで、適格なローカルプロファイルを生成できません。

> 出典: https://raw.githubusercontent.com/impacifist/Windows-GPU-UNLOCK/main/docs/NEW-MACHINE.en.md

### 2.4 `2216` の成功報告の範囲

`docs/CONFIRMED-SETUPS.en.md` の「Successful private/research builds that still need integration」に、issue #28 の Maxsun RTX 3080 LHR 10GB (`10de:2216` / `7377:2000`) / Maxsun MS-Terminator B760M D4 / i5-12490F / driver 617.14 が載っています。これは「private b760m-3080lhr internal. One clean transaction and Windows return; extra exclusive owner/private EDID topology」であり、統合済みプロファイルではありません。

issue #28 の作者コメントは明確です。「The code pins the board, BIOS, GPU subsystem, PROM and firmware fingerprints before it writes anything, so your B550I + ... won't pass preflight. It's not general 3080 support, it's a single machine profile.」また「Don't edit machine-profile.h or remove the checks to force it through. If something goes wrong while it detaches the display/driver, you can end up with no display at boot.」

> 出典: https://github.com/impacifist/Windows-GPU-UNLOCK/issues/28
> 出典: https://raw.githubusercontent.com/impacifist/Windows-GPU-UNLOCK/main/docs/CONFIRMED-SETUPS.en.md

issue #13 にも `2216` の成功コメントがありますが、元の報告者とは別人のもので、マシン情報も未提供です。

> 出典: https://github.com/impacifist/Windows-GPU-UNLOCK/issues/13

### 2.5 手順とリスク

`docs/HEADLESS-USB.en.md` によれば、USB ルートでも書き込み対象は正確に1プロファイルで、wrapper はビルド時に埋め込んだ SHA256 の child しか読み込みません。実行 sequence は「5秒の Esc 窓 → 読み取り専用コールドチェック → 画面消灯（ドライバ解放）→ 3秒の Esc 窓 → アンロック → Windows Boot Manager へチェーンロード」です。解放後に停止した場合は無リセットで止まり、同じ電源セッションでの再試行は禁止と明記されています。スリープはアンロックを無効にし、復帰手段はありません。長期的な信頼性やゲーム/ComfyUI での効果も未検証です。

> 出典: https://raw.githubusercontent.com/impacifist/Windows-GPU-UNLOCK/main/docs/HEADLESS-USB.en.md

## 3. このPCの実構成（読み取り専用インベントリ）

`python -I tools/collect_compatibility.py` の出力（`logs/windows_gpu_unlock_eval/compatibility_inventory.json`）より:

| 項目 | 値 |
|---|---|
| マザーボード | ASRock B550M WiFi |
| BIOS | AMI P3.90 (2025-09-30) |
| CPU | AMD Ryzen 5 4500 |
| OS | Windows 11 Pro 10.0.26300 |
| NVIDIA ドライバ | 32.0.16.2140 (621.40) |
| RTX 3080 | PCI `10de:2216`, subsystem `10b0:2216` |
| RTX 5060 Ti | PCI `10de:2d04`, subsystem `1569:f328` |
| ディスプレイ | RTX 5060 Ti が 1920x1080 を出力、RTX 3080 は解像度情報なし（ヘッドレス）、Virtual Desktop Monitor あり |
| 評価 | `status: not-assessed`, `can_unlock: false` |

収集ツールのコードをレビューし、ネットワーク通信・特権昇格・GPU 書き込みがないことを確認してから実行しました。Secure Boot 状態は権限不足で取得できず、BitLocker 状態も不明です。

## 4. 推論（事実から導いた判断）

- 固定プロファイルは一致せず、LOCAL 生成は `2216` を拒否するため、**既存のサポート経路ではこのPCを通せない**。
- ２基の NVIDIA ディスプレイコントローラが存在するため、仮に `2216` が受け入れられても LOCAL の前提条件（単一 NVIDIA ディスプレイ）を満たさない。
- 実現には、上流に `2216` とこのマシンの構成を裏付けるハードウェア証拠を添えて受入条件の拡張を提案し、レビュー済みプロファイルとして統合される必要がある。さらに RTX 5060 Ti を外すか表示経路を変更して、NVIDIA ディスプレイを1つにする必要がある。
- 当面の代替として、本リポジトリのソフトウェア等価パス（FP16 累積＋FP32 昇格）が実測 1.69 倍を提供しており、ドライバ・ブート改変を伴わない。

## 5. 未確認事項 / 残留リスク

- Secure Boot と BitLocker の実際の状態（管理者権限で要確認）
- PROM ハッシュ、BAR レイアウト、コールド起動時のレジスタ状態（読み取り専用プローブが必要）
- このPCで `2216` を対象にしたプローブを自作した場合の挙動は、上流の受入条件外のため未検証
- デュアル GPU 構成を変更した場合の VRChat / LLM プロファイルへの影響
- アンロック成功率・再起動/スリープ耐性・長期安定性は、いずれの報告でも一般化されていない

## 6. ユーザーに必要な判断

1. 上流に `2216` の新規プロファイル提案を行う（ハードウェア証拠の収集と公開が必要）。
2. RTX 5060 Ti を外す／表示を別経路に変更し、単一 NVIDIA ディスプレイ構成を作る。
3. Secure Boot 無効化／専用 ESP／FAT32 USB を用意し、supervised なコールドブート実験を許可する。

これらが揃わない限り、書き込み系 EFI の実行は行いません。
