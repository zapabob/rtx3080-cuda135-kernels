# Linux USB ブートで gpu-unlock を RTX 3080 に適用する手順書

- **日付**: 2026-11-30
- **前提**: Verbatim STORE N GO (Disk 2) に EFI 領域 `INKLINGEFI` と Linux 用パーティションがある。Windows 側で WSL からの丸ごとディスクマウントは試みたが、ディスクが Windows に接続中のため `Wsl/Services/AttachDisk/MountDisk 0x8007000f` で失敗した。
- **重要**: 実際の適用には **USB から Linux をブートする必要** があり、再起動はこのセッションから実行できない。以下はユーザーがブート後に実行する手順である。

## 0. ブート前に記録（Windows 側で実施済み）

- RTX 3080: PCI `10de:2216`, subsystem `10b0:2216`, driver 621.40
- Tensor Core レート比: **0.501**（HALF-RATE、Linux アンロック適格）
- ソフトウェア等価パス: 43.86 → 74.09 TFLOPS（1.69倍）
- 証跡: `logs/gpu_unlock_readiness/gpu_unlock_readiness.json`

## 1. USB Linux をブートして環境確認

```bash
cat /etc/os-release
uname -r
lspci -nn | grep -i '10de:2216'
sudo dmidecode -s baseboard-product-name
sudo dmidecode -s bios-version
```

RTX 3080 (`10de:2216`) が見え、カーネルヘッダが導入可能なら次へ。Secure Boot が有効な場合、署名済みモジュールが必要になるか、Secure Boot を無効にする判断が必要。

## 2. Before 計測（アンロック前）

リポジトリを Linux 側へ持っていく（Windows の C: が ntfs-3g でマウントできるならコピー、できなければ clone）:

```bash
git clone --recurse-submodules https://github.com/zapabob/rtx3080-cuda135-kernels.git
cd rtx3080-cuda135-kernels
./scripts/linux/setup-gpu-unlock-and-bench.sh --bench-only
```

出力された `build-linux-cuda135/benchmark_report.json` を Windows 側へ退避する。TensorCore レート比が約0.5であることを確認する。

## 3. gpu-unlock インストール

公式サブモジュールの手順に従う（`third_party/gpu-unlock/README.md` が正本）:

```bash
cd third_party/gpu-unlock
sudo make install
# ブート引数に gpu_unlock.targets=all を追加（GRUB の例）
sudo nano /etc/default/grub        # GRUB_CMDLINE_LINUX_DEFAULT に gpu_unlock.targets=all を追加
sudo update-grub
# initramfs を再生成（ディストリ別。Debian/Ubuntu なら）
sudo update-initramfs -u
sudo reboot
```

再起動後、カーネルログで適用を確認する:

```bash
journalctl -k -b | grep -i gpu_unlock
```

## 4. After 計測

```bash
cd rtx3080-cuda135-kernels
./scripts/linux/setup-gpu-unlock-and-bench.sh --bench-only
```

FP16/BF16/TF32 (FP32累積) の TFLOPS が Before の約2倍になっていれば成功。比率が 1.0 に近づいていればフルレート解放を示す。

## 5. ロールバック

```bash
# ブート引数から gpu_unlock.targets=all を削除して update-grub / update-initramfs
sudo dkms remove gpu-unlock/2.0.0 --all
sudo rm -rf /usr/src/gpu-unlock-2.0.0
sudo rm -rf /usr/lib/firmware/gpu-unlock
sudo reboot
```

## 注意

- `make install` はカーネルモジュールとファームウェアをシステムへ入れる。Secure Boot 有効時は署名または無効化が必要。
- ブート引数と initramfs の変更は Linux 側のSYSTEM全体に及ぶ。USB が永続化しない場合は再起動で失われる。
- 本手順は Linux 用の公式 `Zagitta/gpu-unlock` であり、先に調査した Windows UEFI ポート（`impacifist`）ではない。後者はこのPCでは受入条件を満たさない。
- 数値の比較は同一 CUDA/ドライバ/電力制限条件下で行う。外部負荷（Strata 等）が無いことを確認する。
