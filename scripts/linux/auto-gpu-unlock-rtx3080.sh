#!/usr/bin/env bash
# One-command Linux-side gpu-unlock application for the RTX 3080 (10de:2216).
# Run from the booted Linux USB. Requires root and an explicit --apply flag.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUBMODULE="$REPO_ROOT/third_party/gpu-unlock"
STATE_DIR="/var/lib/rtx3080-gpu-unlock"
RESULT_LABEL="INKLING_MODELS"
SERVICE="/etc/systemd/system/rtx3080-unlock-verify.service"
APPLY=0

for arg in "$@"; do
    case "$arg" in
        --apply) APPLY=1 ;;
        *) echo "[WARN] Unknown argument: $arg" >&2 ;;
    esac
done

if [[ $EUID -ne 0 ]]; then
    echo "[ERROR] Run as root (sudo)." >&2
    exit 1
fi
if [[ $APPLY -ne 1 ]]; then
    echo "[INFO] Dry run. Pass --apply to install, change boot config and reboot."
    echo "[INFO] Repo: $REPO_ROOT"
    exit 0
fi

echo "[INFO] Inventory"
cat /etc/os-release 2>/dev/null | head -4 || true
uname -r
lspci -nn | grep -i '10de:2216' || { echo "[ERROR] RTX 3080 10GB (10de:2216) not found." >&2; exit 1; }

echo "[INFO] Install build dependencies"
if command -v apt-get >/dev/null; then
    apt-get update -y
    apt-get install -y dkms build-essential "linux-headers-$(uname -r)" ntfs-3g
elif command -v dnf >/dev/null; then
    dnf install -y dkms gcc kernel-devel-"$(uname -r)" ntfs-3g
elif command -v pacman >/dev/null; then
    pacman -Syu --noconfirm dkms base-devel linux-headers ntfs-3g
else
    echo "[WARN] Unknown package manager; ensure dkms, headers and ntfs-3g exist."
fi

mkdir -p "$STATE_DIR"

echo "[INFO] Before measurement"
"$REPO_ROOT/scripts/linux/setup-gpu-unlock-and-bench.sh" --bench-only || true
BEFORE="$STATE_DIR/before.json"
cp "$REPO_ROOT/build-linux-cuda135/benchmark_report.json" "$BEFORE" 2>/dev/null || true

echo "[INFO] Initialize and install gpu-unlock"
git -C "$REPO_ROOT" submodule update --init --recursive
make -C "$SUBMODULE" install

echo "[INFO] Add gpu_unlock.targets=all to the boot command line"
if [[ -f /etc/default/grub ]]; then
    if ! grep -q 'gpu_unlock.targets=' /etc/default/grub; then
        sed -i 's/GRUB_CMDLINE_LINUX_DEFAULT="/GRUB_CMDLINE_LINUX_DEFAULT="gpu_unlock.targets=all /' /etc/default/grub
    fi
    update-grub 2>/dev/null || grub-mkconfig -o /boot/grub/grub.cfg
elif [[ -f /etc/kernel/cmdline ]]; then
    grep -q 'gpu_unlock.targets=' /etc/kernel/cmdline || echo 'gpu_unlock.targets=all' >> /etc/kernel/cmdline
    command -v mkinitcpio >/dev/null && mkinitcpio -P || true
    command -v dracut >/dev/null && dracut --force || true
else
    echo "[ERROR] Unsupported boot loader; add gpu_unlock.targets=all manually." >&2
    exit 1
fi

if command -v update-initramfs >/dev/null; then
    update-initramfs -u
elif command -v dracut >/dev/null; then
    dracut --force
fi

echo "[INFO] Install a one-shot post-reboot verification service"
cat > "$SERVICE" <<EOF
[Unit]
Description=RTX 3080 gpu-unlock after measurement
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/bin/bash -lc '$REPO_ROOT/scripts/linux/setup-gpu-unlock-and-bench.sh --bench-only; cp $REPO_ROOT/build-linux-cuda135/benchmark_report.json $STATE_DIR/after.json 2>/dev/null || true; mkdir -p /mnt/inkling-results; mount -t ntfs3 -o rw LABEL=$RESULT_LABEL /mnt/inkling-results 2>/dev/null || mount -t ntfs-3g LABEL=$RESULT_LABEL /mnt/inkling-results 2>/dev/null || true; cp $STATE_DIR/after.json /mnt/inkling-results/rtx3080-unlock-after.json 2>/dev/null || true; umount /mnt/inkling-results 2>/dev/null || true'

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable "$SERVICE"

echo "[INFO] Verification results will be written to:"
echo "  $STATE_DIR/after.json"
echo "  <NTFS $RESULT_LABEL>\\rtx3080-unlock-after.json"
echo "[INFO] Rebooting into the unlocked kernel now."
systemctl reboot
