#!/usr/bin/env bash
set -euo pipefail

# Linux helper: builds rtx3080-cuda135-kernels and runs Tensor Core FP32-acc rate probe
# to verify gpu-unlock Before/After impact (stock half-rate vs unlocked full-rate).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build-linux-cuda135"
BENCH_ONLY=0

for arg in "$@"; do
    case "$arg" in
        --bench-only) BENCH_ONLY=1 ;;
        *) echo "[WARN] Unknown argument: $arg" >&2 ;;
    esac
done

echo "[INFO] Checking kernel log for gpu_unlock status..."
if command -v journalctl >/dev/null 2>&1; then
    journalctl -k -b 2>/dev/null | grep -i "gpu_unlock" | tail -n 10 || echo "[INFO] No gpu_unlock messages found in current boot log."
fi

if [[ "$BENCH_ONLY" -eq 0 ]]; then
    echo "[INFO] Initializing third_party/gpu-unlock submodule..."
    git -C "$REPO_ROOT" submodule update --init --recursive
fi

echo "[INFO] Configuring and building CUDA 13.5 kernel suite..."
cmake -S "$REPO_ROOT" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DRTX3080_INCLUDE_HOST_BLACKWELL=OFF
cmake --build "$BUILD_DIR" --parallel "$(nproc)"

echo "[INFO] Running benchmark suite & Tensor Core FP32-acc rate probe..."
"${BUILD_DIR}/rtx3080_kernel_suite" --report "${BUILD_DIR}/benchmark_report.json"
