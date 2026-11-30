"""Check whether a GPU is eligible for gpu-unlock and measure the Windows fallback.

gpu-unlock is a Linux kernel module that runs before the NVIDIA driver binds.
It cannot be loaded on a Windows host (WSL shares the Windows kernel). This tool
therefore reports three things separately:

  1. hardware eligibility, by matching the PCI device ID against the submodule's
     ``kernel/gpu_unlock/recipes.c`` table;
  2. the current Tensor Core FP32-accumulate rate, measured with ``--probe-only``;
  3. the software full-rate path already available on Windows (FP16 accumulation
     with periodic FP32 promotion), measured against the FP32-accumulate GEMM.

The submodule is read only; no GPL source is copied or modified by this script.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Sequence

LOGGER = logging.getLogger("rtx3080.gpu_unlock_readiness")

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ab_performance_study as ab  # noqa: E402
import evo_cuda_search as evo  # noqa: E402

DEFAULT_RECIPES = REPO_ROOT / "third_party" / "gpu-unlock" / "kernel" / "gpu_unlock" / "recipes.c"
PCI_LINE_RE = re.compile(r"\b(TU102|TU104|TU106|GA100|GA102|GA103|GA104|GA106|AD102|AD103|AD104|AD106|AD107)\((0x[0-9a-fA-F]+)\)")
PCI_ID_RE = re.compile(r"0x([0-9a-fA-F]{4,8})")


def parse_pci_device_id(value: str) -> int | None:
    """Extract the 16-bit device ID from an nvidia-smi ``pci.device_id`` value."""
    match = PCI_ID_RE.search(value.strip())
    if match is None:
        return None
    raw = int(match.group(1), 16)
    # nvidia-smi prints device+vendor as 0xDDDDVVVV: the device ID is the high half.
    return (raw >> 16) & 0xFFFF if raw > 0xFFFF else raw


def parse_supported_devices(recipes_text: str) -> dict[int, str]:
    """Map PCI device IDs to gpu-unlock recipe names from recipes.c."""
    return {
        int(device_id, 16): arch
        for arch, device_id in PCI_LINE_RE.findall(recipes_text)
    }


def query_nvidia_gpus() -> list[dict[str, object]]:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,pci.device_id,pci.bus_id,driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi query failed: {proc.stderr.strip()}")
    gpus: list[dict[str, object]] = []
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5:
            continue
        gpus.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "device_id_text": parts[2],
                "device_id": parse_pci_device_id(parts[2]),
                "bus_id": parts[3],
                "driver_version": parts[4],
            }
        )
    return gpus


def run_probe(exe: Path, work_dir: Path, cuda_ordinal: int, timeout: float) -> dict[str, object]:
    report = work_dir / f"probe_cuda{cuda_ordinal}.json"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(cuda_ordinal)
    cmd = [str(exe), "--device", "0", "--probe-only", "--report", str(report)]
    subprocess.run(cmd, capture_output=True, text=True, check=False, env=env, timeout=timeout)
    if not report.exists():
        raise RuntimeError(f"Probe report was not written for CUDA ordinal {cuda_ordinal}")
    return json.loads(report.read_text(encoding="utf-8"))["tensorcore_rate"]


def run_benchmark(
    exe: Path,
    work_dir: Path,
    cuda_ordinal: int,
    token: str,
    timeout: float,
    *,
    repeats: int = 5,
    min_ratio: float = 0.8,
) -> dict[str, object]:
    """Repeat a benchmark and return a contention-filtered median plus raw samples."""
    samples: list[float] = []
    for attempt in range(repeats):
        report = work_dir / f"bench_{token}_cuda{cuda_ordinal}_{attempt}.json"
        report.unlink(missing_ok=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_ordinal)
        cmd = [str(exe), "--device", "0", "--only", token, "--report", str(report)]
        subprocess.run(
            cmd, capture_output=True, text=True, check=False, env=env, timeout=timeout
        )
        if not report.exists():
            raise RuntimeError(f"Benchmark report was not written for {token}")
        data = json.loads(report.read_text(encoding="utf-8"))
        benchmarks = data.get("benchmarks", [])
        if not benchmarks:
            raise RuntimeError(f"Benchmark report for {token} has no results")
        samples.append(float(benchmarks[0]["throughput"]))
    kept, removed, threshold = ab.filter_contaminated(samples, min_ratio)
    return {
        "median_tflops": statistics.median(kept) if kept else 0.0,
        "samples": samples,
        "clean_samples": kept,
        "removed": removed,
        "threshold": threshold,
    }


def build_readiness_report(
    exe: Path,
    recipes: Path,
    work_dir: Path,
    *,
    timeout: float = 120.0,
    gpus: Sequence[int] | None = None,
    repeats: int = 5,
    min_ratio: float = 0.8,
) -> dict[str, object]:
    work_dir.mkdir(parents=True, exist_ok=True)
    supported = parse_supported_devices(recipes.read_text(encoding="utf-8"))
    cuda_devices = evo.discover_devices(exe)
    smi_gpus = query_nvidia_gpus()

    records: list[dict[str, object]] = []
    for cuda in cuda_devices:
        if gpus is not None and cuda.ordinal not in gpus:
            continue
        smi = next(
            (gpu for gpu in smi_gpus if str(gpu["name"]) == cuda.name),
            None,
        )
        device_id = None if smi is None else smi["device_id"]
        arch = supported.get(device_id) if device_id is not None else None
        rate = run_probe(exe, work_dir, cuda.ordinal, timeout)
        ratio = float(rate["fp32_acc_to_fp16_acc_ratio"])

        record: dict[str, object] = {
            "cuda_ordinal": cuda.ordinal,
            "name": cuda.name,
            "sm": cuda.sm,
            "nvidia_smi": smi,
            "pci_device_id": device_id,
            "gpu_unlock_recipe": arch,
            "hardware_unlock_eligible": arch is not None,
            "tensorcore_rate": rate,
            "interpretation": (
                "FULL-RATE FP32 accumulation (unlocked or non-GeForce)"
                if ratio >= 0.9
                else "HALF-RATE FP32 accumulation (stock GeForce cap)"
            ),
        }

        if arch is not None:
            fp32_acc = run_benchmark(
                exe, work_dir, cuda.ordinal, "gemm", timeout,
                repeats=repeats, min_ratio=min_ratio,
            )
            fp16_acc = run_benchmark(
                exe, work_dir, cuda.ordinal, "evo_swizzle", timeout,
                repeats=repeats, min_ratio=min_ratio,
            )
            base = float(fp32_acc["median_tflops"])
            tuned = float(fp16_acc["median_tflops"])
            record["software_full_rate"] = {
                "fp32_acc_tflops": base,
                "fp32_acc_samples": fp32_acc["samples"],
                "fp32_acc_clean_samples": fp32_acc["clean_samples"],
                "fp16_acc_with_fp32_promotion_tflops": tuned,
                "fp16_acc_samples": fp16_acc["samples"],
                "fp16_acc_clean_samples": fp16_acc["clean_samples"],
                "effective_ratio": tuned / base if base > 0 else 0.0,
                "description": "FP16 accumulate inner loop + periodic FP32 promotion (Windows, no driver change)",
            }
        records.append(record)

    linux_host = platform.system() == "Linux"
    summary = {
        "host_platform": platform.system(),
        "linux_kernel_module_applicable": linux_host,
        "note": (
            "gpu-unlock is a Linux DKMS kernel module loaded before the NVIDIA driver binds. "
            "It cannot be applied on a Windows host or inside WSL, which shares the Windows kernel."
        ),
        "records": records,
    }
    out = work_dir / "gpu_unlock_readiness.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exe",
        type=Path,
        default=REPO_ROOT / "build-cuda135-multigpu" / "rtx3080_kernel_suite.exe",
    )
    parser.add_argument("--recipes", type=Path, default=DEFAULT_RECIPES)
    parser.add_argument("--work-dir", type=Path, default=Path("logs/gpu_unlock_readiness"))
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--repeats", type=int, default=5, help="Benchmark repeats per measurement")
    parser.add_argument(
        "--min-ratio", type=float, default=0.8, help="Drop samples below this fraction of the best sample"
    )
    parser.add_argument("--gpus", default="", help="Comma-separated CUDA ordinals; empty = all")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    gpus = [int(part) for part in args.gpus.split(",") if part.strip()] or None
    summary = build_readiness_report(
        args.exe,
        args.recipes,
        args.work_dir,
        timeout=args.timeout,
        gpus=gpus,
        repeats=max(1, args.repeats),
        min_ratio=args.min_ratio,
    )
    LOGGER.info("host_platform=%s", summary["host_platform"])
    LOGGER.info(
        "linux_kernel_module_applicable=%s", summary["linux_kernel_module_applicable"]
    )
    for record in summary["records"]:
        LOGGER.info(
            "GPU %s %s: pci=0x%04x recipe=%s eligible=%s ratio=%.3f (%s)",
            record["cuda_ordinal"],
            record["name"],
            record["pci_device_id"],
            record["gpu_unlock_recipe"],
            record["hardware_unlock_eligible"],
            record["tensorcore_rate"]["fp32_acc_to_fp16_acc_ratio"],
            record["interpretation"],
        )
        if "software_full_rate" in record:
            sw = record["software_full_rate"]
            LOGGER.info(
                "  software full-rate: %.2f -> %.2f TFLOPS (%.2fx)",
                sw["fp32_acc_tflops"],
                sw["fp16_acc_with_fp32_promotion_tflops"],
                sw["effective_ratio"],
            )
    LOGGER.info("report=%s", args.work_dir / "gpu_unlock_readiness.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
