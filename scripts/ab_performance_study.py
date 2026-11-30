"""Temperature-monitored A/B study for kernel genomes and GPU power limits.

Two studies are available:

  genome  Interleaved repeated measurements of the three stable evo genomes.
          Answers: are the 1-2 TFLOPS differences real, or measurement noise?

  power   ABBA blocks at 320W and 350W with telemetry sampling and a paired
          bootstrap/sign test. Answers: does the 350W limit actually improve
          throughput under comparable temperature/clock conditions?

All statistics are computed from raw samples saved in the JSON report. The
power study needs elevation to call ``nvidia-smi -pl``; it restores the initial
power limit in a finally block.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evo_cuda_search as evo  # noqa: E402

LOGGER = logging.getLogger("rtx3080.ab_study")
# This workstation enumerates CUDA ordinals opposite to nvidia-smi indices:
# CUDA 0 = RTX 3080 (nvidia-smi 1), CUDA 1 = RTX 5060 Ti (nvidia-smi 0).
SMI_MAP: dict[int, int] = {0: 1, 1: 0}


def smi_index(cuda_ordinal: int) -> int:
    return SMI_MAP.get(cuda_ordinal, cuda_ordinal)


CANDIDATES = (
    evo.KernelGenome(4, 4),
    evo.KernelGenome(8, 4),
    evo.KernelGenome(16, 4),
)
TELEMETRY_QUERY = (
    "index,temperature.gpu,clocks.sm,power.draw,utilization.gpu"
)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s][%(name)s] %(message)s",
    )


@dataclass
class Telemetry:
    samples: int = 0
    temp_mean: float = 0.0
    temp_max: float = 0.0
    clock_mean: float = 0.0
    clock_max: float = 0.0
    power_mean: float = 0.0
    util_mean: float = 0.0
    util_max: float = 0.0

    @classmethod
    def from_rows(cls, rows: list[tuple[float, float, float, float, float]]) -> "Telemetry":
        if not rows:
            return cls()
        return cls(
            samples=len(rows),
            temp_mean=statistics.mean(row[0] for row in rows),
            temp_max=max(row[0] for row in rows),
            clock_mean=statistics.mean(row[1] for row in rows),
            clock_max=max(row[1] for row in rows),
            power_mean=statistics.mean(row[2] for row in rows),
            util_mean=statistics.mean(row[3] for row in rows),
            util_max=max(row[3] for row in rows),
        )


class TelemetrySampler:
    """Poll nvidia-smi in a background thread while a measurement batch runs."""

    def __init__(self, ordinals: Sequence[int], interval: float = 0.2) -> None:
        self.ordinals = set(ordinals)
        self.interval = max(0.05, interval)
        self.rows: dict[int, list[tuple[float, float, float, float, float]]] = {
            ordinal: [] for ordinal in self.ordinals
        }
        self._running = False
        self._thread: threading.Thread | None = None

    def _poll_once(self) -> None:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={TELEMETRY_QUERY}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10.0,
        )
        if proc.returncode != 0:
            return
        for line in proc.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 5:
                continue
            try:
                ordinal = int(parts[0])
                row = tuple(float(value) for value in parts[1:5])
            except ValueError:
                continue
            if ordinal in self.rows:
                self.rows[ordinal].append(row)  # type: ignore[arg-type]

    def _loop(self) -> None:
        while self._running:
            try:
                self._poll_once()
            except (subprocess.TimeoutExpired, OSError) as exc:
                LOGGER.debug("Telemetry poll skipped: %s", exc)
            time.sleep(self.interval)

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self._poll_once()

    def stop(self) -> dict[int, Telemetry]:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._poll_once()
        return {
            ordinal: Telemetry.from_rows(rows) for ordinal, rows in self.rows.items()
        }


def filter_contaminated(
    values: Sequence[float], min_ratio: float = 0.8
) -> tuple[list[float], int, float]:
    """Drop throughput samples far below the best sample for the same candidate.

    External GPU contention can only reduce measured throughput, never increase
    it, so a sample below ``min_ratio`` of the candidate's maximum is treated as
    contaminated rather than as genuine kernel variation.
    """
    if not values:
        return [], 0, 0.0
    ceiling = max(values)
    threshold = min_ratio * ceiling
    kept = [value for value in values if value >= threshold]
    return kept, len(values) - len(kept), threshold


def evaluate_monitored(
    exe: Path,
    work_dir: Path,
    genome: evo.KernelGenome,
    device: evo.GpuDevice,
    *,
    interval: float,
    smi_idx: int | None = None,
) -> tuple[evo.EvalResult, Telemetry]:
    """Evaluate one genome with telemetry sampled during that exact evaluation."""
    index = smi_index(device.ordinal) if smi_idx is None else smi_idx
    sampler = TelemetrySampler([index], interval)
    sampler.start()
    try:
        result = evo.evaluate_genome(
            exe, genome, work_dir, device, only_benchmark="evo_swizzle", timeout=120.0
        )
    finally:
        telemetry = sampler.stop()[index]
    return result, telemetry


def paired_analysis(
    paired: list[tuple[float, float]], *, seed: int = 20261130, bootstrap: int = 10000
) -> dict[str, object]:
    """Bootstrap CI of paired median difference plus an exact two-sided sign test."""
    differences = [high - low for high, low in paired]
    if not differences:
        return {"n": 0, "conclusion": "no data"}
    median_diff = statistics.median(differences)
    rng = random.Random(seed)
    boot_medians: list[float] = []
    for _ in range(bootstrap):
        sample = [differences[rng.randrange(len(differences))] for _ in differences]
        boot_medians.append(statistics.median(sample))
    boot_medians.sort()
    low_ci = boot_medians[int(0.025 * len(boot_medians))]
    high_ci = boot_medians[min(len(boot_medians) - 1, int(0.975 * len(boot_medians)))]

    n = len(differences)
    positives = sum(1 for diff in differences if diff > 0)
    # Two-sided binomial sign test under p=0.5, computed without SciPy.
    tail = sum(math.comb(n, k) for k in range(positives, n + 1)) / (2 ** n)
    p_value = min(1.0, 2.0 * min(tail, 1.0 - tail + 1.0 / (2 ** n)))
    significant = low_ci > 0.0 or high_ci < 0.0
    return {
        "n": n,
        "median_difference": median_diff,
        "ci95_low": low_ci,
        "ci95_high": high_ci,
        "positive_count": positives,
        "sign_p_value": p_value,
        "ci_excludes_zero": significant,
        "conclusion": (
            "statistically distinguishable"
            if significant and p_value < 0.05
            else "not distinguishable from measurement noise"
        ),
    }


def summarize(values: Sequence[float]) -> dict[str, object]:
    if not values:
        return {"median": 0.0, "mad": 0.0, "min": 0.0, "max": 0.0, "samples": 0, "values": []}
    median = statistics.median(values)
    return {
        "median": median,
        "mad": statistics.median([abs(value - median) for value in values]),
        "min": min(values),
        "max": max(values),
        "samples": len(values),
        "values": [round(value, 3) for value in values],
    }


def query_utilization() -> dict[int, float]:
    """Snapshot GPU utilization so contaminated measurements can be excluded."""
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10.0,
    )
    result: dict[int, float] = {}
    if proc.returncode != 0:
        return result
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 2:
            try:
                result[int(parts[0])] = float(parts[1])
            except ValueError:
                continue
    return result


def run_genome_study(
    exe: Path,
    devices: Sequence[evo.GpuDevice],
    *,
    repeats: int,
    work_dir: Path,
    interval: float,
    seed: int,
    max_util: float = 85.0,
    min_ratio: float = 0.8,
) -> dict[str, object]:
    work_dir.mkdir(parents=True, exist_ok=True)
    samples: dict[tuple[evo.KernelGenome, int], list[float]] = {
        (genome, device.ordinal): [] for genome in CANDIDATES for device in devices
    }
    telemetry: dict[int, list[dict[str, object]]] = {device.ordinal: [] for device in devices}
    rng = random.Random(seed)
    excluded_by_util = 0

    for repeat in range(repeats):
        order = list(CANDIDATES)
        rng.shuffle(order)
        util = query_utilization()
        active = [
            device
            for device in devices
            if util.get(smi_index(device.ordinal), 0.0) <= max_util
        ]
        if not active:
            LOGGER.warning(
                "Genome repeat %d skipped: all GPUs above %.0f%% utilization (%s)",
                repeat + 1, max_util, util,
            )
            continue
        for genome in order:
            smi_indices = [smi_index(device.ordinal) for device in active]
            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futures = {
                    pool.submit(
                        evaluate_monitored,
                        exe,
                        work_dir,
                        genome,
                        device,
                        interval=interval,
                        smi_idx=smi_index(device.ordinal),
                    ): device
                    for device in active
                }
                for future in as_completed(futures):
                    device = futures[future]
                    try:
                        result, sample_telemetry = future.result()
                    except Exception as exc:
                        LOGGER.error("Monitored evaluation failed on %s: %s", device.name, exc)
                        continue
                    telemetry[device.ordinal].append(
                        {
                            "repeat": repeat,
                            "genome": f"{genome.swizzle_m},{genome.promote_tiles}",
                            "util_before": util.get(smi_index(device.ordinal), -1.0),
                            **asdict(sample_telemetry),
                        }
                    )
                    if (
                        sample_telemetry.util_mean > max_util
                        or sample_telemetry.util_max > max_util
                    ):
                        excluded_by_util += 1
                        continue
                    samples[(genome, device.ordinal)].append(result.tflops)
        LOGGER.info("Genome study repeat %d/%d complete", repeat + 1, repeats)

    per_device: dict[str, object] = {}
    for device in devices:
        if not samples[(CANDIDATES[0], device.ordinal)]:
            LOGGER.warning("No uncontaminated genome samples for %s", device.name)
            continue
        thresholds: dict[evo.KernelGenome, float] = {}
        cleaned: dict[evo.KernelGenome, list[float]] = {}
        removal_counts: dict[str, int] = {}
        for genome in CANDIDATES:
            kept, removed, threshold = filter_contaminated(
                samples[(genome, device.ordinal)], min_ratio
            )
            cleaned[genome] = kept
            thresholds[genome] = threshold
            removal_counts[f"{genome.swizzle_m},{genome.promote_tiles}"] = removed
        candidates = {
            f"{genome.swizzle_m},{genome.promote_tiles}": summarize(cleaned[genome])
            for genome in CANDIDATES
        }
        best_key = max(candidates, key=lambda key: candidates[key]["median"])  # type: ignore[arg-type]
        best_genome = CANDIDATES[list(candidates).index(best_key)]
        comparisons: dict[str, object] = {}
        for genome in CANDIDATES:
            if genome == best_genome:
                continue
            paired = [
                (high, low)
                for high, low in zip(
                    samples[(best_genome, device.ordinal)],
                    samples[(genome, device.ordinal)],
                )
                if high >= thresholds[best_genome] and low >= thresholds[genome]
            ]
            comparisons[f"{genome.swizzle_m},{genome.promote_tiles}"] = paired_analysis(
                paired, seed=seed
            )
        per_device[str(device.ordinal)] = {
            "device_name": device.name,
            "candidates": candidates,
            "reference": f"{best_genome.swizzle_m},{best_genome.promote_tiles}",
            "min_ratio": min_ratio,
            "samples_removed_by_contention": removal_counts,
            "samples_removed_by_utilization": excluded_by_util,
            "comparisons_vs_reference": comparisons,
            "telemetry": telemetry[device.ordinal],
        }

    return {
        "study": "genome",
        "exe": str(exe),
        "repeats": repeats,
        "seed": seed,
        "max_util_percent": max_util,
        "min_throughput_ratio": min_ratio,
        "candidates": [asdict(genome) for genome in CANDIDATES],
        "per_device": per_device,
    }


def is_admin() -> bool:
    if sys.platform != "win32":
        return hasattr(os, "geteuid") and os.geteuid() == 0
    import ctypes

    return bool(ctypes.windll.shell32.IsUserAnAdmin())


def set_power_limit(ordinal: int, watts: float) -> bool:
    proc = subprocess.run(
        ["nvidia-smi", "-pl", f"{watts:g}", "-i", str(ordinal)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        LOGGER.warning("nvidia-smi -pl %g on GPU %d failed: %s", watts, ordinal, proc.stderr.strip())
        return False
    return True


def query_power_limits() -> dict[str, dict[int, float]]:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,power.limit,power.max_limit,power.min_limit",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi power query failed: {proc.stderr.strip()}")
    limits: dict[int, float] = {}
    maximums: dict[int, float] = {}
    minimums: dict[int, float] = {}
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        index = int(parts[0])
        limits[index] = float(parts[1])
        maximums[index] = float(parts[2])
        minimums[index] = float(parts[3])
    return {"limits": limits, "max": maximums, "min": minimums}


def run_power_study(
    exe: Path,
    devices: Sequence[evo.GpuDevice],
    *,
    blocks: int,
    sweeps_per_block: int,
    levels: Sequence[float],
    work_dir: Path,
    interval: float,
    seed: int,
    max_util: float = 85.0,
) -> dict[str, object]:
    if not is_admin():
        raise PermissionError(
            "Power-limit A/B requires elevation to call nvidia-smi -pl. "
            "Run this script from an elevated PowerShell (Start-Process -Verb RunAs)."
        )
    work_dir.mkdir(parents=True, exist_ok=True)
    state = query_power_limits()
    limits: dict[int, float] = state["limits"]
    maximums: dict[int, float] = state["max"]
    minimums: dict[int, float] = state["min"]
    usable = [
        level for level in levels
        if all(
            minimums[smi_index(d.ordinal)] <= level <= maximums[smi_index(d.ordinal)]
            for d in devices
        )
    ]
    if len(usable) < 2:
        raise ValueError(f"Need at least two applicable power levels; usable={usable}")

    measurements: dict[tuple[float, int], list[float]] = {
        (level, device.ordinal): [] for level in usable for device in devices
    }
    telemetry: dict[tuple[float, int], list[dict[str, object]]] = {
        (level, device.ordinal): [] for level in usable for device in devices
    }
    applied: dict[tuple[int, float], bool] = {}
    try:
        for block in range(blocks):
            order = list(usable) if block % 2 == 0 else list(reversed(usable))
            for level in order:
                for device in devices:
                    key = (device.ordinal, level)
                    if key not in applied:
                        applied[key] = set_power_limit(smi_index(device.ordinal), level)
                    if not applied[key]:
                        raise RuntimeError(
                            f"Could not set GPU {device.ordinal} to {level:g}W"
                        )
                time.sleep(1.0)  # let clocks/power settle before sampling
                sampler = TelemetrySampler(
                    [smi_index(device.ordinal) for device in devices], interval
                )
                sampler.start()
                try:
                    for _ in range(sweeps_per_block):
                        parsed_by_device: dict[int, list[evo.EvalResult]] = {d.ordinal: [] for d in devices}
                        # One sweep at a time per GPU; round-robin keeps conditions aligned.
                        for device in devices:
                            parsed = evo.evaluate_sweep(
                                exe, work_dir, device, timeout=120.0
                            )
                            for genome, result in parsed.items():
                                if genome in CANDIDATES:
                                    parsed_by_device[device.ordinal].append(result)
                finally:
                    telemetry_batch = sampler.stop()
                for ordinal, results in parsed_by_device.items():
                    stats = telemetry_batch.get(smi_index(ordinal))
                    if stats is not None and stats.util_mean > max_util:
                        LOGGER.warning(
                            "Power A/B block %d at %gW on GPU %d skipped: util=%.0f%%",
                            block + 1, level, ordinal, stats.util_mean,
                        )
                        continue
                    if results:
                        measurements[(level, ordinal)].append(
                            statistics.mean(r.tflops for r in results)
                        )
                for device in devices:
                    stats = telemetry_batch.get(smi_index(device.ordinal))
                    if stats is not None:
                        telemetry[(level, device.ordinal)].append(
                            {"block": block, **asdict(stats)}
                        )
                LOGGER.info(
                    "Power A/B block %d/%d at %gW complete", block + 1, blocks, level
                )
    finally:
        for device in devices:
            smi = smi_index(device.ordinal)
            set_power_limit(smi, limits[smi])
            LOGGER.info(
                "Restored GPU %d (nvidia-smi %d) power limit to %gW",
                device.ordinal, smi, limits[smi],
            )

    high, low = max(usable), min(usable)
    per_device: dict[str, object] = {}
    for device in devices:
        high_values = measurements[(high, device.ordinal)]
        low_values = measurements[(low, device.ordinal)]
        paired = list(zip(high_values, low_values))[: min(len(high_values), len(low_values))]
        high_telem = telemetry[(high, device.ordinal)]
        low_telem = telemetry[(low, device.ordinal)]
        per_device[str(device.ordinal)] = {
            "device_name": device.name,
            "levels": {
                f"{low:g}W": {
                    "throughput": summarize(low_values),
                    "temperature": [row["temp_mean"] for row in low_telem],
                    "clock_mhz": [row["clock_mean"] for row in low_telem],
                    "power_draw_w": [row["power_mean"] for row in low_telem],
                },
                f"{high:g}W": {
                    "throughput": summarize(high_values),
                    "temperature": [row["temp_mean"] for row in high_telem],
                    "clock_mhz": [row["clock_mean"] for row in high_telem],
                    "power_draw_w": [row["power_mean"] for row in high_telem],
                },
            },
            "paired_analysis_high_minus_low": paired_analysis(paired, seed=seed),
            "telemetry": {f"{level:g}W": telemetry[(level, device.ordinal)] for level in usable},
        }

    return {
        "study": "power",
        "exe": str(exe),
        "levels": list(usable),
        "blocks": blocks,
        "sweeps_per_block": sweeps_per_block,
        "max_util_percent": max_util,
        "seed": seed,
        "initial_power_limits": limits,
        "final_power_limits": query_power_limits()["limits"],
        "per_device": per_device,
    }


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study", choices=("genome", "power"), required=True, help="Which A/B study to run"
    )
    parser.add_argument(
        "--exe",
        type=Path,
        default=SCRIPTS_DIR.parent / "build-cuda135-multigpu" / "rtx3080_kernel_suite.exe",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("logs/ab_study"))
    parser.add_argument("--repeats", type=int, default=16, help="Genome study repetitions")
    parser.add_argument("--blocks", type=int, default=8, help="Power study ABBA blocks")
    parser.add_argument("--sweeps-per-block", type=int, default=2)
    parser.add_argument("--levels", default="320,350", help="Comma-separated power levels in W")
    parser.add_argument("--gpus", default="", help="Comma-separated GPU ordinals; empty = all")
    parser.add_argument("--interval", type=float, default=0.2, help="Telemetry polling seconds")
    parser.add_argument(
        "--max-util", type=float, default=85.0, help="Exclude samples while GPU utilization exceeds this percent"
    )
    parser.add_argument(
        "--min-ratio", type=float, default=0.8, help="Exclude throughput below this fraction of a candidate's best sample"
    )
    parser.add_argument(
        "--smi-map",
        default="1,0",
        help="nvidia-smi index for each CUDA ordinal (this workstation: 1,0)",
    )
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    global SMI_MAP
    SMI_MAP = {
        ordinal: int(value)
        for ordinal, value in enumerate(
            part.strip() for part in args.smi_map.split(",") if part.strip()
        )
    }
    LOGGER.info("CUDA ordinal -> nvidia-smi map: %s", SMI_MAP)

    all_devices = evo.discover_devices(args.exe)
    wanted = {int(part) for part in args.gpus.split(",") if part.strip()}
    devices = [device for device in all_devices if not wanted or device.ordinal in wanted]
    if not devices:
        raise ValueError("No GPUs selected")

    if args.study == "genome":
        report = run_genome_study(
            args.exe, devices, repeats=args.repeats, work_dir=args.work_dir,
            interval=args.interval, seed=args.seed, max_util=args.max_util,
            min_ratio=args.min_ratio,
        )
    else:
        levels = [float(part) for part in args.levels.split(",") if part.strip()]
        report = run_power_study(
            args.exe, devices, blocks=args.blocks,
            sweeps_per_block=args.sweeps_per_block, levels=levels,
            work_dir=args.work_dir, interval=args.interval, seed=args.seed,
            max_util=args.max_util,
        )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    out = args.work_dir / f"ab_{args.study}_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Saved %s study report to %s", args.study, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
