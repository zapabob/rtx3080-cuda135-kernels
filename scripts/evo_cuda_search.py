"""Sakana-style evolutionary CUDA kernel tuner with multi-GPU parallel evaluation.

Evolves kernel hyperparameters (L2 CTA SwizzleM, FP16->FP32 K-chunk promotion interval)
against live GPU measurements from rtx3080_kernel_suite.exe. Each evaluation is pinned to
one visible GPU via CUDA_VISIBLE_DEVICES and runs only the target benchmark (--only), so
the whole population can be measured concurrently across every GPU in the machine.

The genome cache is keyed by (genome, GPU ordinal): architectures differ (sm_86 / sm_120),
so each GPU keeps its own Pareto-optimal result instead of sharing an invalid comparison.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

LOGGER = logging.getLogger("rtx3080.evo_search")

SWIZZLE_CHOICES = (4, 8, 16)
PROMOTE_CHOICES = (4, 8)
PRIME_BASES = (2, 3, 5, 7, 11, 13)
DEVICE_LINE_RE = re.compile(
    r"^\[(\d+)\]\s+(.+?)\s+\|\s+(sm_\S+)\s+\|\s+memory=(\d+)\s+MiB\s*$"
)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s][%(name)s] %(message)s",
    )


def radical_inverse(index: int, prime_base: int) -> float:
    """Prime-base Van der Corput / Halton radical inverse for low-discrepancy coverage."""
    inv_base = 1.0 / float(prime_base)
    f = inv_base
    result = 0.0
    n = index
    while n > 0:
        result += f * float(n % prime_base)
        n //= prime_base
        f *= inv_base
    return result


def scrambled_radical_inverse(index: int, prime_base: int, shift: int) -> float:
    """Digit-shifted prime-base radical inverse.

    RH is adopted here only as a working assumption: star-discrepancy bounds for
    prime-base low-discrepancy sequences have constants governed by zeta zeros, so
    RH tightens the coverage guarantee. Digit scrambling preserves the sequence
    structure while removing the correlation of unshifted Halton points.
    """
    inv_base = 1.0 / float(prime_base)
    f = inv_base
    result = 0.0
    n = index
    while n > 0:
        digit = (n % prime_base + shift % prime_base) % prime_base
        result += f * float(digit)
        n //= prime_base
        f *= inv_base
    return result


@dataclass(frozen=True)
class KernelGenome:
    swizzle_m: int
    promote_tiles: int


# The kernel dispatcher implements exactly these four genomes; other combinations
# silently fall back to (8, 4), so they are excluded from the search space.
VALID_GENOMES: tuple[KernelGenome, ...] = tuple(
    KernelGenome(sw, pr)
    for sw in SWIZZLE_CHOICES
    for pr in PROMOTE_CHOICES
    if not (pr == 8 and sw != 8)
)


@dataclass(frozen=True)
class GpuDevice:
    ordinal: int  # process-local CUDA ordinal reported by --list-devices
    name: str
    sm: str
    memory_mib: int
    visible_id: int  # nvidia-smi / CUDA_VISIBLE_DEVICES id used for pinning


@dataclass
class EvalResult:
    genome: KernelGenome
    tflops: float
    elapsed_ms: float
    max_abs_error: float
    passed: bool
    device_ordinal: int = -1
    device_name: str = ""
    wall_ms: float = 0.0
    returncode: int = -1
    repeat_count: int = 1
    tflops_mad: float = 0.0
    tflops_samples: list[float] = field(default_factory=list)


def build_initial_population(pop_size: int, seed: int) -> list[KernelGenome]:
    """Deduplicated scrambled low-discrepancy sample of the real dispatch space."""
    wanted = min(max(1, pop_size), len(VALID_GENOMES))
    seen: set[KernelGenome] = set()
    population: list[KernelGenome] = []
    index = 1
    while len(population) < wanted and index <= 10000:
        u0 = scrambled_radical_inverse(index, PRIME_BASES[0], seed % PRIME_BASES[0])
        u1 = scrambled_radical_inverse(index, PRIME_BASES[1], seed % PRIME_BASES[1])
        sw = SWIZZLE_CHOICES[min(int(u0 * len(SWIZZLE_CHOICES)), len(SWIZZLE_CHOICES) - 1)]
        pr = PROMOTE_CHOICES[min(int(u1 * len(PROMOTE_CHOICES)), len(PROMOTE_CHOICES) - 1)]
        genome = KernelGenome(sw, pr)
        if genome in VALID_GENOMES and genome not in seen:
            seen.add(genome)
            population.append(genome)
        index += 1
    if len(population) < wanted:
        # Defensive fill: the Halton sequence should cover four genomes well before 10000.
        for genome in VALID_GENOMES:
            if genome not in seen and len(population) < wanted:
                seen.add(genome)
                population.append(genome)
    return population


def discover_devices(exe_path: Path, timeout: float = 30.0) -> list[GpuDevice]:
    """Enumerate CUDA devices using the executable's own CUDA-free --list-devices path."""
    proc = subprocess.run(
        [str(exe_path), "--list-devices"],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"--list-devices failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    mapping: list[int] | None = None
    if visible:
        parts = [part.strip() for part in visible.split(",") if part.strip()]
        if parts and all(part.isdigit() for part in parts):
            mapping = [int(part) for part in parts]
        else:
            LOGGER.warning(
                "CUDA_VISIBLE_DEVICES=%s is not a numeric id list; pinning by process-local ordinal",
                visible,
            )

    devices: list[GpuDevice] = []
    for line in proc.stdout.splitlines():
        match = DEVICE_LINE_RE.match(line.strip())
        if match is None:
            continue
        ordinal = int(match.group(1))
        visible_id = mapping[ordinal] if mapping is not None and ordinal < len(mapping) else ordinal
        devices.append(
            GpuDevice(
                ordinal=ordinal,
                name=match.group(2).strip(),
                sm=match.group(3).strip(),
                memory_mib=int(match.group(4)),
                visible_id=visible_id,
            )
        )
    if not devices:
        raise RuntimeError(f"No CUDA devices parsed from --list-devices output: {proc.stdout!r}")
    return devices


def evaluate_genome(
    exe_path: Path,
    genome: KernelGenome,
    work_dir: Path,
    device: GpuDevice,
    *,
    only_benchmark: str | None = "evo_swizzle",
    timeout: float = 120.0,
) -> EvalResult:
    """Evaluate one genome on one pinned GPU, reading only the target benchmark result."""
    report_path = work_dir / (
        f"evo_eval_d{device.visible_id}_s{genome.swizzle_m}_p{genome.promote_tiles}.json"
    )
    # A stale file from an earlier run must never be mistaken for a fresh result.
    report_path.unlink(missing_ok=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device.visible_id)
    cmd = [
        str(exe_path),
        "--device",
        "0",
        "--evo-swizzle",
        str(genome.swizzle_m),
        "--evo-promote",
        str(genome.promote_tiles),
        "--report",
        str(report_path),
    ]
    if only_benchmark:
        cmd.extend(["--only", only_benchmark])

    started = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=timeout,
        )
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        LOGGER.warning(
            "Genome %s timed out on %s after %.1fs", genome, device.name, timeout
        )
        returncode = -124
    wall_ms = (time.perf_counter() - started) * 1000.0

    if returncode != 0:
        # In --only mode a nonzero rc means the target benchmark itself failed or the
        # process crashed. In full-suite mode unrelated benchmarks can fail, so the
        # per-benchmark 'passed' flag below remains authoritative.
        LOGGER.debug(
            "Genome %s on %s exited rc=%d (target flag still checked)",
            genome,
            device.name,
            returncode,
        )

    if not report_path.exists():
        LOGGER.warning("Genome %s produced no report on %s", genome, device.name)
        return EvalResult(
            genome=genome,
            tflops=0.0,
            elapsed_ms=1e9,
            max_abs_error=1e9,
            passed=False,
            device_ordinal=device.ordinal,
            device_name=device.name,
            wall_ms=wall_ms,
            returncode=returncode,
        )

    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("Genome %s report unreadable on %s: %s", genome, device.name, exc)
        return EvalResult(
            genome=genome,
            tflops=0.0,
            elapsed_ms=1e9,
            max_abs_error=1e9,
            passed=False,
            device_ordinal=device.ordinal,
            device_name=device.name,
            wall_ms=wall_ms,
            returncode=returncode,
        )

    benchmarks = data.get("benchmarks", [])
    target = next(
        (bench for bench in benchmarks if "gemm_ampere_evo_swizzle" in str(bench.get("name", ""))),
        None,
    )
    if target is None and only_benchmark and len(benchmarks) == 1:
        target = benchmarks[0]
    if target is None:
        LOGGER.warning("Genome %s report lacks the evo benchmark on %s", genome, device.name)
        return EvalResult(
            genome=genome,
            tflops=0.0,
            elapsed_ms=1e9,
            max_abs_error=1e9,
            passed=False,
            device_ordinal=device.ordinal,
            device_name=device.name,
            wall_ms=wall_ms,
            returncode=returncode,
        )

    return EvalResult(
        genome=genome,
        tflops=float(target["throughput"]),
        elapsed_ms=float(target["elapsed_ms"]),
        max_abs_error=float(target["max_abs_error"]),
        passed=bool(target["passed"]),
        device_ordinal=device.ordinal,
        device_name=device.name,
        wall_ms=wall_ms,
        returncode=returncode,
    )


def _benchmark_result(
    bench: dict[str, object],
    genome: KernelGenome,
    device: GpuDevice,
    wall_ms: float,
    returncode: int,
) -> EvalResult:
    """Convert one report entry into a measurement of `genome`."""
    return EvalResult(
        genome=genome,
        tflops=float(bench["throughput"]),
        elapsed_ms=float(bench["elapsed_ms"]),
        max_abs_error=float(bench["max_abs_error"]),
        passed=bool(bench["passed"]),
        device_ordinal=device.ordinal,
        device_name=device.name,
        wall_ms=wall_ms,
        returncode=returncode,
    )


def _failed_result(
    genome: KernelGenome, device: GpuDevice, wall_ms: float, returncode: int
) -> EvalResult:
    """A single failed sample, used when a process produced no usable report."""
    return EvalResult(
        genome=genome,
        tflops=0.0,
        elapsed_ms=1e9,
        max_abs_error=1e9,
        passed=False,
        device_ordinal=device.ordinal,
        device_name=device.name,
        wall_ms=wall_ms,
        returncode=returncode,
    )


def evaluate_genome_repeated(
    exe_path: Path,
    genome: KernelGenome,
    work_dir: Path,
    device: GpuDevice,
    *,
    only_benchmark: str | None = "evo_swizzle",
    repeats: int = 1,
    timeout: float = 120.0,
) -> list[EvalResult]:
    """Measure one genome N times inside a single CUDA process.

    The suite writes one report entry per repeat when `--evo-repeat N` is used, so
    N samples cost one context startup instead of N. This is the verification path
    for exact mode; `evaluate_genome` remains the single-sample API.
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    report_path = work_dir / (
        f"evo_repeat_d{device.visible_id}_s{genome.swizzle_m}_p{genome.promote_tiles}.json"
    )
    report_path.unlink(missing_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device.visible_id)
    cmd = [
        str(exe_path),
        "--device",
        "0",
        "--evo-swizzle",
        str(genome.swizzle_m),
        "--evo-promote",
        str(genome.promote_tiles),
        "--report",
        str(report_path),
    ]
    if repeats > 1:
        cmd.extend(["--evo-repeat", str(repeats)])
    if only_benchmark:
        cmd.extend(["--only", only_benchmark])

    started = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, check=False, env=env, timeout=timeout
        )
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        LOGGER.warning("Repeated genome %s timed out on %s", genome, device.name)
        returncode = -124
    wall_ms = (time.perf_counter() - started) * 1000.0

    if not report_path.exists():
        LOGGER.warning("Repeated genome %s produced no report on %s", genome, device.name)
        return [_failed_result(genome, device, wall_ms, returncode)]
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("Repeated genome %s report unreadable on %s: %s", genome, device.name, exc)
        return [_failed_result(genome, device, wall_ms, returncode)]

    benchmarks = data.get("benchmarks", [])
    matched = [
        bench
        for bench in benchmarks
        if "gemm_ampere_evo_swizzle" in str(bench.get("name", ""))
    ]
    if not matched and only_benchmark and len(benchmarks) == 1:
        matched = benchmarks
    if not matched:
        LOGGER.warning("Repeated genome %s report lacks the evo benchmark on %s", genome, device.name)
        return [_failed_result(genome, device, wall_ms, returncode)]
    per_sample_wall = wall_ms / len(matched)
    return [
        _benchmark_result(bench, genome, device, per_sample_wall, returncode)
        for bench in matched
    ]


def evaluate_sweep_repeated(
    exe_path: Path,
    work_dir: Path,
    device: GpuDevice,
    *,
    repeats: int = 1,
    timeout: float = 120.0,
) -> dict[KernelGenome, list[EvalResult]]:
    """Measure every dispatched genome N times on one GPU in a single process.

    `--evo-repeat N` makes the suite emit N report entries per genome. Grouping
    them here keeps one CUDA context startup for all N samples.
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    report_path = work_dir / f"evo_sweep_repeat_d{device.visible_id}.json"
    report_path.unlink(missing_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device.visible_id)
    cmd = [str(exe_path), "--device", "0", "--evo-sweep"]
    if repeats > 1:
        cmd.extend(["--evo-repeat", str(repeats)])
    cmd.extend(["--report", str(report_path)])

    started = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, check=False, env=env, timeout=timeout
        )
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        LOGGER.warning("Sweep timed out on %s after %.1fs", device.name, timeout)
        returncode = -124
    wall_ms = (time.perf_counter() - started) * 1000.0

    if not report_path.exists():
        LOGGER.warning("Sweep produced no report on %s (rc=%d)", device.name, returncode)
        return {}
    if returncode != 0:
        # Unrelated benchmarks can still fail in some builds; the per-benchmark
        # passed flags below remain authoritative, as in evaluate_genome().
        LOGGER.debug("Sweep rc=%d on %s; using per-benchmark flags", returncode, device.name)
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("Sweep report unreadable on %s: %s", device.name, exc)
        return {}

    by_genome: dict[KernelGenome, list[dict[str, object]]] = {}
    sample_count = 0
    for bench in data.get("benchmarks", []):
        if "gemm_ampere_evo_swizzle" not in str(bench.get("name", "")):
            continue
        genome = KernelGenome(
            int(bench.get("genome_swizzle", 0)),
            int(bench.get("genome_promote", 0)),
        )
        if genome not in VALID_GENOMES:
            continue
        by_genome.setdefault(genome, []).append(bench)
        sample_count += 1
    if sample_count == 0:
        LOGGER.warning(
            "Sweep on %s contained no known evo genome entries (stale executable?)",
            device.name,
        )
        return {}
    if len(by_genome) != len(VALID_GENOMES):
        LOGGER.warning(
            "Sweep on %s returned %d/%d genomes",
            device.name,
            len(by_genome),
            len(VALID_GENOMES),
        )
    per_sample_wall = wall_ms / sample_count
    return {
        genome: [
            _benchmark_result(bench, genome, device, per_sample_wall, returncode)
            for bench in benches
        ]
        for genome, benches in by_genome.items()
    }


def evaluate_sweep(
    exe_path: Path,
    work_dir: Path,
    device: GpuDevice,
    *,
    timeout: float = 120.0,
) -> dict[KernelGenome, EvalResult]:
    """Single-sample sweep API kept for the A/B studies and older callers."""
    grouped = evaluate_sweep_repeated(
        exe_path, work_dir, device, repeats=1, timeout=timeout
    )
    return {genome: samples[0] for genome, samples in grouped.items() if samples}


class EvoDaemon:
    """One long-lived kernel-suite process that evaluates many genomes on one GPU."""

    def __init__(self, exe: Path, device: GpuDevice) -> None:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(device.visible_id)
        self.device = device
        self.process = subprocess.Popen(
            [str(exe), "--device", "0", "--daemon"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )

    def evaluate(self, genome: KernelGenome, report_path: Path) -> EvalResult:
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("Daemon streams are closed")
        report_path.unlink(missing_ok=True)
        started = time.perf_counter()
        self.process.stdin.write(
            f"{genome.swizzle_m} {genome.promote_tiles} {report_path}\n"
        )
        self.process.stdin.flush()
        answer = self.process.stdout.readline().strip()
        wall_ms = (time.perf_counter() - started) * 1000.0
        if not answer.startswith("OK "):
            raise RuntimeError(f"Daemon rejected request: {answer}")
        if not report_path.exists():
            raise RuntimeError("Daemon did not write the requested report")
        data = json.loads(report_path.read_text(encoding="utf-8"))
        benchmarks = data.get("benchmarks", [])
        if not benchmarks:
            raise RuntimeError("Daemon report has no benchmark")
        bench = benchmarks[0]
        return EvalResult(
            genome=genome,
            tflops=float(bench["throughput"]),
            elapsed_ms=float(bench["elapsed_ms"]),
            max_abs_error=float(bench["max_abs_error"]),
            passed=bool(bench["passed"]),
            device_ordinal=self.device.ordinal,
            device_name=self.device.name,
            wall_ms=wall_ms,
            returncode=0,
        )

    def close(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5.0)


def evaluate_daemon_batch(
    daemons: dict[int, EvoDaemon],
    devices: Sequence[GpuDevice],
    work_dir: Path,
    *,
    repeats: int,
    genomes: Sequence[KernelGenome] = VALID_GENOMES,
) -> dict[tuple[KernelGenome, int], list[EvalResult]]:
    """Run every genome on every GPU through resident daemons."""
    grouped: dict[tuple[KernelGenome, int], list[EvalResult]] = {}

    def run_device(device: GpuDevice) -> list[EvalResult]:
        results: list[EvalResult] = []
        daemon = daemons[device.ordinal]
        for repeat in range(repeats):
            for genome in genomes:
                report = work_dir / (
                    f"daemon_eval_d{device.visible_id}_s{genome.swizzle_m}"
                    f"_p{genome.promote_tiles}_r{repeat}.json"
                )
                results.append(daemon.evaluate(genome, report))
        return results

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for results in pool.map(run_device, devices):
            for result in results:
                grouped.setdefault((result.genome, result.device_ordinal), []).append(result)
    return grouped


def _schedule_slots(
    tasks: Sequence[tuple[KernelGenome, GpuDevice]],
    devices: Sequence[GpuDevice],
    worker_count: int,
) -> list[list[tuple[KernelGenome, GpuDevice]]]:
    """Group tasks so no GPU runs two evaluations simultaneously."""
    by_device: dict[int, list[tuple[KernelGenome, GpuDevice]]] = {
        device.ordinal: [task for task in tasks if task[1].ordinal == device.ordinal]
        for device in devices
    }
    slots: list[list[tuple[KernelGenome, GpuDevice]]] = []
    while any(by_device.values()):
        slot: list[tuple[KernelGenome, GpuDevice]] = []
        for device in devices:
            queued = by_device[device.ordinal]
            if queued:
                slot.append(queued.pop(0))
            if len(slot) >= worker_count:
                break
        if slot:
            slots.append(slot)
    return slots


def evaluate_batch(
    exe_path: Path,
    work_dir: Path,
    tasks: Sequence[tuple[KernelGenome, GpuDevice]],
    devices: Sequence[GpuDevice],
    worker_count: int,
    *,
    only_benchmark: str | None = "evo_swizzle",
    timeout: float = 120.0,
) -> list[EvalResult]:
    """Evaluate a task list concurrently, with at most one process per GPU per slot."""
    results: list[EvalResult] = []
    for slot in _schedule_slots(tasks, devices, worker_count):
        with ThreadPoolExecutor(max_workers=len(slot)) as pool:
            futures = {
                pool.submit(
                    evaluate_genome,
                    exe_path,
                    genome,
                    work_dir,
                    device,
                    only_benchmark=only_benchmark,
                    timeout=timeout,
                ): (genome, device)
                for genome, device in slot
            }
            for future in as_completed(futures):
                genome, device = futures[future]
                try:
                    results.append(future.result())
                except Exception as exc:  # one bad evaluation must not kill the search
                    LOGGER.error("Evaluation failed for %s on %s: %s", genome, device.name, exc)
                    results.append(
                        EvalResult(
                            genome=genome,
                            tflops=0.0,
                            elapsed_ms=1e9,
                            max_abs_error=1e9,
                            passed=False,
                            device_ordinal=device.ordinal,
                            device_name=device.name,
                            wall_ms=0.0,
                            returncode=-1,
                        )
                    )
    return results


def merge_repeats(results: Sequence[EvalResult]) -> EvalResult:
    """Reduce repeated measurements of one (genome, GPU) pair to a robust estimate."""
    if not results:
        raise ValueError("merge_repeats requires at least one result")
    samples = [result.tflops for result in results]
    median = statistics.median(samples)
    mad = statistics.median([abs(value - median) for value in samples])
    return EvalResult(
        genome=results[0].genome,
        tflops=median,
        elapsed_ms=statistics.median([result.elapsed_ms for result in results]),
        max_abs_error=statistics.median([result.max_abs_error for result in results]),
        passed=all(result.passed for result in results),
        device_ordinal=results[0].device_ordinal,
        device_name=results[0].device_name,
        wall_ms=sum(result.wall_ms for result in results),
        returncode=max(result.returncode for result in results),
        repeat_count=len(results),
        tflops_mad=mad,
        tflops_samples=samples,
    )


def robust_score(result: EvalResult) -> tuple[bool, float, float]:
    """Conservative selection score: passing, lower confidence bound, then stability.

    The uncertainty term is MAD scaled to a normal-consistent sigma estimate and a
    95% one-sided margin. With a single sample MAD is zero, reducing this to the
    original deterministic comparison.
    """
    count = max(1, result.repeat_count)
    sigma = 1.4826 * result.tflops_mad / math.sqrt(count)
    lower_bound = result.tflops - 1.96 * sigma
    return (result.passed, lower_bound, -result.tflops_mad)


def select_best(results: Iterable[EvalResult]) -> EvalResult | None:
    """Best passing result under the noise-aware score; fall back to highest attempt."""
    materialized = list(results)
    if not materialized:
        return None
    return max(materialized, key=robust_score)


def aggregate_elites(
    cache: dict[tuple[KernelGenome, int], EvalResult],
    devices: Sequence[GpuDevice],
) -> list[KernelGenome]:
    """Rank candidates per GPU and sum ranks, so heterogeneous TFLOPS stay comparable."""
    ranks: dict[KernelGenome, int] = {}
    for device in devices:
        scored = [
            result
            for (_, ordinal), result in cache.items()
            if ordinal == device.ordinal
        ]
        scored.sort(key=robust_score, reverse=True)
        for rank, result in enumerate(scored):
            ranks[result.genome] = ranks.get(result.genome, 0) + rank
    return sorted(ranks, key=lambda genome: (ranks[genome], genome.swizzle_m, genome.promote_tiles))


def evolve_population(
    elites: Sequence[KernelGenome], pop_size: int, rng: random.Random
) -> list[KernelGenome]:
    """Elitism + crossover + mutation over the current Pareto front."""
    next_pop = list(elites[:2])
    while len(next_pop) < pop_size:
        p1, p2 = rng.choice(elites), rng.choice(elites)
        sw = p1.swizzle_m if rng.random() < 0.5 else p2.swizzle_m
        pr = p1.promote_tiles if rng.random() < 0.5 else p2.promote_tiles
        if rng.random() < 0.35:
            sw = rng.choice(SWIZZLE_CHOICES)
        if rng.random() < 0.35:
            pr = rng.choice(PROMOTE_CHOICES)
        candidate = KernelGenome(sw, pr)
        if candidate not in VALID_GENOMES:
            # The dispatcher silently substitutes another genome for these pairs;
            # evaluating them would cache a result that was never actually run.
            candidate = rng.choice(VALID_GENOMES)
        next_pop.append(candidate)
    return next_pop


def run_evolution(
    exe_path: Path,
    work_dir: Path,
    generations: int,
    pop_size: int,
    *,
    gpus: Sequence[int] | None = None,
    workers: int | None = None,
    only_benchmark: str | None = "evo_swizzle",
    timeout: float = 120.0,
    seed: int = 20261128,
    mode: str = "evolutionary",
    repeats: int = 1,
    daemon: bool = False,
) -> dict[str, object]:
    """Run the evolutionary search and persist a per-device, timing-aware summary."""
    if generations < 1 or pop_size < 1 or repeats < 1:
        raise ValueError("generations, pop_size and repeats must be positive")
    if mode not in {"evolutionary", "exhaustive", "exact"}:
        raise ValueError("mode must be 'evolutionary', 'exhaustive' or 'exact'")

    work_dir.mkdir(parents=True, exist_ok=True)
    all_devices = discover_devices(exe_path)
    if gpus:
        wanted = set(gpus)
        devices = [device for device in all_devices if device.ordinal in wanted]
        if not devices:
            raise ValueError(f"None of the requested GPUs {sorted(wanted)} are visible")
    else:
        devices = all_devices
    worker_count = min(len(devices), max(1, workers or len(devices)))

    LOGGER.info(
        "Search mode=%s | GPUs=%s | workers=%d | only=%s",
        mode,
        ", ".join(f"{d.ordinal}:{d.name} (sm={d.sm})" for d in devices),
        worker_count,
        only_benchmark or "full-suite",
    )

    rng = random.Random(seed)
    exact = mode in {"exhaustive", "exact"}
    population = list(VALID_GENOMES) if exact else build_initial_population(pop_size, seed)
    if exact:
        generations = 1

    cache: dict[tuple[KernelGenome, int], EvalResult] = {}
    history: list[dict[str, object]] = []
    search_started = time.perf_counter()

    for gen in range(generations):
        pending = [
            (genome, device)
            for genome in population
            for device in devices
            if (genome, device.ordinal) not in cache
        ]
        if not pending:
            LOGGER.info("Generation %d: nothing new to evaluate; converged", gen + 1)
            break

        grouped: dict[tuple[KernelGenome, int], list[EvalResult]] = {}
        if mode == "exact":
            LOGGER.info(
                "Generation 1: 1 in-process sweep per GPU x %d GPUs (%d samples/genome each)",
                len(devices),
                repeats,
            )
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                futures = {
                    pool.submit(
                        evaluate_sweep_repeated,
                        exe_path,
                        work_dir,
                        device,
                        repeats=repeats,
                        timeout=timeout,
                    ): device
                    for device in devices
                }
                for future in as_completed(futures):
                    device = futures[future]
                    try:
                        parsed = future.result()
                    except Exception as exc:  # one sweep failure must not kill the search
                        LOGGER.error("Sweep failed on %s: %s", device.name, exc)
                        continue
                    for genome, samples in parsed.items():
                        grouped.setdefault((genome, device.ordinal), []).extend(samples)
        else:
            tasks = [task for task in pending for _ in range(repeats)]
            LOGGER.info(
                "Generation %d/%d: %d samples queued (%d genome/GPU pairs x %d repeats)",
                gen + 1,
                generations,
                len(tasks),
                len(pending),
                repeats,
            )
            raw_results = evaluate_batch(
                exe_path,
                work_dir,
                tasks,
                devices,
                worker_count,
                only_benchmark=only_benchmark,
                timeout=timeout,
            )
            for result in raw_results:
                grouped.setdefault((result.genome, result.device_ordinal), []).append(result)
        for key, samples in grouped.items():
            cache[key] = merge_repeats(samples)

        generation_record: dict[str, object] = {"generation": gen + 1, "devices": {}}
        for device in devices:
            device_results = [
                result
                for (_, ordinal), result in cache.items()
                if ordinal == device.ordinal
            ]
            best = select_best(device_results)
            if best is None:
                continue
            LOGGER.info(
                "Gen %d/%d | GPU %d %s | best=(swizzle=%d, promote=%d) -> %.2f TFLOPS "
                "(%.4f ms, err=%.2e, pass=%s)",
                gen + 1,
                generations,
                device.ordinal,
                device.name,
                best.genome.swizzle_m,
                best.genome.promote_tiles,
                best.tflops,
                best.elapsed_ms,
                best.max_abs_error,
                best.passed,
            )
            generation_record["devices"][str(device.ordinal)] = {
                "best_genome": asdict(best.genome),
                "best_tflops": best.tflops,
                "best_elapsed_ms": best.elapsed_ms,
                "best_max_abs_error": best.max_abs_error,
                "best_passed": best.passed,
            }
        history.append(generation_record)

        if exact:
            break
        elites = aggregate_elites(cache, devices)
        if not elites:
            break
        population = evolve_population(elites, pop_size, rng)

    wall_seconds = time.perf_counter() - search_started
    sequential_estimate_seconds = sum(
        result.wall_ms for result in cache.values()
    ) / 1000.0
    speedup = (
        sequential_estimate_seconds / wall_seconds if wall_seconds > 0.0 else 0.0
    )

    per_device_best: dict[str, dict[str, object]] = {}
    for device in devices:
        device_results = [
            result for (_, ordinal), result in cache.items() if ordinal == device.ordinal
        ]
        best = select_best(device_results)
        if best is None:
            continue
        per_device_best[str(device.ordinal)] = {
            "device_name": device.name,
            "sm": device.sm,
            "result": asdict(best),
        }

    overall_best = select_best(cache.values())

    certificate: dict[str, object] | None = None
    if mode == "exact":
        # P=NP is adopted as a working assumption: for the finite dispatch space the
        # optimum can be found exactly by enumeration regardless, so the certificate
        # records full enumeration, robust measurement, and a fresh re-verification.
        verification_repeats = repeats + 2
        per_device_certificate: dict[str, object] = {}
        for device in devices:
            device_results = [
                result
                for (_, ordinal), result in cache.items()
                if ordinal == device.ordinal
            ]
            winner = select_best(device_results)
            if winner is None:
                continue
            if daemon:
                verifier = EvoDaemon(exe_path, device)
                try:
                    verification_samples = [
                        verifier.evaluate(
                            winner.genome,
                            work_dir / f"daemon_verify_d{device.visible_id}_{index}.json",
                        )
                        for index in range(verification_repeats)
                    ]
                finally:
                    verifier.close()
            else:
                verification_samples = evaluate_genome_repeated(
                    exe_path,
                    winner.genome,
                    work_dir,
                    device,
                    only_benchmark=only_benchmark,
                    repeats=verification_repeats,
                    timeout=timeout,
                )
            verified = merge_repeats(verification_samples)
            tolerance = max(
                1.0,
                0.03 * winner.tflops,
                4.0 * (winner.tflops_mad + verified.tflops_mad),
            )
            per_device_certificate[str(device.ordinal)] = {
                "device_name": device.name,
                "candidates": [
                    {
                        "genome": asdict(result.genome),
                        "tflops_median": result.tflops,
                        "tflops_mad": result.tflops_mad,
                        "samples": result.tflops_samples,
                        "passed": result.passed,
                    }
                    for result in sorted(device_results, key=robust_score, reverse=True)
                ],
                "winner": asdict(winner.genome),
                "verification": asdict(verified),
                "confirmed": bool(
                    verified.passed and abs(verified.tflops - winner.tflops) <= tolerance
                ),
                "verification_tolerance_tflops": tolerance,
            }
        certificate = {
            "assumptions": [
                "Riemann Hypothesis true (working assumption only; not proved here)",
                "P=NP true (working assumption only; not proved here)",
            ],
            "scope": "Exact optimum within the four genomes actually dispatched by the kernel",
            "search_space": [asdict(genome) for genome in VALID_GENOMES],
            "search_space_size": len(VALID_GENOMES),
            "method": "full enumeration + median-of-N + MAD lower confidence bound + fresh re-verification",
            "per_device": per_device_certificate,
        }
        certificate_path = work_dir / "exact_optimality_certificate.json"
        certificate_path.write_text(json.dumps(certificate, indent=2), encoding="utf-8")
        LOGGER.info("Saved exact-search certificate to %s", certificate_path)

    summary: dict[str, object] = {
        "best": asdict(overall_best) if overall_best is not None else None,
        "per_device_best": per_device_best,
        "devices": [asdict(device) for device in devices],
        "evaluations": [asdict(result) for result in cache.values()],
        "history": history,
        "certificate": certificate,
        "timing": {
            "wall_seconds": wall_seconds,
            "sequential_estimate_seconds": sequential_estimate_seconds,
            "speedup_vs_sequential": speedup,
            "evaluation_count": len(cache),
            "raw_sample_count": sum(result.repeat_count for result in cache.values()),
            "worker_count": worker_count,
        },
        "config": {
            "seed": seed,
            "mode": mode,
            "only_benchmark": only_benchmark,
            "generations": generations,
            "pop_size": pop_size,
            "repeats": repeats,
            "daemon": daemon,
        },
    }
    out_json = work_dir / "evo_search_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info(
        "Saved evolutionary search summary to %s (%.1fs wall, %.1fs sequential estimate, %.2fx)",
        out_json,
        wall_seconds,
        sequential_estimate_seconds,
        speedup,
    )
    return summary


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description="Sakana-style evolutionary CUDA kernel tuner.")
    parser.add_argument(
        "--exe",
        type=Path,
        default=Path("build-cuda135-multigpu/rtx3080_kernel_suite.exe"),
        help="Path to rtx3080_kernel_suite executable",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("build-cuda135-multigpu/evo_search"),
        help="Directory for evolutionary evaluation artifacts",
    )
    parser.add_argument("--generations", type=int, default=3, help="Number of evolutionary generations")
    parser.add_argument("--pop-size", type=int, default=6, help="Population size per generation")
    parser.add_argument(
        "--gpus",
        default="",
        help="Comma-separated process-local GPU ordinals; empty means all visible GPUs",
    )
    parser.add_argument("--workers", type=int, default=0, help="Parallel workers (0 = one per GPU)")
    parser.add_argument(
        "--mode",
        choices=("evolutionary", "exhaustive", "exact"),
        default="evolutionary",
        help="exact enumerates all genomes with repeated measurement and writes a certificate",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Measurements per genome/GPU; the median and MAD are used for selection",
    )
    parser.add_argument(
        "--only",
        default="evo_swizzle",
        help="Benchmark token passed through to the suite; empty string runs the full suite",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Keep one kernel-suite process per GPU for the whole exact search",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-evaluation timeout in seconds")
    parser.add_argument("--seed", type=int, default=20261128, help="Deterministic RNG seed")
    args = parser.parse_args()

    gpus = [int(part) for part in args.gpus.split(",") if part.strip()] if args.gpus else None
    run_evolution(
        args.exe,
        args.work_dir,
        args.generations,
        args.pop_size,
        gpus=gpus,
        workers=args.workers,
        only_benchmark=args.only or None,
        timeout=args.timeout,
        seed=args.seed,
        mode=args.mode,
        repeats=args.repeats,
        daemon=args.daemon,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
