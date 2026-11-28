"""Tune the Evo GEMM tile order and FP32 promotion interval on one CUDA GPU.

The evolutionary search starts with a deterministic Halton sample. Exhaustive search
instead measures each compiled variant. Both select the fastest measured candidate
that passes the numerical check for the benchmark shape.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

LOGGER = logging.getLogger("rtx3080.evo_search")

SWIZZLE_CHOICES = [4, 8, 16]
PROMOTE_CHOICES = [4, 8]
PRIME_BASES = [2, 3, 5, 7, 11, 13]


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


@dataclass(frozen=True)
class KernelGenome:
    swizzle_m: int
    promote_tiles: int


@dataclass
class EvalResult:
    genome: KernelGenome
    tflops: float
    elapsed_ms: float
    max_abs_error: float
    passed: bool


def pci_location(address: str) -> tuple[int, int, int, int]:
    if not isinstance(address, str):
        raise ValueError("Expected a PCI bus address")
    bus_device, _, function = address.partition(".")
    parts = [int(part, 16) for part in bus_device.split(":")]
    if len(parts) == 2:
        parts.insert(0, 0)
    domain, bus, device = parts
    return domain, bus, device, int(function or "0", 16)


def evaluate_genome(
    exe_path: Path, genome: KernelGenome, work_dir: Path, device_pci: str | None = None
) -> EvalResult:
    report_path = work_dir / f"evo_eval_s{genome.swizzle_m}_p{genome.promote_tiles}.json"
    cmd = [
        str(exe_path),
        "--kernel",
        "evo-swizzle",
        "--evo-swizzle",
        str(genome.swizzle_m),
        "--evo-promote",
        str(genome.promote_tiles),
    ]
    if device_pci:
        cmd.extend(["--device-pci", device_pci])
    failed = EvalResult(genome=genome, tflops=0.0, elapsed_ms=1e9, max_abs_error=1e9, passed=False)
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        fresh = Path(tmp) / report_path.name
        proc = subprocess.run([*cmd, "--report", str(fresh)], capture_output=True, check=False)
        if not fresh.is_file():
            LOGGER.warning("Genome %s produced no report (rc=%d)", genome, proc.returncode)
            return failed
        raw = fresh.read_text(encoding="utf-8")
        fresh.replace(report_path)
    if proc.returncode != 0:
        LOGGER.warning("Genome %s failed execution (rc=%d)", genome, proc.returncode)
        return failed
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("benchmarks"), list):
            raise ValueError("Expected a benchmark report")
        if device_pci and pci_location(data["device"]["pci_bus_id"]) != pci_location(device_pci):
            LOGGER.warning("Genome %s ran on a different device than %s", genome, device_pci)
            return failed
    except (KeyError, TypeError, ValueError) as error:
        LOGGER.warning("Invalid kernel report for %s: %s", genome, error)
        return failed
    for bench in data.get("benchmarks", []):
        if "gemm_ampere_evo_swizzle" in bench["name"]:
            tflops = float(bench["throughput"])
            elapsed_ms = float(bench["elapsed_ms"])
            max_abs_error = float(bench["max_abs_error"])
            return EvalResult(
                genome=genome,
                tflops=tflops,
                elapsed_ms=elapsed_ms,
                max_abs_error=max_abs_error,
                passed=(
                    bench["passed"] is True
                    and math.isfinite(tflops) and tflops > 0
                    and math.isfinite(elapsed_ms) and elapsed_ms > 0
                    and math.isfinite(max_abs_error)
                ),
            )
    return failed


def run_evolution(
    exe_path: Path, work_dir: Path, generations: int, pop_size: int,
    *, device_pci: str | None = None, exhaustive: bool = False,
) -> dict[str, object]:
    if generations < 1 or pop_size < 1:
        raise ValueError("generations and population size must be positive")
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261128)
    cache: dict[KernelGenome, EvalResult] = {}

    # Prime-base low-discrepancy initial population for uniform search-space coverage
    population: list[KernelGenome] = []
    if exhaustive:
        population = [KernelGenome(s, p) for s, p in product(SWIZZLE_CHOICES, PROMOTE_CHOICES)]
        generations = 1
    else:
        for idx in range(1, pop_size + 1):
            u0 = radical_inverse(idx, PRIME_BASES[0])
            u1 = radical_inverse(idx, PRIME_BASES[1])
            population.append(KernelGenome(
                swizzle_m=SWIZZLE_CHOICES[int(u0 * len(SWIZZLE_CHOICES))],
                promote_tiles=PROMOTE_CHOICES[int(u1 * len(PROMOTE_CHOICES))],
            ))

    history: list[dict[str, object]] = []
    best: EvalResult | None = None

    for gen in range(generations):
        scored: list[EvalResult] = []
        for genome in population:
            if genome not in cache:
                cache[genome] = evaluate_genome(exe_path, genome, work_dir, device_pci)
            res = cache[genome]
            scored.append(res)
            if res.passed and (best is None or res.tflops > best.tflops):
                best = res

        scored.sort(key=lambda r: (r.passed, r.tflops), reverse=True)
        top = scored[0]
        LOGGER.info(
            "Gen %d/%d | best=(swizzle=%d, promote=%d) -> %.2f TFLOPS (%.4f ms, err=%.2e, pass=%s)",
            gen + 1,
            generations,
            top.genome.swizzle_m,
            top.genome.promote_tiles,
            top.tflops,
            top.elapsed_ms,
            top.max_abs_error,
            top.passed,
        )
        history.append(
            {
                "generation": gen + 1,
                "best_genome": asdict(top.genome),
                "best_tflops": top.tflops,
                "best_elapsed_ms": top.elapsed_ms,
                "best_max_abs_error": top.max_abs_error,
            }
        )

        if gen + 1 == generations:
            break
        # Elitism + crossover + mutation
        elites = [r.genome for r in scored[:2]]
        next_pop = list(elites)
        while len(next_pop) < pop_size:
            p1, p2 = rng.choice(elites), rng.choice(elites)
            sw = p1.swizzle_m if rng.random() < 0.5 else p2.swizzle_m
            pr = p1.promote_tiles if rng.random() < 0.5 else p2.promote_tiles
            if rng.random() < 0.35:
                sw = rng.choice(SWIZZLE_CHOICES)
            if rng.random() < 0.35:
                pr = rng.choice(PROMOTE_CHOICES)
            next_pop.append(KernelGenome(swizzle_m=sw, promote_tiles=pr))
        population = next_pop

    summary = {
        "device_pci": device_pci,
        "search": "exhaustive" if exhaustive else "evolution",
        "best": asdict(best) if best is not None else None,
        "evaluated_unique_genomes": [asdict(v) for v in cache.values()],
        "history": history,
    }
    out_json = work_dir / "evo_search_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Saved evolutionary search summary to %s", out_json)
    return summary


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description="Sakana-style evolutionary CUDA kernel tuner.")
    parser.add_argument(
        "--exe",
        type=Path,
        default=Path("build-cuda135/rtx3080_kernel_suite.exe"),
        help="Path to rtx3080_kernel_suite executable",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("build-cuda135/evo_search"),
        help="Directory for evolutionary evaluation artifacts",
    )
    parser.add_argument("--generations", type=int, default=3, help="Number of evolutionary generations")
    parser.add_argument("--pop-size", type=int, default=6, help="Population size per generation")
    parser.add_argument("--device-pci", help="PCI bus address passed to every CUDA trial")
    parser.add_argument("--exhaustive", action="store_true", help="Measure all six compiled variants once")
    args = parser.parse_args()

    if args.generations < 1 or args.pop_size < 1:
        parser.error("--generations and --pop-size must be positive")
    summary = run_evolution(
        args.exe, args.work_dir, args.generations, args.pop_size,
        device_pci=args.device_pci, exhaustive=args.exhaustive,
    )
    return 0 if summary["best"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
