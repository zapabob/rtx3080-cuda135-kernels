"""CPU-only tests for the multi-GPU evolutionary tuner (no CUDA required)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = REPO_ROOT / "scripts" / "evo_cuda_search.py"
_SPEC = importlib.util.spec_from_file_location("evo_cuda_search", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
evo = importlib.util.module_from_spec(_SPEC)
sys.modules["evo_cuda_search"] = evo
_SPEC.loader.exec_module(evo)


def _device(ordinal: int = 0, name: str = "GPU") -> evo.GpuDevice:
    return evo.GpuDevice(
        ordinal=ordinal, name=name, sm="sm_86", memory_mib=10240, visible_id=ordinal
    )


def test_radical_inverse() -> None:
    assert evo.radical_inverse(1, 2) == 0.5
    assert evo.radical_inverse(2, 2) == 0.25
    assert evo.radical_inverse(3, 2) == 0.75


def test_initial_population_is_unique_and_deterministic() -> None:
    population = evo.build_initial_population(16, 20261128)
    assert len(population) == len(evo.VALID_GENOMES)
    assert set(population) == set(evo.VALID_GENOMES)
    assert population == evo.build_initial_population(16, 20261128)


def test_schedule_slots_never_share_a_gpu() -> None:
    devices = [_device(index) for index in range(3)]
    tasks = [
        (genome, device)
        for genome in evo.VALID_GENOMES[:2]
        for device in devices
    ]
    slots = evo._schedule_slots(tasks, devices, 2)
    assert sum(len(slot) for slot in slots) == len(tasks)
    for slot in slots:
        assert len(slot) <= 2
        assert len({task[1].ordinal for task in slot}) == len(slot)


def _fake_run(report: dict[str, object], *, returncode: int = 0):
    def fake_subprocess_run(cmd, **kwargs):
        report_path = Path(cmd[cmd.index("--report") + 1])
        report_path.write_text(json.dumps(report), encoding="utf-8")
        return types.SimpleNamespace(returncode=returncode, stdout="", stderr="")

    return fake_subprocess_run


def test_evaluate_genome_reads_target_and_pins_gpu(monkeypatch, tmp_path) -> None:
    report = {
        "benchmarks": [
            {
                "name": "gemm_ampere_evo_swizzle (tuned)",
                "throughput": 72.5,
                "elapsed_ms": 0.23,
                "max_abs_error": 1e-4,
                "passed": True,
            }
        ]
    }
    captured: dict[str, object] = {}

    def fake_subprocess_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        report_path = Path(cmd[cmd.index("--report") + 1])
        report_path.write_text(json.dumps(report), encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(evo.subprocess, "run", fake_subprocess_run)
    result = evo.evaluate_genome(
        Path("fake.exe"),
        evo.KernelGenome(8, 8),
        tmp_path,
        _device(1, "RTX 3080"),
        only_benchmark="evo_swizzle",
    )
    assert result.passed and result.tflops == 72.5
    assert result.device_ordinal == 1 and result.returncode == 0
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert captured["cmd"][captured["cmd"].index("--only") + 1] == "evo_swizzle"
    assert captured["cmd"][captured["cmd"].index("--device") + 1] == "0"


def test_unrelated_benchmark_failure_does_not_reject_target(monkeypatch, tmp_path) -> None:
    report = {
        "benchmarks": [
            {"name": "unrelated_failing_kernel", "passed": False},
            {
                "name": "gemm_ampere_evo_swizzle (tuned)",
                "throughput": 60.0,
                "elapsed_ms": 0.3,
                "max_abs_error": 0.0,
                "passed": True,
            },
        ]
    }
    monkeypatch.setattr(evo.subprocess, "run", _fake_run(report, returncode=1))
    result = evo.evaluate_genome(
        Path("fake.exe"), evo.KernelGenome(4, 4), tmp_path, _device(), only_benchmark=None
    )
    assert result.passed and result.tflops == 60.0 and result.returncode == 1


def test_missing_report_is_a_failure(monkeypatch, tmp_path) -> None:
    def no_report(cmd, **kwargs):
        return types.SimpleNamespace(returncode=1, stdout="", stderr="crash")

    monkeypatch.setattr(evo.subprocess, "run", no_report)
    result = evo.evaluate_genome(
        Path("fake.exe"), evo.KernelGenome(8, 4), tmp_path, _device()
    )
    assert not result.passed and result.tflops == 0.0


def test_evaluate_sweep_parses_all_genomes(monkeypatch, tmp_path) -> None:
    report = {
        "benchmarks": [
            {
                "name": "gemm_ampere_evo_swizzle (swept)",
                "genome_swizzle": sw,
                "genome_promote": pr,
                "throughput": 50.0 + sw,
                "elapsed_ms": 0.2,
                "max_abs_error": 0.0,
                "passed": True,
            }
            for sw, pr in ((4, 4), (8, 4), (8, 8), (16, 4))
        ]
    }
    monkeypatch.setattr(evo.subprocess, "run", _fake_run(report))
    parsed = evo.evaluate_sweep(Path("fake.exe"), tmp_path, _device())
    assert set(parsed) == set(evo.VALID_GENOMES)
    assert parsed[evo.KernelGenome(8, 4)].tflops == 58.0


def test_evaluate_sweep_repeated_collects_all_samples(monkeypatch, tmp_path) -> None:
    report = {
        "benchmarks": [
            {
                "name": "gemm_ampere_evo_swizzle (swept)",
                "genome_swizzle": sw,
                "genome_promote": pr,
                "throughput": 50.0 + sw + repeat * 0.1,
                "elapsed_ms": 0.2,
                "max_abs_error": 0.0,
                "passed": True,
            }
            for repeat in range(3)
            for sw, pr in ((4, 4), (8, 4), (8, 8), (16, 4))
        ]
    }
    captured: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        Path(cmd[cmd.index("--report") + 1]).write_text(json.dumps(report), encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(evo.subprocess, "run", fake_run)
    parsed = evo.evaluate_sweep_repeated(Path("fake.exe"), tmp_path, _device(), repeats=3)
    assert set(parsed) == set(evo.VALID_GENOMES)
    assert all(len(samples) == 3 for samples in parsed.values())
    assert len(parsed[evo.KernelGenome(8, 4)][0].tflops_samples) == 0
    assert {round(sample.tflops, 1) for sample in parsed[evo.KernelGenome(8, 4)]} == {
        58.0, 58.1, 58.2
    }
    cmd = captured["cmd"]
    assert cmd[cmd.index("--evo-repeat") + 1] == "3"
    assert "--only" not in cmd


def test_evaluate_genome_repeated_uses_one_process(monkeypatch, tmp_path) -> None:
    report = {
        "benchmarks": [
            {
                "name": "gemm_ampere_evo_swizzle (tuned)",
                "throughput": 70.0 + repeat * 0.1,
                "elapsed_ms": 0.25,
                "max_abs_error": 1e-4,
                "passed": True,
            }
            for repeat in range(4)
        ]
    }
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        Path(cmd[cmd.index("--report") + 1]).write_text(json.dumps(report), encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(evo.subprocess, "run", fake_run)
    samples = evo.evaluate_genome_repeated(
        Path("fake.exe"), evo.KernelGenome(8, 4), tmp_path, _device(), repeats=4
    )
    assert len(calls) == 1
    assert len(samples) == 4
    assert samples[0].genome == evo.KernelGenome(8, 4)
    assert calls[0][calls[0].index("--evo-repeat") + 1] == "4"


def test_run_evolution_writes_per_device_summary(monkeypatch, tmp_path) -> None:
    devices = [_device(0, "RTX 3080"), _device(1, "RTX 5060 Ti")]
    monkeypatch.setattr(evo, "discover_devices", lambda exe_path, timeout=30.0: devices)

    def fake_evaluate(exe_path, genome, work_dir, device, **kwargs):
        base = 50.0 + genome.swizzle_m
        if device.ordinal == 1:
            base += 10.0
        return evo.EvalResult(
            genome=genome,
            tflops=base,
            elapsed_ms=0.2,
            max_abs_error=0.0,
            passed=True,
            device_ordinal=device.ordinal,
            device_name=device.name,
            wall_ms=100.0,
            returncode=0,
        )

    monkeypatch.setattr(evo, "evaluate_genome", fake_evaluate)
    summary = evo.run_evolution(
        Path("fake.exe"),
        tmp_path,
        generations=3,
        pop_size=6,
        workers=2,
        mode="exhaustive",
    )
    assert summary["timing"]["evaluation_count"] == 8
    assert set(summary["per_device_best"]) == {"0", "1"}
    assert summary["best"] is not None
    assert (tmp_path / "evo_search_summary.json").exists()


def test_evolve_population_stays_in_dispatch_space() -> None:
    import random

    elites = [evo.KernelGenome(8, 4), evo.KernelGenome(16, 4)]
    for seed in range(50):
        population = evo.evolve_population(elites, 8, random.Random(seed))
        assert len(population) == 8
        assert all(genome in evo.VALID_GENOMES for genome in population)


def test_aggregate_elites_uses_rank_sum(monkeypatch) -> None:
    devices = [_device(0), _device(1)]
    cache = {
        (evo.KernelGenome(4, 4), 0): evo.EvalResult(evo.KernelGenome(4, 4), 10, 0.2, 0, True, 0),
        (evo.KernelGenome(8, 4), 0): evo.EvalResult(evo.KernelGenome(8, 4), 20, 0.2, 0, True, 0),
        (evo.KernelGenome(4, 4), 1): evo.EvalResult(evo.KernelGenome(4, 4), 100, 0.2, 0, True, 1),
        (evo.KernelGenome(8, 4), 1): evo.EvalResult(evo.KernelGenome(8, 4), 90, 0.2, 0, True, 1),
    }
    elites = evo.aggregate_elites(cache, devices)
    assert elites[0] == evo.KernelGenome(4, 4)


def test_scrambled_radical_inverse_is_deterministic_and_bounded() -> None:
    values = [evo.scrambled_radical_inverse(index, 3, 1) for index in range(1, 20)]
    assert values == [evo.scrambled_radical_inverse(index, 3, 1) for index in range(1, 20)]
    assert all(0.0 <= value < 1.0 for value in values)
    assert values != [evo.radical_inverse(index, 3) for index in range(1, 20)]


def test_merge_repeats_uses_median_and_mad() -> None:
    genome = evo.KernelGenome(8, 4)
    samples = [70.0, 71.0, 72.0]
    results = [
        evo.EvalResult(genome, tflops, 0.2, 0.0, True, 0, wall_ms=100.0)
        for tflops in samples
    ]
    merged = evo.merge_repeats(results)
    assert merged.tflops == 71.0
    assert merged.tflops_mad == 1.0
    assert merged.repeat_count == 3
    assert merged.tflops_samples == samples
    assert merged.wall_ms == 300.0


def test_select_best_prefers_stable_candidate() -> None:
    stable = evo.EvalResult(evo.KernelGenome(4, 4), 70.0, 0.2, 0.0, True, 0, tflops_mad=0.0, repeat_count=5)
    noisy = evo.EvalResult(evo.KernelGenome(8, 4), 71.0, 0.2, 0.0, True, 0, tflops_mad=8.0, repeat_count=5)
    assert evo.select_best([noisy, stable]) == stable


def test_evodaemon_evaluates_and_closes(monkeypatch, tmp_path) -> None:
    class FakeStdin(io.StringIO):
        def write(self, text):
            parts = text.split()
            if len(parts) == 3:
                Path(parts[-1]).write_text(
                    json.dumps(
                        {
                            "benchmarks": [
                                {
                                    "throughput": 71.5,
                                    "elapsed_ms": 0.25,
                                    "max_abs_error": 0.0,
                                    "passed": True,
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
            return super().write(text)

    class FakeProcess:
        def __init__(self, *args, **kwargs):
            self.stdin = FakeStdin()
            self.stdout = io.StringIO("OK done\n")
            self.waited = 0

        def wait(self, timeout=None):
            self.waited += 1
            return 0

        def terminate(self):
            pass

    monkeypatch.setattr(evo.subprocess, "Popen", FakeProcess)
    daemon = evo.EvoDaemon(
        Path("fake.exe"), evo.GpuDevice(0, "RTX 3080", "sm_86", 10240, 0)
    )
    result = daemon.evaluate(evo.KernelGenome(8, 4), tmp_path / "daemon.json")
    assert result.tflops == 71.5 and result.passed
    assert result.device_ordinal == 0
    daemon.close()
    assert daemon.process.waited == 1


def test_exact_mode_writes_certificate(monkeypatch, tmp_path) -> None:
    devices = [_device(0, "RTX 3080")]
    monkeypatch.setattr(evo, "discover_devices", lambda exe_path, timeout=30.0: devices)

    def fake_sweep(exe_path, work_dir, device, **kwargs):
        repeats = kwargs.get("repeats", 3)
        return {
            genome: [
                evo.EvalResult(
                    genome=genome,
                    tflops=50.0 + genome.swizzle_m,
                    elapsed_ms=0.2,
                    max_abs_error=0.0,
                    passed=True,
                    device_ordinal=device.ordinal,
                    device_name=device.name,
                    wall_ms=25.0 / repeats,
                    returncode=0,
                )
                for _ in range(repeats)
            ]
            for genome in evo.VALID_GENOMES
        }

    def fake_repeated(exe_path, genome, work_dir, device, **kwargs):
        return [
            evo.EvalResult(
                genome=genome,
                tflops=50.0 + genome.swizzle_m,
                elapsed_ms=0.2,
                max_abs_error=0.0,
                passed=True,
                device_ordinal=device.ordinal,
                device_name=device.name,
                wall_ms=25.0 / kwargs.get("repeats", 5),
                returncode=0,
            )
            for _ in range(kwargs.get("repeats", 5))
        ]

    monkeypatch.setattr(evo, "evaluate_sweep_repeated", fake_sweep)
    monkeypatch.setattr(evo, "evaluate_genome_repeated", fake_repeated)
    summary = evo.run_evolution(
        Path("fake.exe"), tmp_path, 1, 6, workers=1, mode="exact", repeats=3
    )
    assert summary["certificate"] is not None
    assert summary["timing"]["raw_sample_count"] == 12
    certificate_path = tmp_path / "exact_optimality_certificate.json"
    assert certificate_path.exists()
    certificate = json.loads(certificate_path.read_text(encoding="utf-8"))
    assert certificate["search_space_size"] == len(evo.VALID_GENOMES)
    entry = certificate["per_device"]["0"]
    assert len(entry["candidates"]) == len(evo.VALID_GENOMES)
    assert entry["confirmed"] is True


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
