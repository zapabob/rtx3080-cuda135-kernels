import json
import subprocess
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import evo_cuda_search as tuner


class DeviceSearchTests(unittest.TestCase):
    def test_exhaustive_search_targets_one_kernel_and_device(self):
        commands = []

        def record_trial(cmd, **kwargs):
            commands.append(cmd)
            swizzle = int(cmd[cmd.index("--evo-swizzle") + 1])
            promote = int(cmd[cmd.index("--evo-promote") + 1])
            bench = {
                "name": "gemm_ampere_evo_swizzle",
                "throughput": swizzle + promote,
                "elapsed_ms": 1.0,
                "max_abs_error": 0.001,
                "passed": (swizzle, promote) != (16, 8),
            }
            report = {"device": {"pci_bus_id": "00000000:04:00.0"}, "benchmarks": [bench]}
            Path(cmd[cmd.index("--report") + 1]).write_text(json.dumps(report))
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as tmp, patch.object(tuner.subprocess, "run", record_trial):
            summary = tuner.run_evolution(
                Path("suite"), Path(tmp), 3, 6, device_pci="0000:04:00.0", exhaustive=True,
            )
        self.assertEqual(len(commands), 6)
        expected = set(product((4, 8, 16), (4, 8)))
        for cmd in commands:
            self.assertEqual(cmd[cmd.index("--kernel") + 1], "evo-swizzle")
            self.assertEqual(cmd[cmd.index("--device-pci") + 1], "0000:04:00.0")
            swizzle = int(cmd[cmd.index("--evo-swizzle") + 1])
            promote = int(cmd[cmd.index("--evo-promote") + 1])
            expected.remove((swizzle, promote))
        self.assertFalse(expected)
        self.assertEqual(summary["best"]["genome"], {"swizzle_m": 16, "promote_tiles": 4})

    def test_failed_trials_do_not_produce_a_winner(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(tuner.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 1)
            summary = tuner.run_evolution(Path("suite"), Path(tmp), 1, 1)
        self.assertIsNone(summary["best"])

    def test_stale_report_and_wrong_gpu_cannot_win(self):
        model = tuner.KernelGenome(8, 4)
        report = {
            "device": {"pci_bus_id": "0000:01:00.0"},
            "benchmarks": [{
                "name": "gemm_ampere_evo_swizzle", "throughput": 20, "elapsed_ms": 1,
                "max_abs_error": 0, "passed": True,
            }],
        }

        def wrong_gpu(cmd, **kwargs):
            Path(cmd[cmd.index("--report") + 1]).write_text(json.dumps(report))
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "evo_eval_s8_p4.json").write_text(json.dumps(report))
            with patch.object(tuner.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
                self.assertFalse(tuner.evaluate_genome(Path("suite"), model, folder).passed)
            with patch.object(tuner.subprocess, "run", wrong_gpu):
                self.assertFalse(tuner.evaluate_genome(Path("suite"), model, folder, "0000:04:00.0").passed)


if __name__ == "__main__":
    unittest.main()
