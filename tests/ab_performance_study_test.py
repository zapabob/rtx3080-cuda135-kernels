"""CPU-only tests for the A/B study statistics (no GPU or elevation needed)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = REPO_ROOT / "scripts" / "ab_performance_study.py"
_SPEC = importlib.util.spec_from_file_location("ab_performance_study", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ab = importlib.util.module_from_spec(_SPEC)
sys.modules["ab_performance_study"] = ab
_SPEC.loader.exec_module(ab)


def test_paired_analysis_detects_clear_difference() -> None:
    analysis = ab.paired_analysis([(72.0, 70.0)] * 10)
    assert analysis["median_difference"] == 2.0
    assert analysis["ci_excludes_zero"] is True
    assert analysis["sign_p_value"] < 0.05
    assert analysis["conclusion"] == "statistically distinguishable"


def test_paired_analysis_rejects_noise() -> None:
    analysis = ab.paired_analysis([(70.0, 70.0)] * 10)
    assert analysis["median_difference"] == 0.0
    assert analysis["ci_excludes_zero"] is False
    assert analysis["conclusion"] == "not distinguishable from measurement noise"


def test_filter_contaminated_drops_low_outliers() -> None:
    kept, removed, threshold = ab.filter_contaminated([22.0, 74.0, 75.0, 73.5], 0.8)
    assert removed == 1
    assert kept == [74.0, 75.0, 73.5]
    assert threshold == 60.0


def test_paired_analysis_handles_empty_input() -> None:
    assert ab.paired_analysis([])["n"] == 0


def test_summarize_reports_median_and_mad() -> None:
    result = ab.summarize([68.0, 70.0, 72.0])
    assert result["median"] == 70.0
    assert result["mad"] == 2.0
    assert result["min"] == 68.0 and result["max"] == 72.0
    assert result["samples"] == 3


def test_telemetry_from_rows() -> None:
    telemetry = ab.Telemetry.from_rows(
        [(40.0, 1900.0, 320.0, 80.0), (42.0, 1950.0, 340.0, 90.0)]
    )
    assert telemetry.samples == 2
    assert telemetry.temp_max == 42.0
    assert telemetry.clock_mean == 1925.0
    assert telemetry.power_mean == 330.0


def test_is_admin_returns_bool() -> None:
    assert isinstance(ab.is_admin(), bool)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
