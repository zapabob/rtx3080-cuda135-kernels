"""Post-hoc contention-filtered analysis of an ab_power_report.json.

The live study already records raw samples and telemetry. This helper applies the
same ``min_ratio`` rule used by the genome study, so a contaminated run can be
re-analyzed without re-measuring or re-elevating.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ab_performance_study as ab  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--min-ratio", type=float, default=0.8)
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    entry = report["per_device"][args.device]
    filtered: dict[str, list[float]] = {}
    for level, data in entry["levels"].items():
        raw = data["throughput"]["values"]
        kept, removed, threshold = ab.filter_contaminated(raw, args.min_ratio)
        median = statistics.median(kept)
        mad = statistics.median([abs(value - median) for value in kept])
        filtered[level] = kept
        print(
            f"{level}: raw={raw} kept={kept} removed={removed} "
            f"threshold={threshold:.2f} median={median:.3f} MAD={mad:.3f}"
        )
        print(
            f"    temp_mean={statistics.mean(data['temperature']):.2f} C "
            f"clock_mean={statistics.mean(data['clock_mhz']):.1f} MHz "
            f"power_mean={statistics.mean(data['power_draw_w']):.1f} W"
        )

    levels = list(filtered)
    if len(levels) == 2:
        high, low = max(levels), min(levels)
        delta = statistics.median(filtered[high]) - statistics.median(filtered[low])
        base = statistics.median(filtered[low])
        print(
            f"filtered median delta ({high} - {low}) = {delta:.3f} TFLOPS "
            f"({100.0 * delta / base:.2f}% of {low})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
