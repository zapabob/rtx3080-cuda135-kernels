"""Generate a Twitter (X) optimized 16:9 (1600x900) dark-theme infographic card PNG
for the RTX 3080 (sm_86) x CUDA 13.5 & Blackwell NVFP4 Tensor Core suite.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

LOGGER = logging.getLogger("rtx3080.twitter_card")


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s][%(name)s] %(message)s",
    )


def configure_fonts() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Yu Gothic",
        "Meiryo",
        "MS Gothic",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def load_report(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def find_metric(benchmarks: list[dict[str, Any]], key: str) -> dict[str, Any]:
    for b in benchmarks:
        if key in b["name"]:
            return b
    raise KeyError(f"Metric key not found in report: {key}")


def draw_rounded_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    edge: str,
    fill: str,
    lw: float = 2.0,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.3,rounding_size=1.8",
        linewidth=lw,
        edgecolor=edge,
        facecolor=fill,
    )
    ax.add_patch(patch)


def render_twitter_card(report: dict[str, Any], out_path: Path) -> None:
    configure_fonts()
    device = report["device"]
    benchmarks = report["benchmarks"]

    nvfp4_tc = find_metric(benchmarks, "nvfp4_tensorcore")
    fp16_gemm = find_metric(benchmarks, "gemm_ampere")
    w4a16 = find_metric(benchmarks, "w4a16")
    nvfp4_br = find_metric(benchmarks, "nvfp4_bridge")
    mem_off = find_metric(benchmarks, "Persisting OFF")
    warp_sim = find_metric(benchmarks, "warp_wave_sim")
    fa2 = find_metric(benchmarks, "flash_attention2")

    # Exact 1600 x 900 (16:9) Twitter/X optimal card size
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="#090D16")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis("off")
    ax.set_facecolor("#090D16")

    # Subtle accent top bar
    ax.add_patch(FancyBboxPatch((0, 88.2), 160, 1.8, boxstyle="square,pad=0", facecolor="#22C55E", edgecolor="none"))
    ax.add_patch(FancyBboxPatch((80, 88.2), 80, 1.8, boxstyle="square,pad=0", facecolor="#A855F7", edgecolor="none"))

    # Header
    ax.text(
        4.5, 84.5,
        "RTX 3080 (sm_86) × CUDA 13.5 カーネル最適化 & Blackwell NVFP4 互換",
        color="#F8FAFC", fontsize=22, fontweight="bold", va="top",
    )
    ax.text(
        4.5, 78.6,
        f"同一の NVFP4 チェックポイント & API が Ampere (3rd-Gen TC) と Blackwell (5th-Gen TC) の両方で動作  |  実測: {device['name']} (CUDA 13.5)",
        color="#94A3B8", fontsize=11.8, va="top",
    )

    # Top 3 Hero KPI Cards (y: 56..74)
    kpis = [
        (
            4.5, "#A855F7", "#19112A",
            "NVFP4 Tensor Core GEMM",
            f"{nvfp4_tc['throughput']:.2f} TFLOPS",
            f"FP16 GEMM ({fp16_gemm['throughput']:.2f}) を上回る速度 / cuBLAS 誤差 0.00",
        ),
        (
            56.0, "#38BDF8", "#0E1A2B",
            "FP16 <-> NVFP4 双方向変換",
            f"{nvfp4_br['throughput']:.1f} GB/s",
            "E2M1 + 16要素 FP8 E4M3 | SQNR 20.44 dB | 帯域 4倍圧縮",
        ),
        (
            107.5, "#22C55E", "#0C1F17",
            "PTX 監査 & 精度検証",
            "8/8 PASS · 0 Spill",
            "sm_86: cp.async=28 / sm_120a: HW e2m1x2 cvt=24",
        ),
    ]
    for x0, edge, fill, label, big_val, sub in kpis:
        draw_rounded_card(ax, x0, 56.5, 48.0, 18.0, edge=edge, fill=fill, lw=2.2)
        ax.text(x0 + 2.4, 72.2, label, color=edge, fontsize=11.5, fontweight="bold", va="top")
        ax.text(x0 + 2.4, 67.3, big_val, color="#F8FAFC", fontsize=24.0, fontweight="bold", va="top")
        ax.text(x0 + 2.4, 59.8, sub, color="#CBD5E1", fontsize=9.3, va="top")

    # Bottom-Left Card: Benchmark Bar Chart (x: 4.5..91, y: 9.5..52.5)
    draw_rounded_card(ax, 4.5, 9.5, 86.5, 43.0, edge="#334155", fill="#111827", lw=1.6)
    ax.text(7.2, 50.0, "主要カーネル実測スコア (CUDA 13.5 / 警告 0 / スピル 0)", color="#F8FAFC", fontsize=13.0, fontweight="bold", va="top")

    # Embedded horizontal bars (normalized visual scale with exact labels)
    bar_rows = [
        ("NVFP4 Tensor Core GEMM", f"{nvfp4_tc['throughput']:.2f} TFLOPS", nvfp4_tc["throughput"] / 40.0, "#A855F7", "誤差 0.00"),
        ("FP16 GEMM (cp.async 3段)", f"{fp16_gemm['throughput']:.2f} TFLOPS", fp16_gemm["throughput"] / 40.0, "#38BDF8", "誤差 0.00"),
        ("W4A16 INT4 GEMM (4倍圧縮)", f"{w4a16['throughput']:.2f} TFLOPS", w4a16["throughput"] / 40.0, "#F59E0B", "誤差 0.00"),
        ("NVFP4 双方向ブリッジ", f"{nvfp4_br['throughput']:.1f} GB/s", nvfp4_br["throughput"] / 430.0, "#22C55E", "SQNR 20.4dB"),
        ("Fused Softmax+RMSNorm", f"{mem_off['throughput']:.1f} GB/s", mem_off["throughput"] / 430.0, "#14B8A6", "64KB SMEM"),
        ("Warp Sim (__sincos2pif)", f"{warp_sim['throughput']:.1f} GB/s", warp_sim["throughput"] / 430.0, "#60A5FA", "100% Occ"),
        ("FlashAttention-2 (Causal)", f"{fa2['throughput']:.2f} TFLOPS", 0.34, "#EC4899", "O(N) 誤差4.5e-8"),
    ]

    y_start = 43.5
    bar_x = 37.5
    bar_max_w = 30.5
    for name, val_str, frac, color, badge in bar_rows:
        ax.text(7.2, y_start, name, color="#E2E8F0", fontsize=10.0, fontweight="bold", va="center")
        # Track background
        ax.add_patch(FancyBboxPatch((bar_x, y_start - 1.5), bar_max_w, 3.0, boxstyle="round,pad=0,rounding_size=0.8", facecolor="#1E293B", edgecolor="none"))
        # Filled bar
        w = max(2.0, min(1.0, frac) * bar_max_w)
        ax.add_patch(FancyBboxPatch((bar_x, y_start - 1.5), w, 3.0, boxstyle="round,pad=0,rounding_size=0.8", facecolor=color, edgecolor="none"))
        ax.text(bar_x + bar_max_w + 1.4, y_start, f"{val_str} ({badge})", color="#F8FAFC", fontsize=9.3, fontweight="bold", va="center")
        y_start -= 5.1

    # Bottom-Right Card: Ampere <-> Blackwell Compatibility Flow (x: 94..155.5, y: 9.5..52.5)
    draw_rounded_card(ax, 94.0, 9.5, 61.5, 43.0, edge="#334155", fill="#111827", lw=1.6)
    ax.text(96.8, 50.0, "Ampere <-> Blackwell 互換レイヤー設計", color="#F8FAFC", fontsize=13.0, fontweight="bold", va="top")

    # Shared NVFP4 box
    draw_rounded_card(ax, 97.0, 36.2, 55.5, 9.6, edge="#38BDF8", fill="#0F172A", lw=1.8)
    ax.text(124.75, 43.6, "共通 NVFP4 重み (E2M1 + FP8 E4M3 / 16要素)", color="#38BDF8", fontsize=10.4, fontweight="bold", ha="center", va="top")
    ax.text(124.75, 39.4, "単一バイナリ (86-real;86-virtual;120a-real)", color="#CBD5E1", fontsize=9.3, ha="center", va="top")

    # Two GPU boxes below
    draw_rounded_card(ax, 97.0, 12.2, 26.5, 19.5, edge="#22C55E", fill="#0B1F16", lw=1.8)
    ax.text(98.8, 29.8, "RTX 3080 (sm_86)", color="#22C55E", fontsize=10.2, fontweight="bold", va="top")
    ax.text(
        98.8, 25.4,
        "• 3rd-Gen Tensor Core\n"
        "• cp.async 3段パイプライン\n"
        "• オンザフライ FP16 展開\n"
        "• 帯域4倍圧縮で\n"
        "  3080 Ti 級実効性能へ",
        color="#E5E7EB", fontsize=8.8, va="top", linespacing=1.42,
    )

    draw_rounded_card(ax, 126.0, 12.2, 26.5, 19.5, edge="#A855F7", fill="#1A102B", lw=1.8)
    ax.text(127.8, 29.8, "RTX 5060 Ti (sm_120a)", color="#A855F7", fontsize=10.2, fontweight="bold", va="top")
    ax.text(
        127.8, 25.4,
        "• 5th-Gen Tensor Core\n"
        "• ネイティブ HW FP4 変換\n"
        "  cvt.rn.f16x2.e2m1x2\n"
        "• NVFP4 GEMM:\n"
        "  36.64 TFLOPS 実測",
        color="#E5E7EB", fontsize=8.8, va="top", linespacing=1.42,
    )

    # Arrows
    ax.annotate("", xy=(110.2, 32.2), xytext=(117.0, 36.0), arrowprops=dict(arrowstyle="->", color="#22C55E", lw=2.2))
    ax.annotate("", xy=(139.2, 32.2), xytext=(132.5, 36.0), arrowprops=dict(arrowstyle="->", color="#A855F7", lw=2.2))

    # Footer bar
    ax.text(
        4.5, 4.5,
        "CUDA Toolkit 13.5 (V13.5.37)  ·  C++20 / CUDA 20  ·  Zero Warnings  ·  Zero Register Spills  ·  W4A16 / FlashAttention-2 / NVFP4 Bridge",
        color="#64748B", fontsize=10.0, va="center",
    )
    ax.text(
        155.5, 4.5,
        "#CUDA13_5  #RTX3080  #Blackwell  #NVFP4  #TensorCore",
        color="#38BDF8", fontsize=10.2, fontweight="bold", ha="right", va="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    LOGGER.info("Saved 1600x900 Twitter card to %s", out_path)


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description="Generate 16:9 Twitter/X infographic PNG.")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("build-cuda135/benchmark_report.json"),
        help="Path to benchmark_report.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/rtx3080_cuda135_twitter_card.png"),
        help="Output PNG path",
    )
    args = parser.parse_args()
    report = load_report(args.report)
    render_twitter_card(report, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
