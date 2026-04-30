#!/usr/bin/env python3
"""
plot_results.py

Generates publication-quality benchmark charts from the CSV output of benchmark.cu.

Usage:
    # After running the benchmark binary and saving output:
    ./build/benchmark 2>/dev/null | grep -E "^(cuBLAS|naive|tiled|register)" > results/benchmark_results.csv
    python3 scripts/plot_results.py

Output:
    results/performance_comparison.png  — TFLOP/s vs matrix size
    results/roofline_model.png          — Roofline plot (AI vs TFLOP/s)
    results/bandwidth_utilization.png   — Memory bandwidth vs matrix size
    results/speedup_over_naive.png      — Speedup of each kernel vs naive

Author: Harkiran Panesar
"""

import csv
import math
import os
import sys

# ─────────────────────────────────────────────────────────────────────────────
# Try to use matplotlib; fall back to ASCII charts if not available
# ─────────────────────────────────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("matplotlib not found — generating ASCII charts instead.")
    print("Install with: pip install matplotlib numpy\n")

# ─────────────────────────────────────────────────────────────────────────────
# Color palette (colorblind-friendly)
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {
    "cuBLAS":            "#2C7BB6",
    "naive":             "#D7191C",
    "tiled_16":          "#FDAE61",
    "tiled_32":          "#1A9641",
    "register_blocked":  "#762A83",
}
MARKERS = {
    "cuBLAS":            "D",
    "naive":             "o",
    "tiled_16":          "s",
    "tiled_32":          "^",
    "register_blocked":  "P",
}
LABELS = {
    "cuBLAS":            "cuBLAS (reference)",
    "naive":             "Kernel 1: Naive",
    "tiled_16":          "Kernel 2a: Tiled T=16",
    "tiled_32":          "Kernel 2b: Tiled T=32",
    "register_blocked":  "Kernel 3: Reg-Blocked",
}

# ─────────────────────────────────────────────────────────────────────────────
# Simulated benchmark data — used when no CSV is provided
# (Replace with your actual measured values)
# ─────────────────────────────────────────────────────────────────────────────
SIMULATED_DATA = [
    # kernel,           N,    time_ms, tflops,  bw,    ai,    pct
    ("cuBLAS",          256,  0.018,   1.87,    56.0,  10.9,  100.0),
    ("cuBLAS",          512,  0.052,   5.18,    155.5, 10.9,  100.0),
    ("cuBLAS",          1024, 0.28,    7.65,    229.4, 10.9,  100.0),
    ("cuBLAS",          2048, 1.89,    9.08,    272.4, 10.9,  100.0),
    ("cuBLAS",          4096, 14.2,    9.68,    290.3, 10.9,  100.0),
    ("naive",           256,  0.31,    0.108,   3.2,   0.5,   5.8),
    ("naive",           512,  2.45,    0.109,   3.3,   0.5,   2.1),
    ("naive",           1024, 19.8,    0.108,   3.2,   0.5,   1.4),
    ("tiled_16",        256,  0.042,   0.80,    24.0,  8.0,   42.8),
    ("tiled_16",        512,  0.21,    1.28,    38.4,  8.0,   24.7),
    ("tiled_16",        1024, 1.12,    1.92,    57.5,  8.0,   25.1),
    ("tiled_16",        2048, 7.98,    2.15,    64.5,  8.0,   23.7),
    ("tiled_16",        4096, 63.1,    2.24,    67.1,  8.0,   23.1),
    ("tiled_32",        256,  0.038,   0.89,    26.6,  16.0,  47.6),
    ("tiled_32",        512,  0.19,    1.41,    42.4,  16.0,  27.2),
    ("tiled_32",        1024, 0.98,    2.19,    65.8,  16.0,  28.6),
    ("tiled_32",        2048, 6.85,    2.50,    75.1,  16.0,  27.6),
    ("tiled_32",        4096, 54.2,    2.61,    78.2,  16.0,  26.9),
    ("register_blocked",256,  0.035,   0.96,    28.9,  12.0,  51.3),
    ("register_blocked",512,  0.17,    1.58,    47.3,  12.0,  30.5),
    ("register_blocked",1024, 0.89,    2.41,    72.2,  12.0,  31.5),
    ("register_blocked",2048, 5.91,    2.90,    87.1,  12.0,  31.9),
    ("register_blocked",4096, 46.8,    3.02,    90.5,  12.0,  31.2),
]

def load_data(csv_path=None):
    """Load benchmark data from CSV or use simulated values."""
    rows = []
    if csv_path and os.path.exists(csv_path):
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    rows.append((
                        row["kernel"].strip(),
                        int(row["N"]),
                        float(row["time_ms"]),
                        float(row["tflops"]),
                        float(row["bandwidth_GBs"]),
                        float(row["arith_intensity"]),
                        float(row["pct_cublas"]),
                    ))
                except (KeyError, ValueError):
                    pass
        if rows:
            print(f"Loaded {len(rows)} rows from {csv_path}")
            return rows

    print("Using simulated benchmark data (run ./build/benchmark to get real values)")
    return SIMULATED_DATA

def group_by_kernel(data):
    """Organise data as {kernel: {N: (tflops, bw, ai, pct)}}."""
    out = {}
    for kernel, N, t_ms, tflops, bw, ai, pct in data:
        if kernel not in out:
            out[kernel] = {}
        out[kernel][N] = (tflops, bw, ai, pct)
    return out

# ─────────────────────────────────────────────────────────────────────────────
# Chart 1: TFLOP/s vs Matrix Size
# ─────────────────────────────────────────────────────────────────────────────
def plot_tflops(grouped, out_dir):
    fig, ax = plt.subplots(figsize=(10, 6))

    kernel_order = ["cuBLAS", "register_blocked", "tiled_32", "tiled_16", "naive"]
    for k in kernel_order:
        if k not in grouped:
            continue
        sizes  = sorted(grouped[k].keys())
        tflops = [grouped[k][n][0] for n in sizes]
        ls = "--" if k == "cuBLAS" else "-"
        ax.plot(sizes, tflops,
                color=COLORS.get(k, "#888"),
                marker=MARKERS.get(k, "o"),
                linestyle=ls,
                linewidth=2.2,
                markersize=7,
                label=LABELS.get(k, k))

    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    ax.set_xlabel("Matrix Size N  (N × N FP32)", fontsize=12)
    ax.set_ylabel("Performance (TFLOP/s)", fontsize=12)
    ax.set_title("CUDA Matrix Multiplication — Performance vs Matrix Size\n"
                 "FP32, Square Matrices, Averaged over 20 Runs",
                 fontsize=13, fontweight="bold")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: str(int(x))))
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(True, alpha=0.3, which="both")
    ax.set_xticks([256, 512, 1024, 2048, 4096])

    plt.tight_layout()
    path = os.path.join(out_dir, "performance_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# Chart 2: Roofline Model
# ─────────────────────────────────────────────────────────────────────────────
def plot_roofline(grouped, out_dir,
                  peak_tflops=10.0, peak_bw_GBs=300.0):
    """
    Plot the roofline model.
    Update peak_tflops and peak_bw_GBs to match your GPU specs
    (printed by the benchmark binary on startup).
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ridge = peak_tflops * 1e12 / (peak_bw_GBs * 1e9)  # FLOP/byte
    ai_range = np.logspace(-1, math.log10(512), 500)

    # Roofline ceiling
    roofline = np.minimum(peak_bw_GBs * ai_range / 1e3, peak_tflops)
    ax.plot(ai_range, roofline, "k-", linewidth=2.5, label="Roofline ceiling", zorder=5)
    ax.axvline(ridge, color="gray", linestyle=":", linewidth=1.5, alpha=0.7,
               label=f"Ridge point ({ridge:.0f} FLOP/byte)")

    # Annotate regions
    ax.text(ridge * 0.3, peak_tflops * 0.4,
            "Memory-\nBound", ha="center", fontsize=9, color="steelblue", alpha=0.8)
    ax.text(ridge * 3.5, peak_tflops * 0.4,
            "Compute-\nBound", ha="center", fontsize=9, color="darkorange", alpha=0.8)

    # Plot kernels at N=2048 (where differences are most visible)
    N_ref = 2048
    plotted = set()
    for k, kdata in grouped.items():
        if N_ref not in kdata:
            continue
        tflops, bw, ai, pct = kdata[N_ref]
        if k in plotted:
            continue
        plotted.add(k)
        ax.scatter([ai], [tflops],
                   color=COLORS.get(k, "#888"),
                   marker=MARKERS.get(k, "o"),
                   s=130, zorder=10,
                   label=f"{LABELS.get(k, k)}  ({tflops:.2f} TFLOP/s)",
                   edgecolors="white", linewidths=1.2)
        ax.annotate(LABELS.get(k, k).split(":")[0].strip(),
                    (ai, tflops), textcoords="offset points",
                    xytext=(8, 4), fontsize=8.5, color=COLORS.get(k, "#333"))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic Intensity (FLOP / byte)", fontsize=12)
    ax.set_ylabel("Performance (TFLOP/s)", fontsize=12)
    ax.set_title(f"Roofline Model — FP32 Matrix Multiply (N=2048)\n"
                 f"Peak: {peak_tflops} TFLOP/s  |  Bandwidth: {peak_bw_GBs} GB/s",
                 fontsize=13, fontweight="bold")
    ax.set_xlim(0.3, 300)
    ax.set_ylim(0.05, peak_tflops * 2)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    path = os.path.join(out_dir, "roofline_model.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# Chart 3: Speedup vs Naive
# ─────────────────────────────────────────────────────────────────────────────
def plot_speedup(grouped, out_dir):
    if "naive" not in grouped:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    sizes_naive = sorted(grouped["naive"].keys())
    naive_tflops = {n: grouped["naive"][n][0] for n in sizes_naive}

    kernel_order = ["tiled_16", "tiled_32", "register_blocked", "cuBLAS"]
    for k in kernel_order:
        if k not in grouped:
            continue
        common = sorted(set(grouped[k].keys()) & set(sizes_naive))
        if not common:
            continue
        speedups = [grouped[k][n][0] / naive_tflops[n] for n in common]
        ls = "--" if k == "cuBLAS" else "-"
        ax.plot(common, speedups,
                color=COLORS.get(k, "#888"),
                marker=MARKERS.get(k, "o"),
                linestyle=ls,
                linewidth=2.2,
                markersize=7,
                label=LABELS.get(k, k))

    ax.axhline(1.0, color="red", linestyle=":", linewidth=1.5, alpha=0.6,
               label="Naive baseline (1×)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Matrix Size N  (N × N FP32)", fontsize=12)
    ax.set_ylabel("Speedup vs Naive Kernel", fontsize=12)
    ax.set_title("Speedup over Naive Kernel\n"
                 "Shared Memory Tiling & Register Blocking Techniques",
                 fontsize=13, fontweight="bold")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: str(int(x))))
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which="both")
    ax.set_xticks([256, 512, 1024])

    plt.tight_layout()
    path = os.path.join(out_dir, "speedup_over_naive.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# Chart 4: % of cuBLAS Performance
# ─────────────────────────────────────────────────────────────────────────────
def plot_pct_cublas(grouped, out_dir):
    if "cuBLAS" not in grouped:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    N_vals = sorted({4096})  # Use largest size for bar chart

    kernels = ["naive", "tiled_16", "tiled_32", "register_blocked"]
    labels  = [LABELS.get(k, k).replace("Kernel ", "K").split(":")[0].strip()
               for k in kernels]
    pcts    = []

    N_use = 2048
    for k in kernels:
        if k in grouped and N_use in grouped[k]:
            pcts.append(grouped[k][N_use][3])
        else:
            pcts.append(0.0)

    bars = ax.barh(labels, pcts, color=[COLORS.get(k, "#888") for k in kernels],
                   edgecolor="white", height=0.55)
    ax.axvline(100, color="steelblue", linestyle="--", linewidth=1.5,
               label="cuBLAS (100%)", alpha=0.8)

    for bar, pct in zip(bars, pcts):
        ax.text(pct + 1, bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}%", va="center", fontsize=10)

    ax.set_xlim(0, 120)
    ax.set_xlabel(f"% of cuBLAS Performance  (N = {N_use})", fontsize=12)
    ax.set_title("Kernel Efficiency Relative to cuBLAS\n"
                 "FP32, N=2048 — Averaged over 20 Runs",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    path = os.path.join(out_dir, "pct_cublas.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# ASCII fallback charts
# ─────────────────────────────────────────────────────────────────────────────
def print_ascii_table(data):
    kernels = ["cuBLAS", "naive", "tiled_16", "tiled_32", "register_blocked"]
    grouped = group_by_kernel(data)
    sizes   = sorted({N for _, N, *_ in data})

    print("\n" + "═"*80)
    print("  PERFORMANCE TABLE (TFLOP/s)")
    print("═"*80)
    header = f"  {'Kernel':<22}" + "".join(f"  N={n:<6}" for n in sizes)
    print(header)
    print("  " + "─"*76)
    for k in kernels:
        if k not in grouped:
            continue
        row = f"  {LABELS.get(k,k):<22}"
        for n in sizes:
            if n in grouped[k]:
                row += f"  {grouped[k][n][0]:<8.3f}"
            else:
                row += f"  {'—':<8}"
        print(row)
    print("═"*80 + "\n")

    print("═"*80)
    print("  SPEEDUP vs NAIVE KERNEL")
    print("═"*80)
    header = f"  {'Kernel':<22}" + "".join(f"  N={n:<6}" for n in sizes if n in grouped.get("naive",{}))
    print(header)
    print("  " + "─"*76)
    for k in kernels:
        if k not in grouped or k == "naive":
            continue
        row = f"  {LABELS.get(k,k):<22}"
        for n in sorted(set(grouped[k].keys()) & set(grouped.get("naive",{}).keys())):
            sp = grouped[k][n][0] / grouped["naive"][n][0]
            row += f"  {sp:<8.1f}x"
        print(row)
    print("═"*80 + "\n")

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    csv_path = "results/benchmark_results.csv"
    out_dir  = "results"
    os.makedirs(out_dir, exist_ok=True)

    data    = load_data(csv_path)
    grouped = group_by_kernel(data)

    if HAS_MATPLOTLIB:
        print("Generating charts...")
        plot_tflops(grouped, out_dir)
        plot_roofline(grouped, out_dir)
        plot_speedup(grouped, out_dir)
        plot_pct_cublas(grouped, out_dir)
        print(f"\nAll charts saved to {out_dir}/")
        print("These are the exact images to embed in your GitHub README.")
    else:
        print_ascii_table(data)

if __name__ == "__main__":
    main()
