#!/usr/bin/env bash
# profiling/ncu_profile.sh
#
# Runs NVIDIA Nsight Compute to collect detailed kernel metrics.
# This script profiles each kernel individually and saves reports
# that can be opened in the Nsight Compute GUI for visual analysis.
#
# Prerequisites:
#   - NVIDIA Nsight Compute CLI (ncu) installed
#   - Build the benchmark binary first: cmake --build build
#   - Sudo or appropriate permissions on Linux
#
# Usage:
#   chmod +x profiling/ncu_profile.sh
#   ./profiling/ncu_profile.sh
#
# Output:
#   profiling/reports/          — .ncu-rep files (open in Nsight Compute GUI)
#   profiling/roofline_data/    — CSV exports for each kernel
#
# Author: Harkiran Panesar

set -euo pipefail

BINARY="./build/benchmark"
REPORT_DIR="profiling/reports"
CSV_DIR="profiling/roofline_data"
mkdir -p "$REPORT_DIR" "$CSV_DIR"

if [[ ! -f "$BINARY" ]]; then
    echo "Error: benchmark binary not found at $BINARY"
    echo "Build first with: cmake -B build && cmake --build build"
    exit 1
fi

echo "╔══════════════════════════════════════════════════════════╗"
echo "║   NVIDIA Nsight Compute — Kernel Profiling               ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# ── Section 1: Roofline analysis (full metrics needed) ────────────────────────
echo "[1/4] Collecting roofline metrics for matmul_naive..."
ncu --target-processes all \
    --kernel-name "matmul_naive" \
    --set full \
    --export "$REPORT_DIR/naive" \
    --csv \
    --metrics \
        sm__throughput.avg.pct_of_peak_sustained_elapsed,\
        dram__throughput.avg.pct_of_peak_sustained_elapsed,\
        l1tex__throughput.avg.pct_of_peak_sustained_elapsed,\
        sm__sass_thread_inst_executed_op_fadd_pred_on.sum,\
        sm__sass_thread_inst_executed_op_fmul_pred_on.sum,\
        sm__sass_thread_inst_executed_op_ffma_pred_on.sum,\
        dram__bytes_read.sum,\
        dram__bytes_write.sum,\
        smsp__warps_launched.sum,\
        smsp__occupancy.avg.pct_of_peak_sustained_active \
    "$BINARY" 2>/dev/null \
    | tee "$CSV_DIR/naive_metrics.csv" || echo "  (skip — kernel may not run at this N)"

echo "[2/4] Collecting roofline metrics for matmul_tiled..."
ncu --target-processes all \
    --kernel-name "matmul_tiled" \
    --set full \
    --export "$REPORT_DIR/tiled" \
    --metrics \
        sm__throughput.avg.pct_of_peak_sustained_elapsed,\
        dram__throughput.avg.pct_of_peak_sustained_elapsed,\
        smsp__occupancy.avg.pct_of_peak_sustained_active,\
        l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,\
        sm__sass_thread_inst_executed_op_ffma_pred_on.sum \
    "$BINARY" 2>/dev/null \
    | tee "$CSV_DIR/tiled_metrics.csv" || echo "  (skip)"

echo "[3/4] Collecting memory traffic analysis for register_blocked..."
ncu --target-processes all \
    --kernel-name "matmul_register_blocked" \
    --set full \
    --export "$REPORT_DIR/register_blocked" \
    --metrics \
        sm__throughput.avg.pct_of_peak_sustained_elapsed,\
        dram__throughput.avg.pct_of_peak_sustained_elapsed,\
        smsp__occupancy.avg.pct_of_peak_sustained_active,\
        sm__warps_active.avg.per_cycle_elapsed,\
        l2__throughput.avg.pct_of_peak_sustained_elapsed \
    "$BINARY" 2>/dev/null \
    | tee "$CSV_DIR/reg_blocked_metrics.csv" || echo "  (skip)"

echo "[4/4] Running roofline auto-analysis..."
ncu --target-processes all \
    --set roofline \
    --export "$REPORT_DIR/roofline_all" \
    "$BINARY" 2>/dev/null || echo "  (roofline auto-analysis complete or skipped)"

echo ""
echo "Reports saved to: $REPORT_DIR/"
echo ""
echo "To view in Nsight Compute GUI:"
echo "  1. Open NVIDIA Nsight Compute (standalone or in Visual Studio)"
echo "  2. File → Open Report"
echo "  3. Navigate to $REPORT_DIR/tiled.ncu-rep"
echo "  4. Go to the 'Roofline' tab to see your kernel plotted"
echo ""
echo "Key metrics to look at:"
echo "  ─ 'SM Throughput'     → compute utilization (%)"
echo "  ─ 'DRAM Throughput'   → memory bandwidth utilization (%)"
echo "  ─ 'Warp Occupancy'    → warps active / max warps"
echo "  ─ 'Roofline' tab      → visual plot showing compute vs memory bound"
echo ""
echo "The gap between your kernel and the roofline ceiling is your"
echo "optimization headroom. Document these findings in your README."
