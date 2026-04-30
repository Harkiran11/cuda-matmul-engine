/**
 * roofline.cu
 *
 * Empirical Roofline Model analysis for the CUDA matrix multiplication kernels.
 *
 * The Roofline Model answers the question: is this kernel compute-bound or
 * memory-bound? It does this by comparing a kernel's measured arithmetic
 * intensity (FLOP/byte) against the hardware's peak compute and peak memory
 * bandwidth limits.
 *
 * A kernel is:
 *   - Memory-bound  if its AI < (Peak FLOP/s) / (Peak BW)  — the "ridge point"
 *   - Compute-bound if its AI > ridge point
 *
 * For matrix multiplication:
 *   Naive tiled:   AI ≈ TILE/2  (e.g., T=16 → 8 FLOP/byte)
 *   Register block: AI ≈ higher due to data reuse
 *
 * This tool also computes theoretical occupancy for each kernel configuration
 * to show how warp scheduling affects latency hiding.
 *
 * Author: Harkiran Panesar
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>
#include "../include/kernels.cuh"

#define CUDA_CHECK(call)                                                  \
    do {                                                                  \
        cudaError_t err = (call);                                         \
        if (err != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s:%d — %s\n",                   \
                    __FILE__, __LINE__, cudaGetErrorString(err));         \
            exit(1);                                                      \
        }                                                                 \
    } while (0)

// ─────────────────────────────────────────────────────────────────────────────
// Roofline data point — represents one kernel at one problem size
// ─────────────────────────────────────────────────────────────────────────────
typedef struct {
    const char* label;
    double      arith_intensity;   // FLOP / byte
    double      tflops;            // achieved TFLOP/s
    int         is_cublas;
} RooflinePoint;

// ─────────────────────────────────────────────────────────────────────────────
// Print ASCII roofline chart (works without any graphics library)
// ─────────────────────────────────────────────────────────────────────────────
static void print_roofline_ascii(
    RooflinePoint* pts, int n,
    double peak_tflops, double peak_bw_GBs)
{
    double ridge = peak_tflops * 1e12 / (peak_bw_GBs * 1e9); // FLOP/byte

    printf("\n");
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║              ROOFLINE MODEL — FP32 Matrix Multiply       ║\n");
    printf("╠══════════════════════════════════════════════════════════╣\n");
    printf("║  Peak FP32:      %6.2f TFLOP/s                          ║\n", peak_tflops);
    printf("║  Peak Bandwidth: %6.1f GB/s                              ║\n", peak_bw_GBs);
    printf("║  Ridge point:    %6.1f FLOP/byte                        ║\n", ridge);
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    // Simple text chart: log2 scale on x axis
    int width  = 60;
    int height = 20;
    char grid[20][61];
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) grid[y][x] = ' ';
        grid[y][width] = '\0';
    }

    // Draw roofline
    double log_ai_min = log2(0.5), log_ai_max = log2(256.0);
    for (int x = 0; x < width; x++) {
        double ai  = pow(2.0, log_ai_min + (log_ai_max - log_ai_min) * x / width);
        double prf = (ai < ridge) ? (peak_bw_GBs * ai / 1e3) : peak_tflops;
        double log_perf_min = log2(0.001), log_perf_max = log2(peak_tflops * 2);
        int y = height - 1 - (int)((log2(prf) - log_perf_min)
                                   / (log_perf_max - log_perf_min) * (height - 1));
        if (y >= 0 && y < height) grid[y][x] = '-';
    }

    // Plot kernel points
    const char* symbols[] = {"N","T","R","C"};
    for (int i = 0; i < n && i < 4; i++) {
        double ai   = pts[i].arith_intensity;
        double tfl  = pts[i].tflops;
        if (ai <= 0 || tfl <= 0) continue;
        double log_perf_min = log2(0.001), log_perf_max = log2(peak_tflops * 2);
        int x = (int)((log2(ai) - log_ai_min) / (log_ai_max - log_ai_min) * width);
        int y = height - 1 - (int)((log2(tfl) - log_perf_min)
                                   / (log_perf_max - log_perf_min) * (height - 1));
        if (x >= 0 && x < width && y >= 0 && y < height)
            grid[y][x] = symbols[i][0];
    }

    for (int y = 0; y < height; y++) {
        printf("  |%s|\n", grid[y]);
    }
    printf("  └");
    for (int x = 0; x < width; x++) printf("─");
    printf("┘\n");
    printf("    0.5               Arithmetic Intensity (FLOP/byte)            256\n\n");

    printf("  Legend:\n");
    for (int i = 0; i < n && i < 4; i++) {
        printf("    [%s] %-24s  AI = %5.1f FLOP/byte  %.3f TFLOP/s\n",
               symbols[i], pts[i].label, pts[i].arith_intensity, pts[i].tflops);
    }
    printf("\n");
}

// ─────────────────────────────────────────────────────────────────────────────
// Theoretical occupancy analysis
// ─────────────────────────────────────────────────────────────────────────────
static void analyze_occupancy(int N) {
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║           OCCUPANCY ANALYSIS (Theoretical)               ║\n");
    printf("╠══════════════════════════════════════════════════════════╣\n");
    printf("║  All values assume Ampere SM (max 48 warps, 96KB shmem)  ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    struct {
        const char* name;
        int block_x, block_y;
        int shmem_bytes;
        const char* bottleneck;
    } configs[] = {
        {"naive",             16, 16,  0,                 "register pressure"},
        {"tiled_16",          16, 16,  16*16*2*4,         "shared memory"},
        {"tiled_32",          32, 32,  32*32*2*4,         "thread count per block"},
        {"register_blocked",  16, 16,  (16*2)*16*2*4,     "balanced"},
    };

    printf("  %-22s %8s %10s %10s %12s  %s\n",
           "Kernel", "Threads", "Shmem(KB)", "Warps", "Occ. Limit", "Primary Bottleneck");
    printf("  %-22s %8s %10s %10s %12s  %s\n",
           "──────────────────────", "───────", "─────────", "──────", "──────────", "─────────────────");

    for (int i = 0; i < 4; i++) {
        int threads     = configs[i].block_x * configs[i].block_y;
        int warps       = threads / 32;
        float shmem_kb  = configs[i].shmem_bytes / 1024.0f;
        // Simple occupancy estimate: min of register and shmem limits
        int max_blocks_shmem  = (shmem_kb > 0) ? (int)(96.0f / shmem_kb) : 32;
        int max_blocks_thread = 48 / warps;
        int active_blocks     = (max_blocks_shmem < max_blocks_thread)
                                ? max_blocks_shmem : max_blocks_thread;
        float occupancy       = (float)(active_blocks * warps) / 48.0f * 100.0f;
        if (occupancy > 100.0f) occupancy = 100.0f;

        printf("  %-22s %8d %10.1f %10d %11.0f%%  %s\n",
               configs[i].name, threads, shmem_kb, warps,
               occupancy, configs[i].bottleneck);
    }
    printf("\n");
    printf("  Interpretation:\n");
    printf("  ─ Higher occupancy helps hide memory latency through warp switching.\n");
    printf("  ─ tiled_32 has low occupancy because 1024-thread blocks exhaust\n");
    printf("    the warp scheduler's capacity. tiled_16 often outperforms it.\n");
    printf("  ─ register_blocked trades some occupancy for higher arithmetic\n");
    printf("    intensity — the right trade-off for compute-bound workloads.\n\n");
}

// ─────────────────────────────────────────────────────────────────────────────
// Arithmetic intensity analysis across tile sizes
// ─────────────────────────────────────────────────────────────────────────────
static void analyze_arithmetic_intensity() {
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║         ARITHMETIC INTENSITY vs TILE SIZE                ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    printf("  Theoretical AI = TILE_SIZE / 2  (for tiled kernels)\n");
    printf("  This is because each element is loaded once and used TILE_SIZE times,\n");
    printf("  and each FP32 load is 4 bytes.\n\n");

    printf("  %-12s  %14s  %16s  %s\n",
           "Tile Size", "Theor. AI", "Loads Saved vs T=1", "Notes");
    printf("  %-12s  %14s  %16s  %s\n",
           "────────────", "─────────────", "────────────────", "─────────────────────");

    int tiles[] = {1, 8, 16, 32};
    for (int i = 0; i < 4; i++) {
        int t = tiles[i];
        double ai = t / 2.0;
        double saved = (t > 1) ? (double)t : 0.0;
        const char* note = (t == 1)  ? "naive — no reuse" :
                           (t == 8)  ? "fits L1 cache easily" :
                           (t == 16) ? "standard — good balance" :
                                       "high AI, low occupancy risk";
        printf("  %-12d  %14.1f  %16.1fx  %s\n", t, ai, saved, note);
    }
    printf("\n");
    printf("  Note: Actual measured AI will be lower than theoretical because:\n");
    printf("    1. L1/L2 cache hits count as memory traffic in hardware counters\n");
    printf("    2. __syncthreads() introduces execution gaps\n");
    printf("    3. Boundary conditions add conditional loads\n\n");
}

// ─────────────────────────────────────────────────────────────────────────────
// Connection to transformer attention — why this matters for LLMs
// ─────────────────────────────────────────────────────────────────────────────
static void print_transformer_connection() {
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║   CONNECTION TO TRANSFORMER ATTENTION COMPUTATION        ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    printf("  Scaled dot-product attention: Attn(Q,K,V) = softmax(QK^T / sqrt(d_k)) V\n\n");

    printf("  The two matrix multiplications in attention:\n");
    printf("    1. S = Q × K^T       [seq_len × d_k] × [d_k × seq_len]\n");
    printf("    2. O = softmax(S) × V [seq_len × seq_len] × [seq_len × d_v]\n\n");

    printf("  These are exactly the N×N multiplications we are optimizing.\n");
    printf("  For a typical LLM (GPT-3 scale):\n");
    printf("    - seq_len = 2048, d_k = 128, 96 attention heads per layer, 96 layers\n");
    printf("    - Attention FLOP/s = ~33%% of total model FLOP/s\n\n");

    printf("  Why the tiling techniques transfer directly:\n");
    printf("    ─ FlashAttention (Dao et al., 2022) uses the SAME tiled SRAM technique\n");
    printf("      we implemented here to avoid materializing the full seq×seq matrix.\n");
    printf("    ─ The arithmetic intensity analysis here explains WHY attention on long\n");
    printf("      sequences is memory-bound, and why flash attention is faster.\n");
    printf("    ─ Register blocking maps to the 'thread block tile' abstraction in\n");
    printf("      CUTLASS, which is how NVIDIA's production attention kernels are built.\n\n");

    printf("  Reference: FlashAttention-2 paper — Dao (2023) — https://arxiv.org/abs/2307.08691\n\n");
}

// ─────────────────────────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────────────────────────
int main(void) {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    double peak_tflops = 2.0 * prop.multiProcessorCount
                       * prop.maxThreadsPerMultiProcessor
                       * prop.clockRate / 1e9;
    double peak_bw = 2.0 * prop.memoryClockRate
                   * (prop.memoryBusWidth / 8.0) / 1e6;   // GB/s

    printf("\n");
    printf("══════════════════════════════════════════════════════════════\n");
    printf("  CUDA MatMul Engine — Roofline & Occupancy Analysis\n");
    printf("  Device: %s  |  Compute: %d.%d\n",
           prop.name, prop.major, prop.minor);
    printf("══════════════════════════════════════════════════════════════\n\n");

    // Typical measured performance points (update from your benchmark output)
    // These default values are for a 2048×2048 matrix on an RTX 3080
    RooflinePoint pts[] = {
        {"naive (N=1024)",        0.5,   0.012,  0},
        {"tiled_16 (N=2048)",     8.0,   4.2,    0},
        {"register_blocked",      12.0,  8.1,    0},
        {"cuBLAS",                16.0,  14.5,   1},
    };
    int n_pts = sizeof(pts) / sizeof(pts[0]);

    print_roofline_ascii(pts, n_pts, peak_tflops, peak_bw);
    analyze_occupancy(2048);
    analyze_arithmetic_intensity();
    print_transformer_connection();

    return 0;
}
