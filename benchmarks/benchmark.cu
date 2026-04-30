/**
 * benchmark.cu
 *
 * Benchmarking harness for all matrix multiplication kernels.
 *
 * For each kernel and matrix size, this measures:
 *   - Wall-clock execution time (CUDA events, averaged over NUM_RUNS)
 *   - Effective TFLOP/s (teraflops per second)
 *   - Effective memory bandwidth (GB/s)
 *   - Arithmetic intensity (FLOP/byte)
 *   - % of cuBLAS performance
 *
 * Results are printed as a CSV-compatible table for plotting.
 *
 * Author: Harkiran Panesar
 */

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "../include/kernels.cuh"

// ─────────────────────────────────────────────────────────────────────────────
// Configuration
// ─────────────────────────────────────────────────────────────────────────────
#define NUM_WARMUP   5
#define NUM_RUNS     20
#define MAX_ERROR    1e-3f   // Max allowed deviation from reference (cuBLAS)

// Matrix sizes to benchmark
static const int SIZES[] = {256, 512, 1024, 2048, 4096};
static const int NUM_SIZES = sizeof(SIZES) / sizeof(SIZES[0]);

// ─────────────────────────────────────────────────────────────────────────────
// Error checking macros
// ─────────────────────────────────────────────────────────────────────────────
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d — %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));               \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t status = (call);                                         \
        if (status != CUBLAS_STATUS_SUCCESS) {                                  \
            fprintf(stderr, "cuBLAS error at %s:%d — code %d\n",               \
                    __FILE__, __LINE__, (int)status);                           \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// ─────────────────────────────────────────────────────────────────────────────
// Helper: initialize matrix with random floats in [-1, 1]
// ─────────────────────────────────────────────────────────────────────────────
static void rand_matrix(float* M, int N) {
    for (int i = 0; i < N * N; ++i)
        M[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: verify result against reference
// ─────────────────────────────────────────────────────────────────────────────
static bool verify(const float* ref, const float* test, int N, const char* name) {
    float max_err = 0.0f;
    float max_ref = 0.0f;
    for (int i = 0; i < N * N; ++i) {
        float err = fabsf(ref[i] - test[i]);
        float rv  = fabsf(ref[i]);
        if (err > max_err) max_err = err;
        if (rv  > max_ref) max_ref = rv;
    }
    float rel_err = (max_ref > 0) ? max_err / max_ref : max_err;
    bool pass = rel_err < MAX_ERROR;
    printf("  %-28s  %s  (max relative error: %.2e)\n",
           name, pass ? "PASS" : "FAIL", rel_err);
    return pass;
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: time a kernel launch (returns mean ms over NUM_RUNS)
// ─────────────────────────────────────────────────────────────────────────────
typedef void (*KernelFn)(const float*, const float*, float*, int, cudaStream_t);

static float time_kernel(KernelFn fn,
                         const float* d_A, const float* d_B, float* d_C,
                         int N)
{
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warmup
    for (int i = 0; i < NUM_WARMUP; ++i)
        fn(d_A, d_B, d_C, N, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed runs
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < NUM_RUNS; ++i)
        fn(d_A, d_B, d_C, N, 0);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return ms / NUM_RUNS;
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: time cuBLAS sgemm
// ─────────────────────────────────────────────────────────────────────────────
static float time_cublas(cublasHandle_t handle,
                         const float* d_A, const float* d_B, float* d_C,
                         int N)
{
    const float alpha = 1.0f, beta = 0.0f;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < NUM_WARMUP; ++i)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C, N));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < NUM_RUNS; ++i)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C, N));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / NUM_RUNS;
}

// ─────────────────────────────────────────────────────────────────────────────
// Print device info
// ─────────────────────────────────────────────────────────────────────────────
static void print_device_info() {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    printf("═══════════════════════════════════════════════════════════════\n");
    printf("  Device:          %s\n", prop.name);
    printf("  Compute cap:     %d.%d\n", prop.major, prop.minor);
    printf("  SMs:             %d\n", prop.multiProcessorCount);
    printf("  Global memory:   %.1f GB\n", prop.totalGlobalMem / 1e9);
    printf("  Shared mem/SM:   %zu KB\n", prop.sharedMemPerMultiprocessor / 1024);
    printf("  L2 cache:        %d MB\n", prop.l2CacheSize / (1024*1024));
    printf("  Memory bandwidth (theoretical): %.1f GB/s\n",
           2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1e6);
    printf("  Peak FP32 (theoretical):        %.2f TFLOP/s\n",
           2.0 * prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor
           * prop.clockRate / 1e9);
    printf("═══════════════════════════════════════════════════════════════\n\n");
}

// ─────────────────────────────────────────────────────────────────────────────
// Main benchmark loop
// ─────────────────────────────────────────────────────────────────────────────
int main(void) {
    srand(42);

    print_device_info();

    cublasHandle_t cublas;
    CUBLAS_CHECK(cublasCreate(&cublas));

    // CSV header — paste results into results/benchmark_results.csv
    printf("kernel,N,time_ms,tflops,bandwidth_GBs,arith_intensity,pct_cublas\n");

    for (int si = 0; si < NUM_SIZES; ++si) {
        int N = SIZES[si];
        size_t bytes = (size_t)N * N * sizeof(float);

        // Allocate host memory
        float* h_A   = (float*)malloc(bytes);
        float* h_B   = (float*)malloc(bytes);
        float* h_ref = (float*)malloc(bytes);
        float* h_out = (float*)malloc(bytes);
        rand_matrix(h_A, N);
        rand_matrix(h_B, N);

        // Allocate device memory
        float *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, bytes));
        CUDA_CHECK(cudaMalloc(&d_B, bytes));
        CUDA_CHECK(cudaMalloc(&d_C, bytes));
        CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

        fprintf(stderr, "\n[N = %d]\n", N);

        // ── cuBLAS reference ──────────────────────────────────────────────
        float t_cublas = time_cublas(cublas, d_A, d_B, d_C, N);
        CUDA_CHECK(cudaMemcpy(h_ref, d_C, bytes, cudaMemcpyDeviceToHost));

        double flops       = 2.0 * (double)N * N * N;
        double tflops_cub  = flops / (t_cublas * 1e-3) / 1e12;
        // Memory traffic: read A + B, write C (tiles reduce this but we report effective)
        double bw_cub      = 3.0 * bytes / (t_cublas * 1e-3) / 1e9;
        double ai_cub      = flops / (3.0 * bytes);

        printf("cuBLAS,%d,%.4f,%.4f,%.2f,%.2f,100.00\n",
               N, t_cublas, tflops_cub, bw_cub, ai_cub);

        // ── Kernel benchmarks ─────────────────────────────────────────────
        struct { const char* name; KernelFn fn; } kernels[] = {
            {"naive",            launch_naive           },
            {"tiled_16",         launch_tiled_16        },
            {"tiled_32",         launch_tiled_32        },
            {"register_blocked", launch_register_blocked},
        };
        int nk = sizeof(kernels) / sizeof(kernels[0]);

        fprintf(stderr, "  %-28s  %-6s  %s\n", "Kernel", "Status", "Error");
        fprintf(stderr, "  %-28s  %-6s  %s\n",
                "──────────────────────────", "──────", "───────────────────");

        for (int ki = 0; ki < nk; ++ki) {
            // Skip naive for large N — it's too slow to be informative
            if (strcmp(kernels[ki].name, "naive") == 0 && N > 1024) {
                fprintf(stderr, "  %-28s  SKIP  (too slow for N > 1024)\n",
                        kernels[ki].name);
                continue;
            }

            float t_ms = time_kernel(kernels[ki].fn, d_A, d_B, d_C, N);
            CUDA_CHECK(cudaMemcpy(h_out, d_C, bytes, cudaMemcpyDeviceToHost));
            verify(h_ref, h_out, N, kernels[ki].name);

            double tflops  = flops / (t_ms * 1e-3) / 1e12;
            double bw      = 3.0 * bytes / (t_ms * 1e-3) / 1e9;
            double ai      = flops / (3.0 * bytes);
            double pct     = (tflops / tflops_cub) * 100.0;

            printf("%s,%d,%.4f,%.4f,%.2f,%.2f,%.2f\n",
                   kernels[ki].name, N, t_ms, tflops, bw, ai, pct);
        }

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        free(h_A); free(h_B); free(h_ref); free(h_out);
    }

    cublasDestroy(cublas);
    printf("\nBenchmark complete. Paste CSV output into results/benchmark_results.csv\n");
    return 0;
}
