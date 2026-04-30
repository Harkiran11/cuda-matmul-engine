#pragma once

#include <cuda_runtime.h>

/**
 * kernels.cuh
 *
 * Declarations for all matrix multiplication kernel launchers.
 * Kernels operate on square matrices of size N x N stored in row-major order.
 * All inputs/outputs are device pointers (allocated with cudaMalloc).
 */

// Kernel 1: Naive global memory access — baseline
void launch_naive(
    const float* A,
    const float* B,
    float*       C,
    int          N,
    cudaStream_t stream = 0
);

// Kernel 2a: Shared memory tiled, tile size 16
void launch_tiled_16(
    const float* A,
    const float* B,
    float*       C,
    int          N,
    cudaStream_t stream = 0
);

// Kernel 2b: Shared memory tiled, tile size 32
void launch_tiled_32(
    const float* A,
    const float* B,
    float*       C,
    int          N,
    cudaStream_t stream = 0
);

// Kernel 3: Tiled + register blocking (2x2 output per thread)
void launch_register_blocked(
    const float* A,
    const float* B,
    float*       C,
    int          N,
    cudaStream_t stream = 0
);
