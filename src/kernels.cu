/**
 * kernels.cu
 *
 * Matrix multiplication kernel implementations across three optimization levels.
 * Each kernel builds on the previous, isolating the performance impact of each
 * technique: memory coalescing, shared memory tiling, and register blocking.
 *
 * Tested on: NVIDIA GPUs (Turing/Ampere architecture)
 * Author: Harkiran Panesar
 */

#include "kernels.cuh"
#include <stdio.h>

// ─────────────────────────────────────────────────────────────────────────────
// KERNEL 1: Naive — one thread per output element, global memory only
// ─────────────────────────────────────────────────────────────────────────────
//
// Every thread reads an entire row of A and column of B from global memory.
// No reuse. Effective memory bandwidth is terrible because:
//   - Each element of A is read N times (once per output column)
//   - Each element of B is read N times (once per output row)
// This is the baseline we are trying to beat.
//
__global__ void matmul_naive(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}


// ─────────────────────────────────────────────────────────────────────────────
// KERNEL 2: Shared Memory Tiled
// ─────────────────────────────────────────────────────────────────────────────
//
// The core insight: if TILE_SIZE threads all need the same row of A and the
// same column of B, we can load a TILE_SIZE x TILE_SIZE block of each matrix
// into shared memory ONCE, then reuse it TILE_SIZE times before fetching the
// next tile. This reduces global memory traffic by a factor of TILE_SIZE.
//
// Arithmetic Intensity before tiling:  2N^3 FLOPs / 2N^3 bytes ≈ 1 FLOP/byte
// Arithmetic Intensity after tiling:   2N^3 FLOPs / (2N^3/T) bytes = T FLOP/byte
//
// With T=32: 32x improvement in arithmetic intensity.
//
template <int TILE_SIZE>
__global__ void matmul_tiled(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int N)
{
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    // Stride across tiles covering the K dimension
    int num_tiles = (N + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; ++t) {
        // Collaboratively load tile from A (coalesced access pattern)
        int a_col = t * TILE_SIZE + threadIdx.x;
        int b_row = t * TILE_SIZE + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] = (row < N && a_col < N)
            ? A[row * N + a_col] : 0.0f;

        tileB[threadIdx.y][threadIdx.x] = (b_row < N && col < N)
            ? B[b_row * N + col] : 0.0f;

        // All threads must finish loading before any thread computes
        __syncthreads();

        // Compute partial dot product using data in shared memory
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }

        // All threads must finish computing before the next tile is loaded
        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}


// ─────────────────────────────────────────────────────────────────────────────
// KERNEL 3: Tiled + Register Blocking (2x2 output per thread)
// ─────────────────────────────────────────────────────────────────────────────
//
// Each thread now computes a 2x2 block of output elements instead of one.
// This increases arithmetic intensity further without adding more shared memory
// traffic, because we reuse each loaded value twice.
//
// It also improves occupancy by reducing the number of threads needed while
// keeping the same shared memory utilization — giving the scheduler more
// flexibility to hide latency.
//
// This is conceptually similar to what cuBLAS and CUTLASS do internally,
// but with much larger register blocks (8x8 or 16x16).
//
#define REG_TILE 16
#define REG_BLOCK 2

__global__ void matmul_register_blocked(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int N)
{
    __shared__ float tileA[REG_TILE * REG_BLOCK][REG_TILE];
    __shared__ float tileB[REG_TILE][REG_TILE * REG_BLOCK];

    int block_row = blockIdx.y * (REG_TILE * REG_BLOCK);
    int block_col = blockIdx.x * (REG_TILE * REG_BLOCK);

    int ty = threadIdx.y;
    int tx = threadIdx.x;

    // Each thread accumulates a 2x2 register block
    float acc[REG_BLOCK][REG_BLOCK] = {{0.0f}};

    int num_tiles = (N + REG_TILE - 1) / REG_TILE;

    for (int t = 0; t < num_tiles; ++t) {
        // Load tiles collaboratively
        for (int i = 0; i < REG_BLOCK; ++i) {
            for (int j = 0; j < REG_BLOCK; ++j) {
                int r = block_row + ty + i * REG_TILE;
                int c = t * REG_TILE + tx;
                tileA[ty + i * REG_TILE][tx] = (r < N && c < N) ? A[r * N + c] : 0.0f;

                r = t * REG_TILE + ty;
                c = block_col + tx + j * REG_TILE;
                tileB[ty][tx + j * REG_TILE] = (r < N && c < N) ? B[r * N + c] : 0.0f;
            }
        }
        __syncthreads();

        // Compute 2x2 output block
        for (int k = 0; k < REG_TILE; ++k) {
            for (int i = 0; i < REG_BLOCK; ++i) {
                for (int j = 0; j < REG_BLOCK; ++j) {
                    acc[i][j] += tileA[ty + i * REG_TILE][k]
                               * tileB[k][tx + j * REG_TILE];
                }
            }
        }
        __syncthreads();
    }

    // Write 2x2 block to global memory
    for (int i = 0; i < REG_BLOCK; ++i) {
        for (int j = 0; j < REG_BLOCK; ++j) {
            int r = block_row + ty + i * REG_TILE;
            int c = block_col + tx + j * REG_TILE;
            if (r < N && c < N) C[r * N + c] = acc[i][j];
        }
    }
}


// ─────────────────────────────────────────────────────────────────────────────
// Explicit template instantiations
// ─────────────────────────────────────────────────────────────────────────────
template __global__ void matmul_tiled<16>(const float*, const float*, float*, int);
template __global__ void matmul_tiled<32>(const float*, const float*, float*, int);


// ─────────────────────────────────────────────────────────────────────────────
// Host-side kernel launchers
// ─────────────────────────────────────────────────────────────────────────────

void launch_naive(const float* A, const float* B, float* C, int N, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);
    matmul_naive<<<grid, block, 0, stream>>>(A, B, C, N);
}

void launch_tiled_16(const float* A, const float* B, float* C, int N, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);
    matmul_tiled<16><<<grid, block, 0, stream>>>(A, B, C, N);
}

void launch_tiled_32(const float* A, const float* B, float* C, int N, cudaStream_t stream) {
    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (N + 31) / 32);
    matmul_tiled<32><<<grid, block, 0, stream>>>(A, B, C, N);
}

void launch_register_blocked(const float* A, const float* B, float* C, int N, cudaStream_t stream) {
    dim3 block(REG_TILE, REG_TILE);
    dim3 grid((N + REG_TILE * REG_BLOCK - 1) / (REG_TILE * REG_BLOCK),
              (N + REG_TILE * REG_BLOCK - 1) / (REG_TILE * REG_BLOCK));
    matmul_register_blocked<<<grid, block, 0, stream>>>(A, B, C, N);
}
