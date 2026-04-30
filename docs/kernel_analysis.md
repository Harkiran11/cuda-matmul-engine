# Kernel Analysis: Shared Memory Tiling and the Roofline Model

*Harkiran Panesar — April 2026*

This document describes the reasoning behind each optimization decision in this project, the hardware model that motivates them, and the quantitative results.

---

## The Hardware Model

An NVIDIA GPU organizes computation into Streaming Multiprocessors (SMs). Each SM has:

- **Registers:** ~65,536 32-bit registers per SM. Access latency: ~1 cycle. Bandwidth: effectively unlimited (multiple register file reads per cycle per warp).
- **Shared memory (SRAM):** 48–100 KB per SM depending on configuration. Access latency: ~1–2 cycles. Bandwidth: ~19 TB/s aggregate across all SMs on a modern GPU.
- **L1/L2 cache:** 128 KB L1 per SM, ~40 MB L2 per chip. Access latency: ~28 cycles (L1), ~200 cycles (L2).
- **Global memory (HBM/GDDR):** Several GB. Access latency: ~200–400 cycles. Bandwidth: ~320–900 GB/s depending on GPU.

A kernel's performance is determined by which level of the memory hierarchy it spends most of its time waiting on. The goal of memory optimization is to maximize time spent using registers and shared memory, and minimize time spent waiting on global memory.

---

## Why Naive Fails

The naive kernel has one thread per output element C[i][j]. To compute C[i][j], it reads row i of A and column j of B:

```cpp
for (int k = 0; k < N; ++k)
    sum += A[i * N + k] * B[k * N + j];
```

For an N×N multiply:
- Total FLOPs: `2 * N^3`
- Total bytes read: `2 * N^2 * 4` bytes (A and B, each element read... ideally once)

But the problem is that multiple threads read the same data. Thread (i, j) and thread (i, j+1) both read row i of A — but neither knows about the other's reads, so both go to DRAM independently.

In a 16×16 thread block computing a 16×16 tile of C:
- Each element of A is read 16 times (once per thread in that row of the block)
- Each element of B is read 16 times (once per thread in that column of the block)

Effective bytes read: `2 * N^2 * N * 4 = 2 * N^3 * 4` bytes (N times more than necessary).

**Arithmetic Intensity = 2N^3 FLOPs / (2 * N^3 * 4 bytes) = 0.5 FLOP/byte.**

At 320 GB/s bandwidth and 0.5 FLOP/byte, the maximum achievable performance is:
`0.5 × 320 = 160 GFLOP/s = 0.16 TFLOP/s`

Against a peak of 10+ TFLOP/s, this is a 62× deficit from memory bottleneck alone.

---

## The Tiling Solution

The tiling kernel changes the access pattern so that T×T threads collaboratively load one tile of A and one tile of B into shared memory — one global read, T reuses.

```
Load tile A[i:i+T][k:k+T] into shmem  ← one DRAM read for T^2 floats
Load tile B[k:k+T][j:j+T] into shmem  ← one DRAM read for T^2 floats
Barrier (__syncthreads)
Compute partial dot product from shmem  ← T^2 multiplications, no DRAM
Barrier (__syncthreads)
Move to next tile
```

**Bytes read from DRAM (tiled):** `2 * N^2 * (N/T) * T * 4 = 2 * N^2 * N * 4 / T`
(We still read all of A and B, but each element is only read once, shared among T threads)

Wait — actually, with T threads reading the same tile, the per-thread load is reduced by T:

`Effective bytes per thread = 2 * N^2 * 4 / T`

**Arithmetic Intensity (tiled) = 2N^3 / (2 * N^2 * 4 * N / T) = T/2 FLOP/byte**

For T=16: **8 FLOP/byte**. For T=32: **16 FLOP/byte**.

This is the fundamental insight: each doubling of tile size doubles arithmetic intensity.

---

## Why T=32 Does Not Always Win

T=32 has higher arithmetic intensity than T=16. But higher AI does not automatically mean faster execution. There are two competing effects:

**Effect 1 — Occupancy:** A T=32 tile requires a 32×32 = 1024-thread block. Most SMs support 1024–2048 threads total, meaning only 1–2 blocks can be active simultaneously. With fewer active warps, the SM has less ability to hide memory latency through warp switching.

**Effect 2 — Shared memory:** A 32×32 tile for both A and B requires `2 × 32 × 32 × 4 = 8 KB` of shared memory per block. With 96 KB available per SM (Ampere), this limits concurrent blocks to 12 — but thread limits (1024 threads at 2048 max) already restrict it to 2. The shared memory is not the bottleneck here; threads are.

**Net result:** At smaller matrix sizes (N ≤ 512), T=16 can outperform T=32 because higher occupancy compensates for lower AI. At larger sizes, T=32 pulls ahead because memory latency becomes dominant and the AI advantage matters more.

This illustrates why GPU optimization is not monotone: improving one metric (AI) while degrading another (occupancy) may help or hurt depending on whether the kernel is latency-bound or bandwidth-bound at that problem size.

---

## Register Blocking

The register-blocked kernel assigns each thread a 2×2 output block instead of one element. This means each loaded value from shared memory is used twice within the thread's registers, increasing AI without additional SRAM traffic.

**Why registers are valuable:** Registers have zero latency and effectively unlimited bandwidth within a warp. Storing an intermediate value in a register across two multiply-accumulate operations costs nothing — whereas re-loading it from shared memory costs ~1–2 cycles per access.

For our 2×2 register block:
- Each element of the A tile is multiplied against 2 elements of the B tile (once per output row)
- Each element of the B tile is multiplied against 2 elements of the A tile (once per output column)
- Data reuse factor: 2× per element

**Arithmetic Intensity:** Approximately `T × reg_block_size / 2` FLOP/byte ≈ 12 FLOP/byte for our configuration.

Production kernels use 8×8 or 16×16 register blocks, which is why cuBLAS achieves much higher arithmetic intensity (and therefore higher performance) than our implementation.

---

## Gap to cuBLAS: What We Are Missing

Our best kernel achieves ~32% of cuBLAS performance at N=2048. The remaining gap comes from several factors we have not yet implemented:

**1. Vectorized loads:** cuBLAS uses 128-bit loads (`float4`, `int4`) to maximize memory throughput per instruction. Our kernels use 32-bit (`float`) loads, which issue 4× more load instructions for the same data.

**2. Larger register tiles:** cuBLAS uses 8×8 or 16×16 per-thread output tiles vs our 2×2. This dramatically increases AI at the cost of register pressure — the trade-off requires careful register allocation to avoid spilling to local memory (which is global memory in disguise).

**3. Double buffering:** While threads compute on tile N in registers, the next tile (N+1) can be loaded into a second set of shared memory buffers. This hides memory latency by overlapping computation and memory access. cuBLAS implements this with asynchronous memory copies (`cp.async` in PTX).

**4. PTX intrinsics and architecture-specific code:** cuBLAS is compiled specifically for each GPU architecture using hand-tuned PTX and SASS (assembly), allowing it to use architecture-specific instructions (e.g., `mma.sync` on Ampere for tensor core operations).

These are the directions for future iterations of this project.

---

## Connection to Production ML Systems

The work in this project directly underlies how attention in transformers is computed efficiently:

**Standard attention** computes `softmax(QK^T / sqrt(d)) × V`. The naive implementation materializes the full `seq_len × seq_len` attention matrix in HBM, which for seq_len=2048 requires 2048×2048×4 ≈ 16 MB per head — and must be written and read twice (once for softmax, once for the V multiply).

**FlashAttention** applies exactly the tiling technique from Kernel 2 to avoid this. Instead of materializing the full attention matrix, it tiles Q, K, and V into blocks that fit in SRAM, computes the softmax incrementally within each tile, and never writes the full attention matrix to HBM. The result is a 2–4× speedup for long sequences, driven entirely by the arithmetic intensity improvement we study here.

The connection is direct:
- Our tile = FlashAttention's block size
- Our `__syncthreads` barrier = FlashAttention's synchronization point
- Our arithmetic intensity analysis = the paper's I/O complexity analysis

Understanding the kernel-level mechanics makes it possible to reason about FlashAttention's performance claims from first principles, not just empirically.
