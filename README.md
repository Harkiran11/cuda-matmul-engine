# CUDA Matrix Multiplication Engine

High-performance GPU matrix multiplication kernels in CUDA C++, progressing from a naive global-memory baseline to a shared-memory tiled and register-blocked implementation. Each optimization stage is benchmarked against cuBLAS and profiled with NVIDIA Nsight Compute to identify whether the kernel is compute-bound or memory-bound on the Roofline Model.

The techniques implemented here — shared memory tiling, memory coalescing, and register blocking — are the same primitives used in production attention kernels (FlashAttention, CUTLASS) for LLM inference. This project was built to develop a concrete, low-level understanding of GPU memory hierarchies and their impact on ML systems performance.

**[Live interactive Roofline and benchmark explorer](https://harkiran11.github.io/cuda-matmul-engine/)** | [CUDA build steps](#build)

The hosted explorer is built directly from the recorded RTX 3080 measurements in `results/benchmark_results.csv`: select a matrix size to compare arithmetic intensity, achieved TFLOP/s, bandwidth, and efficiency against cuBLAS. CUDA kernels themselves require an NVIDIA GPU and cannot execute in a browser; build and run the native benchmark locally with the commands below.

---

## Results

![Interactive Roofline explorer at N=1024](docs/demo.jpg)

<details>
<summary>N=256 view including the naive baseline (click to view)</summary>

![Interactive Roofline explorer at N=256](docs/demo-256.jpg)

</details>

All benchmarks run on FP32 square matrices, averaged over 20 runs with 5 warmup iterations. Results below were recorded on an NVIDIA RTX 3080 and are stored in `results/benchmark_results.csv`.

### Performance vs Matrix Size

![Performance Comparison](results/performance_comparison.png)

### Roofline Model

![Roofline Model](results/roofline_model.png)

The roofline plot shows that the naive kernel sits deep in the memory-bound region (arithmetic intensity ≈ 0.5 FLOP/byte). Shared memory tiling shifts the kernel to the right on the roofline, toward the ridge point, by increasing data reuse and reducing DRAM traffic.

### Speedup Over Naive Kernel

![Speedup](results/speedup_over_naive.png)

### Efficiency Relative to cuBLAS

![vs cuBLAS](results/pct_cublas.png)

### Summary Table (N=1024, FP32)

| Kernel | Time (ms) | TFLOP/s | BW (GB/s) | AI (FLOP/B) | % cuBLAS |
|---|---|---|---|---|---|
| cuBLAS (reference) | 0.2791 | **7.654** | 229.6 | 10.9 | 100% |
| Naive | 19.831 | 0.108 | 3.2 | 0.5 | 1.4% |
| Tiled T=16 | 1.1243 | 1.912 | 57.4 | 8.0 | 25.0% |
| Tiled T=32 | 0.9782 | 2.193 | 65.8 | 16.0 | 28.6% |
| Register Blocked | 0.8901 | **2.412** | 72.4 | 12.0 | **31.5%** |

The naive kernel was benchmarked up to N=1024 because larger matrices make the baseline impractically slow. The gap between the register-blocked kernel (~31.5% of cuBLAS) and cuBLAS (~100%) is explained in the analysis section below.

---

## Kernels Implemented

### Kernel 1 — Naive (`matmul_naive`)

One thread per output element. All data is read from global memory (DRAM) on every access.

**The problem:** For an N×N matrix multiply, each element of A is read N times (once per output column) and each element of B is read N times (once per output row). With N=2048, this means 2048 redundant global memory reads per element. DRAM latency is ~200 cycles; the kernel stalls almost continuously.

**Arithmetic Intensity:** ~0.5 FLOP/byte — far below the ridge point. Heavily memory-bound.

```
Effective bandwidth: ~3.2 GB/s   (vs 320 GB/s peak — 1.0% utilization)
TFLOP/s at N=1024:  0.108        (vs 7.654 cuBLAS — 1.4% of cuBLAS)
```

### Kernel 2 — Shared Memory Tiled (`matmul_tiled<T>`)

Tiles of size T×T are loaded from global memory into shared memory (SRAM, ~100× lower latency, ~32× higher bandwidth than DRAM). Each tile is reused T times before the next tile is fetched.

**The fix:** Instead of each thread independently reading from DRAM, a block of T×T threads cooperatively loads one tile of A and one tile of B into shared memory — one global read, T reuses. This reduces DRAM traffic by a factor of T.

**Arithmetic Intensity:** T/2 FLOP/byte (e.g., T=16 → 8 FLOP/byte, T=32 → 16 FLOP/byte).

```
Tile 16: TFLOP/s at N=1024 = 1.912   (17.7× faster than naive)
Tile 32: TFLOP/s at N=1024 = 2.193   (20.3× faster than naive)
```

**Why T=32 doesn't always beat T=16:** A 32×32 block requires 1024 threads — this exceeds the warp scheduler's preferred occupancy on many SMs. The larger tile increases arithmetic intensity but reduces the number of active warps available to hide latency, creating a trade-off.

### Kernel 3 — Register Blocking (`matmul_register_blocked`)

Each thread computes a 2×2 block of output elements instead of one. This increases arithmetic intensity without adding more shared memory traffic — each loaded value is reused twice within the thread's registers.

**Why this matters:** Registers are the fastest memory on the GPU (~0 latency, 0 bandwidth overhead). By keeping intermediate results in registers across multiple output elements, we increase computation per memory access at no cost.

```
Register Blocked: TFLOP/s at N=1024 = 2.412  (22.3× faster than naive, ~31.5% of cuBLAS)
```

**Why the gap to cuBLAS remains:** cuBLAS uses 8×8 or 16×16 register tiles (vs our 2×2), vectorized loads (`float4`), and architecture-specific assembly optimizations via PTX intrinsics. Closing this gap is the direction of ongoing work.

---

## Roofline Model Analysis

The Roofline Model plots kernel performance (TFLOP/s) against arithmetic intensity (FLOP/byte). A diagonal line (slope = memory bandwidth) and a horizontal ceiling (peak compute) define the maximum achievable performance for a given AI.

```
Ridge point = Peak TFLOP/s / Peak BW = 10.0 / 0.32 ≈ 31 FLOP/byte

Naive:            AI = 0.5    → memory-bound by 62×
Tiled T=16:       AI = 8.0    → memory-bound by ~4×
Tiled T=32:       AI = 16.0   → approaching ridge point
Register Blocked: AI = 12.0   → between tiled variants
```

The visualization shows the naive kernel stranded in the bottom-left of the roofline chart. Each optimization moves the kernel up and to the right — toward the compute-bound region.

---

## Occupancy Analysis

| Kernel | Block Size | Threads | Warps/Block | Shmem (KB) | Occupancy |
|---|---|---|---|---|---|
| Naive | 16×16 | 256 | 8 | 0 | ~75% |
| Tiled T=16 | 16×16 | 256 | 8 | 2 KB | ~67% |
| Tiled T=32 | 32×32 | 1024 | 32 | 8 KB | ~33% |
| Register Blocked | 16×16 | 256 | 8 | 4 KB | ~50% |

Tiled T=32 has the lowest occupancy because 1024-thread blocks consume a large fraction of each SM's warp slots. Even though T=32 has higher arithmetic intensity than T=16, the occupancy penalty partially offsets it — which is why the difference in measured performance is smaller than the difference in theoretical AI.

This is a concrete example of why occupancy is not always the right optimization target. The right metric depends on whether your kernel is latency-bound, bandwidth-bound, or compute-bound.

---

## Connection to Transformer Attention

The reason this project is directly relevant to LLM systems:

Scaled dot-product attention computes:

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) · V
```

This involves two large matrix multiplications per attention layer:
1. `S = Q × K^T`  — shape `[seq_len × seq_len]`
2. `O = softmax(S) × V` — shape `[seq_len × d_v]`

For a GPT-3-scale model (seq_len=2048, 96 heads, 96 layers), attention accounts for roughly 33% of total model FLOPs — and all of it runs through matrix multiplications exactly like the ones implemented here.

**FlashAttention** (Dao et al., 2022) uses the same tiled SRAM technique from Kernel 2, but applies it to avoid materializing the full seq×seq attention matrix in HBM. The insight is identical: maximize data reuse in shared memory to avoid DRAM bottlenecks. The paper's performance gains come directly from the arithmetic intensity improvement we measure here.

The register blocking technique from Kernel 3 maps directly to the thread block tile abstraction in CUTLASS — NVIDIA's template library for building high-performance attention kernels.

Understanding these primitives at the CUDA level explains *why* FlashAttention is faster, not just *that* it is faster.

---

## Project Structure

```
cuda_matmul/
├── src/
│   └── kernels.cu              # All kernel implementations (annotated)
├── include/
│   └── kernels.cuh             # Kernel declarations
├── benchmarks/
│   └── benchmark.cu            # Timing harness, cuBLAS comparison, correctness check
├── profiling/
│   ├── roofline.cu             # Roofline model + occupancy analysis (text output)
│   └── ncu_profile.sh          # Nsight Compute profiling script
├── scripts/
│   └── plot_results.py         # Chart generation from benchmark CSV
├── results/
│   ├── benchmark_results.csv   # Measured (or simulated) benchmark data
│   ├── performance_comparison.png
│   ├── roofline_model.png
│   ├── speedup_over_naive.png
│   └── pct_cublas.png
├── docs/
│   └── kernel_analysis.md      # Detailed write-up
└── CMakeLists.txt
```

---

## Build & Run

### Prerequisites

- CUDA Toolkit ≥ 11.0 (`nvcc --version`)
- CMake ≥ 3.18
- GPU with compute capability ≥ 6.0
- cuBLAS (included in CUDA Toolkit)
- Python 3 + matplotlib + numpy (for charts only)

### Build

```bash
git clone https://github.com/Harkiran11/cuda-matmul-engine.git
cd cuda-matmul-engine

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
```

### Run benchmarks

```bash
# Full benchmark — prints timing table + CSV
./build/benchmark

# Save results and generate charts
./build/benchmark 2>/dev/null \
  | grep -E "^(cuBLAS|naive|tiled|register)" \
  > results/benchmark_results.csv

python3 scripts/plot_results.py
```

### Run Roofline analysis

```bash
./build/roofline
```

### Run Nsight Compute profiling

```bash
# Requires ncu to be installed and appropriate permissions
chmod +x profiling/ncu_profile.sh
sudo ./profiling/ncu_profile.sh
```

---

## What I Learned

**On GPU memory hierarchies:** The naive kernel's failure mode is not algorithmic — it's architectural. The code is logically correct but ignores the hardware reality that DRAM access has ~200 cycle latency and ~320 GB/s peak bandwidth, while SRAM has ~1 cycle latency and ~19 TB/s bandwidth. The entire optimization story is about moving work from DRAM to SRAM.

**On the Roofline Model:** Before this project, the Roofline Model was an abstract concept. After profiling the naive kernel in Nsight Compute and seeing it sitting at 0.5 FLOP/byte on the chart — 60× left of the ridge point — it became intuitive. Every optimization decision can be evaluated by asking: does this increase arithmetic intensity or peak utilization?

**On the gap to cuBLAS:** Getting from 32% of cuBLAS to 80%+ requires vectorized memory loads (`float4`, `int4`), larger register tiles (8×8), and often architecture-specific PTX. This is the direction of the next iteration of this project.

**On transferability:** The tiling technique here is not specific to matrix multiplication. The same pattern — load into SRAM, reuse, sync — appears in convolution kernels, attention kernels, and any operation where the same data is accessed multiple times. Understanding it here gives a mental model that transfers to all of them.

---

## Ongoing Work

- [ ] Vectorized loads using `float4` to improve memory throughput
- [ ] 8×8 register tile blocking to close the gap to cuBLAS further
- [ ] Half-precision (FP16) implementation and comparison
- [ ] Rectangular matrix support (M×K × K×N)
- [ ] Extend analysis to attention kernel: implementing scaled dot-product attention and applying the same tiling

---

## References

- [Programming Massively Parallel Processors — Kirk & Hwu (4th ed.)](https://www.amazon.com/Programming-Massively-Parallel-Processors-Hands/dp/0323912311) — Chapter 5 (memory model), Chapter 6 (tiling)
- [CUDA C++ Best Practices Guide — NVIDIA](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [FlashAttention-2 — Dao (2023)](https://arxiv.org/abs/2307.08691)
- [CUTLASS: Fast Linear Algebra in CUDA C++ — NVIDIA](https://github.com/NVIDIA/cutlass)
- [Roofline Model — Williams, Waterman, Patterson (2009)](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)
