cmake_minimum_required(VERSION 3.18)
project(cuda_matmul LANGUAGES CXX CUDA)

# ─── CUDA settings ────────────────────────────────────────────────────────────
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD  17)

# Target architectures — covers Maxwell through Hopper
# Remove architectures older than your GPU to reduce compile time
set(CMAKE_CUDA_ARCHITECTURES "60;70;75;80;86;89;90")

# Build type
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -use_fast_math")
set(CMAKE_CUDA_FLAGS         "${CMAKE_CUDA_FLAGS} -lineinfo --expt-relaxed-constexpr")

# ─── Include directories ──────────────────────────────────────────────────────
include_directories(${CMAKE_SOURCE_DIR}/include)

# ─── Find CUDA libraries ──────────────────────────────────────────────────────
find_package(CUDAToolkit REQUIRED)

# ─── Kernel library ───────────────────────────────────────────────────────────
add_library(kernels STATIC src/kernels.cu)
target_include_directories(kernels PUBLIC include)
set_target_properties(kernels PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# ─── Benchmark executable ─────────────────────────────────────────────────────
add_executable(benchmark benchmarks/benchmark.cu)
target_link_libraries(benchmark PRIVATE kernels CUDA::cublas)
set_target_properties(benchmark PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# ─── Roofline analysis executable ─────────────────────────────────────────────
add_executable(roofline profiling/roofline.cu)
target_link_libraries(roofline PRIVATE kernels)
set_target_properties(roofline PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# ─── Print build summary ──────────────────────────────────────────────────────
message(STATUS "Build type:          ${CMAKE_BUILD_TYPE}")
message(STATUS "CUDA architectures:  ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA toolkit:        ${CUDAToolkit_VERSION}")
