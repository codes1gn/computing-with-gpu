# CMakeLists.txt for Chapter 23: CUTLASS GEMM In-Depth Implementation

cmake_minimum_required(VERSION 3.18)
project(Chapter23_CUTLASS_GEMM CUDA CXX)

# Set C++ and CUDA standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Set CUDA architectures (Hopper = sm_90)
set(CMAKE_CUDA_ARCHITECTURES 90)

# CUDA compiler flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -use_fast_math")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler -Wall")

# Include directories
include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
include_directories(${CMAKE_SOURCE_DIR}/external/cutlass/include)
include_directories(${CMAKE_SOURCE_DIR}/external/cutlass/tools/util/include)

# Note: This is a placeholder CMakeLists.txt
# Actual code examples would be added here

# Example targets (to be implemented):
# add_executable(v0_naive_gemm v0_naive_gemm.cu)
# add_executable(v1_tiled_gemm v1_tiled_gemm.cu)
# add_executable(v2_double_buffer_gemm v2_double_buffer_gemm.cu)
# add_executable(v3_warp_tiled_gemm v3_warp_tiled_gemm.cu)
# add_executable(v4_tma_gemm v4_tma_gemm.cu)
# add_executable(v5_wgmma_gemm v5_wgmma_gemm.cu)
# add_executable(v6_cluster_gemm v6_cluster_gemm.cu)
# add_executable(v7_optimized_gemm v7_optimized_gemm.cu)

# Link libraries
# target_link_libraries(v0_naive_gemm CUDA::cudart CUDA::cublas)

message(STATUS "Chapter 23 CUTLASS GEMM build configured")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA Compiler: ${CMAKE_CUDA_COMPILER}")

