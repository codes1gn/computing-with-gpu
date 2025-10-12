# CMakeLists.txt for Chapter 18: TMA CUDA Programming In-Depth

cmake_minimum_required(VERSION 3.18)
project(Chapter18_TMA_CUDA CUDA CXX)

# Require C++17 for cuda::barrier
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Set CUDA architecture (Hopper = sm_90)
set(CMAKE_CUDA_ARCHITECTURES 90)

# CUDA compilation flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math")

# Include directories
include_directories(${CUDAToolkit_INCLUDE_DIRS})

# Example 1: Basic TMA Load
add_executable(01_basic_tma_load 01_basic_tma_load.cu)
target_link_libraries(01_basic_tma_load CUDA::cudart CUDA::cuda_driver)
set_target_properties(01_basic_tma_load PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# Example 2: TMA Store with Barriers
add_executable(02_tma_store_example 02_tma_store_example.cu)
target_link_libraries(02_tma_store_example CUDA::cudart CUDA::cuda_driver)
set_target_properties(02_tma_store_example PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# Example 3: Multi-dimensional TMA Transfer
add_executable(03_multidim_tma_transfer 03_multidim_tma_transfer.cu)
target_link_libraries(03_multidim_tma_transfer CUDA::cudart CUDA::cuda_driver)
set_target_properties(03_multidim_tma_transfer PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# Example 4: Optimized GEMM with TMA
add_executable(04_optimized_gemm_tma 04_optimized_gemm_tma.cu)
target_link_libraries(04_optimized_gemm_tma CUDA::cudart CUDA::cuda_driver)
set_target_properties(04_optimized_gemm_tma PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# Print configuration
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA Compiler: ${CMAKE_CUDA_COMPILER}")
message(STATUS "CUDA Toolkit: ${CUDAToolkit_VERSION}")

