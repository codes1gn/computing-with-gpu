cmake_minimum_required(VERSION 3.18)
project(Chapter20_TMA_Performance_Optimization CUDA CXX)

# Require C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Set CUDA architecture for Hopper (sm_90)
set(CMAKE_CUDA_ARCHITECTURES 90)

# CUDA compilation flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")

# Add include directories
include_directories(${CUDAToolkit_INCLUDE_DIRS})

# Example 1: Baseline TMA
add_executable(01_baseline_tma 01_baseline_tma.cu)
target_link_libraries(01_baseline_tma CUDA::cudart CUDA::cuda_driver)

# Example 2: Double Buffering (placeholder - to be implemented)
# add_executable(02_double_buffering 02_double_buffering.cu)
# target_link_libraries(02_double_buffering CUDA::cudart CUDA::cuda_driver)

# Example 3: Optimized Compute (placeholder - to be implemented)
# add_executable(03_optimized_compute 03_optimized_compute.cu)
# target_link_libraries(03_optimized_compute CUDA::cudart CUDA::cuda_driver)

# Example 4: Full Optimization (placeholder - to be implemented)
# add_executable(04_full_optimization 04_full_optimization.cu)
# target_link_libraries(04_full_optimization CUDA::cudart CUDA::cuda_driver)

# Set output directory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Print configuration
message(STATUS "CUDA Toolkit Version: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")

