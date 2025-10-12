# CMakeLists.txt for Chapter 24: Comprehensive Performance Optimization and Tuning

cmake_minimum_required(VERSION 3.18)
project(Chapter24_Performance_Optimization CUDA CXX)

# Require C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Set CUDA architectures (Hopper = sm_90)
set(CMAKE_CUDA_ARCHITECTURES 90)

# CUDA compilation flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -use_fast_math")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")  # For profiling

# Add include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CUDAToolkit_INCLUDE_DIRS})

# Example 1: Performance Baseline
add_executable(01_performance_baseline
    01_performance_baseline.cu
)
target_link_libraries(01_performance_baseline
    CUDA::cudart
)

# Example 2: GPU Profiler Demo
add_executable(02_gpu_profiler_demo
    02_gpu_profiler_demo.cu
)
target_link_libraries(02_gpu_profiler_demo
    CUDA::cudart
)

# Example 3: Matrix Multiplication Baseline
add_executable(03_matmul_baseline
    03_matmul_baseline.cu
)
target_link_libraries(03_matmul_baseline
    CUDA::cudart
    CUDA::cublas
)

# Example 4: Matrix Multiplication Optimized
add_executable(04_matmul_optimized
    04_matmul_optimized.cu
)
target_link_libraries(04_matmul_optimized
    CUDA::cudart
    CUDA::cublas
)

# Set output directory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Print configuration
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA Compiler: ${CMAKE_CUDA_COMPILER}")
message(STATUS "CUDA Version: ${CUDAToolkit_VERSION}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")

# Custom targets for profiling
add_custom_target(profile_ncu
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/profile_with_ncu.sh
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running Nsight Compute profiling..."
)

add_custom_target(profile_nsys
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/profile_with_nsys.sh
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running Nsight Systems profiling..."
)

# Installation
install(TARGETS 
    01_performance_baseline
    02_gpu_profiler_demo
    03_matmul_baseline
    04_matmul_optimized
    DESTINATION bin
)

# Copy scripts
install(DIRECTORY scripts/
    DESTINATION scripts
    FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                     GROUP_READ GROUP_EXECUTE
                     WORLD_READ WORLD_EXECUTE
)

