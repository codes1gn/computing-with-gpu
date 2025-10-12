cmake_minimum_required(VERSION 3.18)
project(TMA_Advanced_Examples CUDA CXX)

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
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -G")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3 -use_fast_math")

# Example 1: Multi-stage Pipeline
add_executable(01_tma_multistage_pipeline
    01_tma_multistage_pipeline.cu
)
target_link_libraries(01_tma_multistage_pipeline
    CUDA::cudart
)

# Example 2: TMA with Cluster
add_executable(02_tma_cluster
    02_tma_cluster.cu
)
target_link_libraries(02_tma_cluster
    CUDA::cudart
)

# Print build information
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA Compiler: ${CMAKE_CUDA_COMPILER}")
message(STATUS "CUDA Version: ${CUDAToolkit_VERSION}")

