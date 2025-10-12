cmake_minimum_required(VERSION 3.18)
project(Chapter06_ThreadBlockCluster CUDA CXX)

# Require C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Set CUDA architectures for Hopper (compute capability 9.0)
set(CMAKE_CUDA_ARCHITECTURES 90)

# CUDA compilation flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -G")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3")

# Include directories
include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# Example 1: Basic Cluster Launch
add_executable(01_cluster_basic
    01_cluster_basic.cu
)
target_link_libraries(01_cluster_basic
    CUDA::cudart
)

# Example 2: Distributed Shared Memory Access
add_executable(02_distributed_smem
    02_distributed_smem.cu
)
target_link_libraries(02_distributed_smem
    CUDA::cudart
)

# Example 3: Cluster Synchronization
add_executable(03_cluster_sync
    03_cluster_sync.cu
)
target_link_libraries(03_cluster_sync
    CUDA::cudart
)

# Example 4: Cluster GEMM Optimization
add_executable(04_cluster_gemm
    04_cluster_gemm.cu
)
target_link_libraries(04_cluster_gemm
    CUDA::cudart
)

# Set output directory
set_target_properties(
    01_cluster_basic
    02_distributed_smem
    03_cluster_sync
    04_cluster_gemm
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# Install profiling script
install(PROGRAMS 05_profile_cluster.sh
        DESTINATION bin)

# Print configuration
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA Compiler: ${CMAKE_CUDA_COMPILER}")
message(STATUS "CUDA Version: ${CUDAToolkit_VERSION}")

