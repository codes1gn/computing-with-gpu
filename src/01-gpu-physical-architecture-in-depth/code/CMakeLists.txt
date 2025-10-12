cmake_minimum_required(VERSION 3.18)
project(Chapter01_GPU_Physical_Architecture CUDA CXX)

# Require C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Set CUDA architectures (adjust based on your GPU)
# Hopper: 90, Ampere: 80/86, Turing: 75, Volta: 70
set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 90)

# CUDA compilation flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")

# Example 1: Query Device Properties
add_executable(01_query_device_properties
    01_query_device_properties.cu
)
target_link_libraries(01_query_device_properties
    CUDA::cudart
)

# Example 2: Simple Kernel
add_executable(02_simple_kernel
    02_simple_kernel.cu
)
target_link_libraries(02_simple_kernel
    CUDA::cudart
)

# Make profiling script executable
add_custom_command(TARGET 02_simple_kernel POST_BUILD
    COMMAND chmod +x ${CMAKE_CURRENT_SOURCE_DIR}/03_profile_with_ncu.sh
    COMMENT "Making profiling script executable"
)

# Print build information
message(STATUS "Chapter 01: GPU Physical Architecture In-Depth")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA Toolkit: ${CUDAToolkit_VERSION}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")

