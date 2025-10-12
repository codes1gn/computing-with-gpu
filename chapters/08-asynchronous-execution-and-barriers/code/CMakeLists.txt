cmake_minimum_required(VERSION 3.18)
project(Chapter08_AsyncBarrier CUDA CXX)

# Require C++17 for cuda::barrier
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Set CUDA architectures (Ampere 80, Hopper 90)
set(CMAKE_CUDA_ARCHITECTURES 80 90)

# CUDA compilation flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -G -g")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3 -use_fast_math")

# Include directories
include_directories(${CUDAToolkit_INCLUDE_DIRS})

# Example 1: Basic Asynchronous Barrier
add_executable(01_async_barrier_basic 01_async_barrier_basic.cu)
target_link_libraries(01_async_barrier_basic CUDA::cudart)

# Example 2: memcpy_async with Barrier
add_executable(02_memcpy_async_barrier 02_memcpy_async_barrier.cu)
target_link_libraries(02_memcpy_async_barrier CUDA::cudart)

# Example 3: Multi-stage Pipeline
add_executable(03_multi_stage_pipeline 03_multi_stage_pipeline.cu)
target_link_libraries(03_multi_stage_pipeline CUDA::cudart)

# Example 4: Warp Specialization
add_executable(04_warp_specialization 04_warp_specialization.cu)
target_link_libraries(04_warp_specialization CUDA::cudart)

# Install profiling script
install(PROGRAMS 05_profile_async.sh DESTINATION bin)

# Print build information
message(STATUS "CUDA Toolkit Version: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA Standard: ${CMAKE_CUDA_STANDARD}")

