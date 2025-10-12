cmake_minimum_required(VERSION 3.18)
project(Chapter19_TMA_CuTe_Examples CUDA CXX)

# Set C++ and CUDA standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDAToolkit 12.0 REQUIRED)

# Set CUDA architectures (Hopper = sm_90)
set(CMAKE_CUDA_ARCHITECTURES 90)

# CUTLASS/CuTe path (adjust as needed)
set(CUTLASS_DIR "${CMAKE_SOURCE_DIR}/../../../../cutlass" CACHE PATH "Path to CUTLASS repository")

if(NOT EXISTS ${CUTLASS_DIR})
    message(WARNING "CUTLASS not found at ${CUTLASS_DIR}. Please set CUTLASS_DIR to the correct path.")
    message(WARNING "You can clone CUTLASS with: git clone https://github.com/NVIDIA/cutlass.git")
endif()

# Include directories
include_directories(${CUTLASS_DIR}/include)
include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# Compiler flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -use_fast_math")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-extended-lambda")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-Wall")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-Wextra")

# Add executables
add_executable(01_basic_tma_load 01_basic_tma_load.cu)
target_link_libraries(01_basic_tma_load CUDA::cudart)

# Print configuration
message(STATUS "")
message(STATUS "Configuration Summary:")
message(STATUS "  CUDA Version: ${CUDAToolkit_VERSION}")
message(STATUS "  CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  CUTLASS Directory: ${CUTLASS_DIR}")
message(STATUS "  C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  CUDA Standard: ${CMAKE_CUDA_STANDARD}")
message(STATUS "")

