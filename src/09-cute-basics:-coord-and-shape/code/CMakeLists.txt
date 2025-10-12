cmake_minimum_required(VERSION 3.18)
project(Chapter09_CuTe_Basics CUDA CXX)

# Set C++ and CUDA standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Set CUDA architectures (Hopper = sm_90)
set(CMAKE_CUDA_ARCHITECTURES 90)

# CUTLASS path (adjust this to your CUTLASS installation)
set(CUTLASS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../external/cutlass" CACHE PATH "Path to CUTLASS")

# Include directories
include_directories(
    ${CUTLASS_DIR}/include
    ${CUTLASS_DIR}/tools/util/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Compiler flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -G")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3")

# Example 1: Coord Basic Operations
add_executable(01_coord_basic 01_coord_basic.cu)
target_compile_options(01_coord_basic PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Example 2: Shape Basic Operations
add_executable(02_shape_basic 02_shape_basic.cu)
target_compile_options(02_shape_basic PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Example 3: Coord and Shape Synergy
add_executable(03_coord_shape 03_coord_shape.cu)
target_compile_options(03_coord_shape PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Example 4: Multi-dimensional Indexing
add_executable(04_multidim_indexing 04_multidim_indexing.cu)
target_compile_options(04_multidim_indexing PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Example 5: CuTe vs CUDA Comparison
add_executable(05_cute_vs_cuda 05_cute_vs_cuda.cu)
target_compile_options(05_cute_vs_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Example 6: Advanced Concepts (IntTuple, idx2crd, cosize, print)
add_executable(06_advanced_concepts 06_advanced_concepts.cu)
target_compile_options(06_advanced_concepts PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Example 7: Layout Algebra Preview (compatible, coalesce, flatten, composition)
add_executable(07_layout_algebra_preview 07_layout_algebra_preview.cu)
target_compile_options(07_layout_algebra_preview PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Print configuration
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUTLASS Directory: ${CUTLASS_DIR}")
message(STATUS "CUDA Toolkit Include: ${CUDAToolkit_INCLUDE_DIRS}")

