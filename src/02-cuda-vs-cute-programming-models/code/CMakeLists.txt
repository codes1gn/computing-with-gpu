cmake_minimum_required(VERSION 3.20)
project(ch02_cuda_vs_cute LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# Conservative default flags; real perf flags will be tuned later.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_executable(ch02_transpose_cuda 01_transpose_cuda.cu)
add_executable(ch02_transpose_cute 02_transpose_cute.cu)
add_executable(ch02_gemm_tile_cuda 03_gemm_tile_cuda.cu)
add_executable(ch02_gemm_tile_cute 04_gemm_tile_cute.cu)

# Common compile options (adjust later as needed)
foreach(tgt IN ITEMS ch02_transpose_cuda ch02_transpose_cute ch02_gemm_tile_cuda ch02_gemm_tile_cute)
  target_compile_options(${tgt} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O2;--expt-relaxed-constexpr>)
endforeach()

