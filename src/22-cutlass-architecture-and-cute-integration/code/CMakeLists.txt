cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(Chapter22_CUTLASS_Examples LANGUAGES CXX CUDA)

# Set C++ and CUDA standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUTLASS directory (can be set via command line: -DCUTLASS_DIR=/path/to/cutlass)
set(CUTLASS_DIR "" CACHE PATH "Path to CUTLASS root directory")

if(NOT CUTLASS_DIR)
  message(FATAL_ERROR "Please set CUTLASS_DIR to the CUTLASS root directory")
endif()

# Include CUTLASS headers
include_directories(${CUTLASS_DIR}/include)
include_directories(${CUTLASS_DIR}/tools/util/include)
include_directories(${CUTLASS_DIR}/examples/common)

# Set CUDA architectures
# Hopper: 90, Ampere: 80, Turing: 75
set(CMAKE_CUDA_ARCHITECTURES "90" CACHE STRING "CUDA architectures")

# CUDA compiler flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -g -G")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3 -use_fast_math")

# Enable verbose output for debugging
option(VERBOSE_BUILD "Enable verbose build output" OFF)
if(VERBOSE_BUILD)
  set(CMAKE_VERBOSE_MAKEFILE ON)
endif()

# Function to add CUTLASS example
function(add_cutlass_example NAME SOURCE)
  add_executable(${NAME} ${SOURCE})
  
  # Set CUDA properties
  set_target_properties(${NAME} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
  )
  
  # Link CUDA runtime
  target_link_libraries(${NAME} PRIVATE cuda cudart)
  
  # Set output directory
  set_target_properties(${NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
endfunction()

# Core examples
message(STATUS "Configuring core examples...")

# Example 01: Minimal CUTLASS GEMM
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/01_cutlass_gemm_minimal.cu)
  add_cutlass_example(01_cutlass_gemm_minimal 01_cutlass_gemm_minimal.cu)
  message(STATUS "  Added: 01_cutlass_gemm_minimal")
endif()

# Example 02: Device Layer
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/02_device_layer.cu)
  add_cutlass_example(02_device_layer 02_device_layer.cu)
  message(STATUS "  Added: 02_device_layer")
endif()

# Example 03: Kernel Layer
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/03_kernel_layer.cu)
  add_cutlass_example(03_kernel_layer 03_kernel_layer.cu)
  message(STATUS "  Added: 03_kernel_layer")
endif()

# Example 04: Mainloop Collective
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/04_mainloop_collective.cu)
  add_cutlass_example(04_mainloop_collective 04_mainloop_collective.cu)
  message(STATUS "  Added: 04_mainloop_collective")
endif()

# Example 05: CuTe Layout GEMM
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/05_cute_layout_gemm.cu)
  add_cutlass_example(05_cute_layout_gemm 05_cute_layout_gemm.cu)
  message(STATUS "  Added: 05_cute_layout_gemm")
endif()

# Example 06: CuTe Tensor Operations
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/06_cute_tensor_ops.cu)
  add_cutlass_example(06_cute_tensor_ops 06_cute_tensor_ops.cu)
  message(STATUS "  Added: 06_cute_tensor_ops")
endif()

# Example 09: Custom Tile Shape
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/09_custom_tile_shape.cu)
  add_cutlass_example(09_custom_tile_shape 09_custom_tile_shape.cu)
  message(STATUS "  Added: 09_custom_tile_shape")
endif()

# Example 10: Custom Epilogue
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/10_custom_epilogue.cu)
  add_cutlass_example(10_custom_epilogue 10_custom_epilogue.cu)
  message(STATUS "  Added: 10_custom_epilogue")
endif()

# Example 12: Optimization Comparison
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/12_optimization_comparison.cu)
  add_cutlass_example(12_optimization_comparison 12_optimization_comparison.cu)
  message(STATUS "  Added: 12_optimization_comparison")
endif()

# Example 13: Production GEMM
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/13_production_gemm.cu)
  add_cutlass_example(13_production_gemm 13_production_gemm.cu)
  message(STATUS "  Added: 13_production_gemm")
endif()

# Exercises
message(STATUS "Configuring exercises...")

# Exercise 1: Tile Shape
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/exercises/ex1_tile_shape_starter.cu)
  add_cutlass_example(ex1_tile_shape_starter exercises/ex1_tile_shape_starter.cu)
  message(STATUS "  Added: ex1_tile_shape_starter")
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/exercises/ex1_tile_shape_solution.cu)
  add_cutlass_example(ex1_tile_shape_solution exercises/ex1_tile_shape_solution.cu)
  message(STATUS "  Added: ex1_tile_shape_solution")
endif()

# Exercise 2: Epilogue
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/exercises/ex2_epilogue_starter.cu)
  add_cutlass_example(ex2_epilogue_starter exercises/ex2_epilogue_starter.cu)
  message(STATUS "  Added: ex2_epilogue_starter")
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/exercises/ex2_epilogue_solution.cu)
  add_cutlass_example(ex2_epilogue_solution exercises/ex2_epilogue_solution.cu)
  message(STATUS "  Added: ex2_epilogue_solution")
endif()

# Exercise 3: TMA/WGMMA
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/exercises/ex3_tma_wgmma_starter.cu)
  add_cutlass_example(ex3_tma_wgmma_starter exercises/ex3_tma_wgmma_starter.cu)
  message(STATUS "  Added: ex3_tma_wgmma_starter")
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/exercises/ex3_tma_wgmma_solution.cu)
  add_cutlass_example(ex3_tma_wgmma_solution exercises/ex3_tma_wgmma_solution.cu)
  message(STATUS "  Added: ex3_tma_wgmma_solution")
endif()

# Print configuration summary
message(STATUS "")
message(STATUS "=== Configuration Summary ===")
message(STATUS "CUTLASS directory: ${CUTLASS_DIR}")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA standard: ${CMAKE_CUDA_STANDARD}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Output directory: ${CMAKE_BINARY_DIR}/bin")
message(STATUS "============================")
message(STATUS "")

# Installation (optional)
install(DIRECTORY ${CMAKE_BINARY_DIR}/bin/
        DESTINATION bin
        USE_SOURCE_PERMISSIONS)

# Testing (optional)
option(BUILD_TESTING "Build tests" OFF)
if(BUILD_TESTING)
  enable_testing()
  
  # Add tests for each example
  add_test(NAME test_01_cutlass_gemm_minimal
           COMMAND 01_cutlass_gemm_minimal)
  
  add_test(NAME test_13_production_gemm
           COMMAND 13_production_gemm)
endif()

# Documentation
message(STATUS "")
message(STATUS "Build instructions:")
message(STATUS "  mkdir build && cd build")
message(STATUS "  cmake .. -DCUTLASS_DIR=/path/to/cutlass")
message(STATUS "  make -j8")
message(STATUS "  ./bin/01_cutlass_gemm_minimal")
message(STATUS "")

