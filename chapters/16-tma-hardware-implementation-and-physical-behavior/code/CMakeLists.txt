cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(TMA_Hardware_Examples LANGUAGES CXX CUDA)

# ============================================================================
# Project Configuration
# ============================================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Export compile commands for IDE support
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ============================================================================
# CUDA Configuration
# ============================================================================

# Require CUDA 12.0 or later for TMA support
find_package(CUDAToolkit 12.0 REQUIRED)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Hopper architecture (sm_90)
    set(CMAKE_CUDA_ARCHITECTURES 90)
endif()

message(STATUS "CUDA Version: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")

# ============================================================================
# CUTLASS Configuration
# ============================================================================

# Try to find CUTLASS
if(DEFINED ENV{CUTLASS_PATH})
    set(CUTLASS_DIR $ENV{CUTLASS_PATH})
elseif(DEFINED CUTLASS_PATH)
    set(CUTLASS_DIR ${CUTLASS_PATH})
else()
    # Try common locations
    set(CUTLASS_SEARCH_PATHS
        "${CMAKE_SOURCE_DIR}/../../../external/cutlass"
        "${CMAKE_SOURCE_DIR}/../../external/cutlass"
        "/usr/local/cutlass"
        "$ENV{HOME}/cutlass"
    )
    
    foreach(SEARCH_PATH ${CUTLASS_SEARCH_PATHS})
        if(EXISTS "${SEARCH_PATH}/include/cute/tensor.hpp")
            set(CUTLASS_DIR ${SEARCH_PATH})
            break()
        endif()
    endforeach()
endif()

if(NOT DEFINED CUTLASS_DIR)
    message(FATAL_ERROR 
        "CUTLASS not found. Please set CUTLASS_PATH environment variable or CMake variable.\n"
        "Example: cmake -DCUTLASS_PATH=/path/to/cutlass .."
    )
endif()

if(NOT EXISTS "${CUTLASS_DIR}/include/cute/tensor.hpp")
    message(FATAL_ERROR 
        "CUTLASS directory found but cute/tensor.hpp not found.\n"
        "Please ensure CUTLASS 3.0+ is installed at: ${CUTLASS_DIR}"
    )
endif()

message(STATUS "CUTLASS Directory: ${CUTLASS_DIR}")

# ============================================================================
# Compiler Flags
# ============================================================================

# CUDA compiler flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-Wall")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-Wextra")

# Debug flags
set(CMAKE_CUDA_FLAGS_DEBUG "-g -G -O0")

# Release flags
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG")

# Enable verbose PTX for debugging (optional)
option(VERBOSE_PTX "Enable verbose PTX output" OFF)
if(VERBOSE_PTX)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xptxas=-v")
endif()

# Enable line info for profiling
option(ENABLE_LINEINFO "Enable line info for profiling" ON)
if(ENABLE_LINEINFO)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
endif()

# ============================================================================
# Include Directories
# ============================================================================

include_directories(
    ${CUTLASS_DIR}/include
    ${CUTLASS_DIR}/tools/util/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

# ============================================================================
# Helper Function to Add Examples
# ============================================================================

function(add_tma_example EXAMPLE_NAME SOURCE_FILE)
    add_executable(${EXAMPLE_NAME} ${SOURCE_FILE})
    
    target_compile_features(${EXAMPLE_NAME} 
        PUBLIC 
        cxx_std_17
        cuda_std_17
    )
    
    set_target_properties(${EXAMPLE_NAME} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
    
    # Link CUDA libraries
    target_link_libraries(${EXAMPLE_NAME}
        CUDA::cudart
        CUDA::cuda_driver
    )
    
    # Set output directory
    set_target_properties(${EXAMPLE_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    
    message(STATUS "Added example: ${EXAMPLE_NAME}")
endfunction()

# ============================================================================
# Add All Examples
# ============================================================================

# Example 01: Basic TMA Usage
add_tma_example(01_tma_basic_usage 01_tma_basic_usage.cu)

# Example 02: TMA Multicast
add_tma_example(02_tma_multicast 02_tma_multicast.cu)

# Example 03: TMA Performance Analysis
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/03_tma_performance_analysis.cu")
    add_tma_example(03_tma_performance_analysis 03_tma_performance_analysis.cu)
endif()

# Example 04: TMA vs Traditional
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/04_tma_vs_traditional.cu")
    add_tma_example(04_tma_vs_traditional 04_tma_vs_traditional.cu)
endif()

# Example 05: Advanced Patterns
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/05_tma_advanced_patterns.cu")
    add_tma_example(05_tma_advanced_patterns 05_tma_advanced_patterns.cu)
endif()

# Example 06: Swizzle Demo
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/06_tma_swizzle_demo.cu")
    add_tma_example(06_tma_swizzle_demo 06_tma_swizzle_demo.cu)
endif()

# Example 07: CUTLASS Integration
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/07_tma_cutlass_integration.cu")
    add_tma_example(07_tma_cutlass_integration 07_tma_cutlass_integration.cu)
endif()

# ============================================================================
# Testing (Optional)
# ============================================================================

option(BUILD_TESTING "Build tests" OFF)
if(BUILD_TESTING)
    enable_testing()
    
    # Add tests for each example
    add_test(NAME test_01_basic_usage 
             COMMAND 01_tma_basic_usage)
    
    add_test(NAME test_02_multicast 
             COMMAND 02_tma_multicast)
    
    # Add more tests as examples are created
endif()

# ============================================================================
# Installation (Optional)
# ============================================================================

option(INSTALL_EXAMPLES "Install example binaries" OFF)
if(INSTALL_EXAMPLES)
    install(TARGETS 
        01_tma_basic_usage
        02_tma_multicast
        DESTINATION bin
    )
endif()

# ============================================================================
# Print Configuration Summary
# ============================================================================

message(STATUS "")
message(STATUS "========================================")
message(STATUS "TMA Hardware Examples Configuration")
message(STATUS "========================================")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CUDA Version: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUTLASS Path: ${CUTLASS_DIR}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA Standard: ${CMAKE_CUDA_STANDARD}")
message(STATUS "Verbose PTX: ${VERBOSE_PTX}")
message(STATUS "Line Info: ${ENABLE_LINEINFO}")
message(STATUS "Build Testing: ${BUILD_TESTING}")
message(STATUS "========================================")
message(STATUS "")

# ============================================================================
# Custom Targets
# ============================================================================

# Target to build all examples
add_custom_target(all_examples
    DEPENDS
    01_tma_basic_usage
    02_tma_multicast
)

# Target to run all examples
add_custom_target(run_all_examples
    COMMAND ${CMAKE_BINARY_DIR}/bin/01_tma_basic_usage
    COMMAND ${CMAKE_BINARY_DIR}/bin/02_tma_multicast
    DEPENDS all_examples
    COMMENT "Running all TMA examples..."
)

# Target to clean build artifacts
add_custom_target(clean_all
    COMMAND ${CMAKE_COMMAND} -E remove_directory ${CMAKE_BINARY_DIR}/bin
    COMMAND ${CMAKE_COMMAND} -E remove_directory ${CMAKE_BINARY_DIR}/CMakeFiles
    COMMENT "Cleaning build artifacts..."
)

# ============================================================================
# Help Target
# ============================================================================

add_custom_target(help_examples
    COMMAND ${CMAKE_COMMAND} -E echo ""
    COMMAND ${CMAKE_COMMAND} -E echo "TMA Hardware Examples - Available Targets:"
    COMMAND ${CMAKE_COMMAND} -E echo "=========================================="
    COMMAND ${CMAKE_COMMAND} -E echo "  all_examples        - Build all examples"
    COMMAND ${CMAKE_COMMAND} -E echo "  run_all_examples    - Run all examples"
    COMMAND ${CMAKE_COMMAND} -E echo "  01_tma_basic_usage  - Build basic usage example"
    COMMAND ${CMAKE_COMMAND} -E echo "  02_tma_multicast    - Build multicast example"
    COMMAND ${CMAKE_COMMAND} -E echo "  clean_all           - Clean build artifacts"
    COMMAND ${CMAKE_COMMAND} -E echo ""
    COMMAND ${CMAKE_COMMAND} -E echo "Usage:"
    COMMAND ${CMAKE_COMMAND} -E echo "  make <target>"
    COMMAND ${CMAKE_COMMAND} -E echo ""
)

