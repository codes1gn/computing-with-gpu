# Chapter 23 Code Examples

This directory contains code examples for Chapter 23: CUTLASS GEMM In-Depth Implementation.

## Overview

The code examples demonstrate the progressive optimization of GEMM kernels, from a naive implementation to a highly optimized version achieving 90%+ of peak performance.

## Code Structure

### GEMM Versions

1. **v0_naive_gemm.cu** - Naive GEMM implementation (~10% peak performance)
2. **v1_tiled_gemm.cu** - Tiled GEMM with Shared Memory (~30% peak performance)
3. **v2_double_buffer_gemm.cu** - Double Buffering (~45% peak performance)
4. **v3_warp_tiled_gemm.cu** - Warp-level Tiling (~60% peak performance)
5. **v4_tma_gemm.cu** - TMA + Asynchronous Barrier (~75% peak performance)
6. **v5_wgmma_gemm.cu** - WGMMA + Warp Specialization (~85% peak performance)
7. **v6_cluster_gemm.cu** - Thread Block Cluster (~90% peak performance)
8. **v7_optimized_gemm.cu** - Full Optimization (~95% peak performance)

### Supporting Code

- **mainloop_impl.cu** - Complete Mainloop implementation
- **epilogue_impl.cu** - Complete Epilogue implementation
- **fused_gemm.cu** - Fused GEMM (GEMM + Bias + Activation)
- **production_gemm.hpp** - Production-ready GEMM implementation

### Exercises

- **exercises/ex1_warp_tiling_starter.cu** - Exercise 1 starter code
- **exercises/ex1_warp_tiling_solution.cu** - Exercise 1 solution
- **exercises/ex2_wgmma_starter.cu** - Exercise 2 starter code
- **exercises/ex2_wgmma_solution.cu** - Exercise 2 solution
- **exercises/ex3_fused_gemm_starter.cu** - Exercise 3 starter code
- **exercises/ex3_fused_gemm_solution.cu** - Exercise 3 solution

## Building

### Prerequisites

- CUDA Toolkit 12.0 or later
- CMake 3.18 or later
- CUTLASS library (included as submodule)
- NVIDIA GPU with Compute Capability 9.0 (Hopper) or later

### Build Instructions

```bash
# Clone the repository with submodules
git clone --recursive <repository-url>

# Create build directory
mkdir build && cd build

# Configure
cmake ..

# Build all examples
make -j

# Or build specific example
make v3_warp_tiled_gemm
```

## Running

### Basic Usage

```bash
# Run a specific GEMM version
./v3_warp_tiled_gemm

# Run with custom matrix size
./v3_warp_tiled_gemm 4096 4096 4096

# Run with verification
./v3_warp_tiled_gemm --verify
```

### Performance Profiling

```bash
# Profile with Nsight Compute
ncu --set full -o profile_v3 ./v3_warp_tiled_gemm

# View profile
ncu-ui profile_v3.ncu-rep

# Profile specific metrics
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed \
./v3_warp_tiled_gemm
```

## Performance Expectations

On NVIDIA H100 GPU with FP16 data type:

| Version | Performance (TFLOPS) | Efficiency | Key Optimization |
|---------|---------------------|------------|------------------|
| V0      | ~200                | ~10%       | Baseline         |
| V1      | ~600                | ~30%       | Shared Memory    |
| V2      | ~900                | ~45%       | Double Buffering |
| V3      | ~1200               | ~60%       | Warp Tiling      |
| V4      | ~1500               | ~75%       | TMA              |
| V5      | ~1700               | ~85%       | WGMMA            |
| V6      | ~1800               | ~90%       | Cluster          |
| V7      | ~1900               | ~95%       | Full Optimization|

## Troubleshooting

### Compilation Errors

**Error: `sm_90` not supported**
- Solution: Update CUDA Toolkit to version 12.0 or later

**Error: CUTLASS headers not found**
- Solution: Initialize git submodules: `git submodule update --init --recursive`

### Runtime Errors

**Error: Invalid device function**
- Solution: Ensure GPU has Compute Capability 9.0 or later

**Error: Out of memory**
- Solution: Reduce matrix size or batch size

### Performance Issues

**Performance much lower than expected**
- Check GPU is not throttling (use `nvidia-smi`)
- Ensure no other processes are using the GPU
- Verify correct CUDA architecture is being targeted

## Additional Resources

- [CUTLASS Documentation](https://github.com/NVIDIA/cutlass)
- [CuTe Tutorial](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cute/00_quickstart.md)
- [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)
- [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)

## License

See the main repository LICENSE file.

