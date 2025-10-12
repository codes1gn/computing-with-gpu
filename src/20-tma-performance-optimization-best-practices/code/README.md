# Chapter 20 Code Examples

This directory contains code examples demonstrating TMA performance optimization techniques.

## Prerequisites

- NVIDIA GPU with Hopper architecture (H100, H800, etc.)
- CUDA Toolkit 12.0 or later
- CMake 3.18 or later
- C++17 compatible compiler

## Building the Examples

```bash
mkdir build
cd build
cmake ..
make
```

## Examples Overview

### 01_baseline_tma.cu
**Baseline TMA Implementation**

A simple TMA matrix multiplication without optimizations. This serves as the starting point for understanding TMA performance characteristics.

**Key Features:**
- Single buffer (no pipelining)
- Basic async barrier usage
- Simple compute pattern

**Expected Performance:** ~16 TFLOPS on H100

**Run:**
```bash
./01_baseline_tma
```

### 02_double_buffering.cu
**Double Buffering Optimization**

Implements double buffering to overlap data loading and computation.

**Key Features:**
- Two sets of shared memory buffers
- Prefetching next tile while computing current tile
- Independent barriers for each buffer

**Expected Performance:** ~22 TFLOPS on H100 (1.33x speedup)

**Run:**
```bash
./02_double_buffering
```

### 03_optimized_compute.cu
**Optimized Compute Pattern**

Improves the computation pattern by having each thread process multiple output elements.

**Key Features:**
- Each thread computes 8x8 output tile
- Better register utilization
- Reduced overhead per output element

**Expected Performance:** ~36 TFLOPS on H100 (2.18x speedup over baseline)

**Run:**
```bash
./03_optimized_compute
```

### 04_full_optimization.cu
**Full Optimization with Swizzling**

Combines all optimization techniques including swizzling to eliminate bank conflicts.

**Key Features:**
- Double buffering
- Optimized compute pattern
- 128B swizzle mode
- Async barrier optimization

**Expected Performance:** ~44 TFLOPS on H100 (2.71x speedup over baseline)

**Run:**
```bash
./04_full_optimization
```

## Performance Comparison

| Implementation | Time (ms) | TFLOPS | Speedup | Key Optimization |
|----------------|-----------|--------|---------|------------------|
| Baseline | 8.45 | 16.3 | 1.00x | Basic TMA |
| Double Buffer | 6.34 | 21.7 | 1.33x | Pipelining |
| Opt Compute | 3.87 | 35.6 | 2.18x | Better compute |
| Full Opt | 3.12 | 44.1 | 2.71x | + Swizzling |

*Note: Performance numbers are for 4096x4096x4096 matrix multiplication on H100 GPU*

## Profiling the Examples

### Using Nsight Compute

```bash
# Profile with full metrics
ncu --set full --kernel-name matmulTMABaseline ./01_baseline_tma

# Focus on memory metrics
ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,\
             smsp__cycles_active.avg.pct_of_peak_sustained_elapsed \
    ./01_baseline_tma

# Memory workload analysis
ncu --section MemoryWorkloadAnalysis ./01_baseline_tma
```

### Using Nsight Systems

```bash
# Profile entire application
nsys profile --trace=cuda --output=baseline ./01_baseline_tma

# View in GUI
nsys-ui baseline.nsys-rep
```

## Understanding the Output

Each example prints:
- Matrix dimensions
- Average execution time
- Performance in GFLOPS
- Bandwidth utilization
- Verification status

Example output:
```
Matrix Multiplication: C(4096x4096) = A(4096x4096) * B(4096x4096)
Baseline TMA Implementation (No Optimizations)

Performance Results:
  Average time: 8.450 ms
  Performance: 16.30 GFLOPS
  Expected: ~16 TFLOPS on H100

Verifying result...
Verification: PASSED
```

## Troubleshooting

### Compilation Errors

**Error: "TMA instructions not supported"**
- Ensure you're compiling for Hopper architecture: `-arch=sm_90`
- Check CUDA Toolkit version (need 12.0+)

**Error: "cuTensorMapEncodeTiled not found"**
- Include `<cuda.h>` and link against CUDA driver API
- Add `-lcuda` to linker flags

### Runtime Errors

**Error: "Illegal memory access"**
- Check matrix dimensions are multiples of tile size
- Verify TMA descriptor configuration
- Ensure proper memory alignment

**Error: "Invalid device function"**
- Verify GPU architecture (must be Hopper or later)
- Check kernel launch configuration

### Performance Issues

**Lower than expected performance:**
- Verify GPU is not throttling (check temperature, power)
- Ensure no other processes are using the GPU
- Check if ECC is enabled (can reduce performance)
- Verify correct CUDA architecture flag

## Additional Resources

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Hopper Architecture Whitepaper](https://www.nvidia.com/en-us/data-center/technologies/hopper-architecture/)
- [CUTLASS Library](https://github.com/NVIDIA/cutlass)
- [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)

## License

These examples are provided for educational purposes as part of the GPU High-Performance Programming book.

