# Chapter 21 Code Examples

This directory contains code examples for Chapter 21: TMA Advanced Usage and Case Studies.

## Prerequisites

- NVIDIA GPU with Hopper architecture (compute capability 9.0+)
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

## Running the Examples

### Example 1: Multi-Stage TMA Pipeline

Demonstrates a 3-stage pipeline using TMA for efficient data loading with overlapped computation.

```bash
./01_tma_multistage_pipeline
```

**Key Concepts:**
- Multi-stage buffering (3 stages)
- Asynchronous barrier synchronization
- Pipeline ramp-up and ramp-down
- Overlapping load, compute, and store operations

**Expected Output:**
```
=== TMA Multi-Stage Pipeline Demo ===

Running 3-stage TMA pipeline with 10 tiles
✓ Verification passed!
Execution time: X.XXX ms

Running 3-stage TMA pipeline with 100 tiles
✓ Verification passed!
Execution time: X.XXX ms
```

### Example 2: TMA with Thread Block Cluster

Demonstrates using TMA with Thread Block Clusters for efficient cross-CTA data sharing.

```bash
./02_tma_cluster
```

**Key Concepts:**
- Thread Block Cluster configuration (2×2)
- Distributed Shared Memory
- Cross-CTA data exchange
- Cluster-wide synchronization
- TMA multicast

**Expected Output:**
```
=== TMA Thread Block Cluster Demo ===

Device: NVIDIA H100
Compute Capability: 9.0

Testing TMA Cluster Data Exchange
Expected sum per warp: XXXX.XX
Actual results (first 4 warps):
  Warp 0: XXXX.XX
  Warp 1: XXXX.XX
  ...

Testing TMA Cluster Multicast
Results by CTA rank:
  CTA 0, Warp 0: XXX.XX (expected: XXX.XX)
  CTA 1, Warp 0: XXX.XX (expected: XXX.XX)
  ...

=== All tests completed ===
```

## Code Structure

Each example follows this structure:

1. **Header and Includes**: CUDA runtime, cooperative groups, barriers
2. **Constants and Macros**: Tile sizes, error checking macros
3. **Device Functions**: Helper functions for computation and reduction
4. **Kernel Functions**: Main CUDA kernels demonstrating TMA techniques
5. **Host Functions**: Setup, execution, and verification
6. **Main Function**: Entry point with test cases

## Performance Notes

- These examples are designed for educational purposes and demonstrate concepts clearly
- For production use, consider additional optimizations:
  - Larger tile sizes for better data reuse
  - Integration with Tensor Cores for computation
  - More sophisticated memory access patterns
  - Tuning for specific problem sizes

## Troubleshooting

**Error: "Thread Block Clusters require compute capability 9.0 or higher"**
- Solution: These examples require a Hopper GPU (H100, H800, etc.)

**Error: "CUDA error: invalid device function"**
- Solution: Ensure you're compiling for sm_90 architecture
- Check CMakeLists.txt: `set(CMAKE_CUDA_ARCHITECTURES 90)`

**Compilation warnings about barriers**
- These are expected for some CUDA versions
- Ensure you're using CUDA 12.0 or later for best compatibility

## Further Reading

- Chapter 16: TMA Hardware Implementation
- Chapter 17: TMA Conceptual Model
- Chapter 18: TMA CUDA Programming
- Chapter 19: TMA CuTe Programming
- Chapter 20: TMA Performance Optimization

## License

These examples are part of the "GPU High-Performance Programming" book.

