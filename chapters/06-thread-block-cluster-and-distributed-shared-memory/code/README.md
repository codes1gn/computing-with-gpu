# Chapter 06 Code Examples

This directory contains code examples for Chapter 06: Thread Block Cluster and Distributed Shared Memory.

## Requirements

- **CUDA Toolkit**: 12.0 or later
- **GPU**: NVIDIA Hopper architecture (Compute Capability 9.0+)
  - H100, H800, or later
- **CMake**: 3.18 or later
- **Compiler**: GCC 9+ or Clang 10+
- **Nsight Compute**: For performance profiling (optional)

## Code Examples

### 01_cluster_basic.cu
Basic Thread Block Cluster demonstration:
- Compile-time cluster launch using `__cluster_dims__`
- Runtime cluster launch using `cudaLaunchKernelEx`
- Cluster indexing and rank queries
- Simple data exchange between blocks

### 02_distributed_smem.cu
Distributed Shared Memory access patterns:
- Remote shared memory read operations
- Remote shared memory write operations
- Atomic operations on distributed shared memory
- Distributed histogram implementation

### 03_cluster_sync.cu
Cluster synchronization mechanisms:
- Basic `cluster.sync()` usage
- Multi-stage computation with synchronization
- Arrive-wait pattern for hiding latency
- Ring reduction using cluster synchronization

### 04_cluster_gemm.cu
Matrix multiplication optimization using clusters:
- Traditional tiled GEMM (baseline)
- Cluster-optimized GEMM with cooperative loading
- Performance comparison
- Result verification

### 05_profile_cluster.sh
Nsight Compute profiling script:
- Automated profiling of all examples
- Collection of cluster-specific metrics
- Report generation and analysis

## Building the Examples

### Using CMake (Recommended)

```bash
# Create build directory
mkdir build
cd build

# Configure
cmake ..

# Build all examples
make

# Or build specific example
make 01_cluster_basic
```

### Manual Compilation

```bash
# Example: Compile 01_cluster_basic.cu
nvcc -arch=sm_90 -std=c++17 \
     -o 01_cluster_basic \
     01_cluster_basic.cu

# Example: Compile with debug info
nvcc -arch=sm_90 -std=c++17 -G -lineinfo \
     -o 01_cluster_basic \
     01_cluster_basic.cu
```

## Running the Examples

### Basic Execution

```bash
# From build directory
./bin/01_cluster_basic
./bin/02_distributed_smem
./bin/03_cluster_sync
./bin/04_cluster_gemm
```

### With Profiling

```bash
# Run profiling script
cd ..  # Back to code directory
./05_profile_cluster.sh

# View reports
ncu-ui profiling_reports/01_cluster_basic.ncu-rep
```

## Expected Output

### 01_cluster_basic
```
Chapter 06: Thread Block Cluster Basic Example
================================================
Device: NVIDIA H100 (CC 9.0)
Thread Block Clusters are supported!

=== Testing Compile-Time Cluster Launch ===
Launching kernel with grid(4, 4) and block(256)
Cluster size: (2, 2, 1)
...
Compile-time cluster test PASSED

=== Testing Runtime Cluster Launch ===
...
Runtime cluster test PASSED
```

### 02_distributed_smem
```
Chapter 06: Distributed Shared Memory Example
==============================================
Device: NVIDIA H100 (CC 9.0)

=== Testing Distributed Shared Memory Read ===
Distributed read test PASSED

=== Testing Distributed Shared Memory Write ===
Distributed write test PASSED

=== Testing Distributed Histogram ===
Distributed histogram test PASSED
```

### 03_cluster_sync
```
Chapter 06: Cluster Synchronization Example
============================================
Device: NVIDIA H100 (CC 9.0)

=== Testing Basic Cluster Synchronization ===
Basic cluster sync test PASSED

=== Testing Multi-Stage Computation ===
Multi-stage computation test PASSED
```

### 04_cluster_gemm
```
Chapter 06: Cluster GEMM Example
=================================
Device: NVIDIA H100 (CC 9.0)

Matrix dimensions: M=256, N=256, K=256
Tile size: 16
Cluster size: 2x2

Traditional GEMM: 0.152 ms
Cluster GEMM:     0.105 ms
Speedup:          1.45x

✓ Results match!
```

## Performance Notes

### Cluster Size Selection

The examples use small cluster sizes (2x2 or 4x1) for demonstration. For production code:
- Query maximum cluster size: `cudaOccupancyMaxPotentialClusterSize()`
- Experiment with different sizes
- Balance between data sharing and synchronization overhead

### Occupancy Considerations

Using clusters may reduce occupancy. Monitor with:
```bash
ncu --metrics sm__warps_active.avg.pct_of_peak ./bin/04_cluster_gemm
```

### Memory Access Patterns

For best performance:
- Minimize remote shared memory accesses
- Use coalesced access patterns
- Batch data transfers when possible

## Troubleshooting

### "Thread Block Clusters require Compute Capability 9.0+"

**Problem**: Running on GPU without Hopper architecture support.

**Solution**: These examples require H100 or later GPU. For older GPUs, the code will not run.

### Kernel Launch Failure

**Problem**: `cudaErrorInvalidConfiguration` or `cudaErrorInvalidClusterSize`

**Possible causes**:
- Grid dimensions not multiple of cluster dimensions
- Cluster size exceeds hardware limit
- Insufficient resources (shared memory, registers)

**Solution**:
```cuda
// Query maximum cluster size
int max_cluster_size;
cudaOccupancyMaxPotentialClusterSize(&max_cluster_size, kernel, ...);

// Adjust cluster size accordingly
int cluster_size = min(desired_size, max_cluster_size);
```

### Synchronization Deadlock

**Problem**: Kernel hangs or times out.

**Possible causes**:
- Conditional synchronization
- Mismatched sync calls across blocks

**Solution**:
- Ensure all threads in cluster reach `cluster.sync()`
- Avoid conditional barriers
- Use `cuda-gdb` to identify deadlock location

### Poor Performance

**Problem**: Cluster version slower than traditional version.

**Possible causes**:
- Cluster size too large (low occupancy)
- Too many synchronizations
- Inefficient remote memory access patterns

**Solution**:
- Profile with Nsight Compute
- Reduce cluster size
- Minimize sync frequency
- Optimize memory access patterns

## Additional Resources

- [CUDA C++ Programming Guide - Thread Block Clusters](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#thread-block-clusters)
- [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)
- [Cooperative Groups Documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups)
- [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)

## License

These examples are provided for educational purposes as part of the "Computing with GPU" book.

