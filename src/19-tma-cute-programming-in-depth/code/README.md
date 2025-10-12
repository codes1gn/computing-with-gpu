# Chapter 19 Code Examples

This directory contains code examples for Chapter 19: TMA CuTe Programming In-Depth.

## Prerequisites

### Hardware Requirements
- NVIDIA GPU with Hopper architecture (SM 9.0) or newer
- Recommended: H100, H800, or newer

### Software Requirements
- CUDA Toolkit 12.0 or later
- CMake 3.18 or later
- C++ compiler with C++17 support (GCC 11+, Clang 14+)
- CUTLASS library (v3.4.0 or later)

## Setup

### 1. Install CUDA Toolkit

Download and install from: https://developer.nvidia.com/cuda-downloads

Verify installation:
```bash
nvcc --version
```

### 2. Clone CUTLASS

```bash
cd /path/to/your/workspace
git clone https://github.com/NVIDIA/cutlass.git
cd cutlass
git checkout v3.4.0  # or later
```

### 3. Build Examples

```bash
cd chapters/19-tma-cute-programming-in-depth/code
mkdir build && cd build

# Configure (adjust CUTLASS_DIR if needed)
cmake .. -DCUTLASS_DIR=/path/to/cutlass

# Build
make -j$(nproc)
```

## Examples

### 01_basic_tma_load.cu

**Description**: Demonstrates basic TMA load operation using CuTe abstractions.

**Features**:
- TMA load from global memory to shared memory
- CuTe tensor and layout abstractions
- Row sum computation as example processing
- Performance measurement and verification

**Usage**:
```bash
./01_basic_tma_load
```

**Expected Output**:
```
Device: NVIDIA H100 PCIe
Compute Capability: 9.0

Matrix size: 1024 x 1024
Memory: 4.00 MB

Launching kernel...
Grid: (8, 8, 1)
Block: (256, 1, 1)

Verifying results...
✓ Results are correct!

Performance:
  Average time: 0.15 ms
  Bandwidth: 53.3 GB/s
  Throughput: 6.99 GElements/s

✓ Example completed successfully!
```

## Code Structure

Each example follows this structure:

```cpp
// 1. Include headers
#include <cute/tensor.hpp>
#include <cute/atom/copy_atom.hpp>

// 2. Define kernel
__global__ void exampleKernel(...) {
    // Allocate shared memory
    // Define layouts
    // Create tensors
    // Perform TMA operations
    // Process data
}

// 3. Host code
int main() {
    // Check GPU capability
    // Allocate memory
    // Launch kernel
    // Verify results
    // Report performance
}
```

## Troubleshooting

### Error: "This example requires Hopper (SM 9.0) or newer GPU"

**Solution**: This code requires a Hopper GPU. If you don't have access to one, you can:
- Use NVIDIA's cloud services (e.g., NGC)
- Modify the code to use older copy methods (cp.async for Ampere)

### Error: "CUTLASS not found"

**Solution**: Make sure CUTLASS is cloned and the path is correct:
```bash
cmake .. -DCUTLASS_DIR=/correct/path/to/cutlass
```

### Compilation Error: "undefined reference to cute::..."

**Solution**: Make sure you're using CUDA 12.0+ and the correct compiler flags:
```bash
nvcc --version  # Should be 12.0 or later
```

### Runtime Error: "invalid device function"

**Solution**: Ensure the code is compiled for the correct architecture:
```bash
# Check your GPU's compute capability
nvidia-smi --query-gpu=compute_cap --format=csv

# Rebuild with correct architecture
cmake .. -DCMAKE_CUDA_ARCHITECTURES=90
make clean && make
```

## Performance Tips

1. **Tile Size**: Adjust tile size based on your problem:
   - Smaller tiles (64x64): Better for high occupancy
   - Larger tiles (128x128): Better for bandwidth utilization

2. **Thread Block Size**: Experiment with different block sizes:
   - 128 threads: Good for small tiles
   - 256 threads: Balanced
   - 512 threads: Good for large tiles

3. **Swizzle Mode**: Enable swizzle for better shared memory access:
   ```cpp
   auto smem_layout = composition(
       Swizzle<3, 2, 3>{},  // 128B swizzle
       make_layout(make_shape(Int<128>{}, Int<128>{}))
   );
   ```

## Additional Resources

- **CUTLASS Documentation**: https://docs.nvidia.com/cutlass/
- **CuTe Guide**: https://docs.nvidia.com/cutlass/media/docs/cpp/cute/
- **Hopper Tuning Guide**: https://docs.nvidia.com/cuda/hopper-tuning-guide/
- **CUDA Programming Guide**: https://docs.nvidia.com/cuda/cuda-c-programming-guide/

## License

These examples are provided for educational purposes as part of the GPU High-Performance Programming book.

