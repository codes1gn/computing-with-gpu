# Chapter 18 Code Examples: TMA CUDA Programming In-Depth

This directory contains complete, runnable code examples for Chapter 18.

## Requirements

- **GPU**: NVIDIA Hopper architecture (H100, H800) or later (Compute Capability 9.0+)
- **CUDA Toolkit**: Version 12.0 or later
- **Compiler**: nvcc with C++17 support
- **CMake**: Version 3.18 or later

## Code Examples

### 01_basic_tma_load.cu
**Description**: Basic TMA load operation example

**Features**:
- Creates a 2D Tensor Map
- Uses TMA to load data from global memory to shared memory
- Demonstrates asynchronous barrier usage
- Verifies correctness

**Usage**:
```bash
./01_basic_tma_load
```

**Expected Output**:
```
=== Basic TMA Load Example ===
Matrix size: 128 x 128
Tile size: 16 x 16

✓ Tensor Map created successfully
Launching kernel with grid (8, 8) and block (256)
✓ Kernel executed successfully
✓ TMA load successful! All values match.
```

---

### 02_tma_store_example.cu
**Description**: TMA store operation with barriers

**Features**:
- Demonstrates both TMA load and store operations
- Applies data transformation (multiply by 2, add 1)
- Uses asynchronous barriers for synchronization
- Measures bandwidth utilization

**Usage**:
```bash
./02_tma_store_example
```

**Expected Output**:
```
=== TMA Store with Barriers Example ===
Matrix size: 256 x 256
Tile size: 16 x 16
Transformation: output = input * 2 + 1

✓ Tensor Maps created successfully
Launching kernel with grid (16, 16) and block (256)
✓ Kernel executed successfully
Execution time: 0.XXX ms
Bandwidth: XXX.XX GB/s
✓ TMA load/store successful! All values match.
```

---

### 03_multidim_tma_transfer.cu
**Description**: Multi-dimensional tensor transfer using TMA

**Features**:
- Demonstrates 3D TMA operations
- Processes batch of 2D tensors
- Applies element-wise transformation (sqrt)
- Shows how to handle multi-dimensional data

**Usage**:
```bash
./03_multidim_tma_transfer
```

**Expected Output**:
```
=== Multi-dimensional TMA Transfer Example ===
3D Tensor size: [8, 64, 64]
Tile size: [1, 16, 16]
Transformation: output = sqrt(input + 1)

✓ 3D Tensor Maps created successfully
Launching kernel with grid (4, 4, 8) and block (256)
✓ Kernel executed successfully
Execution time: 0.XXX ms
Bandwidth: XXX.XX GB/s
Bandwidth utilization: XX.XX%
✓ 3D TMA transfer successful! All values match.
```

---

### 04_optimized_gemm_tma.cu
**Description**: Optimized GEMM implementation using TMA with double buffering

**Features**:
- Implements matrix multiplication (C = A * B)
- Uses double buffering pipeline
- Overlaps data transfer and computation
- Compares with CPU reference implementation
- Measures GFLOPS performance

**Usage**:
```bash
# Default size (512x512x512)
./04_optimized_gemm_tma

# Custom size
./04_optimized_gemm_tma 1024 1024 1024
```

**Expected Output**:
```
=== Optimized GEMM with TMA ===
Matrix dimensions: C[512,512] = A[512,512] * B[512,512]
Tile size: [64, 64, 16]
Using double buffering pipeline

Computing reference result on CPU...
✓ CPU reference computed
✓ Tensor Maps created
Launching kernel with grid (8, 8) and block (256)
✓ Kernel executed successfully
Average execution time: X.XXX ms
Performance: XXX.XX GFLOPS (X.XXX TFLOPS)
Efficiency: X.XX% of H100 FP32 peak

Verifying results...
✓ GEMM verification passed!
Average error: 0.XXXXXX
```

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
make 01_basic_tma_load
```

### Using nvcc Directly

```bash
# Example 1
nvcc -arch=sm_90 -O3 -std=c++17 01_basic_tma_load.cu -o 01_basic_tma_load -lcuda

# Example 2
nvcc -arch=sm_90 -O3 -std=c++17 02_tma_store_example.cu -o 02_tma_store_example -lcuda

# Example 3
nvcc -arch=sm_90 -O3 -std=c++17 03_multidim_tma_transfer.cu -o 03_multidim_tma_transfer -lcuda

# Example 4
nvcc -arch=sm_90 -O3 -std=c++17 04_optimized_gemm_tma.cu -o 04_optimized_gemm_tma -lcuda
```

## Performance Notes

### Expected Performance on H100

| Example | Operation | Expected Bandwidth | Expected Performance |
|---------|-----------|-------------------|---------------------|
| 01 | Basic Load | ~250 GB/s | 75% utilization |
| 02 | Load + Store | ~280 GB/s | 84% utilization |
| 03 | 3D Transfer | ~270 GB/s | 81% utilization |
| 04 | GEMM | ~15 TFLOPS | ~22% of FP32 peak |

**Note**: Example 04 (GEMM) can achieve much higher performance (~500+ TFLOPS) when using Tensor Cores with FP16 data. The current implementation uses FP32 and standard CUDA cores for simplicity.

## Troubleshooting

### Error: "no kernel image is available for execution on the device"
**Solution**: Make sure you're compiling for sm_90 (Hopper) architecture:
```bash
nvcc -arch=sm_90 ...
```

### Error: "invalid device function"
**Solution**: Ensure you're running on a Hopper GPU (H100, H800, etc.)

### Error: "CUDA_ERROR_INVALID_PTX"
**Solution**: Update to CUDA Toolkit 12.0 or later

### Low Performance
**Possible causes**:
1. GPU is in low power mode - check with `nvidia-smi`
2. Thermal throttling - monitor GPU temperature
3. Other processes using the GPU - check with `nvidia-smi`

## Profiling

### Using Nsight Compute

```bash
# Profile with full metrics
ncu --set full --target-processes all ./01_basic_tma_load

# Profile specific metrics
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed \
./04_optimized_gemm_tma
```

### Using Nsight Systems

```bash
# Generate timeline
nsys profile --trace=cuda,nvtx -o timeline ./04_optimized_gemm_tma

# View in GUI
nsys-ui timeline.nsys-rep
```

## Learning Path

1. **Start with 01_basic_tma_load.cu**
   - Understand basic TMA load operation
   - Learn Tensor Map creation
   - Practice with asynchronous barriers

2. **Move to 02_tma_store_example.cu**
   - Add TMA store operations
   - Understand synchronization requirements
   - Measure bandwidth

3. **Explore 03_multidim_tma_transfer.cu**
   - Work with 3D tensors
   - Handle multi-dimensional data
   - Understand coordinate mapping

4. **Master 04_optimized_gemm_tma.cu**
   - Implement double buffering
   - Optimize for performance
   - Understand pipeline design

## Additional Resources

- **CUDA C++ Programming Guide**: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- **Hopper Architecture Whitepaper**: https://resources.nvidia.com/en-us-tensor-core
- **CUTLASS Library**: https://github.com/NVIDIA/cutlass
- **Nsight Compute**: https://developer.nvidia.com/nsight-compute

## License

These examples are provided for educational purposes as part of the GPU High-Performance Programming book.

## Contact

For questions or issues, please refer to the main book repository.

