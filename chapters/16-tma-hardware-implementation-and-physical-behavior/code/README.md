# TMA Hardware Implementation - Code Examples

This directory contains complete, runnable code examples demonstrating TMA (Tensor Memory Accelerator) hardware features and usage patterns.

## 📋 Overview

All examples are designed to run on NVIDIA Hopper GPUs (H100/H800) and demonstrate various aspects of TMA hardware implementation.

## 🔧 Requirements

### Hardware
- NVIDIA H100 or H800 GPU (Compute Capability 9.0+)
- Minimum 16 GB GPU memory

### Software
- CUDA Toolkit 12.0 or later
- CUTLASS 3.0 or later
- CMake 3.18 or later
- C++17 compatible compiler

## 📁 Code Examples

### 01_tma_basic_usage.cu
**Purpose**: Introduction to TMA load and store operations

**Features**:
- Basic TMA descriptor creation
- TMA load from global to shared memory
- TMA store from shared to global memory
- Result verification

**Key Concepts**:
- `cute::TmaDescriptor`
- `cute::TMA_LOAD{}`
- `cute::TMA_STORE{}`
- `cute::tma_load_wait<>()`

**Run**:
```bash
./01_tma_basic_usage
```

**Expected Output**:
```
✓ TMA Load test passed!
✓ TMA Store test passed!
```

---

### 02_tma_multicast.cu
**Purpose**: Demonstrate TMA multicast capabilities

**Features**:
- Multicast to multiple CTAs
- Bandwidth savings measurement
- Performance comparison with individual loads

**Key Concepts**:
- `cute::TMA_LOAD_MULTICAST{mask}`
- Multicast mask configuration
- Bandwidth optimization

**Run**:
```bash
./02_tma_multicast
```

**Expected Output**:
```
Testing with 4 CTAs:
  Speedup: 3.8x
  Theoretical bandwidth savings: 75%
```

---

### 03_tma_performance_analysis.cu
**Purpose**: Analyze TMA performance characteristics

**Features**:
- Bandwidth measurement
- Latency measurement
- Comparison with traditional methods
- Performance profiling

**Key Concepts**:
- Performance metrics
- Bandwidth calculation
- Latency analysis

**Run**:
```bash
./03_tma_performance_analysis
```

---

### 04_tma_vs_traditional.cu
**Purpose**: Compare TMA with traditional data transfer methods

**Features**:
- Side-by-side comparison
- Performance metrics
- Code complexity analysis
- Power consumption estimation

**Key Concepts**:
- Traditional load/store
- Async copy
- TMA advantages

**Run**:
```bash
./04_tma_vs_traditional
```

---

### 05_tma_advanced_patterns.cu
**Purpose**: Advanced TMA usage patterns

**Features**:
- Multi-dimensional tensors
- Complex layouts
- Pipeline optimization
- Double/triple buffering

**Key Concepts**:
- Multi-dimensional addressing
- Pipeline stages
- Buffer management

**Run**:
```bash
./05_tma_advanced_patterns
```

---

### 06_tma_swizzle_demo.cu
**Purpose**: Demonstrate TMA swizzle functionality

**Features**:
- Different swizzle modes (32B, 64B, 128B)
- Bank conflict avoidance
- Performance impact measurement

**Key Concepts**:
- `cute::SWIZZLE_128B`
- Bank conflict analysis
- Layout transformation

**Run**:
```bash
./06_tma_swizzle_demo
```

---

### 07_tma_cutlass_integration.cu
**Purpose**: TMA usage in CUTLASS GEMM

**Features**:
- CUTLASS TMA API
- GEMM implementation
- Performance optimization

**Key Concepts**:
- CUTLASS integration
- Production-ready code
- Best practices

**Run**:
```bash
./07_tma_cutlass_integration
```

---

## 🔨 Building

### Using CMake

```bash
# Create build directory
mkdir build && cd build

# Configure
cmake ..

# Build all examples
make -j

# Or build specific example
make 01_tma_basic_usage
```

### Manual Compilation

```bash
# Example: Compile 01_tma_basic_usage.cu
nvcc -std=c++17 \
     -arch=sm_90 \
     -I/path/to/cutlass/include \
     -o 01_tma_basic_usage \
     01_tma_basic_usage.cu
```

## 🚀 Running Examples

### Basic Run
```bash
./01_tma_basic_usage
```

### With Profiling
```bash
# Using Nsight Compute
ncu --set full ./01_tma_basic_usage

# Using nvprof (deprecated but still useful)
nvprof ./01_tma_basic_usage
```

### With Debugging
```bash
# Compile with debug info
nvcc -g -G -std=c++17 -arch=sm_90 -o 01_tma_basic_usage 01_tma_basic_usage.cu

# Run with cuda-gdb
cuda-gdb ./01_tma_basic_usage
```

## 📊 Performance Metrics

### Expected Performance (H100)

| Example | Bandwidth | Speedup vs Traditional |
|---------|-----------|------------------------|
| 01_basic_usage | ~380 GB/s | 1.2x |
| 02_multicast (4 CTAs) | ~350 GB/s | 3.8x |
| 03_performance | ~390 GB/s | 1.5x |
| 04_vs_traditional | ~385 GB/s | 1.3x |
| 05_advanced | ~395 GB/s | 1.6x |
| 06_swizzle | ~400 GB/s | 8.0x (vs bank conflict) |
| 07_cutlass | ~395 GB/s | 1.4x |

*Note: Actual performance may vary based on GPU model, CUDA version, and system configuration.*

## 🐛 Troubleshooting

### Error: "TMA requires Hopper architecture"
**Solution**: Ensure you're running on H100/H800 GPU with compute capability 9.0+

```bash
# Check GPU compute capability
nvidia-smi --query-gpu=compute_cap --format=csv
```

### Error: "CUTLASS headers not found"
**Solution**: Set CUTLASS include path

```bash
export CUTLASS_PATH=/path/to/cutlass
nvcc -I${CUTLASS_PATH}/include ...
```

### Error: "Undefined reference to cute::..."
**Solution**: CUTLASS is header-only, ensure correct include paths

### Performance Lower Than Expected
**Possible causes**:
1. GPU not in performance mode
2. Thermal throttling
3. Other processes using GPU
4. Incorrect CUDA version

**Solutions**:
```bash
# Set GPU to performance mode
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc 1410,1410  # Lock GPU clock (H100)

# Check GPU utilization
nvidia-smi dmon -s u
```

## 📚 Additional Resources

### Documentation
- [NVIDIA Hopper Architecture Whitepaper](https://www.nvidia.com/en-us/data-center/h100/)
- [CUDA C++ Programming Guide - TMA](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUTLASS Documentation](https://github.com/NVIDIA/cutlass)

### Profiling Tools
- [Nsight Compute](https://developer.nvidia.com/nsight-compute)
- [Nsight Systems](https://developer.nvidia.com/nsight-systems)

### Community
- [NVIDIA Developer Forums](https://forums.developer.nvidia.com/)
- [CUTLASS GitHub Discussions](https://github.com/NVIDIA/cutlass/discussions)

## 🤝 Contributing

If you find issues or have improvements:
1. Test on H100/H800 GPU
2. Ensure code follows existing style
3. Add comments and documentation
4. Verify performance claims

## 📝 License

These examples are provided for educational purposes.

## ✅ Checklist

Before running examples:
- [ ] H100/H800 GPU available
- [ ] CUDA 12.0+ installed
- [ ] CUTLASS 3.0+ available
- [ ] CMake 3.18+ installed
- [ ] GPU in performance mode

## 🎓 Learning Path

Recommended order for learning:

1. **Start here**: `01_tma_basic_usage.cu`
   - Understand basic TMA operations
   - Learn descriptor creation
   - Practice load/store

2. **Next**: `02_tma_multicast.cu`
   - Learn multicast concept
   - Understand bandwidth savings
   - See performance benefits

3. **Then**: `06_tma_swizzle_demo.cu`
   - Understand bank conflicts
   - Learn swizzle patterns
   - See dramatic speedups

4. **Advanced**: `05_tma_advanced_patterns.cu`
   - Multi-dimensional tensors
   - Pipeline optimization
   - Buffer management

5. **Performance**: `03_tma_performance_analysis.cu`
   - Measure bandwidth
   - Analyze latency
   - Profile code

6. **Comparison**: `04_tma_vs_traditional.cu`
   - Understand trade-offs
   - See code differences
   - Measure improvements

7. **Production**: `07_tma_cutlass_integration.cu`
   - Real-world usage
   - CUTLASS integration
   - Best practices

---

**Happy coding with TMA! 🚀**

