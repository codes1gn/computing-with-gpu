# Chapter 24: Comprehensive Performance Optimization and Tuning - Code Examples

This directory contains complete, runnable code examples for Chapter 24, demonstrating systematic performance optimization techniques for GPU programming.

## 📋 Overview

This chapter provides:
- **Performance baseline testing framework**
- **Custom GPU profiling library**
- **Profiling scripts for Nsight Compute and Nsight Systems**
- **Complete optimization case studies** (to be implemented)

## 🗂️ File Structure

```
code/
├── CMakeLists.txt                    # Build configuration
├── README.md                         # This file
├── gpu_profiler.h                    # Custom profiling library (header-only)
├── 01_performance_baseline.cu        # Performance baseline framework
├── 02_gpu_profiler_demo.cu          # GPU profiler demo (to be created)
├── 03_matmul_baseline.cu            # Matrix multiplication baseline (to be created)
├── 04_matmul_optimized.cu           # Optimized matrix multiplication (to be created)
└── scripts/
    ├── profile_with_ncu.sh          # Nsight Compute profiling script
    └── profile_with_nsys.sh         # Nsight Systems profiling script
```

## 🔧 Prerequisites

### Hardware Requirements
- NVIDIA GPU with Compute Capability 9.0+ (Hopper architecture)
- Recommended: H100, H800, or similar

### Software Requirements
- CUDA Toolkit 12.0 or later
- CMake 3.18 or later
- C++17 compatible compiler
- Nsight Compute (ncu)
- Nsight Systems (nsys)

### Installation

```bash
# Install CUDA Toolkit (Ubuntu/Debian)
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install cuda-toolkit-12-3

# Verify installation
nvcc --version
ncu --version
nsys --version
```

## 🚀 Building the Examples

### Quick Start

```bash
# Create build directory
mkdir build && cd build

# Configure
cmake ..

# Build all examples
make -j$(nproc)

# Run an example
./bin/01_performance_baseline
```

### Build Options

```bash
# Debug build
cmake -DCMAKE_BUILD_TYPE=Debug ..

# Release build (default)
cmake -DCMAKE_BUILD_TYPE=Release ..

# Specify CUDA architecture
cmake -DCMAKE_CUDA_ARCHITECTURES=90 ..  # Hopper
cmake -DCMAKE_CUDA_ARCHITECTURES=80 ..  # Ampere
```

## 📊 Running the Examples

### Example 1: Performance Baseline

Demonstrates how to establish a reliable performance baseline with statistical analysis.

```bash
./bin/01_performance_baseline
```

**Expected Output:**
```
========================================
Performance Baseline: Vector Addition
========================================
Running 5 warmup iterations...
Running 100 timed iterations...
Timing complete!

========================================
Performance Baseline Report
========================================
Test Name:         Vector Addition
Number of runs:    100
Mean time:         0.123 ms
Median time:       0.122 ms
Min time:          0.120 ms
Max time:          0.128 ms
Std deviation:     0.002 ms
Coefficient of variation: 1.63%
========================================
```

### Example 2: GPU Profiler Demo

Shows how to use the custom GPU profiling library.

```bash
./bin/02_gpu_profiler_demo
```

### Example 3: Matrix Multiplication Baseline

Baseline implementation of matrix multiplication.

```bash
./bin/03_matmul_baseline
```

### Example 4: Optimized Matrix Multiplication

Optimized implementation with detailed performance comparison.

```bash
./bin/04_matmul_optimized
```

## 🔍 Profiling

### Using Nsight Compute

```bash
# Profile with the provided script
cd build
../scripts/profile_with_ncu.sh ./bin/03_matmul_baseline

# View results in GUI
ncu-ui profiling_results/detailed_*.ncu-rep
```

**What the script does:**
1. Speed of Light analysis - Quick performance ceiling estimate
2. Roofline analysis - Compute vs memory bound analysis
3. Detailed analysis - Comprehensive metrics collection
4. Memory workload analysis - Memory access patterns
5. Compute workload analysis - Instruction throughput
6. CSV export - Machine-readable metrics

### Using Nsight Systems

```bash
# Profile with the provided script
cd build
../scripts/profile_with_nsys.sh ./bin/03_matmul_baseline

# View results in GUI
nsys-ui profiling_results/timeline_*.nsys-rep
```

**What the script does:**
1. Timeline analysis - Visualize execution flow
2. CUDA API analysis - Track API calls and memory transfers
3. CPU sampling - Identify CPU bottlenecks
4. Statistics generation - Summary reports

### Manual Profiling

```bash
# Nsight Compute - specific kernel
ncu --kernel-name matmul_kernel ./bin/03_matmul_baseline

# Nsight Compute - all metrics
ncu --set full --export my_profile ./bin/03_matmul_baseline

# Nsight Systems - basic timeline
nsys profile --trace=cuda,nvtx -o my_timeline ./bin/03_matmul_baseline
```

## 📚 Code Examples Explained

### 1. Performance Baseline Framework

**File:** `01_performance_baseline.cu`

**Key Features:**
- Warmup runs to stabilize GPU frequency
- Multiple timed runs for statistical reliability
- Automatic calculation of mean, median, std dev
- Coefficient of variation check
- Result verification

**Usage Pattern:**
```cpp
PerformanceBaseline baseline("My Kernel", 5, 100);
baseline.run([&]() {
    my_kernel<<<grid, block>>>(args);
});
baseline.report();
```

### 2. Custom GPU Profiler

**File:** `gpu_profiler.h`

**Key Features:**
- Header-only library (easy to integrate)
- RAII-based scoped timing
- Hierarchical region tracking
- Automatic statistical analysis
- Low overhead

**Usage Pattern:**
```cpp
#include "gpu_profiler.h"

void my_function() {
    GPU_PROFILE_SCOPE("My Function");
    
    {
        GPU_PROFILE_SCOPE("Preprocessing");
        preprocess();
    }
    
    {
        GPU_PROFILE_SCOPE("Kernel");
        kernel<<<grid, block>>>();
    }
}

int main() {
    for (int i = 0; i < 10; i++) {
        my_function();
    }
    GPU_PROFILE_REPORT();
}
```

## 🎯 Performance Optimization Workflow

### Step 1: Establish Baseline
```bash
./bin/01_performance_baseline
```
- Measure current performance
- Verify correctness
- Document environment

### Step 2: Profile with Nsight Compute
```bash
./scripts/profile_with_ncu.sh ./bin/03_matmul_baseline
```
- Identify bottlenecks
- Analyze Roofline
- Check occupancy

### Step 3: Profile with Nsight Systems
```bash
./scripts/profile_with_nsys.sh ./bin/03_matmul_baseline
```
- Check CPU-GPU interaction
- Identify synchronization overhead
- Analyze timeline

### Step 4: Implement Optimizations
- Apply targeted optimizations
- Use version control
- Document changes

### Step 5: Verify and Compare
```bash
./bin/04_matmul_optimized
```
- Verify correctness
- Measure speedup
- Run regression tests

### Step 6: Iterate
- Re-profile optimized version
- Find new bottlenecks
- Continue optimization

## 📈 Expected Performance Metrics

### Vector Addition (Example 1)
- **Baseline**: ~0.12 ms for 1M elements
- **Bandwidth**: ~66 GB/s (on H100)
- **Efficiency**: ~2% of peak bandwidth

### Matrix Multiplication (Examples 3-4)
- **Baseline (Naive)**: ~150 TFLOPS
- **Optimized (Tiled)**: ~450 TFLOPS (3x speedup)
- **Target**: >1000 TFLOPS (using Tensor Cores)

## 🐛 Troubleshooting

### Build Issues

**Problem:** CMake can't find CUDA
```bash
# Solution: Set CUDA path
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
cmake ..
```

**Problem:** Compute capability mismatch
```bash
# Solution: Specify your GPU architecture
cmake -DCMAKE_CUDA_ARCHITECTURES=80 ..  # For Ampere
cmake -DCMAKE_CUDA_ARCHITECTURES=90 ..  # For Hopper
```

### Runtime Issues

**Problem:** "No CUDA-capable device"
```bash
# Check GPU visibility
nvidia-smi

# Check CUDA runtime
./bin/01_performance_baseline
```

**Problem:** Profiling tools not found
```bash
# Add to PATH
export PATH=/usr/local/cuda/bin:$PATH

# Verify
which ncu
which nsys
```

## 📖 Additional Resources

### Documentation
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)
- [Nsight Systems Documentation](https://docs.nvidia.com/nsight-systems/)

### Tutorials
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [Profiling Guide](https://docs.nvidia.com/cuda/profiler-users-guide/)

## 🤝 Contributing

If you find issues or have improvements:
1. Document the issue/improvement
2. Test thoroughly
3. Submit with performance data
4. Include profiling results

## 📝 License

This code is part of the "Computing with GPU" book project.
See the main repository for license information.

## ✅ Checklist

Before running examples:
- [ ] CUDA Toolkit installed
- [ ] GPU available and visible
- [ ] Profiling tools in PATH
- [ ] Build completed successfully
- [ ] Baseline tests pass

For optimization work:
- [ ] Baseline established
- [ ] Profiling data collected
- [ ] Optimization implemented
- [ ] Correctness verified
- [ ] Performance measured
- [ ] Results documented

