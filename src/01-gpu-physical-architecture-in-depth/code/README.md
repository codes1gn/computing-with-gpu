# Chapter 01: GPU Physical Architecture In-Depth - Code Examples

This directory contains code examples for Chapter 01, demonstrating GPU hardware queries and basic kernel profiling.

## Prerequisites

- CUDA Toolkit 11.0 or later (12.0+ recommended for Hopper features)
- NVIDIA GPU with Compute Capability 7.0 or higher
- CMake 3.18 or later
- Nsight Compute (included with CUDA Toolkit)

## Code Examples

### 01_query_device_properties.cu
Query and display detailed GPU hardware specifications.

**Purpose**: Understand the physical architecture of your GPU by querying hardware properties.

**Key Features**:
- Display SM count and configuration
- Show memory hierarchy details (HBM, L2, Shared Memory, Registers)
- Report compute capabilities
- Show Hopper-specific features (if available)

### 02_simple_kernel.cu
Simple vector addition kernel with performance measurement.

**Purpose**: Provide a baseline kernel for profiling with Nsight Compute.

**Key Features**:
- Basic vector addition implementation
- Performance timing
- Bandwidth calculation
- Occupancy estimation
- Result verification

### 03_profile_with_ncu.sh
Automated Nsight Compute profiling script.

**Purpose**: Demonstrate how to use Nsight Compute to analyze hardware utilization.

**Key Features**:
- Multiple profiling configurations
- Automated report generation
- Hardware metrics collection
- Memory and compute analysis

## Building the Examples

### Using CMake (Recommended)

```bash
# Create build directory
mkdir build && cd build

# Configure
cmake ..

# Build all examples
make

# Or build specific example
make 01_query_device_properties
make 02_simple_kernel
```

### Using nvcc Directly

```bash
# Example 1
nvcc -o 01_query_device_properties 01_query_device_properties.cu

# Example 2
nvcc -o 02_simple_kernel 02_simple_kernel.cu

# Make profiling script executable
chmod +x 03_profile_with_ncu.sh
```

## Running the Examples

### Example 1: Query Device Properties

```bash
# Query all GPUs
./01_query_device_properties

# Query specific GPU (e.g., GPU 0)
./01_query_device_properties 0
```

**Expected Output**:
- GPU name and compute capability
- Number of SMs and CUDA cores
- Memory hierarchy details
- Clock rates
- Advanced features support

### Example 2: Simple Kernel

```bash
# Run with default parameters (16M elements, 256 threads/block)
./02_simple_kernel

# Custom vector size (e.g., 32M elements)
./02_simple_kernel 33554432

# Custom vector size and block size
./02_simple_kernel 33554432 512

# Custom parameters with iteration count
./02_simple_kernel 33554432 512 200
```

**Expected Output**:
- Configuration details
- GPU information
- Performance metrics (time, throughput, bandwidth)
- Occupancy analysis
- Verification result

### Example 3: Nsight Compute Profiling

```bash
# Run automated profiling
./03_profile_with_ncu.sh
```

**Generated Reports** (in `ncu_reports/` directory):
- `basic_metrics.ncu-rep` - Basic hardware metrics
- `memory_analysis.ncu-rep` - Memory workload analysis
- `compute_analysis.ncu-rep` - Compute workload analysis
- `full_metrics.ncu-rep` - Complete metrics collection
- `hw_utilization.ncu-rep` - Hardware utilization metrics
- `occupancy.ncu-rep` - Occupancy analysis

**View Reports**:
```bash
# GUI mode (recommended)
ncu-ui ncu_reports/basic_metrics.ncu-rep

# CLI mode
ncu --import ncu_reports/basic_metrics.ncu-rep
```

## Manual Nsight Compute Profiling

### Basic Profiling
```bash
ncu --set basic ./02_simple_kernel
```

### Memory Analysis
```bash
ncu --set memory ./02_simple_kernel
```

### Specific Metrics
```bash
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed \
./02_simple_kernel
```

### Export Report
```bash
ncu --set full --export my_report ./02_simple_kernel
ncu-ui my_report.ncu-rep
```

## Key Metrics to Examine

When analyzing Nsight Compute reports, focus on:

1. **SM Throughput** (`sm__throughput.avg.pct_of_peak_sustained_elapsed`)
   - Percentage of peak SM utilization
   - Target: >80% for compute-bound kernels

2. **Memory Throughput** (`dram__throughput.avg.pct_of_peak_sustained_elapsed`)
   - Percentage of peak memory bandwidth
   - Target: >60% for memory-bound kernels

3. **Warp Occupancy** (`sm__warps_active.avg.pct_of_peak_sustained_active`)
   - Active warps vs. maximum possible
   - Target: >50% for good latency hiding

4. **L1/L2 Cache Hit Rate**
   - Cache efficiency
   - Higher is better

5. **Memory Bandwidth** (GB/s)
   - Actual vs. theoretical peak
   - Compare with hardware specifications

## Troubleshooting

### CUDA Error: No CUDA-capable device
- Ensure NVIDIA GPU is properly installed
- Check driver installation: `nvidia-smi`
- Verify CUDA installation: `nvcc --version`

### Nsight Compute Not Found
- Install CUDA Toolkit with Nsight Compute
- Add to PATH: `export PATH=/usr/local/cuda/bin:$PATH`

### Permission Denied for Profiling
- Run with sudo: `sudo ncu ...`
- Or adjust permissions: `sudo sysctl -w kernel.perf_event_paranoid=0`

### Low Performance
- Check GPU is not throttling: `nvidia-smi`
- Ensure exclusive compute mode
- Close other GPU applications

## Learning Objectives

After running these examples, you should be able to:

1. ✅ Query GPU hardware specifications programmatically
2. ✅ Understand the physical architecture of your GPU
3. ✅ Write and compile basic CUDA kernels
4. ✅ Use Nsight Compute to profile kernels
5. ✅ Interpret hardware utilization metrics
6. ✅ Relate software performance to hardware capabilities

## Next Steps

- Experiment with different block sizes and observe occupancy changes
- Profile on different GPU architectures (Volta, Ampere, Hopper)
- Compare theoretical vs. actual performance
- Proceed to Chapter 02 to learn about CUDA programming models

## References

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)
- [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)

---

**Chapter**: 01 - GPU Physical Architecture In-Depth  
**Last Updated**: 2025-01-15  
**CUDA Version**: 12.x

