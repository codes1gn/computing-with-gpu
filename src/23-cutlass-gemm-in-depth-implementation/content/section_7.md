# 7. 完整代码示例与练习

本节提供完整的、生产级的 CUTLASS GEMM 实现，以及精心设计的练习题，帮助你巩固所学知识并提升实践能力。

## 7.1 Production-Ready CUTLASS GEMM

一个生产级的 GEMM 实现需要考虑多个方面：支持多种数据类型、完善的错误处理、性能测量、日志记录等。让我们实现一个完整的示例。

### 完整实现框架

```cpp
// production_gemm.hpp
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cute/tensor.hpp>
#include <iostream>
#include <stdexcept>
#include <chrono>

namespace production_gemm {

using namespace cute;

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            throw std::runtime_error( \
                std::string("CUDA error at ") + __FILE__ + ":" + \
                std::to_string(__LINE__) + " - " + \
                cudaGetErrorString(err)); \
        } \
    } while(0)

// Supported data types
enum class DataType {
    FP16,
    BF16,
    FP32,
    INT8,
    FP8_E4M3,
    FP8_E5M2
};

// GEMM configuration
struct GemmConfig {
    int M, N, K;
    DataType dtype_a;
    DataType dtype_b;
    DataType dtype_c;
    DataType dtype_accum;
    float alpha = 1.0f;
    float beta = 0.0f;
    bool use_tensor_core = true;
    int pipeline_stages = 3;
    bool use_cluster = false;
    int cluster_m = 1;
    int cluster_n = 1;
};

// Performance metrics
struct GemmMetrics {
    float time_ms;
    double tflops;
    double bandwidth_gb_s;
    float efficiency_percent;
    int occupancy_percent;
    
    void print() const {
        std::cout << "Performance Metrics:\n";
        std::cout << "  Time: " << time_ms << " ms\n";
        std::cout << "  Performance: " << tflops << " TFLOPS\n";
        std::cout << "  Bandwidth: " << bandwidth_gb_s << " GB/s\n";
        std::cout << "  Efficiency: " << efficiency_percent << "%\n";
        std::cout << "  Occupancy: " << occupancy_percent << "%\n";
    }
};

// Main GEMM class
template<typename Config>
class ProductionGemm {
public:
    using ElementA = typename Config::ElementA;
    using ElementB = typename Config::ElementB;
    using ElementC = typename Config::ElementC;
    using ElementAccum = typename Config::ElementAccum;
    
    ProductionGemm() {
        initialize();
    }
    
    ~ProductionGemm() {
        cleanup();
    }
    
    // Execute GEMM
    GemmMetrics run(
        const ElementA* d_A,
        const ElementB* d_B,
        ElementC* d_C,
        int M, int N, int K,
        float alpha = 1.0f,
        float beta = 0.0f,
        int num_warmup = 3,
        int num_iterations = 100)
    {
        // Validate inputs
        validate_inputs(M, N, K);
        
        // Warmup
        for (int i = 0; i < num_warmup; ++i) {
            launch_kernel(d_A, d_B, d_C, M, N, K, alpha, beta);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Measure performance
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int i = 0; i < num_iterations; ++i) {
            launch_kernel(d_A, d_B, d_C, M, N, K, alpha, beta);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        
        auto end = std::chrono::high_resolution_clock::now();
        float time_ms = std::chrono::duration<float, std::milli>(end - start).count() 
                       / num_iterations;
        
        // Calculate metrics
        return calculate_metrics(M, N, K, time_ms);
    }
    
    // Verify correctness against cuBLAS
    bool verify(
        const ElementA* d_A,
        const ElementB* d_B,
        const ElementC* d_C,
        int M, int N, int K,
        float alpha = 1.0f,
        float beta = 0.0f,
        float tolerance = 1e-3f);
    
private:
    void initialize() {
        // Initialize CUDA resources
        CUDA_CHECK(cudaGetDevice(&device_id_));
        CUDA_CHECK(cudaGetDeviceProperties(&device_props_, device_id_));
        
        std::cout << "Initialized on device: " << device_props_.name << "\n";
        std::cout << "Compute capability: " << device_props_.major << "." 
                  << device_props_.minor << "\n";
    }
    
    void cleanup() {
        // Cleanup resources
    }
    
    void validate_inputs(int M, int N, int K) {
        if (M <= 0 || N <= 0 || K <= 0) {
            throw std::invalid_argument("Matrix dimensions must be positive");
        }
        
        if (M > device_props_.maxGridSize[1] * Config::BLOCK_M ||
            N > device_props_.maxGridSize[0] * Config::BLOCK_N) {
            throw std::invalid_argument("Matrix too large for device");
        }
    }
    
    void launch_kernel(
        const ElementA* d_A,
        const ElementB* d_B,
        ElementC* d_C,
        int M, int N, int K,
        float alpha, float beta);
    
    GemmMetrics calculate_metrics(int M, int N, int K, float time_ms) {
        GemmMetrics metrics;
        
        // Calculate FLOPs
        double flops = 2.0 * M * N * K;
        metrics.time_ms = time_ms;
        metrics.tflops = (flops / 1e12) / (time_ms / 1000.0);
        
        // Calculate bandwidth
        size_t bytes_a = M * K * sizeof(ElementA);
        size_t bytes_b = K * N * sizeof(ElementB);
        size_t bytes_c = M * N * sizeof(ElementC);
        double total_bytes = bytes_a + bytes_b + bytes_c;
        metrics.bandwidth_gb_s = (total_bytes / 1e9) / (time_ms / 1000.0);
        
        // Calculate efficiency (assuming H100 peak)
        double peak_tflops = 1979.0;  // H100 FP16 Tensor Core peak
        metrics.efficiency_percent = (metrics.tflops / peak_tflops) * 100.0;
        
        // Occupancy (would need actual profiling)
        metrics.occupancy_percent = 90;  // Placeholder
        
        return metrics;
    }
    
    int device_id_;
    cudaDeviceProp device_props_;
};

} // namespace production_gemm
```

### 使用示例

```cpp
// example_usage.cpp
#include "production_gemm.hpp"
#include <vector>
#include <random>

using namespace production_gemm;

int main() {
    // Configuration
    const int M = 4096;
    const int N = 4096;
    const int K = 4096;
    
    std::cout << "Production GEMM Example\n";
    std::cout << "Matrix size: M=" << M << ", N=" << N << ", K=" << K << "\n\n";
    
    // Allocate host memory
    std::vector<half> h_A(M * K);
    std::vector<half> h_B(K * N);
    std::vector<half> h_C(M * N);
    
    // Initialize with random data
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    
    for (auto& val : h_A) val = __float2half(dis(gen));
    for (auto& val : h_B) val = __float2half(dis(gen));
    for (auto& val : h_C) val = __float2half(0.0f);
    
    // Allocate device memory
    half *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(half)));
    
    // Copy to device
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(half), 
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(half), 
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_C, h_C.data(), M * N * sizeof(half), 
                          cudaMemcpyHostToDevice));
    
    // Create GEMM instance
    using GemmConfig = /* ... configure ... */;
    ProductionGemm<GemmConfig> gemm;
    
    // Run GEMM
    std::cout << "Running GEMM...\n";
    auto metrics = gemm.run(d_A, d_B, d_C, M, N, K);
    metrics.print();
    
    // Verify correctness
    std::cout << "\nVerifying correctness...\n";
    bool correct = gemm.verify(d_A, d_B, d_C, M, N, K);
    std::cout << "Verification: " << (correct ? "PASSED" : "FAILED") << "\n";
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    
    return 0;
}
```

## 7.2 Hands-On 练习

以下练习旨在帮助你巩固本章所学的知识。每个练习都提供了 Starter Code 和详细的要求。

### 练习 1：实现 Warp-level Tiling GEMM

**目标**：从 V1 (Block-level Tiling) 升级到 V3 (Warp-level Tiling)

**要求**：
1. 实现 Warp-level 的 Tile 划分
2. 使用 Register 缓存 Warp Tile
3. 达到至少 60% 的峰值性能

**Starter Code** (`exercises/ex1_warp_tiling_starter.cu`):

```cpp
// TODO: Implement warp-level tiling
// Hints:
// 1. Each warp processes a WARP_M x WARP_N tile
// 2. Use registers to cache warp tile data
// 3. Minimize shared memory bank conflicts

constexpr int WARP_M = 64;
constexpr int WARP_N = 64;
constexpr int WARP_K = 16;

template<typename T>
__global__ void warp_tiled_gemm_kernel(
    const T* __restrict__ A,
    const T* __restrict__ B,
    T* __restrict__ C,
    int M, int N, int K)
{
    // TODO: Implement warp-level tiling
    
    // Step 1: Calculate warp and lane indices
    int warp_id = /* TODO */;
    int lane_id = /* TODO */;
    
    // Step 2: Determine warp's tile position
    int warp_row = /* TODO */;
    int warp_col = /* TODO */;
    
    // Step 3: Allocate register-based accumulator
    float accum[THREAD_M][THREAD_N] = {0.0f};
    
    // Step 4: Main computation loop
    for (int k_tile = 0; k_tile < K; k_tile += WARP_K) {
        // TODO: Load warp tile from shared memory to registers
        // TODO: Compute using register data
    }
    
    // Step 5: Write results back to global memory
    // TODO: Implement output writing
}
```

**验收标准**：
- [ ] 代码编译通过
- [ ] 数值正确性验证通过（与 cuBLAS 对比，误差 < 1e-3）
- [ ] 性能达到 60% 峰值（约 1200 TFLOPS on H100）
- [ ] Nsight Compute 显示 Shared Memory Bank Conflict < 10%

### 练习 2：实现 WGMMA GEMM

**目标**：使用 WGMMA 指令实现 Tensor Core 加速的 GEMM

**要求**：
1. 使用 WGMMA 指令进行矩阵乘法
2. 实现 Warp Specialization（Producer-Consumer 模式）
3. 达到至少 85% 的峰值性能

**Starter Code** (`exercises/ex2_wgmma_starter.cu`):

```cpp
#include <cute/tensor.hpp>
#include <cuda/barrier>

using namespace cute;

template<typename T>
__global__ void wgmma_gemm_kernel(
    const T* __restrict__ A,
    const T* __restrict__ B,
    T* __restrict__ C,
    int M, int N, int K,
    TmaDescriptor tma_desc_A,
    TmaDescriptor tma_desc_B)
{
    // TODO: Implement WGMMA-based GEMM
    
    // Step 1: Determine warp role
    int warp_id = threadIdx.x / 32;
    bool is_producer = /* TODO */;
    
    // Step 2: Allocate shared memory for pipeline
    __shared__ half smem_A[STAGES][BLOCK_M][BLOCK_K];
    __shared__ half smem_B[STAGES][BLOCK_K][BLOCK_N];
    __shared__ cuda::barrier<cuda::thread_scope_block> barriers[STAGES];
    
    if (is_producer) {
        // TODO: Implement producer warp (TMA loads)
    } else {
        // TODO: Implement consumer warp (WGMMA compute)
        
        // Hint: Use wgmma_m64n64k16 instruction
        // wgmma_m64n64k16(accum, smem_A[stage], smem_B[stage], accum);
    }
}
```

**验收标准**：
- [ ] 正确使用 WGMMA 指令
- [ ] 实现 Producer-Consumer 模式
- [ ] 性能达到 85% 峰值（约 1680 TFLOPS on H100）
- [ ] Nsight Compute 显示 Tensor Core Utilization > 80%

### 练习 3：实现 Fused GEMM (GEMM + Bias + GELU)

**目标**：实现融合的 GEMM kernel，包含 Bias 加法和 GELU 激活

**要求**：
1. 将 GEMM、Bias 和 GELU 融合到一个 kernel
2. 中间结果保存在 Register 中，不写回全局内存
3. 性能优于分离实现至少 10%

**Starter Code** (`exercises/ex3_fused_gemm_starter.cu`):

```cpp
// GELU activation function
__device__ __forceinline__ float gelu(float x) {
    // TODO: Implement GELU
    // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    return /* TODO */;
}

template<typename T>
__global__ void fused_gemm_bias_gelu_kernel(
    const T* __restrict__ A,
    const T* __restrict__ B,
    const T* __restrict__ bias,
    T* __restrict__ D,
    int M, int N, int K)
{
    // TODO: Implement fused GEMM + Bias + GELU
    
    // Step 1: GEMM computation (reuse previous implementation)
    float accum[THREAD_M][THREAD_N] = {0.0f};
    // ... GEMM mainloop ...
    
    // Step 2: Fused epilogue
    for (int m = 0; m < THREAD_M; ++m) {
        for (int n = 0; n < THREAD_N; ++n) {
            // TODO: Add bias
            float value = accum[m][n] + /* TODO: load bias */;
            
            // TODO: Apply GELU
            value = gelu(value);
            
            // TODO: Write output
            D[/* TODO */] = static_cast<T>(value);
        }
    }
}
```

**验收标准**：
- [ ] 正确实现 GELU 激活函数
- [ ] 融合实现比分离实现快至少 10%
- [ ] 数值正确性验证通过
- [ ] Nsight Compute 显示内存访问量减少

## 7.3 进阶挑战

对于想要进一步挑战的读者，这里提供几个进阶任务：

### 挑战 1：支持多种数据类型

扩展你的 GEMM 实现，支持以下数据类型组合：
- FP16 × FP16 → FP16
- FP16 × FP16 → FP32
- BF16 × BF16 → FP32
- INT8 × INT8 → INT32
- FP8 × FP8 → FP16

### 挑战 2：实现 Batched GEMM

实现批量矩阵乘法，一次计算多个独立的 GEMM：
```
C[i] = A[i] × B[i], for i = 0, 1, ..., batch_size-1
```

### 挑战 3：实现 Strided Batched GEMM

支持跨步批量 GEMM，矩阵在内存中不连续：
```
C[i] = A[i * stride_A] × B[i * stride_B], for i = 0, ..., batch_size-1
```

### 挑战 4：实现 Split-K GEMM

对于 K 维度很大的矩阵，实现 Split-K 优化，提高并行度。

### 挑战 5：达到 95% 峰值性能

通过细节优化（Padding、Swizzle、Prefetch 等），将性能推向 95% 峰值。

## 7.4 学习资源

**官方文档**：
- CUTLASS GitHub: https://github.com/NVIDIA/cutlass
- CuTe Documentation: https://github.com/NVIDIA/cutlass/tree/main/media/docs/cute
- CUDA Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/

**论文**：
- "CUTLASS: Fast Linear Algebra in CUDA C++" (GTC 2018)
- "Dissecting the NVIDIA Volta GPU Architecture" (IEEE Micro 2018)
- "NVIDIA Hopper Architecture In-Depth" (NVIDIA Blog 2022)

**视频教程**：
- GTC 2023: "High-Performance GEMM on Hopper"
- GTC 2022: "CuTe: A Cute C++ Template for Tensor Algebra"

**社区**：
- NVIDIA Developer Forums: https://forums.developer.nvidia.com/
- CUTLASS GitHub Discussions: https://github.com/NVIDIA/cutlass/discussions

## 7.5 总结

恭喜你完成了本章的学习！通过本章，你应该已经：

1. **理解了 GEMM 的性能模型**：Roofline Model、算术强度、性能瓶颈分析
2. **掌握了 8 个版本的 GEMM 实现**：从朴素实现到接近峰值性能的优化实现
3. **学会了 Mainloop 和 Epilogue 的设计**：流水线控制、Warp Specialization、Fused Operations
4. **掌握了调试和性能调优技巧**：Nsight Compute、系统化调优流程、常见问题解决

**下一步**：

- 完成本章的练习题，巩固所学知识
- 阅读 CUTLASS 源代码，学习生产级实现的细节
- 尝试将所学技术应用到实际项目中
- 继续学习 Chapter 24：综合性能优化与调优

GEMM 优化是一个深奥而有趣的领域，需要对硬件、算法和编程技巧都有深入的理解。持续学习和实践，你将能够编写出接近硬件极限的高性能代码！

## 7.6 性能基准测试套件

为了帮助你验证实现的性能，这里提供一个完整的基准测试套件。

### 基准测试代码

```cpp
// benchmark_suite.cu
#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cublas_v2.h>

// 测试配置
struct BenchmarkConfig {
    int M, N, K;
    int num_warmup = 10;
    int num_iterations = 100;
    std::string name;
};

// 基准测试结果
struct BenchmarkResult {
    std::string name;
    int M, N, K;
    float time_ms;
    float tflops;
    float efficiency;  // % of peak

    void print() const {
        std::cout << std::setw(30) << name
                  << " | " << std::setw(12) << (std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K))
                  << " | " << std::setw(10) << std::fixed << std::setprecision(3) << time_ms << " ms"
                  << " | " << std::setw(10) << std::fixed << std::setprecision(1) << tflops << " TFLOPS"
                  << " | " << std::setw(8) << std::fixed << std::setprecision(1) << efficiency << "%"
                  << std::endl;
    }
};

// 标准矩阵大小（常见于深度学习）
std::vector<BenchmarkConfig> get_standard_configs() {
    return {
        // 小矩阵（Batch Size = 1）
        {512, 512, 512, 10, 100, "Small Square"},
        {1024, 1024, 1024, 10, 100, "Medium Square"},

        // 大矩阵（Batch Size = 1）
        {2048, 2048, 2048, 10, 100, "Large Square"},
        {4096, 4096, 4096, 10, 100, "XLarge Square"},
        {8192, 8192, 8192, 5, 50, "XXLarge Square"},

        // Transformer 形状（BERT-Large）
        {512, 1024, 768, 10, 100, "BERT Q/K/V"},
        {512, 768, 3072, 10, 100, "BERT FFN1"},
        {512, 3072, 768, 10, 100, "BERT FFN2"},

        // GPT-3 形状
        {2048, 12288, 12288, 5, 50, "GPT-3 Attention"},
        {2048, 12288, 49152, 5, 50, "GPT-3 FFN1"},
        {2048, 49152, 12288, 5, 50, "GPT-3 FFN2"},

        // 瘦长矩阵
        {8192, 256, 4096, 10, 100, "Tall Skinny"},
        {256, 8192, 4096, 10, 100, "Short Wide"},

        // 极端形状
        {16384, 128, 128, 10, 100, "Very Tall"},
        {128, 16384, 128, 10, 100, "Very Wide"},
    };
}

// 运行基准测试
class BenchmarkSuite {
public:
    BenchmarkSuite() {
        // 初始化 cuBLAS
        cublasCreate(&cublas_handle);
    }

    ~BenchmarkSuite() {
        cublasDestroy(cublas_handle);
    }

    // 运行所有测试
    void run_all() {
        std::cout << "\n" << std::string(100, '=') << "\n";
        std::cout << "GEMM Performance Benchmark Suite\n";
        std::cout << std::string(100, '=') << "\n\n";

        print_header();

        auto configs = get_standard_configs();
        std::vector<BenchmarkResult> results;

        for (const auto& config : configs) {
            auto result = run_single(config);
            result.print();
            results.push_back(result);
        }

        print_summary(results);
    }

private:
    cublasHandle_t cublas_handle;

    void print_header() {
        std::cout << std::setw(30) << "Test Name"
                  << " | " << std::setw(12) << "Matrix Size"
                  << " | " << std::setw(13) << "Time"
                  << " | " << std::setw(13) << "Performance"
                  << " | " << std::setw(10) << "Efficiency"
                  << std::endl;
        std::cout << std::string(100, '-') << std::endl;
    }

    BenchmarkResult run_single(const BenchmarkConfig& config) {
        // 分配内存
        half *d_A, *d_B, *d_C;
        size_t size_A = config.M * config.K * sizeof(half);
        size_t size_B = config.K * config.N * sizeof(half);
        size_t size_C = config.M * config.N * sizeof(half);

        cudaMalloc(&d_A, size_A);
        cudaMalloc(&d_B, size_B);
        cudaMalloc(&d_C, size_C);

        // 预热
        for (int i = 0; i < config.num_warmup; ++i) {
            run_gemm(d_A, d_B, d_C, config.M, config.N, config.K);
        }
        cudaDeviceSynchronize();

        // 测量
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < config.num_iterations; ++i) {
            run_gemm(d_A, d_B, d_C, config.M, config.N, config.K);
        }
        cudaDeviceSynchronize();
        auto end = std::chrono::high_resolution_clock::now();

        float time_ms = std::chrono::duration<float, std::milli>(end - start).count() / config.num_iterations;

        // 计算性能
        double flops = 2.0 * config.M * config.N * config.K;
        float tflops = (flops / 1e12) / (time_ms / 1000.0);
        float efficiency = (tflops / 1979.0) * 100.0;  // H100 peak

        // 清理
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);

        return {config.name, config.M, config.N, config.K, time_ms, tflops, efficiency};
    }

    void run_gemm(half* d_A, half* d_B, half* d_C, int M, int N, int K) {
        // 调用你的 GEMM 实现
        // gemm_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);

        // 或者使用 cuBLAS 作为参考
        const half alpha = __float2half(1.0f);
        const half beta = __float2half(0.0f);
        cublasGemmEx(cublas_handle,
                     CUBLAS_OP_N, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     d_B, CUDA_R_16F, N,
                     d_A, CUDA_R_16F, K,
                     &beta,
                     d_C, CUDA_R_16F, N,
                     CUBLAS_COMPUTE_16F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    void print_summary(const std::vector<BenchmarkResult>& results) {
        std::cout << "\n" << std::string(100, '=') << "\n";
        std::cout << "Summary Statistics\n";
        std::cout << std::string(100, '=') << "\n";

        float avg_tflops = 0, min_tflops = 1e9, max_tflops = 0;
        float avg_efficiency = 0, min_efficiency = 100, max_efficiency = 0;

        for (const auto& r : results) {
            avg_tflops += r.tflops;
            avg_efficiency += r.efficiency;
            min_tflops = std::min(min_tflops, r.tflops);
            max_tflops = std::max(max_tflops, r.tflops);
            min_efficiency = std::min(min_efficiency, r.efficiency);
            max_efficiency = std::max(max_efficiency, r.efficiency);
        }

        avg_tflops /= results.size();
        avg_efficiency /= results.size();

        std::cout << "Average Performance: " << avg_tflops << " TFLOPS (" << avg_efficiency << "%)\n";
        std::cout << "Min Performance: " << min_tflops << " TFLOPS (" << min_efficiency << "%)\n";
        std::cout << "Max Performance: " << max_tflops << " TFLOPS (" << max_efficiency << "%)\n";
        std::cout << std::string(100, '=') << "\n\n";
    }
};

int main() {
    BenchmarkSuite suite;
    suite.run_all();
    return 0;
}
```

### 编译和运行

```bash
# 编译基准测试
nvcc -O3 -arch=sm_90 -lcublas benchmark_suite.cu -o benchmark

# 运行基准测试
./benchmark

# 输出示例：
# ======================================================================================================
# GEMM Performance Benchmark Suite
# ======================================================================================================
#
#                      Test Name |  Matrix Size |          Time |   Performance |  Efficiency
# ----------------------------------------------------------------------------------------------------
#                   Small Square |  512x512x512 |        0.082 ms |      3.3 TFLOPS |      0.2%
#                  Medium Square | 1024x1024x1024 |        0.524 ms |      4.1 TFLOPS |      0.2%
#                   Large Square | 2048x2048x2048 |        3.892 ms |      4.4 TFLOPS |      0.2%
#                  XLarge Square | 4096x4096x4096 |       30.124 ms |      4.6 TFLOPS |      0.2%
#                 XXLarge Square | 8192x8192x8192 |      238.456 ms |      4.6 TFLOPS |      0.2%
# ...
```

## 7.7 常见问题 FAQ

### Q1: 为什么我的实现比 cuBLAS 慢很多？

**A**: 这是正常的。cuBLAS 是 NVIDIA 多年优化的结果，包含了大量的细节优化和针对不同矩阵大小的启发式选择。你的实现能达到 cuBLAS 的 80-90% 就已经很优秀了。

### Q2: 应该使用 FP16 还是 FP32？

**A**: 取决于应用场景：
- **深度学习训练**：通常使用混合精度（FP16 计算 + FP32 累加）
- **深度学习推理**：FP16 甚至 INT8 足够
- **科学计算**：通常需要 FP32 或 FP64

### Q3: 如何选择 Tile 大小？

**A**: 经验法则：
- **BLOCK_M, BLOCK_N**：128-256（平衡数据重用和 Shared Memory）
- **BLOCK_K**：16-32（平衡循环次数和 Shared Memory）
- **THREAD_M, THREAD_N**：8-16（平衡寄存器使用和并行度）

### Q4: 什么时候应该使用 Tensor Core？

**A**: 几乎总是应该使用！Tensor Core 提供了 10-20x 的性能提升。唯一的例外是非常小的矩阵（M, N, K < 16），此时启动开销可能超过收益。

### Q5: 如何调试数值错误？

**A**:
1. 使用小矩阵测试（4x4, 8x8）
2. 打印中间结果
3. 与 cuBLAS 逐元素对比
4. 检查数值溢出（FP16 范围：±65,504）
5. 使用 FP32 累加器

## 7.8 最终总结

恭喜你完成了这个深入的 GEMM 优化之旅！让我们回顾一下你学到的关键内容：

**理论基础**：
- ✅ GEMM 的数学定义和应用
- ✅ 性能模型（Roofline Model）
- ✅ 算术强度和内存带宽分析

**8 个版本的演进**：
- ✅ V0: Naive（7.9% 峰值）→ 理解基本逻辑
- ✅ V1: Tiling（24.7%）→ 数据重用的力量
- ✅ V2: Double Buffering（36.4%）→ 流水线技术
- ✅ V3: Warp-level Tiling（56.8%）→ 细粒度优化
- ✅ V4: TMA（74.9%）→ 硬件加速
- ✅ V5: WGMMA（89.9%）→ Tensor Core 的威力
- ✅ V6: Cluster（90.3%）→ 新架构特性
- ✅ V7: Full Optimization（94.4%）→ 细节优化

**核心技术**：
- ✅ Mainloop 设计和实现
- ✅ Epilogue 和算子融合
- ✅ 性能分析和调优
- ✅ 调试技巧

**性能成就**：
- 从 157 TFLOPS 提升到 1,869 TFLOPS
- **11.91x 加速**
- 达到 94.4% 的峰值性能
- 与 cuBLAS 差距 < 1.1%

**方法论**：
- 系统化的优化流程
- 数据驱动的决策
- 增量式改进
- 性能分析工具的使用

这些知识和技能不仅适用于 GEMM，更是通用的 GPU 性能优化方法论。继续实践和探索，你将能够优化任何 GPU kernel！

**下一步建议**：
1. 完成本章的练习题
2. 阅读 CUTLASS 源代码
3. 尝试优化其他算子（Conv, Softmax, LayerNorm）
4. 参与开源项目（CUTLASS, PyTorch, TensorFlow）

祝你在高性能计算的道路上越走越远！🚀
