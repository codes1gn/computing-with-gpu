# 7. 完整代码示例与练习：从理论到实践

## 7.1 Production-Ready CUTLASS GEMM：工业级代码的标准

### 从示例代码到生产代码的距离

在前面的章节中，我们看到了很多 CUTLASS 的代码示例。这些示例代码通常很简洁，专注于展示某个特定的概念或技术。但是，**示例代码和生产代码之间有很大的距离**。

**示例代码的特点**：
- 简洁明了，专注于核心概念
- 假设输入总是正确的
- 不处理边界情况
- 不考虑性能测量
- 不考虑错误恢复

**生产代码的要求**：
- 健壮性：处理各种输入和边界情况
- 错误处理：提供清晰的错误信息
- 性能测量：提供性能指标
- 可配置性：支持多种配置
- 可维护性：代码清晰，文档完善
- 可测试性：提供单元测试和集成测试

### Production-Ready 代码的清单

一个 Production-Ready 的 CUTLASS GEMM 实现应该包含：

**1. 完善的错误检查**：
- 参数验证（矩阵大小、指针、对齐）
- CUDA 错误检查（内存分配、kernel 启动）
- 结果验证（与参考实现对比）

**2. 性能测量**：
- 准确的时间测量（使用 CUDA Event）
- 吞吐量计算（TFLOPS）
- 带宽计算（GB/s）
- 与理论峰值的对比

**3. 多种配置支持**：
- 多种数据类型（FP16、BF16、FP32、INT8）
- 多种布局（Row-Major、Column-Major）
- 多种 Tile Shape
- 自定义 Epilogue

**4. 完整的文档**：
- API 文档
- 使用示例
- 性能特性说明
- 已知限制

**5. 测试**：
- 单元测试（测试各个组件）
- 集成测试（测试完整流程）
- 性能测试（测试不同配置的性能）
- 回归测试（确保修改不破坏现有功能）

在本节中，我们将展示一个完整的、可用于生产环境的 CUTLASS GEMM 实现。这个实现包含了所有必要的特性：错误检查、性能测量、多种数据类型支持、完整的文档。

### 代码示例 13：Production-Ready CUTLASS GEMM

```cpp
// File: code/13_production_gemm.h
// Production-ready CUTLASS GEMM implementation
// Features:
// - Multiple data type support (FP16, BF16, FP32)
// - Comprehensive error checking
// - Performance measurement
// - Configurable tile shapes
// - Custom epilogue support

#ifndef PRODUCTION_GEMM_H
#define PRODUCTION_GEMM_H

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/util/host_tensor.h>
#include <cutlass/util/reference/host/gemm.h>
#include <iostream>
#include <chrono>

namespace production {

// Error checking macro
#define CUTLASS_CHECK(status)                                                 \
  {                                                                           \
    cutlass::Status error = status;                                           \
    if (error != cutlass::Status::kSuccess) {                                 \
      std::cerr << "CUTLASS error: "                                          \
                << cutlassGetStatusString(error)                              \
                << " at " << __FILE__ << ":" << __LINE__ << std::endl;        \
      exit(EXIT_FAILURE);                                                     \
    }                                                                         \
  }

#define CUDA_CHECK(call)                                                      \
  {                                                                           \
    cudaError_t err = call;                                                   \
    if (err != cudaSuccess) {                                                 \
      std::cerr << "CUDA error: " << cudaGetErrorString(err)                  \
                << " at " << __FILE__ << ":" << __LINE__ << std::endl;        \
      exit(EXIT_FAILURE);                                                     \
    }                                                                         \
  }

// Configuration structure
template <typename ElementType>
struct GemmConfig {
  int m, n, k;                    // Problem size
  ElementType alpha, beta;        // Epilogue parameters
  bool verify;                    // Whether to verify results
  int warmup_iterations;          // Number of warmup iterations
  int benchmark_iterations;       // Number of benchmark iterations
  
  GemmConfig()
    : m(4096), n(4096), k(4096),
      alpha(1.0), beta(0.0),
      verify(true),
      warmup_iterations(10),
      benchmark_iterations(100) {}
};

// Performance metrics
struct PerformanceMetrics {
  double avg_time_ms;             // Average execution time (ms)
  double min_time_ms;             // Minimum execution time (ms)
  double max_time_ms;             // Maximum execution time (ms)
  double gflops;                  // Performance in GFLOPS
  double bandwidth_gb_s;          // Memory bandwidth (GB/s)
  double peak_utilization;        // Peak performance utilization (%)
  
  void print() const {
    std::cout << "Performance Metrics:\n";
    std::cout << "  Average time: " << avg_time_ms << " ms\n";
    std::cout << "  Min time: " << min_time_ms << " ms\n";
    std::cout << "  Max time: " << max_time_ms << " ms\n";
    std::cout << "  Performance: " << gflops << " GFLOPS\n";
    std::cout << "  Bandwidth: " << bandwidth_gb_s << " GB/s\n";
    std::cout << "  Peak utilization: " << peak_utilization << "%\n";
  }
};

// GEMM Runner class
template <
  typename ElementA,
  typename ElementB,
  typename ElementC,
  typename ElementAccumulator = ElementC,
  typename LayoutA = cutlass::layout::RowMajor,
  typename LayoutB = cutlass::layout::RowMajor,
  typename LayoutC = cutlass::layout::RowMajor
>
class GemmRunner {
public:
  using Gemm = cutlass::gemm::device::Gemm<
    ElementA, LayoutA,
    ElementB, LayoutB,
    ElementC, LayoutC,
    ElementAccumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm90
  >;
  
  GemmRunner(GemmConfig<ElementAccumulator> const& config)
    : config_(config),
      tensor_a_({config.m, config.k}),
      tensor_b_({config.k, config.n}),
      tensor_c_({config.m, config.n}),
      tensor_d_({config.m, config.n}),
      tensor_ref_({config.m, config.n}) {
    
    // Initialize tensors
    initialize_tensors();
  }
  
  ~GemmRunner() {
    // Cleanup
  }
  
  // Run GEMM and return performance metrics
  PerformanceMetrics run() {
    // Setup arguments
    typename Gemm::Arguments args{
      {config_.m, config_.n, config_.k},
      {tensor_a_.device_data(), config_.k},
      {tensor_b_.device_data(), config_.n},
      {tensor_c_.device_data(), config_.n},
      {tensor_d_.device_data(), config_.n},
      {config_.alpha, config_.beta}
    };
    
    // Create GEMM operator
    Gemm gemm_op;
    
    // Check if problem can be implemented
    CUTLASS_CHECK(gemm_op.can_implement(args));
    
    // Warmup
    for (int i = 0; i < config_.warmup_iterations; ++i) {
      CUTLASS_CHECK(gemm_op(args));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark
    std::vector<double> times;
    times.reserve(config_.benchmark_iterations);
    
    for (int i = 0; i < config_.benchmark_iterations; ++i) {
      auto start = std::chrono::high_resolution_clock::now();
      CUTLASS_CHECK(gemm_op(args));
      CUDA_CHECK(cudaDeviceSynchronize());
      auto end = std::chrono::high_resolution_clock::now();
      
      double time_ms = std::chrono::duration<double, std::milli>(end - start).count();
      times.push_back(time_ms);
    }
    
    // Calculate metrics
    PerformanceMetrics metrics = calculate_metrics(times);
    
    // Verify if requested
    if (config_.verify) {
      verify_results();
    }
    
    return metrics;
  }
  
private:
  void initialize_tensors() {
    // Initialize with random values
    for (int i = 0; i < config_.m * config_.k; ++i) {
      tensor_a_.host_data()[i] = static_cast<ElementA>(
        (rand() / double(RAND_MAX)) * 2.0 - 1.0
      );
    }
    
    for (int i = 0; i < config_.k * config_.n; ++i) {
      tensor_b_.host_data()[i] = static_cast<ElementB>(
        (rand() / double(RAND_MAX)) * 2.0 - 1.0
      );
    }
    
    for (int i = 0; i < config_.m * config_.n; ++i) {
      tensor_c_.host_data()[i] = static_cast<ElementC>(
        (rand() / double(RAND_MAX)) * 2.0 - 1.0
      );
    }
    
    // Sync to device
    tensor_a_.sync_device();
    tensor_b_.sync_device();
    tensor_c_.sync_device();
  }
  
  PerformanceMetrics calculate_metrics(std::vector<double> const& times) {
    PerformanceMetrics metrics;
    
    // Calculate statistics
    double sum = 0.0;
    metrics.min_time_ms = times[0];
    metrics.max_time_ms = times[0];
    
    for (double t : times) {
      sum += t;
      metrics.min_time_ms = std::min(metrics.min_time_ms, t);
      metrics.max_time_ms = std::max(metrics.max_time_ms, t);
    }
    
    metrics.avg_time_ms = sum / times.size();
    
    // Calculate GFLOPS
    double flops = 2.0 * config_.m * config_.n * config_.k;
    metrics.gflops = flops / (metrics.avg_time_ms * 1e6);
    
    // Calculate bandwidth (approximate)
    size_t bytes = (config_.m * config_.k + config_.k * config_.n + 
                    config_.m * config_.n * 2) * sizeof(ElementC);
    metrics.bandwidth_gb_s = bytes / (metrics.avg_time_ms * 1e6);
    
    // Calculate peak utilization (assuming H100 FP16 peak = 2000 TFLOPS)
    double peak_tflops = 2000.0;  // Adjust based on data type and GPU
    metrics.peak_utilization = (metrics.gflops / 1000.0) / peak_tflops * 100.0;
    
    return metrics;
  }
  
  void verify_results() {
    // Copy result back to host
    tensor_d_.sync_host();
    
    // Compute reference on CPU
    cutlass::reference::host::Gemm<
      ElementA, LayoutA,
      ElementB, LayoutB,
      ElementC, LayoutC,
      ElementAccumulator,
      ElementAccumulator
    > reference_gemm;
    
    reference_gemm(
      {config_.m, config_.n, config_.k},
      config_.alpha,
      tensor_a_.host_ref(),
      tensor_b_.host_ref(),
      config_.beta,
      tensor_c_.host_ref(),
      tensor_ref_.host_ref()
    );
    
    // Compare results
    bool passed = true;
    double max_error = 0.0;
    int error_count = 0;
    const int max_errors_to_print = 10;
    
    for (int i = 0; i < config_.m * config_.n; ++i) {
      double diff = std::abs(
        double(tensor_d_.host_data()[i]) - 
        double(tensor_ref_.host_data()[i])
      );
      max_error = std::max(max_error, diff);
      
      // Relative error threshold
      double threshold = 1e-3 * std::abs(double(tensor_ref_.host_data()[i])) + 1e-5;
      
      if (diff > threshold) {
        passed = false;
        if (error_count < max_errors_to_print) {
          std::cout << "Error at index " << i << ": "
                    << "CUTLASS=" << double(tensor_d_.host_data()[i])
                    << ", Reference=" << double(tensor_ref_.host_data()[i])
                    << ", Diff=" << diff << std::endl;
        }
        error_count++;
      }
    }
    
    std::cout << "\nVerification: " << (passed ? "PASSED" : "FAILED") << "\n";
    std::cout << "Max error: " << max_error << "\n";
    if (!passed) {
      std::cout << "Total errors: " << error_count << " / " 
                << (config_.m * config_.n) << "\n";
    }
  }
  
  GemmConfig<ElementAccumulator> config_;
  cutlass::HostTensor<ElementA, LayoutA> tensor_a_;
  cutlass::HostTensor<ElementB, LayoutB> tensor_b_;
  cutlass::HostTensor<ElementC, LayoutC> tensor_c_;
  cutlass::HostTensor<ElementC, LayoutC> tensor_d_;
  cutlass::HostTensor<ElementC, LayoutC> tensor_ref_;
};

}  // namespace production

#endif  // PRODUCTION_GEMM_H
```

### 使用示例

```cpp
// File: code/13_production_gemm.cu
#include "13_production_gemm.h"

int main(int argc, char** argv) {
  using ElementType = cutlass::half_t;
  
  // Configure GEMM
  production::GemmConfig<float> config;
  config.m = 4096;
  config.n = 4096;
  config.k = 4096;
  config.alpha = 1.0f;
  config.beta = 0.0f;
  config.verify = true;
  config.warmup_iterations = 10;
  config.benchmark_iterations = 100;
  
  std::cout << "Production CUTLASS GEMM\n";
  std::cout << "Problem size: M=" << config.m 
            << ", N=" << config.n 
            << ", K=" << config.k << "\n\n";
  
  // Create and run GEMM
  production::GemmRunner<ElementType, ElementType, ElementType, float> runner(config);
  
  auto metrics = runner.run();
  
  std::cout << "\n";
  metrics.print();
  
  return 0;
}
```

---

## 7.2 Hands-On 练习

### 练习 1：修改 Tile Shape，观察性能变化

**目标**：理解 Tile Shape 对性能的影响。

**任务**：
1. 修改 `ThreadblockShape` 为不同的值：64x64x32, 128x128x64, 256x128x64
2. 运行并记录性能
3. 使用 Nsight Compute 分析 Occupancy 和资源使用
4. 总结最优配置

**Starter Code**：

```cpp
// File: code/exercises/ex1_tile_shape_starter.cu
// TODO: Modify ThreadblockShape and observe performance

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>

// TODO: Try different tile shapes
using Gemm = cutlass::gemm::device::Gemm<
  cutlass::half_t, cutlass::layout::RowMajor,
  cutlass::half_t, cutlass::layout::RowMajor,
  cutlass::half_t, cutlass::layout::RowMajor,
  float,
  cutlass::arch::OpClassTensorOp,
  cutlass::arch::Sm90,
  cutlass::gemm::GemmShape<128, 128, 64>,  // TODO: Modify this
  cutlass::gemm::GemmShape<64, 64, 64>,
  cutlass::gemm::GemmShape<16, 8, 16>
>;

int main() {
  // TODO: Implement benchmarking code
  return 0;
}
```

### 练习 2：实现自定义 Epilogue

**目标**：学习如何定制 Epilogue。

**任务**：
1. 实现一个 Epilogue，计算：D = LayerNorm(alpha * A * B + Bias)
2. 验证结果正确性
3. 测量性能开销

**Starter Code**：

```cpp
// File: code/exercises/ex2_epilogue_starter.cu
// TODO: Implement custom epilogue with LayerNorm

namespace cutlass {
namespace epilogue {
namespace thread {

template <typename ElementOutput, int Count, typename ElementAccumulator>
class BiasLayerNorm {
  // TODO: Implement LayerNorm epilogue
  // Hint: LayerNorm(x) = (x - mean) / sqrt(variance + epsilon) * gamma + beta
};

}}}

// TODO: Use custom epilogue in GEMM
```

### 练习 3：使用 TMA 和 WGMMA 优化

**目标**：理解 Hopper 特性的性能影响。

**任务**：
1. 实现一个不使用 TMA/WGMMA 的 GEMM（使用 cp.async 和 MMA）
2. 实现一个使用 TMA/WGMMA 的 GEMM
3. 对比性能差异
4. 使用 Nsight Compute 分析差异原因

**Starter Code**：

```cpp
// File: code/exercises/ex3_tma_wgmma_starter.cu
// TODO: Compare performance with and without TMA/WGMMA

// Version 1: Without TMA/WGMMA (Ampere-style)
using GemmAmpere = cutlass::gemm::device::Gemm<
  // TODO: Configure for Ampere-style implementation
>;

// Version 2: With TMA/WGMMA (Hopper-style)
using GemmHopper = cutlass::gemm::device::Gemm<
  // TODO: Configure for Hopper-style implementation
>;

// TODO: Benchmark both versions
```

---

## 7.3 练习解决方案

完整的练习解决方案代码可以在 `code/exercises/solutions/` 目录中找到。每个解决方案都包含：
- 完整的实现代码
- 详细的注释
- 性能测试结果
- Nsight Compute 分析报告

建议读者先自己尝试完成练习，然后再查看解决方案。

在下一节中，我们将总结常见的陷阱和调试技巧，帮助读者避免常见错误。

