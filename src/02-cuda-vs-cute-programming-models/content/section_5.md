# 5. 何时使用哪种范式

在理解了 CUDA 和 CuTe 的设计哲学、核心概念和实际应用后，一个自然的问题是：**我应该使用哪种范式？** 答案不是简单的"A 比 B 好"，而是取决于具体的场景、需求和约束。

本节将提供实用的选择指南，帮助你在不同情况下做出明智的决策。核心原则是：**CUDA 和 CuTe 是互补的，而非替代关系**。

## 5.1 CUDA 的优势场景

CUDA 的命令式范式在以下场景中具有明显优势：

### 场景 1：需要精细控制每个线程的行为

当算法需要对每个线程的执行路径进行精细控制时，CUDA 的显式控制流更合适。

**示例**：自适应算法，根据数据特征动态调整计算策略。

```cpp
__global__ void adaptive_processing(const float* data, float* result, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    
    float value = data[tid];
    
    // 根据数据值选择不同的处理路径
    if (value < 0.1f) {
        result[tid] = fast_approximation(value);
    } else if (value < 0.5f) {
        result[tid] = medium_precision(value);
    } else {
        result[tid] = high_precision(value);
    }
}
```

**为什么 CUDA 更合适**：
- 复杂的控制流难以用 CuTe 的声明式操作表达
- 需要直接控制每个线程的分支行为

### 场景 2：不规则算法和数据结构

当算法涉及不规则的数据访问模式（如图算法、稀疏矩阵）时，CUDA 的灵活性更有优势。

**示例**：稀疏矩阵-向量乘法（SpMV）。

```cpp
__global__ void spmv_csr(const int* row_ptr, const int* col_idx,
                         const float* values, const float* x, float* y, int num_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;
    
    float sum = 0.0f;
    int row_start = row_ptr[row];
    int row_end = row_ptr[row + 1];
    
    // 不规则的访问模式
    for (int i = row_start; i < row_end; ++i) {
        sum += values[i] * x[col_idx[i]];
    }
    
    y[row] = sum;
}
```

**为什么 CUDA 更合适**：
- 数据访问模式不规则，难以用 Layout 描述
- 每个线程的工作量不同（负载不均衡）

### 场景 3：与现有 CUDA 代码集成

当需要与现有的 CUDA 代码库集成时，使用 CUDA 可以避免引入新的依赖和学习成本。

**示例**：在现有的 CUDA 项目中添加新功能。

```cpp
// 现有的 CUDA 代码库
__global__ void existing_kernel(...) { ... }

// 新增的功能（保持一致性）
__global__ void new_feature(...) {
    // 使用相同的 CUDA 风格
}
```

**为什么 CUDA 更合适**：
- 保持代码风格一致性
- 避免团队学习新范式的成本
- 减少依赖（CuTe 需要 CUTLASS 库）

### 场景 4：学习 GPU 编程的基础

对于初学者，CUDA 是理解 GPU 底层机制的最佳起点。

**为什么 CUDA 更合适**：
- 代码直接反映硬件行为（Grid/Block/Thread → SM/Warp/Core）
- 理解内存层次和访问模式的基础
- 为后续学习 CuTe 打下基础

**学习路径建议**：
1. 先学 CUDA，理解 GPU 的物理结构和执行模型
2. 手写优化的 CUDA 代码（如 Tiled GEMM），体会优化的复杂性
3. 再学 CuTe，理解如何用抽象简化优化

## 5.2 CuTe 的优势场景

CuTe 的声明式范式在以下场景中具有明显优势：

### 场景 1：密集线性代数

当算法涉及规则的多维数组操作（如 GEMM、Conv）时，CuTe 的 Layout 和 Tensor 抽象大幅简化代码。

**示例**：高性能 GEMM。

```cpp
__global__ void gemm_cute(const float* A_ptr, const float* B_ptr, float* C_ptr) {
    using namespace cute;
    
    // 声明式地描述 GEMM
    auto A = make_tensor(make_gmem_ptr(A_ptr), make_shape(_M{}, _K{}));
    auto B = make_tensor(make_gmem_ptr(B_ptr), make_shape(_K{}, _N{}));
    auto C = make_tensor(make_gmem_ptr(C_ptr), make_shape(_M{}, _N{}));
    
    // 使用 TiledMMA（自动利用 Tensor Core）
    gemm(TiledMMA{}, A, B, C);
}
```

**为什么 CuTe 更合适**：
- 代码简洁（从 100+ 行减少到 10-20 行）
- 自动利用 Tensor Core
- 易于调整 Tile 大小和线程布局

### 场景 2：利用 Hopper 新特性

Hopper 架构引入了 TMA（Tensor Memory Accelerator）、Thread Block Cluster 等新特性，CuTe 提供了高层抽象。

**示例**：使用 TMA 加载数据。

```cpp
__global__ void tma_load_cute(const float* gmem_ptr, float* smem_ptr) {
    using namespace cute;
    
    // 创建 TMA Tensor
    auto gmem_tensor = make_tensor(make_gmem_ptr(gmem_ptr), ...);
    auto smem_tensor = make_tensor(make_smem_ptr(smem_ptr), ...);
    
    // 使用 TMA 拷贝（一行代码）
    copy(TMA{}, gmem_tensor, smem_tensor);
}
```

**为什么 CuTe 更合适**：
- TMA 的 CUDA API 复杂且易错
- CuTe 封装了 TMA 的细节（Tensor Map 创建、Barrier 同步等）
- 代码更简洁、更安全

### 场景 3：快速原型和迭代

当需要快速验证算法或尝试不同的优化策略时，CuTe 的高层抽象可以大幅提高开发效率。

**示例**：尝试不同的 Tile 大小。

```cpp
// CUDA：需要修改多处代码
#define TILE_SIZE 16  // 改为 32 需要修改所有相关代码

// CuTe：只需修改一处
using TileShape = Shape<_16, _16, _8>;  // 改为 <_32, _32, _16> 即可
```

**为什么 CuTe 更合适**：
- 修改 Tile 大小、线程布局等参数更容易
- 代码更模块化，易于实验
- 编译时检查减少运行时错误

### 场景 4：可维护的高性能代码

当项目需要长期维护且性能要求高时，CuTe 的简洁性和可组合性是巨大优势。

**为什么 CuTe 更合适**：
- 代码行数少，维护成本低
- 抽象层次高，易于理解和修改
- 库持续更新，自动受益于新优化

## 5.3 混合使用的策略

在实际项目中，CUDA 和 CuTe 可以混合使用，发挥各自的优势。

### 策略 1：在同一个 Kernel 中混合使用

```cpp
__global__ void hybrid_kernel(const float* data_ptr, float* result_ptr) {
    using namespace cute;
    
    // CUDA：计算线程索引
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // CUDA：控制流
    if (tid % 2 == 0) {
        // CuTe：数据操作
        auto tensor = make_tensor(make_gmem_ptr(data_ptr), ...);
        auto value = tensor(tid);
        result_ptr[tid] = process(value);
    } else {
        // CUDA：直接访问
        result_ptr[tid] = data_ptr[tid];
    }
}
```

**适用场景**：算法的控制流部分用 CUDA，数据操作部分用 CuTe。

### 策略 2：不同 Kernel 使用不同范式

```cpp
// Kernel 1：CUDA（不规则算法）
__global__ void preprocess_cuda(...) { ... }

// Kernel 2：CuTe（密集计算）
__global__ void compute_cute(...) { ... }

// Kernel 3：CUDA（后处理）
__global__ void postprocess_cuda(...) { ... }

// Host 端调用
preprocess_cuda<<<...>>>(...);
compute_cute<<<...>>>(...);
postprocess_cuda<<<...>>>(...);
```

**适用场景**：不同阶段的算法特性不同。

### 策略 3：逐步迁移现有 CUDA 代码

```cpp
// 阶段 1：纯 CUDA
__global__ void gemm_v1_cuda(...) { ... }

// 阶段 2：部分使用 CuTe（数据加载）
__global__ void gemm_v2_hybrid(...) {
    // CuTe：数据加载
    auto A = make_tensor(...);
    copy(TiledCopy{}, A, smem_A);
    
    // CUDA：计算
    for (...) { ... }
}

// 阶段 3：完全 CuTe
__global__ void gemm_v3_cute(...) {
    gemm(TiledMMA{}, A, B, C);
}
```

**适用场景**：降低迁移风险，逐步验证性能。

## 5.4 学习路径建议

### 推荐的学习顺序

**阶段 1：CUDA 基础（1-2 个月）**
1. 学习 GPU 物理结构（Chapter 01）
2. 掌握 CUDA 编程模型（本章 Section 1）
3. 实现基础算法（向量加法、矩阵乘法、归约）
4. 理解内存优化（Coalescing、Shared Memory、Bank Conflict）

**阶段 2：CUDA 进阶（1-2 个月）**
1. 实现优化的 Tiled GEMM
2. 学习 Warp-level 编程（Shuffle、Cooperative Groups）
3. 使用 Profiler 分析性能（Nsight Compute）
4. 理解硬件限制（Occupancy、Register Pressure）

**阶段 3：CuTe 入门（1 个月）**
1. 学习 CuTe 设计哲学（本章 Section 2）
2. 掌握 Layout 和 Tensor 抽象（Chapter 09-11）
3. 用 CuTe 重写之前的 CUDA 代码
4. 对比性能和代码复杂度

**阶段 4：CuTe 进阶（1-2 个月）**
1. 学习 TiledCopy 和 TiledMMA（Chapter 12-13）
2. 使用 CuTe 实现高性能 GEMM
3. 学习 TMA 和 Hopper 特性（Chapter 16-21）
4. 阅读 CUTLASS 源码（Chapter 22-23）

### 双轨思维的培养

**核心理念**：用 CUDA 理解"为什么"，用 CuTe 实现"怎么做"。

**实践方法**：
1. **对比学习**：同一个算法分别用 CUDA 和 CuTe 实现
2. **性能分析**：理解 CuTe 生成的代码与手写 CUDA 的差异
3. **阅读源码**：阅读 CuTe 库的实现，理解抽象如何映射到硬件
4. **混合使用**：在实际项目中灵活选择范式

### 常见误区

❌ **误区 1**："CuTe 比 CUDA 更好，应该完全放弃 CUDA"
- ✅ **正确认识**：CuTe 是更高层的抽象，但理解 CUDA 仍然重要

❌ **误区 2**："CuTe 太复杂，学习成本太高"
- ✅ **正确认识**：CuTe 的学习曲线陡峭，但长期收益巨大

❌ **误区 3**："CuTe 只适用于 GEMM"
- ✅ **正确认识**：CuTe 适用于所有规则的多维数组操作

❌ **误区 4**："手写 CUDA 总是比 CuTe 快"
- ✅ **正确认识**：CuTe 可以达到或超过手写 CUDA（利用硬件特性）

---

## 小结

选择 CUDA 还是 CuTe，取决于具体的场景：

- **CUDA**：精细控制、不规则算法、现有代码集成、学习基础
- **CuTe**：密集线性代数、Hopper 新特性、快速原型、可维护性
- **混合使用**：在同一项目中灵活组合两种范式

**核心原则**：CUDA 和 CuTe 是互补的工具，掌握双轨思维是成为 GPU 编程专家的关键。

---

## 本章总结

本章通过五个部分系统地对比了 CUDA 和 CuTe 两种编程范式：

1. **CUDA 编程模型回顾**：命令式、显式控制、手动优化
2. **CuTe 设计哲学**：声明式、编译时计算、Layout/Tensor 抽象
3. **核心概念对比**：线程索引 vs Coord、数组访问 vs Layout、循环 vs 操作、手动 vs 库优化
4. **代码示例对比**：矩阵转置和 GEMM Tile 的完整实现
5. **何时使用哪种范式**：场景分析、混合策略、学习路径

**关键要点**：
- CUDA 提供完全控制权，但代码冗长、易错
- CuTe 提供高层抽象，代码简洁、安全，但学习曲线陡峭
- 两种范式互补，掌握双轨思维是关键
- 本书后续章节将持续采用 CUDA + CuTe 双轨讲解

**下一步**：
- Chapter 03：深入 CUDA 的线程模型与执行模型
- Chapter 04：深入 CUDA 的内存模型与访问模式
- Chapter 09-15：CuTe 完全指南（Layout、Tensor、操作）

---

## 参考资料

1. NVIDIA. "CUDA C++ Programming Guide". https://docs.nvidia.com/cuda/cuda-c-programming-guide/
2. NVIDIA. "CuTe Documentation". https://docs.nvidia.com/cutlass/media/docs/cpp/cute/index.html
3. NVIDIA. "Hopper Tuning Guide". https://docs.nvidia.com/cuda/pdf/Hopper_Tuning_Guide.pdf
4. NVIDIA. "CUTLASS Examples". https://github.com/NVIDIA/cutlass/tree/main/examples

