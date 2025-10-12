# GPU 高性能编程深度指南
## CUDA + CuTe 双轨并行：Hopper/Blackwell 架构完全掌握

![License](https://img.shields.io/badge/license-MIT-green)
![Build PDF](https://github.com/codes1gn/computing-with-gpu/actions/workflows/build-pdf.yml/badge.svg)
![Build EPUB](https://github.com/codes1gn/computing-with-gpu/actions/workflows/build-epub.yml/badge.svg)
![Deploy Pages](https://github.com/codes1gn/computing-with-gpu/actions/workflows/deploy-pages.yml/badge.svg)

> 面向 GPU 开发者的深度技术参考书 — 从物理架构到高级编程

---

## 📚 在线阅读与下载

- **在线阅读（GitHub Pages）**：[https://codes1gn.github.io/computing-with-gpu](https://codes1gn.github.io/computing-with-gpu)
- **最新 PDF**：[Releases 页面](https://github.com/codes1gn/computing-with-gpu/releases) 自动附件
- **最新 EPUB**：[Releases 页面](https://github.com/codes1gn/computing-with-gpu/releases) 自动附件
- **提交勘误**：[Issue 模板](https://github.com/codes1gn/computing-with-gpu/issues/new)

---

## 📖 项目概述

本电子书是一本**深度技术参考书**，专为已有 GPU 编程基础的开发者设计。本书采用 **CUDA + CuTe 双轨并行** 的方式，从 GPU 物理架构出发，深入讲解 Hopper/Blackwell 架构的核心特性，特别是 **TMA（Tensor Memory Accelerator）** 这一重点中的重点。

### 🎯 核心目标

- **物理到抽象**：从 GPU 物理结构出发，建立完整的架构认知
- **CUDA + CuTe 并重**：两种编程范式对比学习，深入理解抽象层次
- **TMA 完全掌握**：物理行为、概念模型、CUDA/CuTe 编程、性能优化
- **工具书级别**：CuTe 类型推导规则、操作语义的完整参考

### ⭐ **写作哲学：示例优先，图表丰富**

本书采用**示例驱动**的教学方法，坚持以下原则：

#### 🔍 示例优先原则
- **每个概念必须配备具体示例**：禁止纯理论讨论
- **示例先行**：先展示代码，再解释原理
- **多层次示例**：入门示例 → 教学示例 → 实战示例 → 性能示例
- **示例密度**：平均每 500-800 字包含一个代码示例或图表

#### 📊 图表丰富原则
- **每章至少 5-8 个图表**：架构图、流程图、内存布局图、性能图表
- **视觉化优先**：复杂概念必须配备图表说明
- **图表密度**：每 1000-1500 字必须包含一个图表

### 📌 三大核心重点

#### 重点一：架构与物理 + 抽象概念
- GPU 物理结构（SM、Memory Hierarchy、Interconnect）
- Hopper/Blackwell 架构特性
- 线程模型、内存模型、执行模型
- 物理行为与抽象概念的映射关系

#### 重点二：CuTe 完全指南（工具书级别）
- **核心概念**：Coord、Shape、Stride、Layout
- **CuTe Operations**：Partition、Tile、Composition、Slice 等
- **类型推导规则**：operand → result 的类型推导完整规则
- **CuTe vs CUDA**：两种编程范式的对比与选择

#### 重点三：TMA 深度掌握（重点中的重点）
- **物理行为**：TMA 硬件单元的工作原理
- **概念模型**：Tensor Map、多维数据传输抽象
- **CUDA 编程**：TMA 的 CUDA API 使用
- **CuTe 编程**：TMA 的 CuTe 集成与高级用法
- **性能优化**：TMA 的最佳实践与调优技巧

---

## 🎓 目标读者

### 适合人群
- **已有 GPU 编程基础**的开发者和研究人员
- 需要深入理解 Hopper/Blackwell 架构的工程师
- 希望掌握 CuTe 编程范式的开发者
- 从事高性能计算、AI 系统优化的专业人员

### 前置知识
- **必需**：
  - GPU 编程基础（CUDA 或类似经验）
  - C/C++ 编程能力
  - 计算机体系结构基础
- **推荐**：
  - 并行计算概念
  - 线性代数基础
  - 性能优化经验

---

## 🚀 学习目标

完成本书学习后，读者将能够：

1. **深入理解 GPU 物理架构**
   - 掌握 GPU 的物理结构（SM、Memory Hierarchy、Interconnect）
   - 理解 Hopper/Blackwell 架构的硬件创新
   - 建立物理行为与抽象概念的完整映射

2. **精通 CUDA + CuTe 双轨编程**
   - 理解 CUDA 和 CuTe 的设计哲学差异
   - 掌握 CuTe 的核心抽象（Coord、Shape、Stride、Layout）
   - 熟练使用 CuTe Operations 并理解类型推导规则
   - 能够在两种范式间自如切换

3. **完全掌握 TMA**
   - 理解 TMA 的硬件实现和物理行为
   - 掌握 TMA 的 CUDA 和 CuTe 编程方式
   - 应用 TMA 性能优化最佳实践
   - 解决 TMA 相关的实际问题

4. **工具书级别的参考能力**
   - 快速查阅 CuTe 类型推导规则
   - 理解 CuTe Operations 的语义和用法
   - 掌握性能分析和调优方法

---

## 📚 章节划分

本书采用**深度优先、重点突出**的学习路径，分为 5 个部分，共 24 章。每章都是深入的技术内容，没有"水分"。

### Part 1: GPU 物理架构与编程基础（4 章）

#### Chapter 01: GPU 物理结构深入解析
- **主题**：SM 架构、Memory Hierarchy、Interconnect、物理布局
- **学习目标**：建立完整的 GPU 物理架构认知
- **依赖**：无
- **预计字数**：8000-10000
- **重点**：从物理层面理解 GPU，包括 Hopper H100 的详细结构
- **工具引入**：Nsight Compute 基础使用（查看硬件指标）
- **📊 图表要求**：6-8 个（GPU 架构图、SM 结构图、内存层次图、互连拓扑图）
- **🔍 示例要求**：5-6 个（硬件查询、内存带宽测试、SM 利用率测试）

#### Chapter 02: CUDA 与 CuTe 编程模型对比
- **主题**：CUDA 编程模型、CuTe 设计哲学、两者对比
- **学习目标**：理解两种编程范式的差异和适用场景
- **依赖**：Chapter 01
- **预计字数**：7000-9000
- **重点**：建立 CUDA 和 CuTe 的双轨思维
- **📊 图表要求**：5-6 个（编程模型对比图、抽象层次图、代码结构对比）
- **🔍 示例要求**：6-8 个（同一功能的 CUDA vs CuTe 实现对比）

#### Chapter 03: 线程模型与执行模型
- **主题**：Thread、Warp、Block、Grid、SIMT、Warp 调度
- **学习目标**：深入理解 GPU 的线程组织和执行机制
- **依赖**：Chapter 01, 02
- **预计字数**：8000-10000
- **重点**：物理执行与抽象模型的映射
- **工具使用**：Nsight Compute 分析 Warp 执行

#### Chapter 04: 内存模型与访问模式
- **主题**：Memory Hierarchy、Coalescing、Bank Conflict、缓存行为
- **学习目标**：掌握内存系统的物理行为和优化技术
- **依赖**：Chapter 01, 03
- **预计字数**：9000-11000
- **重点**：内存访问的物理行为和性能影响
- **工具使用**：Nsight Compute 分析内存访问模式

---

### Part 2: Hopper/Blackwell 架构新特性（4 章）

#### Chapter 05: Hopper 架构深度解析
- **主题**：Hopper SM 结构、第 4 代 Tensor Core、新特性概览
- **学习目标**：全面理解 Hopper 架构的创新
- **依赖**：Chapter 01
- **预计字数**：9000-11000
- **重点**：Hopper 相比 Ampere 的关键改进

#### Chapter 06: Thread Block Cluster 与 Distributed Shared Memory
- **主题**：CTA Cluster 物理实现、Distributed SMEM、编程模型
- **学习目标**：掌握 Cluster 级别的并行编程
- **依赖**：Chapter 03, 05
- **预计字数**：8000-10000
- **重点**：Cluster 的物理行为和 CUDA/CuTe 编程

#### Chapter 07: Warp Group 编程
- **主题**：Warp Group 概念、128 线程协同、使用场景
- **学习目标**：理解和使用 Warp Group 特性
- **依赖**：Chapter 03, 06
- **预计字数**：7000-9000
- **重点**：Warp Group 在 Tensor Core 编程中的应用

#### Chapter 08: 异步执行与 Asynchronous Barrier
- **主题**：Async Copy、Asynchronous Barrier、Pipeline 模式
- **学习目标**：掌握现代 GPU 的异步编程
- **依赖**：Chapter 04, 06
- **预计字数**：8000-10000
- **重点**：异步操作的物理行为和编程模式

---

### Part 3: CuTe 完全指南（工具书级别）（7 章）

#### Chapter 09: CuTe 基础：Coord 与 Shape
- **主题**：Coord 概念、Shape 定义、编译时 vs 运行时
- **学习目标**：理解 CuTe 的基础抽象
- **依赖**：Chapter 02
- **预计字数**：7000-9000
- **重点**：Coord 和 Shape 的类型系统

#### Chapter 10: CuTe Stride 与 Layout 系统
- **主题**：Stride 语义、Layout 构造、Layout 代数
- **学习目标**：掌握 CuTe 的 Layout 系统
- **依赖**：Chapter 09
- **预计字数**：9000-11000
- **重点**：Layout 的数学模型和物理映射

#### Chapter 11: CuTe Tensor 抽象
- **主题**：Tensor 定义、Tensor 操作、Tensor 视图
- **学习目标**：理解 CuTe 的 Tensor 抽象
- **依赖**：Chapter 10
- **预计字数**：8000-10000
- **重点**：Tensor = Pointer + Layout

#### Chapter 12: CuTe Operations - Partition 与 Tile
- **主题**：Partition 语义、Tile 操作、线程数据映射
- **学习目标**：掌握 CuTe 的核心操作
- **依赖**：Chapter 11
- **预计字数**：9000-11000
- **重点**：Partition 的类型推导规则（工具书级别）

#### Chapter 13: CuTe Operations - Composition 与 Slice
- **主题**：Layout Composition、Slice 操作、高级组合
- **学习目标**：掌握 CuTe 的高级操作
- **依赖**：Chapter 12
- **预计字数**：8000-10000
- **重点**：Composition 的类型推导规则（工具书级别）

#### Chapter 14: CuTe 类型推导规则完全指南
- **主题**：所有 CuTe Operations 的类型推导规则
- **学习目标**：工具书级别的类型推导参考
- **依赖**：Chapter 12, 13
- **预计字数**：10000-12000
- **重点**：operand → result 的完整推导规则表

#### Chapter 15: CuTe vs CUDA 编程模式对比
- **主题**：相同功能的 CUDA 和 CuTe 实现对比
- **学习目标**：理解两种范式的优劣和选择
- **依赖**：Chapter 14
- **预计字数**：8000-10000
- **重点**：实际案例对比分析

---

### Part 4: TMA 完全指南（重点中的重点）（6 章）

#### Chapter 16: TMA 硬件实现与物理行为
- **主题**：TMA 硬件单元、物理数据路径、与传统方式对比
- **学习目标**：深入理解 TMA 的物理实现
- **依赖**：Chapter 04, 05
- **预计字数**：9000-11000
- **重点**：TMA 的硬件架构和物理行为

#### Chapter 17: TMA 概念模型与抽象
- **主题**：Tensor Map、多维数据传输、Swizzle 模式
- **学习目标**：理解 TMA 的抽象模型
- **依赖**：Chapter 16
- **预计字数**：8000-10000
- **重点**：TMA 的概念模型和设计思想

#### Chapter 18: TMA CUDA 编程详解
- **主题**：TMA CUDA API、Tensor Map 创建、TMA Load/Store
- **学习目标**：掌握 TMA 的 CUDA 编程
- **依赖**：Chapter 17
- **预计字数**：10000-12000
- **重点**：TMA CUDA 编程的完整实践

#### Chapter 19: TMA CuTe 编程详解
- **主题**：TMA 的 CuTe 集成、CuTe TMA Tensor、高级用法
- **学习目标**：掌握 TMA 的 CuTe 编程
- **依赖**：Chapter 14, 18
- **预计字数**：10000-12000
- **重点**：TMA CuTe 编程的完整实践

#### Chapter 20: TMA 性能优化最佳实践
- **主题**：TMA 性能调优、常见陷阱、优化技巧
- **学习目标**：掌握 TMA 的性能优化
- **依赖**：Chapter 18, 19
- **预计字数**：9000-11000
- **重点**：TMA 性能优化的系统方法
- **工具使用**：Nsight Compute 深度分析 TMA

#### Chapter 21: TMA 高级用法与实战案例
- **主题**：TMA 在 GEMM 中的应用、复杂数据模式、实战案例
- **学习目标**：综合应用 TMA 解决实际问题
- **依赖**：Chapter 20
- **预计字数**：10000-12000
- **重点**：TMA 的高级技巧和完整案例

---

### Part 5: CUTLASS 与综合实战（3 章）

#### Chapter 22: CUTLASS 架构与 CuTe 集成
- **主题**：CUTLASS 3.x 架构、CuTe 在 CUTLASS 中的应用
- **学习目标**：理解 CUTLASS 的设计和 CuTe 集成
- **依赖**：Chapter 14, 21
- **预计字数**：8000-10000
- **重点**：CUTLASS 如何使用 CuTe 和 TMA

#### Chapter 23: CUTLASS GEMM 深入实现
- **主题**：CUTLASS GEMM 的完整实现、Mainloop、Epilogue
- **学习目标**：掌握 CUTLASS GEMM 的实现细节
- **依赖**：Chapter 22
- **预计字数**：11000-13000
- **重点**：从零理解 CUTLASS GEMM

#### Chapter 24: 综合性能优化与调优实战
- **主题**：完整的性能优化流程、实战案例、调优技巧
- **学习目标**：综合应用所学知识进行性能优化
- **依赖**：所有前序章节
- **预计字数**：10000-12000
- **重点**：系统的性能优化方法论
- **工具使用**：Nsight Compute + Nsight Systems 综合分析

---

## � 章节统计

| 部分 | 章节数 | 预计总字数 | 主要内容 |
|------|--------|-----------|---------|
| Part 1: 物理架构与基础 | 4 | 32,000-40,000 | GPU 物理结构、CUDA/CuTe 对比、线程/内存模型 |
| Part 2: Hopper/Blackwell 新特性 | 4 | 32,000-40,000 | Hopper 架构、Cluster、Warp Group、异步编程 |
| Part 3: CuTe 完全指南 | 7 | 59,000-73,000 | CuTe 核心概念、类型推导规则（工具书级别） |
| Part 4: TMA 完全指南 | 6 | 56,000-70,000 | TMA 物理/概念/编程/优化（重点中的重点） |
| Part 5: CUTLASS 与实战 | 3 | 29,000-35,000 | CUTLASS 架构、GEMM 实现、综合优化 |
| **总计** | **24** | **208,000-258,000** | 深度技术参考书 |

### 重点分布

- **TMA 相关内容**：6 章（Ch16-21）+ 多章节中的 TMA 应用
- **CuTe 相关内容**：7 章（Ch09-15）+ 多章节中的 CuTe 编程
- **性能分析工具**：贯穿全书，从 Ch01 开始引入，逐步深入
- **CUDA + CuTe 并重**：每个主题都包含两种编程范式的对比

---

## �📖 参考资料索引

### 官方文档（Primary References）

#### CUDA 核心文档
1. **CUDA C++ Programming Guide**
   - URL: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
   - 用途：CUDA 编程的权威指南
   - 重点章节：Programming Model, Hardware Implementation, Performance Guidelines

2. **CUDA C++ Best Practices Guide**
   - URL: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
   - 用途：性能优化最佳实践
   - 重点章节：Performance Metrics, Memory Optimization, Execution Configuration

#### 架构文档
3. **Hopper Tuning Guide**
   - URL: https://docs.nvidia.com/cuda/pdf/Hopper_Tuning_Guide.pdf
   - 用途：Hopper 架构优化指南
   - 重点内容：Architecture-specific optimizations, TMA usage

4. **NVIDIA Hopper Architecture In-Depth**
   - URL: https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
   - 用途：Hopper 架构深度解析
   - 重点内容：New features, architectural improvements

#### CuTe 和 CUTLASS 文档
5. **CUTLASS Documentation**
   - URL: https://docs.nvidia.com/cutlass/media/docs/cpp/cute/index.html
   - 用途：CuTe 编程指南
   - 重点内容：Core concepts, Layout system

6. **CuTe TMA Tensors**
   - URL: https://docs.nvidia.com/cutlass/media/docs/cpp/cute/0z_tma_tensors.html
   - 用途：CuTe 中的 TMA 使用
   - 重点内容：TMA integration, Tensor Map

#### 教程和示例
7. **Hopper TMA Tutorial (Colfax Research)**
   - URL: https://research.colfax-intl.com/tutorial-hopper-tma/
   - 用途：TMA 实战教程
   - 重点内容：Practical TMA usage examples

### 代码示例（Code Examples）

8. **CUTLASS Examples - CuTe**
   - URL: https://github.com/NVIDIA/cutlass/tree/main/examples/cute
   - 用途：CuTe 官方示例代码
   - 重点内容：各种 CuTe 编程模式

9. **CUTLASS Examples - General**
   - URL: https://github.com/NVIDIA/cutlass/tree/main/examples
   - 用途：CUTLASS 库示例
   - 重点内容：GEMM, Convolution 等实现

### 补充资料（Supplementary）

10. **NVIDIA Developer Blog**
    - URL: https://developer.nvidia.com/blog/
    - 用途：最新技术文章和案例研究

11. **CUDA Toolkit Documentation**
    - URL: https://docs.nvidia.com/cuda/
    - 用途：完整的 CUDA 工具链文档

---

## 📋 写作规范与风格指南

### 语言和风格

1. **语言要求**
   - 使用**简体中文**作为主要语言
   - 技术术语首次出现时提供**中英文对照**，如：线程块（Thread Block）
   - 代码注释使用**英文**（符合工业标准）

2. **写作风格**
   - **清晰简洁**：避免冗长复杂的句子
   - **循序渐进**：从简单到复杂，从概念到实现
   - **实例驱动**：每个概念都配合代码示例
   - **图文并茂**：使用图表辅助理解（架构图、流程图、内存布局图等）

3. **术语一致性**
   - 严格遵循 `GLOSSARY.md` 中的术语定义
   - 不同章节使用相同的术语翻译
   - 避免同一概念使用多个不同的中文翻译

### 内容结构

每章应包含以下部分：

1. **章节概述**（200-300 字）
   - 本章要解决的问题
   - 学习目标
   - 与其他章节的关系

2. **核心内容**
   - 概念解释（配合图表）
   - 物理实现（硬件层面）
   - 抽象模型（编程层面）
   - 代码示例（完整可运行）

3. **实践练习**（可选）
   - 2-3 个动手练习
   - 难度递增

4. **本章小结**（200-300 字）
   - 关键要点回顾
   - 与下一章的衔接

5. **参考资料**
   - 本章引用的具体文档章节
   - 推荐的延伸阅读

### 代码规范

1. **代码示例要求**
   - **完整性**：代码应该能够直接编译运行
   - **注释充分**：关键行必须有注释
   - **格式规范**：遵循 Google C++ Style Guide
   - **性能意识**：展示最佳实践，避免反模式

2. **代码模板**

```cuda
// File: example_kernel.cu
// Description: Brief description of what this code does
// Chapter: XX - Chapter Title

#include <cuda_runtime.h>
#include <stdio.h>

// Kernel function
__global__ void exampleKernel(float* input, float* output, int N) {
    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check
    if (idx < N) {
        // Kernel logic here
        output[idx] = input[idx] * 2.0f;
    }
}

// Host function
int main() {
    // 1. Setup
    const int N = 1024;
    size_t bytes = N * sizeof(float);

    // 2. Allocate host memory
    float *h_input = (float*)malloc(bytes);
    float *h_output = (float*)malloc(bytes);

    // 3. Initialize input data
    for (int i = 0; i < N; i++) {
        h_input[i] = (float)i;
    }

    // 4. Allocate device memory
    float *d_input, *d_output;
    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);

    // 5. Copy data to device
    cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);

    // 6. Launch kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    exampleKernel<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_output, N);

    // 7. Copy results back
    cudaMemcpy(h_output, d_output, bytes, cudaMemcpyDeviceToHost);

    // 8. Verify results
    // ... verification code ...

    // 9. Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    free(h_input);
    free(h_output);

    return 0;
}
```

3. **CuTe 代码示例模板**

```cpp
// File: cute_example.cu
// Description: CuTe example demonstrating Layout usage
// Chapter: XX - Chapter Title

#include <cute/tensor.hpp>
#include <cute/layout.hpp>

using namespace cute;

__global__ void cuteKernel() {
    // Define a layout: (M, N) with column-major storage
    auto layout = make_layout(
        make_shape(Int<16>{}, Int<16>{}),
        make_stride(Int<1>{}, Int<16>{})
    );

    // Create a tensor view
    // ... CuTe operations ...
}

int main() {
    // Launch kernel
    cuteKernel<<<1, 128>>>();
    cudaDeviceSynchronize();

    return 0;
}
```

### 图表规范

1. **架构图**
   - 使用 Mermaid 或 draw.io
   - 清晰标注各个组件
   - 使用统一的配色方案

2. **流程图**
   - 使用 Mermaid flowchart
   - 从上到下或从左到右
   - 关键步骤用不同颜色标注

3. **内存布局图**
   - 使用 ASCII art 或图片
   - 清晰标注地址、大小、对齐
   - 展示数据流动方向

4. **性能图表**
   - 使用 matplotlib 或类似工具
   - 包含清晰的图例和坐标轴标签
   - 提供数据来源

### 引用规范

1. **文献引用**
   - 格式：`[文档名称](URL)` 或 `[作者, 年份]`
   - 在章节末尾列出所有引用

2. **交叉引用**
   - 章节引用：`见 Chapter XX: 章节标题`
   - 小节引用：`见 Chapter XX, Section Y.Z`
   - 代码引用：`参考代码清单 XX-Y`

---

## 📚 核心术语表（GLOSSARY）

本术语表定义了全书使用的标准术语及其翻译。**所有章节必须严格遵循此表**。

### 基础概念

| 英文术语 | 中文翻译 | 缩写 | 说明 |
|---------|---------|------|------|
| Thread | 线程 | - | GPU 执行的最小单位 |
| Warp | 线程束 | - | 32 个线程的执行组 |
| Thread Block | 线程块 | Block | 线程的逻辑组织单位 |
| Cooperative Thread Array | 协作线程数组 | CTA | Thread Block 的另一种称呼 |
| Grid | 网格 | - | 所有线程块的集合 |
| Kernel | 核函数 | - | 在 GPU 上执行的函数 |
| Streaming Multiprocessor | 流式多处理器 | SM | GPU 的计算单元 |
| CUDA Core | CUDA 核心 | - | 执行标量运算的单元 |
| Tensor Core | 张量核心 | - | 执行矩阵运算的专用单元 |

### Hopper/Blackwell 新特性

| 英文术语 | 中文翻译 | 缩写 | 说明 |
|---------|---------|------|------|
| Thread Block Cluster | 线程块簇 | Cluster | 多个 CTA 的组合 |
| Warp Group | 线程束组 | - | 4 个 Warp 的组合（128 线程） |
| Tensor Memory Accelerator | 张量内存加速器 | TMA | Hopper 的异步内存单元 |
| Distributed Shared Memory | 分布式共享内存 | - | 跨 CTA 的共享内存 |
| Asynchronous Barrier | 异步屏障 | - | 新的同步原语 |
| Transaction Elimination | 事务消除 | - | Hopper 的内存优化特性 |

### 内存相关

| 英文术语 | 中文翻译 | 缩写 | 说明 |
|---------|---------|------|------|
| Global Memory | 全局内存 | - | GPU 的主内存 |
| Shared Memory | 共享内存 | SMEM | 片上快速内存 |
| Local Memory | 局部内存 | - | 线程私有内存 |
| Constant Memory | 常量内存 | - | 只读缓存内存 |
| Texture Memory | 纹理内存 | - | 带缓存的只读内存 |
| Register | 寄存器 | - | 最快的存储 |
| L1 Cache | 一级缓存 | - | SM 级别缓存 |
| L2 Cache | 二级缓存 | - | 全局缓存 |

### CuTe 相关

| 英文术语 | 中文翻译 | 缩写 | 说明 |
|---------|---------|------|------|
| Layout | 布局 | - | CuTe 的核心抽象 |
| Tensor | 张量 | - | 数据 + 布局 |
| Shape | 形状 | - | 张量的维度 |
| Stride | 步长 | - | 维度间的跨度 |
| Swizzle | 交织 | - | 内存访问模式优化 |
| Partition | 分区 | - | 数据分割 |
| Tile | 分块 | - | 数据块 |

### 性能相关

| 英文术语 | 中文翻译 | 缩写 | 说明 |
|---------|---------|------|------|
| Occupancy | 占用率 | - | SM 资源利用率 |
| Throughput | 吞吐量 | - | 单位时间处理量 |
| Latency | 延迟 | - | 操作完成时间 |
| Bandwidth | 带宽 | BW | 数据传输速率 |
| Coalescing | 合并访问 | - | 内存访问优化 |
| Bank Conflict | 存储体冲突 | - | 共享内存访问冲突 |
| Warp Divergence | 线程束分化 | - | 分支导致的效率损失 |

---

## 🤖 Remote Agent 工作流程

本节为 **remote agents** 提供详细的工作指南，确保各章节的一致性和质量。

### Agent 工作步骤

#### 1. 准备阶段（Preparation）

**输入**：
- 本 README.md（全局指南）
- 对应章节的 `chapters/XX-chapter-name/README.md`（章节指南）
- `GLOSSARY.md`（术语表）
- `STYLE_GUIDE.md`（风格指南）

**任务**：
- 仔细阅读章节 README，理解本章的目标和范围
- 检查依赖章节，确保理解前置知识
- 查阅参考资料，收集必要的信息

#### 2. 大纲设计（Outline）

**输出**：`chapters/XX-chapter-name/outline.md`

**内容**：
- 章节结构（Section 和 Subsection）
- 每个小节的要点（bullet points）
- 计划使用的代码示例
- 计划使用的图表

**验收标准**：
- 覆盖章节 README 中的所有学习目标
- 逻辑流畅，循序渐进
- 字数分配合理

#### 3. 内容编写（Writing）

**输出**：`chapters/XX-chapter-name/content.md`

**要求**：
- 严格遵循 `outline.md`
- 使用 `GLOSSARY.md` 中的标准术语
- 代码示例完整可运行
- 图表清晰准确

**质量检查**：
- [ ] 术语使用一致
- [ ] 代码可编译运行
- [ ] 图表清晰易懂
- [ ] 引用格式正确
- [ ] 无语法错误

#### 4. 代码验证（Code Verification）

**任务**：
- 编译所有代码示例
- 运行并验证输出
- 测试不同的输入情况
- 记录性能数据（如适用）

**输出**：`chapters/XX-chapter-name/code/`
- 所有代码文件
- `Makefile` 或 `CMakeLists.txt`
- `README.md`（编译和运行说明）

#### 5. 交叉引用检查（Cross-Reference）

**任务**：
- 检查对其他章节的引用是否准确
- 确保被引用的内容存在
- 更新 `chapters/XX-chapter-name/references.md`

#### 6. 自我审查（Self-Review）

**检查清单**：
- [ ] 学习目标是否达成
- [ ] 内容是否准确无误
- [ ] 代码是否可运行
- [ ] 图表是否清晰
- [ ] 术语是否一致
- [ ] 引用是否完整
- [ ] 字数是否符合要求
- [ ] 风格是否统一

#### 7. 提交（Submission）

**提交内容**：
- `content.md`（主要内容）
- `outline.md`（大纲）
- `code/`（代码示例）
- `images/`（图片）
- `references.md`（参考资料）
- `metadata.yaml`（元数据）

### Agent 注意事项

1. **独立性**：每章应该相对独立，但要明确标注依赖
2. **一致性**：严格遵循术语表和风格指南
3. **完整性**：代码必须完整可运行，不能有伪代码
4. **准确性**：技术细节必须准确，引用权威资料
5. **可读性**：面向学习者，不是专家论文

### 常见问题（FAQ for Agents）

**Q: 如果发现术语表中没有某个术语怎么办？**
A: 在 `chapters/XX-chapter-name/README.md` 中记录，并建议添加到全局术语表。暂时使用最常见的翻译，并标注 `[待确认]`。

**Q: 如果依赖的章节还未完成怎么办？**
A: 基于该章节的 README 和 outline 进行假设，并在文档中标注 `[依赖 Chapter XX]`。

**Q: 代码示例应该多详细？**
A: 核心示例应该完整可运行（包括 main 函数）。辅助示例可以是代码片段，但要清晰标注上下文。

**Q: 如何处理版本差异（如 CUDA 11 vs 12）？**
A: 优先使用最新稳定版本（CUDA 12.x），如有版本特定内容，明确标注版本号。

---

## 📁 项目结构

```
gpu-programming-guide/
├── README.md                          # 本文件（主 README）
├── GLOSSARY.md                        # 术语表
├── STYLE_GUIDE.md                     # 风格指南
├── REFERENCES.md                      # 全局参考资料
├── .gitignore
├── LICENSE
│
├── chapters/                          # 所有章节
│   ├── 01-gpu-computing-overview/
│   │   ├── README.md                  # 章节指南（给 Agent）
│   │   ├── outline.md                 # 章节大纲
│   │   ├── content.md                 # 主要内容
│   │   ├── references.md              # 章节参考资料
│   │   ├── metadata.yaml              # 元数据
│   │   ├── code/                      # 代码示例
│   │   │   ├── example1.cu
│   │   │   ├── Makefile
│   │   │   └── README.md
│   │   └── images/                    # 图片资源
│   │       ├── gpu-architecture.png
│   │       └── ...
│   │
│   ├── 02-cuda-quick-start/
│   │   └── ...
│   │
│   ├── 03-gpu-hardware-basics/
│   │   └── ...
│   │
│   └── ... (共 24 章)
│
├── assets/                            # 全局资源
│   ├── images/                        # 共享图片
│   ├── diagrams/                      # 架构图等
│   └── templates/                     # 模板文件
│       ├── chapter-readme-template.md
│       ├── chapter-outline-template.md
│       └── code-template.cu
│
├── scripts/                           # 自动化脚本
│   ├── bootstrap.py                   # 生成章节目录结构
│   ├── validate.py                    # 验证一致性
│   ├── compile_code.sh                # 编译所有代码
│   ├── check_references.py            # 检查引用
│   └── generate_book.py               # 生成最终电子书
│
├── build/                             # 构建输出
│   ├── html/                          # HTML 版本
│   ├── pdf/                           # PDF 版本
│   └── epub/                          # EPUB 版本
│
└── docs/                              # 项目文档
    ├── contributing.md                # 贡献指南
    ├── architecture.md                # 项目架构说明
    └── workflow.md                    # 工作流程详解
```

---

## ✅ 质量控制标准

### 内容质量

1. **技术准确性**
   - 所有技术细节必须有权威来源支持
   - 代码示例必须在目标平台上测试通过
   - 性能数据必须可复现

2. **完整性**
   - 覆盖章节 README 中的所有学习目标
   - 代码示例完整可运行
   - 图表清晰完整

3. **一致性**
   - 术语使用符合 GLOSSARY.md
   - 代码风格统一
   - 引用格式一致

### 代码质量

1. **可编译性**
   - 所有 `.cu` 文件必须能用 `nvcc` 编译
   - 提供 `Makefile` 或 `CMakeLists.txt`
   - 明确 CUDA 版本要求（推荐 12.x）

2. **可运行性**
   - 代码在目标 GPU 上可运行（Hopper/Ampere）
   - 包含错误检查
   - 输出清晰易懂

3. **最佳实践**
   - 遵循 CUDA 最佳实践
   - 避免常见错误（如未检查 CUDA 错误）
   - 性能合理（不要求最优，但要合理）

### 文档质量

1. **可读性**
   - 语句通顺，逻辑清晰
   - 避免过于复杂的句子
   - 适当使用列表和表格

2. **教学性**
   - 循序渐进，由浅入深
   - 概念解释清晰
   - 提供足够的示例

3. **格式规范**
   - Markdown 格式正确
   - 代码块语法高亮
   - 图片链接有效

---

## 🔧 自动化工具

### 1. Bootstrap 脚本（`scripts/bootstrap.py`）

**功能**：自动生成所有章节的目录结构和模板文件

**使用**：
```bash
python scripts/bootstrap.py
```

**输出**：
- 为每章创建目录
- 生成 README.md（基于模板）
- 创建 code/ 和 images/ 子目录

### 2. 验证脚本（`scripts/validate.py`）

**功能**：检查项目一致性

**检查项**：
- 术语使用是否符合 GLOSSARY.md
- 交叉引用是否有效
- 代码文件是否存在
- Metadata 是否完整

**使用**：
```bash
python scripts/validate.py --chapter 01  # 检查单章
python scripts/validate.py --all         # 检查所有章节
```

### 3. 代码编译脚本（`scripts/compile_code.sh`）

**功能**：编译所有章节的代码示例

**使用**：
```bash
bash scripts/compile_code.sh
```

### 4. 电子书生成脚本（`scripts/generate_book.py`）

**功能**：将所有章节合并为完整电子书

**支持格式**：
- HTML（使用 mdBook 或 Sphinx）
- PDF（使用 Pandoc）
- EPUB（使用 Pandoc）

**使用**：
```bash
python scripts/generate_book.py --format pdf
```

---

## 🚀 快速开始（For Agents）

### 开始编写一个章节

1. **克隆项目**
```bash
git clone <repository-url>
cd gpu-programming-guide
```

2. **运行 Bootstrap**（如果还未运行）
```bash
python scripts/bootstrap.py
```

3. **选择你的章节**
```bash
cd chapters/XX-chapter-name/
```

4. **阅读章节 README**
```bash
cat README.md
```

5. **创建大纲**
```bash
# 编辑 outline.md
vim outline.md
```

6. **开始写作**
```bash
# 编辑 content.md
vim content.md
```

7. **添加代码示例**
```bash
cd code/
# 创建 .cu 文件
vim example.cu
# 测试编译
nvcc example.cu -o example
./example
```

8. **验证**
```bash
cd ../..
python scripts/validate.py --chapter XX
```

9. **提交**
```bash
git add chapters/XX-chapter-name/
git commit -m "Complete Chapter XX: Chapter Title"
git push origin chapter-XX
```

---

## 📊 章节依赖关系图

```mermaid
graph TD
    %% Part 1: 物理架构与基础
    C01[Ch01: GPU 物理结构] --> C02[Ch02: CUDA vs CuTe]
    C01 --> C03[Ch03: 线程与执行模型]
    C02 --> C03
    C01 --> C04[Ch04: 内存模型]
    C03 --> C04

    %% Part 2: Hopper/Blackwell 新特性
    C01 --> C05[Ch05: Hopper 架构]
    C03 --> C06[Ch06: Cluster + Dist SMEM]
    C05 --> C06
    C03 --> C07[Ch07: Warp Group]
    C06 --> C07
    C04 --> C08[Ch08: 异步执行]
    C06 --> C08

    %% Part 3: CuTe 完全指南
    C02 --> C09[Ch09: Coord & Shape]
    C09 --> C10[Ch10: Stride & Layout]
    C10 --> C11[Ch11: Tensor 抽象]
    C11 --> C12[Ch12: Partition & Tile]
    C12 --> C13[Ch13: Composition & Slice]
    C12 --> C14[Ch14: 类型推导规则]
    C13 --> C14
    C14 --> C15[Ch15: CuTe vs CUDA]

    %% Part 4: TMA 完全指南（重点）
    C04 --> C16[Ch16: TMA 硬件实现]
    C05 --> C16
    C16 --> C17[Ch17: TMA 概念模型]
    C17 --> C18[Ch18: TMA CUDA 编程]
    C14 --> C19[Ch19: TMA CuTe 编程]
    C18 --> C19
    C18 --> C20[Ch20: TMA 性能优化]
    C19 --> C20
    C20 --> C21[Ch21: TMA 高级用法]

    %% Part 5: CUTLASS 与实战
    C14 --> C22[Ch22: CUTLASS 架构]
    C21 --> C22
    C22 --> C23[Ch23: CUTLASS GEMM]
    C23 --> C24[Ch24: 综合优化实战]

    %% 样式
    classDef part1 fill:#e1f5ff,stroke:#01579b
    classDef part2 fill:#f3e5f5,stroke:#4a148c
    classDef part3 fill:#fff3e0,stroke:#e65100
    classDef part4 fill:#ffebee,stroke:#b71c1c
    classDef part5 fill:#e8f5e9,stroke:#1b5e20

    class C01,C02,C03,C04 part1
    class C05,C06,C07,C08 part2
    class C09,C10,C11,C12,C13,C14,C15 part3
    class C16,C17,C18,C19,C20,C21 part4
    class C22,C23,C24 part5
```

### 依赖关系说明

- **Part 1（蓝色）**：基础章节，建立物理和概念基础
- **Part 2（紫色）**：Hopper/Blackwell 新特性，依赖 Part 1
- **Part 3（橙色）**：CuTe 完全指南，主要依赖 Ch02，相对独立
- **Part 4（红色）**：TMA 完全指南，重点中的重点，依赖 Part 1/2/3
- **Part 5（绿色）**：CUTLASS 与实战，综合应用所有知识

---

## 📝 元数据格式（metadata.yaml）

每章的 `metadata.yaml` 应包含以下信息：

```yaml
chapter:
  number: 1
  title: "GPU 计算概述"
  title_en: "GPU Computing Overview"
  part: "Part 1: Foundation"

status:
  outline: "complete"        # not_started | in_progress | complete
  content: "in_progress"     # not_started | in_progress | complete
  code: "not_started"        # not_started | in_progress | complete
  review: "not_started"      # not_started | in_progress | complete

dependencies:
  required: []               # 必须先完成的章节
  recommended: []            # 推荐先阅读的章节

metrics:
  word_count: 3500
  code_examples: 2
  images: 5
  estimated_reading_time: "25 minutes"

author:
  agent_id: "agent-001"
  last_updated: "2025-01-15"

quality_checks:
  terminology_check: true
  code_compilation: true
  cross_reference_check: true
  grammar_check: true
```

---

## 🎯 里程碑和时间线

### Phase 1: 基础设施（Week 1-2）
- [x] 创建主 README
- [ ] 创建 GLOSSARY.md
- [ ] 创建 STYLE_GUIDE.md
- [ ] 开发 bootstrap 脚本
- [ ] 开发验证脚本

### Phase 2: Part 1 - Foundation（Week 3-4）
- [ ] Chapter 01: GPU 计算概述
- [ ] Chapter 02: CUDA 编程快速入门
- [ ] Chapter 03: GPU 硬件架构基础

### Phase 3: Part 2 - Core Concepts（Week 5-7）
- [ ] Chapter 04-07（并行编写）

### Phase 4: Part 3 - Architecture Evolution（Week 8-9）
- [ ] Chapter 08-10（并行编写）

### Phase 5: Part 4 - Advanced Features（Week 10-13）
- [ ] Chapter 11-16（并行编写）

### Phase 6: Part 5 - Modern Programming（Week 14-17）
- [ ] Chapter 17-21（并行编写）

### Phase 7: Part 6 - Optimization（Week 18-20）
- [ ] Chapter 22-24（并行编写）

### Phase 8: 整合与审查（Week 21-22）
- [ ] 交叉引用检查
- [ ] 术语一致性审查
- [ ] 代码全面测试
- [ ] 生成最终版本

---

## 🤝 协作规范

### Git 工作流

1. **分支策略**
   - `main`：稳定版本
   - `develop`：开发分支
   - `chapter-XX`：每章一个分支

2. **提交规范**
   - 格式：`[ChXX] 简短描述`
   - 示例：`[Ch01] Add GPU architecture overview section`

3. **Pull Request**
   - 标题：`Chapter XX: 章节标题`
   - 描述：包含完成的内容、自检清单
   - 审查：至少一人审查后合并

### 沟通机制

1. **问题追踪**
   - 使用 GitHub Issues
   - 标签：`chapter-XX`, `bug`, `enhancement`, `question`

2. **讨论**
   - 使用 GitHub Discussions
   - 分类：术语讨论、技术问题、改进建议

---

## 📖 推荐阅读顺序（For Readers）

### 快速入门路径（2-3 周）
1. Chapter 01-03：基础概念
2. Chapter 04-05：线程和内存
3. Chapter 09：Hopper 架构
4. Chapter 17-18：CuTe 入门

### 完整学习路径（2-3 个月）
- 按章节顺序阅读
- 完成所有代码示例
- 做笔记和总结

### 专题学习路径

**路径 A：架构专家**
- Ch03, Ch08-10, Ch14, Ch23

**路径 B：CUDA 程序员**
- Ch02, Ch04-07, Ch22-24

**路径 C：CuTe/CUTLASS 开发者**
- Ch05, Ch15, Ch17-21

---

## 📎 附录（Appendix）

### Appendix A: TMA 内容整合

**位置**：`appendix/tma-integration/`

**内容概述**：
基于 Colfax Research TMA 教程和 GitHub 代码仓库的完整内容整合，包括：
- TMA 抽象层次模型的深度分析
- CUDA API vs CuTe 的详细对比
- TMA 代码示例的深度解析
- 三个完整的实战案例（基础拷贝、Scale、Multicast）
- 系统化的性能调优指南
- GEMM 完整案例研究

**内容统计**：
- 总字数：35,000+
- 代码示例：58+
- 性能数据：20+ 组
- 完成时间：2025-10-12

**快速导航**：
- [附录总览](appendix/tma-integration/README.md)
- [完整索引](appendix/tma-integration/INDEX.md)
- [快速入门](appendix/tma-integration/QUICK_START.md)

**Section 列表**：
1. [TMA 抽象层次模型](appendix/tma-integration/01-abstraction-layers.md) (4,200字)
2. [CUDA API vs CuTe 对比](appendix/tma-integration/02-api-comparison.md) (3,800字)
3. [TMA 代码示例深度分析](appendix/tma-integration/03-code-analysis.md) (3,500字)
4. [TMA 实战案例](appendix/tma-integration/04-practical-examples.md) (4,500字)
5. [性能调优完全指南](appendix/tma-integration/05-performance-tuning.md) (4,500字)
6. [GEMM 完整案例研究](appendix/tma-integration/06-gemm-case-study.md) (4,800字)

**与主章节的关系**：
- 对 Chapter 16-21 的深度扩展和补充
- 提供更详细的代码分析和实战案例
- 包含系统化的性能优化方法
- 可作为独立的参考资料使用

---

## 📞 联系与支持

- **项目主页**：[GitHub Repository URL]
- **问题反馈**：[GitHub Issues URL]
- **讨论区**：[GitHub Discussions URL]

---

## 📄 许可证

本项目采用 [MIT License / CC BY-NC-SA 4.0]（待定）

---

## 🙏 致谢

感谢 NVIDIA 提供的优秀文档和工具，感谢所有为 GPU 编程社区做出贡献的开发者。

---

**最后更新**：2025-01-15
**版本**：v1.0.0

