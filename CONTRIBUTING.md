# 贡献指南

欢迎为《GPU 高性能编程深度指南》做出贡献！本文档提供了项目的开发指南、章节规划和写作规范。

---

## 📋 目录

- [开发环境设置](#开发环境设置)
- [章节规划](#章节规划)
- [写作规范](#写作规范)
- [提交流程](#提交流程)
- [代码示例规范](#代码示例规范)

---

## 开发环境设置

### 必需工具

1. **mdBook** - 用于构建 HTML 版本和本地预览
2. **Pandoc** - 用于生成 PDF 和 EPUB
3. **LaTeX** - 用于 PDF 生成（可选）

详细安装说明请参考 [INSTALL.md](INSTALL.md)。

### 快速开始

```bash
# 克隆仓库
git clone https://github.com/codes1gn/computing-with-gpu.git
cd computing-with-gpu

# 本地预览（支持热重载）
make serve

# 构建 HTML
make build

# 生成 PDF
make pdf

# 生成 EPUB
make epub
```

---

## 章节规划

### Part 1: 物理架构与基础（4 章）

#### Chapter 01: GPU 物理架构深度解析
- **主题**：GPU 物理结构、SM 架构、Memory Hierarchy
- **学习目标**：建立完整的 GPU 物理架构认知
- **预计字数**：8000-10000
- **重点**：物理结构与抽象概念的映射

#### Chapter 02: CUDA vs CuTe 编程模型对比
- **主题**：CUDA 和 CuTe 的编程范式对比
- **学习目标**：理解两种编程范式的差异和优势
- **预计字数**：7000-9000
- **重点**：相同功能的两种实现对比

#### Chapter 03: 线程与执行模型
- **主题**：Thread、Warp、Block、Grid、SIMT 执行模型
- **学习目标**：深入理解 GPU 的线程组织和执行模型
- **预计字数**：8000-10000
- **重点**：Warp 调度、Occupancy、性能优化

#### Chapter 04: 内存模型与访问模式
- **主题**：Memory Hierarchy、Coalescing、Bank Conflict
- **学习目标**：掌握 GPU 内存系统和优化技巧
- **预计字数**：9000-11000
- **重点**：内存访问优化、Nsight Compute 分析

---

### Part 2: Hopper/Blackwell 新特性（4 章）

#### Chapter 05: Hopper 架构深度解析
- **主题**：Hopper 架构特性、硬件创新、性能提升
- **学习目标**：全面理解 Hopper 架构
- **预计字数**：9000-11000
- **重点**：Hopper 的硬件创新和编程模型变化

#### Chapter 06: Thread Block Cluster 与分布式共享内存
- **主题**：Cluster 概念、Distributed Shared Memory、Cluster 编程
- **学习目标**：掌握 Hopper 的 Cluster 特性
- **预计字数**：8000-10000
- **重点**：Cluster 的编程模型和性能优化

#### Chapter 07: Warp Group 编程
- **主题**：Warp Group 概念、协同执行、编程模式
- **学习目标**：掌握 Warp Group 编程
- **预计字数**：7000-9000
- **重点**：Warp Group 的使用场景和优化

#### Chapter 08: 异步执行与 Barrier
- **主题**：Async Barrier、Memcpy Async、Pipeline 编程
- **学习目标**：掌握 Hopper 的异步编程模型
- **预计字数**：8000-10000
- **重点**：异步编程的性能优化

---

### Part 3: CuTe 完全指南（7 章）

#### Chapter 09: CuTe Basics - Coord 与 Shape
- **主题**：Coord 概念、Shape 定义、基本操作
- **学习目标**：理解 CuTe 的基础抽象
- **预计字数**：7000-9000
- **重点**：Coord 和 Shape 的类型系统

#### Chapter 10: CuTe Stride 与 Layout 系统
- **主题**：Stride 语义、Layout 构造、Layout 代数
- **学习目标**：掌握 CuTe 的 Layout 系统
- **预计字数**：9000-11000
- **重点**：Layout 的数学模型和物理映射

#### Chapter 11: CuTe Tensor 抽象
- **主题**：Tensor 定义、Tensor 操作、Tensor 视图
- **学习目标**：理解 CuTe 的 Tensor 抽象
- **预计字数**：8000-10000
- **重点**：Tensor = Pointer + Layout

#### Chapter 12: CuTe Operations - Partition 与 Tile
- **主题**：Partition 语义、Tile 操作、线程数据映射
- **学习目标**：掌握 CuTe 的核心操作
- **预计字数**：9000-11000
- **重点**：Partition 的类型推导规则（工具书级别）

#### Chapter 13: CuTe Operations - Composition 与 Slice
- **主题**：Layout Composition、Slice 操作、高级组合
- **学习目标**：掌握 CuTe 的高级操作
- **预计字数**：8000-10000
- **重点**：Composition 的类型推导规则（工具书级别）

#### Chapter 14: CuTe 类型推导规则完全指南
- **主题**：所有 CuTe Operations 的类型推导规则
- **学习目标**：工具书级别的类型推导参考
- **预计字数**：10000-12000
- **重点**：operand → result 的完整推导规则表

#### Chapter 15: CuTe vs CUDA 编程模式对比
- **主题**：相同功能的 CUDA 和 CuTe 实现对比
- **学习目标**：理解两种范式的优劣和选择
- **预计字数**：8000-10000
- **重点**：实际案例对比分析

---

### Part 4: TMA 完全指南（6 章）

#### Chapter 16: TMA 硬件实现与物理行为
- **主题**：TMA 硬件单元、物理数据路径、与传统方式对比
- **学习目标**：深入理解 TMA 的物理实现
- **预计字数**：9000-11000
- **重点**：TMA 的硬件架构和物理行为

#### Chapter 17: TMA 概念模型与抽象
- **主题**：Tensor Map、多维数据传输、Swizzle 模式
- **学习目标**：理解 TMA 的抽象模型
- **预计字数**：8000-10000
- **重点**：TMA 的概念模型和设计思想

#### Chapter 18: TMA CUDA 编程详解
- **主题**：TMA CUDA API、Tensor Map 创建、TMA Load/Store
- **学习目标**：掌握 TMA 的 CUDA 编程
- **预计字数**：10000-12000
- **重点**：TMA CUDA 编程的完整实践

#### Chapter 19: TMA CuTe 编程详解
- **主题**：TMA 的 CuTe 集成、CuTe TMA Tensor、高级用法
- **学习目标**：掌握 TMA 的 CuTe 编程
- **预计字数**：10000-12000
- **重点**：TMA CuTe 编程的完整实践

#### Chapter 20: TMA 性能优化最佳实践
- **主题**：TMA 性能调优、常见陷阱、优化技巧
- **学习目标**：掌握 TMA 的性能优化
- **预计字数**：9000-11000
- **重点**：TMA 性能优化的系统方法

#### Chapter 21: TMA 高级用法与实战案例
- **主题**：TMA 在 GEMM 中的应用、复杂数据模式、实战案例
- **学习目标**：综合应用 TMA 解决实际问题
- **预计字数**：10000-12000
- **重点**：TMA 的高级技巧和完整案例

---

### Part 5: CUTLASS 与综合实战（3 章）

#### Chapter 22: CUTLASS 架构与 CuTe 集成
- **主题**：CUTLASS 3.x 架构、CuTe 在 CUTLASS 中的应用
- **学习目标**：理解 CUTLASS 的设计和 CuTe 集成
- **预计字数**：8000-10000
- **重点**：CUTLASS 如何使用 CuTe 和 TMA

#### Chapter 23: CUTLASS GEMM 深入实现
- **主题**：CUTLASS GEMM 的完整实现、Mainloop、Epilogue
- **学习目标**：掌握 CUTLASS GEMM 的实现细节
- **预计字数**：11000-13000
- **重点**：从零理解 CUTLASS GEMM

#### Chapter 24: 综合性能优化与调优实战
- **主题**：完整的性能优化流程、实战案例、调优技巧
- **学习目标**：综合应用所学知识进行性能优化
- **预计字数**：10000-12000
- **重点**：系统的性能优化方法论

---

## 写作规范

### 示例优先原则

- **每个概念必须配备具体示例**：禁止纯理论讨论
- **示例先行**：先展示代码，再解释原理
- **多层次示例**：入门示例 → 教学示例 → 实战示例 → 性能示例
- **示例密度**：平均每 500-800 字包含一个代码示例或图表

### 图表丰富原则

- **每章至少 5-8 个图表**：架构图、流程图、内存布局图、性能图表
- **视觉化优先**：复杂概念必须配备图表说明
- **图表密度**：每 1000-1500 字必须包含一个图表

### 术语使用规范

- **首次使用**：中文术语（English Term）
- **后续使用**：中文术语或英文缩写
- **参考**：[GLOSSARY.md](GLOSSARY.md) 中的标准术语

### 代码示例规范

```cpp
// 1. 包含必要的头文件
#include <cuda_runtime.h>
#include <cute/tensor.hpp>

// 2. 使用清晰的注释
// 功能：矩阵转置 kernel
__global__ void transpose_kernel(float* out, const float* in, int M, int N) {
    // 3. 变量命名清晰
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 4. 边界检查
    if (row < M && col < N) {
        out[col * M + row] = in[row * N + col];
    }
}
```

---

## 提交流程

### 1. Fork 和 Clone

```bash
# Fork 仓库到你的账号
# 然后 clone
git clone https://github.com/YOUR_USERNAME/computing-with-gpu.git
cd computing-with-gpu
```

### 2. 创建特性分支

```bash
git checkout -b feature/chapter-XX-improvement
```

### 3. 进行修改

- 遵循写作规范
- 确保代码示例可以编译运行
- 使用 `make serve` 本地预览

### 4. 提交更改

```bash
git add .
git commit -m "feat: improve Chapter XX with more examples"
```

### 5. 推送并创建 PR

```bash
git push origin feature/chapter-XX-improvement
```

然后在 GitHub 上创建 Pull Request。

---

## 许可证

本项目采用 MIT 许可证。贡献代码即表示同意将代码以 MIT 许可证发布。

---

**维护者**：项目团队  
**最后更新**：2025-01-15

