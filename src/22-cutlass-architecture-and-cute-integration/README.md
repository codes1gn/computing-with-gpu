# Chapter 22: CUTLASS 架构与 CuTe 集成

> **Agent 工作指南**：本文档为 remote agent 提供编写本章的详细指导。
>
> **⚠️ 重要提示**：本章是 Part 5 的第一章，必须以**代码实现为核心**。每个概念都要通过完整的代码示例讲解，包括详细的代码走查和性能分析。

---

## 📋 章节信息

- **章节编号**：22
- **章节标题**：CUTLASS 架构与 CuTe 集成
- **英文标题**：CUTLASS Architecture and CuTe Integration
- **所属部分**：Part 5: CUTLASS and Comprehensive Practice
- **预计字数**：12000-15000（包含大量代码注释和解释）
- **难度级别**：⭐⭐⭐⭐⭐（代码密集型）

---

## 🎯 学习目标

完成本章学习后，读者应该能够：

1. **实现**：从零开始编写一个完整的 CUTLASS GEMM kernel
2. **理解**：CUTLASS 的分层架构和每一层的代码实现
3. **掌握**：CuTe 在 CUTLASS 中的集成方式和实际使用
4. **调试**：使用 Nsight Compute 分析和调试 CUTLASS kernel
5. **定制**：修改 CUTLASS 模板以适应特定需求
6. **优化**：通过代码级优化提升 CUTLASS kernel 性能

---

## 📚 前置知识

### 必需知识

读者需要已经了解：

- [x] **CuTe 编程模型（Chapter 09-15）**：必须熟练掌握 Coord、Shape、Layout、Tensor 等核心概念
- [x] **Hopper 架构（Chapter 05-08）**：Thread Block Cluster、Warp Group、TMA、Asynchronous Barrier
- [x] **TMA 编程（Chapter 16-21）**：TMA CUDA 和 CuTe API 的使用
- [x] **C++ 模板元编程**：模板特化、SFINAE、constexpr、类型推导
- [x] **矩阵乘法算法**：分块矩阵乘法、Tiling、流水线优化

### 推荐知识

建议读者了解（但非必需）：

- [ ] C++17/20 高级特性（concepts、fold expressions）
- [ ] 软件架构设计模式（策略模式、模板方法模式）
- [ ] BLAS 库的使用经验（cuBLAS、MKL）
- [ ] 编译器优化原理

---

## 🔗 依赖关系

### 依赖的章节

本章依赖以下章节的内容：

- **Chapter 09-15: CuTe 编程模型**（必须完全掌握，CUTLASS 3.x 完全基于 CuTe）
- **Chapter 16-21: TMA 完全指南**（CUTLASS 大量使用 TMA）
- **Chapter 05-08: Hopper 架构新特性**（理解硬件基础）
- **Chapter 03-04: 线程和内存模型**（理解性能优化基础）

### 被依赖的章节

以下章节依赖本章的内容：

- **Chapter 23: CUTLASS GEMM 深入实现**（本章是 Ch23 的基础）
- **Chapter 24: 综合性能优化与调优**（本章提供优化的代码基础）

---

## 📖 内容大纲

### 本章概述（300-400 字）

本章是 CUTLASS 学习的起点，采用**代码优先**的教学方式。我们将从一个最简单的 CUTLASS GEMM kernel 开始，逐步深入到 CUTLASS 的分层架构、CuTe 集成、以及实际代码实现。

CUTLASS（CUDA Templates for Linear Algebra Subroutines）是 NVIDIA 开发的高性能线性代数库，CUTLASS 3.x 完全基于 CuTe 重写，提供了模块化、可定制、高性能的 GEMM 实现。本章将通过**大量完整的代码示例**，展示如何使用 CUTLASS 和 CuTe 实现高性能 GEMM kernel。

每个概念都配有**完整的可运行代码**、**详细的代码走查**、**性能分析数据**。读者将通过实际编写、编译、运行、调试 CUTLASS 代码，深入理解 CUTLASS 的架构设计和实现细节。本章的目标是让读者能够**独立编写和定制 CUTLASS kernel**。

### 详细大纲

#### 1. CUTLASS 快速入门：从第一个 Kernel 开始（2000-2500 字 + 400 行代码）
- **1.1 CUTLASS 的设计理念**
  - 为什么需要 CUTLASS：cuBLAS 的局限性
  - CUTLASS 的核心优势：可定制、高性能、模块化
  - CUTLASS 2.x vs 3.x：CuTe 的引入

- **1.2 第一个 CUTLASS GEMM Kernel（完整代码示例）**
  - **代码示例 1**：最简单的 CUTLASS GEMM（200-250 行）
  - 代码走查：逐行解释每个组件
  - 编译和运行：CMake 配置、编译选项
  - 性能对比：CUTLASS vs cuBLAS vs 手写 CUDA

- **1.3 CUTLASS 代码结构解析**
  - 头文件组织：`cutlass/gemm/`, `cute/`
  - 命名空间：`cutlass::`, `cute::`
  - 核心类型：`Gemm`, `GemmKernel`, `TileScheduler`

#### 2. CUTLASS 分层架构深入解析（2500-3000 字 + 600 行代码）
- **2.1 CUTLASS 的五层架构**
  - Device Layer：用户接口层
  - Kernel Layer：Kernel 启动层
  - Collective Layer：集体操作层（Mainloop、Epilogue）
  - Tile Layer：Tile 级别操作
  - Atom Layer：原子操作（WGMMA、TMA）

- **2.2 Device Layer 代码实现**
  - **代码示例 2**：Device Layer 的完整实现（250-300 行）
  - `cutlass::gemm::device::Gemm` 类的解析
  - 参数配置：`GemmConfiguration`
  - 代码走查：初始化、参数检查、Kernel 启动

- **2.3 Kernel Layer 代码实现**
  - **代码示例 3**：Kernel Layer 的完整实现（300-350 行）
  - `cutlass::gemm::kernel::GemmUniversal` 类的解析
  - Thread Block 的组织：Cluster、CTA
  - 代码走查：Kernel 入口、线程分配、Mainloop 调用

- **2.4 Collective Layer 代码实现**
  - **代码示例 4**：Mainloop Collective 的实现（350-400 行）
  - `cutlass::gemm::collective::CollectiveMma` 类的解析
  - TMA 数据加载、WGMMA 计算、流水线控制
  - 代码走查：Producer-Consumer 模式、Barrier 同步

#### 3. CuTe 在 CUTLASS 中的集成（2500-3000 字 + 700 行代码）
- **3.1 CuTe Layout 在 CUTLASS 中的应用**
  - **代码示例 5**：使用 CuTe Layout 描述 GEMM 数据布局（200-250 行）
  - Tensor Layout：`Layout<Shape, Stride>`
  - Tiled Layout：`TiledMMA`, `TiledCopy`
  - 代码走查：Layout 的创建、变换、分区

- **3.2 CuTe Tensor 在 CUTLASS 中的应用**
  - **代码示例 6**：使用 CuTe Tensor 实现 Tile 操作（250-300 行）
  - Tensor 的创建：`make_tensor()`
  - Tensor 的分区：`local_partition()`, `zipped_divide()`
  - 代码走查：Tensor 的索引、拷贝、累加

- **3.3 CuTe Copy 和 MMA Atoms**
  - **代码示例 7**：TMA Copy Atom 和 WGMMA MMA Atom（300-350 行）
  - `Copy_Atom<TMA>` 的使用
  - `MMA_Atom<WGMMA>` 的使用
  - 代码走查：Atom 的配置、调用、同步

- **3.4 完整的 CuTe-based GEMM Kernel**
  - **代码示例 8**：从零开始用 CuTe 实现 GEMM（400-450 行）
  - 不使用 CUTLASS 模板，纯 CuTe 实现
  - 代码走查：完整的实现流程
  - 性能对比：CuTe GEMM vs CUTLASS GEMM

#### 4. CUTLASS 模板系统与定制化（2000-2500 字 + 500 行代码）
- **4.1 CUTLASS 模板参数详解**
  - Tile Shape：`TileShape<M, N, K>`
  - Cluster Shape：`ClusterShape<M, N, K>`
  - Kernel Schedule：`KernelSchedule`
  - Epilogue：`EpilogueFunctor`

- **4.2 定制 CUTLASS Kernel**
  - **代码示例 9**：定制 Tile Shape 和 Cluster Shape（200-250 行）
  - 如何选择最优的 Tile 配置
  - 代码走查：不同配置的性能对比

- **4.3 定制 Epilogue**
  - **代码示例 10**：实现自定义 Epilogue（Bias、ReLU、GELU）（250-300 行）
  - Epilogue Functor 的实现
  - 代码走查：Epilogue 的数据流

- **4.4 Step-by-Step 定制指南**
  - 从 CUTLASS 示例开始
  - 修改模板参数
  - 添加自定义逻辑
  - 调试和验证

#### 5. CUTLASS 代码阅读指南（1500-2000 字）
- **5.1 如何阅读 CUTLASS 源码**
  - 从 Device Layer 开始，逐层深入
  - 关键文件和类的位置
  - 使用 IDE 的代码导航功能

- **5.2 CUTLASS 代码的常见模式**
  - CRTP（Curiously Recurring Template Pattern）
  - Policy-based Design
  - Traits 和 Type Inference

- **5.3 调试 CUTLASS 代码**
  - 使用 `printf` 调试
  - 使用 `cuda-gdb` 调试
  - 使用 Nsight Compute 分析

#### 6. 性能分析与调优实战（1500-2000 字 + 300 行代码）
- **6.1 使用 Nsight Compute 分析 CUTLASS Kernel**
  - **代码示例 11**：Profiling 脚本和分析流程（100-150 行）
  - 关键指标：Occupancy、Memory Throughput、Compute Throughput
  - 代码走查：如何定位性能瓶颈

- **6.2 常见性能问题与解决方案**
  - Bank Conflict：如何通过 Padding 解决
  - Register Spilling：如何减少寄存器使用
  - Occupancy 不足：如何调整 Tile Shape

- **6.3 性能调优案例**
  - **代码示例 12**：优化前后的代码对比（200-250 行）
  - 逐步优化：从 50% 到 95% 峰值性能
  - 代码走查：每一步优化的效果

#### 7. 完整代码示例与练习（1000-1500 字 + 800 行代码）
- **7.1 Production-Ready CUTLASS GEMM**
  - **代码示例 13**：完整的、可用于生产的 GEMM 实现（400-500 行）
  - 包含错误检查、性能测量、多种数据类型支持
  - 代码走查：生产级代码的最佳实践

- **7.2 Hands-On 练习**
  - **练习 1**：修改 Tile Shape，观察性能变化（提供 starter code）
  - **练习 2**：实现自定义 Epilogue（提供 starter code）
  - **练习 3**：使用 TMA 和 WGMMA 优化 GEMM（提供 starter code）
  - 每个练习提供完整的解决方案代码（200-300 行/练习）

#### 8. 常见陷阱与调试技巧（1000-1500 字）
- **8.1 编译错误的常见原因**
  - 模板参数不匹配
  - CuTe Layout 类型错误
  - CUDA 版本不兼容

- **8.2 运行时错误的调试**
  - 数值错误：如何验证正确性
  - 性能异常：如何定位问题
  - 内存错误：如何使用 cuda-memcheck

- **8.3 调试技巧总结**
  - 使用简化的测试用例
  - 逐步添加复杂性
  - 对比 cuBLAS 的结果

---

## 📚 参考资料

### 主要参考

1. **CUTLASS GitHub Repository**
   - URL: https://github.com/NVIDIA/cutlass
   - 重点文件：
     - `examples/cute/tutorial/` - CuTe 教程代码
     - `examples/gemm/` - GEMM 示例代码
     - `include/cutlass/gemm/` - GEMM 核心实现
     - `include/cute/` - CuTe 核心库
   - 用途：**必读**，所有代码示例都基于 CUTLASS 3.x

2. **CUTLASS Documentation**
   - URL: https://github.com/NVIDIA/cutlass/blob/main/media/docs/
   - 重点文档：
     - `cute/00_quickstart.md` - CuTe 快速入门
     - `cute/01_layout.md` - Layout 详解
     - `cute/0x_gemm_tutorial.md` - GEMM 教程
   - 用途：理解 CUTLASS 架构和 CuTe 集成

3. **CUTLASS 3.0 Release Blog**
   - URL: https://developer.nvidia.com/blog/cutlass-3-0-faster-custom-kernels/
   - 用途：了解 CUTLASS 3.x 的新特性和 CuTe 集成

4. **GTC 2023: CUTLASS 3.0 Tutorial**
   - URL: https://www.nvidia.com/en-us/on-demand/session/gtcspring23-s51393/
   - 用途：官方教程视频，包含代码演示

5. **Hopper Tuning Guide**
   - URL: https://docs.nvidia.com/cuda/hopper-tuning-guide/
   - 用途：理解 Hopper 硬件特性，优化 CUTLASS kernel

### 次要参考

6. **CUDA C++ Programming Guide**
   - URL: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
   - 重点章节：Cooperative Groups, Asynchronous Barrier, WMMA
   - 用途：理解 CUTLASS 使用的 CUDA 特性

7. **Nsight Compute Documentation**
   - URL: https://docs.nvidia.com/nsight-compute/
   - 用途：学习如何分析 CUTLASS kernel 性能

---

## 💻 代码要求

### 代码示例数量（大幅增加）
- **最少 13 个完整的代码示例**（vs 4 in other chapters）
- **最少 15 个代码片段**（vs 6 in other chapters）
- **每个示例 200-500 行**（vs 100-200 in other chapters）
- **总代码量：约 4000-5000 行**

### 完整代码示例列表

#### 核心示例（必须包含）

1. **示例 1：最简单的 CUTLASS GEMM**
   - 文件：`code/01_cutlass_gemm_minimal.cu`
   - 功能：最简单的 CUTLASS GEMM，展示基本结构
   - 行数：约 200-250 行
   - 包含：完整的 main 函数、错误检查、性能测量
   - **代码走查**：300-400 字，逐行解释关键部分

2. **示例 2：Device Layer 完整实现**
   - 文件：`code/02_device_layer.cu`
   - 功能：展示 Device Layer 的完整实现和使用
   - 行数：约 250-300 行
   - 包含：参数配置、Kernel 启动、结果验证
   - **代码走查**：400-500 字，解释 Device Layer 的设计

3. **示例 3：Kernel Layer 完整实现**
   - 文件：`code/03_kernel_layer.cu`
   - 功能：展示 Kernel Layer 的完整实现
   - 行数：约 300-350 行
   - 包含：Thread Block 组织、Mainloop 调用
   - **代码走查**：400-500 字，解释 Kernel 入口逻辑

4. **示例 4：Mainloop Collective 实现**
   - 文件：`code/04_mainloop_collective.cu`
   - 功能：展示 Mainloop Collective 的完整实现
   - 行数：约 350-400 行
   - 包含：TMA 加载、WGMMA 计算、流水线控制
   - **代码走查**：500-600 字，解释 Producer-Consumer 模式

5. **示例 5：CuTe Layout 在 CUTLASS 中的应用**
   - 文件：`code/05_cute_layout_gemm.cu`
   - 功能：使用 CuTe Layout 描述 GEMM 数据布局
   - 行数：约 200-250 行
   - 包含：Layout 创建、变换、分区
   - **代码走查**：300-400 字，解释 Layout 的使用

6. **示例 6：CuTe Tensor 操作**
   - 文件：`code/06_cute_tensor_ops.cu`
   - 功能：使用 CuTe Tensor 实现 Tile 操作
   - 行数：约 250-300 行
   - 包含：Tensor 创建、分区、索引、拷贝
   - **代码走查**：300-400 字，解释 Tensor 操作

7. **示例 7：TMA Copy Atom 和 WGMMA MMA Atom**
   - 文件：`code/07_tma_wgmma_atoms.cu`
   - 功能：展示 Copy Atom 和 MMA Atom 的使用
   - 行数：约 300-350 行
   - 包含：Atom 配置、调用、同步
   - **代码走查**：400-500 字，解释 Atom 的工作原理

8. **示例 8：纯 CuTe GEMM 实现**
   - 文件：`code/08_pure_cute_gemm.cu`
   - 功能：不使用 CUTLASS 模板，纯 CuTe 实现 GEMM
   - 行数：约 400-450 行
   - 包含：完整的 GEMM 实现，从头到尾
   - **代码走查**：600-700 字，完整的实现流程
   - **性能分析**：与 CUTLASS 和 cuBLAS 对比

#### 定制化示例

9. **示例 9：定制 Tile Shape 和 Cluster Shape**
   - 文件：`code/09_custom_tile_shape.cu`
   - 功能：展示如何定制 Tile 配置
   - 行数：约 200-250 行
   - 包含：多种 Tile 配置的性能对比
   - **代码走查**：300-400 字，解释配置选择
   - **性能分析**：不同配置的 Occupancy 和吞吐量

10. **示例 10：自定义 Epilogue（Bias + ReLU + GELU）**
    - 文件：`code/10_custom_epilogue.cu`
    - 功能：实现自定义 Epilogue Functor
    - 行数：约 250-300 行
    - 包含：Bias、ReLU、GELU 的实现
    - **代码走查**：400-500 字，解释 Epilogue 数据流
    - **性能分析**：Epilogue 的开销

#### 性能分析示例

11. **示例 11：Nsight Compute Profiling 脚本**
    - 文件：`code/11_profile_cutlass.sh` + `code/11_profile_analysis.py`
    - 功能：完整的 Profiling 流程和分析脚本
    - 行数：约 150-200 行（脚本 + Python）
    - 包含：Profiling 命令、结果解析、可视化
    - **代码走查**：300-400 字，解释 Profiling 流程

12. **示例 12：性能优化前后对比**
    - 文件：`code/12_optimization_comparison.cu`
    - 功能：展示优化前后的代码和性能
    - 行数：约 300-350 行（包含优化前后两个版本）
    - 包含：逐步优化的代码
    - **代码走查**：500-600 字，解释每一步优化
    - **性能分析**：从 50% 到 95% 峰值性能的优化过程

#### Production-Ready 示例

13. **示例 13：Production-Ready CUTLASS GEMM**
    - 文件：`code/13_production_gemm.cu` + `code/13_production_gemm.h`
    - 功能：完整的、可用于生产的 GEMM 实现
    - 行数：约 500-600 行
    - 包含：
      - 多种数据类型支持（FP16、BF16、FP8、INT8）
      - 完整的错误检查和异常处理
      - 性能测量和日志
      - 单元测试
    - **代码走查**：700-800 字，生产级代码的最佳实践
    - **性能分析**：与 cuBLAS 的详细对比

### Hands-On 练习（提供 Starter Code 和 Solution）

14. **练习 1：修改 Tile Shape**
    - Starter Code：`code/exercises/ex1_tile_shape_starter.cu`（100 行）
    - Solution：`code/exercises/ex1_tile_shape_solution.cu`（200 行）
    - 任务：尝试不同的 Tile Shape，观察性能变化

15. **练习 2：实现自定义 Epilogue**
    - Starter Code：`code/exercises/ex2_epilogue_starter.cu`（150 行）
    - Solution：`code/exercises/ex2_epilogue_solution.cu`（250 行）
    - 任务：实现 Bias + LayerNorm Epilogue

16. **练习 3：使用 TMA 和 WGMMA 优化**
    - Starter Code：`code/exercises/ex3_tma_wgmma_starter.cu`（200 行）
    - Solution：`code/exercises/ex3_tma_wgmma_solution.cu`（350 行）
    - 任务：将普通 GEMM 改为使用 TMA 和 WGMMA

### 代码片段（嵌入正文）

除了完整示例，正文中还需要包含 **15+ 个代码片段**（20-50 行），用于解释特定概念：

- CUTLASS 模板参数的配置（5 个片段）
- CuTe Layout 的创建和变换（3 个片段）
- CuTe Tensor 的操作（3 个片段）
- Barrier 同步的使用（2 个片段）
- 错误检查和调试技巧（2 个片段）

### 代码规范（严格执行）

- **遵循 Google C++ Style Guide**
- **所有代码必须在 Hopper GPU 上测试通过**
- **每个示例必须包含**：
  - 完整的 `main()` 函数
  - CUDA 错误检查宏
  - 性能测量代码（使用 CUDA Events）
  - 结果验证代码（与 cuBLAS 对比）
  - 详细的注释（英文，解释关键逻辑）
- **每个示例必须配有**：
  - **代码走查**（300-800 字）：逐行或逐块解释代码
  - **性能分析**（200-400 字）：实际的性能数据和分析
  - **编译和运行说明**：CMake 配置、编译命令、运行命令
- **代码必须可以直接复制粘贴运行**
- **提供完整的 CMakeLists.txt**

---

## 📊 图表要求

### 必需图表（增加数量和细节）

#### 架构图

1. **图 22.1：CUTLASS 五层架构**
   - 类型：分层架构图
   - 内容：Device → Kernel → Collective → Tile → Atom 的层次结构
   - 标注：每层的职责、输入输出、关键类型
   - 配合代码：标注每层对应的代码示例编号

2. **图 22.2：CUTLASS GEMM Kernel 的执行流程**
   - 类型：流程图
   - 内容：从 Kernel 启动到计算完成的完整流程
   - 标注：Thread Block 分配、TMA 加载、WGMMA 计算、Epilogue
   - 配合代码：标注流程中的关键代码位置

3. **图 22.3：CuTe 在 CUTLASS 中的集成**
   - 类型：组件关系图
   - 内容：CuTe Layout、Tensor、Copy、MMA 在 CUTLASS 中的使用
   - 标注：每个 CuTe 组件对应的 CUTLASS 层
   - 配合代码：标注使用 CuTe 的代码示例

#### 数据流图

4. **图 22.4：Mainloop 的数据流**
   - 类型：数据流图
   - 内容：Global Memory → TMA → Shared Memory → WGMMA → Register File
   - 标注：数据大小、传输方式、同步点
   - 配合代码：标注数据流对应的代码

5. **图 22.5：Producer-Consumer 流水线**
   - 类型：时序图
   - 内容：Producer Warp 和 Consumer Warp 的协同
   - 标注：TMA 传输、Barrier 同步、WGMMA 计算的时序
   - 配合代码：标注流水线代码的关键部分

#### 代码结构图

6. **图 22.6：CUTLASS 代码文件组织**
   - 类型：目录树图
   - 内容：CUTLASS 源码的文件组织结构
   - 标注：关键文件和目录的作用
   - 配合代码：标注代码示例使用的头文件

7. **图 22.7：CUTLASS 模板参数依赖关系**
   - 类型：依赖图
   - 内容：各个模板参数之间的依赖关系
   - 标注：必需参数、可选参数、默认值
   - 配合代码：标注模板参数的配置代码

#### 性能对比表

8. **表 22.1：CUTLASS vs cuBLAS 性能对比**
   - 类型：性能对比表
   - 内容：不同矩阵大小下的性能数据（TFLOPS、延迟）
   - 数据：实际测试结果（Hopper H100）
   - 配合代码：标注测试代码示例

9. **表 22.2：不同 Tile Shape 的性能对比**
   - 类型：性能对比表
   - 内容：不同 Tile 配置的 Occupancy、吞吐量、延迟
   - 数据：实际测试结果
   - 配合代码：标注 Tile Shape 配置代码

10. **表 22.3：优化前后的性能对比**
    - 类型：性能对比表
    - 内容：逐步优化的性能数据（50% → 70% → 90% → 95% 峰值）
    - 数据：实际测试结果
    - 配合代码：标注每一步优化的代码

#### 代码注解图

11. **图 22.8：CUTLASS GEMM Kernel 代码注解**
    - 类型：代码注解图
    - 内容：关键代码段的可视化注解
    - 标注：每行代码的作用、数据流、控制流
    - 配合代码：与代码示例 3 对应

12. **图 22.9：CuTe Layout 变换可视化**
    - 类型：数据布局图
    - 内容：Layout 变换前后的数据布局
    - 标注：Shape、Stride 的变化
    - 配合代码：与代码示例 5 对应

#### API 参考表

13. **表 22.4：CUTLASS 核心类型和 API**
    - 类型：API 参考表
    - 内容：常用的 CUTLASS 类型、函数、宏
    - 包含：类型名、用途、示例代码
    - 配合代码：标注使用这些 API 的代码示例

14. **表 22.5：CuTe 核心操作**
    - 类型：API 参考表
    - 内容：CuTe 的常用操作（make_tensor、partition、copy 等）
    - 包含：操作名、参数、返回值、示例代码
    - 配合代码：标注使用这些操作的代码示例

---

## ✅ 质量检查清单（严格执行）

### 内容质量

- [ ] 覆盖所有学习目标（特别是**实现**和**调试**能力）
- [ ] 技术细节准确无误（所有代码必须在 Hopper H100 上测试通过）
- [ ] 逻辑流畅，**代码优先**，从简单到复杂
- [ ] 每个概念都有**完整的代码示例**支撑
- [ ] 所有代码示例都可以**直接复制粘贴运行**

### 代码质量（重点检查）

- [ ] **13 个完整代码示例**全部实现，每个 200-500 行
- [ ] **3 个 Hands-On 练习**全部提供 Starter Code 和 Solution
- [ ] **15+ 个代码片段**嵌入正文，解释特定概念
- [ ] 所有代码在 **Hopper GPU** 上测试通过
- [ ] 每个代码示例包含：
  - [ ] 完整的 `main()` 函数
  - [ ] CUDA 错误检查
  - [ ] 性能测量（CUDA Events）
  - [ ] 结果验证（与 cuBLAS 对比）
  - [ ] 详细的英文注释
- [ ] 每个代码示例配有：
  - [ ] **代码走查**（300-800 字）
  - [ ] **性能分析**（200-400 字，实际数据）
  - [ ] **编译和运行说明**
- [ ] 提供完整的 **CMakeLists.txt**
- [ ] 代码遵循 **Google C++ Style Guide**

### 代码走查质量

- [ ] 每个代码示例都有详细的代码走查
- [ ] 代码走查逐行或逐块解释关键部分
- [ ] 代码走查解释**为什么**这样写，不只是**是什么**
- [ ] 代码走查包含性能考虑和优化思路
- [ ] 代码走查使用代码行号或代码片段引用

### 性能分析质量

- [ ] 每个代码示例都有实际的性能数据
- [ ] 性能数据包括：TFLOPS、延迟、Occupancy、带宽利用率
- [ ] 性能数据与 cuBLAS 对比
- [ ] 性能数据使用 Nsight Compute 验证
- [ ] 性能分析解释性能差异的原因

### 术语一致性

- [ ] 所有术语符合 `GLOSSARY.md`
- [ ] 首次出现的术语标注中英文
- [ ] CUTLASS 和 CuTe 的术语使用一致
- [ ] 代码中的命名与文档一致

### 图表质量

- [ ] **14 个图表**全部实现
- [ ] 所有图表清晰易懂
- [ ] 图表标注完整，包含代码示例编号
- [ ] 图表与代码示例对应
- [ ] 性能对比表包含真实的测试数据
- [ ] 图表风格统一

### 实践导向检查

- [ ] 每个概念都通过代码示例讲解
- [ ] 提供从简单到复杂的代码演进
- [ ] 包含常见错误和调试技巧
- [ ] 提供 Hands-On 练习和解决方案
- [ ] 包含 Production-Ready 的完整示例
- [ ] 提供性能优化的完整流程（代码 + 分析）

### 可运行性检查

- [ ] 所有代码示例都提供完整的源文件
- [ ] 提供 CMakeLists.txt 和编译说明
- [ ] 提供运行说明和预期输出
- [ ] 提供依赖项说明（CUTLASS 版本、CUDA 版本）
- [ ] 提供故障排除指南

---

## 📝 写作提示（代码优先）

### 重点强调

1. **代码优先**：每个概念都先展示代码，再解释原理
2. **完整性**：所有代码示例都是完整的、可运行的
3. **渐进性**：从最简单的示例开始，逐步增加复杂性
4. **实用性**：所有代码都是实际可用的，不是玩具示例
5. **性能导向**：每个示例都包含性能分析和优化建议

### 代码走查的写法

每个代码示例的代码走查应该包含：

1. **概述**（50-100 字）：这段代码做什么，为什么重要
2. **关键部分解释**（200-500 字）：
   - 逐行或逐块解释关键代码
   - 使用代码行号或代码片段引用
   - 解释**为什么**这样写，不只是**是什么**
   - 指出性能关键点
3. **完整流程**（100-200 字）：整体的执行流程
4. **注意事项**（50-100 字）：常见错误、调试技巧

### 性能分析的写法

每个代码示例的性能分析应该包含：

1. **测试环境**：GPU 型号、CUDA 版本、编译选项
2. **性能数据**：TFLOPS、延迟、Occupancy、带宽利用率
3. **对比分析**：与 cuBLAS、其他实现的对比
4. **瓶颈分析**：使用 Nsight Compute 识别瓶颈
5. **优化建议**：如何进一步优化

### 常见陷阱

1. ❌ 不要只讲概念不给代码
2. ❌ 不要给不完整的代码片段（除非是嵌入正文的小片段）
3. ❌ 不要给不能运行的代码
4. ❌ 不要给没有注释的代码
5. ❌ 不要给没有性能数据的代码
6. ❌ 不要假设读者能自己补全代码

### 成功标准

本章成功的标准是：读者在阅读完本章后，能够：

1. ✅ **独立编写**一个完整的 CUTLASS GEMM kernel
2. ✅ **理解**CUTLASS 的每一层代码实现
3. ✅ **定制**CUTLASS 模板以适应特定需求
4. ✅ **调试**CUTLASS 代码，定位和解决问题
5. ✅ **优化**CUTLASS kernel，达到 90%+ 峰值性能
6. ✅ **阅读**CUTLASS 源码，理解复杂的模板代码

---

**Agent ID**: [待分配]
**最后更新**: 2025-01-15
**版本**: v3.0.0 - Code-Intensive Edition
