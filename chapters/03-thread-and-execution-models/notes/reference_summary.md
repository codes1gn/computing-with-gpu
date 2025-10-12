# Chapter 03: 线程模型与执行模型 - 参考资料

> **本文档列出编写 Chapter 03 必须阅读的所有参考资料。**
>
> **Remote agent 必须阅读这些参考资料，而不是依赖先验知识。**

---

## 📚 主要参考

### 1. CUDA C++ Programming Guide - Thread Hierarchy

**URL**: https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#thread-hierarchy

**重点章节**：
- Section 2.2: Thread Hierarchy
- Section 2.2.1: Thread Block Clusters (Hopper 新特性)

**阅读要点**：
- **Thread（线程）的定义**：
  - GPU 执行的最小单位
  - 每个线程有唯一的 threadIdx
  
- **Warp（线程束）的定义**：
  - 32 个线程的执行组
  - SIMT 执行的基本单位
  - warpSize = 32（常量）
  
- **Block（线程块）的定义**：
  - 线程的逻辑组织单位
  - 每个 Block 有唯一的 blockIdx
  - Block 内的线程可以通过 Shared Memory 协作
  - Block 大小限制：最大 1024 个线程
  
- **Grid（网格）的定义**：
  - 一次 Kernel 启动的所有线程块
  - Grid 的维度：gridDim
  
- **内置变量**：
  - `threadIdx.{x,y,z}`：线程在 Block 内的索引
  - `blockIdx.{x,y,z}`：Block 在 Grid 内的索引
  - `blockDim.{x,y,z}`：Block 的维度
  - `gridDim.{x,y,z}`：Grid 的维度
  - `warpSize`：Warp 大小（32）

**提取的关键信息**：
- Warp 大小固定为 32 个线程
- Block 最大 1024 个线程
- Block 的维度可以是 1D、2D、3D
- Grid 的维度可以是 1D、2D、3D

---

### 2. CUDA C++ Programming Guide - SIMT Architecture

**URL**: https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#simt-architecture

**重点章节**：
- Section 5.2: SIMT Architecture

**阅读要点**：
- **SIMT 的定义**：
  - Single Instruction, Multiple Threads
  - 与 SIMD 的区别：每个线程有独立的程序计数器和寄存器
  
- **Warp 执行**：
  - Warp 内的 32 个线程同步执行相同的指令
  - 每个线程可以有不同的数据
  
- **Warp Divergence（分化）**：
  - 定义：Warp 内的线程执行不同的代码路径
  - 原因：条件分支（if-else）
  - 影响：串行执行不同路径，降低性能
  - 示例：
    ```cuda
    if (threadIdx.x % 2 == 0) {
        // 偶数线程执行这里
    } else {
        // 奇数线程执行这里
    }
    // 这会导致 Warp Divergence
    ```
  
- **Independent Thread Scheduling（Volta+）**：
  - Volta 及更新架构支持独立线程调度
  - 允许 Warp 内的线程独立执行
  - 需要显式同步：`__syncwarp()`

**提取的关键信息**：
- SIMT 允许每个线程有独立的执行路径
- Warp Divergence 会导致性能下降
- Volta+ 支持独立线程调度

---

### 3. CUDA C++ Programming Guide - Hardware Multithreading

**URL**: https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#hardware-multithreading

**重点章节**：
- Section 5.3: Hardware Multithreading

**阅读要点**：
- **GPU 的硬件多线程**：
  - 每个 SM 可以同时驻留多个 Warp
  - Warp 切换的零开销
  - 通过大量 Warp 隐藏内存延迟
  
- **延迟隐藏 (Latency Hiding)**：
  - 当一个 Warp 等待内存访问时，切换到另一个 Warp
  - 需要足够的 Warp 数量才能有效隐藏延迟
  
- **Warp Scheduler**：
  - 每个 SM 有多个 Warp Scheduler
  - 每个周期可以发射多条指令

**提取的关键信息**：
- GPU 通过硬件多线程隐藏延迟
- Warp 切换零开销
- 需要足够的 Warp 数量

---

### 4. CUDA C++ Programming Guide - Built-in Variables

**URL**: https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#built-in-variables

**重点章节**：
- Section 10.4: Built-in Variables

**阅读要点**：
- **threadIdx**：线程在 Block 内的索引（dim3 类型）
- **blockIdx**：Block 在 Grid 内的索引（dim3 类型）
- **blockDim**：Block 的维度（dim3 类型）
- **gridDim**：Grid 的维度（dim3 类型）
- **warpSize**：Warp 大小（int 类型，值为 32）

**全局线程 ID 的计算**：
```cuda
// 1D Grid, 1D Block
int tid = blockIdx.x * blockDim.x + threadIdx.x;

// 2D Grid, 2D Block
int tid_x = blockIdx.x * blockDim.x + threadIdx.x;
int tid_y = blockIdx.y * blockDim.y + threadIdx.y;

// 3D Grid, 3D Block
int tid_x = blockIdx.x * blockDim.x + threadIdx.x;
int tid_y = blockIdx.y * blockDim.y + threadIdx.y;
int tid_z = blockIdx.z * blockDim.z + threadIdx.z;
```

---

### 5. Hopper Tuning Guide - Occupancy

**URL**: https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#occupancy

**重点章节**：
- Section 1.4.1.1: Occupancy

**阅读要点**：
- **Hopper H100 的 Occupancy 限制**：
  - **最大 Warp 数/SM**：64 个 Warp
  - **最大 Block 数/SM**：32 个 Block
  - **最大线程数/SM**：2048 个线程（64 Warp × 32 线程/Warp）
  - **寄存器文件大小**：65536 个 32-bit 寄存器/SM
  - **Shared Memory 大小**：228 KB/SM
  
- **Occupancy 的定义**：
  - Occupancy = 活跃 Warp 数 / 最大 Warp 数
  - 例如：32 个活跃 Warp / 64 个最大 Warp = 50% Occupancy
  
- **Occupancy 的影响因素**：
  - 寄存器使用：每个线程使用的寄存器数
  - Shared Memory 使用：每个 Block 使用的 Shared Memory
  - Block 大小：每个 Block 的线程数
  
- **Occupancy 与性能的关系**：
  - Occupancy 越高不一定性能越好
  - 需要平衡 Occupancy 和每个线程的资源使用
  - 目标：足够的 Occupancy 来隐藏延迟

**提取的关键信息**（Hopper H100）：
- 最大 64 Warp/SM
- 最大 32 Block/SM
- 最大 2048 线程/SM
- 65536 个寄存器/SM
- 228 KB Shared Memory/SM

---

### 6. Hopper Tuning Guide - Warp Scheduler

**URL**: https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html

**重点章节**：
- Section 1.4.1: Compute

**阅读要点**：
- **Hopper SM 的 Warp Scheduler**：
  - 每个 SM 有 **4 个 Warp Scheduler**
  - 每个 Warp Scheduler 每个周期可以发射 1 条指令
  - 因此每个 SM 每个周期最多可以发射 4 条指令
  
- **指令发射**：
  - Warp Scheduler 从 Ready Warp 中选择 Warp
  - Ready Warp：所有操作数都准备好的 Warp
  - Stalled Warp：等待内存访问或其他操作的 Warp

**提取的关键信息**（Hopper H100）：
- 4 个 Warp Scheduler/SM
- 每个周期最多发射 4 条指令

---

## 📚 次要参考

### 7. CUDA C++ Best Practices Guide - Occupancy

**URL**: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy

**重点章节**：
- Section 5.2.3: Occupancy

**阅读要点**：
- Occupancy 优化的最佳实践
- 如何使用 Occupancy Calculator
- 如何平衡 Occupancy 和性能

---

### 8. Nsight Compute Documentation - Warp State Statistics

**URL**: https://docs.nvidia.com/nsight-compute/

**重点章节**：
- Profiling Guide - Warp State Statistics

**阅读要点**：
- 如何使用 Nsight Compute 分析 Warp 执行
- Warp Execution Efficiency 指标
- Warp Stall Reasons 分析
- Branch Efficiency 分析

---

### 9. CUDA Runtime API Documentation - Execution Control

**URL**: https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html

**重点章节**：
- Execution Control

**阅读要点**：
- Kernel 启动 API：`<<<grid, block>>>`
- `cudaLaunchKernel()` 函数
- `cudaOccupancyMaxActiveBlocksPerMultiprocessor()` 函数

---

## 📝 阅读顺序建议

**推荐按以下顺序阅读**：

1. **第一轮**：快速浏览，理解整体结构
   - CUDA C++ Programming Guide - Thread Hierarchy
   - CUDA C++ Programming Guide - SIMT Architecture
   
2. **第二轮**：深入阅读，提取关键信息
   - Hopper Tuning Guide - Occupancy（提取 Hopper 规格）
   - Hopper Tuning Guide - Warp Scheduler（提取 Hopper 规格）
   - CUDA C++ Programming Guide - Hardware Multithreading
   
3. **第三轮**：补充细节
   - CUDA C++ Programming Guide - Built-in Variables
   - CUDA C++ Best Practices Guide - Occupancy
   - Nsight Compute Documentation

---

## 📊 关键信息摘要

### Hopper H100 规格（必须准确）

| 项目 | 数值 | 来源 |
|------|------|------|
| 最大 Warp 数/SM | 64 | Hopper Tuning Guide 1.4.1.1 |
| 最大 Block 数/SM | 32 | Hopper Tuning Guide 1.4.1.1 |
| 最大线程数/SM | 2048 | Hopper Tuning Guide 1.4.1.1 |
| 寄存器文件大小/SM | 65536 × 32-bit | Hopper Tuning Guide 1.4.1.1 |
| Shared Memory 大小/SM | 228 KB | Hopper Tuning Guide 1.4.1.1 |
| Warp Scheduler 数/SM | 4 | Hopper Tuning Guide 1.4.1 |
| Warp 大小 | 32 线程 | CUDA Programming Guide 2.2 |
| Block 最大线程数 | 1024 | CUDA Programming Guide 2.2 |

### 核心概念定义（必须准确）

- **Thread（线程）**：GPU 执行的最小单位，每个线程有唯一的 threadIdx
- **Warp（线程束）**：32 个线程的执行组，SIMT 执行的基本单位
- **Block（线程块）**：线程的逻辑组织单位，Block 内的线程可以通过 Shared Memory 协作
- **Grid（网格）**：一次 Kernel 启动的所有线程块
- **SIMT**：Single Instruction, Multiple Threads，每个线程有独立的程序计数器和寄存器
- **Warp Divergence**：Warp 内的线程执行不同的代码路径，导致串行执行
- **Occupancy**：活跃 Warp 数 / 最大 Warp 数

---

## ✅ 阅读检查清单

完成阅读后，确认以下问题都能回答：

- [ ] Thread、Warp、Block、Grid 的定义是什么？
- [ ] Hopper H100 每个 SM 最多有多少个 Warp？
- [ ] Hopper H100 每个 SM 最多有多少个 Block？
- [ ] Hopper H100 每个 SM 有多少个 Warp Scheduler？
- [ ] Hopper H100 每个 SM 的 Shared Memory 大小是多少？
- [ ] 什么是 SIMT？与 SIMD 有什么区别？
- [ ] 什么是 Warp Divergence？如何影响性能？
- [ ] 什么是 Occupancy？如何计算？
- [ ] 如何计算全局线程 ID？
- [ ] 如何使用 Nsight Compute 分析 Warp 执行？

---

**最后更新**：2025-01-15
**更新者**：System

