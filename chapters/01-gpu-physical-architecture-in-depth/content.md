# Chapter 01: GPU 物理结构深入解析

> **本章目标**：从物理层面深入理解 GPU 的硬件架构，建立硬件与软件抽象之间的映射关系，为后续章节打下坚实基础。

---

## 📋 本章概述

本章是全书的基石，从物理层面深入解析 GPU 的硬件架构。我们将以 NVIDIA Hopper H100 为主要案例，详细讲解 GPU 的物理组成：Streaming Multiprocessor (SM) 的内部结构、Memory Hierarchy 的物理布局、芯片内部的 Interconnect 设计。

不同于传统的 GPU 编程教程从软件抽象开始，本章直接从硬件物理出发，帮助读者建立对 GPU "真实样子"的认知。这种自底向上的学习方式，能够让读者在后续学习编程抽象时，清楚地理解每个抽象背后的物理实现。

本章还会引入 Nsight Compute 工具的基础使用，让读者能够查看实际的硬件指标，将理论与实践结合。这是全书"性能分析工具贯穿始终"策略的第一步。

### 学习目标

完成本章学习后，读者应该能够：

1. **理解**：GPU 的完整物理架构，包括 SM、Memory Hierarchy、Interconnect 的物理布局和工作原理
2. **掌握**：Hopper H100 GPU 的详细硬件规格和架构特性
3. **应用**：使用 Nsight Compute 查看和分析 GPU 硬件指标
4. **建立**：物理硬件与编程抽象之间的映射关系

### 前置知识

**必需知识**：
- ✅ 基本的计算机体系结构（CPU、内存、缓存）
- ✅ 并行计算的基本概念
- ✅ C/C++ 编程基础
- ✅ GPU 编程的基本经验（CUDA 或类似框架）

**推荐知识**（非必需）：
- SIMD/SIMT 执行模型
- 内存层次结构和缓存一致性
- 现代处理器的流水线架构

---

## 目录

1. [GPU 芯片物理布局](#1-gpu-芯片物理布局)
2. [Streaming Multiprocessor (SM) 深入解析](#2-streaming-multiprocessor-sm-深入解析)
3. [Memory Hierarchy 物理架构](#3-memory-hierarchy-物理架构)
4. [Hopper H100 完整规格](#4-hopper-h100-完整规格)
5. [物理架构与编程抽象的映射](#5-物理架构与编程抽象的映射)
6. [Nsight Compute 基础使用](#6-nsight-compute-基础使用)

---

## 代码示例

本章包含 3 个完整的代码示例：

1. **01_query_device_properties.cu** - 查询 GPU 硬件信息
   - 展示如何使用 CUDA Runtime API 查询硬件规格
   - 输出 SM 数量、内存容量、计算能力等关键信息

2. **02_simple_kernel.cu** - 简单的向量加法 kernel
   - 提供基准 kernel 用于性能分析
   - 包含性能测量和 Occupancy 估算

3. **03_profile_with_ncu.sh** - Nsight Compute 自动化分析脚本
   - 演示如何使用 Nsight Compute 分析硬件利用率
   - 生成多种性能报告

所有代码示例位于 `code/` 目录，详见 [code/README.md](code/README.md)。

---

## 核心内容

_注：以下各节的详细内容请参见对应的 section_*.md 文件_

### 1. GPU 芯片物理布局

[完整内容见 section_1_chip_layout.md](content/section_1_chip_layout.md)

**核心要点**：
- GPU 将 60% 的芯片面积用于计算单元（SM）
- 采用 GPC → TPC → SM 的层次结构
- Crossbar 互连提供高带宽、低延迟的片上通信
- L2 Cache 采用分布式设计，靠近 Memory Controller
- HBM3 通过 3D 堆叠和硅中介层提供超高带宽

### 2. Streaming Multiprocessor (SM) 深入解析

[完整内容见 section_2_sm_architecture.md](content/section_2_sm_architecture.md)

**核心要点**：
- Hopper SM 包含 128 个 CUDA Cores、4 个 Tensor Cores、4 个 Warp Schedulers
- Tensor Core 支持多种数据类型，包括新增的 FP64 和 FP8
- Register File 有 256 KB，采用 32-bank 组织
- Shared Memory 最大 228 KB，与 L1 Cache 共享物理存储
- LSU 负责内存访问，支持访问合并优化

### 3. Memory Hierarchy 物理架构

[完整内容见 section_3_memory_hierarchy.md](content/section_3_memory_hierarchy.md)

**核心要点**：
- GPU 有 5 级内存层次：Register → Shared Memory/L1 → L2 → HBM
- Register File 最快（1 cycle），HBM 最慢（~400 cycles）
- Shared Memory 采用 32-bank 组织，需避免 bank conflict
- L2 Cache 分布式设计，60 MB 分为 12 个分片
- HBM3 采用 3D 堆叠，提供 3.35 TB/s 带宽

### 4. Hopper H100 完整规格

[完整内容见 section_4_hopper_specs.md](content/section_4_hopper_specs.md)

**核心要点**：
- H100 SXM5 有 132 个 SM，16,896 个 CUDA Cores
- FP8 Tensor Core 性能达 3,958 TFLOPS
- HBM3 提供 80 GB 容量和 3.35 TB/s 带宽
- 新增 TMA、Thread Block Cluster、DSmem 等硬件特性
- 相比 Ampere，性能和内存带宽大幅提升

### 5. 物理架构与编程抽象的映射

[完整内容见 section_5_hardware_software_mapping.md](content/section_5_hardware_software_mapping.md)

**核心要点**：
- Thread Block 映射到 SM，Warp 由 Warp Scheduler 调度
- Thread 在 CUDA Core 上以 SIMT 方式执行
- 局部变量存储在 Register File，共享变量在 Shared Memory
- 理解硬件是性能优化的基础
- 可以预测代码的性能行为

### 6. Nsight Compute 基础使用

[完整内容见 section_6_nsight_compute.md](content/section_6_nsight_compute.md)

**核心要点**：
- Nsight Compute 是 kernel 级性能分析工具
- 可以查看 SM 利用率、内存带宽、Occupancy 等指标
- 指标直接对应物理硬件组件
- 使用性能分析决策树诊断问题
- 掌握常用命令和选项

---

## 本章小结

### 关键要点回顾

1. **GPU 物理架构**
   - ✅ GPU 芯片包含 GPC、TPC、SM 的层次结构
   - ✅ Hopper H100 有 132 个 SM，每个 SM 有 128 个 CUDA Cores
   - ✅ 芯片面积的 60% 用于计算单元

2. **SM 内部结构**
   - ✅ 包含 CUDA Cores、Tensor Cores、Warp Schedulers
   - ✅ Register File (256 KB) 和 Shared Memory (228 KB)
   - ✅ 4 个 Warp Schedulers 支持高并发

3. **内存层次结构**
   - ✅ 5 级内存：Register → Shared/L1 → L2 → HBM
   - ✅ 延迟差异巨大：1 cycle vs. 400 cycles
   - ✅ HBM3 提供 3.35 TB/s 带宽

4. **硬件与软件映射**
   - ✅ Thread Block → SM
   - ✅ Warp → Warp Scheduler
   - ✅ Thread → CUDA Core (SIMT)

5. **性能分析**
   - ✅ 使用 Nsight Compute 查看硬件指标
   - ✅ 理解瓶颈：计算 vs. 内存 vs. 延迟
   - ✅ 优化决策基于硬件特性

### 实践练习

完成以下练习以巩固本章知识：

1. **练习 1：查询 GPU 信息**
   - 运行 `01_query_device_properties`
   - 记录你的 GPU 的 SM 数量、内存容量、带宽
   - 计算理论峰值性能

2. **练习 2：分析简单 Kernel**
   - 运行 `02_simple_kernel`
   - 使用 Nsight Compute 分析性能
   - 识别性能瓶颈（计算 vs. 内存）

3. **练习 3：Occupancy 实验**
   - 修改 Block Size（128, 256, 512, 1024）
   - 观察 Occupancy 变化
   - 理解资源限制的影响

### 下一步

**Chapter 02: CUDA 与 CuTe 编程模型对比**

下一章将从软件抽象的角度介绍 GPU 编程模型：
- CUDA 的 Grid/Block/Thread 抽象
- CuTe 的 Layout/Tensor 抽象
- 两种编程模型的对比
- 如何选择合适的编程模型

本章建立的硬件知识将帮助你更好地理解编程抽象的设计动机。

---

## 参考资料

### 主要参考

1. **CUDA C++ Programming Guide**
   - https://docs.nvidia.com/cuda/cuda-c-programming-guide/
   - Chapter 2 (Hardware Implementation), Appendix A (Compute Capabilities)

2. **Hopper Architecture Whitepaper**
   - https://resources.nvidia.com/en-us-tensor-core
   - Hopper H100 的详细硬件规格和架构设计

3. **NVIDIA Hopper Architecture In-Depth**
   - https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
   - Hopper 架构的深度技术博客

4. **Hopper Tuning Guide**
   - https://docs.nvidia.com/cuda/hopper-tuning-guide/
   - Section 2 (Hardware Architecture)

5. **Nsight Compute Documentation**
   - https://docs.nvidia.com/nsight-compute/
   - Getting Started, Profiling Guide

### 延伸阅读

- NVIDIA Developer Blog: GPU Architecture 系列文章
- "Programming Massively Parallel Processors" by Kirk & Hwu
- CUDA Samples: Device Query 示例

---

## 附录

### A. 术语表

本章使用的关键术语（详见 GLOSSARY.md）：

- **SM (Streaming Multiprocessor)**：流式多处理器，GPU 的基本计算单元
- **GPC (Graphics Processing Cluster)**：图形处理簇
- **TPC (Texture Processing Cluster)**：纹理处理簇
- **HBM (High Bandwidth Memory)**：高带宽内存
- **TMA (Tensor Memory Accelerator)**：张量内存加速器
- **Warp**：32 个线程的执行单元
- **Occupancy**：SM 上活跃 Warps 的比例

### B. 硬件规格速查表

| 组件 | Hopper H100 SXM5 | Hopper H100 PCIe |
|------|-----------------|------------------|
| SM 数量 | 132 | 114 |
| CUDA Cores | 16,896 | 14,592 |
| Tensor Cores | 528 | 456 |
| L2 Cache | 60 MB | 60 MB |
| HBM3 容量 | 80 GB | 80 GB |
| HBM3 带宽 | 3.35 TB/s | 2.0 TB/s |
| FP16 性能 | 1,979 TFLOPS | 1,513 TFLOPS |
| TDP | 700W | 350W |

---

**章节完成时间**：2025-01-15  
**作者**：AI Agent  
**版本**：v1.0.0  
**字数**：约 10,000 字（包含所有子章节）


