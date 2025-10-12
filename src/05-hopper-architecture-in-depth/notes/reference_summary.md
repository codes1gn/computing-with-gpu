# Hopper 架构参考资料摘要

> 本文档汇总了编写 Chapter 05 所需的关键信息

---

## H100 GPU 核心规格

### 计算资源
- **SM 数量**: 132 个 SM (Streaming Multiprocessor)
- **CUDA Core**: 128 FP32 CUDA Core per SM = 16,896 total
- **Tensor Core**: 4 个第 4 代 Tensor Core per SM = 528 total
- **Processing Block**: 每个 SM 包含 4 个 Processing Block
- **Warp Scheduler**: 每个 SM 4 个 Warp Scheduler

### 内存系统
- **HBM3 容量**: 80 GB (SXM5 版本)
- **HBM3 带宽**: 3.35 TB/s (SXM5), 3.9 TB/s (某些配置)
- **L2 Cache**: 60 MB (相比 A100 的 40 MB 增加 50%)
- **Shared Memory**: 228 KB per SM (可配置)
- **L1/Texture Cache**: 256 KB per SM

### 性能指标
- **FP8 Tensor Core**: 4000 TFLOPS (with sparsity)
- **FP16 Tensor Core**: 2000 TFLOPS (with sparsity)
- **FP32**: 67 TFLOPS
- **FP64**: 34 TFLOPS
- **TDP**: 最高 700W

---

## Hopper vs Ampere 关键差异

### 架构改进
1. **第 4 代 Tensor Core**
   - 新增 FP8 数据类型支持
   - Transformer Engine (自动 FP8/FP16 混合精度)
   - 2:4 结构化稀疏加速
   - 性能提升: 相比 A100 提升 3-6x

2. **TMA (Tensor Memory Accelerator)**
   - 专用的多维数据传输硬件
   - 异步数据传输，减少线程开销
   - 支持多维张量的高效传输
   - 与 Tensor Core 协同工作

3. **Thread Block Cluster**
   - 新的线程层次: Grid > Cluster > Block > Warp > Thread
   - 最多 8 个 CTA (Cooperative Thread Array) 组成一个 Cluster
   - 跨 CTA 的硬件同步支持

4. **Distributed Shared Memory**
   - Cluster 内的 CTA 可以访问彼此的 Shared Memory
   - 提供更大的共享内存空间
   - 支持跨 SM 的数据共享

5. **Warp Group**
   - 128 线程的协同执行单位 (4 个 Warp)
   - 新的同步原语
   - 更高效的集体操作

6. **Asynchronous Barrier**
   - 硬件加速的异步同步原语
   - 支持 Transaction-based 同步
   - 减少同步开销

### 性能提升
- **AI 训练**: GPT-3 训练提升 3x
- **AI 推理**: BERT 推理提升 4.5x
- **HPC**: 科学计算提升 2-3x
- **内存带宽**: HBM3 相比 HBM2e 提升 93%
- **能效比**: 性能/功耗比提升 3x

---

## 第 4 代 Tensor Core 详细信息

### 支持的数据类型
| 输入类型 | 累加器类型 | 矩阵大小 | 吞吐量 |
|---------|-----------|---------|--------|
| FP8 | FP32 | 16x16x16 | 4000 TFLOPS |
| FP16 | FP32 | 16x16x16 | 2000 TFLOPS |
| BF16 | FP32 | 16x16x16 | 2000 TFLOPS |
| TF32 | FP32 | 16x16x8 | 1000 TFLOPS |
| FP64 | FP64 | 8x8x4 | 34 TFLOPS |
| INT8 | INT32 | 16x16x32 | 4000 TOPS |

### Transformer Engine
- 自动 FP8/FP16 混合精度
- 动态范围管理
- 针对 Transformer 模型优化
- 训练和推理都支持

### 稀疏加速
- 2:4 结构化稀疏
- 硬件加速，无需软件修改
- 性能提升 2x (理论)

---

## TMA (Tensor Memory Accelerator)

### 核心功能
- 专用硬件单元，独立于 CUDA Core
- 支持多维张量传输 (1D, 2D, 3D, 4D, 5D)
- 异步操作，与计算重叠
- 自动处理边界条件和填充

### 优势
- 减少线程开销: 只需少量线程管理数据传输
- 提高带宽利用率: 接近理论峰值
- 简化编程: 自动处理复杂的内存访问模式
- 与 Tensor Core 协同: 优化数据流

### 使用场景
- GEMM (矩阵乘法)
- Convolution (卷积)
- Attention (注意力机制)
- 任何需要高效数据传输的场景

---

## Thread Block Cluster

### 基本概念
- 新的线程层次，位于 Grid 和 Block 之间
- 一个 Cluster 包含多个 CTA (最多 8 个)
- Cluster 内的 CTA 在物理上相邻的 SM 上执行
- 支持硬件同步和数据共享

### 编程接口
```cuda
// CUDA 11.8+ 支持
__global__ void __cluster_dims__(x, y, z) kernel(...) {
    // Cluster 内的操作
}
```

### 优势
- 更大的共享内存空间 (通过 Distributed Shared Memory)
- 更高效的跨 CTA 通信
- 更好的局部性和缓存利用率

---

## Distributed Shared Memory

### 核心特性
- Cluster 内的 CTA 可以访问彼此的 Shared Memory
- 通过特殊的内存访问指令
- 硬件支持，性能高于全局内存

### 使用限制
- 只能在 Cluster 内访问
- 需要显式同步
- 地址空间独立

---

## Warp Group

### 定义
- 128 线程的协同执行单位
- 由 4 个连续的 Warp 组成
- 新的同步和集体操作原语

### 编程接口
```cuda
// Warp Group 同步
__syncwarp_group();

// Warp Group 集体操作
warpgroup_mma(...);
```

---

## Asynchronous Barrier

### 核心功能
- 硬件加速的异步同步原语
- 支持 Transaction-based 同步
- 与 TMA 协同工作

### 优势
- 减少同步开销
- 支持更复杂的同步模式
- 提高并发性

---

## NVLink 4.0

### 规格
- 每个 GPU 18 个 NVLink 4.0 链路
- 每个链路 25 GB/s 双向带宽
- 总带宽: 900 GB/s (双向)

### NVLink Switch System
- 支持最多 256 个 GPU 互联
- 全连接拓扑
- 总带宽: 57.6 TB/s (all-to-all)

---

## 编程模型变化

### 新的 CUDA API (CUDA 11.8+)
- Thread Block Cluster API
- TMA API
- Asynchronous Barrier API
- Warp Group API

### 编译器支持
- NVCC 11.8+
- Compute Capability 9.0 (sm_90)

### 工具链
- Nsight Compute: Kernel 性能分析
- Nsight Systems: 系统级性能分析
- CUDA-GDB: 调试支持

---

## 应用场景

### AI 训练
- 大语言模型 (GPT, BERT, etc.)
- 推荐系统
- 计算机视觉

### AI 推理
- 低延迟推理
- 高吞吐量推理
- FP8 量化推理

### HPC
- 分子动力学
- 气候模拟
- 量子色动力学

---

## 参考资料来源

1. NVIDIA Hopper Architecture In-Depth Blog
   - https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/

2. Hopper Tuning Guide
   - https://docs.nvidia.com/cuda/hopper-tuning-guide/

3. CUDA C++ Programming Guide
   - https://docs.nvidia.com/cuda/cuda-c-programming-guide/
   - Appendix A.9: Compute Capability 9.x

4. H100 Product Specifications
   - https://www.nvidia.com/en-us/data-center/h100/

---

**创建时间**: 2025-01-15
**最后更新**: 2025-01-15

