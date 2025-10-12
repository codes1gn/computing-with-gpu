# GPU 高性能编程术语表

> **重要**：本术语表是全书的标准术语定义。所有章节必须严格遵循此表中的翻译和定义。

---

## 使用说明

1. **术语查找**：按字母顺序或分类查找
2. **新增术语**：如需添加新术语，请提交 PR 并说明理由
3. **术语修改**：如需修改现有术语，需经过讨论和审核
4. **引用方式**：在文档中首次使用术语时，使用格式：`中文术语（English Term）`

---

## 基础概念（Basic Concepts）

### 线程与执行

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Thread | 线程 | - | GPU 执行的最小单位，每个线程执行相同的 kernel 代码 | 不同于 CPU 线程 |
| Warp | 线程束 | - | 32 个线程的执行组，是 GPU 调度和执行的基本单位 | NVIDIA GPU 特有 |
| Thread Block | 线程块 | Block | 线程的逻辑组织单位，同一 Block 内的线程可以通过共享内存通信 | 也称 CTA |
| Cooperative Thread Array | 协作线程数组 | CTA | Thread Block 的正式名称 | 与 Thread Block 等价 |
| Grid | 网格 | - | 一次 kernel 启动中所有线程块的集合 | - |
| Kernel | 核函数 | - | 在 GPU 上并行执行的函数 | 使用 `__global__` 修饰 |
| Host | 主机 | - | CPU 及其内存 | - |
| Device | 设备 | - | GPU 及其内存 | - |

### 硬件组件

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Streaming Multiprocessor | 流式多处理器 | SM | GPU 的基本计算单元，包含多个 CUDA Core、Tensor Core 等 | Hopper H100 有 132 个 SM |
| CUDA Core | CUDA 核心 | - | 执行单精度浮点和整数运算的处理单元 | 每个 SM 有多个 CUDA Core |
| Tensor Core | 张量核心 | - | 专门用于矩阵乘法和累加运算的硬件单元 | 第 4 代 Tensor Core (Hopper) |
| Warp Scheduler | 线程束调度器 | - | 负责选择和发射 Warp 指令的硬件单元 | 每个 SM 有多个调度器 |
| Register File | 寄存器堆 | RF | 存储寄存器的硬件单元 | 每个 SM 有独立的寄存器堆 |
| Load/Store Unit | 加载/存储单元 | LSU | 处理内存访问指令的硬件单元 | - |

---

## Hopper/Blackwell 新特性（New Features）

### 线程组织

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Thread Block Cluster | 线程块簇 | Cluster | Hopper 引入的新层次，多个 CTA 的组合，可共享分布式共享内存 | 最多 8 个 CTA |
| Warp Group | 线程束组 | - | 4 个 Warp 的组合（128 个线程），用于协同执行 | Hopper 新特性 |
| CTA Pair | CTA 对 | - | 两个 CTA 的组合，用于某些优化场景 | - |

### 内存与数据传输

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Tensor Memory Accelerator | 张量内存加速器 | TMA | Hopper 引入的专用硬件单元，用于高效的多维数据传输 | 支持异步传输 |
| Distributed Shared Memory | 分布式共享内存 | - | Cluster 内多个 CTA 可访问的共享内存 | Hopper 新特性 |
| Asynchronous Barrier | 异步屏障 | - | 支持异步操作的同步原语 | 替代传统的 `__syncthreads()` |
| Transaction Elimination | 事务消除 | - | Hopper 的内存优化特性，减少冗余内存事务 | 提升带宽利用率 |
| Thread Block Swizzle | 线程块交织 | - | 优化 CTA 到 SM 的映射，提升缓存局部性 | - |

### 计算能力

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| FP8 | 8 位浮点 | - | Hopper 支持的新数据类型，用于 AI 训练和推理 | E4M3 和 E5M2 两种格式 |
| Transformer Engine | Transformer 引擎 | - | Hopper 的专用硬件，加速 Transformer 模型 | - |
| DPX Instructions | DPX 指令 | - | 动态编程加速指令 | Hopper 新增 |

---

## 内存系统（Memory System）

### 内存类型

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Global Memory | 全局内存 | GMEM | GPU 的主内存（HBM），所有线程可访问 | 延迟高，容量大 |
| Shared Memory | 共享内存 | SMEM | SM 内的片上内存，同一 Block 内线程共享 | 延迟低，容量小 |
| Local Memory | 局部内存 | LMEM | 线程私有的内存，实际位于全局内存 | 用于寄存器溢出 |
| Constant Memory | 常量内存 | - | 只读内存，有专用缓存 | 适合广播访问 |
| Texture Memory | 纹理内存 | - | 只读内存，有专用缓存和插值硬件 | 适合空间局部性访问 |
| Register | 寄存器 | - | 线程私有的最快存储 | 数量有限 |

### 缓存

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| L1 Cache | 一级缓存 | L1 | SM 级别的缓存，与共享内存共享片上存储 | 可配置大小 |
| L2 Cache | 二级缓存 | L2 | 全局缓存，所有 SM 共享 | Hopper H100 有 50MB |
| Texture Cache | 纹理缓存 | - | 专用于纹理内存的缓存 | - |
| Constant Cache | 常量缓存 | - | 专用于常量内存的缓存 | - |

### 内存访问

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Coalesced Access | 合并访问 | - | Warp 内线程的内存访问合并为少量事务 | 关键优化技术 |
| Bank Conflict | 存储体冲突 | - | 多个线程同时访问共享内存的同一 Bank | 降低性能 |
| Memory Transaction | 内存事务 | - | 一次内存访问操作 | 粒度通常为 32/64/128 字节 |
| Alignment | 对齐 | - | 数据地址按特定边界对齐 | 影响访问效率 |

---

## CuTe 相关（CuTe DSL）

### 核心抽象

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Layout | 布局 | - | CuTe 的核心抽象，描述数据的逻辑形状和物理存储映射 | Shape + Stride |
| Tensor | 张量 | - | 数据指针 + Layout 的组合 | CuTe 的基本数据结构 |
| Shape | 形状 | - | 张量的逻辑维度，如 (M, N, K) | 可以是编译时或运行时 |
| Stride | 步长 | - | 相邻元素在内存中的距离 | 定义存储顺序 |
| Mode | 模式 | - | 张量的一个维度 | - |
| Rank | 秩 | - | 张量的维度数量 | - |

### 操作

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Partition | 分区 | - | 将张量分割给不同的线程或线程组 | 核心操作 |
| Tile | 分块 | - | 将张量分割为小块 | 用于分块算法 |
| Swizzle | 交织 | - | 改变内存访问模式以避免 Bank Conflict | 优化技术 |
| Composition | 组合 | - | 组合多个 Layout | - |
| Slice | 切片 | - | 提取张量的子集 | - |

### TMA 相关

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Tensor Map | 张量映射 | - | TMA 使用的描述符，定义多维数据传输 | 在主机端创建 |
| TMA Load | TMA 加载 | - | 使用 TMA 从全局内存加载数据到共享内存 | 异步操作 |
| TMA Store | TMA 存储 | - | 使用 TMA 从共享内存存储数据到全局内存 | 异步操作 |
| Swizzle Mode | 交织模式 | - | TMA 支持的内存访问模式 | 128B, 64B, 32B |

---

## CUTLASS 相关（CUTLASS Library）

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| GEMM | 通用矩阵乘法 | - | General Matrix Multiply: C = α·A·B + β·C | 核心操作 |
| Epilogue | 尾声 | - | GEMM 后的操作，如激活函数、bias 等 | CUTLASS 术语 |
| Mainloop | 主循环 | - | GEMM 的核心计算循环 | CUTLASS 术语 |
| Threadblock Tile | 线程块分块 | - | 分配给一个 CTA 的矩阵块 | - |
| Warp Tile | 线程束分块 | - | 分配给一个 Warp 的矩阵块 | - |
| MMA | 矩阵乘累加 | - | Matrix Multiply-Accumulate，Tensor Core 指令 | - |

---

## 性能相关（Performance）

### 性能指标

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Occupancy | 占用率 | - | 活跃 Warp 数量与最大 Warp 数量的比值 | 影响延迟隐藏 |
| Throughput | 吞吐量 | - | 单位时间内完成的操作数量 | 如 TFLOPS |
| Latency | 延迟 | - | 完成一个操作所需的时间 | 如内存访问延迟 |
| Bandwidth | 带宽 | BW | 单位时间内传输的数据量 | 如 GB/s |
| Utilization | 利用率 | - | 实际使用的资源与可用资源的比值 | 如 SM 利用率 |
| IPC | 每周期指令数 | - | Instructions Per Cycle | - |

### 优化技术

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Warp Divergence | 线程束分化 | - | Warp 内线程执行不同分支导致的串行化 | 性能杀手 |
| Loop Unrolling | 循环展开 | - | 减少循环开销的编译器优化 | 使用 `#pragma unroll` |
| Instruction-Level Parallelism | 指令级并行 | ILP | 同时执行多条独立指令 | 提高吞吐量 |
| Double Buffering | 双缓冲 | - | 使用两个缓冲区重叠计算和数据传输 | 隐藏延迟 |
| Software Pipelining | 软件流水线 | - | 重叠多个迭代的不同阶段 | 高级优化 |

---

## 编程模型（Programming Model）

### CUDA 关键字

| 英文术语 | 中文翻译 | 定义 | 示例 |
|---------|---------|------|------|
| `__global__` | 全局函数修饰符 | 定义 kernel 函数，在 device 执行，从 host 调用 | `__global__ void kernel()` |
| `__device__` | 设备函数修饰符 | 在 device 执行，从 device 调用 | `__device__ float func()` |
| `__host__` | 主机函数修饰符 | 在 host 执行，从 host 调用（默认） | `__host__ void func()` |
| `__shared__` | 共享内存修饰符 | 声明共享内存变量 | `__shared__ float smem[256]` |
| `__constant__` | 常量内存修饰符 | 声明常量内存变量 | `__constant__ float params[10]` |

### 内置变量

| 英文术语 | 中文翻译 | 定义 | 类型 |
|---------|---------|------|------|
| `threadIdx` | 线程索引 | Block 内的线程索引 (x, y, z) | `dim3` |
| `blockIdx` | 块索引 | Grid 内的 Block 索引 (x, y, z) | `dim3` |
| `blockDim` | 块维度 | Block 的大小 (x, y, z) | `dim3` |
| `gridDim` | 网格维度 | Grid 的大小 (x, y, z) | `dim3` |
| `warpSize` | 线程束大小 | Warp 的线程数量（通常为 32） | `int` |

---

## 同步与通信（Synchronization）

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Barrier | 屏障 | - | 同步原语，等待所有线程到达 | - |
| `__syncthreads()` | 线程块同步 | - | Block 内所有线程同步 | 传统方法 |
| `__syncwarp()` | 线程束同步 | - | Warp 内线程同步 | Volta+ |
| Atomic Operation | 原子操作 | - | 不可分割的读-改-写操作 | 如 `atomicAdd()` |
| Memory Fence | 内存栅栏 | - | 确保内存操作的可见性 | 如 `__threadfence()` |

---

## 工具与调试（Tools & Debugging）

| 英文术语 | 中文翻译 | 缩写 | 定义 | 备注 |
|---------|---------|------|------|------|
| Nsight Compute | - | NCU | NVIDIA 的 kernel 性能分析工具 | 替代 nvprof |
| Nsight Systems | - | NSys | NVIDIA 的系统级性能分析工具 | 分析整体应用 |
| CUDA-GDB | - | - | CUDA 调试器 | 基于 GDB |
| Compute Sanitizer | 计算消毒器 | - | 检测内存错误和竞态条件 | 替代 cuda-memcheck |

---

## 架构代号（Architecture Codenames）

| 代号 | 中文名 | 计算能力 | 代表产品 | 发布年份 |
|------|--------|---------|---------|---------|
| Kepler | 开普勒 | 3.x | K80 | 2012 |
| Maxwell | 麦克斯韦 | 5.x | GTX 980 | 2014 |
| Pascal | 帕斯卡 | 6.x | P100 | 2016 |
| Volta | 伏特 | 7.0 | V100 | 2017 |
| Turing | 图灵 | 7.5 | RTX 2080 | 2018 |
| Ampere | 安培 | 8.x | A100 | 2020 |
| Hopper | 霍珀 | 9.0 | H100 | 2022 |
| Blackwell | 布莱克威尔 | 10.0 | B100/B200 | 2024 |

---

## 缩写索引（Abbreviations）

| 缩写 | 英文全称 | 中文翻译 |
|------|---------|---------|
| SM | Streaming Multiprocessor | 流式多处理器 |
| CTA | Cooperative Thread Array | 协作线程数组 |
| TMA | Tensor Memory Accelerator | 张量内存加速器 |
| GMEM | Global Memory | 全局内存 |
| SMEM | Shared Memory | 共享内存 |
| LMEM | Local Memory | 局部内存 |
| RF | Register File | 寄存器堆 |
| LSU | Load/Store Unit | 加载/存储单元 |
| MMA | Matrix Multiply-Accumulate | 矩阵乘累加 |
| GEMM | General Matrix Multiply | 通用矩阵乘法 |
| ILP | Instruction-Level Parallelism | 指令级并行 |
| IPC | Instructions Per Cycle | 每周期指令数 |
| BW | Bandwidth | 带宽 |
| HBM | High Bandwidth Memory | 高带宽内存 |
| PTX | Parallel Thread Execution | 并行线程执行（中间表示） |
| SASS | Shader Assembly | 着色器汇编（机器码） |

---

## 术语使用示例

### 正确示例 ✅

```markdown
在 Hopper 架构中，线程块簇（Thread Block Cluster）是一个新的线程组织层次，
它允许多个 CTA 共享分布式共享内存（Distributed Shared Memory）。
```

### 错误示例 ❌

```markdown
在 Hopper 架构中，线程块集群是一个新的线程组织层次，
它允许多个线程块共享分布式共享内存。
```

**问题**：
1. "线程块集群" 应为 "线程块簇"
2. 首次出现应标注英文：线程块簇（Thread Block Cluster）
3. "线程块" 应标注为 CTA 或保持一致性

---

## 术语更新日志

| 日期 | 术语 | 变更 | 原因 |
|------|------|------|------|
| 2025-01-15 | Thread Block Cluster | 新增 | Hopper 新特性 |
| 2025-01-15 | Warp Group | 新增 | Hopper 新特性 |
| 2025-01-15 | TMA | 新增 | Hopper 新特性 |

---

**维护者**：项目团队
**最后更新**：2025-01-15
**版本**：v1.0.0
