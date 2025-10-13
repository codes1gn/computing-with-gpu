# 3. Warp 调度与硬件多线程

GPU 的高性能来源于其能够同时管理和调度大量 Warp。理解 Warp 调度机制和硬件多线程是优化 GPU 程序性能的关键。

## 3.1 Warp Scheduler 的工作原理

### SM 上的 Warp Scheduler 架构

每个 SM（Streaming Multiprocessor）包含多个 Warp Scheduler，负责选择和发射 Warp 的指令。

**Hopper H100 SM 架构**：
- **4 个 Warp Scheduler**：每个 SM 有 4 个独立的 Warp Scheduler
- **每周期 4 条指令**：理论上每个时钟周期可以发射 4 条指令（来自 4 个不同的 Warp）
- **64 个 Warp 槽位**：每个 SM 最多可以驻留 64 个 Warp
- **2048 个线程**：64 Warp × 32 线程/Warp = 2048 个线程

**Scheduler 的职责**：

1. **选择就绪的 Warp**：
   - 检查 Warp 的依赖关系
   - 确认执行单元可用
   - 选择优先级最高的 Warp

2. **发射指令**：
   - 从 Instruction Cache 取指令
   - 将指令分发到执行单元
   - 更新 Warp 的状态

3. **管理 Warp 状态**：
   - 跟踪每个 Warp 的程序计数器
   - 维护 Warp 的就绪状态
   - 处理 Warp 的同步和屏障

### Warp 的状态：Eligible, Stalled, Selected

每个 Warp 在任意时刻处于以下状态之一：

**1. Eligible（合格/就绪）**：
- 所有依赖都已满足
- 所需的执行单元可用
- 可以立即被调度执行

**2. Stalled（停顿/等待）**：
- 等待某些条件满足
- 不能被调度执行

**Stalled 的原因**：
- **Memory Stall**：等待内存访问完成（最常见）
- **Execution Dependency**：等待前一条指令完成
- **Synchronization Barrier**：等待 `__syncthreads()` 或 `__syncwarp()`
- **Texture Stall**：等待纹理访问完成
- **Instruction Fetch**：等待指令从 Instruction Cache 加载

**3. Selected（选中）**：
- 被 Warp Scheduler 选中
- 即将在下一个时钟周期执行

### 指令发射的条件和优先级

**发射条件**：

一个 Warp 的指令可以被发射，需要满足：

1. **操作数就绪**：
   ```
   ADD R1, R2, R3  // R2 和 R3 的值必须已经计算完成
   ```

2. **执行单元可用**：
   ```
   - FP32 运算需要 CUDA Core 可用
   - Load/Store 需要 LD/ST Unit 可用
   - Tensor 运算需要 Tensor Core 可用
   ```

3. **无结构冲突**：
   ```
   - Register File 的读写端口可用
   - Shared Memory Bank 无冲突
   ```

**调度优先级**：

Warp Scheduler 使用多种策略来选择 Warp：

**Greedy-Then-Oldest（GTO）策略**：
```
1. 优先选择最近执行过的 Warp（Greedy）
   - 提高 Instruction Cache 命中率
   - 提高 Register File 局部性
   
2. 如果没有最近执行的 Warp 就绪，选择最老的 Warp（Oldest）
   - 确保公平性
   - 避免 Warp 饥饿
```

**Round-Robin（轮询）策略**：
```
- 按顺序轮流调度 Warp
- 确保所有 Warp 获得公平的执行机会
- 可能降低缓存命中率
```

**Two-Level Scheduling**：
```
1. 第一级：选择一组候选 Warp（如 8 个）
2. 第二级：从候选中选择最优的 Warp 发射
```

### 多个 Warp Scheduler 的协同工作

在 Hopper H100 上，4 个 Warp Scheduler 并行工作：

**并行发射**：

```
时钟周期 N：
  Scheduler 0: 发射 Warp 5 的 FP32 ADD 指令
  Scheduler 1: 发射 Warp 12 的 Load 指令
  Scheduler 2: 发射 Warp 23 的 FP32 MUL 指令
  Scheduler 3: 发射 Warp 31 的 Store 指令
```

**资源竞争**：

虽然有 4 个 Scheduler，但它们共享执行单元：

```
Hopper SM 的执行单元：
- 128 个 FP32 CUDA Core
- 64 个 FP64 CUDA Core
- 4 个 Tensor Core（第四代）
- 32 个 LD/ST Unit
- 16 个 SFU（Special Function Unit）
```

**示例：资源冲突**

```
如果 4 个 Scheduler 都想发射 FP32 指令：
- 128 个 CUDA Core 可以同时执行 4 个 Warp（4 × 32 = 128）
- 所有 4 个 Scheduler 都可以成功发射

如果 4 个 Scheduler 都想发射 FP64 指令：
- 64 个 FP64 Core 只能同时执行 2 个 Warp（2 × 32 = 64）
- 只有 2 个 Scheduler 可以成功发射
- 另外 2 个 Scheduler 必须等待下一个周期
```

## 3.2 延迟隐藏与硬件多线程

GPU 的高性能不是来自单个线程的快速执行，而是来自大量线程并行执行时的延迟隐藏。

### GPU 如何通过多线程隐藏内存延迟

**内存延迟的挑战**：

```
Global Memory 访问延迟：200-400 个时钟周期
L2 Cache 访问延迟：~200 个时钟周期
L1 Cache 访问延迟：~30 个时钟周期
Shared Memory 访问延迟：~20 个时钟周期
寄存器访问延迟：0 个时钟周期（流水线化）
```

**延迟隐藏的原理**：

当一个 Warp 等待内存访问时，Warp Scheduler 切换到另一个就绪的 Warp：

```
时钟周期 1：
  Warp 0 发射 Load 指令（延迟 200 周期）
  Warp 0 进入 Stalled 状态

时钟周期 2：
  Warp 1 发射 Add 指令
  
时钟周期 3：
  Warp 2 发射 Mul 指令
  
...

时钟周期 201：
  Warp 0 的 Load 完成
  Warp 0 变为 Eligible 状态
  Warp 0 可以继续执行
```

**完全隐藏延迟所需的 Warp 数量**：

```
所需 Warp 数 = (指令延迟 × 发射率) / Warp 大小

示例：
- 内存延迟：200 周期
- 发射率：4 条指令/周期（4 个 Scheduler）
- Warp 大小：32 线程

所需 Warp 数 = (200 × 4) / 32 = 25 个 Warp
```

**实际考虑**：

```
- 不是所有 Warp 都在等待内存
- 不是所有指令都是内存访问
- 需要考虑指令混合（Instruction Mix）

实践中：
- 16-32 个 Warp 通常足以隐藏大部分延迟
- 更多 Warp 可以提高延迟隐藏，但会增加资源压力
```

### Little's Law 在 GPU 上的应用

Little's Law 是队列理论中的基本定律，也适用于 GPU：

**Little's Law**：
```
吞吐量 = 并发数 / 延迟

或者：
并发数 = 吞吐量 × 延迟
```

**GPU 应用**：

```
要达到峰值吞吐量，需要的并发 Warp 数：

并发 Warp 数 = 峰值吞吐量 × 平均延迟

示例：
- 峰值吞吐量：4 条指令/周期
- 平均延迟：100 周期（混合了计算和内存访问）

并发 Warp 数 = 4 × 100 / 32 = 12.5 ≈ 13 个 Warp
```

**实际示例**：

```cpp
__global__ void memory_bound_kernel(float* a, float* b, float* c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        float x = a[tid];  // Load，延迟 ~200 周期
        float y = b[tid];  // Load，延迟 ~200 周期
        float z = x + y;   // Add，延迟 ~4 周期
        c[tid] = z;        // Store，延迟 ~200 周期
    }
}

// 平均延迟 ≈ (200 + 200 + 4 + 200) / 4 = 151 周期
// 需要的 Warp 数 ≈ 4 × 151 / 32 ≈ 19 个 Warp
```

### Occupancy 的概念和重要性

**Occupancy 定义**：

```
Occupancy = 活跃 Warp 数 / 最大 Warp 数

示例：
- SM 上有 32 个活跃 Warp
- SM 最多支持 64 个 Warp
- Occupancy = 32 / 64 = 50%
```

**Occupancy 的重要性**：

1. **延迟隐藏**：
   - 更高的 Occupancy 提供更多 Warp 来隐藏延迟
   - 但并非越高越好

2. **资源利用**：
   - 低 Occupancy 可能意味着资源浪费
   - 但高 Occupancy 可能导致资源竞争

3. **性能权衡**：
   - 有时降低 Occupancy 可以提高单个 Warp 的性能
   - 需要根据 Kernel 特性权衡

**Occupancy 的限制因素**：

```
1. Block 大小：
   - 太小：无法充分利用 SM
   - 太大：可能超过资源限制

2. 寄存器使用：
   - 每个线程使用的寄存器数
   - Register File 总容量限制

3. Shared Memory 使用：
   - 每个 Block 使用的 Shared Memory
   - Shared Memory 总容量限制

4. Block 数量限制：
   - 每个 SM 最多 32 个 Block（Hopper）
```

**Occupancy 计算示例**：

```
假设：
- Block 大小：256 线程
- 每个线程使用：64 个寄存器
- 每个 Block 使用：48 KB Shared Memory

Hopper H100 SM 限制：
- 最大 Warp：64 个
- Register File：256 KB
- Shared Memory：228 KB
- 最大 Block：32 个

计算：
1. 每个 Block 的 Warp 数 = ⌈256 / 32⌉ = 8 个 Warp

2. Warp 限制：
   64 Warp / 8 Warp per Block = 8 个 Block

3. 寄存器限制：
   每个 Block 使用 = 256 threads × 64 regs × 4 bytes = 64 KB
   256 KB / 64 KB = 4 个 Block

4. Shared Memory 限制：
   228 KB / 48 KB = 4 个 Block

5. Block 数量限制：
   32 个 Block

实际可驻留：min(8, 4, 4, 32) = 4 个 Block
活跃 Warp 数 = 4 Block × 8 Warp = 32 个 Warp
Occupancy = 32 / 64 = 50%
```

### 计算密集 vs 内存密集 Kernel 的调度差异

**计算密集型 Kernel**：

```cpp
__global__ void compute_intensive(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        float x = data[tid];
        // 大量计算，少量内存访问
        for (int i = 0; i < 1000; i++) {
            x = sin(x) * cos(x) + sqrt(x);
        }
        data[tid] = x;
    }
}
```

**特点**：
- 指令延迟主要来自计算
- 较少的内存 Stall
- 可能不需要很高的 Occupancy
- 受限于计算吞吐量

**调度行为**：
```
- Warp 大部分时间处于 Eligible 状态
- Scheduler 可以持续发射指令
- 执行单元（CUDA Core、SFU）是瓶颈
- 较少的 Warp 切换
```

**内存密集型 Kernel**：

```cpp
__global__ void memory_intensive(float* a, float* b, float* c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        // 大量内存访问，少量计算
        float x = a[tid];
        float y = b[tid];
        c[tid] = x + y;
    }
}
```

**特点**：
- 指令延迟主要来自内存访问
- 大量的 Memory Stall
- 需要高 Occupancy 来隐藏延迟
- 受限于内存带宽

**调度行为**：
```
- Warp 大部分时间处于 Stalled 状态（等待内存）
- Scheduler 频繁切换 Warp
- 内存带宽是瓶颈
- 需要更多 Warp 来隐藏延迟
```

**优化策略对比**：

| 特性 | 计算密集型 | 内存密集型 |
|------|-----------|-----------|
| Occupancy 需求 | 中等（30-50%）| 高（70-100%）|
| 寄存器使用 | 可以较多 | 应该较少 |
| Shared Memory | 可以较多 | 应该较少 |
| 优化重点 | 指令吞吐量 | 内存带宽 |
| ILP（指令级并行）| 重要 | 次要 |
| 内存合并 | 次要 | 关键 |

## 3.3 GPU 硬件多线程 vs CPU 超线程

GPU 的硬件多线程与 CPU 的超线程（Hyper-Threading）有本质区别。

### 设计目标的差异

**CPU 超线程（Hyper-Threading）**：

**目标**：提高单核心的利用率
- 在一个物理核心上运行 2 个逻辑线程
- 共享执行单元、缓存、TLB
- 当一个线程 Stall 时，另一个线程可以使用执行单元

**特点**：
```
- 线程数：2 个逻辑线程/核心
- 上下文切换：有一定开销（虽然比进程切换小）
- 资源共享：高度共享（缓存、TLB、执行单元）
- 性能提升：10-30%（相比单线程）
```

**GPU 硬件多线程**：

**目标**：通过大规模并行隐藏延迟
- 在一个 SM 上运行数千个线程（64 个 Warp × 32 = 2048 个线程）
- 零开销的上下文切换
- 专为延迟隐藏设计

**特点**：
```
- 线程数：2048 个线程/SM（Hopper）
- 上下文切换：零开销
- 资源共享：部分共享（执行单元），部分独立（寄存器）
- 性能提升：10-100 倍（相比单线程）
```

### 上下文切换开销的对比

**CPU 上下文切换**：

```
进程切换（~1000 周期）：
1. 保存当前进程的寄存器状态
2. 保存页表指针
3. 刷新 TLB
4. 加载新进程的寄存器状态
5. 加载新进程的页表
6. 可能的缓存失效

线程切换（~100 周期）：
1. 保存当前线程的寄存器状态
2. 加载新线程的寄存器状态
3. 可能的缓存失效
（不需要切换页表，因为同一进程）

超线程切换（~10 周期）：
1. 切换逻辑线程的状态
2. 共享大部分资源
（硬件支持，开销较小）
```

**GPU Warp 切换**：

```
Warp 切换（0 周期）：
1. 所有 Warp 的状态都驻留在硬件中
2. 每个 Warp 有独立的寄存器集合
3. 每个 Warp 有独立的程序计数器
4. Scheduler 只需选择不同的 Warp ID

无需保存/恢复状态！
```

**为什么 GPU 可以零开销切换？**

```
1. 寄存器文件足够大：
   - Hopper：256 KB Register File
   - 可以同时存储所有活跃线程的寄存器

2. 硬件维护所有 Warp 的状态：
   - 64 个程序计数器（每个 Warp 一个）
   - 64 个 Warp 状态（Eligible/Stalled/Selected）
   - 所有寄存器都驻留在 Register File

3. Scheduler 只需选择：
   - 不需要保存/恢复
   - 只需改变读取的 Warp ID
```

### 资源分配和共享机制

**CPU 资源共享（超线程）**：

```
共享资源：
- L1/L2/L3 Cache
- TLB（Translation Lookaside Buffer）
- 执行单元（ALU、FPU）
- 分支预测器
- 指令解码器

独立资源：
- 架构寄存器（每个逻辑线程一组）
- 重命名寄存器（部分独立）
- 重排序缓冲区（部分独立）

问题：
- 资源竞争可能降低性能
- 缓存污染
- TLB 抖动
```

**GPU 资源共享**：

```
共享资源（SM 级别）：
- L1 Cache / Shared Memory（128 KB，Hopper）
- Texture Cache
- Constant Cache
- 执行单元（CUDA Core、Tensor Core、SFU）
- Warp Scheduler

独立资源（Warp 级别）：
- 寄存器（从 Register File 分配）
- 程序计数器
- Warp 状态

独立资源（Block 级别）：
- Shared Memory（从 128 KB 池中分配）

优势：
- 大量线程可以有效隐藏延迟
- 零开销切换
- 高吞吐量
```

### 性能特性对比

| 特性 | CPU 超线程 | GPU 硬件多线程 |
|------|-----------|---------------|
| 线程数/核心 | 2 | 2048（Hopper SM）|
| 切换开销 | ~10 周期 | 0 周期 |
| 主要目标 | 提高核心利用率 | 隐藏内存延迟 |
| 性能提升 | 10-30% | 10-100 倍 |
| 适用场景 | 通用计算 | 大规模并行 |
| 单线程性能 | 高 | 低 |
| 吞吐量 | 中 | 极高 |
| 延迟 | 低 | 高 |
| 分支预测 | 复杂 | 简单/无 |
| 乱序执行 | 是 | 否 |

**示例：延迟隐藏效果**

```cpp
// CPU 代码（单线程）
for (int i = 0; i < n; i++) {
    float x = a[i];  // 缓存未命中，等待 ~200 周期
    float y = b[i];  // 缓存未命中，等待 ~200 周期
    c[i] = x + y;    // 计算，~4 周期
}
// 总时间 ≈ n × (200 + 200 + 4) = 404n 周期

// CPU 代码（超线程，2 线程）
// 线程 1 处理 i = 0, 2, 4, ...
// 线程 2 处理 i = 1, 3, 5, ...
// 总时间 ≈ (n/2) × 404 = 202n 周期
// 加速比 ≈ 2 倍

// GPU 代码（2048 线程/SM）
__global__ void gpu_add(float* a, float* b, float* c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        float x = a[tid];  // 2048 个线程同时发起访问
        float y = b[tid];  // 当一些线程等待时，其他线程执行
        c[tid] = x + y;
    }
}
// 通过大量线程隐藏延迟
// 总时间 ≈ (n / 2048) × 404 周期（理想情况）
// 加速比 ≈ 2048 倍（理论上）
```

## 本节小结

本节探讨了 Warp 调度和硬件多线程机制：

- **Warp Scheduler**：负责选择和发射 Warp 的指令
- **延迟隐藏**：通过大量 Warp 隐藏内存访问延迟
- **Occupancy**：活跃 Warp 数与最大 Warp 数的比率
- **GPU vs CPU 多线程**：零开销切换 vs 有开销切换

理解这些机制对于优化 GPU 程序性能至关重要。下一节我们将探讨 Thread Block 的执行与调度。

