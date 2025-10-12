# 2. Hopper SM 内部结构

## 2.1 SM 的整体架构

Streaming Multiprocessor (SM) 是 GPU 的核心计算单元，所有的线程都在 SM 上执行。H100 GPU 包含 132 个 SM，每个 SM 都是一个完整的、独立的处理器，拥有自己的计算单元、寄存器文件、共享内存和调度器。

### SM 的层次结构

一个 Hopper SM 由以下主要组件构成：

```
SM (Streaming Multiprocessor)
├── 4 个 Processing Block
│   ├── 每个 Processing Block 包含：
│   │   ├── 32 个 FP32 CUDA Core
│   │   ├── 16 个 FP64 CUDA Core
│   │   ├── 16 个 INT32 Core
│   │   ├── 1 个 Tensor Core (第 4 代)
│   │   ├── 1 个 Warp Scheduler
│   │   ├── 1 个 Dispatch Unit
│   │   └── 64 KB Register File
│   └── ...
├── 228 KB Shared Memory / L1 Cache
├── 256 KB L1/Texture Cache (与 Shared Memory 共享)
├── 4 个 Load/Store Unit (LSU)
├── 4 个 Special Function Unit (SFU)
├── 4 个 Tensor Memory Accelerator (TMA) Unit
└── Instruction Cache
```

### Processing Block 的设计

Hopper SM 采用了 **4 个 Processing Block** 的设计，这是相比 Ampere 的一个重要改进。每个 Processing Block 是一个相对独立的执行单元，包含：

- **1 个 Warp Scheduler**：负责从就绪的 Warp 中选择指令发射
- **1 个 Dispatch Unit**：将指令分发到相应的执行单元
- **32 个 FP32 CUDA Core**：单精度浮点运算单元
- **16 个 FP64 CUDA Core**：双精度浮点运算单元
- **16 个 INT32 Core**：32 位整数运算单元
- **1 个 Tensor Core**：矩阵乘累加专用单元
- **64 KB Register File**：存储线程的寄存器数据

这种设计的优势在于：

1. **更高的并行度**：4 个 Processing Block 可以同时执行 4 个 Warp 的指令
2. **更好的资源利用率**：每个 Block 独立调度，减少资源冲突
3. **更灵活的负载均衡**：不同 Block 可以执行不同类型的指令

### SM 的资源配置

每个 Hopper SM 的资源配置如下：

| 资源类型 | 数量 | 说明 |
|---------|------|------|
| CUDA Core (FP32) | 128 | 32 per Processing Block |
| CUDA Core (FP64) | 64 | 16 per Processing Block |
| INT32 Core | 64 | 16 per Processing Block |
| Tensor Core | 4 | 1 per Processing Block |
| Warp Scheduler | 4 | 1 per Processing Block |
| Dispatch Unit | 4 | 1 per Processing Block |
| Register File | 256 KB | 64 KB per Processing Block |
| Shared Memory | 228 KB | 可配置 |
| L1/Texture Cache | 256 KB | 与 Shared Memory 共享 |
| Load/Store Unit | 4 | 内存访问单元 |
| Special Function Unit | 4 | 特殊函数计算 |
| TMA Unit | 4 | Tensor Memory Accelerator |

---

## 2.2 计算单元详解

### CUDA Core

Hopper SM 包含 **128 个 FP32 CUDA Core**，相比 Ampere A100 的 64 个 FP32 Core 翻倍。这是 Hopper 架构的一个重大改进，使得单精度浮点性能大幅提升。

**CUDA Core 的功能**：
- **FP32 运算**：单精度浮点加法、乘法、乘加 (FMA)
- **FP16 运算**：半精度浮点运算 (通过 CUDA Core 或 Tensor Core)
- **INT32 运算**：32 位整数加法、乘法、位运算
- **逻辑运算**：比较、选择、位操作

**FP32 吞吐量计算**：
```
每个 SM 的 FP32 吞吐量 = 128 CUDA Core × 2 FMA/cycle × SM 频率
H100 的 FP32 峰值性能 = 132 SM × 128 Core × 2 FMA/cycle × 1.98 GHz
                      ≈ 67 TFLOPS
```

**FP64 CUDA Core**：
- 每个 SM 有 64 个 FP64 CUDA Core
- 支持双精度浮点运算
- FP64 吞吐量是 FP32 的一半（标准配置）

### Tensor Core

每个 Hopper SM 包含 **4 个第 4 代 Tensor Core**，这是 Hopper 架构最重要的计算单元之一。

**Tensor Core 的核心功能**：
- **矩阵乘累加 (MMA)**：D = A × B + C
- **支持多种数据类型**：FP8, FP16, BF16, TF32, FP64, INT8
- **硬件稀疏加速**：2:4 结构化稀疏
- **Transformer Engine**：自动 FP8/FP16 混合精度

**Tensor Core 的工作原理**（以 FP16 为例）：
```
输入矩阵 A: 16×16 (FP16)
输入矩阵 B: 16×16 (FP16)
累加器 C:   16×16 (FP32)
输出矩阵 D: 16×16 (FP32)

操作: D = A × B + C
每个 Tensor Core 每周期可以完成一次 16×16×16 的矩阵乘累加
```

**FP16 Tensor Core 吞吐量计算**：
```
每个 Tensor Core 的吞吐量 = 16×16×16×2 FMA/cycle = 8192 FMA/cycle
每个 SM 的吞吐量 = 4 Tensor Core × 8192 FMA/cycle = 32768 FMA/cycle
H100 的 FP16 峰值性能 = 132 SM × 32768 FMA/cycle × 1.98 GHz
                      ≈ 2000 TFLOPS (含稀疏加速)
```

### Special Function Unit (SFU)

每个 SM 有 4 个 SFU，用于计算特殊数学函数：

- **超越函数**：sin, cos, tan, exp, log
- **倒数**：1/x, 1/sqrt(x)
- **插值**：纹理采样中的插值计算

SFU 的吞吐量通常低于 CUDA Core，因此在编写 Kernel 时应尽量避免频繁调用特殊函数。

### Load/Store Unit (LSU)

每个 SM 有 4 个 LSU，负责内存访问操作：

- **全局内存访问**：读写 HBM3 内存
- **共享内存访问**：读写 Shared Memory
- **常量内存访问**：读取常量缓存
- **纹理内存访问**：纹理采样

LSU 支持多种内存访问模式：
- **合并访问 (Coalesced Access)**：多个线程访问连续地址
- **非合并访问 (Non-coalesced Access)**：多个线程访问分散地址
- **原子操作 (Atomic Operations)**：原子加、原子比较交换等

---

## 2.3 内存子系统

### Shared Memory

Hopper SM 的 Shared Memory 容量为 **228 KB**，相比 Ampere A100 的 164 KB 增加了 39%。

**Shared Memory 的特点**：
- **低延迟**：访问延迟约为全局内存的 1/100
- **高带宽**：带宽远高于全局内存
- **可配置**：可以在 Shared Memory 和 L1 Cache 之间动态分配
- **Bank 结构**：32 个 Bank，每个 Bank 4 字节宽

**Shared Memory 配置选项**：

Hopper 支持以下 Shared Memory 配置：

| 配置 | Shared Memory | L1 Cache | 适用场景 |
|------|--------------|----------|---------|
| 0 KB | 0 KB | 256 KB | 不使用 Shared Memory |
| 8 KB | 8 KB | 248 KB | 极少使用 Shared Memory |
| 16 KB | 16 KB | 240 KB | 少量使用 Shared Memory |
| 32 KB | 32 KB | 224 KB | 中等使用 Shared Memory |
| 64 KB | 64 KB | 192 KB | 较多使用 Shared Memory |
| 100 KB | 100 KB | 156 KB | 大量使用 Shared Memory |
| 132 KB | 132 KB | 124 KB | 非常多使用 Shared Memory |
| 164 KB | 164 KB | 92 KB | 极多使用 Shared Memory |
| 228 KB | 228 KB | 28 KB | 最大 Shared Memory |

**配置 Shared Memory 的方法**：
```cuda
// 在 Kernel 中配置
__global__ void __launch_bounds__(1024, 2) 
void my_kernel(...) {
    // Kernel 代码
}

// 在 Host 代码中配置
cudaFuncSetAttribute(my_kernel, 
                     cudaFuncAttributeMaxDynamicSharedMemorySize, 
                     228 * 1024);
```

**Bank Conflict**：

Shared Memory 被组织成 32 个 Bank，每个 Bank 宽度为 4 字节。如果一个 Warp 中的多个线程同时访问同一个 Bank 的不同地址，就会发生 Bank Conflict，导致访问串行化。

```cuda
// 无 Bank Conflict 的访问模式
__shared__ float data[32];
float value = data[threadIdx.x];  // 每个线程访问不同的 Bank

// 有 Bank Conflict 的访问模式
__shared__ float data[32][32];
float value = data[0][threadIdx.x];  // 所有线程访问同一列，可能冲突
```

### L1/Texture Cache

Hopper SM 的 L1/Texture Cache 与 Shared Memory 共享 256 KB 的片上存储空间。

**L1 Cache 的功能**：
- **全局内存缓存**：缓存全局内存的读取数据
- **局部内存缓存**：缓存寄存器溢出到局部内存的数据
- **常量内存缓存**：缓存常量内存数据

**Texture Cache 的功能**：
- **纹理采样**：支持 1D、2D、3D 纹理
- **插值**：线性插值、双线性插值、三线性插值
- **边界处理**：Clamp、Wrap、Mirror 等边界模式

### Register File

每个 Hopper SM 有 **256 KB Register File**，分布在 4 个 Processing Block 中，每个 Block 64 KB。

**Register File 的特点**：
- **最快的存储**：访问延迟最低
- **线程私有**：每个线程有自己的寄存器
- **数量限制**：每个线程最多 255 个 32-bit 寄存器

**寄存器使用对占用率的影响**：

寄存器是限制 SM 占用率的关键因素之一。每个 SM 有 65,536 个 32-bit 寄存器，如果每个线程使用过多寄存器，会导致 SM 上能同时运行的线程数减少。

```
最大线程数 = min(
    2048,  // SM 的最大线程数
    65536 / (每个线程的寄存器数),
    Shared Memory 限制的线程数
)
```

**示例**：
```cuda
// 查询 Kernel 的寄存器使用情况
cudaFuncAttributes attr;
cudaFuncGetAttributes(&attr, my_kernel);
printf("Registers per thread: %d\n", attr.numRegs);
```

---

## 2.4 Warp Scheduler 的改进

### Warp Scheduler 的基本概念

Warp Scheduler 负责从就绪的 Warp 中选择指令并发射到执行单元。Hopper SM 有 **4 个 Warp Scheduler**，每个 Processing Block 一个。

**Warp Scheduler 的工作流程**：
1. **选择就绪的 Warp**：检查哪些 Warp 的下一条指令可以执行
2. **检查资源可用性**：确认所需的执行单元是否空闲
3. **发射指令**：将指令发送到相应的执行单元
4. **更新状态**：更新 Warp 的程序计数器和状态

### Hopper 的调度改进

相比 Ampere，Hopper 的 Warp Scheduler 有以下改进：

**1. 更高的指令发射带宽**

每个 Warp Scheduler 每周期可以发射更多指令，提高了指令级并行度 (ILP)。

**2. 更智能的调度策略**

Hopper 的调度器可以更好地处理以下情况：
- **长延迟操作**：内存访问、Tensor Core 操作
- **依赖关系**：数据依赖、控制依赖
- **资源冲突**：多个 Warp 竞争同一资源

**3. 与 TMA 的协同**

Warp Scheduler 可以与 TMA 协同工作，在 TMA 进行数据传输时，调度其他 Warp 执行计算，实现计算和数据传输的重叠。

### Warp 的执行模型

**Warp 的基本概念**：
- 一个 Warp 包含 32 个线程
- Warp 是 SM 调度的基本单位
- Warp 中的所有线程执行相同的指令 (SIMT 模型)

**Warp 的状态**：
- **Active**：正在执行
- **Stalled**：等待资源（内存、执行单元等）
- **Eligible**：就绪，等待调度
- **Completed**：已完成

**Warp 占用率 (Occupancy)**：

占用率是指 SM 上实际活跃的 Warp 数与最大 Warp 数的比值。

```
占用率 = 活跃 Warp 数 / 最大 Warp 数 (64)
```

高占用率通常（但不总是）意味着更好的性能，因为：
- 更多的 Warp 可以隐藏内存延迟
- 更好的资源利用率

但高占用率也可能导致：
- 寄存器和 Shared Memory 资源紧张
- 缓存压力增大

**优化占用率的方法**：
```cuda
// 1. 减少寄存器使用
__global__ void __launch_bounds__(256, 4)  // 每个 Block 256 线程，最少 4 个 Block
void my_kernel(...) {
    // ...
}

// 2. 减少 Shared Memory 使用
__shared__ float smem[1024];  // 避免过大的 Shared Memory

// 3. 调整 Block 大小
dim3 block(256);  // 256 的倍数通常是好的选择
dim3 grid((N + 255) / 256);
my_kernel<<<grid, block>>>(...);
```

### 指令发射和执行流水线

Hopper SM 的指令执行采用深度流水线架构，理解这一点对于优化性能至关重要。

**指令发射流程**：

```
1. 指令缓存 (I-Cache) 获取指令
   ↓
2. Warp Scheduler 选择就绪的 Warp
   ↓
3. 检查操作数依赖和资源可用性
   ↓
4. Dispatch Unit 发射指令到执行单元
   ↓
5. 执行单元执行指令
   ↓
6. 结果写回 Register File
```

**双发射 (Dual Issue)**：

Hopper SM 支持双发射，即一个 Warp Scheduler 可以在同一周期发射两条独立的指令：

```cuda
// 可以双发射的指令对示例
float a = b + c;        // FP32 加法
int idx = threadIdx.x;  // INT32 操作

// 这两条指令可以在同一周期发射到不同的执行单元
```

**延迟隐藏 (Latency Hiding)**：

SM 通过在多个 Warp 之间切换来隐藏指令延迟：

```
典型指令延迟:
- 算术指令: 4-8 cycles
- 全局内存访问: 200-400 cycles
- Shared Memory 访问: 20-30 cycles
- Tensor Core 操作: 8-16 cycles

需要的 Warp 数量来隐藏延迟:
活跃 Warp 数 = 延迟 / (指令间隔 × Warp Scheduler 数)

例如，隐藏 400 cycle 的全局内存延迟:
活跃 Warp 数 = 400 / (1 × 4) = 100 Warps

但 SM 最多支持 64 个 Warp，因此需要:
1. 提高指令级并行度 (ILP)
2. 使用 Shared Memory 减少全局内存访问
3. 使用异步操作重叠计算和数据传输
```

### SM 的资源分配策略

Hopper SM 采用动态资源分配策略，在运行时根据 Kernel 需求分配资源。

**资源分配优先级**：

1. **Register File**：优先满足寄存器需求
2. **Shared Memory**：根据配置分配
3. **Warp Slots**：最多 64 个 Warp
4. **Barrier**：最多 32 个 Barrier per SM

**资源限制示例**：

```cuda
// 示例 Kernel 的资源需求
__global__ void resource_intensive_kernel(...) {
    __shared__ float smem[48 * 1024];  // 48 KB Shared Memory

    // 假设每个线程使用 64 个寄存器
    // 每个 Block 256 线程
    // 寄存器需求: 256 × 64 = 16,384 个寄存器
}

// 资源限制分析:
// 1. Shared Memory 限制:
//    228 KB / 48 KB = 4.75 → 最多 4 个 Block
//
// 2. Register File 限制:
//    65,536 / 16,384 = 4 → 最多 4 个 Block
//
// 3. Warp 限制:
//    64 Warps / (256/32) = 8 → 最多 8 个 Block
//
// 最终: 最多 4 个 Block (受 Shared Memory 和 Register 限制)
```

**优化建议**：

```cuda
// 1. 使用 cudaOccupancyMaxActiveBlocksPerMultiprocessor 查询占用率
int numBlocks;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &numBlocks,
    my_kernel,
    blockSize,
    dynamicSMemSize
);

printf("Max active blocks per SM: %d\n", numBlocks);

// 2. 使用 __launch_bounds__ 提示编译器
__global__ void __launch_bounds__(256, 4)  // 256 threads, min 4 blocks
optimized_kernel(...) {
    // 编译器会尝试限制寄存器使用以达到目标占用率
}

// 3. 动态调整 Shared Memory 配置
cudaFuncSetAttribute(
    my_kernel,
    cudaFuncAttributeMaxDynamicSharedMemorySize,
    96 * 1024  // 96 KB
);
```

---

**本节小结**

Hopper SM 的内部结构体现了 NVIDIA 在计算效率和灵活性之间的精心平衡。通过 4 个 Processing Block 的设计，Hopper SM 实现了更高的并行度和资源利用率。128 个 FP32 CUDA Core 和 4 个第 4 代 Tensor Core 的组合，使得 H100 在传统计算和 AI 加速方面都有出色的表现。228 KB 的 Shared Memory 和灵活的配置选项，为各种应用提供了充足的片上存储空间。在下一节中，我们将深入探讨第 4 代 Tensor Core 的工作原理和性能特性。

