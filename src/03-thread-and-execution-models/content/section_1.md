# 1. GPU 线程层次结构

理解 GPU 的线程层次结构是掌握 GPU 并行编程的第一步。与 CPU 的多线程模型不同，GPU 采用了一种高度结构化的线程组织方式，这种设计既反映了 GPU 的物理架构，也为程序员提供了灵活的并行编程抽象。

## 1.1 线程层次概览

GPU 的线程组织采用四层层次结构：**Thread（线程）→ Warp（线程束）→ Block（线程块）→ Grid（网格）**。每一层都有其特定的物理意义和编程语义。

### Thread（线程）：GPU 执行的最小单位

Thread 是 GPU 上执行的最小单位。每个线程执行相同的 kernel 函数，但操作不同的数据。与 CPU 线程不同，GPU 线程是极其轻量级的：

- **创建开销极低**：启动数百万个 GPU 线程的开销与启动几个 CPU 线程相当
- **上下文切换零开销**：GPU 线程之间的切换不需要保存和恢复上下文
- **资源占用小**：每个线程只占用少量寄存器和私有内存

但 GPU 线程也有其限制：

- **不能独立调度**：线程必须以 Warp 为单位执行
- **功能受限**：不支持动态内存分配、递归等复杂特性
- **同步范围有限**：只能在 Block 内同步，不能跨 Block 同步

### Warp（线程束）：32 个线程的执行组

Warp 是 GPU 调度和执行的基本单位，包含 32 个线程。这 32 个线程以 SIMT（Single Instruction, Multiple Threads）方式执行：

- **同步执行**：Warp 中的所有线程在同一时刻执行相同的指令
- **独立数据**：虽然执行相同指令，但每个线程操作不同的数据
- **硬件调度单位**：Warp Scheduler 以 Warp 为单位选择要执行的线程组

Warp 的大小（32）是硬件固定的，这个数字在所有 NVIDIA GPU 架构中都保持不变。理解 Warp 的概念对于优化 GPU 程序至关重要，因为：

- **Warp Divergence**：当 Warp 内线程执行不同代码路径时，性能会显著下降
- **内存合并**：同一 Warp 的线程访问连续内存时，可以合并为一次内存事务
- **Warp 级原语**：CUDA 提供了 Warp 级别的通信和同步原语

### Block（线程块）：线程的逻辑组织单位

Block 是程序员组织线程的基本单位。一个 Block 包含多个线程（通常是 128、256 或 512 个），这些线程可以：

- **共享内存**：Block 内的线程可以通过 Shared Memory 共享数据
- **同步执行**：使用 `__syncthreads()` 在 Block 内同步所有线程
- **协作计算**：通过共享内存和同步实现复杂的协作算法

Block 的大小由程序员指定，但受到硬件限制：

- **最大线程数**：Hopper H100 每个 Block 最多 1024 个线程
- **最大维度**：Block 可以是 1D、2D 或 3D，每个维度有最大值限制
- **资源限制**：Block 的数量受寄存器和 Shared Memory 使用量限制

### Grid（网格）：一次 Kernel 启动的所有线程块

Grid 是一次 Kernel 启动创建的所有 Block 的集合。Grid 定义了整个并行计算的规模：

- **全局并行**：Grid 中的所有 Block 可以在不同的 SM 上并行执行
- **独立执行**：Block 之间相互独立，不能直接通信（除非通过 Global Memory）
- **动态分配**：GPU 运行时动态将 Block 分配到可用的 SM 上

Grid 的大小也由程序员指定，理论上可以非常大：

- **最大 Block 数**：每个维度最多 2³¹-1 个 Block
- **实际限制**：受 GPU 的 SM 数量和内存容量限制

### 层次关系图解

```
Grid (网格)
├── Block (0,0)          ├── Block (0,1)          ├── Block (0,2)
│   ├── Warp 0           │   ├── Warp 0           │   ├── Warp 0
│   │   ├── Thread 0     │   │   ├── Thread 0     │   │   ├── Thread 0
│   │   ├── Thread 1     │   │   ├── Thread 1     │   │   ├── Thread 1
│   │   ├── ...          │   │   ├── ...          │   │   ├── ...
│   │   └── Thread 31    │   │   └── Thread 31    │   │   └── Thread 31
│   ├── Warp 1           │   ├── Warp 1           │   ├── Warp 1
│   │   ├── Thread 32    │   │   ├── Thread 32    │   │   ├── Thread 32
│   │   └── ...          │   │   └── ...          │   │   └── ...
│   └── ...              │   └── ...              │   └── ...
├── Block (1,0)          ├── Block (1,1)          └── ...
└── ...
```

## 1.2 线程索引与坐标系统

CUDA 提供了一组内置变量来帮助线程识别自己在层次结构中的位置。理解这些变量及其使用方法是编写正确 GPU 程序的基础。

### 内置变量

CUDA 提供以下内置变量（都是 `dim3` 类型）：

**Grid 级别：**
- `gridDim`：Grid 的维度（Block 的数量）
  - `gridDim.x`：x 维度的 Block 数量
  - `gridDim.y`：y 维度的 Block 数量
  - `gridDim.z`：z 维度的 Block 数量

**Block 级别：**
- `blockIdx`：当前 Block 在 Grid 中的索引
  - `blockIdx.x`：x 维度的 Block 索引（0 到 gridDim.x-1）
  - `blockIdx.y`：y 维度的 Block 索引
  - `blockIdx.z`：z 维度的 Block 索引

- `blockDim`：Block 的维度（Thread 的数量）
  - `blockDim.x`：x 维度的 Thread 数量
  - `blockDim.y`：y 维度的 Thread 数量
  - `blockDim.z`：z 维度的 Thread 数量

**Thread 级别：**
- `threadIdx`：当前 Thread 在 Block 中的索引
  - `threadIdx.x`：x 维度的 Thread 索引（0 到 blockDim.x-1）
  - `threadIdx.y`：y 维度的 Thread 索引
  - `threadIdx.z`：z 维度的 Thread 索引

**Warp 级别：**
- `warpSize`：Warp 的大小（常量 32）

### 一维、二维、三维线程组织

CUDA 支持 1D、2D 和 3D 的线程组织，选择哪种维度取决于数据的结构：

**一维组织**：适用于向量、序列等一维数据

```cpp
// Kernel 启动：1024 个 Block，每个 Block 256 个线程
kernel<<<1024, 256>>>(data, n);

// 在 kernel 内计算全局线程 ID
__global__ void kernel(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        data[tid] = data[tid] * 2.0f;
    }
}
```

**二维组织**：适用于矩阵、图像等二维数据

```cpp
// Kernel 启动：(32, 32) 个 Block，每个 Block (16, 16) 个线程
dim3 grid(32, 32);
dim3 block(16, 16);
kernel<<<grid, block>>>(matrix, width, height);

// 在 kernel 内计算二维索引
__global__ void kernel(float* matrix, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (col < width && row < height) {
        int idx = row * width + col;
        matrix[idx] = matrix[idx] * 2.0f;
    }
}
```

**三维组织**：适用于体数据、3D 网格等三维数据

```cpp
// Kernel 启动：(16, 16, 16) 个 Block，每个 Block (8, 8, 8) 个线程
dim3 grid(16, 16, 16);
dim3 block(8, 8, 8);
kernel<<<grid, block>>>(volume, width, height, depth);

// 在 kernel 内计算三维索引
__global__ void kernel(float* volume, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (x < width && y < height && z < depth) {
        int idx = z * (width * height) + y * width + x;
        volume[idx] = volume[idx] * 2.0f;
    }
}
```

### 全局线程 ID 的计算方法

计算全局线程 ID 是 GPU 编程中最常见的操作。根据维度不同，计算方法也不同：

**一维情况**：
```cpp
int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
```

**二维情况**：
```cpp
int global_col = blockIdx.x * blockDim.x + threadIdx.x;
int global_row = blockIdx.y * blockDim.y + threadIdx.y;
int global_tid = global_row * total_width + global_col;
```

**三维情况**：
```cpp
int global_x = blockIdx.x * blockDim.x + threadIdx.x;
int global_y = blockIdx.y * blockDim.y + threadIdx.y;
int global_z = blockIdx.z * blockDim.z + threadIdx.z;
int global_tid = global_z * (total_width * total_height) + 
                 global_y * total_width + 
                 global_x;
```

### 线程索引与数据映射的最佳实践

**1. 边界检查**：始终检查线程索引是否在有效范围内

```cpp
int tid = blockIdx.x * blockDim.x + threadIdx.x;
if (tid < n) {  // 边界检查
    // 安全访问 data[tid]
}
```

**2. 对齐访问**：确保线程索引与数据布局对齐，以实现内存合并

```cpp
// 好的模式：连续线程访问连续内存
int tid = blockIdx.x * blockDim.x + threadIdx.x;
float value = data[tid];  // 合并访问

// 坏的模式：跨步访问
int tid = blockIdx.x * blockDim.x + threadIdx.x;
float value = data[tid * stride];  // 可能无法合并
```

**3. 选择合适的维度**：根据数据结构选择线程组织方式

```cpp
// 对于行主序矩阵，使用二维组织
int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;
int idx = row * width + col;  // 行主序索引
```

**4. Warp 对齐**：Block 大小应该是 Warp 大小（32）的倍数

```cpp
// 好的 Block 大小：32, 64, 128, 256, 512, 1024
dim3 block(256);  // 256 = 8 * 32

// 避免的 Block 大小：不是 32 的倍数
dim3 block(100);  // 会浪费部分 Warp
```

## 1.3 线程层次与物理硬件的映射

理解线程层次如何映射到物理硬件，是优化 GPU 程序性能的关键。每一层抽象都对应特定的硬件组件和资源。

### Thread → CUDA Core：线程在 CUDA Core 上的执行

虽然我们常说"每个线程映射到一个 CUDA Core"，但这种说法并不完全准确。更准确的理解是：

**Warp 级别的执行**：
- 一个 Warp（32 个线程）在一个时钟周期内使用 32 个 CUDA Core
- 如果 SM 有 128 个 CUDA Core，理论上可以同时执行 4 个 Warp 的指令
- 但实际上，由于指令依赖和资源竞争，通常无法达到理论峰值

**时间复用**：
- SM 上可以驻留多个 Warp（Hopper 最多 64 个）
- 这些 Warp 通过时间复用共享 CUDA Core
- 当一个 Warp 等待内存访问时，Warp Scheduler 可以切换到另一个就绪的 Warp

**资源分配**：
- 每个线程分配一定数量的寄存器（从 Register File）
- 寄存器分配是静态的，在 Kernel 启动时确定
- 寄存器使用量直接影响 SM 上可以驻留的 Warp 数量

### Warp → Warp Scheduler：Warp 的调度单位

Warp 是 GPU 调度的基本单位，由 Warp Scheduler 管理：

**Hopper SM 的 Warp Scheduler**：
- 每个 SM 有 4 个 Warp Scheduler
- 每个 Scheduler 可以在每个时钟周期发射一个 Warp 的指令
- 理论上，SM 可以在一个时钟周期内发射 4 条指令（来自 4 个不同的 Warp）

**Warp 的状态**：
- **Eligible（合格）**：所有依赖都已满足，可以立即执行
- **Stalled（停顿）**：等待某些条件（如内存访问、同步屏障）
- **Selected（选中）**：被 Scheduler 选中，即将执行

**调度策略**：
- Greedy-Then-Oldest（GTO）：优先调度最近执行过的 Warp，以提高缓存命中率
- 如果没有最近执行过的 Warp 就绪，则调度最老的就绪 Warp

### Block → SM：Block 到 SM 的分配

Block 是资源分配的单位，整个 Block 被分配到一个 SM 上执行：

**分配过程**：
1. Kernel 启动时，GigaThread 引擎将 Block 分配到可用的 SM
2. 一旦分配，Block 就一直在该 SM 上执行，直到完成
3. Block 不会在 SM 之间迁移

**资源限制**：
每个 SM 可以同时驻留的 Block 数量受以下因素限制：

- **硬件限制**：Hopper SM 最多 32 个 Block
- **Warp 限制**：最多 64 个 Warp（每个 Block 的 Warp 数 = ⌈Block 大小 / 32⌉）
- **寄存器限制**：256 KB Register File 必须在所有活跃线程间共享
- **Shared Memory 限制**：最多 228 KB Shared Memory 必须在所有活跃 Block 间共享

**示例计算**：
假设一个 Block 有 256 个线程，每个线程使用 32 个寄存器，每个 Block 使用 48 KB Shared Memory：

```
Warp 数 = ⌈256 / 32⌉ = 8 个 Warp
寄存器使用 = 256 threads × 32 regs × 4 bytes = 32 KB

根据各项限制：
- 硬件限制：最多 32 个 Block
- Warp 限制：64 Warps / 8 Warps per Block = 8 个 Block
- 寄存器限制：256 KB / 32 KB = 8 个 Block
- Shared Memory 限制：228 KB / 48 KB = 4 个 Block

实际可驻留：min(32, 8, 8, 4) = 4 个 Block
```

### Grid → GPU：整个 GPU 的并行执行

Grid 定义了整个并行计算的规模，跨越整个 GPU：

**Block 的分配**：
- GigaThread 引擎负责将 Grid 中的 Block 分配到各个 SM
- 分配策略尽量实现负载均衡
- 当一个 SM 完成一个 Block 后，会从 Grid 中获取下一个未执行的 Block

**并发执行**：
- 如果 Grid 有 1000 个 Block，而 GPU 有 132 个 SM
- 初始时，每个 SM 可能分配到 7-8 个 Block
- 这些 Block 不会同时执行（受资源限制），而是按顺序执行
- 当一个 Block 完成后，SM 会获取下一个 Block

**可扩展性**：
- 相同的 Kernel 可以在不同规模的 GPU 上运行
- GPU 会根据可用的 SM 数量自动调整并行度
- 这种设计使得 GPU 程序具有良好的可移植性

### 映射关系的性能影响

理解映射关系对性能优化至关重要：

**1. Occupancy（占用率）**：
- 定义：活跃 Warp 数 / 最大 Warp 数
- 高 Occupancy 有助于隐藏内存延迟
- 但并非越高越好，需要根据 Kernel 特性权衡

**2. 资源利用率**：
- 寄存器使用过多会降低 Occupancy
- Shared Memory 使用过多也会降低 Occupancy
- 需要在资源使用和 Occupancy 之间找到平衡

**3. Warp 执行效率**：
- Warp Divergence 会降低执行效率
- 内存访问模式影响带宽利用率
- 指令混合影响计算吞吐量

**4. 负载均衡**：
- Block 大小影响负载均衡
- 太小的 Block 可能导致某些 SM 空闲
- 太大的 Block 可能导致资源浪费

## 本节小结

本节介绍了 GPU 的线程层次结构，包括 Thread、Warp、Block、Grid 四个层次。我们了解到：

- **Thread** 是执行的最小单位，极其轻量级
- **Warp** 是调度的基本单位，包含 32 个线程
- **Block** 是资源分配和同步的单位
- **Grid** 定义了整个并行计算的规模

我们还学习了如何使用内置变量计算线程索引，以及线程层次如何映射到物理硬件。理解这些概念是编写高效 GPU 程序的基础。

**下一节预告**：我们将深入探讨 SIMT 执行模型，理解 Warp 如何在硬件上执行，以及 Warp Divergence 的成因和影响。

