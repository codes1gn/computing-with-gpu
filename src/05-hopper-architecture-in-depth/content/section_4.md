# 4. Hopper 新硬件特性概览

Hopper 架构引入了多项革命性的硬件特性，这些特性不仅提升了性能，还改变了 GPU 编程的方式。本节将概览这些新特性，为后续章节的深入讲解打下基础。

## 4.1 TMA (Tensor Memory Accelerator)

### TMA 的设计动机

在传统的 GPU 编程中，数据传输通常由 CUDA Core 执行，这带来了几个问题：

1. **线程开销大**：需要大量线程来管理数据传输
2. **带宽利用率低**：难以达到理论峰值带宽
3. **编程复杂**：需要手动处理边界条件、填充等
4. **计算资源浪费**：CUDA Core 被用于数据搬运而非计算

TMA 是 Hopper 架构引入的专用硬件单元，专门负责多维张量的数据传输，解决了上述问题。

### TMA 的核心功能

**1. 多维张量传输**

TMA 原生支持 1D 到 5D 的张量传输，无需手动计算地址偏移。

```cuda
// 传统方法：手动计算 2D 张量的地址
__global__ void manual_copy(float *dst, float *src, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        dst[y * width + x] = src[y * width + x];
    }
}

// TMA 方法：硬件自动处理多维索引
// （简化示例，实际 API 更复杂）
cudaTensorMapEncode(&tensor_map, src, dims, strides, ...);
tma_load_2d(dst, tensor_map, x_offset, y_offset);
```

**2. 异步操作**

TMA 操作是异步的，可以与 Tensor Core 计算重叠，实现计算和数据传输的流水线化。

```
时间线:
t0: TMA 加载 Tile 0 到 Shared Memory
t1: TMA 加载 Tile 1 | Tensor Core 计算 Tile 0
t2: TMA 加载 Tile 2 | Tensor Core 计算 Tile 1
t3: TMA 加载 Tile 3 | Tensor Core 计算 Tile 2
...
```

**3. 自动边界处理**

TMA 可以自动处理张量边界，支持多种填充模式（零填充、边界复制等）。

**4. 高带宽利用率**

TMA 可以接近理论峰值带宽，远高于传统的 CUDA Core 数据传输。

### TMA 的使用场景

- **GEMM (矩阵乘法)**：高效加载矩阵 Tile
- **Convolution (卷积)**：加载多维特征图和卷积核
- **Attention (注意力机制)**：加载 Q, K, V 矩阵
- **任何需要规则数据传输的场景**

### TMA 的限制

- **只支持规则访问模式**：不适合随机访问
- **需要预先配置 Tensor Map**：有一定的设置开销
- **仅支持 Hopper 及更新架构**：不向后兼容

---

## 4.2 Thread Block Cluster

### Cluster 的概念

Thread Block Cluster 是 Hopper 引入的新线程层次，位于 Grid 和 Block 之间。

**传统线程层次 (Ampere 及之前)**：
```
Grid
└── Block (CTA)
    └── Warp
        └── Thread
```

**新线程层次 (Hopper)**：
```
Grid
└── Cluster
    └── Block (CTA)
        └── Warp
            └── Thread
```

### Cluster 的特性

**1. 物理局部性**

一个 Cluster 内的所有 CTA 被调度到物理上相邻的 SM 上执行，这带来了几个优势：

- **更快的通信**：相邻 SM 之间的通信延迟更低
- **更好的缓存局部性**：共享 L2 Cache 的一部分
- **硬件同步支持**：Cluster 内的 CTA 可以高效同步

**2. Cluster 大小**

一个 Cluster 最多包含 **8 个 CTA**，可以配置为不同的形状：

```cuda
// 1D Cluster: 8 个 CTA
__global__ void __cluster_dims__(8, 1, 1) kernel(...) { }

// 2D Cluster: 2×4 = 8 个 CTA
__global__ void __cluster_dims__(2, 4, 1) kernel(...) { }

// 3D Cluster: 2×2×2 = 8 个 CTA
__global__ void __cluster_dims__(2, 2, 2) kernel(...) { }
```

**3. Cluster 内的协作**

Cluster 提供了新的协作原语：

```cuda
// 获取 Cluster 信息
unsigned int cluster_rank = cluster::this_cluster().rank();
unsigned int cluster_size = cluster::this_cluster().size();

// Cluster 内同步
cluster::sync();

// Cluster 内的 Barrier
cluster::barrier_arrive();
cluster::barrier_wait();
```

### Cluster 的应用场景

- **大规模 GEMM**：多个 CTA 协同计算大矩阵
- **3D 卷积**：多个 CTA 处理相邻的 3D Tile
- **图算法**：多个 CTA 协同处理图的不同部分

---

## 4.3 Distributed Shared Memory

### Distributed Shared Memory 的概念

Distributed Shared Memory (分布式共享内存) 允许 Cluster 内的 CTA 访问彼此的 Shared Memory。

**传统 Shared Memory (Ampere 及之前)**：
```
CTA 0: Shared Memory 0 (只能被 CTA 0 访问)
CTA 1: Shared Memory 1 (只能被 CTA 1 访问)
CTA 2: Shared Memory 2 (只能被 CTA 2 访问)
```

**Distributed Shared Memory (Hopper)**：
```
Cluster:
├── CTA 0: Shared Memory 0 (可被 Cluster 内所有 CTA 访问)
├── CTA 1: Shared Memory 1 (可被 Cluster 内所有 CTA 访问)
└── CTA 2: Shared Memory 2 (可被 Cluster 内所有 CTA 访问)
```

### Distributed Shared Memory 的使用

**1. 声明 Distributed Shared Memory**

```cuda
// 普通 Shared Memory
__shared__ float smem[1024];

// Distributed Shared Memory (可被 Cluster 内其他 CTA 访问)
__shared__ __cluster__ float dsmem[1024];
```

**2. 访问其他 CTA 的 Shared Memory**

```cuda
__global__ void __cluster_dims__(4, 1, 1) kernel(...) {
    __shared__ __cluster__ float dsmem[1024];
    
    // 访问本 CTA 的 Shared Memory
    float local_value = dsmem[threadIdx.x];
    
    // 访问 Cluster 内其他 CTA 的 Shared Memory
    unsigned int target_cta = (cluster::this_cluster().rank() + 1) % 4;
    float remote_value = cluster::map_shared_rank(&dsmem[threadIdx.x], target_cta);
}
```

**3. 同步要求**

访问 Distributed Shared Memory 需要适当的同步：

```cuda
// 写入本地 Shared Memory
dsmem[threadIdx.x] = value;

// 同步 Cluster，确保所有 CTA 都写入完成
cluster::sync();

// 读取其他 CTA 的 Shared Memory
float remote_value = cluster::map_shared_rank(&dsmem[0], target_cta);
```

### Distributed Shared Memory 的性能

- **访问延迟**：远程访问比本地访问慢，但比全局内存快得多
- **带宽**：受 SM 间互联带宽限制
- **适用场景**：需要跨 CTA 共享数据，但数据量不大的情况

---

## 4.4 Warp Group

### Warp Group 的定义

Warp Group 是 Hopper 引入的新协作单位，由 **4 个连续的 Warp** 组成，共 **128 个线程**。

**线程协作层次**：
```
Cluster (最多 8 个 CTA)
└── CTA / Block (最多 1024 个线程)
    └── Warp Group (128 个线程) ← 新增
        └── Warp (32 个线程)
            └── Thread
```

### Warp Group 的特性

**1. 更大的协作单位**

Warp Group 提供了比 Warp 更大的协作单位，适合需要更多线程协同的操作。

```cuda
// Warp 级别的操作 (32 个线程)
__syncwarp();

// Warp Group 级别的操作 (128 个线程)
__syncwarp_group();
```

**2. Warp Group MMA**

Warp Group 可以执行更大规模的矩阵乘法：

```cuda
// 传统 WMMA: 一个 Warp 计算 16×16×16
wmma::mma_sync(d_frag, a_frag, b_frag, c_frag);

// Warp Group MMA: 4 个 Warp 协同计算更大的矩阵
// (具体 API 可能不同，这里是概念示例)
warpgroup::mma_sync(d_frag, a_frag, b_frag, c_frag);
```

**3. Warp Group Barrier**

Warp Group 提供了专用的 Barrier 原语：

```cuda
// Warp Group 内的 Barrier
__barrier_sync_warpgroup();
```

### Warp Group 的应用

- **大规模矩阵运算**：多个 Warp 协同计算
- **复杂的 Reduction 操作**：需要更多线程参与
- **数据重排**：跨 Warp 的数据交换

---

## 4.5 Asynchronous Barrier

### Asynchronous Barrier 的概念

Asynchronous Barrier (异步屏障) 是 Hopper 引入的硬件加速同步原语，支持更复杂的同步模式。

**传统同步 (Ampere 及之前)**：
```cuda
// Block 级别同步
__syncthreads();

// Warp 级别同步
__syncwarp();
```

**Asynchronous Barrier (Hopper)**：
```cuda
// 创建 Barrier
__shared__ cuda::barrier<cuda::thread_scope_block> barrier;

// 初始化 Barrier (期望 256 个线程到达)
if (threadIdx.x == 0) {
    init(&barrier, 256);
}
__syncthreads();

// 异步到达 Barrier
barrier.arrive();

// 继续执行其他工作
do_other_work();

// 等待 Barrier
barrier.wait();
```

### Transaction-based 同步

Asynchronous Barrier 支持基于事务的同步，特别适合与 TMA 配合使用。

**TMA + Asynchronous Barrier 的典型模式**：

```cuda
__shared__ cuda::barrier<cuda::thread_scope_block> barrier;
__shared__ float smem[TILE_SIZE];

// 初始化 Barrier，期望 1 个 TMA 事务完成
if (threadIdx.x == 0) {
    init(&barrier, 1);  // 1 个 TMA 事务
}
__syncthreads();

// 发起 TMA 加载，并关联到 Barrier
if (threadIdx.x == 0) {
    tma_load_async(smem, global_mem, &barrier);
}

// 其他线程可以继续执行其他工作
do_other_work();

// 等待 TMA 完成
barrier.wait();

// 现在可以安全地使用 smem 中的数据
process_data(smem);
```

### Asynchronous Barrier 的优势

1. **减少同步开销**：硬件加速，比软件同步快
2. **支持异步操作**：可以在等待期间执行其他工作
3. **与 TMA 协同**：专为 TMA 设计的同步机制
4. **更灵活的同步模式**：支持部分线程同步

---

## 4.6 其他硬件改进

### DPX 指令

DPX (Dynamic Programming Accelerator) 是 Hopper 引入的专用指令，用于加速动态规划算法。

**DPX 的应用场景**：
- **基因组学**：序列比对 (Smith-Waterman, Needleman-Wunsch)
- **量子化学**：路径积分计算
- **图算法**：最短路径、最长公共子序列

**DPX 的性能提升**：
- 相比传统实现，DPX 可以提升 **7-10 倍**性能
- 特别适合需要大量动态规划的科学计算应用

### FP32 吞吐量翻倍

Hopper 的 FP32 吞吐量相比 Ampere 翻倍，从 19.5 TFLOPS 提升到 67 TFLOPS。

**实现方式**：
- CUDA Core 数量翻倍：从 64 个/SM 增加到 128 个/SM
- 更高的时钟频率

**影响**：
- 传统 HPC 应用性能提升
- 不使用 Tensor Core 的 AI 应用也能受益

### NVLink 4.0

NVLink 4.0 是 Hopper 的 GPU 间互联技术，相比 NVLink 3.0 有显著提升。

**NVLink 4.0 规格**：
- **每个链路带宽**：25 GB/s (双向)
- **链路数量**：18 个
- **总带宽**：900 GB/s (双向)
- **相比 NVLink 3.0**：提升 50%

**NVLink Switch System**：

NVLink Switch System 是基于 NVLink 4.0 的新互联架构，支持更大规模的 GPU 集群。

```
传统 NVLink (点对点):
GPU 0 ←→ GPU 1 ←→ GPU 2 ←→ GPU 3
(最多 8 个 GPU 全连接)

NVLink Switch System:
        NVSwitch
       /  |  |  \
      /   |  |   \
   GPU0 GPU1 ... GPU255
(最多 256 个 GPU 全连接)
```

**NVLink Switch System 的优势**：
- **更大规模**：支持最多 256 个 GPU
- **全连接拓扑**：任意两个 GPU 之间都有直接连接
- **更高带宽**：总带宽 57.6 TB/s (all-to-all)
- **更低延迟**：减少多跳通信

### PCIe Gen 5.0

Hopper 支持 PCIe Gen 5.0，相比 Gen 4.0 带宽翻倍。

**PCIe 代际对比**：

| PCIe 版本 | 单向带宽 (x16) | 双向带宽 (x16) | 代表架构 |
|----------|---------------|---------------|---------|
| Gen 3.0 | 16 GB/s | 32 GB/s | Pascal, Volta |
| Gen 4.0 | 32 GB/s | 64 GB/s | Ampere |
| Gen 5.0 | 64 GB/s | 128 GB/s | Hopper |

**影响**：
- CPU-GPU 数据传输更快
- 多 GPU 系统（非 NVLink）性能提升
- 存储访问加速

### HBM3 内存

Hopper 采用 HBM3 (High Bandwidth Memory 3) 内存，相比 Ampere 的 HBM2e 有显著提升。

**HBM3 vs HBM2e**：

| 规格 | HBM3 (H100) | HBM2e (A100) | 提升 |
|------|-------------|--------------|------|
| 容量 | 80 GB | 80 GB | - |
| 带宽 | 3.35 TB/s | 1.935 TB/s | +93% |
| 堆栈数 | 5 | 5 | - |
| 每堆栈容量 | 16 GB | 16 GB | - |
| 每堆栈带宽 | 670 GB/s | 387 GB/s | +93% |

**HBM3 的优势**：
- **更高带宽**：支持更大的模型和更快的训练
- **更低功耗**：相同带宽下功耗更低
- **更好的可扩展性**：为未来更大容量做准备

### Inline Compression (内联压缩)

Inline Compression (ILC) 是 Hopper 引入的新特性，允许 CUDA 计算 Kernel 自动压缩全局内存数据。

**工作原理**：

```
未压缩数据流:
CPU/GPU → [数据] → HBM3 → [数据] → L2 Cache → SM

压缩数据流:
CPU/GPU → [数据] → 压缩器 → [压缩数据] → HBM3 → [压缩数据] → 解压器 → L2 Cache → SM
                                    ↓
                            节省带宽 (2-4x)
```

**核心特性**：

1. **自动压缩**：硬件自动选择最佳压缩算法
2. **透明操作**：对应用程序透明，无需修改代码
3. **带宽提升**：有效带宽可提升 2-4 倍
4. **零开销**：压缩/解压由专用硬件完成

**使用方法**：

```cuda
// 检查设备是否支持压缩
int compressionAvailable;
cuDeviceGetAttribute(&compressionAvailable,
    CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED,
    currentDevice);

if (compressionAvailable) {
    // 创建可压缩内存分配
    CUmemGenericAllocationHandle allocationHandle;
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = currentDevice;
    prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;

    cuMemCreate(&allocationHandle, size, &prop, 0);
}
```

**适用场景**：
- 稀疏数据（大量零值）
- 重复模式数据
- 低熵数据（如量化后的权重）

**限制**：
- 不减少内存占用（只减少带宽需求）
- 压缩效果取决于数据模式
- 需要使用 CUDA Driver API

**性能影响**：

```
假设数据可压缩 4:1:
- 有效带宽: 3.35 TB/s × 4 = 13.4 TB/s
- 延迟: 略有增加（压缩/解压开销）
- 适合带宽受限的应用
```

---

**本节小结**

Hopper 架构引入的新硬件特性代表了 GPU 架构设计的重大创新。TMA 专用硬件大幅简化了数据传输，Thread Block Cluster 和 Distributed Shared Memory 提供了新的协作模式，Warp Group 和 Asynchronous Barrier 增强了同步能力，DPX 指令加速了特定算法。这些特性不仅提升了性能，还为 GPU 编程带来了新的可能性。在后续章节（Chapter 06-08, 16-21）中，我们将深入探讨这些特性的编程接口和优化技巧。

