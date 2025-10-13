# 1. GPU 内存层次结构

GPU 的内存系统是一个复杂的多层次结构，理解这个层次结构对于编写高性能 GPU 程序至关重要。与 CPU 不同，GPU 的内存系统是为大规模并行访问而设计的，每一层都有其独特的物理特性、访问延迟和使用场景。

## 1.1 内存层次概览

### GPU 内存的五层结构

GPU 的内存系统从快到慢、从小到大分为五个层次：

```
Register File (寄存器文件)
    ↓ 最快，容量最小，每个线程私有
Shared Memory (共享内存)
    ↓ 很快，容量小，Block 内共享
L1 Cache (一级缓存)
    ↓ 快，容量中等，SM 内共享
L2 Cache (二级缓存)
    ↓ 较快，容量较大，全局共享
Global Memory (全局内存 / HBM)
    ↓ 慢，容量最大，所有线程可访问
```

### Hopper H100 内存规格对比

| 内存层次 | 容量 | 带宽 | 延迟 (时钟周期) | 作用域 |
|---------|------|------|----------------|--------|
| Register File | 256 KB/SM | ~20 TB/s | 0 (流水线化) | 线程私有 |
| Shared Memory | 228 KB/SM | ~15 TB/s | 20-30 | Block 共享 |
| L1 Cache | 最大 256 KB/SM | ~10 TB/s | 30-40 | SM 共享 |
| L2 Cache | 50 MB | ~5 TB/s | 200-300 | 全局共享 |
| Global Memory (HBM3) | 80 GB | 3 TB/s | 400-800 | 全局访问 |

**关键观察**：
- **容量与速度的权衡**：越快的内存容量越小，越慢的内存容量越大
- **带宽差异巨大**：Register File 的带宽是 Global Memory 的 6000+ 倍
- **延迟差异显著**：Global Memory 的延迟是 Register 的 400-800 倍

### 内存访问的性能金字塔

```
         Register
        (0 延迟)
           ↑
      Shared Memory
     (20-30 周期)
           ↑
       L1 Cache
      (30-40 周期)
           ↑
       L2 Cache
     (200-300 周期)
           ↑
    Global Memory
    (400-800 周期)
```

**优化原则**：
1. **尽可能使用寄存器**：零延迟访问
2. **利用 Shared Memory**：Block 内数据共享和重用
3. **优化缓存命中率**：提高 L1/L2 Cache 的利用率
4. **减少 Global Memory 访问**：最慢的内存层次

### 内存层次与物理硬件的对应

**SM 级别的内存**：
- Register File：每个 SM 独立
- Shared Memory：每个 SM 独立
- L1 Cache：每个 SM 独立（与 Shared Memory 共享物理空间）

**GPU 级别的内存**：
- L2 Cache：所有 SM 共享，分区 (Partitioned) 结构
- Global Memory：HBM3 内存，通过 Memory Controller 访问

## 1.2 Register File（寄存器文件）

### 物理实现和容量

**Hopper H100 SM 的 Register File**：
- **总容量**：256 KB = 65,536 个 32-bit 寄存器
- **组织方式**：每个线程分配一定数量的寄存器
- **访问延迟**：0 个时钟周期（流水线化）
- **带宽**：极高，每个时钟周期可以读写多个寄存器

**寄存器的分配**：

```cpp
__global__ void example_kernel(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 这些局部变量通常存储在寄存器中
    float a = data[tid];      // 寄存器 R0
    float b = data[tid + 1];  // 寄存器 R1
    float c = a + b;          // 寄存器 R2
    float d = a * b;          // 寄存器 R3
    
    data[tid] = c + d;
}
```

**查看寄存器使用**：

```bash
# 编译时查看寄存器使用
nvcc --ptxas-options=-v kernel.cu

# 输出示例：
# ptxas info    : Used 24 registers, 0 bytes smem, 328 bytes cmem[0]
```

### 寄存器使用对 Occupancy 的影响

寄存器使用量直接影响 SM 上可以驻留的线程数：

**计算公式**：

```
最大线程数 = Register File 大小 / (每线程寄存器数 × 4 字节)

Hopper H100：
- Register File：256 KB = 262,144 字节
- 如果每线程使用 32 个寄存器：
  最大线程数 = 262,144 / (32 × 4) = 2048 个线程
  
- 如果每线程使用 64 个寄存器：
  最大线程数 = 262,144 / (64 × 4) = 1024 个线程
```

**示例：寄存器限制的 Occupancy**

```cpp
// 版本 1：使用较少寄存器
__global__ void low_register_kernel(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        float x = data[tid];
        data[tid] = x * 2.0f;
    }
}
// 寄存器使用：~16 个/线程
// Block 大小 256：每个 Block 需要 256 × 16 × 4 = 16 KB
// 可驻留 Block 数：256 KB / 16 KB = 16 个 Block
// Occupancy：(16 × 8 Warps) / 64 = 200% (受其他限制)

// 版本 2：使用较多寄存器
__global__ void high_register_kernel(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        // 大量局部变量，需要更多寄存器
        float x0 = data[tid];
        float x1 = data[tid + n];
        float x2 = data[tid + 2*n];
        // ... 更多变量
        float result = complex_computation(x0, x1, x2, ...);
        data[tid] = result;
    }
}
// 寄存器使用：~64 个/线程
// Block 大小 256：每个 Block 需要 256 × 64 × 4 = 64 KB
// 可驻留 Block 数：256 KB / 64 KB = 4 个 Block
// Occupancy：(4 × 8 Warps) / 64 = 50%
```

### 寄存器溢出 (Register Spilling)

当 Kernel 需要的寄存器数超过可用数量时，编译器会将部分变量"溢出"到 Local Memory（实际上是 Global Memory）。

**寄存器溢出的性能影响**：

```cpp
__global__ void spilling_kernel(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 大量局部变量可能导致寄存器溢出
    float temp[100];  // 可能溢出到 Local Memory
    
    for (int i = 0; i < 100; i++) {
        temp[i] = data[tid + i * n];
    }
    
    float sum = 0.0f;
    for (int i = 0; i < 100; i++) {
        sum += temp[i];
    }
    
    data[tid] = sum;
}
```

**检测寄存器溢出**：

```bash
# 编译时查看
nvcc --ptxas-options=-v kernel.cu

# 输出示例：
# ptxas info    : Used 64 registers, 0 bytes smem
# ptxas info    : Compiling entry function '_Z15spilling_kernel...'
# ptxas info    : Used 128 bytes lmem  <- 这表示有寄存器溢出！
```

**避免寄存器溢出的策略**：

1. **减少局部变量**：
```cpp
// 不好：大数组可能溢出
float temp[100];

// 好：使用 Shared Memory
__shared__ float shared_temp[256];
```

2. **使用编译器选项限制寄存器**：
```bash
nvcc -maxrregcount=32 kernel.cu
```

3. **使用 `__launch_bounds__`**：
```cpp
__global__ void __launch_bounds__(256, 4) my_kernel(...) {
    // 编译器会尝试使用更少的寄存器
}
```

## 1.3 Shared Memory（共享内存）

### 物理实现和容量

**Hopper H100 SM 的 Shared Memory**：
- **最大容量**：228 KB/SM
- **Bank 结构**：32-way banked（32 个 Bank）
- **Bank 宽度**：4 字节（32-bit）
- **访问延迟**：约 20-30 个时钟周期
- **带宽**：约 15 TB/s（理论峰值）

**Shared Memory 的声明**：

```cpp
__global__ void shared_memory_example(float* input, float* output, int n) {
    // 静态 Shared Memory
    __shared__ float shared_data[256];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 加载数据到 Shared Memory
    if (gid < n) {
        shared_data[tid] = input[gid];
    }
    
    // 同步确保所有线程完成加载
    __syncthreads();
    
    // 使用 Shared Memory 中的数据
    if (tid < 128) {
        float sum = shared_data[tid] + shared_data[tid + 128];
        output[gid] = sum;
    }
}
```

**动态 Shared Memory**：

```cpp
__global__ void dynamic_shared_kernel(float* data, int n) {
    // 动态分配的 Shared Memory
    extern __shared__ float shared[];
    
    int tid = threadIdx.x;
    shared[tid] = data[tid];
    __syncthreads();
    
    // 使用 shared memory...
}

// 启动时指定大小
int smem_size = 256 * sizeof(float);
dynamic_shared_kernel<<<grid, block, smem_size>>>(d_data, n);
```

### Shared Memory 的 Bank 结构

Shared Memory 被组织成 32 个 Bank，每个 Bank 宽度为 4 字节：

```
Bank 0: [0]  [32]  [64]  [96]  ...
Bank 1: [1]  [33]  [65]  [97]  ...
Bank 2: [2]  [34]  [66]  [98]  ...
...
Bank 31:[31] [63]  [95]  [127] ...
```

**地址到 Bank 的映射**：

```
Bank ID = (地址 / 4) % 32

示例：
- 地址 0  (float[0])  → Bank 0
- 地址 4  (float[1])  → Bank 1
- 地址 8  (float[2])  → Bank 2
- 地址 128 (float[32]) → Bank 0
```

**无冲突访问示例**：

```cpp
__shared__ float shared[256];

// 无冲突：每个线程访问不同的 Bank
int tid = threadIdx.x;
float value = shared[tid];  // Thread 0 → Bank 0, Thread 1 → Bank 1, ...
```

**Bank Conflict 示例**：

```cpp
__shared__ float shared[256];

// 2-way Bank Conflict
int tid = threadIdx.x;
float value = shared[tid * 2];  // Thread 0,16 → Bank 0, Thread 1,17 → Bank 1, ...
```

### Shared Memory 与 L1 Cache 的配置

在 Hopper 架构上，Shared Memory 和 L1 Cache 共享同一块物理内存（最大 256 KB）：

**配置选项**：

```cpp
// 设置 Shared Memory 配置
cudaFuncSetAttribute(
    my_kernel,
    cudaFuncAttributePreferredSharedMemoryCarveout,
    50  // 50% Shared Memory, 50% L1 Cache
);

// 或者设置为固定大小
cudaFuncSetAttribute(
    my_kernel,
    cudaFuncAttributeMaxDynamicSharedMemorySize,
    96 * 1024  // 96 KB
);
```

**配置策略**：

```
- 如果 Kernel 大量使用 Shared Memory：增加 Shared Memory 比例
- 如果 Kernel 大量访问 Global Memory：增加 L1 Cache 比例
- 默认配置通常是 50/50
```

## 1.4 L1 Cache

### 物理实现和特性

**Hopper H100 SM 的 L1 Cache**：
- **容量**：与 Shared Memory 共享，最大 256 KB
- **缓存行大小**：128 字节
- **访问延迟**：约 30-40 个时钟周期
- **缓存策略**：硬件管理，对程序员透明

**L1 Cache 的工作方式**：

```cpp
__global__ void l1_cache_example(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 第一次访问：从 Global Memory 加载，缓存到 L1
    float x = data[tid];
    
    // 如果很快再次访问相同或附近的数据，可能命中 L1 Cache
    float y = data[tid + 1];  // 可能在同一缓存行
    
    data[tid] = x + y;
}
```

### 控制 L1 Cache 行为

**使用 `__ldg()` 内建函数**：

```cpp
__global__ void ldg_example(const float* __restrict__ data, float* output, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // __ldg() 通过只读数据缓存加载，绕过 L1 Cache
    float x = __ldg(&data[tid]);
    
    output[tid] = x * 2.0f;
}
```

**编译选项控制缓存**：

```bash
# 禁用 L1 Cache for Global Memory
nvcc -Xptxas -dlcm=cg kernel.cu  # cg = cache global

# 启用 L1 Cache for Global Memory
nvcc -Xptxas -dlcm=ca kernel.cu  # ca = cache all
```

### L1 Cache 的性能影响

**示例：缓存命中率的影响**

```cpp
// 版本 1：良好的空间局部性，高 L1 命中率
__global__ void good_locality(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 连续访问，缓存行利用率高
    for (int i = 0; i < 8; i++) {
        data[tid + i * blockDim.x * gridDim.x] += 1.0f;
    }
}

// 版本 2：差的空间局部性，低 L1 命中率
__global__ void poor_locality(float* data, int n, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 跨步访问，缓存行利用率低
    for (int i = 0; i < 8; i++) {
        data[tid + i * stride] += 1.0f;  // stride 很大时性能差
    }
}
```

## 1.5 L2 Cache

### 物理实现和特性

**Hopper H100 的 L2 Cache**：
- **总容量**：50 MB（相比 Ampere A100 的 40 MB 增加了 25%）
- **分区结构**：分为多个分区 (Partition)，每个分区独立
- **访问延迟**：约 200-300 个时钟周期
- **带宽**：约 5 TB/s
- **作用域**：所有 SM 共享

**L2 Cache 的分区**：

```
L2 Cache 被分为多个分区，每个分区负责一部分地址空间
地址通过哈希函数映射到不同的分区
这种设计提高了并发访问的带宽
```

### L2 Cache 持久化策略（CUDA 11.0+）

Hopper 支持 L2 Cache 的持久化策略，允许程序员控制哪些数据应该保留在 L2 Cache 中：

**设置 L2 持久化**：

```cpp
// 设置 L2 Cache 的持久化窗口
size_t size = 16 * 1024 * 1024;  // 16 MB
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, size);

// 为特定内存区域设置持久化策略
cudaStreamAttrValue stream_attribute;
stream_attribute.accessPolicyWindow.base_ptr = d_data;
stream_attribute.accessPolicyWindow.num_bytes = data_size;
stream_attribute.accessPolicyWindow.hitRatio = 1.0f;  // 100% 命中率目标
stream_attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
stream_attribute.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;

cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_attribute);
```

**使用场景**：

```cpp
__global__ void persistent_l2_kernel(float* persistent_data, float* streaming_data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // persistent_data 会被保留在 L2 Cache 中
    float x = persistent_data[tid % 1000];  // 频繁重用的小数据集
    
    // streaming_data 不会占用 L2 Cache
    float y = streaming_data[tid];  // 大数据集，只访问一次
    
    streaming_data[tid] = x + y;
}
```

## 1.6 Global Memory（HBM）

### 物理实现和特性

**Hopper H100 的 Global Memory**：
- **类型**：HBM3 (High Bandwidth Memory 3)
- **容量**：80 GB
- **带宽**：3 TB/s（理论峰值）
- **访问延迟**：约 400-800 个时钟周期
- **内存通道**：多个独立的内存通道，并行访问

**HBM3 的物理结构**：

```
GPU Die
    ↓ (通过 Interposer 连接)
HBM3 Stack 0  HBM3 Stack 1  HBM3 Stack 2  HBM3 Stack 3  HBM3 Stack 4
    ↓              ↓              ↓              ↓              ↓
Memory         Memory         Memory         Memory         Memory
Controller 0   Controller 1   Controller 2   Controller 3   Controller 4
```

### Memory Controller 和内存通道

**内存访问的路径**：

```
1. SM 发起内存访问请求
2. 请求通过 L2 Cache（如果未命中）
3. L2 Cache 将请求路由到对应的 Memory Controller
4. Memory Controller 访问 HBM3
5. 数据返回路径：HBM3 → Memory Controller → L2 Cache → L1 Cache → SM
```

**内存带宽的限制**：

```cpp
// 理论峰值带宽：3 TB/s
// 实际可达带宽：通常是理论峰值的 70-90%

// 示例：简单的内存拷贝
__global__ void memory_copy(float* dst, const float* src, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        dst[tid] = src[tid];  // 读 4 字节 + 写 4 字节 = 8 字节/线程
    }
}

// 如果有 1 亿个线程：
// 总数据量 = 100,000,000 × 8 = 800 MB
// 理论最快时间 = 800 MB / 3000 GB/s ≈ 0.27 ms
// 实际时间可能是 0.3-0.4 ms（考虑各种开销）
```

### Global Memory 的访问模式

**合并访问 (Coalesced Access)**：

```cpp
// 好的访问模式：连续访问
__global__ void coalesced_access(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        data[tid] = data[tid] * 2.0f;  // Warp 内线程访问连续地址
    }
}

// 坏的访问模式：跨步访问
__global__ void strided_access(float* data, int n, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        data[tid * stride] = data[tid * stride] * 2.0f;  // 非连续访问
    }
}
```

**内存事务**：

```
- 每次内存访问生成一个或多个内存事务
- 事务大小：32 字节、64 字节或 128 字节
- 合并访问：Warp 的 32 个线程的访问合并为少量事务
- 非合并访问：可能需要 32 个独立的事务
```

## 本节小结

本节介绍了 GPU 的五层内存层次结构：

- **Register File**：最快，容量最小，线程私有
- **Shared Memory**：很快，Block 内共享，需要注意 Bank Conflict
- **L1 Cache**：快，SM 内共享，硬件管理
- **L2 Cache**：较快，全局共享，支持持久化策略
- **Global Memory**：最慢，容量最大，需要优化访问模式

理解这些内存层次的特性是优化 GPU 程序性能的基础。下一节我们将深入探讨 Memory Coalescing（内存合并访问）的原理和优化技术。

