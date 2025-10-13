# 3. Shared Memory Bank Conflict（共享内存 Bank 冲突）

Shared Memory 是 GPU 上最快的可编程内存，但如果使用不当，Bank Conflict 会严重降低其性能。理解和避免 Bank Conflict 是优化 GPU Kernel 的关键技能。

## 3.1 Bank Conflict 的物理原理

### Shared Memory 的 Bank 结构

**物理组织**：

Hopper H100 的 Shared Memory 被组织成 32 个 Bank，每个 Bank 宽度为 4 字节（32-bit）：

```
Bank 0:  [0]   [32]  [64]  [96]  [128] ...
Bank 1:  [1]   [33]  [65]  [97]  [129] ...
Bank 2:  [2]   [34]  [66]  [98]  [130] ...
...
Bank 31: [31]  [63]  [95]  [127] [159] ...
```

**地址到 Bank 的映射**：

```cpp
// 对于 4 字节元素（float, int）
Bank ID = (地址 / 4) % 32 = (元素索引) % 32

// 示例：
float shared[128];
// shared[0]  → Bank 0
// shared[1]  → Bank 1
// shared[32] → Bank 0
// shared[33] → Bank 1
```

**对于不同数据类型**：

```cpp
// float (4 字节)
__shared__ float data_float[128];
// data_float[i] → Bank (i % 32)

// double (8 字节)
__shared__ double data_double[64];
// data_double[i] → Bank ((i * 2) % 32)
// 每个 double 占用 2 个连续的 Bank

// float4 (16 字节)
__shared__ float4 data_float4[32];
// data_float4[i] → Bank ((i * 4) % 32)
// 每个 float4 占用 4 个连续的 Bank
```

### 什么是 Bank Conflict

**定义**：当 Warp 内的多个线程同时访问同一个 Bank 的不同地址时，就会发生 Bank Conflict。

**无冲突访问**：

```cpp
__shared__ float shared[256];

// 无冲突：每个线程访问不同的 Bank
int tid = threadIdx.x;  // 0-31
float value = shared[tid];
// Thread 0 → Bank 0, Thread 1 → Bank 1, ..., Thread 31 → Bank 31
// 所有访问并行完成，1 个时钟周期
```

**2-way Bank Conflict**：

```cpp
__shared__ float shared[256];

// 2-way Conflict：每 2 个线程访问同一个 Bank
int tid = threadIdx.x;  // 0-31
float value = shared[tid * 2];
// Thread 0 → Bank 0, Thread 1 → Bank 2, ..., Thread 16 → Bank 0 (冲突!)
// Thread 17 → Bank 2 (冲突!), ...
// 需要 2 个时钟周期完成
```

**32-way Bank Conflict**：

```cpp
__shared__ float shared[256];

// 32-way Conflict：所有线程访问同一个 Bank
int tid = threadIdx.x;  // 0-31
float value = shared[tid * 32];
// Thread 0 → Bank 0, Thread 1 → Bank 0, ..., Thread 31 → Bank 0
// 需要 32 个时钟周期完成（串行化！）
```

### Broadcast 机制（例外情况）

**特殊情况：所有线程访问同一地址**：

```cpp
__shared__ float shared[256];

// Broadcast：所有线程读取同一地址
int tid = threadIdx.x;
float value = shared[0];  // 所有线程读取 shared[0]
// 硬件检测到这种模式，使用 Broadcast 机制
// 1 个时钟周期完成，无 Bank Conflict
```

**Broadcast 的条件**：

```
1. 所有线程访问完全相同的地址
2. 只适用于读操作（Load）
3. 不适用于写操作（Store）
```

### Bank Conflict 的性能影响

**性能计算**：

```
访问时间 = 基础延迟 × Conflict 程度

示例：
- 无冲突：20 个时钟周期
- 2-way Conflict：20 × 2 = 40 个时钟周期
- 4-way Conflict：20 × 4 = 80 个时钟周期
- 32-way Conflict：20 × 32 = 640 个时钟周期
```

**实际性能对比**：

```cpp
// 测试代码
__global__ void test_bank_conflict(float* output, int stride) {
    __shared__ float shared[1024];
    int tid = threadIdx.x;
    
    // 初始化
    shared[tid] = tid;
    __syncthreads();
    
    // 测试不同的访问模式
    float sum = 0.0f;
    for (int i = 0; i < 1000; i++) {
        sum += shared[(tid * stride) % 1024];
    }
    
    output[tid] = sum;
}

// 性能结果（相对于无冲突）：
// stride = 1:  100% 性能（无冲突）
// stride = 2:  50% 性能（2-way conflict）
// stride = 4:  25% 性能（4-way conflict）
// stride = 8:  12.5% 性能（8-way conflict）
// stride = 32: 3.125% 性能（32-way conflict）
```

## 3.2 常见的 Bank Conflict 模式

### 跨步访问

**问题模式**：

```cpp
__shared__ float shared[256];

__global__ void strided_access() {
    int tid = threadIdx.x;
    
    // stride = 2: 2-way conflict
    float value = shared[tid * 2];
    
    // stride = 4: 4-way conflict
    float value = shared[tid * 4];
    
    // stride = 32: 32-way conflict (最坏情况)
    float value = shared[tid * 32];
}
```

**分析**：

```
stride = k 时：
- 如果 k 和 32 互质：无冲突
- 如果 k 是 2 的幂：k-way conflict
- 如果 k = 32：32-way conflict
```

### 矩阵转置

**问题：朴素的矩阵转置**：

```cpp
#define TILE_DIM 32

__global__ void transpose_naive(float* output, float* input, int width, int height) {
    __shared__ float tile[TILE_DIM][TILE_DIM];
    
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;
    
    // 读取：无冲突（行主序）
    tile[threadIdx.y][threadIdx.x] = input[y * width + x];
    __syncthreads();
    
    // 写入：有冲突！（列主序）
    x = blockIdx.y * TILE_DIM + threadIdx.x;
    y = blockIdx.x * TILE_DIM + threadIdx.y;
    output[y * height + x] = tile[threadIdx.x][threadIdx.y];
    // tile[threadIdx.x][threadIdx.y]:
    // Thread 0: tile[0][0] → Bank 0
    // Thread 1: tile[0][1] → Bank 1
    // ...
    // Thread 0 (下一个 Warp): tile[1][0] → Bank 0 (冲突!)
    // 32-way Bank Conflict!
}
```

**解决方案：Padding**：

```cpp
#define TILE_DIM 32
#define PADDING 1  // 添加 1 列 Padding

__global__ void transpose_optimized(float* output, float* input, int width, int height) {
    __shared__ float tile[TILE_DIM][TILE_DIM + PADDING];  // 33 列
    
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;
    
    // 读取：无冲突
    tile[threadIdx.y][threadIdx.x] = input[y * width + x];
    __syncthreads();
    
    // 写入：无冲突！
    x = blockIdx.y * TILE_DIM + threadIdx.x;
    y = blockIdx.x * TILE_DIM + threadIdx.y;
    output[y * height + x] = tile[threadIdx.x][threadIdx.y];
    // tile[threadIdx.x][threadIdx.y] 现在映射到不同的 Bank
    // Thread 0: tile[0][0] → Bank 0
    // Thread 0 (下一个 Warp): tile[1][0] → Bank 33 % 32 = Bank 1 (无冲突!)
}
```

**Padding 的原理**：

```
原始布局（32 列）：
Bank 0: tile[0][0], tile[0][32], tile[1][0], tile[1][32], ...
Bank 1: tile[0][1], tile[0][33], tile[1][1], tile[1][33], ...

Padding 后（33 列）：
Bank 0: tile[0][0], tile[0][32], tile[1][1], tile[1][33], ...
Bank 1: tile[0][1], tile[0][33], tile[1][2], tile[1][34], ...

列访问时，不同行的同一列映射到不同的 Bank！
```

### 结构体数组

**问题：AoS 布局**：

```cpp
struct Data {
    float x, y, z;
};

__global__ void aos_kernel() {
    __shared__ Data shared[32];
    int tid = threadIdx.x;
    
    // 访问 x 字段：3-way conflict
    float x = shared[tid].x;
    // Thread 0: shared[0].x → Bank 0
    // Thread 1: shared[1].x → Bank 3
    // Thread 2: shared[2].x → Bank 6
    // ...
    // Thread 10: shared[10].x → Bank 30
    // Thread 11: shared[11].x → Bank 33 % 32 = Bank 1
    // 不规则的 Bank 映射，导致冲突
}
```

**解决方案：SoA 布局**：

```cpp
struct DataSoA {
    float x[32];
    float y[32];
    float z[32];
};

__global__ void soa_kernel() {
    __shared__ DataSoA shared;
    int tid = threadIdx.x;
    
    // 访问 x 字段：无冲突
    float x = shared.x[tid];
    // Thread 0: shared.x[0] → Bank 0
    // Thread 1: shared.x[1] → Bank 1
    // ...
    // Thread 31: shared.x[31] → Bank 31
    // 完美的 Bank 分布，无冲突
}
```

### Reduction 操作

**问题：朴素的 Reduction**：

```cpp
__global__ void reduction_naive(float* output, float* input, int n) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    
    shared[tid] = input[blockIdx.x * blockDim.x + tid];
    __syncthreads();
    
    // 朴素的 Reduction
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    
    // 问题：
    // stride = 1: 活跃线程访问 shared[0], shared[2], shared[4], ... (2-way conflict)
    // stride = 2: 活跃线程访问 shared[0], shared[4], shared[8], ... (4-way conflict)
    // stride = 4: 活跃线程访问 shared[0], shared[8], shared[16], ... (8-way conflict)
}
```

**解决方案：优化的 Reduction**：

```cpp
__global__ void reduction_optimized(float* output, float* input, int n) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    
    shared[tid] = input[blockIdx.x * blockDim.x + tid];
    __syncthreads();
    
    // 优化的 Reduction：反向 stride
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    
    // 优势：
    // stride = 128: 活跃线程访问 shared[0-127]，连续访问，无冲突
    // stride = 64:  活跃线程访问 shared[0-63]，连续访问，无冲突
    // stride = 32:  活跃线程访问 shared[0-31]，连续访问，无冲突
    // ...
}
```

## 3.3 Bank Conflict 的检测和分析

### 使用 Nsight Compute 检测

**关键指标**：

```bash
# 分析 Shared Memory Bank Conflict
ncu --metrics \
    l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,\
    l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum,\
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum \
    ./my_program

# 输出示例：
# l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum      1000 wavefront
# l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum  500 conflict
# 
# Bank Conflict Ratio = 500 / 1000 = 50%
# 表示有严重的 Bank Conflict 问题
```

**详细分析**：

```bash
# 生成完整的 Shared Memory 分析报告
ncu --set full --section SharedMemoryStatistics ./my_program

# 查看：
# - Shared Memory Bank Conflicts (Load)
# - Shared Memory Bank Conflicts (Store)
# - Shared Memory Throughput
# - Shared Memory Efficiency
```

### 编译器报告

**使用 `--ptxas-options=-v`**：

```bash
nvcc --ptxas-options=-v kernel.cu

# 输出示例：
# ptxas info    : Used 24 registers, 4096 bytes smem
# ptxas info    : Compiling entry function '_Z10my_kernel...'
```

### 运行时检测

**使用 CUDA Profiler API**：

```cpp
#include <cuda_profiler_api.h>

int main() {
    cudaProfilerStart();
    
    // 运行 Kernel
    my_kernel<<<grid, block>>>();
    
    cudaProfilerStop();
    return 0;
}

// 使用 nvprof 或 Nsight Compute 分析
```

## 3.4 Bank Conflict 优化策略

### 策略 1：Padding

**适用场景**：矩阵转置、2D 数组访问

```cpp
// 原始：32 × 32 矩阵
__shared__ float tile[32][32];  // Bank Conflict

// 优化：添加 Padding
__shared__ float tile[32][33];  // 无 Bank Conflict

// 或者使用宏定义
#define TILE_DIM 32
#define PADDING 1
__shared__ float tile[TILE_DIM][TILE_DIM + PADDING];
```

**Padding 大小的选择**：

```
- 对于 32 列：添加 1 列 Padding
- 对于 64 列：添加 2 列 Padding
- 一般规则：Padding = (列数 / 32) 或 1
```

### 策略 2：数据布局转换（SoA）

**适用场景**：结构体数组、多字段数据

```cpp
// AoS → SoA
struct Data {
    float x[N];
    float y[N];
    float z[N];
};
```

### 策略 3：访问模式重组

**适用场景**：Reduction、扫描操作

```cpp
// 使用反向 stride
for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
        shared[tid] += shared[tid + stride];
    }
    __syncthreads();
}
```

### 策略 4：使用 Warp Shuffle

**适用场景**：Warp 内的数据交换

```cpp
// 不使用 Shared Memory，避免 Bank Conflict
__device__ int warp_reduce_sum(int value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}
```

### 策略 5：Double Buffering

**适用场景**：流水线化的数据处理

```cpp
__global__ void double_buffering_kernel(float* data, int n) {
    __shared__ float buffer[2][256];  // 双缓冲
    
    int tid = threadIdx.x;
    int current = 0;
    
    // 加载第一批数据
    buffer[current][tid] = data[tid];
    __syncthreads();
    
    for (int i = 1; i < n / 256; i++) {
        int next = 1 - current;
        
        // 异步加载下一批数据
        buffer[next][tid] = data[i * 256 + tid];
        
        // 处理当前批数据
        process(buffer[current][tid]);
        
        __syncthreads();
        current = next;
    }
}
```

## 3.5 高级技巧

### 动态 Bank Conflict 避免

**使用随机 Padding**：

```cpp
__global__ void dynamic_padding_kernel() {
    // 根据 Block ID 动态调整 Padding
    int padding = (blockIdx.x % 4) + 1;
    
    // 使用动态 Shared Memory
    extern __shared__ float shared[];
    
    int tid = threadIdx.x;
    int idx = tid * (32 + padding);
    shared[idx] = tid;
}
```

### 混合访问模式

**结合行主序和列主序**：

```cpp
__global__ void hybrid_access() {
    __shared__ float tile[32][33];
    
    int tid = threadIdx.x;
    
    // 行主序写入
    tile[tid / 32][tid % 32] = tid;
    __syncthreads();
    
    // 列主序读取（无冲突，因为有 Padding）
    float value = tile[tid % 32][tid / 32];
}
```

## 本节小结

本节深入探讨了 Shared Memory Bank Conflict 的原理和优化技术：

- **Bank Conflict 原理**：多个线程访问同一 Bank 的不同地址导致串行化
- **性能影响**：32-way conflict 可以导致 32 倍的性能下降
- **常见模式**：跨步访问、矩阵转置、结构体数组、Reduction
- **优化策略**：Padding、SoA 布局、访问模式重组、Warp Shuffle
- **检测工具**：Nsight Compute 的 Bank Conflict 指标

避免 Bank Conflict 是充分利用 Shared Memory 性能的关键。下一节我们将探讨缓存行为和优化策略。

