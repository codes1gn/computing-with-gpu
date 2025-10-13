# 2. Memory Coalescing（内存合并访问）

Memory Coalescing 是 GPU 内存优化中最重要的概念之一。理解和优化 Coalescing 可以将内存带宽利用率从 10% 提升到 90% 以上，带来数倍的性能提升。

## 2.1 Coalescing 的物理原理

### 什么是 Memory Coalescing

**定义**：当 Warp 内的 32 个线程访问连续的内存地址时，GPU 硬件可以将这些访问合并为少量的内存事务，而不是 32 个独立的事务。

**物理过程**：

```
1. Warp 内的 32 个线程同时发起内存访问
2. Memory Controller 检查这些访问的地址
3. 如果地址连续且对齐，合并为 1-2 个内存事务
4. 如果地址分散，可能需要 32 个独立的事务
```

**示例对比**：

```cpp
// 合并访问：1 个 128 字节事务
__global__ void coalesced(float* data) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float value = data[tid];  // Thread 0 访问 data[0], Thread 1 访问 data[1], ...
}

// 非合并访问：32 个独立事务
__global__ void non_coalesced(float* data) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float value = data[tid * 32];  // Thread 0 访问 data[0], Thread 1 访问 data[32], ...
}
```

### 内存事务的生成

**内存事务的大小**：

GPU 支持三种内存事务大小：
- **32 字节**：8 个 float 或 4 个 double
- **64 字节**：16 个 float 或 8 个 double
- **128 字节**：32 个 float 或 16 个 double

**事务生成规则**：

```
1. 硬件检查 Warp 内所有线程的访问地址
2. 将地址按照事务大小对齐
3. 生成覆盖所有访问地址的最小事务集合
4. 每个事务必须对齐到其大小（32/64/128 字节）
```

**示例：完美合并**

```cpp
__global__ void perfect_coalescing(float* data) {
    int tid = threadIdx.x;  // 0-31
    
    // Warp 0 的线程访问：
    // Thread 0: data[0]   (地址 0)
    // Thread 1: data[1]   (地址 4)
    // ...
    // Thread 31: data[31] (地址 124)
    
    float value = data[tid];
    
    // 生成 1 个 128 字节事务，覆盖地址 0-127
    // 带宽利用率：100%
}
```

**示例：部分合并**

```cpp
__global__ void partial_coalescing(float* data) {
    int tid = threadIdx.x;
    
    // Warp 0 的线程访问：
    // Thread 0: data[0]   (地址 0)
    // Thread 1: data[2]   (地址 8)
    // ...
    // Thread 31: data[62] (地址 248)
    
    float value = data[tid * 2];
    
    // 生成 2 个 128 字节事务
    // 事务 1：地址 0-127
    // 事务 2：地址 128-255
    // 带宽利用率：50%（只使用了一半的数据）
}
```

### Coalescing 的性能影响

**带宽利用率计算**：

```
带宽利用率 = (实际需要的数据量) / (传输的总数据量)

示例 1：完美合并
- 需要数据：32 × 4 = 128 字节
- 传输数据：128 字节（1 个事务）
- 利用率：128 / 128 = 100%

示例 2：跨步访问（stride = 2）
- 需要数据：32 × 4 = 128 字节
- 传输数据：256 字节（2 个事务）
- 利用率：128 / 256 = 50%

示例 3：随机访问
- 需要数据：32 × 4 = 128 字节
- 传输数据：32 × 128 = 4096 字节（32 个事务）
- 利用率：128 / 4096 = 3.125%
```

**性能对比**：

```cpp
// 测试代码
__global__ void test_coalescing(float* data, int n, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        data[tid * stride] = data[tid * stride] * 2.0f;
    }
}

// 性能结果（相对于 stride=1）：
// stride = 1:  100% 性能（完美合并）
// stride = 2:  50% 性能
// stride = 4:  25% 性能
// stride = 8:  12.5% 性能
// stride = 32: 3.125% 性能
```

## 2.2 Coalescing 的条件

### 对齐要求

**地址对齐**：

内存事务必须对齐到其大小：
- 32 字节事务：地址必须是 32 的倍数
- 64 字节事务：地址必须是 64 的倍数
- 128 字节事务：地址必须是 128 的倍数

**示例：对齐的影响**

```cpp
// 对齐的访问
__global__ void aligned_access(float* data) {
    int tid = threadIdx.x;
    float value = data[tid];  // 地址从 0 开始，128 字节对齐
}

// 未对齐的访问
__global__ void misaligned_access(float* data) {
    int tid = threadIdx.x;
    float value = data[tid + 1];  // 地址从 4 开始，未对齐
    // 可能需要 2 个事务而不是 1 个
}
```

### 连续性要求

**连续访问模式**：

Warp 内的线程应该访问连续的内存地址：

```cpp
// 好的模式：连续访问
__global__ void continuous_access(float* data) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float value = data[tid];  // 完美合并
}

// 坏的模式：反向访问
__global__ void reverse_access(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float value = data[n - 1 - tid];  // 仍然可以合并（Hopper 改进）
}

// 坏的模式：随机访问
__global__ void random_access(float* data, int* indices) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = indices[tid];
    float value = data[idx];  // 无法合并
}
```

### 数据类型的影响

**不同数据类型的 Coalescing**：

```cpp
// float (4 字节)
__global__ void float_access(float* data) {
    int tid = threadIdx.x;
    float value = data[tid];  // 32 个线程 × 4 字节 = 128 字节，1 个事务
}

// double (8 字节)
__global__ void double_access(double* data) {
    int tid = threadIdx.x;
    double value = data[tid];  // 32 个线程 × 8 字节 = 256 字节，2 个事务
}

// float4 (16 字节)
__global__ void float4_access(float4* data) {
    int tid = threadIdx.x;
    float4 value = data[tid];  // 32 个线程 × 16 字节 = 512 字节，4 个事务
}
```

### Hopper 架构的改进

**更宽松的 Coalescing 条件**：

Hopper 相比之前的架构在 Coalescing 方面有所改进：

1. **更好的非连续访问处理**：
```cpp
// 在 Hopper 上，这种模式的性能损失较小
__global__ void hopper_improved(float* data) {
    int tid = threadIdx.x;
    float value = data[tid * 2];  // 跨步访问，但 Hopper 处理更好
}
```

2. **更大的事务合并窗口**：
```cpp
// Hopper 可以更好地合并分散的访问
__global__ void scattered_access(float* data) {
    int tid = threadIdx.x;
    // 即使有一些线程访问不连续的地址，Hopper 也能较好地合并
    float value = data[tid + (tid % 4)];
}
```

## 2.3 Coalescing 优化技术

### 数据布局优化：AoS vs SoA

**Array of Structures (AoS)**：

```cpp
struct Particle {
    float x, y, z;    // 位置
    float vx, vy, vz; // 速度
};

// AoS 布局
Particle particles[N];

// 访问模式：非合并
__global__ void aos_kernel(Particle* particles, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        // Warp 内的线程访问：
        // Thread 0: particles[0].x (地址 0)
        // Thread 1: particles[1].x (地址 24)
        // Thread 2: particles[2].x (地址 48)
        // ...
        // 跨步 24 字节，无法合并！
        float x = particles[tid].x;
        particles[tid].x = x + particles[tid].vx;
    }
}
```

**Structure of Arrays (SoA)**：

```cpp
struct ParticlesSoA {
    float* x;   // N 个 x 坐标
    float* y;   // N 个 y 坐标
    float* z;   // N 个 z 坐标
    float* vx;  // N 个 vx 速度
    float* vy;  // N 个 vy 速度
    float* vz;  // N 个 vz 速度
};

// SoA 布局
ParticlesSoA particles;

// 访问模式：完美合并
__global__ void soa_kernel(ParticlesSoA particles, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        // Warp 内的线程访问：
        // Thread 0: particles.x[0] (地址 0)
        // Thread 1: particles.x[1] (地址 4)
        // Thread 2: particles.x[2] (地址 8)
        // ...
        // 连续访问，完美合并！
        float x = particles.x[tid];
        particles.x[tid] = x + particles.vx[tid];
    }
}
```

**性能对比**：

```
AoS 布局：
- 带宽利用率：~16.7%（只使用 4/24 字节）
- 性能：100 GB/s

SoA 布局：
- 带宽利用率：100%
- 性能：600 GB/s（6 倍提升！）
```

### 使用向量化类型

**向量化类型的优势**：

```cpp
// 标量访问：4 次内存事务
__global__ void scalar_access(float* data) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid * 4;
    
    float a = data[idx];
    float b = data[idx + 1];
    float c = data[idx + 2];
    float d = data[idx + 3];
    
    data[idx] = a + b + c + d;
}

// 向量化访问：1 次内存事务
__global__ void vectorized_access(float4* data) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    float4 value = data[tid];  // 一次加载 16 字节
    
    float sum = value.x + value.y + value.z + value.w;
    data[tid] = make_float4(sum, sum, sum, sum);
}
```

**常用的向量化类型**：

```cpp
// CUDA 提供的向量类型
float2  // 8 字节
float3  // 12 字节（实际占用 16 字节）
float4  // 16 字节

int2    // 8 字节
int3    // 12 字节（实际占用 16 字节）
int4    // 16 字节

double2 // 16 字节
double3 // 24 字节（实际占用 32 字节）
double4 // 32 字节
```

### Padding 技术

**避免 Bank Conflict 和对齐问题**：

```cpp
// 问题：2D 数组的访问
__global__ void matrix_access_bad(float* matrix, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 如果 width 不是 32 的倍数，可能导致非对齐访问
    int idx = row * width + col;
    float value = matrix[idx];
}

// 解决方案：Padding
__global__ void matrix_access_good(float* matrix, int width, int padded_width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 使用 padded_width 确保每行对齐
    int idx = row * padded_width + col;
    if (col < width) {
        float value = matrix[idx];
    }
}

// 主机代码
int width = 1000;
int padded_width = ((width + 31) / 32) * 32;  // 对齐到 32
```

### 访问模式重组

**调整线程到数据的映射**：

```cpp
// 问题：列主序访问
__global__ void column_major_bad(float* matrix, int width, int height) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y;
    
    // Warp 内的线程访问同一列的不同行
    // Thread 0: matrix[0 * width + col]
    // Thread 1: matrix[1 * width + col]
    // ...
    // 跨步 width，非合并！
    int idx = row * width + col;
    float value = matrix[idx];
}

// 解决方案：转置访问模式
__global__ void column_major_good(float* matrix, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    
    // Warp 内的线程访问同一行的不同列
    // Thread 0: matrix[row * width + 0]
    // Thread 1: matrix[row * width + 1]
    // ...
    // 连续访问，合并！
    int idx = row * width + col;
    float value = matrix[idx];
}
```

## 2.4 Nsight Compute 分析 Coalescing

### Global Memory Load/Store Efficiency 指标

**使用 Nsight Compute 分析**：

```bash
# 分析内存访问效率
ncu --metrics \
    l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
    l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,\
    smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,\
    smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct \
    ./my_program

# 输出示例：
# l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum    1024 sector
# smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct  25.0 %
# 
# 解释：25% 表示只使用了 1/4 的传输数据，有严重的 Coalescing 问题
```

### Memory Transactions 分析

**详细的事务分析**：

```bash
# 生成完整的内存分析报告
ncu --set full --section MemoryWorkloadAnalysis ./my_program

# 查看关键指标：
# - Global Memory Load Transactions
# - Global Memory Store Transactions
# - L1/L2 Cache Hit Rate
# - Memory Throughput
```

### Coalescing 问题的识别和优化

**识别 Coalescing 问题**：

```
1. 查看 Global Memory Load/Store Efficiency
   - < 50%：有明显的 Coalescing 问题
   - 50-80%：有改进空间
   - > 80%：较好的 Coalescing

2. 查看 Memory Transactions 数量
   - 理想情况：transactions ≈ (data_size / 128)
   - 实际情况：transactions >> 理想值，说明有问题

3. 查看 L1/L2 Cache Hit Rate
   - 低命中率可能表示访问模式不佳
```

**优化流程**：

```
1. 使用 Nsight Compute 识别瓶颈
2. 检查代码中的访问模式
3. 应用优化技术（SoA、向量化、Padding 等）
4. 重新测试和分析
5. 迭代优化直到达到目标性能
```

## 本节小结

本节深入探讨了 Memory Coalescing 的原理和优化技术：

- **Coalescing 原理**：Warp 内线程的连续访问可以合并为少量内存事务
- **性能影响**：优化 Coalescing 可以带来 5-10 倍的性能提升
- **优化技术**：SoA 布局、向量化类型、Padding、访问模式重组
- **分析工具**：使用 Nsight Compute 识别和优化 Coalescing 问题

理解和优化 Memory Coalescing 是提高 GPU 内存带宽利用率的关键。下一节我们将探讨 Shared Memory Bank Conflict 的原理和优化方法。

