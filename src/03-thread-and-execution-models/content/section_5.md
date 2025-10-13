# 5. Occupancy 与性能优化

Occupancy 是衡量 GPU 资源利用率的重要指标,但它与性能的关系并非简单的线性关系。本节将深入探讨 Occupancy 的概念、计算方法以及如何通过优化 Occupancy 来提升性能。

## 5.1 Occupancy 的定义和计算

### Occupancy 的精确定义

**Occupancy（占用率）** 定义为 SM 上活跃 Warp 数量与最大可能 Warp 数量的比率：

```
Occupancy = 活跃 Warp 数 / 最大 Warp 数

或者等价地：

Occupancy = 活跃线程数 / 最大线程数
```

**示例**：

```
Hopper H100 SM：
- 最大 Warp 数：64
- 最大线程数：2048（64 × 32）

如果 SM 上有 32 个活跃 Warp：
Occupancy = 32 / 64 = 50%

如果 SM 上有 48 个活跃 Warp：
Occupancy = 48 / 64 = 75%
```

### 影响 Occupancy 的因素

Occupancy 受多个硬件资源限制：

**1. Block 大小和数量**：

```
活跃 Warp 数 = Block 数 × ⌈Block 大小 / 32⌉

示例：
- Block 大小：256 线程
- 每个 Block 的 Warp 数：⌈256 / 32⌉ = 8
- 如果 SM 上有 4 个 Block：活跃 Warp 数 = 4 × 8 = 32
```

**2. 寄存器使用**：

```
寄存器限制的 Block 数 = Register File 大小 / (Block 大小 × 每线程寄存器数 × 4 字节)

Hopper H100：
- Register File：256 KB = 262,144 字节
- 如果每线程使用 64 个寄存器，Block 大小 256：
  每个 Block 需要：256 × 64 × 4 = 65,536 字节
  最多 Block 数：262,144 / 65,536 = 4 个 Block
```

**3. Shared Memory 使用**：

```
Shared Memory 限制的 Block 数 = Shared Memory 大小 / 每 Block 的 Shared Memory

Hopper H100：
- Shared Memory：228 KB
- 如果每个 Block 使用 48 KB：
  最多 Block 数：228 / 48 = 4 个 Block
```

**4. 硬件限制**：

```
Hopper H100 SM：
- 最大 Block 数：32
- 最大 Warp 数：64
- 最大线程数：2048
```

### 完整的 Occupancy 计算示例

让我们通过一个完整的例子来计算 Occupancy：

**Kernel 配置**：
```cpp
__global__ void example_kernel(float* data, int n) {
    __shared__ float shared_data[2048];  // 8 KB
    
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // 假设编译器分配 40 个寄存器/线程
    
    // Kernel 实现...
}

// 启动配置
dim3 block(256);
dim3 grid((n + 255) / 256);
example_kernel<<<grid, block>>>(d_data, n);
```

**计算过程**：

```
1. Block 配置：
   - Block 大小：256 线程
   - 每个 Block 的 Warp 数：⌈256 / 32⌉ = 8 个 Warp

2. 寄存器限制：
   - 每线程寄存器：40 个
   - 每个 Block 需要：256 × 40 × 4 = 40,960 字节 = 40 KB
   - 最多 Block 数：256 KB / 40 KB = 6 个 Block

3. Shared Memory 限制：
   - 每个 Block 需要：8 KB
   - 最多 Block 数：228 KB / 8 KB = 28 个 Block

4. Warp 限制：
   - 最大 Warp 数：64
   - 每个 Block 需要：8 个 Warp
   - 最多 Block 数：64 / 8 = 8 个 Block

5. 硬件限制：
   - 最大 Block 数：32

6. 实际可驻留的 Block 数：
   min(6, 28, 8, 32) = 6 个 Block

7. 活跃 Warp 数：
   6 Block × 8 Warp/Block = 48 个 Warp

8. Occupancy：
   48 / 64 = 75%
```

**瓶颈分析**：
```
在这个例子中，寄存器使用是瓶颈（限制为 6 个 Block）
如果减少寄存器使用到 32 个/线程：
- 每个 Block 需要：256 × 32 × 4 = 32 KB
- 最多 Block 数：256 KB / 32 KB = 8 个 Block
- 活跃 Warp 数：8 × 8 = 64 个 Warp
- Occupancy：64 / 64 = 100%
```

## 5.2 使用 Occupancy Calculator 和 Nsight Compute

### CUDA Occupancy Calculator API

CUDA 提供了运行时 API 来计算和优化 Occupancy：

**基本用法**：

```cpp
#include <cuda_runtime.h>

__global__ void my_kernel(float* data, int n) {
    // Kernel 实现
}

void analyze_occupancy() {
    int block_size = 256;
    int dynamic_smem = 0;  // 动态 Shared Memory 大小
    
    // 获取设备属性
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    // 计算 Occupancy
    int max_active_blocks;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_active_blocks,
        my_kernel,
        block_size,
        dynamic_smem
    );
    
    int max_warps = prop.maxThreadsPerMultiProcessor / 32;
    int warps_per_block = (block_size + 31) / 32;
    int active_warps = max_active_blocks * warps_per_block;
    float occupancy = (float)active_warps / max_warps;
    
    printf("Block size: %d\n", block_size);
    printf("Max active blocks per SM: %d\n", max_active_blocks);
    printf("Active warps per SM: %d\n", active_warps);
    printf("Occupancy: %.1f%%\n", occupancy * 100);
}
```

**自动选择最优 Block 大小**：

```cpp
void launch_with_optimal_occupancy(float* d_data, int n) {
    int min_grid_size;
    int block_size;
    
    // 自动计算最优 Block 大小
    cudaOccupancyMaxPotentialBlockSize(
        &min_grid_size,
        &block_size,
        my_kernel,
        0,  // dynamic shared memory
        0   // block size limit (0 = no limit)
    );
    
    // 计算实际 Grid 大小
    int grid_size = (n + block_size - 1) / block_size;
    
    printf("Optimal block size: %d\n", block_size);
    printf("Minimum grid size for max occupancy: %d\n", min_grid_size);
    
    // 启动 Kernel
    my_kernel<<<grid_size, block_size>>>(d_data, n);
}
```

**考虑动态 Shared Memory**：

```cpp
__global__ void dynamic_smem_kernel(float* data, int n) {
    extern __shared__ float shared[];  // 动态 Shared Memory
    
    int tid = threadIdx.x;
    shared[tid] = data[tid];
    __syncthreads();
    
    // 使用 shared memory...
}

void launch_with_dynamic_smem(float* d_data, int n) {
    int block_size = 256;
    int smem_size = block_size * sizeof(float);  // 动态 Shared Memory 大小
    
    // 计算 Occupancy
    int max_active_blocks;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_active_blocks,
        dynamic_smem_kernel,
        block_size,
        smem_size
    );
    
    printf("Max active blocks with %d bytes shared memory: %d\n",
           smem_size, max_active_blocks);
    
    // 启动 Kernel
    int grid_size = (n + block_size - 1) / block_size;
    dynamic_smem_kernel<<<grid_size, block_size, smem_size>>>(d_data, n);
}
```

### 使用 Nsight Compute 分析 Occupancy

Nsight Compute 是 NVIDIA 的性能分析工具，提供详细的 Occupancy 分析。

**基本使用**：

```bash
# 分析 Occupancy
ncu --metrics sm__warps_active.avg.pct_of_peak ./my_program

# 输出示例：
# my_kernel(float*, int), 2024-01-15 10:30:00, Context 1, Stream 7
#   Section: GPU Speed Of Light Throughput
#     sm__warps_active.avg.pct_of_peak        75.2 %
```

**详细的 Occupancy 报告**：

```bash
# 生成完整的 Occupancy 报告
ncu --set full --section Occupancy ./my_program

# 输出包括：
# - Theoretical Occupancy: 理论 Occupancy
# - Achieved Occupancy: 实际 Occupancy
# - Limiting Factor: 限制因素（寄存器、Shared Memory 等）
# - Block Size: Block 大小
# - Registers Per Thread: 每线程寄存器数
# - Shared Memory Per Block: 每 Block 的 Shared Memory
```

**分析限制因素**：

```bash
# 查看是什么限制了 Occupancy
ncu --metrics \
    launch__occupancy_limit_warps,\
    launch__occupancy_limit_blocks,\
    launch__occupancy_limit_registers,\
    launch__occupancy_limit_shared_mem \
    ./my_program

# 输出示例：
# launch__occupancy_limit_warps           64
# launch__occupancy_limit_blocks          32
# launch__occupancy_limit_registers       48  <- 寄存器是瓶颈
# launch__occupancy_limit_shared_mem      64
```

**可视化分析**：

```bash
# 生成 GUI 报告
ncu --set full -o profile_report ./my_program

# 然后在 Nsight Compute GUI 中打开 profile_report.ncu-rep
# GUI 提供：
# - Occupancy 图表
# - 资源使用可视化
# - 优化建议
# - 与理论峰值的对比
```

## 5.3 Occupancy 与性能的关系

### 高 Occupancy 不一定意味着高性能

这是 GPU 优化中最常见的误解之一。Occupancy 只是一个指标，不是目标。

**示例 1：计算密集型 Kernel**

```cpp
__global__ void compute_intensive(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        float x = data[tid];
        // 大量计算，少量内存访问
        for (int i = 0; i < 1000; i++) {
            x = sinf(x) * cosf(x) + sqrtf(fabsf(x));
        }
        data[tid] = x;
    }
}

// 配置 1：高 Occupancy（100%）
// Block 大小：256，每线程 16 个寄存器
// 性能：100 GFLOPS

// 配置 2：低 Occupancy（50%）
// Block 大小：256，每线程 64 个寄存器（更多寄存器用于优化）
// 性能：150 GFLOPS（更好！）

// 原因：更多寄存器允许编译器进行更好的优化
// 减少了寄存器溢出（spilling）到 Local Memory
```

**示例 2：内存密集型 Kernel**

```cpp
__global__ void memory_intensive(float* a, float* b, float* c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        c[tid] = a[tid] + b[tid];  // 简单的内存访问
    }
}

// 配置 1：低 Occupancy（50%）
// 性能：500 GB/s

// 配置 2：高 Occupancy（100%）
// 性能：800 GB/s（更好！）

// 原因：更多 Warp 可以更好地隐藏内存延迟
```

### 不同类型 Kernel 的 Occupancy 需求

**计算密集型 Kernel**：

```
特点：
- 大量算术运算
- 少量内存访问
- 指令延迟主要来自计算

Occupancy 需求：
- 中等 Occupancy（30-50%）通常足够
- 更重要的是指令级并行（ILP）
- 可以使用更多寄存器来提高 ILP

优化重点：
- 指令吞吐量
- 减少指令依赖
- 使用 FMA（Fused Multiply-Add）
```

**内存密集型 Kernel**：

```
特点：
- 少量算术运算
- 大量内存访问
- 指令延迟主要来自内存

Occupancy 需求：
- 高 Occupancy（70-100%）
- 需要更多 Warp 来隐藏内存延迟

优化重点：
- 内存带宽
- 内存合并访问
- 减少寄存器和 Shared Memory 使用以提高 Occupancy
```

**混合型 Kernel**：

```
特点：
- 计算和内存访问混合
- 需要权衡

Occupancy 需求：
- 中等到高 Occupancy（50-75%）
- 需要根据具体情况调整

优化重点：
- 平衡计算和内存访问
- 使用 Profiler 找到瓶颈
```

### 案例分析：优化 Occupancy 的实际效果

**案例 1：矩阵乘法**

```cpp
// 版本 1：朴素实现，高 Occupancy
__global__ void matmul_naive(float* A, float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
// Block 大小：16×16 = 256 线程
// 寄存器/线程：~20
// Shared Memory：0 KB
// Occupancy：100%
// 性能：500 GFLOPS

// 版本 2：使用 Shared Memory，中等 Occupancy
__global__ void matmul_shared(float* A, float* B, float* C, int N) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float sum = 0.0f;
    
    for (int tile = 0; tile < N / 16; tile++) {
        As[threadIdx.y][threadIdx.x] = A[row * N + tile * 16 + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(tile * 16 + threadIdx.y) * N + col];
        __syncthreads();
        
        for (int k = 0; k < 16; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }
    
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}
// Block 大小：16×16 = 256 线程
// 寄存器/线程：~30
// Shared Memory：2 KB
// Occupancy：75%
// 性能：2000 GFLOPS（4倍提升！）

// 原因：虽然 Occupancy 降低，但 Shared Memory 大大减少了 Global Memory 访问
```

**案例 2：归约（Reduction）**

```cpp
// 版本 1：高 Occupancy，但效率低
__global__ void reduce_v1(float* input, float* output, int n) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    shared[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();
    
    // 朴素的归约
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    
    if (tid == 0) output[blockIdx.x] = shared[0];
}
// Occupancy：100%
// 性能：100 GB/s
// 问题：Warp Divergence 严重

// 版本 2：优化的归约
__global__ void reduce_v2(float* input, float* output, int n) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    shared[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();
    
    // 优化的归约：避免 Divergence
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    
    if (tid == 0) output[blockIdx.x] = shared[0];
}
// Occupancy：100%
// 性能：300 GB/s（3倍提升！）
// 改进：减少了 Warp Divergence

// 版本 3：使用 Warp Shuffle
__global__ void reduce_v3(float* input, float* output, int n) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    float value = (gid < n) ? input[gid] : 0.0f;
    
    // Warp 内归约（无需 Shared Memory）
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    
    // 只需要 8 个 Shared Memory 槽位（每个 Warp 一个）
    __shared__ float warp_sums[8];
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    
    if (lane_id == 0) warp_sums[warp_id] = value;
    __syncthreads();
    
    // 最后的归约
    if (tid < 8) {
        value = warp_sums[tid];
        for (int offset = 4; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xff, value, offset);
        }
        if (tid == 0) output[blockIdx.x] = value;
    }
}
// Occupancy：100%
// 性能：450 GB/s（4.5倍提升！）
// 改进：使用 Warp Shuffle，减少 Shared Memory 使用和同步开销
```

## 5.4 性能优化策略

### 平衡 Occupancy 和资源使用

**策略 1：使用编译器标志控制寄存器使用**

```bash
# 限制每线程的最大寄存器数
nvcc -maxrregcount=32 kernel.cu

# 或者在 Kernel 级别控制
__global__ void __launch_bounds__(256, 4) my_kernel(float* data) {
    // 256: 每个 Block 的最大线程数
    // 4: 每个 SM 的最小 Block 数（可选）
    // 编译器会尝试使用更少的寄存器以达到目标
}
```

**策略 2：动态调整 Shared Memory 配置**

```cpp
// Hopper 允许配置 L1 Cache 和 Shared Memory 的比例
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

**策略 3：使用 Profiler 指导优化**

```bash
# 1. 首先分析当前性能
ncu --set full -o baseline ./my_program

# 2. 查看 Occupancy 和限制因素
ncu --metrics \
    sm__warps_active.avg.pct_of_peak,\
    launch__occupancy_limit_registers,\
    launch__occupancy_limit_shared_mem \
    ./my_program

# 3. 如果寄存器是瓶颈，尝试减少寄存器使用
# 重新编译：nvcc -maxrregcount=32 kernel.cu

# 4. 再次分析
ncu --set full -o optimized ./my_program

# 5. 对比性能
ncu --import baseline.ncu-rep optimized.ncu-rep
```

### 针对不同硬件架构的优化

**Ampere (A100) vs Hopper (H100)**：

```cpp
// 检测架构并调整配置
void launch_optimized_kernel(float* d_data, int n) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    int block_size;
    int smem_size;
    
    if (prop.major == 9) {  // Hopper
        // Hopper 有更多资源
        block_size = 512;
        smem_size = 64 * 1024;  // 64 KB
    } else if (prop.major == 8) {  // Ampere
        // Ampere 资源较少
        block_size = 256;
        smem_size = 48 * 1024;  // 48 KB
    } else {
        // 其他架构
        block_size = 256;
        smem_size = 32 * 1024;
    }
    
    int grid_size = (n + block_size - 1) / block_size;
    my_kernel<<<grid_size, block_size, smem_size>>>(d_data, n);
}
```

### 实用的性能优化检查清单

**1. Occupancy 检查**：
```
□ 使用 Nsight Compute 分析 Occupancy
□ 识别限制因素（寄存器、Shared Memory、Block 大小）
□ 评估是否需要提高 Occupancy（取决于 Kernel 类型）
```

**2. 资源使用检查**：
```
□ 检查寄存器使用（nvcc --ptxas-options=-v）
□ 检查 Shared Memory 使用
□ 考虑使用 __launch_bounds__ 控制资源
```

**3. Block 配置检查**：
```
□ Block 大小是 32 的倍数
□ Block 大小在 128-512 范围内（通常）
□ Grid 大小 >> SM 数量（确保负载均衡）
```

**4. 内存访问检查**：
```
□ 使用 Nsight Compute 检查内存合并
□ 检查 Global Memory 访问模式
□ 考虑使用 Shared Memory 优化
```

**5. 执行效率检查**：
```
□ 检查 Warp Divergence
□ 检查 Bank Conflict
□ 检查指令吞吐量
```

**6. 性能对比**：
```
□ 与理论峰值对比
□ 与其他实现对比
□ 在不同输入大小下测试
```

## 本节小结

本节深入探讨了 Occupancy 与性能优化：

- **Occupancy 定义**：活跃 Warp 数与最大 Warp 数的比率
- **影响因素**：寄存器、Shared Memory、Block 大小、硬件限制
- **工具使用**：CUDA Occupancy API 和 Nsight Compute
- **性能关系**：高 Occupancy 不一定意味着高性能
- **优化策略**：根据 Kernel 类型平衡 Occupancy 和资源使用

理解 Occupancy 的真正含义和它与性能的关系，是成为 GPU 性能优化专家的关键一步。

---

## 本章总结

本章全面介绍了 GPU 的线程和执行模型：

1. **线程层次结构**：Thread → Warp → Block → Grid
2. **SIMT 执行模型**：32 个线程同步执行，支持条件分支
3. **Warp 调度**：通过大量 Warp 隐藏延迟，零开销上下文切换
4. **Block 执行**：独立执行，Block 内同步，资源分配单位
5. **Occupancy 优化**：平衡资源使用和性能需求

掌握这些概念是编写高效 GPU 程序的基础。在后续章节中，我们将继续探讨内存模型、优化技术等更高级的主题。

