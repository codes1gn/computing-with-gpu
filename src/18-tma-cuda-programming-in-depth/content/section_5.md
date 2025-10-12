# 5. TMA 性能优化技术

在前面的章节中，我们学习了 TMA 的基本概念、Tensor Map 配置和异步编程模型。现在，我们将进入最激动人心的部分：性能优化。这是将理论知识转化为实际性能提升的关键。

性能优化是一门艺术，也是一门科学。它需要对硬件架构的深刻理解，对算法特性的准确把握，以及大量的实验和调优。在本章中，我们将系统地学习 TMA 性能优化的各个方面，从性能分析基础到高级优化技术，从理论分析到实际案例。

想象你是一个赛车手。你有一辆性能强大的赛车（TMA），但要赢得比赛，你需要知道如何驾驶它：何时加速，何时刹车，如何过弯。性能优化就是学习如何驾驶 TMA 这辆"赛车"，让它发挥出最大的性能。

## 5.1 性能分析基础：知己知彼，百战不殆

在优化 TMA 程序之前，我们需要理解如何衡量和分析性能。正如古人所说："知己知彼，百战不殆。"我们需要知道程序的瓶颈在哪里，才能有针对性地优化。

TMA 的性能主要由以下几个因素决定：
1. **内存带宽**：数据传输的速度
2. **计算吞吐量**：计算单元的利用率
3. **延迟隐藏**：流水线的效率
4. **同步开销**：屏障和同步的代价

让我们逐一深入理解这些因素。

### 5.1.1 关键性能指标：衡量成功的标尺

性能优化的第一步是建立衡量标准。没有度量，就没有改进。让我们详细了解 TMA 编程中的关键性能指标。

**1. 带宽利用率（Bandwidth Utilization）：数据高速公路的拥堵程度**

带宽利用率衡量的是我们使用了多少可用的内存带宽。想象内存带宽是一条高速公路，带宽利用率就是这条高速公路的拥堵程度。我们希望这条高速公路尽可能繁忙（但不是拥堵），这意味着我们充分利用了硬件的能力。

```cpp
// ========== 带宽利用率的计算 ==========

// 理论带宽：Hopper H100 HBM3
// 这是硬件能够提供的最大带宽
constexpr float THEORETICAL_BW = 3.35f;  // TB/s = 3350 GB/s

// 实际带宽计算
// 步骤 1：计算传输的数据量
float M = 4096, N = 4096;  // 矩阵大小
float data_size_bytes = M * N * sizeof(float);  // 字节数
float data_size_GB = data_size_bytes / (1024.0f * 1024.0f * 1024.0f);  // GB

// 步骤 2：测量实际时间
// 使用 CUDA Events 进行精确计时
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);
// 执行 TMA 操作
tmaKernel<<<grid, block>>>(tensorMap, output);
cudaEventRecord(stop);

cudaEventSynchronize(stop);
float time_ms;
cudaEventElapsedTime(&time_ms, start, stop);

// 步骤 3：计算实际带宽
float actual_BW = data_size_GB / (time_ms / 1000.0f);  // GB/s

// 步骤 4：计算利用率
float utilization = (actual_BW / (THEORETICAL_BW * 1000.0f)) * 100.0f;

printf("数据量: %.2f GB\n", data_size_GB);
printf("时间: %.2f ms\n", time_ms);
printf("实际带宽: %.2f GB/s\n", actual_BW);
printf("理论带宽: %.2f GB/s\n", THEORETICAL_BW * 1000.0f);
printf("带宽利用率: %.2f%%\n", utilization);

// ========== 带宽利用率的解读 ==========

// 优秀（> 80%）：
// - 内存系统被充分利用
// - TMA 配置合理
// - 流水线效率高
// 示例：utilization = 85%
// 解读：你已经接近硬件极限，进一步优化空间有限

// 良好（60% - 80%）：
// - 性能不错，但还有优化空间
// - 可能存在一些小的瓶颈
// 示例：utilization = 70%
// 解读：检查是否有 Bank Conflict、L2 缓存未命中等问题

// 需要优化（< 60%）：
// - 存在明显的性能问题
// - 需要仔细分析瓶颈
// 示例：utilization = 40%
// 解读：可能的问题：
//   - 流水线效率低（加载和计算没有重叠）
//   - Swizzle 配置不当（Bank Conflict）
//   - 数据传输粒度太小（无法充分利用带宽）
//   - 同步开销过大

// ========== 实际案例分析 ==========

// 案例 1：矩阵转置（内存密集型）
// 数据量：4096 × 4096 × 4 bytes = 64 MB
// 理论时间：64 MB / 3350 GB/s ≈ 0.019 ms
// 实际时间：0.025 ms
// 带宽利用率：(64 / 0.025) / 3350 ≈ 76%
// 分析：不错的性能，可能受到 Bank Conflict 影响

// 案例 2：GEMM（计算密集型）
// 数据量：3 × 4096 × 4096 × 4 bytes = 192 MB
// 计算量：2 × 4096^3 ≈ 137 GFLOPS
// 实际时间：0.5 ms
// 带宽利用率：(192 / 0.5) / 3350 ≈ 11%
// 分析：带宽利用率低是正常的，因为这是计算密集型操作
//       应该关注计算吞吐量而不是带宽利用率

// ========== 提高带宽利用率的技巧 ==========

// 技巧 1：增大传输粒度
// 小的传输无法充分利用带宽
// 推荐：每次传输至少 1 KB（256 个 FP32）

// 技巧 2：使用流水线
// 隐藏传输延迟，保持带宽持续利用

// 技巧 3：优化 Swizzle
// 避免 Bank Conflict，提高共享内存访问效率

// 技巧 4：使用 L2 提升
// 减少重复的全局内存访问

// 技巧 5：合并访问
// 确保全局内存访问是合并的（Coalesced）
```

**延迟隐藏效率（Latency Hiding Efficiency）**：

```cpp
// TMA 的主要优势是隐藏内存延迟
// 通过流水线实现计算和传输的重叠

// 理想情况：
// 传输时间和计算时间完全重叠
// 总时间 = max(传输时间, 计算时间)

// 延迟隐藏效率
float overlap_time = /* 重叠的时间 */;
float total_transfer_time = /* 总传输时间 */;
float hiding_efficiency = (overlap_time / total_transfer_time) * 100.0f;

// 目标：> 90%
```

**计算强度（Arithmetic Intensity）**：

```cpp
// 计算强度 = 计算操作数 / 内存访问字节数
// 单位：FLOP/Byte

// 示例：矩阵乘法 C = A * B
// A: [M, K], B: [K, N], C: [M, N]
float flops = 2.0f * M * N * K;  // 每个元素需要 K 次乘加
float bytes = (M * K + K * N + M * N) * sizeof(float);
float arithmetic_intensity = flops / bytes;

// 根据 Roofline 模型：
// - 如果 AI < 某个阈值：内存受限（Memory-Bound）
// - 如果 AI > 某个阈值：计算受限（Compute-Bound）

// 对于 Hopper H100：
// 峰值计算：1979 TFLOPS (FP16 Tensor Core)
// 峰值带宽：3.35 TB/s
// 平衡点：1979 / 3.35 ≈ 590 FLOP/Byte

// 如果 AI < 590：内存受限，TMA 优化很重要
// 如果 AI > 590：计算受限，应该优化计算部分
```

### 5.1.2 使用 Nsight Compute 分析 TMA 性能

```bash
# 编译程序
nvcc -arch=sm_90 -O3 tma_program.cu -o tma_program

# 使用 Nsight Compute 分析
ncu --set full --target-processes all ./tma_program

# 关键指标：
# 1. Memory Throughput
#    - 查看 HBM 带宽利用率
#    - 目标：> 80%

# 2. Compute Throughput
#    - 查看 Tensor Core 利用率
#    - 目标：> 80%

# 3. Warp State Statistics
#    - 查看 Warp 的状态分布
#    - 理想：大部分时间在 Active 状态

# 4. Memory Workload Analysis
#    - 查看 L1/L2 缓存命中率
#    - 查看内存事务效率

# 5. Scheduler Statistics
#    - 查看指令发射效率
#    - 查看 Stall 原因
```

## 5.2 流水线优化技术

流水线（Pipeline）是 TMA 性能优化的核心技术。通过流水线，我们可以实现数据传输和计算的重叠，从而显著提升性能。

### 5.2.1 单缓冲、双缓冲、多缓冲对比

**单缓冲（Single Buffer）**：

```cuda
__global__ void singleBufferKernel(
    CUtensorMap* tensorMap,
    float* output,
    int num_tiles
) {
    __shared__ alignas(128) float smem[16][16];
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    
    if (threadIdx.x == 0) {
        init(&barrier, blockDim.x);
    }
    __syncthreads();
    
    for (int tile = 0; tile < num_tiles; ++tile) {
        // 加载数据
        if (threadIdx.x == 0) {
            barrier.arrive_and_expect_tx(1);
            tma_load_2d(smem, tensorMap, tile, 0);
        }
        barrier.wait();
        
        // 计算
        // ...
        
        // 时间线：
        // |<- 加载 ->|<- 计算 ->|<- 加载 ->|<- 计算 ->|
        // 总时间 = (加载时间 + 计算时间) * num_tiles
    }
}
```

**双缓冲（Double Buffer）**：

```cuda
__global__ void doubleBufferKernel(
    CUtensorMap* tensorMap,
    float* output,
    int num_tiles
) {
    // 两个缓冲区
    __shared__ alignas(128) float smem[2][16][16];
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier[2];
    
    if (threadIdx.x == 0) {
        init(&barrier[0], blockDim.x);
        init(&barrier[1], blockDim.x);
    }
    __syncthreads();
    
    // 预加载第一批数据
    if (threadIdx.x == 0) {
        barrier[0].arrive_and_expect_tx(1);
        tma_load_2d(smem[0], tensorMap, 0, 0);
    }
    
    for (int tile = 0; tile < num_tiles; ++tile) {
        int curr_buf = tile % 2;
        int next_buf = 1 - curr_buf;
        
        // 预加载下一批数据
        if (tile + 1 < num_tiles && threadIdx.x == 0) {
            barrier[next_buf].arrive_and_expect_tx(1);
            tma_load_2d(smem[next_buf], tensorMap, tile + 1, 0);
        }
        
        // 等待当前批数据
        barrier[curr_buf].wait();
        
        // 计算（使用 curr_buf）
        // ...
        
        // 时间线：
        // 缓冲 0: |<- 加载 ->|<- 计算 ->|<- 加载 ->|<- 计算 ->|
        // 缓冲 1:            |<- 加载 ->|<- 计算 ->|<- 加载 ->|
        // 总时间 ≈ max(加载时间, 计算时间) * num_tiles
    }
}
```

**性能对比**：

```cpp
// 假设：
// - 加载时间：100 μs
// - 计算时间：80 μs
// - 迭代次数：100

// 单缓冲：
// 总时间 = (100 + 80) * 100 = 18,000 μs = 18 ms

// 双缓冲：
// 总时间 ≈ max(100, 80) * 100 = 10,000 μs = 10 ms
// 加速比：18 / 10 = 1.8x

// 如果计算时间 > 加载时间：
// 计算时间：120 μs
// 双缓冲总时间 ≈ 120 * 100 = 12,000 μs = 12 ms
// 加速比：(100 + 120) * 100 / 12,000 = 1.83x
```

### 5.2.2 多级流水线

对于更复杂的场景，可以使用多级流水线：

```cuda
__global__ void multiStagePipeline(
    CUtensorMap* tensorMapA,
    CUtensorMap* tensorMapB,
    float* output,
    int num_tiles
) {
    // 三个缓冲区：A, B, C
    __shared__ alignas(128) float smem_A[2][16][16];
    __shared__ alignas(128) float smem_B[2][16][16];
    __shared__ alignas(128) float smem_C[16][16];
    
    // 三组屏障
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier_A[2];
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier_B[2];
    
    // 初始化
    if (threadIdx.x == 0) {
        init(&barrier_A[0], blockDim.x);
        init(&barrier_A[1], blockDim.x);
        init(&barrier_B[0], blockDim.x);
        init(&barrier_B[1], blockDim.x);
    }
    __syncthreads();
    
    // 预加载
    if (threadIdx.x == 0) {
        barrier_A[0].arrive_and_expect_tx(1);
        tma_load_2d(smem_A[0], tensorMapA, 0, 0);
        
        barrier_B[0].arrive_and_expect_tx(1);
        tma_load_2d(smem_B[0], tensorMapB, 0, 0);
    }
    
    for (int tile = 0; tile < num_tiles; ++tile) {
        int curr = tile % 2;
        int next = 1 - curr;
        
        // 阶段 1：预加载下一批数据
        if (tile + 1 < num_tiles && threadIdx.x == 0) {
            barrier_A[next].arrive_and_expect_tx(1);
            tma_load_2d(smem_A[next], tensorMapA, tile + 1, 0);
            
            barrier_B[next].arrive_and_expect_tx(1);
            tma_load_2d(smem_B[next], tensorMapB, tile + 1, 0);
        }
        
        // 阶段 2：等待当前批数据
        barrier_A[curr].wait();
        barrier_B[curr].wait();
        
        // 阶段 3：计算
        // 例如：矩阵乘法 C = A * B
        // ...
        
        // 阶段 4：存储结果（可选）
        // ...
    }
}
```

## 5.3 与 Tensor Core 协同优化

TMA 和 Tensor Core 的协同使用是 Hopper 架构的一大亮点。

### 5.3.1 TMA + Tensor Core 的典型模式

```cuda
#include <cuda/pipeline>
#include <mma.h>

using namespace nvcuda;

__global__ void tmaWithTensorCore(
    CUtensorMap* tensorMapA,
    CUtensorMap* tensorMapB,
    float* C,
    int M, int N, int K
) {
    // 共享内存：存储 A 和 B 的分块
    __shared__ alignas(128) half smem_A[2][16][16];
    __shared__ alignas(128) half smem_B[2][16][16];
    
    // 寄存器：存储 Tensor Core 的累加器
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
    wmma::fill_fragment(acc_frag, 0.0f);
    
    // 异步屏障
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier[2];
    
    if (threadIdx.x == 0) {
        init(&barrier[0], blockDim.x);
        init(&barrier[1], blockDim.x);
    }
    __syncthreads();
    
    // 预加载第一批数据
    if (threadIdx.x == 0) {
        barrier[0].arrive_and_expect_tx(2);  // 期望 2 个传输（A 和 B）
        tma_load_2d(smem_A[0], tensorMapA, blockIdx.x, 0);
        tma_load_2d(smem_B[0], tensorMapB, 0, blockIdx.y);
    }
    
    // 主循环：遍历 K 维度
    int num_k_tiles = (K + 15) / 16;
    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        int curr = k_tile % 2;
        int next = 1 - curr;
        
        // 预加载下一批数据
        if (k_tile + 1 < num_k_tiles && threadIdx.x == 0) {
            barrier[next].arrive_and_expect_tx(2);
            tma_load_2d(smem_A[next], tensorMapA, blockIdx.x, k_tile + 1);
            tma_load_2d(smem_B[next], tensorMapB, k_tile + 1, blockIdx.y);
        }
        
        // 等待当前批数据
        barrier[curr].wait();
        
        // 使用 Tensor Core 计算
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
        
        wmma::load_matrix_sync(a_frag, smem_A[curr], 16);
        wmma::load_matrix_sync(b_frag, smem_B[curr], 16);
        
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }
    
    // 存储结果
    wmma::store_matrix_sync(C + blockIdx.x * 16 * N + blockIdx.y * 16, 
                           acc_frag, N, wmma::mem_row_major);
}
```

### 5.3.2 性能分析

```cpp
// 性能分析：TMA + Tensor Core

// 假设：
// - 矩阵大小：M = N = K = 4096
// - 分块大小：16x16
// - 数据类型：FP16

// 计算量：
float flops = 2.0f * M * N * K;  // 2 * 4096^3 ≈ 137 GFLOPS

// 数据传输量：
float bytes_A = M * K * sizeof(half);  // 4096 * 4096 * 2 = 32 MB
float bytes_B = K * N * sizeof(half);  // 4096 * 4096 * 2 = 32 MB
float bytes_C = M * N * sizeof(float); // 4096 * 4096 * 4 = 64 MB
float total_bytes = bytes_A + bytes_B + bytes_C;  // 128 MB

// 计算强度：
float AI = flops / total_bytes;  // 137 * 10^9 / 128 * 10^6 ≈ 1070 FLOP/Byte

// 对于 Hopper H100：
// 平衡点 ≈ 590 FLOP/Byte
// AI = 1070 > 590：计算受限

// 因此，这个 kernel 的性能主要受 Tensor Core 计算能力限制
// TMA 的优化可以确保 Tensor Core 不会因为数据饥饿而空闲
```

## 5.4 内存访问优化

### 5.4.1 Swizzle 模式的选择

```cpp
// Swizzle 模式的性能影响

// 场景 1：16x16 FP32 矩阵块
// 宽度：16 * 4 = 64 字节
// 推荐：64B Swizzle
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_64B;

// 性能测试结果（示例）：
// - 无 Swizzle：100 GB/s（存在 Bank Conflict）
// - 64B Swizzle：280 GB/s（无 Bank Conflict）
// 加速比：2.8x

// 场景 2：32x32 FP16 矩阵块
// 宽度：32 * 2 = 64 字节
// 推荐：64B Swizzle
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_64B;

// 场景 3：64x64 FP16 矩阵块
// 宽度：64 * 2 = 128 字节
// 推荐：128B Swizzle
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B;

// 通用规则：
// Swizzle 大小 = 数据块宽度（字节）
// 如果不确定，使用 128B Swizzle（最安全）
```

### 5.4.2 L2 缓存优化

```cpp
// L2 缓存提升策略

// 场景 1：高重用率数据（例如：GEMM 中的 A 和 B）
// 数据会被多个 CTA 访问
CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;

// 性能影响：
// - 第一次访问：从 HBM 加载（延迟 ~400 周期）
// - 后续访问：从 L2 命中（延迟 ~200 周期）
// 对于重用 10 次的数据：
// 平均延迟 = (400 + 9 * 200) / 10 = 220 周期
// vs 无 L2 提升：400 周期
// 加速比：400 / 220 ≈ 1.8x

// 场景 2：低重用率数据（例如：流式处理）
// 数据只访问一次
CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE;

// 避免污染 L2 缓存，为其他数据留出空间
```

### 5.4.3 对齐和填充

```cpp
// 内存对齐的重要性

// 不对齐的共享内存（错误）：
__shared__ float smem[16][16];  // 可能不对齐

// 对齐的共享内存（正确）：
__shared__ alignas(128) float smem[16][16];  // 128 字节对齐

// 性能影响：
// - 不对齐：TMA 可能需要多次传输
// - 对齐：TMA 可以使用最优的传输模式
// 性能差异：可达 2-3x

// 填充以避免 Bank Conflict：
// 不好的布局：
__shared__ float smem[32][32];  // 32 * 4 = 128 字节，正好是 Bank 周期

// 好的布局：
__shared__ float smem[32][33];  // 添加 1 列填充，打破周期性
```

## 5.5 调试和性能分析工具

### 5.5.1 使用 CUDA-MEMCHECK

```bash
# 检查内存错误
cuda-memcheck --tool memcheck ./tma_program

# 检查竞态条件
cuda-memcheck --tool racecheck ./tma_program

# 检查同步错误
cuda-memcheck --tool synccheck ./tma_program
```

### 5.5.2 使用 Nsight Systems

```bash
# 生成时间线
nsys profile --trace=cuda,nvtx ./tma_program

# 查看：
# - Kernel 执行时间
# - 内存传输时间
# - CPU-GPU 同步点
# - 流水线效率
```

### 5.5.3 性能计数器

```cuda
// 使用 CUDA Events 测量时间
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);
// ... kernel launch ...
cudaEventRecord(stop);

cudaEventSynchronize(stop);
float milliseconds = 0;
cudaEventElapsedTime(&milliseconds, start, stop);

printf("Kernel time: %.3f ms\n", milliseconds);

// 计算带宽
float bandwidth = (data_size_bytes / (1024.0f * 1024.0f * 1024.0f)) / 
                  (milliseconds / 1000.0f);
printf("Bandwidth: %.2f GB/s\n", bandwidth);
```

## 5.4 内存访问优化技巧：榨取每一分带宽

内存访问是 GPU 编程中最重要的优化方向之一。即使使用了 TMA，我们仍然需要优化内存访问模式以获得最佳性能。

### 5.4.1 合并访问优化

合并访问（Coalesced Access）是 GPU 内存优化的基础。

```cpp
// ========== 合并访问的原理 ==========

// GPU 内存访问的基本单位是 32 字节（一个缓存行）
// 如果一个 warp 的 32 个线程访问同一个缓存行，这是最高效的

// 示例 1：完美合并的访问
// 线程 0 访问地址 0x0000
// 线程 1 访问地址 0x0004
// 线程 2 访问地址 0x0008
// ...
// 线程 31 访问地址 0x007C
// 结果：4 个 32 字节的事务（128 字节）
// 效率：100%

// 示例 2：不合并的访问
// 线程 0 访问地址 0x0000
// 线程 1 访问地址 0x0100
// 线程 2 访问地址 0x0200
// ...
// 结果：32 个 32 字节的事务（1024 字节）
// 效率：12.5%（浪费了 8 倍的带宽！）

// ========== TMA 如何帮助合并访问 ==========

// TMA 自动处理地址计算和访问模式
// 只要 Tensor Map 配置正确，TMA 会生成合并的访问

// 好的配置：行主序（Row-Major）
uint64_t globalStrides[2] = {
    N * sizeof(float),  // 行步长：跨越一行
    sizeof(float)       // 列步长：连续（最重要！）
};

// 这个配置确保：
// - 同一行的元素在内存中连续
// - TMA 会生成合并的访问
// - 带宽利用率高

// 坏的配置：列主序（Column-Major）
uint64_t globalStrides[2] = {
    sizeof(float),      // 行步长：连续
    M * sizeof(float)   // 列步长：跨越一列（不连续！）
};

// 这个配置会导致：
// - 同一列的元素在内存中不连续
// - TMA 生成的访问不合并
// - 带宽利用率低

// ========== 验证合并访问 ==========

// 使用 Nsight Compute 查看：
// 1. 运行程序并收集数据
//    ncu --set full -o profile ./my_program
//
// 2. 查看 "Global Memory Load Efficiency"
//    - 效率 > 80%：访问是合并的 ✓
//    - 效率 < 50%：访问不合并，需要优化 ✗
//
// 3. 查看 "Global Memory Load Throughput"
//    - 接近理论峰值：配置正确 ✓
//    - 远低于理论峰值：配置有问题 ✗

// ========== 实际测试 ==========

// 测试场景：加载 4096×4096 的矩阵

// 配置 1：行主序（好）
// - 步长：[4096 * 4, 4]
// - 带宽：280 GB/s
// - 效率：84%

// 配置 2：列主序（坏）
// - 步长：[4, 4096 * 4]
// - 带宽：120 GB/s
// - 效率：36%

// 结论：正确的配置可以提升 2.3x 的性能！

// ========== 优化建议 ==========

// 建议 1：始终使用行主序
// 除非有特殊原因，否则使用行主序

// 建议 2：验证步长配置
// 使用公式验证：stride[i] = product(dim[i+1:]) * sizeof(T)

// 建议 3：测量实际性能
// 使用 Nsight Compute 验证配置是否正确
```

### 5.4.2 对齐优化

对齐（Alignment）是另一个重要的性能因素。

```cpp
// ========== 对齐的重要性 ==========

// GPU 内存访问对对齐有严格要求
// 未对齐的访问会导致额外的事务，降低性能

// 对齐要求：
// - 全局内存：128 字节对齐（推荐）
// - 共享内存：128 字节对齐（TMA 要求）
// - 数据结构：按元素大小对齐

// ========== 确保共享内存对齐 ==========

// 方法 1：使用 alignas 关键字（推荐）
__shared__ alignas(128) float smem[16][16];

// 方法 2：使用 __align__ 属性
__shared__ __align__(128) float smem[16][16];

// 方法 3：手动填充
__shared__ float smem[16][17];  // 添加一列填充

// ========== 检查对齐 ==========

__device__ void checkAlignment(void* ptr, const char* name) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);

    if (addr % 128 == 0) {
        printf("✓ %s is aligned to 128 bytes (addr = 0x%llx)\n",
               name, (unsigned long long)addr);
    } else {
        printf("✗ %s is NOT aligned (addr = 0x%llx, offset = %llu)\n",
               name, (unsigned long long)addr, addr % 128);
    }
}

// 在 kernel 中使用：
if (threadIdx.x == 0 && blockIdx.x == 0) {
    checkAlignment(smem, "smem");
}

// ========== 全局内存对齐 ==========

// cudaMalloc 自动保证 256 字节对齐
float* d_data;
cudaMalloc(&d_data, size);
// d_data 保证是 256 字节对齐的

// 但如果使用偏移，需要注意对齐
float* d_offset = d_data + 10;  // 可能不对齐！

// 正确做法：确保偏移是对齐的
size_t offset = 32;  // 128 字节对齐（32 个 float）
float* d_offset = d_data + offset;  // 仍然对齐

// ========== 对齐的性能影响 ==========

// 测试：对齐 vs 未对齐

// 场景 1：对齐的共享内存
__shared__ alignas(128) float smem[16][16];
// 性能：280 GB/s

// 场景 2：未对齐的共享内存
__shared__ float smem[16][16];  // 可能不对齐
// 性能：180 GB/s

// 性能差异：1.56x

// 结论：始终确保对齐！

// ========== 对齐的调试技巧 ==========

// 技巧 1：使用 cuda-memcheck 检查对齐
// cuda-memcheck --tool memcheck ./my_program

// 技巧 2：使用 Nsight Compute 查看
// 查看 "Uncoalesced Global Accesses" 指标

// 技巧 3：在代码中添加断言
#define CHECK_ALIGNMENT(ptr, alignment) \
    assert(reinterpret_cast<uintptr_t>(ptr) % alignment == 0)

// 使用：
CHECK_ALIGNMENT(smem, 128);
```

### 5.4.3 数据重用优化

数据重用（Data Reuse）是提高性能的关键。

```cpp
// ========== 数据重用的层次 ==========

// GPU 内存层次结构（从快到慢）：
// 1. 寄存器（Registers）
//    - 容量：~64 KB per SM
//    - 延迟：~1 时钟周期
//    - 带宽：~20 TB/s
//
// 2. 共享内存（Shared Memory）
//    - 容量：~100-200 KB per SM
//    - 延迟：~20-30 时钟周期
//    - 带宽：~10 TB/s
//
// 3. L1 缓存（L1 Cache）
//    - 容量：~128 KB per SM
//    - 延迟：~30-40 时钟周期
//    - 带宽：~5 TB/s
//
// 4. L2 缓存（L2 Cache）
//    - 容量：~50 MB（整个 GPU）
//    - 延迟：~200 时钟周期
//    - 带宽：~3 TB/s
//
// 5. 全局内存（Global Memory / HBM）
//    - 容量：~80 GB
//    - 延迟：~400-800 时钟周期
//    - 带宽：~3.35 TB/s

// ========== 优化数据重用的策略 ==========

// 策略 1：增加 tile 大小
// 更大的 tile 意味着更多的数据重用

// 小 tile（8×8）：
// - 每个元素被重用 8 次
// - 数据重用率：8x
// - 共享内存占用：256 bytes

// 大 tile（16×16）：
// - 每个元素被重用 16 次
// - 数据重用率：16x
// - 共享内存占用：1 KB

// 超大 tile（32×32）：
// - 每个元素被重用 32 次
// - 数据重用率：32x
// - 共享内存占用：4 KB

// 选择原则：
// - 在共享内存限制内，尽可能使用大 tile
// - 平衡数据重用和并行度

// 策略 2：使用 L2 提升
// 对于高重用的数据，使用 L2 提升

CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;

// L2 提升的效果：
// - 第一次访问：从 HBM 加载（延迟 ~400 周期）
// - 后续访问：从 L2 命中（延迟 ~200 周期）

// 对于重用 10 次的数据：
// 平均延迟 = (400 + 9 * 200) / 10 = 220 周期
// vs 无 L2 提升：400 周期
// 加速比：400 / 220 ≈ 1.8x

// 策略 3：优化计算顺序
// 按照数据局部性组织计算

// 不好的顺序：
for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < K; ++k) {
            C[i][j] += A[i][k] * B[k][j];
        }
    }
}
// 问题：A 和 B 的重用率低

// 好的顺序（分块）：
for (int ii = 0; ii < M; ii += TILE_M) {
    for (int jj = 0; jj < N; jj += TILE_N) {
        for (int kk = 0; kk < K; kk += TILE_K) {
            // 加载 A[ii:ii+TILE_M][kk:kk+TILE_K] 到共享内存
            // 加载 B[kk:kk+TILE_K][jj:jj+TILE_N] 到共享内存
            // 在共享内存中计算
            // A 和 B 的重用率都很高
        }
    }
}

// ========== 测量数据重用 ==========

// 使用 Nsight Compute 查看：
// 1. L2 Cache Hit Rate
//    - > 80%：数据重用良好 ✓
//    - < 50%：数据重用不足 ✗
//
// 2. Shared Memory Efficiency
//    - > 90%：共享内存使用良好 ✓
//    - < 70%：可能有 Bank Conflict ✗
//
// 3. Memory Workload Analysis
//    - 查看数据重用模式
//    - 识别优化机会

// ========== 实际例子：GEMM ==========

// 场景：矩阵乘法 C = A * B
// 矩阵大小：M = N = K = 4096

// 方法 1：朴素实现（无分块）
// - A 的重用率：N = 4096
// - B 的重用率：M = 4096
// - L2 命中率：~20%
// - 性能：5 TFLOPS

// 方法 2：分块实现（16×16 tile）
// - A 的重用率：16 * 4096 = 65536
// - B 的重用率：16 * 4096 = 65536
// - L2 命中率：~75%
// - 性能：15 TFLOPS

// 方法 3：分块 + L2 提升
// - A 的重用率：16 * 4096 = 65536
// - B 的重用率：16 * 4096 = 65536
// - L2 命中率：~85%
// - 性能：18 TFLOPS

// 结论：数据重用优化可以提升 3.6x 的性能！
```

## 5.5 调试和性能分析工具：找到瓶颈的利器

### 5.5.1 Nsight Compute 深入使用

Nsight Compute 是 NVIDIA 提供的强大的性能分析工具，可以帮助我们深入分析 TMA 程序的性能。

```bash
# ========== 基本使用 ==========

# 1. 运行程序并收集性能数据
ncu --set full -o profile ./tma_program

# 参数说明：
# --set full：收集完整的性能数据（包括所有 section）
# -o profile：输出文件名（会生成 profile.ncu-rep）
# ./tma_program：要分析的程序

# 2. 查看报告（GUI）
ncu-ui profile.ncu-rep

# 3. 查看报告（命令行）
ncu --import profile.ncu-rep

# ========== 高级使用 ==========

# 只分析特定的 kernel
ncu --kernel-name "myKernel" -o profile ./tma_program

# 只分析特定的 kernel 实例（第 5 次调用）
ncu --kernel-name "myKernel" --launch-skip 4 --launch-count 1 -o profile ./tma_program

# 只运行特定的 section（更快）
ncu --set full --section MemoryWorkloadAnalysis -o profile ./tma_program

# 可用的 section：
# - SpeedOfLight：速度概览
# - MemoryWorkloadAnalysis：内存工作负载分析
# - ComputeWorkloadAnalysis：计算工作负载分析
# - SchedulerStats：调度器统计
# - WarpStateStats：Warp 状态统计

# 收集多次运行的数据（更准确）
ncu --set full --launch-count 10 -o profile ./tma_program

# 使用指标过滤（只收集特定指标）
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed -o profile ./tma_program

# ========== 关键指标解读 ==========

# 1. Memory Throughput（内存吞吐量）
# 位置：Memory Workload Analysis -> Global Memory
#
# 指标：
# - Global Memory Load Throughput：全局内存加载吞吐量
# - Global Memory Store Throughput：全局内存存储吞吐量
# - Global Memory Throughput：总吞吐量
#
# 解读：
# - > 80% 的理论峰值：优秀 ✓
# - 60-80%：良好
# - < 60%：需要优化 ✗
#
# 如果低于 60%，检查：
# - 访问模式是否合并（Global Memory Load Efficiency）
# - 是否有 Bank Conflict（Shared Memory Conflicts）
# - 是否有未对齐的访问（Uncoalesced Global Accesses）

# 2. Compute Throughput（计算吞吐量）
# 位置：Compute Workload Analysis
#
# 指标：
# - SM Throughput：SM 吞吐量
# - FP32 Throughput：FP32 计算吞吐量
# - Tensor Core Throughput：Tensor Core 吞吐量
#
# 解读：
# - > 70% 的理论峰值：优秀 ✓
# - 50-70%：良好
# - < 50%：需要优化 ✗
#
# 如果低于 50%，检查：
# - 是否有足够的并行度（Occupancy）
# - 是否有数据依赖（Execution Dependency）
# - 是否有分支发散（Branch Divergence）

# 3. Warp Stall Reasons（Warp 停滞原因）
# 位置：Scheduler Stats -> Warp Stall Reasons
#
# 常见原因：
# - Memory Throttle：内存访问延迟（最常见）
# - Execution Dependency：数据依赖
# - Synchronization：同步等待
# - Not Selected：没有被调度
# - Math Pipe Throttle：计算单元繁忙
#
# 解读：
# - Memory Throttle > 50%：内存受限，考虑流水线
# - Execution Dependency > 30%：数据依赖严重，优化算法
# - Synchronization > 20%：同步过于频繁，减少同步

# 4. L2 Cache Hit Rate（L2 缓存命中率）
# 位置：Memory Workload Analysis -> L2 Cache
#
# 指标：
# - L2 Hit Rate：L2 缓存命中率
# - L2 Throughput：L2 吞吐量
#
# 解读：
# - > 80%（对于有数据重用的操作）：优秀 ✓
# - 50-80%：良好
# - < 50%：需要优化 ✗
#
# 如果低于 50%，检查：
# - 是否使用了 L2 提升（L2 Promotion）
# - 数据重用模式是否合理
# - 工作集是否太大（超过 L2 容量）

# 5. Shared Memory Efficiency（共享内存效率）
# 位置：Memory Workload Analysis -> Shared Memory
#
# 指标：
# - Shared Memory Efficiency：共享内存效率
# - Shared Memory Bank Conflicts：Bank Conflict 数量
#
# 解读：
# - > 90%：优秀 ✓
# - 70-90%：良好
# - < 70%：需要优化 ✗
#
# 如果低于 70%，检查：
# - 是否有 Bank Conflict（Bank Conflicts per Access）
# - Swizzle 配置是否正确
# - 访问模式是否优化

# ========== 实际分析示例 ==========

# 场景：分析一个 TMA GEMM kernel

# 步骤 1：收集数据
$ ncu --set full -o gemm_profile ./gemm_tma

# 步骤 2：查看 Summary
# 打开 ncu-ui，查看 Summary 页面
#
# 观察到：
# - Compute Throughput: 45%（低！）
# - Memory Throughput: 85%（好）
# - 结论：计算受限，但利用率低

# 步骤 3：查看 Warp Stall Reasons
# 切换到 Scheduler Stats 页面
#
# 观察到：
# - Memory Throttle: 60%（主要原因）
# - Execution Dependency: 20%
# - 结论：内存访问延迟导致计算单元空闲

# 步骤 4：查看 Memory Workload Analysis
# 切换到 Memory Workload Analysis 页面
#
# 观察到：
# - L2 Hit Rate: 40%（低！）
# - Global Memory Load Efficiency: 85%（好）
# - 结论：L2 缓存未命中率高

# 步骤 5：优化
# 根据分析结果，采取以下优化：
# 1. 添加 L2 提升
# 2. 实现双缓冲流水线
# 3. 增大 tile 大小

# 步骤 6：重新分析
$ ncu --set full -o gemm_profile_opt ./gemm_tma_opt

# 结果：
# - Compute Throughput: 70%（提升！）
# - L2 Hit Rate: 75%（提升！）
# - 性能提升：1.8x

# ========== Nsight Compute 的高级功能 ==========

# 功能 1：对比两个 profile
ncu --import profile1.ncu-rep profile2.ncu-rep

# 功能 2：导出为 CSV
ncu --csv --import profile.ncu-rep > metrics.csv

# 功能 3：使用自定义指标
ncu --metrics "sm__throughput.avg.pct_of_peak_sustained_elapsed,\
               dram__throughput.avg.pct_of_peak_sustained_elapsed" \
    -o profile ./tma_program

# 功能 4：生成报告
ncu --import profile.ncu-rep --page details --print-summary stdout

# 功能 5：远程分析
# 在远程机器上运行：
ncu --mode=launch-and-attach --target-processes all ./tma_program

# 在本地机器上连接：
ncu-ui --remote <remote-ip>
```

### 5.5.2 常见性能问题诊断

让我们系统地学习如何诊断和解决常见的性能问题。

```cpp
// ========== 问题 1：低带宽利用率 ==========

// 症状：
// - Memory Throughput < 60%
// - 程序运行时间长
// - Nsight Compute 显示 "Memory Underutilized"

// 可能原因：
// 1. 传输粒度太小
// 2. 访问模式不合并
// 3. 有大量的小传输

// 诊断步骤：

// 步骤 1：检查 tile 大小
printf("Tile size: %d × %d = %d elements = %d bytes\n",
       TILE_M, TILE_N, TILE_M * TILE_N, TILE_M * TILE_N * sizeof(float));
// 如果 < 1 KB，考虑增大

// 步骤 2：检查访问模式
// 使用 Nsight Compute 的 Memory Workload Analysis
// 查看 "Global Memory Load Efficiency"
// 如果 < 80%，访问不合并

// 步骤 3：检查传输次数
int num_transfers = (M / TILE_M) * (N / TILE_N);
printf("Total transfers: %d\n", num_transfers);
// 如果非常大（> 10000），考虑增大 tile

// 步骤 4：检查步长配置
printf("Strides: [%llu, %llu]\n",
       globalStrides[0], globalStrides[1]);
// 验证步长是否正确

// 解决方案：
// - 增大 tile 大小（例如从 8×8 到 16×16）
// - 优化 Tensor Map 的步长配置
// - 合并多个小传输

// 示例：优化前后对比
// 优化前：
// - Tile 大小：8×8 = 64 元素 = 256 bytes
// - 传输次数：(4096/8) * (4096/8) = 262144
// - 带宽：150 GB/s（45% 利用率）

// 优化后：
// - Tile 大小：16×16 = 256 元素 = 1 KB
// - 传输次数：(4096/16) * (4096/16) = 65536
// - 带宽：280 GB/s（84% 利用率）

// 性能提升：1.87x

// ========== 问题 2：低计算利用率 ==========

// 症状：
// - Compute Throughput < 50%
// - Warp Stall Reasons 显示 "Memory Throttle" 很高
// - 计算和传输没有重叠

// 可能原因：
// 1. 没有使用流水线
// 2. 计算时间太短，无法隐藏传输延迟
// 3. 同步过于频繁

// 诊断步骤：

// 步骤 1：测量加载和计算时间
__device__ uint64_t load_time = 0;
__device__ uint64_t compute_time = 0;

// 在 kernel 中：
uint64_t start = clock64();
// TMA 加载
barrier.wait();
uint64_t mid = clock64();
// 计算
uint64_t end = clock64();

if (threadIdx.x == 0) {
    atomicAdd(&load_time, mid - start);
    atomicAdd(&compute_time, end - mid);
}

// 步骤 2：计算比例
float ratio = (float)compute_time / load_time;
printf("Compute/Load ratio: %.2f\n", ratio);
// 如果 < 1.0，流水线效果有限
// 如果 > 2.0，流水线效果显著

// 步骤 3：检查 Warp Stall Reasons
// 使用 Nsight Compute 查看
// 如果 Memory Throttle > 50%，需要流水线

// 解决方案：
// - 实现双缓冲流水线
// - 增加计算量（例如增大 tile）
// - 减少同步次数

// 示例：优化前后对比
// 优化前（单缓冲）：
// - 加载时间：300 周期
// - 计算时间：100 周期
// - 总时间：(300 + 100) * 64 = 25600 周期
// - 计算利用率：100 / 400 = 25%

// 优化后（双缓冲）：
// - 加载和计算重叠
// - 总时间：300 + 300 * 63 = 19200 周期
// - 计算利用率：100 / 300 = 33%

// 性能提升：1.33x

// ========== 问题 3：高 L2 缓存未命中率 ==========

// 症状：
// - L2 Hit Rate < 50%
// - Memory Throughput 不高但 Compute Throughput 也不高
// - Warp Stall Reasons 显示 "Memory Throttle"

// 可能原因：
// 1. 没有使用 L2 提升
// 2. 数据重用不足
// 3. 工作集太大，超过 L2 容量

// 诊断步骤：

// 步骤 1：检查是否使用了 L2 提升
// 查看 Tensor Map 配置
printf("L2 Promotion: %s\n",
       l2Promotion == CU_TENSOR_MAP_L2_PROMOTION_L2_128B ? "Enabled" : "Disabled");

// 步骤 2：计算工作集大小
size_t working_set = TILE_M * TILE_N * sizeof(float) * num_active_tiles;
printf("Working set: %.2f MB\n", working_set / 1e6);
printf("L2 capacity: 50 MB (H100)\n");
// 如果工作集 > L2 容量的 50%，L2 提升效果有限

// 步骤 3：分析数据重用
int reuse_count = /* 每个数据被访问的次数 */;
printf("Data reuse count: %d\n", reuse_count);
// 如果 < 2，L2 提升没有意义

// 解决方案：
// - 添加 L2 提升（如果数据重用 > 2）
// - 优化数据重用模式
// - 减小工作集大小

// 示例：优化前后对比
// 优化前（无 L2 提升）：
// - L2 Hit Rate: 40%
// - 平均延迟：400 * 0.6 + 200 * 0.4 = 320 周期

// 优化后（有 L2 提升）：
// - L2 Hit Rate: 75%
// - 平均延迟：400 * 0.25 + 200 * 0.75 = 250 周期

// 性能提升：320 / 250 = 1.28x

// ========== 问题 4：Bank Conflict ==========

// 症状：
// - Shared Memory Efficiency < 70%
// - Nsight Compute 显示 "Bank Conflicts"
// - 共享内存访问很慢

// 可能原因：
// 1. Swizzle 配置不正确
// 2. 访问模式导致冲突
// 3. 没有使用 Swizzle

// 诊断步骤：

// 步骤 1：检查 Swizzle 配置
printf("Swizzle: %s\n",
       swizzle == CU_TENSOR_MAP_SWIZZLE_128B ? "128B" : "None");

// 步骤 2：使用 Nsight Compute 查看
// Memory Workload Analysis -> Shared Memory
// 查看 "Bank Conflicts per Access"
// 如果 > 1.0，有冲突

// 步骤 3：分析访问模式
// 检查线程如何访问共享内存
// 是否有多个线程访问同一个 bank

// 解决方案：
// - 使用合适的 Swizzle 模式（通常是 128B）
// - 确保共享内存对齐
// - 优化访问模式

// 示例：优化前后对比
// 优化前（无 Swizzle）：
// - Bank Conflicts per Access: 2.5
// - Shared Memory Efficiency: 40%
// - 性能：100 GB/s

// 优化后（128B Swizzle）：
// - Bank Conflicts per Access: 0.1
// - Shared Memory Efficiency: 95%
// - 性能：280 GB/s

// 性能提升：2.8x
```

### 5.5.3 使用 Nsight Systems 进行系统级分析

Nsight Systems 用于分析整个应用的性能，包括 CPU 和 GPU 的交互。

```bash
# ========== Nsight Systems 基本使用 ==========

# 1. 收集数据
nsys profile -o timeline ./tma_program

# 2. 查看报告（GUI）
nsys-ui timeline.nsys-rep

# 3. 查看报告（命令行）
nsys stats timeline.nsys-rep

# ========== 高级使用 ==========

# 只收集 CUDA API 和 kernel 信息
nsys profile --trace=cuda,nvtx -o timeline ./tma_program

# 收集更详细的信息
nsys profile --trace=cuda,nvtx,osrt,cudnn,cublas -o timeline ./tma_program

# 设置采样频率
nsys profile --sample=cpu --cpuctxsw=none -o timeline ./tma_program

# ========== 关键指标 ==========

# 1. Kernel 执行时间
# - 查看每个 kernel 的执行时间
# - 识别最耗时的 kernel

# 2. CPU-GPU 同步
# - 查看 cudaDeviceSynchronize 的调用
# - 识别不必要的同步

# 3. 内存传输
# - 查看 cudaMemcpy 的时间
# - 识别内存传输瓶颈

# 4. Kernel 并发
# - 查看多个 kernel 是否并发执行
# - 识别并发机会

# ========== 实际分析示例 ==========

# 场景：分析一个完整的深度学习训练循环

# 步骤 1：收集数据
$ nsys profile --trace=cuda,nvtx -o training_timeline ./train

# 步骤 2：查看 Timeline
# 打开 nsys-ui，查看 Timeline 视图
#
# 观察到：
# - Kernel 之间有明显的间隙
# - 有频繁的 cudaDeviceSynchronize 调用
# - 内存传输和计算没有重叠

# 步骤 3：优化
# - 移除不必要的同步
# - 使用 CUDA Stream 实现并发
# - 使用 Pinned Memory 加速传输

# 步骤 4：重新分析
$ nsys profile --trace=cuda,nvtx -o training_timeline_opt ./train_opt

# 结果：
# - Kernel 间隙减少
# - 同步次数减少
# - 性能提升：1.5x
```

## 5.6 Roofline 模型分析

Roofline 模型是一个强大的性能分析工具，可以帮助我们理解程序的性能瓶颈。

### 5.6.1 Roofline 模型基础

```cpp
// ========== Roofline 模型的概念 ==========

// Roofline 模型将性能分为两个区域：
// 1. 内存受限区域（Memory-Bound）
// 2. 计算受限区域（Compute-Bound）

// 关键参数：
// - 峰值计算性能（Peak Compute）：GPU 的最大计算能力
// - 峰值内存带宽（Peak Bandwidth）：GPU 的最大内存带宽
// - 计算强度（Arithmetic Intensity, AI）：FLOP / Byte

// Roofline 公式：
// Performance = min(Peak Compute, AI * Peak Bandwidth)

// 对于 H100 GPU：
// - Peak Compute (FP32)：60 TFLOPS
// - Peak Compute (FP16 with Tensor Core)：1979 TFLOPS
// - Peak Bandwidth：3.35 TB/s

// 平衡点（Ridge Point）：
// AI_balance = Peak Compute / Peak Bandwidth
//            = 60 * 10^12 / 3.35 * 10^12
//            ≈ 18 FLOP/Byte（FP32）
//            ≈ 590 FLOP/Byte（FP16 with Tensor Core）

// ========== 使用 Roofline 模型分析程序 ==========

// 步骤 1：计算计算强度（AI）
// AI = FLOP / Byte

// 示例 1：矩阵转置
// - FLOP：0（只有内存访问，没有计算）
// - Byte：2 * M * N * sizeof(float)（读 + 写）
// - AI = 0 FLOP/Byte
// - 结论：内存受限

// 示例 2：向量加法
// - FLOP：M * N（一次加法）
// - Byte：3 * M * N * sizeof(float)（读 A + 读 B + 写 C）
// - AI = 1 / (3 * 4) ≈ 0.083 FLOP/Byte
// - 结论：内存受限

// 示例 3：矩阵乘法（朴素实现）
// - FLOP：2 * M * N * K
// - Byte：(M * K + K * N + M * N) * sizeof(float)
// - AI = 2 * M * N * K / ((M * K + K * N + M * N) * 4)
// - 对于 M = N = K = 4096：AI ≈ 2730 FLOP/Byte
// - 结论：计算受限

// 示例 4：矩阵乘法（分块实现）
// - 通过分块，可以重用数据，提高 AI
// - AI 可以达到 10000+ FLOP/Byte
// - 结论：计算受限

// 步骤 2：确定性能上限
// Performance_max = min(Peak Compute, AI * Peak Bandwidth)

// 示例 1：矩阵转置（AI = 0）
// Performance_max = 0 * 3.35 TB/s = 0 TFLOPS
// 实际性能受内存带宽限制：~280 GB/s

// 示例 2：向量加法（AI = 0.083）
// Performance_max = 0.083 * 3.35 = 0.28 TFLOPS
// 实际性能：~0.25 TFLOPS（89% 峰值）

// 示例 3：矩阵乘法（AI = 2730）
// Performance_max = min(60, 2730 * 3.35) = 60 TFLOPS
// 实际性能：~50 TFLOPS（83% 峰值）

// 步骤 3：优化策略
// - 如果 AI < AI_balance：内存受限，优化内存访问
// - 如果 AI > AI_balance：计算受限，优化计算效率

// ========== Roofline 模型的可视化 ==========

void plotRoofline() {
    printf("Roofline Model for H100 GPU (FP32)\n\n");

    double peak_compute = 60.0;  // TFLOPS
    double peak_bandwidth = 3.35;  // TB/s
    double ridge_point = peak_compute / peak_bandwidth;  // FLOP/Byte

    printf("Peak Compute: %.2f TFLOPS\n", peak_compute);
    printf("Peak Bandwidth: %.2f TB/s\n", peak_bandwidth);
    printf("Ridge Point: %.2f FLOP/Byte\n\n", ridge_point);

    printf("AI (FLOP/Byte) | Performance (TFLOPS) | Region\n");
    printf("---------------|---------------------|-------------\n");

    double ai_values[] = {0.1, 1, 10, 18, 50, 100, 1000};

    for (int i = 0; i < 7; ++i) {
        double ai = ai_values[i];
        double perf = (ai < ridge_point) ?
                      ai * peak_bandwidth :
                      peak_compute;

        const char* region = (ai < ridge_point) ?
                            "Memory-Bound" :
                            "Compute-Bound";

        printf("%14.2f | %19.2f | %s\n", ai, perf, region);
    }

    printf("\n");
    printf("Optimization Strategy:\n");
    printf("- AI < %.2f: Optimize memory access (coalescing, caching, etc.)\n",
           ridge_point);
    printf("- AI > %.2f: Optimize computation (use Tensor Core, reduce operations, etc.)\n",
           ridge_point);
}

// ========== 实际应用：优化矩阵乘法 ==========

// 初始实现：朴素矩阵乘法
// - AI ≈ 2730 FLOP/Byte
// - 理论性能：60 TFLOPS
// - 实际性能：12 TFLOPS（20% 峰值）
// - 瓶颈：计算效率低

// 优化 1：使用 TMA
// - AI ≈ 2730 FLOP/Byte（不变）
// - 理论性能：60 TFLOPS
// - 实际性能：16 TFLOPS（27% 峰值）
// - 提升：1.33x

// 优化 2：使用 TMA + 流水线
// - AI ≈ 2730 FLOP/Byte（不变）
// - 理论性能：60 TFLOPS
// - 实际性能：18 TFLOPS（30% 峰值）
// - 提升：1.5x

// 优化 3：使用 TMA + 流水线 + Tensor Core
// - AI ≈ 2730 FLOP/Byte（不变）
// - 理论性能：1979 TFLOPS（FP16）
// - 实际性能：1370 TFLOPS（69% 峰值）
// - 提升：114x（相对于初始实现）

// 结论：
// - Roofline 模型帮助我们识别瓶颈
// - 对于计算受限的操作，使用 Tensor Core 是关键
// - 对于内存受限的操作，优化内存访问是关键
```

### 5.6.2 使用 Roofline 模型指导优化

```cpp
// ========== Roofline 模型的实际应用 ==========

// 步骤 1：测量当前性能
// 使用 Nsight Compute 测量实际性能

// 步骤 2：计算计算强度（AI）
double flops = /* 计算量 */;
double bytes = /* 数据量 */;
double ai = flops / bytes;

// 步骤 3：确定性能上限
double peak_compute = 60.0;  // TFLOPS (FP32)
double peak_bandwidth = 3.35;  // TB/s
double ridge_point = peak_compute / peak_bandwidth;

double performance_limit = (ai < ridge_point) ?
                          ai * peak_bandwidth :
                          peak_compute;

// 步骤 4：分析差距
double actual_performance = /* 实际性能 */;
double efficiency = actual_performance / performance_limit * 100.0;

printf("Arithmetic Intensity: %.2f FLOP/Byte\n", ai);
printf("Performance Limit: %.2f TFLOPS\n", performance_limit);
printf("Actual Performance: %.2f TFLOPS\n", actual_performance);
printf("Efficiency: %.2f%%\n", efficiency);

// 步骤 5：优化策略
if (ai < ridge_point) {
    printf("Memory-Bound: Optimize memory access\n");
    printf("- Use TMA for efficient data transfer\n");
    printf("- Implement pipeline to hide latency\n");
    printf("- Use L2 promotion for data reuse\n");
} else {
    printf("Compute-Bound: Optimize computation\n");
    printf("- Use Tensor Core for matrix operations\n");
    printf("- Reduce unnecessary operations\n");
    printf("- Improve instruction-level parallelism\n");
}

// ========== 实际优化案例 ==========

// 案例 1：矩阵转置（内存受限）
// - AI = 0 FLOP/Byte
// - 理论性能：受带宽限制
// - 优化前：150 GB/s（45% 峰值）
// - 优化后（TMA + 流水线）：280 GB/s（84% 峰值）
// - 提升：1.87x

// 案例 2：GEMM（计算受限）
// - AI = 2730 FLOP/Byte
// - 理论性能：60 TFLOPS（FP32）
// - 优化前：12 TFLOPS（20% 峰值）
// - 优化后（TMA + 流水线）：18 TFLOPS（30% 峰值）
// - 进一步优化（Tensor Core）：1370 TFLOPS（69% 峰值，FP16）
// - 总提升：114x

// 结论：
// - Roofline 模型帮助识别瓶颈
// - 针对性优化可以显著提升性能
// - 对于计算受限的操作，使用 Tensor Core 是关键
```

## 5.7 TMA 性能优化的完整工作流

### 5.7.1 优化工作流

```cpp
// ========== TMA 性能优化的完整工作流 ==========

// 阶段 1：基准测试
// 1. 实现基本版本（无优化）
// 2. 测量性能
// 3. 建立基准

// 阶段 2：性能分析
// 1. 使用 Nsight Compute 分析
ncu --set full -o baseline ./program

// 2. 查看关键指标
// - Memory Throughput
// - Compute Throughput
// - L2 Hit Rate
// - Warp Stall Reasons

// 3. 使用 Roofline 模型分析
// - 计算 AI
// - 确定瓶颈（内存 vs 计算）

// 阶段 3：优化实施
// 如果内存受限：
// 1. 使用 TMA 替代手动内存拷贝
// 2. 实现双缓冲流水线
// 3. 使用 L2 提升
// 4. 优化访问模式（合并、对齐）

// 如果计算受限：
// 1. 使用 Tensor Core
// 2. 优化算法
// 3. 减少不必要的操作

// 阶段 4：验证和迭代
// 1. 重新测量性能
ncu --set full -o optimized ./program_opt

// 2. 对比优化前后
ncu --import baseline.ncu-rep optimized.ncu-rep

// 3. 如果未达到目标，返回阶段 2

// 阶段 5：最终验证
// 1. 在不同输入大小上测试
// 2. 验证正确性
// 3. 测量端到端性能

// ========== 优化检查清单 ==========

// [ ] 1. 是否使用了 TMA？
// [ ] 2. 是否实现了流水线？
// [ ] 3. 是否选择了合适的 tile 大小？
// [ ] 4. 是否使用了合适的 Swizzle 模式？
// [ ] 5. 是否使用了 L2 提升？
// [ ] 6. 是否优化了内存访问模式？
// [ ] 7. 是否与 Tensor Core 协同（如果适用）？
// [ ] 8. 是否处理了边界情况？
// [ ] 9. 是否使用了性能分析工具验证？
// [ ] 10. 是否达到了性能目标？

// ========== 性能目标 ==========

// 内存密集型操作：
// - 目标：> 80% 峰值带宽
// - H100：> 2.7 TB/s

// 计算密集型操作（FP32）：
// - 目标：> 70% 峰值计算
// - H100：> 42 TFLOPS

// 计算密集型操作（FP16 + Tensor Core）：
// - 目标：> 60% 峰值计算
// - H100：> 1187 TFLOPS
```

### 5.7.2 常见优化模式

```cpp
// ========== 模式 1：内存密集型操作 ==========

// 特征：
// - AI < 18 FLOP/Byte（FP32）
// - 大量内存访问，少量计算
// - 例如：矩阵转置、数据重排、归一化

// 优化策略：
// 1. 使用 TMA 提升带宽利用率
// 2. 实现流水线隐藏延迟
// 3. 优化访问模式（合并、对齐）
// 4. 使用向量化（float4）

// 预期提升：1.5-2x

// ========== 模式 2：计算密集型操作（FP32）==========

// 特征：
// - AI > 18 FLOP/Byte
// - 大量计算，相对少的内存访问
// - 例如：矩阵乘法、卷积

// 优化策略：
// 1. 使用 TMA 确保数据供应
// 2. 实现流水线
// 3. 优化算法（减少操作）
// 4. 提高指令级并行

// 预期提升：1.3-1.5x

// ========== 模式 3：计算密集型操作（FP16 + Tensor Core）==========

// 特征：
// - AI > 590 FLOP/Byte
// - 矩阵运算
// - 例如：GEMM、卷积

// 优化策略：
// 1. 使用 TMA + Tensor Core
// 2. 实现流水线
// 3. 优化数据布局
// 4. 使用 FP16 或 BF16

// 预期提升：3-4x（相对于 FP32）

// ========== 模式 4：混合操作 ==========

// 特征：
// - 包含内存和计算密集型部分
// - 例如：Transformer、ResNet

// 优化策略：
// 1. 分别优化不同部分
// 2. 使用 CUDA Stream 实现并发
// 3. 平衡内存和计算

// 预期提升：2-3x
```

## 5.6 本节小结

本节详细讲解了 TMA 的性能优化技术，包括：

**性能分析**：
- 关键性能指标：带宽利用率、延迟隐藏效率、计算强度
- 使用 Nsight Compute 和 Nsight Systems 进行分析
- Roofline 模型分析

**流水线优化**：
- 单缓冲、双缓冲、多缓冲的对比
- 多级流水线的实现
- 性能提升：1.5-2x

**协同优化**：
- TMA 与 Tensor Core 的协同使用
- 性能分析和优化策略
- 性能提升：3-4x

**内存优化**：
- Swizzle 模式的选择
- L2 缓存优化
- 对齐和填充技术
- 合并访问优化

**调试工具**：
- Nsight Compute 深入使用
- 常见性能问题诊断
- 性能计数器分析

**关键要点**：
1. 性能优化需要系统的分析方法
2. 流水线是最重要的优化（1.5-2x）
3. 与 Tensor Core 结合获得最佳性能（3-4x）
4. 使用工具验证优化效果

在下一节中，我们将通过实战案例，展示如何将这些优化技术应用到实际问题中，包括优化的 GEMM 实现、卷积操作等。

**下一节预告**：我们将通过完整的实战案例，展示如何使用 TMA 实现高性能的矩阵乘法、卷积操作等，并与传统方法进行性能对比，展示 TMA 的实际效果。

