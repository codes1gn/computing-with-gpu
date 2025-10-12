# 5. 性能优化与最佳实践

使用 Thread Block Cluster 可以带来显著的性能提升，但前提是正确地配置和优化。本节将探讨如何选择合适的 Cluster 大小、优化内存访问、管理 Occupancy，以及使用性能分析工具。

## 5.1 Cluster 大小的选择

Cluster 大小是影响性能的关键参数。选择不当可能导致性能下降而不是提升。

### 影响因素

选择 Cluster 大小时需要考虑以下因素：

**1. 数据共享需求**

如果算法需要大量的跨 Block 数据共享，较大的 Cluster 可以减少全局内存访问：

```cuda
// 需要频繁跨 Block 通信 → 使用较大的 Cluster
__global__ void __cluster_dims__(8, 1, 1) 
heavy_communication_kernel() {
    // 大量使用 Distributed Shared Memory
}

// 很少跨 Block 通信 → 使用较小的 Cluster 或不使用
__global__ void __cluster_dims__(2, 1, 1) 
light_communication_kernel() {
    // 偶尔使用 Distributed Shared Memory
}
```

**2. Occupancy 影响**

较大的 Cluster 可能降低 Occupancy。因为 Cluster 内的所有 Block 必须同时调度，如果资源不足，整个 Cluster 都无法启动。

**3. 同步开销**

Cluster 越大，同步的开销越高。需要在数据共享的收益和同步开销之间权衡。

**4. 硬件限制**

不同的 GPU 配置支持不同的最大 Cluster 大小。应该查询硬件能力：

```cuda
int max_cluster_size;
cudaOccupancyMaxPotentialClusterSize(
    &max_cluster_size,
    my_kernel,
    threads_per_block,
    dynamic_smem_size
);

printf("Maximum cluster size: %d\n", max_cluster_size);
```

### 实验方法

最可靠的方法是通过实验确定最优的 Cluster 大小：

```cuda
void benchmark_cluster_sizes(int problem_size) {
    int cluster_sizes[] = {1, 2, 4, 8};
    
    for (int cluster_size : cluster_sizes) {
        // 配置 kernel 启动
        cudaLaunchConfig_t config = {0};
        config.gridDim = calculate_grid_dim(problem_size, cluster_size);
        config.blockDim = dim3(256);
        
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim = dim3(cluster_size, 1, 1);
        config.attrs = attr;
        config.numAttrs = 1;
        
        // 测量性能
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        cudaEventRecord(start);
        cudaLaunchKernelEx(&config, my_kernel, args...);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        printf("Cluster size %d: %.3f ms\n", cluster_size, ms);
    }
}
```

### 经验法则

基于实践经验，以下是一些通用的指导原则：

**小问题（< 1 MB 数据）**：
- Cluster 大小：2-4
- 原因：同步开销相对较大，小 Cluster 更高效

**中等问题（1-10 MB 数据）**：
- Cluster 大小：4-8
- 原因：数据共享收益明显，可以承受同步开销

**大问题（> 10 MB 数据）**：
- Cluster 大小：4-8
- 原因：虽然数据量大，但 Cluster 主要用于局部通信

**通信密集型算法**：
- Cluster 大小：尽可能大（8 或更多）
- 原因：最大化 Distributed Shared Memory 的使用

**计算密集型算法**：
- Cluster 大小：较小（2-4）
- 原因：减少同步开销，提高 Occupancy

## 5.2 Distributed Shared Memory 的访问优化

优化 Distributed Shared Memory 访问是提升 Cluster 性能的关键。

### 优化策略 1：最小化远程访问

最有效的优化是减少远程访问的次数：

```cuda
// ❌ 低效：频繁远程访问
__global__ void __cluster_dims__(4, 1, 1) inefficient_kernel() {
    auto cluster = cooperative_groups::this_cluster();
    float *remote = cluster.map_shared_rank(local_data, next_rank);
    
    for (int i = 0; i < 100; i++) {
        float value = remote[i];  // 100 次远程访问
        process(value);
    }
}

// ✅ 高效：批量复制后本地访问
__global__ void __cluster_dims__(4, 1, 1) efficient_kernel() {
    __shared__ float local_copy[100];
    auto cluster = cooperative_groups::this_cluster();
    float *remote = cluster.map_shared_rank(local_data, next_rank);
    
    // 批量复制到本地
    for (int i = threadIdx.x; i < 100; i += blockDim.x) {
        local_copy[i] = remote[i];
    }
    __syncthreads();
    
    // 访问本地数据
    for (int i = 0; i < 100; i++) {
        process(local_copy[i]);
    }
}
```

### 优化策略 2：合并访问

确保 Warp 内的线程访问连续的内存地址：

```cuda
// ✅ 好的访问模式：连续访问
float *remote = cluster.map_shared_rank(local_data, next_rank);
float value = remote[threadIdx.x];  // 线程 i 访问 remote[i]

// ❌ 差的访问模式：随机访问
int random_idx = hash(threadIdx.x);
float value = remote[random_idx];  // 无法合并
```

### 优化策略 3：使用原子操作聚合

对于归约操作，使用原子操作可以避免显式的数据复制：

```cuda
__global__ void __cluster_dims__(4, 1, 1) 
atomic_reduction(float *input, float *output) {
    __shared__ float local_sum;
    auto cluster = cooperative_groups::this_cluster();
    
    // 局部归约
    float thread_sum = reduce_local(input);
    if (threadIdx.x == 0) {
        local_sum = thread_sum;
    }
    cluster.sync();
    
    // 使用原子操作聚合到 Block 0
    if (cluster.block_rank() != 0 && threadIdx.x == 0) {
        float *target = cluster.map_shared_rank(&local_sum, 0);
        atomicAdd(target, local_sum);
    }
    cluster.sync();
    
    // Block 0 写出结果
    if (cluster.block_rank() == 0 && threadIdx.x == 0) {
        output[blockIdx.x / cluster.num_blocks()] = local_sum;
    }
}
```

### 优化策略 4：数据布局优化

调整数据布局以提高访问效率：

```cuda
// ❌ 低效：AoS (Array of Structures)
struct Data {
    float x, y, z;
};
__shared__ Data data[256];

// 访问 x 分量时，y 和 z 也被加载，浪费带宽
float x_value = remote_data[threadIdx.x].x;

// ✅ 高效：SoA (Structure of Arrays)
__shared__ float x[256];
__shared__ float y[256];
__shared__ float z[256];

// 只加载需要的分量
float x_value = remote_x[threadIdx.x];
```

## 5.3 Occupancy 的影响

Occupancy（占用率）是指 SM 上活跃 Warp 数量与最大 Warp 数量的比值。使用 Cluster 可能会影响 Occupancy。

### Cluster 如何影响 Occupancy

**1. 资源限制**

Cluster 内的所有 Block 必须同时调度。如果单个 Block 使用的资源（寄存器、共享内存）较多，可能导致无法同时调度足够的 Block：

```
假设：
- 每个 SM 有 64 KB 共享内存
- 每个 Block 使用 16 KB 共享内存
- Cluster 大小为 4

传统方式：
- 每个 SM 可以运行 64/16 = 4 个 Block
- Occupancy 可能较高

Cluster 方式：
- 4 个 Block 必须在 4 个不同的 SM 上
- 如果 GPC 只有 4 个 SM，每个 SM 只能运行 1 个 Block
- Occupancy 降低
```

**2. 调度约束**

Cluster 的调度约束可能导致某些 SM 空闲：

```
假设：
- GPC 有 8 个 SM
- Cluster 大小为 4
- Grid 有 10 个 Block

调度结果：
- 第一个 Cluster：4 个 Block 占用 4 个 SM
- 第二个 Cluster：4 个 Block 占用另外 4 个 SM
- 剩余 2 个 Block：无法形成完整的 Cluster，可能延迟调度
```

### 查询和优化 Occupancy

使用 CUDA Occupancy Calculator 查询 Occupancy：

```cuda
int num_blocks;
int block_size = 256;
int dynamic_smem = 0;

cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &num_blocks,
    my_kernel,
    block_size,
    dynamic_smem
);

printf("Max blocks per SM: %d\n", num_blocks);

// 计算 Occupancy
int max_blocks_per_sm = 32;  // Hopper H100
float occupancy = (float)num_blocks / max_blocks_per_sm;
printf("Occupancy: %.2f%%\n", occupancy * 100);
```

### 平衡 Cluster 大小和 Occupancy

需要在 Cluster 大小和 Occupancy 之间找到平衡：

**策略 1：减少资源使用**

```cuda
// 减少共享内存使用
__shared__ float data[128];  // 而不是 [256]

// 减少寄存器使用
__launch_bounds__(256, 4)  // 限制寄存器数量
__global__ void kernel() { }
```

**策略 2：调整 Cluster 大小**

```cuda
// 如果 Occupancy 太低，减小 Cluster
__global__ void __cluster_dims__(2, 1, 1)  // 而不是 (8, 1, 1)
kernel() { }
```

**策略 3：增加 Grid 大小**

```cuda
// 确保有足够的 Block 来填满所有 SM
int num_sms = 132;  // H100
int blocks_per_sm = 4;
int min_blocks = num_sms * blocks_per_sm;

dim3 grid(max(min_blocks, calculated_blocks));
```

## 5.4 使用 Nsight Compute 分析 Cluster 性能

Nsight Compute 是 NVIDIA 的 kernel 性能分析工具，它提供了 Cluster 相关的性能指标。

### 基本使用

```bash
# 分析 Cluster kernel
ncu --set full --target-processes all ./my_program

# 只收集 Cluster 相关指标
ncu --metrics cluster_* ./my_program

# 导出报告
ncu --set full -o report ./my_program
```

### 关键指标

**1. Cluster Efficiency**

衡量 Cluster 内 Block 的利用率：

```
Cluster Efficiency = (实际执行的 Block 数) / (Cluster 大小 × Cluster 数量)
```

如果这个值低于 100%，说明有些 Cluster 没有被完全利用。

**2. Distributed Shared Memory Throughput**

远程共享内存访问的吞吐量：

```bash
ncu --metrics smsp__inst_executed_op_shared_ld.sum,\
              smsp__inst_executed_op_shared_st.sum \
    ./my_program
```

**3. Cluster Synchronization Overhead**

同步操作的开销：

```bash
ncu --metrics smsp__cycles_active.sum,\
              smsp__cycles_stalled_barrier.sum \
    ./my_program
```

如果 `cycles_stalled_barrier` 占比很高，说明同步开销过大。

**4. Occupancy**

查看实际的 Occupancy：

```bash
ncu --metrics sm__warps_active.avg.pct_of_peak \
    ./my_program
```

### 性能分析流程

**步骤 1：建立 Baseline**

首先分析不使用 Cluster 的版本：

```bash
ncu --set full -o baseline ./program_no_cluster
```

**步骤 2：分析 Cluster 版本**

然后分析使用 Cluster 的版本：

```bash
ncu --set full -o cluster ./program_with_cluster
```

**步骤 3：对比分析**

使用 Nsight Compute UI 对比两个报告：

```bash
ncu-ui baseline.ncu-rep cluster.ncu-rep
```

关注以下指标的变化：
- Kernel 执行时间
- Memory Throughput
- Compute Throughput
- Occupancy
- Stall Reasons

**步骤 4：识别瓶颈**

根据分析结果识别瓶颈：

- 如果 Memory Throughput 提升 → Distributed Shared Memory 有效
- 如果 Occupancy 下降明显 → 考虑减小 Cluster 或优化资源使用
- 如果 Barrier Stall 很高 → 减少同步次数或优化同步模式
- 如果性能没有提升 → 重新评估是否适合使用 Cluster

### 优化迭代

基于分析结果进行优化，然后重新测试：

```cuda
// 迭代 1：初始实现
__global__ void __cluster_dims__(8, 1, 1) kernel_v1() { }
// 结果：Occupancy 太低

// 迭代 2：减小 Cluster
__global__ void __cluster_dims__(4, 1, 1) kernel_v2() { }
// 结果：Occupancy 提升，但同步开销仍然高

// 迭代 3：减少同步次数
__global__ void __cluster_dims__(4, 1, 1) kernel_v3() {
    // 合并多个同步点
}
// 结果：性能提升 30%
```

### 最佳实践总结

基于性能分析和优化经验，以下是使用 Thread Block Cluster 的最佳实践：

**1. 评估适用性**
- 算法需要频繁的跨 Block 通信
- 数据共享的收益大于同步开销
- 问题规模足够大，可以填满 GPU

**2. 选择合适的 Cluster 大小**
- 从小开始（2-4），逐步增加
- 使用实验确定最优值
- 考虑 Occupancy 的影响

**3. 优化内存访问**
- 最小化远程访问次数
- 使用合并访问模式
- 批量复制数据到本地

**4. 管理同步**
- 减少同步次数
- 避免条件同步
- 使用分离式同步隐藏延迟

**5. 监控性能**
- 使用 Nsight Compute 分析
- 对比 Cluster 和非 Cluster 版本
- 持续优化迭代

**6. 保持代码可移植性**
- 使用运行时配置适应不同 GPU
- 查询硬件能力
- 提供 fallback 实现

通过遵循这些最佳实践，可以充分发挥 Thread Block Cluster 的潜力，实现显著的性能提升。在下一节中，我们将通过一个完整的实战案例——使用 Cluster 优化 GEMM，来综合应用本章学到的所有知识。

