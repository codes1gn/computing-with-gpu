# 4. Cluster 级别的同步与协作

在 Thread Block Cluster 中，多个 Block 需要协同工作，这就需要有效的同步机制。Hopper 架构提供了硬件支持的 Cluster 级别同步，使得跨 Block 的协作变得高效而可靠。

## 4.1 Cluster 同步的硬件实现

### 传统同步机制的局限

在传统 CUDA 中，`__syncthreads()` 只能同步单个 Block 内的线程。如果需要跨 Block 同步，开发者只能采用以下方法：

**1. Kernel 分割**

将算法分成多个 kernel，在 kernel 之间通过隐式同步：

```cuda
// 第一阶段
phase1_kernel<<<blocks, threads>>>();
cudaDeviceSynchronize();  // 全局同步

// 第二阶段
phase2_kernel<<<blocks, threads>>>();
```

这种方法的缺点是：
- Kernel 启动开销大（微秒级）
- 无法保持寄存器和共享内存中的状态
- 编程复杂度高

**2. 全局内存原子操作**

使用全局内存中的原子计数器实现同步：

```cuda
__device__ void global_barrier(int *counter, int num_blocks) {
    __shared__ int arrived;
    if (threadIdx.x == 0) {
        arrived = atomicAdd(counter, 1);
    }
    __syncthreads();
    
    // 自旋等待所有 Block 到达
    while (atomicAdd(counter, 0) < num_blocks) {
        // 忙等待
    }
}
```

这种方法的缺点是：
- 性能不可预测（自旋等待浪费资源）
- 可能导致死锁（如果 Block 调度不当）
- 占用全局内存带宽

### Hopper 的硬件 Barrier

Hopper 架构在 GPC 层面提供了专门的硬件 Barrier 单元，用于支持 `cluster.sync()`。这个硬件机制包括：

**1. 分布式计数器**

每个 GPC 有硬件计数器，跟踪到达 Barrier 的线程数量。当所有线程都到达时，Barrier 自动释放。

**2. 快速广播网络**

GPC 内部有专门的广播网络，可以快速将同步信号传递给所有 SM。

**3. 无自旋等待**

硬件 Barrier 不需要自旋等待，线程在 Barrier 处会被挂起，直到所有线程到达。这避免了浪费计算资源。

**4. 确定性性能**

硬件实现保证了同步的延迟是确定的，不会因为调度问题而变化。

### 同步的开销

`cluster.sync()` 的开销主要包括：

**固定开销**：
- Barrier 协调的硬件延迟
- 信号广播的时间
- 线程唤醒的时间

**可变开销**：
- 等待最慢的 Block 到达
- 内存一致性操作（确保所有写入可见）

根据 NVIDIA 的测试，`cluster.sync()` 的典型开销在几百个时钟周期，比 `__syncthreads()`（几十个周期）慢，但比 kernel 启动（数万个周期）快得多。

## 4.2 Cluster Barrier 的使用

### 基本同步模式

最常见的使用模式是在访问 Distributed Shared Memory 前后进行同步：

```cuda
__global__ void __cluster_dims__(4, 1, 1) kernel() {
    __shared__ float data[256];
    auto cluster = cooperative_groups::this_cluster();
    
    // 阶段 1：初始化本地数据
    data[threadIdx.x] = initialize();
    __syncthreads();  // Block 内同步
    
    // Cluster 同步：确保所有 Block 都完成初始化
    cluster.sync();
    
    // 阶段 2：访问远程数据
    int next_rank = (cluster.block_rank() + 1) % cluster.num_blocks();
    float *remote_data = cluster.map_shared_rank(data, next_rank);
    float value = remote_data[threadIdx.x];
    
    // 阶段 3：使用远程数据进行计算
    float result = compute(data[threadIdx.x], value);
    
    // 再次同步：确保所有 Block 都完成读取
    cluster.sync();
    
    // 阶段 4：可以安全地修改本地数据
    data[threadIdx.x] = result;
}
```

### 多阶段计算模式

对于需要多个阶段的算法，可以使用多次同步：

```cuda
__global__ void __cluster_dims__(4, 1, 1) 
multi_stage_reduction(float *input, float *output, int n) {
    __shared__ float stage1[256];
    __shared__ float stage2[256];
    __shared__ float stage3[256];
    auto cluster = cooperative_groups::this_cluster();
    
    // 阶段 1：局部归约
    stage1[threadIdx.x] = local_reduce(input);
    cluster.sync();
    
    // 阶段 2：跨 Block 归约
    stage2[threadIdx.x] = cluster_reduce(stage1);
    cluster.sync();
    
    // 阶段 3：最终计算
    stage3[threadIdx.x] = final_compute(stage2);
    cluster.sync();
    
    // 写出结果
    if (threadIdx.x == 0) {
        output[blockIdx.x] = stage3[0];
    }
}
```

### 条件同步的陷阱

与 `__syncthreads()` 类似，`cluster.sync()` 要求所有线程都必须执行到同步点。条件同步会导致死锁：

```cuda
// ❌ 错误：条件同步导致死锁
__global__ void __cluster_dims__(4, 1, 1) bad_kernel() {
    auto cluster = cooperative_groups::this_cluster();
    
    if (cluster.block_rank() == 0) {
        cluster.sync();  // 只有 Block 0 执行
    }
    // 死锁！其他 Block 永远不会到达 Barrier
}

// ✅ 正确：所有线程都参与同步
__global__ void __cluster_dims__(4, 1, 1) good_kernel() {
    auto cluster = cooperative_groups::this_cluster();
    
    if (cluster.block_rank() == 0) {
        // 条件代码
    }
    
    cluster.sync();  // 所有 Block 都执行
}
```

### 分离式同步：Arrive-Wait

对于高级用法，可以使用分离式的 arrive 和 wait 操作：

```cuda
__global__ void __cluster_dims__(4, 1, 1) kernel() {
    auto cluster = cooperative_groups::this_cluster();
    
    // 到达 Barrier，获取 token
    auto token = cluster.barrier_arrive();
    
    // 在等待期间执行独立的工作
    float independent_result = do_independent_work();
    
    // 等待所有线程到达
    cluster.barrier_wait(std::move(token));
    
    // 现在可以安全地使用需要同步的数据
}
```

这种模式允许在等待同步的同时执行一些不依赖同步的计算，从而隐藏同步的延迟。

## 4.3 Cluster 内的数据交换模式

利用 Distributed Shared Memory 和 Cluster 同步，可以实现多种数据交换模式。

### 模式 1：All-to-All 交换

每个 Block 与所有其他 Block 交换数据：

```cuda
__global__ void __cluster_dims__(4, 1, 1) 
all_to_all_exchange(float *output) {
    __shared__ float local_data[256];
    __shared__ float gathered_data[4][256];  // 存储所有 Block 的数据
    auto cluster = cooperative_groups::this_cluster();
    
    // 初始化本地数据
    local_data[threadIdx.x] = cluster.block_rank() * 1000.0f + threadIdx.x;
    cluster.sync();
    
    // 从所有 Block 收集数据
    for (int rank = 0; rank < cluster.num_blocks(); rank++) {
        float *remote_data = cluster.map_shared_rank(local_data, rank);
        gathered_data[rank][threadIdx.x] = remote_data[threadIdx.x];
    }
    __syncthreads();
    
    // 使用收集的数据
    float sum = 0.0f;
    for (int rank = 0; rank < cluster.num_blocks(); rank++) {
        sum += gathered_data[rank][threadIdx.x];
    }
    
    output[blockIdx.x * 256 + threadIdx.x] = sum;
}
```

### 模式 2：Ring 交换

环形拓扑，每个 Block 只与相邻的 Block 交换：

```cuda
__global__ void __cluster_dims__(4, 1, 1) 
ring_exchange(float *input, float *output, int n) {
    __shared__ float current[256];
    auto cluster = cooperative_groups::this_cluster();
    
    // 加载初始数据
    int offset = blockIdx.x * 256;
    current[threadIdx.x] = input[offset + threadIdx.x];
    
    // 进行 num_blocks 轮交换
    for (int round = 0; round < cluster.num_blocks(); round++) {
        cluster.sync();
        
        // 从下一个 Block 接收数据
        int next_rank = (cluster.block_rank() + 1) % cluster.num_blocks();
        float *next_data = cluster.map_shared_rank(current, next_rank);
        
        // 处理接收的数据
        float received = next_data[threadIdx.x];
        current[threadIdx.x] = process(current[threadIdx.x], received);
    }
    
    // 写出最终结果
    output[offset + threadIdx.x] = current[threadIdx.x];
}
```

### 模式 3：Tree 归约

树形归约，适合聚合操作：

```cuda
__global__ void __cluster_dims__(8, 1, 1) 
tree_reduction(float *input, float *output) {
    __shared__ float local_sum;
    auto cluster = cooperative_groups::this_cluster();
    
    // 局部归约
    float thread_sum = block_reduce(input);
    if (threadIdx.x == 0) {
        local_sum = thread_sum;
    }
    cluster.sync();
    
    // 树形归约（假设 8 个 Block）
    int rank = cluster.block_rank();
    
    // 第一层：0-1, 2-3, 4-5, 6-7 配对
    if (rank % 2 == 0) {
        float *partner_sum = cluster.map_shared_rank(&local_sum, rank + 1);
        if (threadIdx.x == 0) {
            local_sum += *partner_sum;
        }
    }
    cluster.sync();
    
    // 第二层：0-2, 4-6 配对
    if (rank % 4 == 0) {
        float *partner_sum = cluster.map_shared_rank(&local_sum, rank + 2);
        if (threadIdx.x == 0) {
            local_sum += *partner_sum;
        }
    }
    cluster.sync();
    
    // 第三层：0-4 配对
    if (rank == 0) {
        float *partner_sum = cluster.map_shared_rank(&local_sum, 4);
        if (threadIdx.x == 0) {
            local_sum += *partner_sum;
            output[blockIdx.x / 8] = local_sum;
        }
    }
}
```

### 模式 4：Broadcast

一个 Block 向所有其他 Block 广播数据：

```cuda
__global__ void __cluster_dims__(4, 1, 1) 
broadcast_pattern(float *data) {
    __shared__ float broadcast_value;
    auto cluster = cooperative_groups::this_cluster();
    
    // Block 0 准备要广播的数据
    if (cluster.block_rank() == 0 && threadIdx.x == 0) {
        broadcast_value = compute_broadcast_value();
    }
    cluster.sync();
    
    // 所有其他 Block 读取 Block 0 的数据
    if (cluster.block_rank() != 0) {
        float *source = cluster.map_shared_rank(&broadcast_value, 0);
        if (threadIdx.x == 0) {
            broadcast_value = *source;
        }
    }
    __syncthreads();
    
    // 所有 Block 现在都有相同的值
    float result = use_broadcast_value(broadcast_value);
}
```

## 4.4 避免死锁和性能陷阱

### 死锁的常见原因

**1. 条件同步**

如前所述，条件同步是最常见的死锁原因：

```cuda
// ❌ 死锁
if (condition) {
    cluster.sync();
}

// ✅ 正确
if (condition) {
    // 条件代码
}
cluster.sync();
```

**2. 不匹配的同步调用**

不同的 Block 执行不同数量的同步：

```cuda
// ❌ 死锁
for (int i = 0; i < cluster.block_rank(); i++) {
    cluster.sync();  // 不同 Block 执行不同次数
}

// ✅ 正确
int num_iterations = cluster.num_blocks();
for (int i = 0; i < num_iterations; i++) {
    cluster.sync();  // 所有 Block 执行相同次数
}
```

**3. 资源竞争导致的间接死锁**

虽然不是直接的死锁，但资源竞争可能导致某些 Block 永远无法到达同步点：

```cuda
// ⚠️ 潜在问题
__shared__ int resource;
if (threadIdx.x == 0) {
    while (!try_acquire(&resource)) {
        // 可能永远无法获取资源
    }
}
cluster.sync();  // 可能永远无法到达
```

### 性能陷阱

**1. 过度同步**

频繁的同步会严重影响性能：

```cuda
// ❌ 性能差：过度同步
for (int i = 0; i < 1000; i++) {
    compute_step(i);
    cluster.sync();  // 每次迭代都同步
}

// ✅ 性能好：减少同步
for (int i = 0; i < 1000; i++) {
    compute_step(i);
}
cluster.sync();  // 只在必要时同步
```

**2. 不必要的远程访问**

在同步之间进行不必要的远程访问：

```cuda
// ❌ 性能差
cluster.sync();
for (int i = 0; i < 100; i++) {
    float value = remote_data[i];  // 每次都远程访问
    process(value);
}

// ✅ 性能好
cluster.sync();
__shared__ float local_copy[100];
for (int i = threadIdx.x; i < 100; i += blockDim.x) {
    local_copy[i] = remote_data[i];  // 批量复制
}
__syncthreads();
for (int i = 0; i < 100; i++) {
    process(local_copy[i]);  // 访问本地数据
}
```

**3. 负载不平衡**

如果不同 Block 的工作量差异很大，快的 Block 会在同步点等待慢的 Block：

```cuda
// ⚠️ 负载不平衡
int work_amount = get_work_for_block(cluster.block_rank());
for (int i = 0; i < work_amount; i++) {
    compute();
}
cluster.sync();  // 快的 Block 等待慢的 Block

// ✅ 更好：平衡负载
int total_work = get_total_work();
int work_per_block = total_work / cluster.num_blocks();
for (int i = 0; i < work_per_block; i++) {
    compute();
}
cluster.sync();
```

### 调试技巧

**1. 使用 printf 调试**

在同步点前后打印信息，确认所有 Block 都到达：

```cuda
if (threadIdx.x == 0) {
    printf("Block %d arriving at barrier\n", cluster.block_rank());
}
cluster.sync();
if (threadIdx.x == 0) {
    printf("Block %d passed barrier\n", cluster.block_rank());
}
```

**2. 使用 cuda-gdb**

CUDA 调试器可以检测死锁，显示哪些线程在等待同步。

**3. 简化测试**

从最简单的同步模式开始，逐步增加复杂度，确保每一步都正确。

### 小结

Cluster 级别的同步是实现复杂跨 Block 协作的基础。Hopper 的硬件 Barrier 提供了高效、可靠的同步机制。理解同步的语义、掌握常见的数据交换模式、避免死锁和性能陷阱，是编写高性能 Cluster kernel 的关键。

在下一节中，我们将探讨如何优化 Cluster 的性能，包括 Cluster 大小的选择、Occupancy 的影响，以及如何使用 Nsight Compute 进行性能分析。

