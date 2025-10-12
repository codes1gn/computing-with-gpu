# 2. Thread Block Cluster 编程接口

理解了Thread Block Cluster的概念和物理实现后，我们现在来学习如何在实际代码中使用这一特性。CUDA为Cluster提供了两种启动方式和一套完整的API，使得开发者可以灵活地控制Cluster的配置和行为。

本节将详细介绍Cluster的编程接口，包括kernel启动方法、Cooperative Groups API的使用、以及各种实用的编程技巧。通过本节的学习，你将能够熟练地编写使用Cluster的CUDA程序。

## 2.1 Cluster的两种启动方式

CUDA提供了两种方式来启动使用Cluster的kernel：编译时指定和运行时配置。这两种方式代表了不同的设计哲学——静态配置vs动态配置，各有其适用场景。

### 方法一：编译时指定（`__cluster_dims__`属性）

编译时指定是最简单直接的方式。通过在kernel函数声明中添加`__cluster_dims__`属性，我们可以在编译时就确定Cluster的大小。

**基本语法**：

```cuda
// 指定Cluster大小为2x2x1（共4个Block）
__global__ void __cluster_dims__(2, 2, 1)
my_cluster_kernel(float *data, int n) {
    // kernel代码
}
```

`__cluster_dims__(x, y, z)`的三个参数分别指定了Cluster在x、y、z三个维度上的Block数量。总的Block数量是x × y × z，最多为8个（在大多数Hopper GPU上）。

**启动方式**：

使用编译时指定的kernel可以用标准的`<<<>>>`语法启动，就像普通的CUDA kernel一样：

```cuda
int main() {
    dim3 threads_per_block(16, 16);
    dim3 num_blocks(8, 8);  // Grid大小必须是Cluster大小的倍数

    my_cluster_kernel<<<num_blocks, threads_per_block>>>(data, n);
    cudaDeviceSynchronize();
}
```

**重要约束**：Grid的每个维度必须是Cluster对应维度的倍数。在上面的例子中，Grid是8×8，Cluster是2×2，因此Grid可以被完整地划分成4×4=16个Cluster。

**优点分析**：

1. **简单直观**：不需要额外的API调用，使用熟悉的`<<<>>>`语法即可。这降低了学习曲线，使得代码更易于理解和维护。

2. **编译器优化**：由于Cluster大小在编译时已知，编译器可以进行更激进的优化。例如，编译器可以：
   - 展开与Cluster大小相关的循环
   - 优化Cluster内的数据访问模式
   - 生成更高效的同步代码

3. **代码清晰**：Cluster配置直接体现在函数声明中，阅读代码时一目了然。这有助于代码审查和文档编写。

4. **类型安全**：编译器可以在编译时检查Grid大小是否符合Cluster的约束，及早发现错误。

**缺点分析**：

1. **缺乏灵活性**：Cluster大小在编译时固定，无法根据运行时条件（如GPU型号、数据大小等）动态调整。这在需要支持多种硬件配置的应用中是一个限制。

2. **可移植性受限**：如果目标GPU不支持指定的Cluster大小（例如，某些Hopper GPU的GPC只有4个SM，无法支持8个Block的Cluster），kernel启动会失败。这需要为不同的硬件编译不同的版本。

3. **无法查询硬件能力**：程序无法在运行时查询GPU支持的最大Cluster大小，并据此调整。这可能导致性能未达到最优。

**适用场景**：

编译时指定适合以下场景：
- 目标硬件明确（如只在H100上运行）
- Cluster大小经过实验确定为最优
- 代码简洁性比灵活性更重要
- 原型开发和性能测试

### 方法二：运行时配置 Cluster 大小

对于需要动态调整 Cluster 大小的场景，可以使用 `cudaLaunchKernelEx` API：

```cuda
// kernel 函数不需要 __cluster_dims__ 属性
__global__ void my_kernel(float *data, int n) {
    // kernel 代码
}

int main() {
    // 查询最大支持的 Cluster 大小
    int max_cluster_size;
    cudaOccupancyMaxPotentialClusterSize(
        &max_cluster_size,
        my_kernel,
        256,  // threads_per_block
        0     // dynamic_smem_size
    );
    
    // 根据 GPU 能力选择 Cluster 大小
    int cluster_x = min(4, max_cluster_size);
    int cluster_y = 1;
    int cluster_z = 1;
    
    // 配置 launch 参数
    cudaLaunchConfig_t config = {0};
    config.gridDim = dim3(8, 8, 1);
    config.blockDim = dim3(16, 16, 1);
    config.dynamicSmemBytes = 0;
    config.stream = 0;
    
    // 设置 Cluster 维度属性
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeClusterDimension;
    attribute[0].val.clusterDim.x = cluster_x;
    attribute[0].val.clusterDim.y = cluster_y;
    attribute[0].val.clusterDim.z = cluster_z;
    
    config.attrs = attribute;
    config.numAttrs = 1;
    
    // 启动 kernel
    cudaLaunchKernelEx(&config, my_kernel, data, n);
    cudaDeviceSynchronize();
}
```

这种方式的优点是：
- **灵活性高**：可以根据 GPU 能力、问题规模等因素动态调整
- **可移植性好**：可以在不同的 GPU 上使用不同的 Cluster 大小
- **自适应**：可以查询硬件能力并自动选择最优配置

缺点是：
- **代码复杂**：需要更多的配置代码
- **优化受限**：编译器无法针对特定 Cluster 大小进行优化

### Grid 维度的约束

无论使用哪种启动方式，都必须确保 **Grid 的维度是 Cluster 维度的整数倍**：

```cuda
// 正确的配置
dim3 grid(8, 4, 1);      // 8x4 = 32 个 Block
dim3 cluster(2, 2, 1);   // 2x2 = 4 个 Block per Cluster
// 结果：4x2 = 8 个 Cluster

// 错误的配置
dim3 grid(7, 4, 1);      // 7 不能被 2 整除
dim3 cluster(2, 2, 1);
// 这会导致 kernel 启动失败
```

CUDA 运行时会在 kernel 启动时检查这个约束，如果不满足，`cudaLaunchKernelEx` 会返回错误。

### 错误检查

使用 Cluster 时，建议添加完整的错误检查：

```cuda
cudaError_t err = cudaLaunchKernelEx(&config, my_kernel, data, n);
if (err != cudaSuccess) {
    if (err == cudaErrorInvalidClusterSize) {
        fprintf(stderr, "Invalid cluster size\n");
    } else if (err == cudaErrorInvalidConfiguration) {
        fprintf(stderr, "Invalid kernel configuration\n");
    } else {
        fprintf(stderr, "Kernel launch failed: %s\n", 
                cudaGetErrorString(err));
    }
    return -1;
}
```

## 2.2 Cluster 内的线程索引

在 Cluster kernel 中，我们需要能够查询 Cluster 的配置和当前线程/Block 在 Cluster 中的位置。CUDA 通过 **Cooperative Groups** API 提供了这些功能。

### 获取 Cluster Group 句柄

首先需要包含 Cooperative Groups 头文件并获取 Cluster group 的句柄：

```cuda
#include <cooperative_groups.h>

__global__ void __cluster_dims__(2, 2, 1) my_kernel() {
    namespace cg = cooperative_groups;
    
    // 获取当前线程所属的 Cluster group
    cg::cluster_group cluster = cg::this_cluster();
    
    // 现在可以使用 cluster 对象查询信息和进行操作
}
```

### 查询 Cluster 维度

`cluster_group` 提供了多个方法来查询 Cluster 的配置：

```cuda
__global__ void __cluster_dims__(2, 2, 1) kernel() {
    auto cluster = cooperative_groups::this_cluster();
    
    // 获取 Cluster 的 Block 维度（3D）
    dim3 cluster_dim_blocks = cluster.dim_blocks();
    // cluster_dim_blocks = (2, 2, 1)
    
    // 获取 Cluster 中 Block 的总数
    unsigned int num_blocks = cluster.num_blocks();
    // num_blocks = 2 * 2 * 1 = 4
    
    // 获取 Cluster 的线程维度（3D）
    dim3 cluster_dim_threads = cluster.dim_threads();
    // cluster_dim_threads = (2*blockDim.x, 2*blockDim.y, blockDim.z)
    
    // 获取 Cluster 中线程的总数
    unsigned int num_threads = cluster.num_threads();
    // num_threads = num_blocks * blockDim.x * blockDim.y * blockDim.z
}
```

### 查询 Block 在 Cluster 中的位置

每个 Block 在其所属的 Cluster 中有一个唯一的位置标识：

```cuda
__global__ void __cluster_dims__(2, 2, 1) kernel() {
    auto cluster = cooperative_groups::this_cluster();
    
    // 获取 Block 在 Cluster 中的线性 Rank（0 到 num_blocks-1）
    unsigned int block_rank = cluster.block_rank();
    
    // 获取 Block 在 Cluster 中的 3D 索引
    dim3 block_idx_in_cluster = cluster.block_index();
    
    // 示例：对于一个 2x2 的 Cluster
    // Block (0,0) 的 rank = 0, index = (0, 0, 0)
    // Block (1,0) 的 rank = 1, index = (1, 0, 0)
    // Block (0,1) 的 rank = 2, index = (0, 1, 0)
    // Block (1,1) 的 rank = 3, index = (1, 1, 0)
}
```

`block_rank()` 返回的是线性索引，计算方式类似于 Block 在 Grid 中的线性索引：

```
block_rank = block_idx_in_cluster.x + 
             block_idx_in_cluster.y * cluster_dim_blocks.x +
             block_idx_in_cluster.z * cluster_dim_blocks.x * cluster_dim_blocks.y
```

### 查询线程在 Cluster 中的位置

类似地，可以查询线程在整个 Cluster 中的位置：

```cuda
__global__ void __cluster_dims__(2, 2, 1) kernel() {
    auto cluster = cooperative_groups::this_cluster();
    
    // 获取线程在 Cluster 中的线性 Rank
    unsigned int thread_rank = cluster.thread_rank();
    
    // thread_rank 的计算方式：
    // thread_rank = block_rank * (blockDim.x * blockDim.y * blockDim.z) +
    //               threadIdx.z * (blockDim.x * blockDim.y) +
    //               threadIdx.y * blockDim.x +
    //               threadIdx.x
}
```

### 实际应用示例：数据分区

利用这些索引信息，可以方便地在 Cluster 内进行数据分区：

```cuda
__global__ void __cluster_dims__(4, 1, 1) 
process_data(float *input, float *output, int n) {
    auto cluster = cooperative_groups::this_cluster();
    
    // 计算当前 Block 负责的数据范围
    int blocks_per_cluster = cluster.num_blocks();
    int block_rank = cluster.block_rank();
    
    // 每个 Cluster 处理 n 个元素
    // 每个 Block 处理 n / blocks_per_cluster 个元素
    int elements_per_block = n / blocks_per_cluster;
    int start_idx = block_rank * elements_per_block;
    int end_idx = start_idx + elements_per_block;
    
    // 处理分配给当前 Block 的数据
    for (int i = start_idx + threadIdx.x; i < end_idx; i += blockDim.x) {
        output[i] = process(input[i]);
    }
}
```

## 2.3 Cluster 级别的同步：`cluster.sync()`

Cluster 的一个核心特性是能够在 Cluster 内的所有线程之间进行同步。这是通过硬件支持的 `cluster.sync()` 操作实现的。

### 基本用法

`cluster.sync()` 的使用方式类似于 `__syncthreads()`，但作用范围是整个 Cluster：

```cuda
__global__ void __cluster_dims__(4, 1, 1) kernel() {
    __shared__ float local_data[256];
    auto cluster = cooperative_groups::this_cluster();
    
    // 第一阶段：每个 Block 独立计算
    local_data[threadIdx.x] = compute_phase1();
    __syncthreads();  // Block 内同步
    
    // Cluster 级别同步：确保所有 Block 都完成了第一阶段
    cluster.sync();
    
    // 第二阶段：可以安全地访问其他 Block 的数据
    // ...
}
```

### 同步的语义

`cluster.sync()` 是一个 **Barrier**，它保证：

1. **所有线程必须到达**：Cluster 内的每个线程都必须执行到 `cluster.sync()`
2. **全局可见性**：在 `cluster.sync()` 之前的所有内存写入对所有线程可见
3. **执行顺序**：`cluster.sync()` 之后的代码不会在之前的代码完成前执行

这与 `__syncthreads()` 的语义类似，但作用范围扩展到了整个 Cluster。

### 使用场景

`cluster.sync()` 的典型使用场景包括：

**1. 访问分布式共享内存前的同步**

在访问其他 Block 的共享内存之前，必须确保那些 Block 已经完成了数据的初始化：

```cuda
__global__ void __cluster_dims__(4, 1, 1) kernel() {
    __shared__ float data[256];
    auto cluster = cooperative_groups::this_cluster();
    
    // 初始化本地共享内存
    data[threadIdx.x] = initialize();
    __syncthreads();
    
    // 确保所有 Block 都完成了初始化
    cluster.sync();
    
    // 现在可以安全地访问其他 Block 的共享内存
    int next_block = (cluster.block_rank() + 1) % cluster.num_blocks();
    float *remote_data = cluster.map_shared_rank(data, next_block);
    float value = remote_data[threadIdx.x];
}
```

**2. 多阶段计算的同步**

当计算分为多个阶段，每个阶段需要所有 Block 的结果时：

```cuda
__global__ void __cluster_dims__(4, 1, 1) multi_stage_kernel() {
    __shared__ float stage1_result[256];
    __shared__ float stage2_result[256];
    auto cluster = cooperative_groups::this_cluster();
    
    // 阶段 1
    stage1_result[threadIdx.x] = compute_stage1();
    cluster.sync();
    
    // 阶段 2：使用所有 Block 的阶段 1 结果
    stage2_result[threadIdx.x] = compute_stage2(stage1_result);
    cluster.sync();
    
    // 阶段 3：使用所有 Block 的阶段 2 结果
    float final_result = compute_stage3(stage2_result);
}
```

### 分离式同步：Arrive-Wait 模式

对于更高级的同步模式，Cooperative Groups 还提供了分离式的 arrive 和 wait 操作：

```cuda
__global__ void __cluster_dims__(4, 1, 1) kernel() {
    auto cluster = cooperative_groups::this_cluster();
    
    // 到达 barrier，但不等待
    auto token = cluster.barrier_arrive();
    
    // 可以在这里执行一些不依赖同步的工作
    do_independent_work();
    
    // 等待 barrier
    cluster.barrier_wait(std::move(token));
    
    // 现在所有线程都已同步
}
```

这种模式允许在等待同步的同时执行一些独立的计算，从而隐藏同步的延迟。

### 注意事项

使用 `cluster.sync()` 时需要注意以下几点：

**1. 所有线程必须参与**

与 `__syncthreads()` 类似，Cluster 内的所有线程都必须执行到 `cluster.sync()`。如果有条件分支导致部分线程跳过同步，会导致死锁：

```cuda
// 错误：可能导致死锁
__global__ void __cluster_dims__(4, 1, 1) bad_kernel() {
    auto cluster = cooperative_groups::this_cluster();
    
    if (threadIdx.x < 128) {
        cluster.sync();  // 只有部分线程执行
    }
    // 死锁！另一半线程永远不会到达 barrier
}

// 正确：所有线程都参与同步
__global__ void __cluster_dims__(4, 1, 1) good_kernel() {
    auto cluster = cooperative_groups::this_cluster();
    
    if (threadIdx.x < 128) {
        // 条件代码
    }
    
    cluster.sync();  // 所有线程都执行
}
```

**2. 性能开销**

`cluster.sync()` 的开销比 `__syncthreads()` 大，因为它需要协调多个 SM 上的线程。应该避免过度使用：

```cuda
// 不好：过度同步
for (int i = 0; i < 100; i++) {
    compute();
    cluster.sync();  // 每次迭代都同步，开销很大
}

// 更好：减少同步次数
for (int i = 0; i < 100; i++) {
    compute();
}
cluster.sync();  // 只在必要时同步
```

## 2.4 Cluster 的配置：静态 vs 动态大小

选择使用编译时静态配置还是运行时动态配置，需要根据具体的应用场景权衡。

### 静态配置的适用场景

使用 `__cluster_dims__` 属性的静态配置适合以下情况：

**1. Cluster 大小已知且固定**

如果算法的 Cluster 大小是固定的，静态配置更简单：

```cuda
// 算法总是使用 2x2 的 Cluster
__global__ void __cluster_dims__(2, 2, 1) 
fixed_cluster_algorithm() {
    // 编译器可以优化
}
```

**2. 性能关键的代码**

静态配置允许编译器进行更激进的优化，因为 Cluster 大小在编译时已知。

**3. 代码简洁性优先**

静态配置的代码更简洁，易于理解和维护。

### 动态配置的适用场景

使用 `cudaLaunchKernelEx` 的动态配置适合以下情况：

**1. 需要适应不同的 GPU**

如果代码需要在不同配置的 GPU 上运行，动态配置可以根据硬件能力调整：

```cuda
int max_cluster_size;
cudaOccupancyMaxPotentialClusterSize(&max_cluster_size, kernel, ...);

// 根据 GPU 能力选择 Cluster 大小
int cluster_size = min(desired_size, max_cluster_size);
```

**2. 需要根据问题规模调整**

对于不同规模的问题，可能需要不同的 Cluster 配置：

```cuda
int cluster_size;
if (problem_size < 1000) {
    cluster_size = 2;
} else if (problem_size < 10000) {
    cluster_size = 4;
} else {
    cluster_size = 8;
}
```

**3. 实验和调优**

在性能调优阶段，动态配置允许快速尝试不同的 Cluster 大小，无需重新编译。

### 混合方法

在某些情况下，可以结合两种方法的优点：

```cuda
// 提供多个静态配置的版本
__global__ void __cluster_dims__(2, 1, 1) kernel_cluster2() { /* ... */ }
__global__ void __cluster_dims__(4, 1, 1) kernel_cluster4() { /* ... */ }
__global__ void __cluster_dims__(8, 1, 1) kernel_cluster8() { /* ... */ }

// 运行时选择合适的版本
void launch_kernel(int cluster_size, ...) {
    switch (cluster_size) {
        case 2: kernel_cluster2<<<...>>>(...); break;
        case 4: kernel_cluster4<<<...>>>(...); break;
        case 8: kernel_cluster8<<<...>>>(...); break;
        default: /* 使用 cudaLaunchKernelEx */ break;
    }
}
```

这种方法在保持代码灵活性的同时，也允许编译器对常见配置进行优化。

### 小结

Thread Block Cluster 的编程接口设计得既强大又灵活。通过 `__cluster_dims__` 属性和 `cudaLaunchKernelEx` API，开发者可以根据需求选择静态或动态配置。Cooperative Groups API 提供了完整的 Cluster 查询和同步功能，使得编写 Cluster-aware 的代码变得直观和高效。

在下一节中，我们将深入探讨 Distributed Shared Memory 的实现细节和访问模式，这是 Cluster 最强大的特性之一。

