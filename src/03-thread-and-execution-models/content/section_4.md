# 4. Thread Block 的执行与调度

Thread Block 是 CUDA 编程模型中的核心抽象，它定义了线程的逻辑组织和协作方式。理解 Block 如何被调度和执行对于编写高效的 GPU 程序至关重要。

## 4.1 Block 到 SM 的分配

### GigaThread 引擎的工作原理

GigaThread 引擎是 GPU 的全局工作分配器，负责将 Kernel 启动的 Block 分配到各个 SM 上。

**GigaThread 引擎的职责**：

1. **接收 Kernel 启动请求**：
   ```cpp
   kernel<<<grid, block>>>(args);
   // GigaThread 接收：grid 大小、block 大小、参数
   ```

2. **分配 Block 到 SM**：
   - 检查每个 SM 的可用资源
   - 将 Block 分配到有足够资源的 SM
   - 维护 Block 的执行状态

3. **负载均衡**：
   - 尽量均匀分配 Block 到所有 SM
   - 动态调整分配策略
   - 处理 SM 之间的负载不平衡

**分配过程**：

```
1. Kernel 启动：
   kernel<<<1000, 256>>>(data);
   // 1000 个 Block，每个 Block 256 个线程

2. GigaThread 检查资源：
   - 每个 Block 需要 8 个 Warp（256 / 32）
   - 每个 Block 需要 X KB 寄存器
   - 每个 Block 需要 Y KB Shared Memory

3. 计算每个 SM 可以容纳的 Block 数：
   - 受 Warp 限制：64 / 8 = 8 个 Block
   - 受寄存器限制：256 KB / X KB = N 个 Block
   - 受 Shared Memory 限制：228 KB / Y KB = M 个 Block
   - 实际可容纳：min(8, N, M, 32) 个 Block

4. 分配 Block：
   - H100 有 132 个 SM
   - 每个 SM 分配 K 个 Block
   - 总共可以同时执行 132 × K 个 Block
   - 剩余的 Block 等待执行
```

### Block 的资源需求和限制

每个 Block 需要从 SM 分配以下资源：

**1. Warp 槽位**：

```
Warp 数 = ⌈Block 大小 / 32⌉

示例：
- Block 大小 256：需要 8 个 Warp
- Block 大小 512：需要 16 个 Warp
- Block 大小 1024：需要 32 个 Warp

限制：
- Hopper SM 最多 64 个 Warp
- 如果 Block 需要 32 个 Warp，则最多 2 个 Block
```

**2. 寄存器**：

```
寄存器需求 = Block 大小 × 每线程寄存器数 × 4 字节

示例：
- Block 大小 256，每线程 32 个寄存器
- 需求 = 256 × 32 × 4 = 32 KB

限制：
- Hopper SM 有 256 KB Register File
- 最多可以容纳 256 / 32 = 8 个这样的 Block
```

**3. Shared Memory**：

```
Shared Memory 需求 = 每个 Block 声明的 Shared Memory 大小

示例：
__shared__ float shared_data[4096];  // 16 KB

限制：
- Hopper SM 有 228 KB Shared Memory
- 最多可以容纳 228 / 16 = 14 个这样的 Block
```

**4. Block 数量限制**：

```
硬件限制：
- Hopper SM 最多 32 个 Block

实际限制：
- min(Warp 限制, 寄存器限制, Shared Memory 限制, 32)
```

### 动态分配和负载均衡

GigaThread 引擎采用动态分配策略来实现负载均衡：

**动态分配机制**：

```
1. 初始分配：
   - 每个 SM 分配若干个 Block
   - 分配数量受资源限制

2. 执行过程：
   - SM 执行分配的 Block
   - Block 完成后释放资源

3. 重新分配：
   - SM 完成一个 Block 后，向 GigaThread 请求新的 Block
   - GigaThread 分配下一个未执行的 Block
   - 重复直到所有 Block 完成
```

**示例：1000 个 Block 在 132 个 SM 上执行**

```
假设每个 SM 可以同时容纳 4 个 Block：

初始状态：
- SM 0-131：各分配 4 个 Block（共 528 个）
- 剩余 472 个 Block 等待

执行过程：
- SM 0 完成第一个 Block，请求新 Block
- GigaThread 分配 Block 528 给 SM 0
- SM 0 继续执行

- SM 1 完成第一个 Block，请求新 Block
- GigaThread 分配 Block 529 给 SM 1
- ...

最终：
- 所有 1000 个 Block 都被执行
- 执行时间取决于最慢的 SM
```

**负载不均衡的原因**：

1. **Block 执行时间不同**：
   ```cpp
   __global__ void variable_work(int* data, int n) {
       int tid = blockIdx.x * blockDim.x + threadIdx.x;
       // 不同 Block 的工作量可能不同
       for (int i = 0; i < data[blockIdx.x]; i++) {
           // 工作量取决于 data[blockIdx.x]
       }
   }
   ```

2. **资源竞争**：
   - 某些 SM 可能因为资源限制容纳更少的 Block
   - 导致负载不均

3. **硬件异构性**：
   - 虽然理论上所有 SM 相同，但实际可能有微小差异
   - 温度、电压等因素影响性能

**优化策略**：

```cpp
// 策略 1：使用足够多的 Block
// 确保 Block 数量 >> SM 数量
int num_blocks = (n + block_size - 1) / block_size;
// 至少 num_blocks > num_SMs * 4

// 策略 2：确保 Block 大小合适
// 太小：无法充分利用 SM
// 太大：限制并发 Block 数量
dim3 block(256);  // 通常 128-512 是好的选择

// 策略 3：均匀的工作分配
// 确保每个 Block 的工作量大致相同
__global__ void balanced_work(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    // 每个线程处理多个元素，确保负载均衡
    for (int i = tid; i < n; i += stride) {
        data[i] = process(data[i]);
    }
}
```

## 4.2 Block 内的同步：`__syncthreads()`

### `__syncthreads()` 的语义和实现

`__syncthreads()` 是 CUDA 提供的 Block 内同步原语，确保 Block 内的所有线程到达同一执行点。

**语义**：

```cpp
__syncthreads();
// 所有线程必须到达这个点才能继续执行
// 类似于 barrier 或 fence
```

**使用场景**：

```cpp
__global__ void shared_memory_example(float* input, float* output, int n) {
    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 阶段 1：加载数据到 Shared Memory
    if (gid < n) {
        shared_data[tid] = input[gid];
    }
    
    // 同步：确保所有线程完成加载
    __syncthreads();
    
    // 阶段 2：使用 Shared Memory 中的数据
    if (tid < 128) {
        float sum = shared_data[tid] + shared_data[tid + 128];
        output[gid] = sum;
    }
    
    // 同步：确保所有线程完成计算
    __syncthreads();
    
    // 阶段 3：写回结果
    // ...
}
```

**硬件实现**：

```
1. 每个 SM 维护一个 Barrier 计数器（每个 Block 一个）

2. 当线程执行 __syncthreads()：
   - 线程进入等待状态
   - Barrier 计数器递增
   
3. 当计数器 == Block 大小：
   - 所有线程都到达 Barrier
   - 释放所有等待的线程
   - 重置计数器

4. Warp 级别的优化：
   - 如果整个 Warp 到达 Barrier，Warp 进入 Stalled 状态
   - 当所有 Warp 都到达，所有 Warp 变为 Eligible
```

### 同步的性能开销

`__syncthreads()` 有一定的性能开销：

**开销来源**：

1. **Warp 停顿**：
   ```
   - 到达 Barrier 的 Warp 必须等待
   - 等待期间无法执行其他指令
   - 降低了 SM 的利用率
   ```

2. **指令开销**：
   ```
   - __syncthreads() 本身是一条指令
   - 需要几个时钟周期执行
   - 包括检查计数器、更新状态等
   ```

3. **调度开销**：
   ```
   - Warp Scheduler 需要管理 Barrier 状态
   - 需要跟踪哪些 Warp 已到达
   - 需要在所有 Warp 到达后重新调度
   ```

**性能影响示例**：

```cpp
// 示例 1：频繁同步（性能差）
__global__ void frequent_sync(float* data, int n) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    
    for (int i = 0; i < 100; i++) {
        shared[tid] = data[tid + i * 256];
        __syncthreads();  // 每次迭代都同步
        
        float value = shared[(tid + 1) % 256];
        __syncthreads();  // 又一次同步
        
        data[tid + i * 256] = value;
    }
}
// 200 次同步，性能开销大

// 示例 2：减少同步（性能好）
__global__ void reduced_sync(float* data, int n) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    
    // 一次性加载所有数据
    for (int i = 0; i < 100; i++) {
        shared[tid] = data[tid + i * 256];
    }
    __syncthreads();  // 只同步一次
    
    // 处理数据
    for (int i = 0; i < 100; i++) {
        float value = shared[(tid + 1) % 256];
        data[tid + i * 256] = value;
    }
}
// 只有 1 次同步，性能更好
```

### 死锁和常见错误

**错误 1：条件同步**

```cpp
// 错误：条件分支中的同步
__global__ void conditional_sync_wrong(float* data, int n) {
    int tid = threadIdx.x;
    
    if (tid < 128) {
        // 只有部分线程执行同步
        __syncthreads();  // 死锁！
    }
    
    // 其他线程永远不会到达这里
}

// 正确：所有线程都执行同步
__global__ void conditional_sync_correct(float* data, int n) {
    int tid = threadIdx.x;
    
    if (tid < 128) {
        // 做一些工作
        data[tid] = data[tid] * 2.0f;
    }
    
    // 所有线程都执行同步
    __syncthreads();
}
```

**错误 2：跨 Block 同步**

```cpp
// 错误：尝试跨 Block 同步
__global__ void cross_block_sync_wrong(float* data, int n) {
    // __syncthreads() 只能同步 Block 内的线程
    // 不能同步不同 Block 的线程
    
    __syncthreads();  // 只同步当前 Block
    
    // 无法保证其他 Block 的执行状态
}

// 正确：使用 Cooperative Groups 或多次 Kernel 启动
#include <cooperative_groups.h>

__global__ void cross_block_sync_correct(float* data, int n) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    
    // 使用 Cooperative Groups 进行 Grid 级别同步
    grid.sync();
}

// 启动时需要特殊标志
cudaLaunchCooperativeKernel(...);
```

**错误 3：Warp Divergence 导致的问题**

```cpp
// 潜在问题：Warp Divergence 影响同步
__global__ void divergent_sync(float* data, int n) {
    int tid = threadIdx.x;
    
    if (tid % 2 == 0) {
        // 偶数线程做大量工作
        for (int i = 0; i < 1000; i++) {
            data[tid] += 1.0f;
        }
    } else {
        // 奇数线程做少量工作
        data[tid] += 1.0f;
    }
    
    // 同步：奇数线程会等待偶数线程完成
    __syncthreads();  // 性能损失
}
```

## 4.3 Block 大小的选择

### Block 大小对性能的影响

Block 大小是影响 GPU 性能的关键参数之一。

**影响因素**：

1. **Occupancy**：
   ```
   - 太小的 Block：无法充分利用 SM
   - 太大的 Block：可能限制并发 Block 数量
   ```

2. **Warp 利用率**：
   ```
   - Block 大小应该是 32 的倍数
   - 避免部分 Warp 浪费
   ```

3. **资源使用**：
   ```
   - 大 Block 可能使用更多 Shared Memory
   - 影响可以并发的 Block 数量
   ```

4. **负载均衡**：
   ```
   - 小 Block：更细粒度的负载均衡
   - 大 Block：可能导致负载不均
   ```

**性能对比示例**：

```cpp
// 测试不同 Block 大小的性能
void benchmark_block_sizes(float* d_data, int n) {
    int block_sizes[] = {32, 64, 128, 256, 512, 1024};
    
    for (int block_size : block_sizes) {
        int grid_size = (n + block_size - 1) / block_size;
        
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        cudaEventRecord(start);
        kernel<<<grid_size, block_size>>>(d_data, n);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        
        printf("Block size %d: %.3f ms\n", block_size, ms);
    }
}

// 典型输出（取决于 Kernel 特性）：
// Block size 32:   10.5 ms  (Occupancy 低)
// Block size 64:   8.2 ms
// Block size 128:  6.5 ms
// Block size 256:  5.8 ms   (通常最优)
// Block size 512:  6.1 ms
// Block size 1024: 7.2 ms   (资源限制)
```

### 常见的 Block 大小选择策略

**策略 1：使用 128-256 作为默认值**

```cpp
// 对于大多数 Kernel，256 是一个好的起点
dim3 block(256);
dim3 grid((n + 255) / 256);
kernel<<<grid, block>>>(data, n);
```

**策略 2：根据 Shared Memory 使用调整**

```cpp
// 如果使用大量 Shared Memory
__global__ void large_shared_kernel(float* data) {
    __shared__ float shared[8192];  // 32 KB
    // ...
}

// 使用较小的 Block 以允许更多并发 Block
dim3 block(128);  // 而不是 256
```

**策略 3：使用 Occupancy Calculator**

```cpp
// 使用 CUDA Occupancy API
int block_size;
int min_grid_size;
cudaOccupancyMaxPotentialBlockSize(
    &min_grid_size,
    &block_size,
    kernel,
    0,  // dynamic shared memory
    0   // block size limit
);

printf("Recommended block size: %d\n", block_size);
dim3 block(block_size);
dim3 grid((n + block_size - 1) / block_size);
kernel<<<grid, block>>>(data, n);
```

**策略 4：二维/三维 Block**

```cpp
// 对于二维数据（如图像）
dim3 block(16, 16);  // 256 个线程
dim3 grid((width + 15) / 16, (height + 15) / 16);
kernel_2d<<<grid, block>>>(image, width, height);

// 对于三维数据（如体数据）
dim3 block(8, 8, 8);  // 512 个线程
dim3 grid((width + 7) / 8, (height + 7) / 8, (depth + 7) / 8);
kernel_3d<<<grid, block>>>(volume, width, height, depth);
```

### 使用 Occupancy Calculator 优化

CUDA 提供了 Occupancy Calculator 工具来帮助选择最优的 Block 大小。

**使用 CUDA Occupancy API**：

```cpp
#include <cuda_runtime.h>

__global__ void my_kernel(float* data, int n) {
    // Kernel 实现
}

void launch_with_optimal_config(float* d_data, int n) {
    int block_size;
    int min_grid_size;
    int grid_size;
    
    // 计算最优 Block 大小
    cudaOccupancyMaxPotentialBlockSize(
        &min_grid_size,
        &block_size,
        my_kernel,
        0,  // dynamic shared memory per block
        0   // block size limit (0 = no limit)
    );
    
    // 计算实际需要的 Grid 大小
    grid_size = (n + block_size - 1) / block_size;
    
    printf("Optimal block size: %d\n", block_size);
    printf("Minimum grid size for max occupancy: %d\n", min_grid_size);
    printf("Actual grid size: %d\n", grid_size);
    
    // 启动 Kernel
    my_kernel<<<grid_size, block_size>>>(d_data, n);
}
```

**使用 Nsight Compute 分析**：

```bash
# 使用 Nsight Compute 分析 Occupancy
ncu --metrics sm__warps_active.avg.pct_of_peak ./my_program

# 输出示例：
# sm__warps_active.avg.pct_of_peak: 75.2%
# 说明 Occupancy 为 75.2%
```

**手动计算 Occupancy**：

```cpp
// 获取设备属性
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, 0);

// Kernel 属性
int block_size = 256;
int regs_per_thread = 32;
int shared_mem_per_block = 16384;  // 16 KB

// 计算限制
int max_blocks_per_sm = prop.maxBlocksPerMultiProcessor;  // 32 for Hopper
int max_warps_per_sm = prop.maxThreadsPerMultiProcessor / 32;  // 64 for Hopper
int total_regs = prop.regsPerMultiprocessor;  // 256 KB for Hopper
int total_shared = prop.sharedMemPerMultiprocessor;  // 228 KB for Hopper

// 计算各项限制
int warps_per_block = (block_size + 31) / 32;
int blocks_by_warps = max_warps_per_sm / warps_per_block;
int blocks_by_regs = total_regs / (block_size * regs_per_thread * 4);
int blocks_by_shared = total_shared / shared_mem_per_block;

// 实际可驻留的 Block 数
int actual_blocks = min(max_blocks_per_sm, 
                        min(blocks_by_warps, 
                            min(blocks_by_regs, blocks_by_shared)));

// 计算 Occupancy
int active_warps = actual_blocks * warps_per_block;
float occupancy = (float)active_warps / max_warps_per_sm;

printf("Occupancy: %.1f%%\n", occupancy * 100);
```

## 4.4 Grid 级别的执行

### Grid 的并行执行模型

Grid 定义了整个 Kernel 启动的并行规模，跨越整个 GPU。

**执行模型**：

```
1. Kernel 启动：
   kernel<<<grid, block>>>(args);
   
2. GigaThread 分配 Block：
   - 将 Grid 中的 Block 分配到各个 SM
   - 每个 SM 可以同时执行多个 Block
   
3. 并行执行：
   - 不同 SM 上的 Block 完全并行执行
   - 同一 SM 上的 Block 可能并发或串行执行
   
4. 完成：
   - 所有 Block 执行完成后，Kernel 返回
```

**示例**：

```cpp
// 启动一个大型 Grid
int n = 1000000;
int block_size = 256;
int grid_size = (n + block_size - 1) / block_size;  // 3907 个 Block

kernel<<<grid_size, block_size>>>(data, n);

// 执行过程（假设 H100 有 132 个 SM，每个 SM 可容纳 4 个 Block）：
// 1. 初始：132 × 4 = 528 个 Block 同时执行
// 2. 当某个 SM 完成一个 Block，获取下一个 Block
// 3. 重复直到所有 3907 个 Block 完成
```

### Block 之间的独立性

CUDA 编程模型要求 Block 之间相互独立：

**独立性原则**：

```
1. 执行顺序不确定：
   - Block 可以以任意顺序执行
   - 不能假设 Block 的执行顺序
   
2. 不能直接通信：
   - Block 之间不能通过 Shared Memory 通信
   - 只能通过 Global Memory 通信
   
3. 不能同步：
   - 不能使用 __syncthreads() 跨 Block 同步
   - 需要使用 Cooperative Groups 或多次 Kernel 启动
```

**错误示例**：

```cpp
// 错误：假设 Block 执行顺序
__global__ void wrong_dependency(int* data, int n) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    
    if (bid > 0) {
        // 错误：假设 Block bid-1 已经执行完成
        data[bid * 256 + tid] = data[(bid-1) * 256 + tid] + 1;
    }
}
// 这个 Kernel 的行为是未定义的！
```

**正确示例**：

```cpp
// 正确：使用多次 Kernel 启动
__global__ void step1(int* data, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        data[gid] = compute_step1(data[gid]);
    }
}

__global__ void step2(int* data, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n && gid > 0) {
        data[gid] = data[gid-1] + 1;  // 现在是安全的
    }
}

// 主机代码
step1<<<grid, block>>>(d_data, n);
cudaDeviceSynchronize();  // 确保 step1 完成
step2<<<grid, block>>>(d_data, n);
```

### Cooperative Groups：Grid 级别的同步

CUDA 9.0 引入了 Cooperative Groups，允许 Grid 级别的同步。

**使用 Cooperative Groups**：

```cpp
#include <cooperative_groups.h>

__global__ void cooperative_kernel(int* data, int n) {
    namespace cg = cooperative_groups;
    
    // 获取 Grid Group
    cg::grid_group grid = cg::this_grid();
    
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 阶段 1：所有线程执行计算
    if (gid < n) {
        data[gid] = compute_phase1(data[gid]);
    }
    
    // Grid 级别同步
    grid.sync();
    
    // 阶段 2：所有线程可以安全地使用其他线程的结果
    if (gid < n && gid > 0) {
        data[gid] += data[gid-1];
    }
}

// 主机代码：使用特殊的启动方式
void launch_cooperative_kernel(int* d_data, int n) {
    int block_size = 256;
    int grid_size = (n + block_size - 1) / block_size;
    
    // 检查设备是否支持 Cooperative Launch
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    
    if (!prop.cooperativeLaunch) {
        printf("Device does not support cooperative launch\n");
        return;
    }
    
    // 使用 Cooperative Launch
    void* args[] = {&d_data, &n};
    cudaLaunchCooperativeKernel(
        (void*)cooperative_kernel,
        dim3(grid_size),
        dim3(block_size),
        args
    );
}
```

**限制**：

```
1. 设备支持：
   - 需要 Compute Capability 6.0+
   - 需要设备支持 cooperativeLaunch

2. Grid 大小限制：
   - Grid 中的所有 Block 必须能同时驻留在 GPU 上
   - 限制了 Grid 的最大大小

3. 性能开销：
   - Grid 级别同步的开销比 Block 级别大
   - 可能导致所有 SM 停顿
```

## 本节小结

本节探讨了 Thread Block 的执行与调度：

- **Block 分配**：GigaThread 引擎负责将 Block 分配到 SM
- **Block 同步**：`__syncthreads()` 提供 Block 内同步
- **Block 大小**：影响 Occupancy 和性能的关键参数
- **Grid 执行**：Block 之间独立执行，可以使用 Cooperative Groups 进行 Grid 级别同步

理解这些概念对于编写高效的 CUDA 程序至关重要。下一节我们将探讨 Occupancy 与性能优化。

