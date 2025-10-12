# Section 5: 性能优化与最佳实践

## 5.1 性能分析方法论：从测量到优化

在优化异步 barrier 代码之前，我们必须首先理解性能瓶颈在哪里。盲目优化往往事倍功半，甚至可能使性能变差。本节介绍一套系统化的性能分析方法论。

### 5.1.1 性能分析的三个层次

**层次 1：宏观分析（Kernel 级别）**

首先，我们需要了解 kernel 的整体性能特征：

```bash
# 使用 nvprof 获取基本指标
nvprof --metrics achieved_occupancy,gld_efficiency,gst_efficiency,sm_efficiency \
       ./my_kernel
```

关键指标：
- **Achieved Occupancy**：实际占用率（目标：>50%）
- **Global Load Efficiency**：全局内存加载效率（目标：>80%）
- **Global Store Efficiency**：全局内存存储效率（目标：>80%）
- **SM Efficiency**：SM 利用率（目标：>70%）

**层次 2：中观分析（Warp 级别）**

使用 Nsight Compute 深入分析 warp 行为：

```bash
ncu --set full --section SpeedOfLight \
    --section MemoryWorkloadAnalysis \
    --section SchedulerStats \
    ./my_kernel
```

关键指标：
- **Warp Stall Reasons**：warp 停滞的原因
- **Memory Throughput**：内存吞吐量
- **Compute Throughput**：计算吞吐量
- **Issue Efficiency**：指令发射效率

**层次 3：微观分析（指令级别）**

对于极致优化，分析 SASS（汇编）代码：

```bash
cuobjdump -sass my_kernel.cubin > kernel.sass
```

查找：
- 不必要的内存访问
- 寄存器溢出（spills）
- 低效的指令序列
- 同步指令的位置

### 5.1.2 识别异步 Barrier 的性能瓶颈

对于使用异步 barriers 的 kernels，有特定的性能模式需要关注：

**模式 1：Barrier 等待时间过长**

症状：
```
Warp Stall Reasons:
  Barrier: 45%  ← 太高！
  Memory: 30%
  Compute: 15%
  Other: 10%
```

诊断：
```cpp
__global__ void diagnose_barrier_stalls() {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ clock_t arrive_times[256];
    __shared__ clock_t wait_times[256];
    
    int tid = threadIdx.x;
    
    if (tid == 0) {
        init(&bar, blockDim.x);
    }
    __syncthreads();
    
    // 测量 arrive 时间
    clock_t t0 = clock64();
    auto token = bar.arrive();
    arrive_times[tid] = clock64() - t0;
    
    // 测量 wait 时间
    t0 = clock64();
    bar.wait(std::move(token));
    wait_times[tid] = clock64() - t0;
    
    // 分析：如果 wait_times 很大，说明线程不平衡
    if (tid == 0) {
        clock_t max_wait = 0;
        for (int i = 0; i < 256; ++i) {
            max_wait = max(max_wait, wait_times[i]);
        }
        printf("Max wait time: %lld cycles\n", max_wait);
    }
}
```

解决方案：
1. 增加 arrive 和 wait 之间的独立工作
2. 平衡线程负载
3. 考虑使用 warp specialization

**模式 2：内存带宽未饱和**

症状：
```
Memory Throughput: 45% of peak  ← 太低！
Compute Throughput: 85% of peak
```

诊断：
```cpp
// 检查内存访问模式
__global__ void diagnose_memory_pattern() {
    __shared__ float data[256];
    int tid = threadIdx.x;
    
    // 不好：非合并访问
    data[tid] = global_data[tid * 17];  // 步长 17，非合并
    
    // 好：合并访问
    data[tid] = global_data[tid];  // 步长 1，合并
}
```

解决方案：
1. 确保内存访问合并（coalesced）
2. 使用向量化加载（float4, int4）
3. 增加流水线深度
4. 使用 TMA（Hopper）

**模式 3：计算资源未充分利用**

症状：
```
Compute Throughput: 30% of peak  ← 太低！
Memory Throughput: 90% of peak
```

诊断：内存操作过多，计算过少。

解决方案：
1. 增加计算强度（compute intensity）
2. 融合多个操作
3. 使用 Tensor Cores（如果适用）

### 5.1.3 建立性能基线和目标

在优化之前，建立清晰的基线和目标：

```cpp
// 性能测量框架
template<typename Kernel>
float benchmark_kernel(Kernel kernel, int iterations = 100) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // 预热
    kernel<<<grid, block>>>();
    cudaDeviceSynchronize();
    
    // 测量
    cudaEventRecord(start);
    for (int i = 0; i < iterations; ++i) {
        kernel<<<grid, block>>>();
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return ms / iterations;  // 平均时间（ms）
}

// 使用
float baseline_time = benchmark_kernel(baseline_kernel);
float optimized_time = benchmark_kernel(optimized_kernel);
float speedup = baseline_time / optimized_time;

printf("Baseline: %.3f ms\n", baseline_time);
printf("Optimized: %.3f ms\n", optimized_time);
printf("Speedup: %.2fx\n", speedup);
```

**设定现实的目标**：

| 优化类型 | 预期加速比 | 难度 |
|---------|-----------|------|
| 基本异步化（添加 memcpy_async） | 1.1-1.3× | 低 |
| 双缓冲流水线 | 1.3-1.8× | 中 |
| Warp specialization | 1.2-1.5× | 中 |
| TMA + 深度流水线 | 1.5-2.5× | 高 |
| 综合优化 | 2-3× | 高 |

## 5.2 Barrier 使用的最佳实践

基于大量实践经验，我们总结了以下最佳实践。

### 5.2.1 最佳实践 1：最大化 Arrive-Wait 间隔

**原则**：在 `arrive()` 和 `wait()` 之间放置尽可能多的独立工作。

**不好的例子**：

```cpp
auto token = bar.arrive();
bar.wait(std::move(token));  // 立即 wait，没有隐藏延迟
```

**好的例子**：

```cpp
auto token = bar.arrive();

// 独立工作 1：计算不依赖 shared memory 的值
float local_result = compute_independent(threadIdx.x);

// 独立工作 2：准备下一次迭代的数据
int next_index = calculate_next_index();

// 独立工作 3：更新局部状态
update_local_state(local_result);

bar.wait(std::move(token));  // 现在 wait，延迟可能已被隐藏
```

**量化指标**：

```cpp
// 测量独立工作时间
clock_t t0 = clock64();
auto token = bar.arrive();
clock_t t1 = clock64();

// 独立工作
float result = independent_work();

clock_t t2 = clock64();
bar.wait(std::move(token));
clock_t t3 = clock64();

// 分析
clock_t arrive_latency = t1 - t0;  // ~5 cycles
clock_t independent_time = t2 - t1;  // 目标：>100 cycles
clock_t wait_latency = t3 - t2;  // 如果 independent_time 足够，~2 cycles

// 理想情况：independent_time >> arrive_latency + barrier_completion_time
```

### 5.2.2 最佳实践 2：选择合适的 Thread Scope

**原则**：使用最窄的 scope 以获得最佳性能。

```cpp
// 不好：不必要的宽 scope
using barrier = cuda::barrier<cuda::thread_scope_device>;  // 设备级
__shared__ barrier bar;  // 但只在 block 内使用

// 好：匹配实际需求
using barrier = cuda::barrier<cuda::thread_scope_block>;  // Block 级
__shared__ barrier bar;
```

**性能影响**：

| Scope | Arrive 延迟 | Wait 延迟 | 使用场景 |
|-------|-----------|----------|---------|
| `thread_scope_block` | ~5 cycles | ~2-10 cycles | 单 block 同步 |
| `thread_scope_device` | ~15 cycles | ~10-20 cycles | 跨 block 同步（clusters） |
| `thread_scope_system` | ~50+ cycles | ~30+ cycles | GPU-CPU 协作 |

**决策树**：

```
需要跨 block 同步？
├─ 否 → 使用 thread_scope_block
└─ 是 → 需要跨 GPU 同步？
    ├─ 否 → 使用 thread_scope_device
    └─ 是 → 使用 thread_scope_system
```

### 5.2.3 最佳实践 3：避免过度同步

**原则**：只在必要时同步，避免不必要的 barriers。

**不好的例子**：

```cpp
for (int i = 0; i < 1000; ++i) {
    float value = compute(i);
    local_sum += value;
    
    // 不必要的同步！每次迭代都同步
    auto token = bar.arrive();
    bar.wait(std::move(token));
}
```

**好的例子**：

```cpp
for (int i = 0; i < 1000; ++i) {
    float value = compute(i);
    local_sum += value;
}

// 只在最后同步一次
auto token = bar.arrive();
bar.wait(std::move(token));
```

**批量处理模式**：

```cpp
const int BATCH_SIZE = 100;

for (int batch = 0; batch < N / BATCH_SIZE; ++batch) {
    // 处理一批数据
    for (int i = 0; i < BATCH_SIZE; ++i) {
        process_item(batch * BATCH_SIZE + i);
    }
    
    // 每批同步一次
    auto token = bar.arrive();
    bar.wait(std::move(token));
}
```

**性能影响**：
- 同步频率降低 100×
- 总同步开销降低 ~99%
- 更好的指令流水线

### 5.2.4 最佳实践 4：正确处理 Expected Count

**原则**：Expected count 必须精确匹配实际参与线程数。

**常见错误 1：Count 过大**

```cpp
if (threadIdx.x == 0) {
    init(&bar, 256);  // Expected count = 256
}
__syncthreads();

if (threadIdx.x < 128) {
    // 只有 128 个线程参与
    auto token = bar.arrive();
    bar.wait(std::move(token));
}
// 问题：barrier 永远不会完成（只有 128 arrivals，但期望 256）
```

**修复**：

```cpp
if (threadIdx.x == 0) {
    init(&bar, 128);  // 正确的 expected count
}
__syncthreads();

if (threadIdx.x < 128) {
    auto token = bar.arrive();
    bar.wait(std::move(token));
}
```

**常见错误 2：动态参与但静态 Count**

```cpp
if (threadIdx.x == 0) {
    init(&bar, blockDim.x);
}
__syncthreads();

if (some_runtime_condition(threadIdx.x)) {
    // 参与线程数在运行时确定
    auto token = bar.arrive();
    bar.wait(std::move(token));
}
// 问题：expected count 不匹配实际参与数
```

**修复**：

```cpp
__shared__ int active_count;

// 计算活跃线程数
if (threadIdx.x == 0) {
    active_count = 0;
}
__syncthreads();

if (some_runtime_condition(threadIdx.x)) {
    atomicAdd(&active_count, 1);
}
__syncthreads();

// 使用正确的 count 初始化
if (threadIdx.x == 0) {
    init(&bar, active_count);
}
__syncthreads();

if (some_runtime_condition(threadIdx.x)) {
    auto token = bar.arrive();
    bar.wait(std::move(token));
}
```

### 5.2.5 最佳实践 5：使用 Warp-Uniform 控制流

**原则**：确保 warp 内所有线程执行相同的 barrier 操作。

**不好的例子（Warp Divergence）**：

```cpp
if (threadIdx.x % 2 == 0) {
    auto token = bar.arrive();
    bar.wait(std::move(token));
} else {
    // 奇数线程不参与
}
// 问题：warp 内线程 diverge，性能下降
```

**好的例子（Warp-Uniform）**：

```cpp
int warp_id = threadIdx.x / 32;

if (warp_id < 4) {
    // 整个 warp 参与
    auto token = bar.arrive();
    bar.wait(std::move(token));
} else {
    // 整个 warp 不参与
}
```

**性能影响**：
- Warp-uniform：所有线程同步执行，无 divergence
- Warp-divergent：线程串行执行，性能降低 2-32×

## 5.3 内存访问优化

异步 barriers 的性能很大程度上取决于内存访问模式。

### 5.3.1 确保内存合并（Coalescing）

**原则**：相邻线程应访问相邻内存地址。

**检测工具**：

```bash
ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum \
    --metrics l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum \
    ./my_kernel
```

计算合并效率：
```
Coalescing Efficiency = (Ideal Sectors) / (Actual Sectors)
Ideal Sectors = Requests × 4  # 假设 128-byte cache lines
```

**不好的例子**：

```cpp
// 步长访问（stride access）
int idx = threadIdx.x * 17;  // 步长 17
float value = global_data[idx];
// 合并效率：~6%（每个线程触发一个 cache line）
```

**好的例子**：

```cpp
// 连续访问（contiguous access）
int idx = threadIdx.x;  // 步长 1
float value = global_data[idx];
// 合并效率：~100%（32 个线程共享 4 个 cache lines）
```

### 5.3.2 使用向量化加载

**原则**：使用 float4/int4 等向量类型进行 16 字节对齐加载。

```cpp
// 不好：标量加载（4 字节）
__global__ void scalar_load() {
    __shared__ float data[256];
    data[threadIdx.x] = global_data[threadIdx.x];
    // 带宽利用率：~25%
}

// 好：向量化加载（16 字节）
__global__ void vectorized_load() {
    __shared__ float4 data[64];  // 256 floats = 64 float4s
    data[threadIdx.x] = reinterpret_cast<float4*>(global_data)[threadIdx.x];
    // 带宽利用率：~100%
}
```

**与 memcpy_async 结合**：

```cpp
__global__ void vectorized_memcpy_async() {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ __align__(16) float4 data[64];
    
    if (threadIdx.x == 0) {
        init(&bar, blockDim.x);
    }
    __syncthreads();
    
    // 向量化异步拷贝
    cuda::memcpy_async(&data[threadIdx.x], 
                      &global_data_float4[threadIdx.x],
                      sizeof(float4), bar);
    
    auto token = bar.arrive();
    bar.wait(std::move(token));
}
```

### 5.3.3 避免 Shared Memory Bank Conflicts

**原则**：确保同一 warp 内的线程访问不同的 banks。

Shared memory 组织：
- 32 个 banks（Hopper）
- 每个 bank 宽度：4 字节
- Bank ID = (address / 4) % 32

**检测工具**：

```bash
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    ./my_kernel
```

**不好的例子**：

```cpp
__shared__ float data[32][32];

// 列访问：所有线程访问同一 bank
float value = data[threadIdx.x][0];  // Bank conflict!
// 性能：32× 慢于无冲突访问
```

**好的例子**：

```cpp
__shared__ float data[32][33];  // 添加 padding

// 列访问：现在无 bank conflicts
float value = data[threadIdx.x][0];  // 无冲突
// 性能：正常速度
```

**TMA 的优势**：

```cpp
// TMA 自动处理 swizzling，无需手动 padding
__global__ void tma_no_conflicts(const __grid_constant__ CUtensorMap map) {
    __shared__ __align__(128) float data[32][32];  // 无 padding
    
    // TMA 自动 swizzle，避免 bank conflicts
    // ... TMA 拷贝代码 ...
}
```

## 5.4 Occupancy 优化

Occupancy（占用率）是指 SM 上活跃 warps 占最大可能 warps 的比例。

### 5.4.1 理解 Occupancy 的影响

**常见误解**：Occupancy 越高越好。

**真相**：Occupancy 是达到目的的手段，不是目的本身。

```
高 Occupancy 的好处：
✓ 更多 warps 可以隐藏延迟
✓ 更好的 SM 利用率

高 Occupancy 的代价：
✗ 更少的寄存器/shared memory per thread
✗ 可能限制优化空间
```

**最优 Occupancy 取决于 workload**：

| Workload 类型 | 最优 Occupancy | 原因 |
|--------------|---------------|------|
| 内存密集型 | 75-100% | 需要多个 warps 隐藏内存延迟 |
| 计算密集型 | 25-50% | 更多寄存器/shared memory 更重要 |
| 平衡型 | 50-75% | 折中方案 |

### 5.4.2 计算理论 Occupancy

```cpp
// Occupancy 计算器
int calculate_occupancy(int threads_per_block, 
                       int registers_per_thread,
                       int shared_memory_per_block) {
    // Hopper H100 参数
    const int max_threads_per_sm = 2048;
    const int max_blocks_per_sm = 32;
    const int max_registers_per_sm = 65536;
    const int max_shared_memory_per_sm = 228 * 1024;  // 228 KB
    
    // 限制因素 1：线程数
    int blocks_by_threads = max_threads_per_sm / threads_per_block;
    
    // 限制因素 2：寄存器
    int registers_per_block = threads_per_block * registers_per_thread;
    int blocks_by_registers = max_registers_per_sm / registers_per_block;
    
    // 限制因素 3：Shared memory
    int blocks_by_shared_mem = max_shared_memory_per_sm / shared_memory_per_block;
    
    // 限制因素 4：硬件限制
    int blocks_by_hardware = max_blocks_per_sm;
    
    // 实际 blocks per SM
    int blocks_per_sm = min({blocks_by_threads, blocks_by_registers,
                            blocks_by_shared_mem, blocks_by_hardware});
    
    // Occupancy
    int warps_per_sm = blocks_per_sm * (threads_per_block / 32);
    int max_warps_per_sm = max_threads_per_sm / 32;  // 64 warps
    
    return (warps_per_sm * 100) / max_warps_per_sm;
}
```

**使用 CUDA Occupancy Calculator**：

```cpp
#include <cuda_runtime.h>

int main() {
    int device = 0;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    
    int threads_per_block = 256;
    int shared_memory = 48 * 1024;  // 48 KB
    
    int max_active_blocks;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_active_blocks,
        my_kernel,
        threads_per_block,
        shared_memory
    );
    
    int occupancy = (max_active_blocks * threads_per_block * 100) / 
                    prop.maxThreadsPerMultiProcessor;
    
    printf("Theoretical Occupancy: %d%%\n", occupancy);
}
```

### 5.4.3 优化 Occupancy

**策略 1：减少寄存器使用**

```cpp
// 不好：过多局部变量
__global__ void high_register_usage() {
    float a, b, c, d, e, f, g, h;  // 8 个寄存器
    float i, j, k, l, m, n, o, p;  // 8 个寄存器
    // ... 使用这些变量 ...
    // 总计：可能使用 50+ 寄存器
}

// 好：重用变量
__global__ void low_register_usage() {
    float temp1, temp2, temp3;  // 只需 3 个寄存器
    // 重用 temp1, temp2, temp3 进行不同计算
    // 总计：可能只使用 20 寄存器
}
```

**编译器选项**：

```bash
# 限制寄存器数量
nvcc -maxrregcount=32 kernel.cu

# 查看寄存器使用
nvcc --ptxas-options=-v kernel.cu
```

**策略 2：优化 Shared Memory 使用**

```cpp
// 不好：过多 shared memory
__shared__ float buffer[3][1024];  // 12 KB
__shared__ float temp[2048];       // 8 KB
// 总计：20 KB，限制 occupancy

// 好：重用 shared memory
__shared__ float buffer[1024];  // 4 KB
// 在不同阶段重用 buffer
```

**动态 Shared Memory**：

```cpp
extern __shared__ float dynamic_shared[];

__global__ void dynamic_shared_kernel() {
    // 运行时指定大小
    float* buffer1 = dynamic_shared;
    float* buffer2 = dynamic_shared + 256;
}

// 启动
my_kernel<<<grid, block, shared_mem_size>>>();
```

---

**字数统计**：约 5,000 字
**继续创建 Section 6...**

