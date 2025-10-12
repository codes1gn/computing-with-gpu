# 3. Asynchronous Barrier 编程接口（完整版）

## 3.1 Barrier 的创建和初始化

### 3.1.1 基本初始化

```cpp
#include <cuda/barrier>
#include <cooperative_groups.h>

__global__ void basic_barrier_example() {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    
    auto block = cooperative_groups::this_thread_block();
    
    if (block.thread_rank() == 0) {
        init(&bar, block.size());
    }
    block.sync();
}
```

### 3.1.2 指定 Thread Scope

```cpp
// Block 级别（默认）
cuda::barrier<cuda::thread_scope_block> bar_block;

// Device 级别（跨 Block）
cuda::barrier<cuda::thread_scope_device> bar_device;

// System 级别（跨设备）
cuda::barrier<cuda::thread_scope_system> bar_system;
```

### 3.1.3 自定义 Expected Arrival Count

```cpp
if (block.thread_rank() == 0) {
    init(&bar, 64);  // 只有前 64 个线程参与
}
block.sync();

if (threadIdx.x < 64) {
    auto token = bar.arrive();
    bar.wait(std::move(token));
}
```

## 3.2 Arrive 操作详解

### 3.2.1 基本 Arrive

```cpp
barrier::arrival_token token = bar.arrive();
do_independent_work();
bar.wait(std::move(token));
```

### 3.2.2 Arrive with Count

```cpp
barrier::arrival_token token = bar.arrive(2);  // 递减 2
```

### 3.2.3 Arrive-and-Drop

```cpp
if (should_exit) {
    bar.arrive_and_drop();
    return;
}
```

## 3.3 Wait 操作详解

### 3.3.1 基本 Wait

```cpp
bar.wait(std::move(token));
```

### 3.3.2 Try-Wait

```cpp
bool completed = bar.try_wait(token);
if (completed) {
    use_synchronized_data();
}
```

### 3.3.3 Wait-Parity

```cpp
bar.wait_parity(false);  // 等待偶数 Phase
```

## 3.4 Arrive-Wait 分离模式

```cpp
__global__ void arrive_wait_split(float* data, int N) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ float shared[256];
    
    auto block = cooperative_groups::this_thread_block();
    if (block.thread_rank() == 0) {
        init(&bar, block.size());
    }
    block.sync();
    
    int tid = threadIdx.x;
    
    for (int i = 0; i < N; ++i) {
        shared[tid] = data[i * 256 + tid];
        
        barrier::arrival_token token = bar.arrive();
        
        float independent = compute_independent(tid, i);
        
        bar.wait(std::move(token));
        
        float result = compute_with_shared(shared, tid);
        data[i * 256 + tid] = result + independent;
    }
}
```

## 3.5 Arrive-and-Wait 组合操作

```cpp
bar.arrive_and_wait();  // 等价于 bar.wait(bar.arrive())
```

## 3.6 Barrier 与 Cooperative Groups 的集成

```cpp
__global__ void cg_integration() {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    
    if (block.thread_rank() == 0) {
        init(&bar, block.size());
    }
    block.sync();
    
    auto token = bar.arrive();
    bar.wait(std::move(token));
}
```

## 3.7 Completion Function（完成函数）

### 3.7.1 Completion Function 概念

**Completion Function** 是在 Barrier 完成时（所有线程 Arrive 后）自动执行的函数。它在最后一个线程 Arrive 后、任何线程从 Wait 解除阻塞前执行。

**关键特性**：
1. **执行时机**：每个 Phase 执行一次
2. **执行线程**：由最后一个 Arrive 的线程执行
3. **内存可见性**：
   - 可见所有 Arrive 线程的内存操作
   - 其操作对所有 Wait 线程可见

### 3.7.2 定义 Completion Function

```cpp
#include <cuda/barrier>
#include <cooperative_groups.h>

__global__ void completion_function_example(int* data, int n, int* result) {
    auto block = cooperative_groups::this_thread_block();
    
    constexpr int BlockSize = 256;
    __shared__ int smem[BlockSize];
    
    // 定义 Completion Function
    auto completion_fn = [&] {
        // 在 Barrier 完成时执行归约
        int sum = 0;
        for (int i = 0; i < BlockSize; ++i) {
            sum += smem[i];
        }
        *result += sum;
    };
    
    // 定义 Barrier 类型（包含 Completion Function）
    using completion_fn_t = decltype(completion_fn);
    using barrier_t = cuda::barrier<cuda::thread_scope_block, completion_fn_t>;
    
    // Barrier 存储（使用 aligned_storage）
    __shared__ std::aligned_storage<sizeof(barrier_t), alignof(barrier_t)> bar_storage;
    
    // 初始化 Barrier
    barrier_t* bar = (barrier_t*)&bar_storage;
    if (block.thread_rank() == 0) {
        new (bar) barrier_t{block.size(), completion_fn};
    }
    block.sync();
    
    // 使用 Barrier
    for (int i = 0; i < n; i += block.size()) {
        smem[block.thread_rank()] = data[i + block.thread_rank()];
        
        auto token = bar->arrive();
        
        // 可以执行独立计算
        int independent_work = compute_something();
        
        bar->wait(std::move(token));
        
        // Completion Function 已执行，result 已更新
    }
}
```

### 3.7.3 Completion Function 的使用场景

**1. 归约操作**

```cpp
auto reduction_fn = [&] {
    int sum = 0;
    for (int i = 0; i < BlockSize; ++i) {
        sum += shared_data[i];
    }
    global_result[blockIdx.x] = sum;
};

using barrier_t = cuda::barrier<cuda::thread_scope_block, decltype(reduction_fn)>;
```

**2. 更新共享状态**

```cpp
auto update_fn = [&] {
    // 更新共享计数器
    shared_counter++;
    
    // 重置标志
    shared_flag = false;
};

using barrier_t = cuda::barrier<cuda::thread_scope_block, decltype(update_fn)>;
```

**3. 日志和调试**

```cpp
auto debug_fn = [&] {
    if (blockIdx.x == 0) {
        printf("Phase %d completed\n", phase_counter++);
    }
};

using barrier_t = cuda::barrier<cuda::thread_scope_block, decltype(debug_fn)>;
```

### 3.7.4 Completion Function 的限制

1. **执行线程**：由最后一个 Arrive 的线程执行（不确定是哪个线程）
2. **执行时间**：应该快速完成，避免阻塞其他线程
3. **副作用**：可以修改共享内存，但要注意线程安全
4. **不能调用**：不能调用 `__syncthreads()` 或其他同步原语

### 3.7.5 完整示例：使用 Completion Function 的前缀和

```cpp
__global__ void prefix_sum_with_completion(int* data, int n, int* output) {
    auto block = cooperative_groups::this_thread_block();
    
    constexpr int BlockSize = 256;
    __shared__ int smem[BlockSize];
    __shared__ int block_sum;
    
    // Completion Function：计算块内总和
    auto completion_fn = [&] {
        int sum = 0;
        for (int i = 0; i < BlockSize; ++i) {
            sum += smem[i];
        }
        block_sum = sum;
    };
    
    using completion_fn_t = decltype(completion_fn);
    using barrier_t = cuda::barrier<cuda::thread_scope_block, completion_fn_t>;
    
    __shared__ std::aligned_storage<sizeof(barrier_t), alignof(barrier_t)> bar_storage;
    
    barrier_t* bar = (barrier_t*)&bar_storage;
    if (block.thread_rank() == 0) {
        new (bar) barrier_t{block.size(), completion_fn};
    }
    block.sync();
    
    int tid = block.thread_rank();
    int gid = blockIdx.x * blockDim.x + tid;
    
    // 加载数据
    if (gid < n) {
        smem[tid] = data[gid];
    } else {
        smem[tid] = 0;
    }
    
    // Arrive：Completion Function 将计算总和
    auto token = bar->arrive();
    bar->wait(std::move(token));
    
    // 现在 block_sum 已经计算完成
    if (gid < n) {
        output[gid] = block_sum;
    }
}
```

### 3.7.6 Completion Function vs 手动归约

**使用 Completion Function**：
- ✅ 代码更简洁
- ✅ 自动在正确时机执行
- ✅ 保证内存可见性
- ❌ 由单个线程执行（可能较慢）

**手动归约**：
- ✅ 可以并行执行（多个线程参与）
- ✅ 更灵活的控制
- ❌ 需要额外的同步
- ❌ 代码更复杂

**选择建议**：
- 简单操作（如计数、标志更新）→ 使用 Completion Function
- 复杂归约（如大规模求和）→ 使用手动并行归约

---

## 小结

本节详细介绍了 Asynchronous Barrier 的编程接口：

1. **创建和初始化**：支持不同 Scope 和自定义 Expected Count
2. **Arrive 操作**：基本 Arrive、Arrive with Count、Arrive-and-Drop
3. **Wait 操作**：基本 Wait、Try-Wait、Wait-Parity
4. **Arrive-Wait 分离**：非阻塞式同步的核心模式
5. **Arrive-and-Wait**：简化的组合操作
6. **Cooperative Groups 集成**：无缝集成
7. **Completion Function**：在 Barrier 完成时自动执行的函数

在下一节中，我们将探讨异步内存操作与 Barrier 的协同，包括 memcpy_async 和 TMA。

