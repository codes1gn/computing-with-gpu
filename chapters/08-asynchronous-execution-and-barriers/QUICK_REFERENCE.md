# Asynchronous Barrier 快速参考

> **快速查阅 Asynchronous Barrier 的关键 API 和使用模式**

---

## 📚 头文件

```cpp
#include <cuda/barrier>              // C++ Barrier API
#include <cooperative_groups.h>      // Cooperative Groups
#include <cuda_awbarrier_primitives.h>  // C-style Primitives (可选)
```

---

## 🔧 基本用法

### 1. 声明和初始化

```cpp
// 声明 Barrier（在共享内存中）
using barrier = cuda::barrier<cuda::thread_scope_block>;
__shared__ barrier bar;

// 初始化（单线程）
auto block = cooperative_groups::this_thread_block();
if (block.thread_rank() == 0) {
    init(&bar, block.size());  // 期望到达计数 = 线程块大小
}
block.sync();  // 引导同步
```

### 2. Arrive-Wait 模式

```cpp
// Arrive（非阻塞）
barrier::arrival_token token = bar.arrive();

// 执行独立工作
do_independent_work();

// Wait（阻塞直到所有线程 Arrive）
bar.wait(std::move(token));
```

### 3. Arrive-and-Wait（简化版）

```cpp
// 组合操作（等价于 bar.wait(bar.arrive())）
bar.arrive_and_wait();
```

### 4. Arrive-and-Drop（提前退出）

```cpp
// 退出参与
bar.arrive_and_drop();
return;  // 线程退出
```

---

## 📖 API 参考

### Barrier 类型

```cpp
// Block 级别（默认）
cuda::barrier<cuda::thread_scope_block> bar_block;

// Device 级别
cuda::barrier<cuda::thread_scope_device> bar_device;

// System 级别
cuda::barrier<cuda::thread_scope_system> bar_system;

// 带 Completion Function
cuda::barrier<cuda::thread_scope_block, CompletionFn> bar_with_fn;
```

### 初始化

```cpp
// 基本初始化
void init(barrier* bar, uint32_t expected_count);

// 带 Completion Function
void init(barrier* bar, uint32_t expected_count, CompletionFn fn);
```

### Arrive 操作

```cpp
// 基本 Arrive
barrier::arrival_token arrive();

// Arrive with Count
barrier::arrival_token arrive(uint32_t count);

// Arrive-and-Wait
void arrive_and_wait();

// Arrive-and-Drop
void arrive_and_drop();
```

### Wait 操作

```cpp
// 基本 Wait
void wait(arrival_token&& token);

// Try-Wait（非阻塞）
bool try_wait(arrival_token& token);

// Wait-Parity
void wait_parity(bool parity);
```

---

## 🎯 常用模式

### 模式 1: 简单同步

```cpp
__global__ void simple_sync() {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    
    auto block = cooperative_groups::this_thread_block();
    if (block.thread_rank() == 0) {
        init(&bar, block.size());
    }
    block.sync();
    
    for (int i = 0; i < N; ++i) {
        do_work(i);
        bar.arrive_and_wait();  // 简单同步
    }
}
```

### 模式 2: 隐藏延迟

```cpp
__global__ void hide_latency() {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ float shared[256];
    
    // ... 初始化 ...
    
    for (int i = 0; i < N; ++i) {
        // 加载数据
        shared[tid] = data[i];
        
        // Arrive（非阻塞）
        auto token = bar.arrive();
        
        // 独立计算（隐藏延迟）
        float result = expensive_computation();
        
        // Wait
        bar.wait(std::move(token));
        
        // 使用共享数据
        use_shared_data(shared);
    }
}
```

### 模式 3: 双缓冲流水线

```cpp
__global__ void double_buffer() {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ float buffer[2][256];
    
    // ... 初始化 ...
    
    // 加载第一个缓冲区
    load_data(buffer[0]);
    auto token0 = bar.arrive();
    
    for (int i = 1; i < N; ++i) {
        // 加载下一个缓冲区（重叠）
        load_data(buffer[i % 2]);
        auto token_next = bar.arrive();
        
        // 等待前一个缓冲区
        bar.wait(std::move(token0));
        
        // 处理前一个缓冲区
        process(buffer[(i - 1) % 2]);
        
        // 更新 Token
        token0 = std::move(token_next);
    }
    
    // 处理最后一个缓冲区
    bar.wait(std::move(token0));
    process(buffer[(N - 1) % 2]);
}
```

### 模式 4: Producer-Consumer

```cpp
__global__ void producer_consumer() {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier ready[2];   // 缓冲区准备好
    __shared__ barrier filled[2];  // 缓冲区已填充
    __shared__ float buffer[2][256];
    
    auto block = cooperative_groups::this_thread_block();
    
    // 初始化 4 个 Barriers
    if (block.thread_rank() < 4) {
        init(&ready[block.thread_rank() / 2], block.size());
        init(&filled[block.thread_rank() / 2], block.size());
    }
    block.sync();
    
    if (threadIdx.x < 32) {
        // Producer Warp
        for (int i = 0; i < N; ++i) {
            ready[i % 2].arrive_and_wait();  // 等待缓冲区准备好
            produce_data(buffer[i % 2]);     // 生产数据
            filled[i % 2].arrive();          // 信号缓冲区已填充
        }
    } else {
        // Consumer Warps
        ready[0].arrive();  // 信号缓冲区 0 准备好
        ready[1].arrive();  // 信号缓冲区 1 准备好
        
        for (int i = 0; i < N; ++i) {
            filled[i % 2].arrive_and_wait();  // 等待缓冲区填充
            consume_data(buffer[i % 2]);      // 消费数据
            ready[i % 2].arrive();            // 信号缓冲区准备好
        }
    }
}
```

### 模式 5: 提前退出

```cpp
__global__ void early_exit(int* flags) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    
    // ... 初始化 ...
    
    for (int i = 0; i < N; ++i) {
        // 检查退出条件
        if (flags[threadIdx.x] == 1) {
            bar.arrive_and_drop();  // 退出参与
            return;
        }
        
        // 正常处理
        do_work(i);
        bar.arrive_and_wait();
    }
}
```

---

## ⚡ 性能提示

### ✅ 推荐做法

1. **保持 Warp 收敛**
   ```cpp
   // 好：所有线程执行相同路径
   auto token = bar.arrive();
   do_work();
   bar.wait(std::move(token));
   ```

2. **在 Arrive-Wait 之间执行独立计算**
   ```cpp
   auto token = bar.arrive();
   float result = independent_computation();  // 隐藏延迟
   bar.wait(std::move(token));
   ```

3. **使用 Arrive-and-Wait 简化代码**
   ```cpp
   // 简单场景使用组合操作
   bar.arrive_and_wait();
   ```

4. **正确管理 Phase**
   ```cpp
   // 确保每次 Arrive 都有对应的 Wait
   for (int i = 0; i < N; ++i) {
       auto token = bar.arrive();
       // ... 工作 ...
       bar.wait(std::move(token));  // 不要跳过
   }
   ```

### ❌ 避免的做法

1. **不要在 Wait 前访问依赖数据**
   ```cpp
   // 错误：数据竞争
   shared[tid] = data[tid];
   auto token = bar.arrive();
   float wrong = shared[(tid + 1) % 256];  // ❌ 错误！
   bar.wait(std::move(token));
   ```

2. **不要跳过 Wait**
   ```cpp
   // 错误：Phase 混乱
   auto token = bar.arrive();
   if (condition) {
       continue;  // ❌ 跳过 Wait，导致死锁
   }
   bar.wait(std::move(token));
   ```

3. **不要重用 Token**
   ```cpp
   // 错误：Token 只能使用一次
   auto token = bar.arrive();
   bar.wait(token);  // ❌ 应该使用 std::move(token)
   bar.wait(token);  // ❌ Token 已失效
   ```

4. **不要忘记引导同步**
   ```cpp
   // 错误：未同步就使用 Barrier
   if (threadIdx.x == 0) {
       init(&bar, blockDim.x);
   }
   // ❌ 缺少 block.sync()
   auto token = bar.arrive();  // 未定义行为
   ```

---

## 🔍 调试技巧

### 1. 检查 Compute Capability

```cpp
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, 0);
if (prop.major < 8) {
    printf("Warning: No hardware acceleration (CC %d.%d)\n", 
           prop.major, prop.minor);
}
```

### 2. 使用 Compute Sanitizer

```bash
compute-sanitizer --tool synccheck ./my_kernel
```

### 3. 添加调试输出

```cpp
if (threadIdx.x == 0 && blockIdx.x == 0) {
    printf("Barrier: Phase %d, Count %d\n", phase, count);
}
```

### 4. 验证 Expected Count

```cpp
// 确保 Expected Count 正确
int expected = block.size();
if (threadIdx.x == 0) {
    printf("Expected Count: %d, Actual Threads: %d\n", 
           expected, blockDim.x);
}
```

---

## 📊 性能对比

| 操作 | Ampere (软件) | Hopper (硬件) | 提升 |
|------|--------------|--------------|------|
| `arrive()` | ~20 cycles | ~5 cycles | 4× |
| `wait()` | ~30 cycles | ~10 cycles | 3× |
| `arrive_and_wait()` | ~50 cycles | ~15 cycles | 3.3× |

---

## 🔗 相关资源

- [CUDA C++ Programming Guide - Asynchronous Barrier](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-barrier)
- [CUDA C++ Core Libraries - cuda::barrier](https://nvidia.github.io/cccl/libcudacxx/extended_api/synchronization_primitives/barrier.html)
- [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)

---

**版本**: v1.0  
**最后更新**: 2025-01-15

