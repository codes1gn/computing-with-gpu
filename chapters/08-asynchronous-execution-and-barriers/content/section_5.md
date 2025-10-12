# 5. 性能优化与最佳实践

## 5.1 Barrier 的开销分析

### 5.1.1 Barrier 操作的延迟

**硬件加速 (Hopper CC 9.0)**：

| 操作 | 延迟 (cycles) | 说明 |
|------|--------------|------|
| `init()` | ~10 | 初始化 Barrier |
| `arrive()` | ~5 | 非阻塞，原子递减 |
| `wait()` (fast path) | ~2 | Phase 已完成，立即返回 |
| `wait()` (slow path) | ~10 + 等待时间 | Phase 未完成，阻塞 |
| `arrive_and_wait()` | ~15 | 组合操作 |
| `arrive_and_drop()` | ~8 | Arrive 并退出 |

**软件模拟 (Ampere CC 8.0)**：

| 操作 | 延迟 (cycles) | 说明 |
|------|--------------|------|
| `arrive()` | ~20 | 使用 atomicSub |
| `wait()` | ~30 + 等待时间 | 软件轮询 |
| `arrive_and_wait()` | ~50 | 组合操作 |

### 5.1.2 与传统同步的对比

**`__syncthreads()` 开销**：
- 延迟：~10-15 cycles (硬件实现)
- 特点：简单、快速、但阻塞所有线程

**Asynchronous Barrier 开销**：
- 延迟：~15-20 cycles (arrive + wait)
- 特点：灵活、支持非阻塞、但稍慢

**何时使用 Asynchronous Barrier**：
- ✅ 需要 Arrive-Wait 分离
- ✅ 需要隐藏延迟
- ✅ 需要复杂同步模式（Producer-Consumer）
- ❌ 简单的全线程块同步（使用 `__syncthreads()` 更快）

### 5.1.3 开销来源分析

**1. 原子操作开销**：
```cpp
// arrive() 内部执行原子递减
atomicSub(&barrier_count, 1);  // ~5 cycles on Hopper
```

**2. Phase 检查开销**：
```cpp
// wait() 需要检查 Phase
while (token.phase != barrier.current_phase) {
    // 等待
}
```

**3. 内存栅栏开销**：
```cpp
// arrive() 隐式执行内存栅栏
__threadfence_block();  // ~3-5 cycles
```

### 5.1.4 减少开销的技巧

**1. 批量操作**：
```cpp
// 不好：频繁的小同步
for (int i = 0; i < 1000; ++i) {
    do_small_work(i);
    bar.arrive_and_wait();  // 1000 次同步
}

// 好：批量处理
for (int i = 0; i < 1000; i += 10) {
    for (int j = 0; j < 10; ++j) {
        do_small_work(i + j);
    }
    bar.arrive_and_wait();  // 100 次同步
}
```

**2. 使用 `arrive_and_wait()` 简化**：
```cpp
// 不好：两次函数调用
auto token = bar.arrive();
bar.wait(std::move(token));

// 好：一次函数调用
bar.arrive_and_wait();
```

**3. 避免不必要的同步**：
```cpp
// 不好：每次迭代都同步
for (int i = 0; i < N; ++i) {
    local_work[i] = compute(i);
    bar.arrive_and_wait();  // 不必要
}

// 好：只在需要时同步
for (int i = 0; i < N; ++i) {
    local_work[i] = compute(i);
}
bar.arrive_and_wait();  // 一次同步
```

---

## 5.2 流水线优化：重叠数据传输和计算

### 5.2.1 流水线优化原理

**目标**：最大化硬件利用率，重叠不同操作。

**关键指标**：
- **吞吐量 (Throughput)**：单位时间处理的数据量
- **延迟 (Latency)**：单个操作的完成时间
- **利用率 (Utilization)**：硬件资源的使用百分比

### 5.2.2 优化策略

**策略 1：双缓冲（Double Buffering）**

```cpp
// 基本双缓冲模板
__global__ void double_buffer_optimized(float* input, float* output, int N) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ float buffer[2][TILE_SIZE];
    
    // 初始化
    auto block = cooperative_groups::this_thread_block();
    if (block.thread_rank() == 0) {
        init(&bar, block.size());
    }
    block.sync();
    
    int tid = threadIdx.x;
    
    // 预加载第一个 tile
    load_tile(buffer[0], input, 0, bar);
    auto token = bar.arrive();
    
    for (int tile = 1; tile < N / TILE_SIZE; ++tile) {
        // 加载下一个 tile（重叠）
        load_tile(buffer[tile % 2], input, tile, bar);
        auto next_token = bar.arrive();
        
        // 等待前一个 tile
        bar.wait(std::move(token));
        
        // 计算前一个 tile
        compute_tile(buffer[(tile - 1) % 2], output, tile - 1);
        
        token = std::move(next_token);
    }
    
    // 处理最后一个 tile
    bar.wait(std::move(token));
    compute_tile(buffer[(N / TILE_SIZE - 1) % 2], output, N / TILE_SIZE - 1);
}
```

**性能分析**：
- **无流水线**：Time = N × (Load + Compute)
- **双缓冲**：Time ≈ Load + N × max(Load, Compute)
- **加速比**：如果 Load = Compute，加速 2×

**策略 2：三缓冲（Triple Buffering）**

适用于 Load-Compute-Store 三阶段完全重叠的场景。

**策略 3：软件流水线展开**

```cpp
// 展开流水线，减少循环开销
#pragma unroll 4
for (int i = 0; i < N; i += 4) {
    // 展开 4 次迭代
    load_tile(buffer[i % 2], input, i, bar);
    // ...
}
```

### 5.2.3 流水线调优技巧

**1. 平衡各阶段时间**：
```cpp
// 测量各阶段时间
clock_t load_start = clock64();
load_data();
clock_t load_end = clock64();
printf("Load time: %lld cycles\n", load_end - load_start);

// 调整 tile 大小以平衡时间
```

**2. 选择合适的缓冲区大小**：
```cpp
// 权衡：缓冲区大小 vs 共享内存限制
constexpr int TILE_SIZE = 256;  // 1 KB per buffer
constexpr int NUM_BUFFERS = 3;  // 3 KB total
static_assert(TILE_SIZE * NUM_BUFFERS * sizeof(float) <= 48 * 1024, 
              "Exceeds shared memory limit");
```

**3. 使用 Nsight Compute 分析**：
```bash
ncu --set full --section SpeedOfLight \
    --section MemoryWorkloadAnalysis \
    ./my_kernel
```

---

## 5.3 Warp Specialization：Producer-Consumer 分工

### 5.3.1 Warp Specialization 概念

**定义**：将线程块中的 Warps 分配不同的角色，专门执行特定任务。

**常见模式**：
- **Producer Warps**：负责数据加载
- **Consumer Warps**：负责数据计算
- **Hybrid Warps**：同时执行加载和计算

### 5.3.2 实现 Warp Specialization

```cpp
__global__ void warp_specialization_optimized(
    float* input, 
    float* output, 
    int N
) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier ready[2];
    __shared__ barrier filled[2];
    __shared__ float buffer[2][256];
    
    auto block = cooperative_groups::this_thread_block();
    
    // 初始化 Barriers
    if (block.thread_rank() < 4) {
        int idx = block.thread_rank();
        if (idx < 2) {
            init(&ready[idx], block.size());
        } else {
            init(&filled[idx - 2], block.size());
        }
    }
    block.sync();
    
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    
    if (warp_id == 0) {
        // Producer Warp：专门负责加载
        for (int i = 0; i < N / 256; ++i) {
            ready[i % 2].arrive_and_wait();
            
            // 使用 coalesced 访问加载数据
            for (int j = lane_id; j < 256; j += 32) {
                buffer[i % 2][j] = input[i * 256 + j];
            }
            
            filled[i % 2].arrive();
        }
    } else {
        // Consumer Warps：专门负责计算
        ready[0].arrive();
        ready[1].arrive();
        
        for (int i = 0; i < N / 256; ++i) {
            filled[i % 2].arrive_and_wait();
            
            // 并行计算
            int base = (warp_id - 1) * 32;
            for (int j = lane_id; j < 32; ++j) {
                int idx = base + j;
                if (idx < 256) {
                    output[i * 256 + idx] = compute(buffer[i % 2][idx]);
                }
            }
            
            ready[i % 2].arrive();
        }
    }
}
```

### 5.3.3 Warp Specialization 的优势

**1. 更好的指令缓存利用**：
- Producer Warps 只执行加载指令
- Consumer Warps 只执行计算指令
- 减少指令缓存抖动

**2. 更好的数据局部性**：
- Producer Warps 专注于内存访问
- Consumer Warps 专注于寄存器操作

**3. 更灵活的资源分配**：
```cpp
// 根据负载调整 Producer/Consumer 比例
constexpr int NUM_PRODUCER_WARPS = 1;  // 1 个 Producer
constexpr int NUM_CONSUMER_WARPS = 7;  // 7 个 Consumers
```

### 5.3.4 Warp Specialization 的挑战

**1. 负载不平衡**：
```cpp
// 问题：Producer 太快，Consumers 跟不上
// 解决：增加 Consumer Warps 数量

// 问题：Producer 太慢，Consumers 空闲
// 解决：增加 Producer Warps 或优化加载
```

**2. 同步开销**：
```cpp
// 每次迭代需要 2 次 Barrier 同步
// 优化：批量处理多个 tiles
```

**3. 寄存器压力**：
```cpp
// Producer 和 Consumer 使用不同的寄存器
// 可能导致寄存器溢出
// 解决：调整 Warp 数量或优化寄存器使用
```

---

## 5.4 避免死锁和性能陷阱

### 5.4.1 常见死锁场景

**场景 1：Expected Count 不匹配**

```cpp
// 错误：Expected Count = 256，但只有 128 个线程 Arrive
if (block.thread_rank() == 0) {
    init(&bar, 256);  // 错误！
}
block.sync();

if (threadIdx.x < 128) {
    bar.arrive_and_wait();  // 只有 128 个线程 Arrive
}
// 死锁：等待 256 个 Arrive，但只有 128 个
```

**解决方案**：
```cpp
// 正确：Expected Count 匹配参与线程数
int num_participants = 128;
if (block.thread_rank() == 0) {
    init(&bar, num_participants);
}
block.sync();

if (threadIdx.x < num_participants) {
    bar.arrive_and_wait();
}
```

**场景 2：跳过 Wait**

```cpp
// 错误：条件跳过 Wait
for (int i = 0; i < N; ++i) {
    auto token = bar.arrive();
    
    if (some_condition) {
        continue;  // 跳过 Wait！
    }
    
    bar.wait(std::move(token));
}
// 死锁：Phase 混乱
```

**解决方案**：
```cpp
// 正确：确保每次 Arrive 都有 Wait
for (int i = 0; i < N; ++i) {
    auto token = bar.arrive();
    
    if (some_condition) {
        bar.wait(std::move(token));  // 仍然 Wait
        continue;
    }
    
    bar.wait(std::move(token));
}
```

**场景 3：Token 重用**

```cpp
// 错误：重用 Token
auto token = bar.arrive();
bar.wait(token);  // 错误：应该使用 std::move
bar.wait(token);  // 错误：Token 已失效
```

**解决方案**：
```cpp
// 正确：使用 std::move
auto token = bar.arrive();
bar.wait(std::move(token));  // Token 被移动，不能再使用
```

### 5.4.2 性能陷阱

**陷阱 1：过度同步**

```cpp
// 不好：每次操作都同步
for (int i = 0; i < N; ++i) {
    data[i] = compute(i);
    bar.arrive_and_wait();  // 过度同步
}

// 好：批量处理
for (int i = 0; i < N; ++i) {
    data[i] = compute(i);
}
bar.arrive_and_wait();  // 一次同步
```

**陷阱 2：Warp 分歧**

```cpp
// 不好：Warp 分歧
if (threadIdx.x % 2 == 0) {
    auto token = bar.arrive();
    // ...
    bar.wait(std::move(token));
} else {
    auto token = bar.arrive();
    // 不同的代码路径
    bar.wait(std::move(token));
}

// 好：保持 Warp 收敛
auto token = bar.arrive();
if (threadIdx.x % 2 == 0) {
    // ...
} else {
    // ...
}
bar.wait(std::move(token));
```

**陷阱 3：未对齐的内存访问**

```cpp
// 不好：未对齐
__shared__ float buffer[256];  // 可能未对齐
cuda::memcpy_async(buffer, global, sizeof(buffer), bar);

// 好：强制对齐
__shared__ __align__(16) float buffer[256];
cuda::memcpy_async(buffer, global, sizeof(buffer), bar);
```

### 5.4.3 调试技巧

**1. 使用 Compute Sanitizer**：
```bash
compute-sanitizer --tool synccheck ./my_kernel
compute-sanitizer --tool racecheck ./my_kernel
```

**2. 添加断言**：
```cpp
if (block.thread_rank() == 0) {
    assert(expected_count == block.size());
    init(&bar, expected_count);
}
```

**3. 打印调试信息**：
```cpp
if (threadIdx.x == 0 && blockIdx.x == 0) {
    printf("Phase %d: Count = %d\n", phase, count);
}
```

---

## 5.5 使用 Nsight Compute 分析异步执行

### 5.5.1 关键指标

**1. Barrier Efficiency**：
```bash
ncu --metrics sm__barrier_efficiency ./my_kernel
```

**2. Warp Stall Reasons**：
```bash
ncu --metrics smsp__warp_issue_stalled_barrier_per_warp_active ./my_kernel
```

**3. Memory Throughput**：
```bash
ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed ./my_kernel
```

### 5.5.2 分析流程

**步骤 1：收集基线数据**：
```bash
ncu --set full -o baseline ./my_kernel
```

**步骤 2：识别瓶颈**：
```bash
ncu-ui baseline.ncu-rep
# 查看 "Speed of Light" 部分
# 查看 "Warp State Statistics"
```

**步骤 3：优化并对比**：
```bash
ncu --set full -o optimized ./my_kernel_optimized
ncu --import baseline.ncu-rep optimized.ncu-rep
```

### 5.5.3 常见优化建议

**如果 Barrier Stall 高**：
- 减少同步频率
- 增加 Arrive-Wait 之间的工作量
- 使用流水线隐藏延迟

**如果 Memory Throughput 低**：
- 检查内存访问模式
- 使用 memcpy_async 或 TMA
- 优化数据布局

**如果 Occupancy 低**：
- 减少寄存器使用
- 减少共享内存使用
- 调整线程块大小

---

## 小结

本节介绍了性能优化与最佳实践：

1. **Barrier 开销分析**：理解各操作的延迟，选择合适的同步方式
2. **流水线优化**：双缓冲、三缓冲，重叠数据传输和计算
3. **Warp Specialization**：Producer-Consumer 分工，提升资源利用率
4. **避免死锁**：Expected Count 匹配、不跳过 Wait、正确使用 Token
5. **Nsight Compute 分析**：识别瓶颈，指导优化

在下一节中，我们将通过实战案例展示这些技术的综合应用。

