# 2. Warp Group 编程接口

在上一节中，我们从硬件和概念层面理解了 Warp Group 的设计动机和物理实现。现在，让我们将视角转向软件层面——如何在实际的 CUDA 程序中使用 Warp Group。这不仅仅是学习几个 API 函数，更重要的是理解 Warp Group 编程模型的精髓：**异步执行**和**协作计算**。

本节将带你深入探讨 Cooperative Groups API 提供的 Warp Group 接口。我们会从最基础的 Warp Group 对象获取开始，逐步深入到同步机制、配置策略，最终让你能够编写高效的 Warp Group 代码。

## 2.1 Warp Group 的组织：从 Cooperative Groups 说起

### Cooperative Groups 框架：统一的线程协作抽象

在深入 Warp Group 的具体 API 之前，我们需要先理解它所依托的框架——Cooperative Groups（协作组）。这是 NVIDIA 在 CUDA 9.0 引入的一个重要特性，旨在提供一个统一的、类型安全的线程协作编程模型。

#### 为什么需要 Cooperative Groups？

在 Cooperative Groups 出现之前，CUDA 程序员面临一个尴尬的局面：

**传统的同步方式**：
```cpp
// Block 级别同步：__syncthreads()
__syncthreads();  // 所有线程必须到达

// Warp 级别同步：__syncwarp()
__syncwarp();     // 同一 Warp 的线程同步

// 问题：
// 1. 缺乏类型安全：容易误用
// 2. 不够灵活：只能同步固定的线程组
// 3. 难以扩展：新的硬件特性需要新的内置函数
```

**Cooperative Groups 的解决方案**：
```cpp
// 统一的接口，类型安全
auto group = cg::this_thread_block();
group.sync();  // 编译器知道这是 Block 级别同步

auto warp = cg::tiled_partition<32>(group);
warp.sync();   // 编译器知道这是 Warp 级别同步

// 优势：
// 1. 类型安全：编译时检查
// 2. 灵活：可以创建任意大小的线程组
// 3. 可扩展：新硬件特性只需添加新类型
```

#### Cooperative Groups 的层次结构

Cooperative Groups 提供了一个完整的线程协作层次：

```
grid_group (整个 Grid)
  ↓
thread_block (Thread Block)
  ↓
thread_block_tile<Size> (Block 的子集，Size 可变)
  ↓
coalesced_group (活跃线程组)
  ↓
thread_group (任意线程组)
```

在 Hopper 架构中，这个层次结构新增了一个重要成员：

```
thread_block (Thread Block)
  ↓
warp_group (128 threads) ← Hopper 新增！
  ↓
thread_block_tile<32> (Warp)
```

**Warp Group 的特殊性**：
- **固定大小**：始终是 128 个线程，不能自定义
- **硬件支持**：有专门的硬件支持（WGMMA、TMA）
- **异步模型**：使用 arrive-wait 模型，而非传统的 sync()

让我详细解释一下 Warp Group 在 Cooperative Groups 框架中的独特地位。

### 获取 Warp Group 对象：`this_warp_group()` 的使用

现在让我们看看如何在代码中获取和使用 Warp Group 对象。这是使用 Warp Group 的第一步，也是最基础的操作。

#### 基本用法

```cpp
#include <cuda/cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void warpgroup_example() {
  // Step 1: 获取当前线程所属的 Warp Group
  // this_warp_group() 返回一个 warp_group 对象
  // 这个对象代表包含当前线程的 128 个线程的协作组
  auto wg = cg::this_warp_group();

  // Step 2: 查询 Warp Group 的属性

  // size(): 返回 Warp Group 的大小，始终是 128
  unsigned int wg_size = wg.size();

  // thread_rank(): 返回当前线程在 Warp Group 中的编号 (0-127)
  // 这个编号决定了线程在 WGMMA 计算中的角色
  unsigned int wg_rank = wg.thread_rank();

  // meta_group_rank(): 返回 Warp Group 在 Thread Block 中的 ID
  // 如果 Block 有 256 个线程，则有 2 个 Warp Group (ID 0 和 1)
  unsigned int wg_id = wg.meta_group_rank();

  // Step 3: 使用这些信息
  // 例如，让每个 Warp Group 的第一个线程打印信息
  if (wg_rank == 0) {
    printf("Warp Group %u: size=%u\n", wg_id, wg_size);
  }
}
```

#### 深入理解：`this_warp_group()` 做了什么？

当你调用 `cg::this_warp_group()` 时，编译器和运行时会执行以下操作：

1. **计算线程 ID**：
   ```cpp
   // 内部实现（简化版）
   unsigned int tid = threadIdx.x + threadIdx.y * blockDim.x +
                      threadIdx.z * blockDim.x * blockDim.y;
   ```

2. **确定 Warp Group 边界**：
   ```cpp
   // Warp Group ID = tid / 128
   unsigned int wg_id = tid / 128;

   // Warp Group 的起始线程 = wg_id * 128
   unsigned int wg_start = wg_id * 128;

   // Warp Group 的结束线程 = wg_start + 127
   unsigned int wg_end = wg_start + 127;
   ```

3. **创建 Warp Group 对象**：
   ```cpp
   // 返回一个包含这些信息的对象
   // 这个对象是轻量级的，通常只包含几个整数
   warp_group wg(wg_id, wg_start, wg_end);
   ```

**关键点**：
- `this_warp_group()` 是一个**编译时和运行时混合**的操作
- 编译器会内联这个函数，生成高效的代码
- 没有额外的运行时开销（相比手动计算）
- 返回的对象是**值类型**，可以安全地复制和传递

#### 实际应用：根据 Warp Group 角色分配任务

一个常见的使用模式是根据 Warp Group ID 分配不同的任务：

```cpp
__global__ void warp_specialized_kernel() {
  auto wg = cg::this_warp_group();
  unsigned int wg_id = wg.meta_group_rank();
  unsigned int wg_rank = wg.thread_rank();

  if (wg_id == 0) {
    // Warp Group 0: 负责数据加载（Producer）
    if (wg_rank < 32) {  // 只用第一个 Warp
      // TMA 数据加载
      // ...
    }
  } else {
    // Warp Group 1+: 负责计算（Consumer）
    // WGMMA 计算
    // ...
  }
}
```

这种模式在 Warp Specialization 中非常常见，我们将在后续章节详细讨论。

### Warp Group ID 的计算

在一个 Thread Block 中,Warp Group ID 的计算方式:

```cpp
__device__ unsigned int warpgroup_id() {
  // Thread ID within block
  unsigned int tid = threadIdx.x + threadIdx.y * blockDim.x + 
                     threadIdx.z * blockDim.x * blockDim.y;
  
  // Warp Group ID = Thread ID / 128
  return tid / 128;
}

__device__ unsigned int warpgroup_rank() {
  // Thread rank within warp group
  unsigned int tid = threadIdx.x + threadIdx.y * blockDim.x + 
                     threadIdx.z * blockDim.x * blockDim.y;
  
  // Rank within warp group = Thread ID % 128
  return tid % 128;
}
```

**关键点**:
- Warp Group ID 从 0 开始编号
- 每个 Warp Group 包含连续的 128 个线程
- Thread Block 大小必须是 128 的倍数

### 完整示例:Warp Group 信息查询

```cpp
#include <cuda/cooperative_groups.h>
#include <stdio.h>

namespace cg = cooperative_groups;

__global__ void query_warpgroup_info() {
  // Get warp group
  auto wg = cg::this_warp_group();
  
  // Thread and warp information
  unsigned int tid = threadIdx.x;
  unsigned int warp_id = tid / 32;
  unsigned int lane_id = tid % 32;
  
  // Warp group information
  unsigned int wg_size = wg.size();
  unsigned int wg_rank = wg.thread_rank();
  unsigned int wg_id = wg.meta_group_rank();
  
  // Print from first thread of each warp
  if (lane_id == 0) {
    printf("Block %d, Warp %d (lane %d): "
           "WarpGroup %d, WG_rank %d, WG_size %d\n",
           blockIdx.x, warp_id, lane_id, 
           wg_id, wg_rank, wg_size);
  }
}

int main() {
  // Launch with 256 threads (2 warp groups)
  query_warpgroup_info<<<1, 256>>>();
  cudaDeviceSynchronize();
  
  return 0;
}
```

**输出示例**:
```
Block 0, Warp 0 (lane 0): WarpGroup 0, WG_rank 0, WG_size 128
Block 0, Warp 1 (lane 0): WarpGroup 0, WG_rank 32, WG_size 128
Block 0, Warp 2 (lane 0): WarpGroup 0, WG_rank 64, WG_size 128
Block 0, Warp 3 (lane 0): WarpGroup 0, WG_rank 96, WG_size 128
Block 0, Warp 4 (lane 0): WarpGroup 1, WG_rank 0, WG_size 128
Block 0, Warp 5 (lane 0): WarpGroup 1, WG_rank 32, WG_size 128
Block 0, Warp 6 (lane 0): WarpGroup 1, WG_rank 64, WG_size 128
Block 0, Warp 7 (lane 0): WarpGroup 1, WG_rank 96, WG_size 128
```

### Thread Block 配置建议

为了有效使用 Warp Group,Thread Block 的配置需要满足:

**基本要求**:
- Block 大小必须是 128 的倍数
- 推荐配置: 128, 256, 512, 1024

**资源考虑**:
```cpp
// Good: 128 threads = 1 warp group
dim3 block(128);

// Good: 256 threads = 2 warp groups
dim3 block(256);

// Good: 512 threads = 4 warp groups
dim3 block(512);

// Bad: 96 threads (not multiple of 128)
dim3 block(96);  // ❌ Cannot form complete warp group

// Bad: 160 threads (not multiple of 128)
dim3 block(160); // ❌ Incomplete warp group
```

## 2.2 Warp Group 级别的同步：异步执行的精髓

在传统的 GPU 编程中，同步通常意味着"等待"——所有线程必须停下来，等待彼此到达同一个点。但 Warp Group 引入了一种全新的同步范式：**到达-等待（arrive-wait）模型**。这不仅仅是 API 的改变，更是编程思维的转变。让我详细解释这个革命性的设计。

### 异步执行模型：从阻塞到非阻塞的范式转变

#### 传统同步模型的问题

在深入 Warp Group 的异步模型之前，让我们先理解传统同步模型的局限性。

**传统同步模型**（阻塞式）：
```cpp
// 示例：使用 __syncthreads() 的传统模式
__global__ void traditional_sync_kernel() {
  __shared__ float smem[1024];

  // Phase 1: Load data
  smem[threadIdx.x] = input[threadIdx.x];

  // 同步点 1：所有线程必须等待
  __syncthreads();  // ← 阻塞！所有线程停在这里

  // Phase 2: Compute
  float result = compute(smem[threadIdx.x]);

  // 同步点 2：再次等待
  __syncthreads();  // ← 又一次阻塞！

  // Phase 3: Store result
  output[threadIdx.x] = result;
}
```

**这个模型的问题**：

1. **完全阻塞**：`__syncthreads()` 是一个栅栏（barrier），所有线程必须到达才能继续
2. **无法重叠**：加载、计算、存储三个阶段完全串行，无法重叠执行
3. **浪费时间**：即使某些线程已经完成，也必须等待最慢的线程

让我用一个时序图来说明：

```
传统同步模型的时序：

Thread 0: [Load]---[Wait]---[Compute]---[Wait]---[Store]
Thread 1: [Load]------[Wait][Compute]---[Wait]---[Store]
Thread 2: [Load]-[Wait]-----[Compute]---[Wait]---[Store]
          ↑              ↑              ↑
          所有线程都在等待最慢的线程

总时间 = Load_max + Compute_max + Store_max + 2×Wait
```

#### Warp Group 的异步模型

Warp Group 引入的 **arrive-wait 模型**彻底改变了这个局面：

```cpp
// 示例：使用 Warp Group 异步模型
__global__ void async_warpgroup_kernel() {
  __shared__ float smem[1024];
  auto wg = cg::this_warp_group();

  // Phase 1: 发起异步操作
  async_load(smem, input);  // 异步加载
  cg::warpgroup_arrive();   // ← 非阻塞！只是标记"我已发起操作"

  // Phase 2: 在等待数据的同时，可以做其他工作！
  prepare_next_iteration();  // 这里可以执行其他代码

  // Phase 3: 在真正需要数据时才等待
  cg::warpgroup_wait(0);    // ← 现在才阻塞，等待数据就绪

  // Phase 4: 使用数据
  float result = compute(smem[threadIdx.x]);
}
```

**关键区别**：

| 特性 | 传统同步 | Warp Group 异步 |
|------|---------|----------------|
| `arrive` 操作 | 阻塞 | **非阻塞** |
| 重叠能力 | 无 | **可以重叠** |
| 灵活性 | 低 | **高** |
| 性能潜力 | 受限 | **更高** |

时序对比：

```
Warp Group 异步模型的时序：

Thread 0: [Load_issue][Prepare][Wait][Compute]
Thread 1: [Load_issue][Prepare][Wait][Compute]
Thread 2: [Load_issue][Prepare][Wait][Compute]
          ↑          ↑        ↑
          发起       做其他   真正等待

总时间 = max(Load, Prepare) + Compute
       < Load + Prepare + Compute  （传统模型）
```

**性能提升的来源**：
- Load 和 Prepare 可以重叠执行
- 只在真正需要数据时才等待
- 减少了不必要的同步开销

### `warpgroup_arrive()`：标记操作已发起

现在让我详细解释 `warpgroup_arrive()` 的工作原理和使用方法。

#### 函数签名和语义

```cpp
namespace cooperative_groups {
  void warpgroup_arrive();
}
```

**语义**：
- **非阻塞**：调用后立即返回，不等待任何事情
- **标记**：向硬件标记"我已经发起了一个异步操作"
- **计数**：内部维护一个计数器，记录有多少个操作在进行中

#### 内部工作原理

当你调用 `warpgroup_arrive()` 时，硬件层面发生了什么？

```cpp
// 伪代码：warpgroup_arrive() 的内部实现
void warpgroup_arrive() {
  // 1. 原子地增加待完成操作计数器
  atomicAdd(&warpgroup_pending_ops, 1);

  // 2. 设置硬件标志位
  // 告诉 Tensor Core / TMA 单元："有新操作发起了"
  set_hardware_flag(WARPGROUP_OP_PENDING);

  // 3. 立即返回（非阻塞！）
  return;
}
```

**关键点**：
- 这是一个**轻量级操作**，只需要几个时钟周期
- 不涉及线程间通信，只是更新硬件状态
- 可以连续调用多次，每次都会增加计数器

#### 使用示例

```cpp
__global__ void warpgroup_arrive_example() {
  __shared__ half smem_A[64][16];
  __shared__ half smem_B[16][64];
  float acc[32] = {0.0f};

  auto wg = cg::this_warp_group();

  for (int k = 0; k < K_tiles; ++k) {
    // Step 1: 发起 WGMMA 操作
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, ..., %31}, %32, %33;"
      : "+f"(acc[0]), ..., "+f"(acc[31])
      : "l"(smem_A), "l"(smem_B)
    );

    // Step 2: 标记操作已发起
    cg::warpgroup_arrive();
    // ← 注意：这里立即返回，WGMMA 还在后台执行！

    // Step 3: 在 WGMMA 执行的同时，可以做其他工作
    if (k + 1 < K_tiles) {
      // 预取下一个 tile 的数据
      prefetch_next_tile(k + 1);
    }

    // Step 4: 在需要结果前等待
    // （稍后会调用 warpgroup_wait）
  }
}
```

**为什么这样设计？**

这种设计允许**流水线执行**：
```
Iteration 0: [WGMMA_issue][arrive][prefetch][wait][use_result]
Iteration 1:              [WGMMA_issue][arrive][prefetch][wait][use_result]
Iteration 2:                           [WGMMA_issue][arrive][prefetch][wait]...

重叠区域：WGMMA 执行 与 prefetch 重叠！
```

### `warpgroup_arrive()`: 标记完成

`warpgroup_arrive()` 用于标记当前 Warp Group 已完成某个阶段的工作:

```cpp
__global__ void async_example() {
  auto wg = cg::this_warp_group();
  
  // Start asynchronous operation
  // (e.g., WGMMA, TMA load)
  wgmma.mma_async.m64n64k16(...);
  
  // Signal that we've issued the operation
  cg::warpgroup_arrive();
  
  // Can do other work here while WGMMA executes
  // ...
}
```

**关键点**:
- `warpgroup_arrive()` 是非阻塞的
- 调用后可以立即执行其他工作
- 通常在发起异步操作后调用

### `warpgroup_wait(count)`：精确控制等待时机

如果说 `warpgroup_arrive()` 是"发起"，那么 `warpgroup_wait()` 就是"等待"。但这个"等待"比你想象的更加灵活和强大。

#### 函数签名和语义

```cpp
namespace cooperative_groups {
  void warpgroup_wait(int count);
}
```

**语义**：
- **阻塞**：调用后会阻塞，直到满足条件
- **条件**：等待直到"待完成操作数量" ≤ `count`
- **灵活**：通过 `count` 参数精确控制等待的粒度

#### 参数 `count` 的含义

这是 `warpgroup_wait()` 最精妙的设计。让我详细解释：

**`count` 的含义**：
- `count = 0`：等待**所有**已发起的操作完成
- `count = N`：等待直到**最多还有 N 个**操作未完成

**内部工作原理**：

```cpp
// 伪代码：warpgroup_wait() 的内部实现
void warpgroup_wait(int count) {
  // 1. 读取当前待完成操作的数量
  int pending = read_pending_ops_count();

  // 2. 如果待完成操作数量 > count，则等待
  while (pending > count) {
    // 等待硬件完成一些操作
    wait_for_hardware();

    // 重新读取待完成操作数量
    pending = read_pending_ops_count();
  }

  // 3. 条件满足，返回
  return;
}
```

#### 使用场景详解

**场景 1：等待所有操作完成**（最常见）

```cpp
__global__ void wait_all_example() {
  auto wg = cg::this_warp_group();
  float acc[32] = {0.0f};

  // 发起一个 WGMMA 操作
  wgmma.mma_async.m64n64k16(...);
  cg::warpgroup_arrive();  // 待完成操作数 = 1

  // 做其他工作...
  other_work();

  // 等待所有操作完成
  cg::warpgroup_wait(0);   // 等待直到待完成操作数 = 0

  // 现在可以安全地使用 acc[] 中的结果
  use_result(acc);
}
```

**场景 2：流水线执行**（高级用法）

这是 `count` 参数真正发挥作用的地方：

```cpp
__global__ void pipelined_example() {
  constexpr int PIPELINE_DEPTH = 3;  // 3 级流水线

  auto wg = cg::this_warp_group();
  float acc[PIPELINE_DEPTH][32];

  // Prologue: 填充流水线
  for (int i = 0; i < PIPELINE_DEPTH; ++i) {
    wgmma.mma_async.m64n64k16(acc[i], ...);
    cg::warpgroup_arrive();
    // 此时待完成操作数 = i + 1
  }

  // Main loop: 流水线执行
  for (int k = PIPELINE_DEPTH; k < K_tiles; ++k) {
    // 关键：等待直到最多还有 (PIPELINE_DEPTH - 1) 个操作未完成
    // 这意味着至少有 1 个操作已经完成
    cg::warpgroup_wait(PIPELINE_DEPTH - 1);

    // 使用最早发起的操作的结果
    int oldest = (k - PIPELINE_DEPTH) % PIPELINE_DEPTH;
    use_result(acc[oldest]);

    // 发起新的操作，填补空缺
    wgmma.mma_async.m64n64k16(acc[k % PIPELINE_DEPTH], ...);
    cg::warpgroup_arrive();
    // 待完成操作数又回到 PIPELINE_DEPTH
  }

  // Epilogue: 排空流水线
  for (int i = 0; i < PIPELINE_DEPTH; ++i) {
    cg::warpgroup_wait(PIPELINE_DEPTH - 1 - i);
    use_result(acc[(K_tiles - PIPELINE_DEPTH + i) % PIPELINE_DEPTH]);
  }
}
```

**流水线的时序分析**：

```
时间 →

Iteration 0: [Issue_0][arrive]
Iteration 1:          [Issue_1][arrive]
Iteration 2:                   [Issue_2][arrive]
Iteration 3:                            [wait(2)][use_0][Issue_3][arrive]
Iteration 4:                                     [wait(2)][use_1][Issue_4][arrive]
                                                  ↑
                                    等待直到最多还有 2 个操作未完成
                                    即：至少有 1 个操作已完成
```

**为什么这样设计？**

通过 `count` 参数，我们可以：
1. **控制流水线深度**：`count = DEPTH - 1` 保持 DEPTH 个操作在进行中
2. **隐藏延迟**：在等待的同时，其他操作还在执行
3. **最大化吞吐量**：保持硬件始终忙碌

#### 实际性能影响

让我量化一下流水线的性能提升：

**无流水线**（`count = 0`）：
```
时间 = N × (Issue + Execute + Wait)
     = N × (5 + 25 + 5) 周期
     = N × 35 周期
```

**3 级流水线**（`count = 2`）：
```
时间 = Prologue + Main + Epilogue
     = 3×5 + (N-3)×5 + 3×5  （Issue 时间）
     + max(Execute)          （重叠执行）
     ≈ N×5 + 25 周期
```

**加速比**：
```
Speedup = (N × 35) / (N × 5 + 25)
        ≈ 7x  （当 N 很大时）
```

这就是为什么流水线如此重要！

#### 常见错误和最佳实践

**错误 1：忘记调用 `warpgroup_wait()`**

```cpp
// ❌ 错误：没有等待就使用结果
wgmma.mma_async.m64n64k16(acc, ...);
cg::warpgroup_arrive();
use_result(acc);  // ← 错误！acc 可能还没准备好
```

**正确做法**：
```cpp
// ✅ 正确：等待后再使用
wgmma.mma_async.m64n64k16(acc, ...);
cg::warpgroup_arrive();
cg::warpgroup_wait(0);  // ← 等待完成
use_result(acc);        // ← 现在安全了
```

**错误 2：`count` 参数设置不当**

```cpp
// ❌ 错误：count 太大，导致数据竞争
for (int k = 0; k < K_tiles; ++k) {
  wgmma.mma_async.m64n64k16(acc, ...);
  cg::warpgroup_arrive();

  cg::warpgroup_wait(10);  // ← 错误！可能有 10 个操作未完成
  use_result(acc);         // ← acc 可能被后续操作覆盖
}
```

**正确做法**：
```cpp
// ✅ 正确：根据流水线深度设置 count
constexpr int DEPTH = 3;
for (int k = 0; k < K_tiles; ++k) {
  if (k >= DEPTH) {
    cg::warpgroup_wait(DEPTH - 1);  // ← 确保最早的操作已完成
    use_result(acc[(k - DEPTH) % DEPTH]);
  }

  wgmma.mma_async.m64n64k16(acc[k % DEPTH], ...);
  cg::warpgroup_arrive();
}
```

### 流水线模式:多级缓冲

`warpgroup_wait(count)` 的参数允许实现多级流水线:

```cpp
__global__ void pipelined_gemm() {
  auto wg = cg::this_warp_group();
  
  constexpr int STAGES = 3;  // 3-stage pipeline
  
  // Prologue: fill pipeline
  for (int stage = 0; stage < STAGES; ++stage) {
    tma_load_async(smem[stage], gmem + stage * tile_size);
    cg::warpgroup_arrive();
  }
  
  // Main loop: overlapped execution
  for (int k = STAGES; k < K_tiles; ++k) {
    // Wait for oldest stage (keep 2 stages in flight)
    cg::warpgroup_wait(STAGES - 1);
    
    // Compute with oldest data
    wgmma.mma_async.m64n64k16(smem[(k - STAGES) % STAGES], ...);
    cg::warpgroup_arrive();
    
    // Load next stage (overlapped with compute)
    tma_load_async(smem[k % STAGES], gmem + k * tile_size);
    cg::warpgroup_arrive();
  }
  
  // Epilogue: drain pipeline
  for (int stage = 0; stage < STAGES; ++stage) {
    cg::warpgroup_wait(STAGES - 1 - stage);
    wgmma.mma_async.m64n64k16(...);
    cg::warpgroup_arrive();
  }
}
```

### Producer-Consumer 模式

Warp Group 同步的典型应用是 Producer-Consumer 模式:

```cpp
__global__ void producer_consumer() {
  auto wg = cg::this_warp_group();
  unsigned int warp_id = threadIdx.x / 32;
  
  if (warp_id == 0) {
    // Producer warp: load data
    for (int i = 0; i < N; ++i) {
      tma_load_async(smem[i], gmem[i]);
      cg::warpgroup_arrive();  // Signal data ready
    }
  } else {
    // Consumer warps: compute
    for (int i = 0; i < N; ++i) {
      cg::warpgroup_wait(0);   // Wait for data
      wgmma.mma_async.m64n64k16(smem[i], ...);
      cg::warpgroup_arrive();  // Signal compute done
    }
  }
}
```

### 同步开销分析

不同同步机制的开销对比:

| 同步类型 | 粒度 | 开销 | 使用场景 |
|----------|------|------|----------|
| `__syncwarp()` | 32 threads | 低 | Warp 内同步 |
| `warpgroup_arrive/wait` | 128 threads | 中 | Warp Group 异步操作 |
| `__syncthreads()` | Block | 高 | Block 级别同步 |
| Kernel 边界 | Grid | 最高 | 全局同步 |

**最佳实践**:
- 尽量使用异步模型,减少同步次数
- 使用流水线隐藏同步开销
- 避免不必要的全局同步

## 2.3 Warp Group 与 Cooperative Groups

### Cooperative Groups 层次结构

Warp Group 是 Cooperative Groups 框架的一部分,理解整个层次结构有助于正确使用:

```cpp
#include <cuda/cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void cg_hierarchy() {
  // Thread level (size = 1)
  auto this_thread = cg::this_thread();
  
  // Warp level (size = 32)
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  
  // Warp Group level (size = 128) - Hopper only
  auto warp_group = cg::this_warp_group();
  
  // Thread Block level (size = blockDim.x * blockDim.y * blockDim.z)
  auto block = cg::this_thread_block();
  
  // Grid level (all blocks)
  auto grid = cg::this_grid();
}
```

### 类型对比

不同 Cooperative Groups 类型的特性:

```cpp
// 1. thread_block: Traditional block-level cooperation
auto block = cg::this_thread_block();
block.sync();  // Equivalent to __syncthreads()

// 2. thread_block_tile<32>: Warp-level cooperation
auto warp = cg::tiled_partition<32>(block);
warp.sync();   // Equivalent to __syncwarp()

// 3. warp_group: Warp Group-level cooperation (Hopper)
auto wg = cg::this_warp_group();
cg::warpgroup_arrive();
cg::warpgroup_wait(0);

// 4. coalesced_group: Active threads only
auto active = cg::coalesced_threads();
active.sync(); // Sync only active threads
```

### 混合使用示例

在实际应用中,可能需要混合使用不同粒度的同步:

```cpp
__global__ void mixed_sync_example(float* A, float* B, float* C) {
  auto block = cg::this_thread_block();
  auto warp = cg::tiled_partition<32>(block);
  auto wg = cg::this_warp_group();
  
  __shared__ float smem[1024];
  
  // 1. Block-level: Load data to shared memory
  smem[threadIdx.x] = A[blockIdx.x * blockDim.x + threadIdx.x];
  block.sync();  // All threads must finish loading
  
  // 2. Warp-level: Warp shuffle for reduction
  float val = smem[threadIdx.x];
  for (int offset = 16; offset > 0; offset /= 2) {
    val += warp.shfl_down(val, offset);
  }
  
  // 3. Warp Group-level: WGMMA computation
  if (threadIdx.x < 128) {
    wgmma.mma_async.m64n64k16(...);
    cg::warpgroup_arrive();
    
    // Other work...
    
    cg::warpgroup_wait(0);
  }
  
  // 4. Block-level: Final synchronization
  block.sync();
  
  if (threadIdx.x == 0) {
    C[blockIdx.x] = smem[0];
  }
}
```

### Warp Group 的独特性

Warp Group 与其他 Cooperative Groups 类型的关键区别:

**1. 固定大小**:
- Warp Group 始终是 128 个线程
- 不能像 `tiled_partition<N>` 那样自定义大小

**2. 硬件支持**:
- Warp Group 有专门的硬件支持 (WGMMA, TMA)
- 其他类型主要是软件抽象

**3. 异步模型**:
- Warp Group 使用 arrive-wait 模型
- 其他类型主要使用同步 `sync()` 方法

**4. Hopper 专属**:
- Warp Group 仅在 Hopper 及更新架构上可用
- 其他类型在较早架构上也可用

## 2.4 Warp Group 的配置

### Thread Block 大小选择

选择合适的 Thread Block 大小对 Warp Group 性能至关重要:

**考虑因素**:

1. **Warp Group 数量**:
```cpp
// 128 threads = 1 warp group
// Good for: Simple kernels, low register pressure
dim3 block(128);

// 256 threads = 2 warp groups
// Good for: Balanced performance, moderate resources
dim3 block(256);

// 512 threads = 4 warp groups
// Good for: High occupancy, hiding latency
dim3 block(512);
```

2. **寄存器使用**:
```cpp
// WGMMA accumulator uses many registers
// Example: FP16 64x64 accumulator = 128 registers per thread

// If kernel uses 128 registers per thread:
// - 128 threads: 16K registers per block
// - 256 threads: 32K registers per block
// - 512 threads: 64K registers per block (may limit occupancy)
```

3. **Shared Memory 使用**:
```cpp
// H100 has 228 KB shared memory per SM
// Example: Double buffering for 64x64 tiles

__shared__ __align__(128) half smem_A[2][64][64];  // 16 KB
__shared__ __align__(128) half smem_B[2][64][64];  // 16 KB
// Total: 32 KB per block

// Can fit: 228 KB / 32 KB = 7 blocks per SM
```

### 占用率计算

使用 CUDA Occupancy Calculator 或 API:

```cpp
#include <cuda_runtime.h>

void calculate_occupancy() {
  int device;
  cudaGetDevice(&device);
  
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, device);
  
  int blockSize = 256;  // 2 warp groups
  int minGridSize, optimalBlockSize;
  
  cudaOccupancyMaxPotentialBlockSize(
    &minGridSize, &optimalBlockSize,
    my_warpgroup_kernel, 0, 0);
  
  printf("Optimal block size: %d\n", optimalBlockSize);
  printf("Min grid size: %d\n", minGridSize);
  
  int numBlocks;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &numBlocks, my_warpgroup_kernel, blockSize, 0);
  
  printf("Active blocks per SM: %d\n", numBlocks);
  printf("Occupancy: %.2f%%\n", 
         100.0 * numBlocks * blockSize / prop.maxThreadsPerMultiProcessor);
}
```

### 资源限制

Hopper H100 的资源限制:

| 资源 | 每 SM 限制 | 每 Block 限制 |
|------|-----------|--------------|
| Threads | 2048 | 1024 |
| Warps | 64 | 32 |
| **Warp Groups** | **16** | **8** |
| Registers | 65536 | 65536 |
| Shared Memory | 228 KB | 228 KB |

**示例计算**:
```cpp
// Configuration: 512 threads per block
// - Threads per block: 512
// - Warp groups per block: 512 / 128 = 4
// - Registers per thread: 128
// - Shared memory per block: 48 KB

// Max blocks per SM (by threads): 2048 / 512 = 4
// Max blocks per SM (by warp groups): 16 / 4 = 4
// Max blocks per SM (by registers): 65536 / (512 * 128) = 1 ❌
// Max blocks per SM (by shared mem): 228 KB / 48 KB = 4

// Actual: Limited by registers to 1 block per SM
// Occupancy: 512 / 2048 = 25%
```

### 配置建议

根据不同场景选择配置:

**1. 计算密集型** (WGMMA 为主):
```cpp
// Use 256 threads (2 warp groups)
// - Moderate register pressure
// - Good balance between occupancy and performance
dim3 block(256);
dim3 grid((M + 63) / 64, (N + 63) / 64);
```

**2. 内存密集型** (TMA + WGMMA):
```cpp
// Use 128 threads (1 warp group)
// - Lower register pressure
// - More shared memory per warp group
// - Better for complex data layouts
dim3 block(128);
dim3 grid((M + 63) / 64, (N + 63) / 64);
```

**3. 高吞吐量** (流水线优化):
```cpp
// Use 512 threads (4 warp groups)
// - High occupancy
// - Better latency hiding
// - Requires careful resource management
dim3 block(512);
dim3 grid((M + 255) / 256, (N + 63) / 64);
```

---

**本节小结**:

我们学习了 Warp Group 的编程接口:
1. **组织方式**: 使用 Cooperative Groups API 获取和管理 Warp Group
2. **同步机制**: `warpgroup_arrive()` 和 `warpgroup_wait()` 的异步模型
3. **框架集成**: Warp Group 在 Cooperative Groups 层次结构中的位置
4. **配置策略**: 如何选择合适的 Thread Block 大小和资源配置

下一节我们将深入探讨 WGMMA 指令,学习如何使用 Warp Group 进行高性能矩阵乘法。

