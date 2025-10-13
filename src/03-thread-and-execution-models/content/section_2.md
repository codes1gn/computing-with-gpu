# 2. SIMT 执行模型深入解析

SIMT（Single Instruction, Multiple Threads）是 NVIDIA GPU 的核心执行模型。理解 SIMT 对于编写高效的 GPU 程序至关重要，因为它直接影响程序的性能和行为。

## 2.1 SIMT 架构原理

### SIMD vs SIMT 的区别

在深入 SIMT 之前，我们先对比一下 SIMD（Single Instruction, Multiple Data）和 SIMT 的区别：

**SIMD（传统向量处理）**：
- **显式向量化**：程序员必须显式地将数据打包成向量
- **固定宽度**：向量宽度由硬件固定（如 AVX-512 是 512 位）
- **统一控制流**：所有向量元素必须执行相同的代码路径
- **示例**：Intel SSE/AVX、ARM NEON

```cpp
// SIMD 示例（使用 AVX）
__m256 a = _mm256_load_ps(data_a);
__m256 b = _mm256_load_ps(data_b);
__m256 c = _mm256_add_ps(a, b);  // 8 个浮点数同时相加
_mm256_store_ps(data_c, c);
```

**SIMT（GPU 执行模型）**：
- **隐式并行**：程序员编写标量代码，硬件自动并行化
- **灵活线程数**：可以启动任意数量的线程
- **独立线程抽象**：每个线程有自己的程序计数器和寄存器
- **条件执行**：支持线程级别的条件分支（虽然有性能代价）

```cpp
// SIMT 示例（CUDA）
__global__ void add(float* a, float* b, float* c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        c[tid] = a[tid] + b[tid];  // 每个线程独立执行
    }
}
```

### SIMT 的设计思想：单指令，多线程

SIMT 的核心思想是：**在 Warp 级别执行相同的指令，但每个线程操作不同的数据和寄存器**。

**关键特性**：

1. **Warp 级别的指令发射**：
   - Warp Scheduler 为整个 Warp（32 个线程）发射一条指令
   - 这 32 个线程同时执行这条指令
   - 每个线程使用自己的寄存器和数据

2. **独立的线程状态**：
   - 每个线程有自己的程序计数器（PC）
   - 每个线程有自己的寄存器集合
   - 每个线程可以独立地执行条件分支

3. **硬件管理的并行**：
   - 程序员不需要显式管理向量化
   - 硬件自动将标量代码并行化到 32 个线程
   - 编译器和硬件协同优化执行

### Warp 级别的指令发射

让我们深入了解 Warp 如何执行指令：

**指令发射流程**：

```
1. Warp Scheduler 选择一个就绪的 Warp
2. 从该 Warp 的 PC 位置取指令
3. 将指令发射到执行单元
4. 32 个线程同时执行该指令
5. 更新 Warp 的 PC，准备下一条指令
```

**示例：向量加法**

```cpp
__global__ void vector_add(float* a, float* b, float* c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        float x = a[tid];  // 指令 1：加载 a[tid]
        float y = b[tid];  // 指令 2：加载 b[tid]
        float z = x + y;   // 指令 3：执行加法
        c[tid] = z;        // 指令 4：存储结果
    }
}
```

**Warp 执行过程**：

```
时钟周期 1：Warp 0 的 32 个线程同时执行 "float x = a[tid]"
           - Thread 0 加载 a[0]
           - Thread 1 加载 a[1]
           - ...
           - Thread 31 加载 a[31]

时钟周期 2：Warp 0 的 32 个线程同时执行 "float y = b[tid]"
           - Thread 0 加载 b[0]
           - Thread 1 加载 b[1]
           - ...
           - Thread 31 加载 b[31]

时钟周期 3：Warp 0 的 32 个线程同时执行 "float z = x + y"
           - Thread 0 计算 a[0] + b[0]
           - Thread 1 计算 a[1] + b[1]
           - ...
           - Thread 31 计算 a[31] + b[31]

时钟周期 4：Warp 0 的 32 个线程同时执行 "c[tid] = z"
           - Thread 0 存储到 c[0]
           - Thread 1 存储到 c[1]
           - ...
           - Thread 31 存储到 c[31]
```

### SIMT 的灵活性和可编程性

SIMT 相比传统 SIMD 的主要优势在于其灵活性：

**1. 任意数量的线程**：
```cpp
// 可以启动任意数量的线程，不受向量宽度限制
kernel<<<(n + 255) / 256, 256>>>(data, n);
```

**2. 自动处理边界情况**：
```cpp
// 不需要手动处理剩余元素
int tid = blockIdx.x * blockDim.x + threadIdx.x;
if (tid < n) {  // 自动处理 n 不是 256 倍数的情况
    data[tid] = data[tid] * 2.0f;
}
```

**3. 支持复杂控制流**：
```cpp
// 可以使用条件分支（虽然有性能代价）
if (data[tid] > threshold) {
    result[tid] = compute_complex(data[tid]);
} else {
    result[tid] = compute_simple(data[tid]);
}
```

**4. 线程间通信**：
```cpp
// Warp 内线程可以直接交换数据
float value = __shfl_xor_sync(0xffffffff, my_value, 1);
```

## 2.2 Warp 执行机制

### Warp 的物理实现：32 个线程同步执行

Warp 的物理实现涉及多个硬件组件的协同工作：

**硬件组件**：

1. **Warp Scheduler**：
   - 选择就绪的 Warp
   - 发射指令到执行单元
   - 管理 Warp 的状态

2. **Instruction Cache**：
   - 缓存 Kernel 的指令
   - 为 Warp 提供快速的指令访问

3. **Dispatch Unit**：
   - 将指令分发到不同的执行单元
   - 管理指令的依赖关系

4. **Execution Units**：
   - CUDA Core（FP32/INT32 运算）
   - Tensor Core（矩阵运算）
   - Special Function Unit（超越函数）
   - Load/Store Unit（内存访问）

**执行流程**：

```
Warp Scheduler
    ↓ (选择 Warp 0)
Instruction Cache
    ↓ (取指令：ADD R1, R2, R3)
Dispatch Unit
    ↓ (分发到 CUDA Core)
CUDA Core Array (32 个)
    ↓ (32 个线程同时执行加法)
Register File
    ↓ (写回结果到各线程的寄存器)
```

### Warp 指令的发射和执行

**指令发射的条件**：

一个 Warp 的指令可以被发射，当且仅当：

1. **所有操作数就绪**：
   - 所有源寄存器的值已经计算完成
   - 没有 RAW（Read After Write）依赖

2. **执行单元可用**：
   - 目标执行单元（如 CUDA Core）没有被占用
   - 或者有足够的流水线槽位

3. **没有结构冲突**：
   - Register File 的读写端口可用
   - 内存访问单元可用（对于 Load/Store 指令）

**指令延迟**：

不同类型的指令有不同的延迟：

- **算术指令**：4-8 个时钟周期
- **内存访问**：200-400 个时钟周期（Global Memory）
- **Shared Memory 访问**：20-30 个时钟周期
- **寄存器访问**：0 个时钟周期（流水线化）

**延迟隐藏**：

GPU 通过大量 Warp 来隐藏指令延迟：

```
时钟周期 1：Warp 0 发射 Load 指令（延迟 200 周期）
时钟周期 2：Warp 1 发射 Add 指令
时钟周期 3：Warp 2 发射 Mul 指令
...
时钟周期 201：Warp 0 的 Load 完成，可以继续执行
```

### Warp 内线程的 SIMT 执行

虽然 Warp 内的线程同步执行相同的指令，但每个线程维护自己的状态：

**线程状态**：

```cpp
// 每个线程有自己的：
- 程序计数器（PC）
- 寄存器集合（R0-R255）
- 谓词寄存器（Predicate Registers）
- 线程 ID（threadIdx）
```

**谓词执行**：

当 Warp 内的线程需要执行不同的代码路径时，使用谓词（Predicate）机制：

```cpp
__global__ void conditional_kernel(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        if (data[tid] > 0.0f) {  // 条件分支
            data[tid] = sqrt(data[tid]);
        } else {
            data[tid] = 0.0f;
        }
    }
}
```

**编译后的 PTX 代码（简化）**：

```ptx
setp.gt.f32 p, data[tid], 0.0    // 设置谓词 p
@p sqrt.f32 result, data[tid]     // 如果 p 为真，执行 sqrt
@!p mov.f32 result, 0.0           // 如果 p 为假，赋值 0
```

**硬件执行**：

```
1. 所有 32 个线程评估条件 "data[tid] > 0.0f"
2. 设置每个线程的谓词寄存器 p
3. 执行 sqrt 指令，但只有 p=true 的线程写回结果
4. 执行 mov 指令，但只有 p=false 的线程写回结果
```

### Independent Thread Scheduling（Volta+）

从 Volta 架构开始，NVIDIA 引入了独立线程调度（Independent Thread Scheduling），增强了 SIMT 的灵活性。

**传统 SIMT（Pre-Volta）**：
- Warp 内的所有线程必须锁步执行
- 遇到分支时，所有线程必须等待最慢的路径完成

**独立线程调度（Volta+）**：
- 每个线程有独立的程序计数器
- 线程可以独立地执行和重新汇聚
- 支持更细粒度的线程级并行

**示例：线程间同步**

```cpp
__global__ void independent_threads() {
    int tid = threadIdx.x;
    int value = tid;
    
    // 在 Volta+ 上，可以安全地使用 Warp 内同步
    if (tid % 2 == 0) {
        value = value * 2;
        __syncwarp();  // 偶数线程同步
    } else {
        value = value + 1;
        __syncwarp();  // 奇数线程同步
    }
    
    // 所有线程重新汇聚
    __syncwarp();
}
```

**注意事项**：

虽然独立线程调度提供了更大的灵活性，但也带来了新的挑战：

1. **隐式同步不再保证**：Pre-Volta 的一些依赖隐式同步的代码可能不再正确
2. **需要显式同步**：使用 `__syncwarp()` 确保 Warp 内同步
3. **性能影响**：过度使用独立调度可能降低性能

## 2.3 Warp Divergence（分化）

Warp Divergence 是 GPU 编程中最重要的性能陷阱之一。理解其成因和影响对于编写高效代码至关重要。

### 什么是 Warp Divergence：条件分支导致的执行路径分离

当 Warp 内的线程执行不同的代码路径时，就会发生 Warp Divergence。

**示例：简单的条件分支**

```cpp
__global__ void divergent_kernel(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        if (tid % 2 == 0) {  // 偶数线程
            data[tid] = data[tid] * 2.0f;
        } else {              // 奇数线程
            data[tid] = data[tid] + 1.0f;
        }
    }
}
```

**Warp 内的执行情况**：

```
Warp 0 包含线程 0-31：
- 线程 0, 2, 4, ..., 30 执行 "data[tid] * 2.0f"
- 线程 1, 3, 5, ..., 31 执行 "data[tid] + 1.0f"
```

### Divergence 的物理行为：串行执行不同路径

当发生 Divergence 时，硬件必须串行执行不同的代码路径：

**执行流程**：

```
1. 评估条件：所有 32 个线程评估 "tid % 2 == 0"
2. 执行路径 1：
   - 激活偶数线程（16 个）
   - 禁用奇数线程（16 个）
   - 执行 "data[tid] * 2.0f"
3. 执行路径 2：
   - 禁用偶数线程（16 个）
   - 激活奇数线程（16 个）
   - 执行 "data[tid] + 1.0f"
4. 重新汇聚：所有线程继续执行后续代码
```

**时间开销**：

```
无 Divergence：1 个时钟周期执行 32 个线程
有 Divergence：2 个时钟周期执行 32 个线程（每个路径 1 个周期）
```

### Divergence 的性能影响：有效吞吐量降低

Warp Divergence 的主要性能影响是降低了有效吞吐量：

**吞吐量计算**：

```
有效吞吐量 = (活跃线程数 / Warp 大小) × 理论吞吐量
```

**示例分析**：

```cpp
// 情况 1：无 Divergence
__global__ void no_divergence(float* data) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    data[tid] = data[tid] * 2.0f;  // 所有线程执行相同操作
}
// 有效吞吐量 = 100%

// 情况 2：50% Divergence
__global__ void half_divergence(float* data) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid % 2 == 0) {
        data[tid] = data[tid] * 2.0f;
    } else {
        data[tid] = data[tid] + 1.0f;
    }
}
// 有效吞吐量 = 50%（两个路径各占 50%）

// 情况 3：严重 Divergence
__global__ void severe_divergence(float* data) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid % 32 == 0) {  // 只有一个线程执行
        data[tid] = expensive_computation(data[tid]);
    }
}
// 有效吞吐量 = 3.125%（1/32）
```

### 如何避免或减少 Warp Divergence

**策略 1：重组数据布局**

将数据重新组织，使得同一 Warp 的线程执行相同的代码路径：

```cpp
// 坏的模式：交错数据
__global__ void bad_pattern(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (data[tid] > 0.0f) {  // 随机分布，导致 Divergence
        data[tid] = sqrt(data[tid]);
    }
}

// 好的模式：排序数据
// 预处理：将正数和负数分开存储
__global__ void good_pattern(float* positive_data, int n_positive) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_positive) {
        positive_data[tid] = sqrt(positive_data[tid]);  // 无 Divergence
    }
}
```

**策略 2：使用 Warp 级别的函数**

使用 Warp Vote 函数来优化条件执行：

```cpp
// 使用 __ballot_sync 检查 Warp 内的条件
__global__ void optimized_kernel(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        int condition = (data[tid] > 0.0f);
        unsigned mask = __ballot_sync(0xffffffff, condition);
        
        if (mask == 0xffffffff) {
            // 所有线程都满足条件，无 Divergence
            data[tid] = sqrt(data[tid]);
        } else if (mask == 0) {
            // 所有线程都不满足条件，无 Divergence
            data[tid] = 0.0f;
        } else {
            // 有 Divergence，正常处理
            if (condition) {
                data[tid] = sqrt(data[tid]);
            } else {
                data[tid] = 0.0f;
            }
        }
    }
}
```

**策略 3：调整 Block 大小**

确保 Block 大小是 Warp 大小的倍数，避免部分 Warp：

```cpp
// 好的 Block 大小
dim3 block(256);  // 256 = 8 * 32，完整的 8 个 Warp

// 避免的 Block 大小
dim3 block(100);  // 100 = 3 * 32 + 4，最后一个 Warp 只有 4 个活跃线程
```

**策略 4：使用谓词而非分支**

对于简单的条件，使用谓词选择而非分支：

```cpp
// 使用分支（可能导致 Divergence）
if (condition) {
    result = a;
} else {
    result = b;
}

// 使用谓词选择（无 Divergence）
result = condition ? a : b;  // 编译器可能优化为谓词指令
```

## 2.4 Warp 级别的原语

CUDA 提供了一组 Warp 级别的原语，允许 Warp 内的线程高效地通信和协作。

### `__syncwarp()`：Warp 内同步

`__syncwarp()` 确保 Warp 内的所有线程到达同一执行点：

```cpp
__global__ void warp_sync_example() {
    int tid = threadIdx.x;
    int value = tid;
    
    // 修改 value
    value = value * 2;
    
    // 同步 Warp，确保所有线程完成修改
    __syncwarp();
    
    // 现在可以安全地使用其他线程的结果
    int neighbor = __shfl_sync(0xffffffff, value, (tid + 1) % 32);
}
```

**注意**：
- `__syncwarp()` 只同步当前 Warp，不跨 Warp
- 在 Volta+ 架构上，由于独立线程调度，显式同步变得更加重要

### Warp Shuffle 指令：Warp 内数据交换

Warp Shuffle 允许线程直接从其他线程的寄存器读取数据，无需通过 Shared Memory：

**`__shfl_sync()`**：从指定线程读取

```cpp
int value = __shfl_sync(0xffffffff, my_value, src_lane);
// 从 lane src_lane 读取 my_value
```

**`__shfl_up_sync()`**：从较低 lane 读取

```cpp
int value = __shfl_up_sync(0xffffffff, my_value, delta);
// 从 lane (tid - delta) 读取
```

**`__shfl_down_sync()`**：从较高 lane 读取

```cpp
int value = __shfl_down_sync(0xffffffff, my_value, delta);
// 从 lane (tid + delta) 读取
```

**`__shfl_xor_sync()`**：XOR 模式交换

```cpp
int value = __shfl_xor_sync(0xffffffff, my_value, mask);
// 从 lane (tid ^ mask) 读取
```

**示例：Warp 内求和**

```cpp
__device__ int warp_reduce_sum(int value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;  // lane 0 包含总和
}
```

### Warp Vote 函数

Warp Vote 函数允许线程查询 Warp 内其他线程的条件：

**`__all_sync()`**：所有线程都满足条件？

```cpp
int all_positive = __all_sync(0xffffffff, value > 0);
```

**`__any_sync()`**：至少一个线程满足条件？

```cpp
int any_negative = __any_sync(0xffffffff, value < 0);
```

**`__ballot_sync()`**：返回条件的位掩码

```cpp
unsigned mask = __ballot_sync(0xffffffff, value > threshold);
// mask 的第 i 位表示线程 i 是否满足条件
```

**示例：优化条件执行**

```cpp
__global__ void optimized_conditional(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        int needs_processing = (data[tid] > 0.0f);
        unsigned mask = __ballot_sync(0xffffffff, needs_processing);
        
        if (mask == 0xffffffff) {
            // 所有线程都需要处理，无 Divergence
            data[tid] = expensive_function(data[tid]);
        } else if (mask != 0) {
            // 部分线程需要处理
            if (needs_processing) {
                data[tid] = expensive_function(data[tid]);
            }
        }
        // mask == 0：所有线程都不需要处理，跳过
    }
}
```

### Warp Match 和 Reduce 函数

**`__match_any_sync()`**：查找具有相同值的线程

```cpp
unsigned mask = __match_any_sync(0xffffffff, my_value);
// 返回所有具有相同 my_value 的线程的掩码
```

**`__match_all_sync()`**：检查所有线程是否具有相同值

```cpp
int pred;
unsigned mask = __match_all_sync(0xffffffff, my_value, &pred);
// pred: 所有线程的值是否相同
// mask: 如果相同，返回 0xffffffff
```

## 本节小结

本节深入探讨了 SIMT 执行模型，包括：

- **SIMT vs SIMD**：SIMT 提供了更灵活的编程模型
- **Warp 执行机制**：32 个线程同步执行相同指令
- **Warp Divergence**：条件分支导致的性能下降及其优化策略
- **Warp 级原语**：高效的 Warp 内通信和协作机制

理解 SIMT 模型是编写高效 GPU 代码的关键。下一节我们将探讨 Warp 调度和硬件多线程机制。

