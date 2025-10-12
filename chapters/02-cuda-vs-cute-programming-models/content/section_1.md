# 1. CUDA 编程模型回顾

在深入对比 CUDA 和 CuTe 之前，我们需要系统化地回顾 CUDA 的核心编程模型。即使你已经有 CUDA 编程经验，这一节也将帮助你建立清晰的概念框架，为后续的对比分析打下基础。

CUDA 是一种**命令式 (Imperative)** 编程模型，程序员需要显式地控制线程的行为、内存的访问和同步的时机。这种方式给予程序员完全的控制权，但也带来了大量的机械性工作和容易出错的细节。

## 1.1 线程层次结构

CUDA 通过三层抽象来组织并行计算：**Grid（网格）→ Block（线程块）→ Thread（线程）**。这种层次化设计既反映了 GPU 的物理结构，也为程序员提供了灵活的并行组织方式。

### 三层抽象的物理映射

- **Thread（线程）**：最小的执行单元，映射到 GPU 的 **CUDA Core**。每个线程执行相同的 kernel 代码，但处理不同的数据。
- **Block（线程块）**：一组线程的集合，映射到 **SM (Streaming Multiprocessor)**。同一个 Block 内的线程可以通过 Shared Memory 共享数据，并使用 `__syncthreads()` 进行同步。
- **Grid（网格）**：所有 Block 的集合，覆盖整个 GPU。Grid 中的 Block 可以在不同的 SM 上并行执行，但 Block 之间无法直接通信（除非通过 Global Memory）。

### 内置变量与索引计算

CUDA 提供了一组内置变量来帮助线程识别自己的位置：

- `gridDim`：Grid 的维度（Block 的数量）
- `blockIdx`：当前 Block 在 Grid 中的索引
- `blockDim`：Block 的维度（Thread 的数量）
- `threadIdx`：当前 Thread 在 Block 中的索引

这些变量都是 `dim3` 类型，支持 1D、2D 和 3D 的索引。最常见的模式是计算线程的**全局索引 (Global Index)**：

```cpp
// 1D 索引计算
int tid = blockIdx.x * blockDim.x + threadIdx.x;

// 2D 索引计算
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;

// 3D 索引计算
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;
int z = blockIdx.z * blockDim.z + threadIdx.z;
```

### 典型示例：向量加法

下面是一个经典的 CUDA 向量加法 kernel，展示了线程索引计算的典型模式：

```cpp
__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    // 计算全局线程索引
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 边界检查（防止越界访问）
    if (tid < n) {
        c[tid] = a[tid] + b[tid];
    }
}

// Host 端调用
int n = 1024 * 1024;
int threads_per_block = 256;
int num_blocks = (n + threads_per_block - 1) / threads_per_block;
vector_add<<<num_blocks, threads_per_block>>>(d_a, d_b, d_c, n);
```

**关键观察**：
- 程序员需要手动计算 `tid`，这是一个机械性但容易出错的步骤（例如忘记边界检查）。
- Block 数量的计算 `(n + threads_per_block - 1) / threads_per_block` 是一个常见的向上取整技巧，但也容易写错。
- 每个线程都需要显式地检查边界 `if (tid < n)`，否则可能访问越界内存。

## 1.2 内存层次结构

GPU 的内存系统是多层次的，不同层次的内存在容量、延迟和带宽上有数量级的差异。理解这些差异是优化 CUDA 程序的关键。

### 内存层次与性能特征

| 内存类型 | 作用域 | 生命周期 | 延迟 | 带宽 | 容量 |
|---------|--------|---------|------|------|------|
| **Register** | 单个线程 | 线程生命周期 | ~1 cycle | 最高 | ~256 KB/SM |
| **Shared Memory** | Block 内所有线程 | Block 生命周期 | ~20-30 cycles | 高 | ~100 KB/SM |
| **Global Memory** | 所有线程 | 程序生命周期 | ~200-400 cycles | 中 | ~40-80 GB |
| **Constant Memory** | 所有线程（只读） | 程序生命周期 | ~1 cycle (cached) | 高 | ~64 KB |
| **Texture Memory** | 所有线程（只读） | 程序生命周期 | ~20-30 cycles | 高 | 与 Global 共享 |

**性能差异**：Register > Shared Memory > Global Memory，延迟和带宽可以相差 **100-400 倍**。

### 空间修饰符与数据传输

CUDA 使用空间修饰符来声明变量的内存位置：

```cpp
__global__ void kernel() {
    // Register：自动变量，每个线程独立
    int local_var = 0;
    
    // Shared Memory：Block 内共享
    __shared__ float shared_data[256];
    
    // Global Memory：需要通过指针访问
    // (通常作为 kernel 参数传入)
}

// Device 端全局变量（Global Memory）
__device__ float global_var;

// Constant Memory
__constant__ float const_data[1024];
```

Host 和 Device 之间的数据传输需要显式管理：

```cpp
// 分配 Device 内存
float* d_data;
cudaMalloc(&d_data, n * sizeof(float));

// Host → Device
cudaMemcpy(d_data, h_data, n * sizeof(float), cudaMemcpyHostToDevice);

// Device → Host
cudaMemcpy(h_data, d_data, n * sizeof(float), cudaMemcpyDeviceToHost);

// 释放 Device 内存
cudaFree(d_data);
```

### 内存访问模式优化

**Coalescing（合并访问）**：当 Warp 内的线程访问连续的内存地址时，硬件可以将多个访问合并为一次内存事务，大幅提升带宽利用率。

```cpp
// 好的访问模式：连续访问（Coalesced）
__global__ void coalesced_access(float* data) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float value = data[tid];  // 线程 0 访问 data[0]，线程 1 访问 data[1]，...
}

// 坏的访问模式：跨步访问（Strided）
__global__ void strided_access(float* data, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float value = data[tid * stride];  // 线程间访问地址不连续
}
```

**Bank Conflict（Shared Memory）**：Shared Memory 被划分为 32 个 Bank，如果 Warp 内的多个线程访问同一个 Bank 的不同地址，会发生 Bank Conflict，导致访问串行化。

```cpp
__shared__ float shared[256];

// 无 Bank Conflict：每个线程访问不同的 Bank
int tid = threadIdx.x;
float value = shared[tid];  // 线程 0 → Bank 0，线程 1 → Bank 1，...

// 有 Bank Conflict：多个线程访问同一个 Bank
float value = shared[tid * 2];  // 线程 0 和线程 16 都访问 Bank 0
```

**关键点**：程序员需要手动设计访问模式以避免性能陷阱，这需要深入理解硬件细节。

## 1.3 同步机制

CUDA 提供了多层次的同步机制，对应不同的线程组织层次。

### Block 内同步：`__syncthreads()`

`__syncthreads()` 是一个 **Barrier（栅栏）**，确保 Block 内的所有线程都到达这个点后才继续执行。这是实现 Block 内协作的关键机制。

```cpp
__global__ void shared_memory_example(float* data) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    
    // 阶段 1：从 Global Memory 加载到 Shared Memory
    shared[tid] = data[blockIdx.x * blockDim.x + tid];
    
    // 同步：确保所有线程都完成加载
    __syncthreads();
    
    // 阶段 2：使用 Shared Memory 中的数据
    float value = shared[(tid + 1) % blockDim.x];
    data[blockIdx.x * blockDim.x + tid] = value;
}
```

**注意事项**：
- `__syncthreads()` 必须在所有线程都能到达的路径上，否则会导致死锁。
- 不能在条件分支中使用（除非所有线程都走相同的分支）。

### Warp 级同步：`__syncwarp()`

从 Volta 架构开始，CUDA 引入了 `__syncwarp()` 用于 Warp 内的同步。这在使用 Warp-level 原语（如 `__shfl_*`）时很有用。

```cpp
__global__ void warp_sync_example(float* data) {
    int tid = threadIdx.x;
    float value = data[tid];
    
    // Warp 内同步
    __syncwarp();
    
    // Warp shuffle：从相邻线程获取数据
    float neighbor = __shfl_down_sync(0xffffffff, value, 1);
}
```

### Grid 级同步

CUDA 没有提供直接的 Grid 级同步原语（除了 Cooperative Groups 的特殊情况）。通常通过以下方式实现：

- **Kernel 边界**：每个 Kernel 结束时隐式同步所有线程。
- `cudaDeviceSynchronize()`：Host 端等待所有 Device 操作完成。
- **多 Kernel 分解**：将需要全局同步的算法分解为多个 Kernel。

```cpp
// 方式 1：Kernel 边界同步
kernel_phase1<<<grid, block>>>(data);
kernel_phase2<<<grid, block>>>(data);  // 隐式等待 phase1 完成

// 方式 2：Host 端显式同步
kernel_phase1<<<grid, block>>>(data);
cudaDeviceSynchronize();  // 等待 phase1 完成
kernel_phase2<<<grid, block>>>(data);
```

## 1.4 CUDA 的命令式特性

CUDA 的命令式特性体现在程序员需要显式地控制所有细节。

### 显式的控制流

程序员需要手写循环、分支和边界检查：

```cpp
__global__ void matrix_multiply(const float* A, const float* B, float* C,
                                int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 边界检查
    if (row < M && col < N) {
        float sum = 0.0f;
        
        // 显式的循环
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        
        C[row * N + col] = sum;
    }
}
```

### 手动的索引计算

多维数组的索引需要手动展开为一维偏移：

```cpp
// 2D 数组：row-major 布局
int offset = row * width + col;

// 3D 数组：depth-major 布局
int offset = (depth * height + row) * width + col;

// 转置访问：需要交换 row 和 col
int offset_transpose = col * height + row;
```

这些计算虽然简单，但在复杂的算法中容易出错（例如混淆 `width` 和 `height`）。

### 程序员的责任

在 CUDA 中，程序员需要负责：

1. **正确性**：索引计算、边界检查、同步位置
2. **性能**：内存访问模式、Shared Memory 使用、Bank Conflict 避免
3. **可移植性**：不同 GPU 架构的适配（如 Warp 大小、Shared Memory 容量）

### 优势与劣势

**优势**：
- **完全控制权**：可以实现任意算法，精细调优每个细节
- **透明性**：代码直接反映硬件行为，易于理解性能瓶颈
- **灵活性**：适用于不规则算法（如图算法、稀疏计算）

**劣势**：
- **机械性工作多**：大量重复的索引计算和边界检查
- **容易出错**：Off-by-one 错误、边界溢出、死锁
- **维护成本高**：修改算法（如改变 Tile 大小）需要大量代码调整
- **优化门槛高**：需要深入理解硬件细节（如 Bank Conflict、Coalescing）

---

## 小结

CUDA 的命令式编程模型为程序员提供了对 GPU 的完全控制权，但也带来了大量的机械性工作和容易出错的细节。理解 CUDA 的核心抽象（Grid/Block/Thread、内存层次、同步机制）是掌握 GPU 编程的基础。

在下一节中，我们将看到 CuTe 如何通过声明式范式和编译时计算，在保持性能的同时大幅简化代码。

