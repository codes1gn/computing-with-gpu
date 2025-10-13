# 4. 缓存行为与优化

GPU 的缓存系统（L1 和 L2 Cache）对性能有重要影响。虽然缓存是硬件自动管理的，但理解其行为并优化访问模式可以显著提升性能。

## 4.1 L1 Cache 的工作原理

### L1 Cache 的基本特性

**Hopper H100 的 L1 Cache**：
- **容量**：与 Shared Memory 共享，最大 256 KB/SM
- **缓存行大小**：128 字节
- **关联度**：多路组相联（Set-Associative）
- **替换策略**：LRU（Least Recently Used）或类似策略
- **访问延迟**：30-40 个时钟周期

**缓存行的组织**：

```
每个缓存行：128 字节 = 32 个 float 或 16 个 double

地址映射：
- 地址的低 7 位（0-6）：缓存行内偏移
- 地址的中间位：Set Index
- 地址的高位：Tag
```

### L1 Cache 的命中和未命中

**Cache Hit**：

```cpp
__global__ void cache_hit_example(float* data) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 第一次访问：Cache Miss，从 Global Memory 加载
    float a = data[tid];
    
    // 第二次访问相同地址：Cache Hit
    float b = data[tid];  // 从 L1 Cache 读取，快！
    
    // 访问附近地址：可能 Cache Hit（在同一缓存行）
    float c = data[tid + 1];  // 如果在同一缓存行，Cache Hit
}
```

**空间局部性**：

```cpp
__global__ void spatial_locality(float* data) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 连续访问，利用空间局部性
    float sum = 0.0f;
    for (int i = 0; i < 32; i++) {
        sum += data[tid * 32 + i];  // 同一缓存行内的访问
    }
}
```

**时间局部性**：

```cpp
__global__ void temporal_locality(float* data, int iterations) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 重复访问相同数据，利用时间局部性
    float value = data[tid];  // 第一次：Cache Miss
    
    for (int i = 0; i < iterations; i++) {
        value = value * value + 1.0f;  // 使用寄存器中的值
    }
    
    data[tid] = value;
}
```

### L1 Cache 的配置

**Shared Memory 与 L1 Cache 的权衡**：

```cpp
// 设置 Shared Memory 和 L1 Cache 的比例
cudaFuncSetAttribute(
    my_kernel,
    cudaFuncAttributePreferredSharedMemoryCarveout,
    cudaSharedmemCarveoutMaxL1  // 最大化 L1 Cache
);

// 或者
cudaFuncSetAttribute(
    my_kernel,
    cudaFuncAttributePreferredSharedMemoryCarveout,
    cudaSharedmemCarveoutMaxShared  // 最大化 Shared Memory
);

// 或者自定义比例（0-100）
cudaFuncSetAttribute(
    my_kernel,
    cudaFuncAttributePreferredSharedMemoryCarveout,
    50  // 50% Shared Memory, 50% L1 Cache
);
```

**选择策略**：

```
- Kernel 大量使用 Shared Memory：增加 Shared Memory 比例
- Kernel 大量访问 Global Memory 且有局部性：增加 L1 Cache 比例
- 默认配置（50/50）通常是合理的起点
```

### 控制 L1 Cache 行为

**使用 `__ldg()` 内建函数**：

```cpp
__global__ void ldg_example(const float* __restrict__ data, float* output) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // __ldg() 通过只读数据缓存（Read-Only Data Cache）加载
    // 绕过 L1 Cache，直接使用纹理缓存
    float value = __ldg(&data[tid]);
    
    output[tid] = value * 2.0f;
}
```

**`__ldg()` 的优势**：

```
1. 不占用 L1 Cache 空间
2. 使用专用的只读缓存（Texture Cache）
3. 适合只读数据的流式访问
4. 减少 L1 Cache 的污染
```

**编译选项控制**：

```bash
# 禁用 L1 Cache for Global Memory
nvcc -Xptxas -dlcm=cg kernel.cu  # cg = cache global (仅 L2)

# 启用 L1 Cache for Global Memory
nvcc -Xptxas -dlcm=ca kernel.cu  # ca = cache all (L1 + L2)
```

## 4.2 L2 Cache 的工作原理

### L2 Cache 的基本特性

**Hopper H100 的 L2 Cache**：
- **容量**：50 MB（全局共享）
- **缓存行大小**：128 字节
- **分区结构**：多个分区，并行访问
- **访问延迟**：200-300 个时钟周期
- **带宽**：约 5 TB/s

**L2 Cache 的分区**：

```
L2 Cache 被分为多个分区（Partition），每个分区负责一部分地址空间
地址通过哈希函数映射到不同的分区
这种设计提高了并发访问的带宽

示例：
- 地址 0x0000 → Partition 0
- 地址 0x0080 → Partition 1
- 地址 0x0100 → Partition 2
- ...
```

### L2 Cache 的持久化策略

**设置 L2 持久化窗口**：

```cpp
// 1. 查询设备的 L2 Cache 大小
int device;
cudaGetDevice(&device);

cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, device);
size_t l2_cache_size = prop.l2CacheSize;

// 2. 设置持久化窗口大小（例如 16 MB）
size_t persist_size = 16 * 1024 * 1024;
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_size);

// 3. 为特定数据设置持久化策略
cudaStreamAttrValue stream_attr;
stream_attr.accessPolicyWindow.base_ptr = d_persistent_data;
stream_attr.accessPolicyWindow.num_bytes = data_size;
stream_attr.accessPolicyWindow.hitRatio = 1.0f;  // 目标命中率
stream_attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
stream_attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;

cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_attr);
```

**使用场景**：

```cpp
__global__ void persistent_l2_kernel(
    float* persistent_data,  // 小数据集，频繁重用
    float* streaming_data,   // 大数据集，只访问一次
    int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // persistent_data 保留在 L2 Cache 中
    float coeff = persistent_data[tid % 1000];
    
    // streaming_data 不占用 L2 Cache
    float value = streaming_data[tid];
    
    streaming_data[tid] = value * coeff;
}
```

### L2 Cache 的访问模式

**良好的 L2 Cache 利用**：

```cpp
__global__ void good_l2_usage(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 多次访问相同的数据区域
    for (int iter = 0; iter < 10; iter++) {
        float value = data[tid];
        value = value * value + 1.0f;
        data[tid] = value;
        __syncthreads();
    }
    // 第一次迭代：L2 Cache Miss
    // 后续迭代：L2 Cache Hit
}
```

**差的 L2 Cache 利用**：

```cpp
__global__ void poor_l2_usage(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 访问大范围的数据，超过 L2 Cache 容量
    for (int i = 0; i < n; i += blockDim.x * gridDim.x) {
        data[tid + i] = data[tid + i] * 2.0f;
    }
    // 如果 n 很大，每次访问都是 Cache Miss
}
```

## 4.3 缓存优化技术

### 优化 1：数据重用

**Tiling 技术**：

```cpp
#define TILE_SIZE 32

__global__ void matrix_multiply_tiled(
    float* C, const float* A, const float* B, int N
) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    
    float sum = 0.0f;
    
    // 分块计算，提高数据重用
    for (int t = 0; t < N / TILE_SIZE; t++) {
        // 加载 Tile 到 Shared Memory
        As[threadIdx.y][threadIdx.x] = A[row * N + t * TILE_SIZE + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * N + col];
        __syncthreads();
        
        // 计算部分结果
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }
    
    C[row * N + col] = sum;
}
```

**数据重用的好处**：

```
- 减少 Global Memory 访问
- 提高 L1/L2 Cache 命中率
- 利用 Shared Memory 的高带宽
```

### 优化 2：预取（Prefetching）

**软件预取**：

```cpp
__global__ void prefetch_kernel(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 预取下一次迭代的数据
    float current = data[tid];
    
    for (int i = 1; i < n / (blockDim.x * gridDim.x); i++) {
        int next_idx = tid + i * blockDim.x * gridDim.x;
        
        // 预取下一个数据
        float next = data[next_idx];
        
        // 处理当前数据
        current = current * current + 1.0f;
        data[tid + (i-1) * blockDim.x * gridDim.x] = current;
        
        // 移动到下一个
        current = next;
    }
}
```

### 优化 3：避免缓存污染

**使用 `__ldg()` 避免 L1 污染**：

```cpp
__global__ void avoid_l1_pollution(
    const float* __restrict__ large_data,  // 大数据集
    float* output,
    int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 使用 __ldg() 避免污染 L1 Cache
    float value = __ldg(&large_data[tid]);
    
    output[tid] = value * 2.0f;
}
```

**分离热数据和冷数据**：

```cpp
__global__ void separate_hot_cold_data(
    float* hot_data,   // 频繁访问的小数据集
    float* cold_data,  // 偶尔访问的大数据集
    int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 热数据：利用缓存
    float coeff = hot_data[tid % 1024];
    
    // 冷数据：使用 __ldg() 或流式访问
    float value = __ldg(&cold_data[tid]);
    
    cold_data[tid] = value * coeff;
}
```

### 优化 4：对齐和合并访问

**确保缓存行对齐**：

```cpp
// 分配对齐的内存
float* d_data;
size_t pitch;
cudaMallocPitch(&d_data, &pitch, width * sizeof(float), height);

// 使用 pitch 访问
__global__ void aligned_access_kernel(float* data, size_t pitch, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < height && col < width) {
        // 使用 pitch 确保对齐
        float* row_ptr = (float*)((char*)data + row * pitch);
        float value = row_ptr[col];
    }
}
```

## 4.4 缓存性能分析

### 使用 Nsight Compute 分析缓存

**L1 Cache 指标**：

```bash
ncu --metrics \
    l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
    l1tex__t_set_accesses_pipe_lsu_mem_global_op_ld.sum,\
    l1tex__t_set_accesses_hit_rate \
    ./my_program

# 输出示例：
# l1tex__t_set_accesses_hit_rate  75.0 %
# 
# 75% 的 L1 Cache 命中率
```

**L2 Cache 指标**：

```bash
ncu --metrics \
    lts__t_sectors_op_read.sum,\
    lts__t_sectors_op_write.sum,\
    lts__t_sector_hit_rate \
    ./my_program

# 输出示例：
# lts__t_sector_hit_rate  60.0 %
# 
# 60% 的 L2 Cache 命中率
```

### 缓存命中率的解释

**L1 Cache 命中率**：

```
> 80%：优秀，良好的空间/时间局部性
60-80%：良好，有改进空间
40-60%：一般，需要优化访问模式
< 40%：差，严重的缓存问题
```

**L2 Cache 命中率**：

```
> 70%：优秀
50-70%：良好
30-50%：一般
< 30%：差
```

### 优化流程

**缓存优化的步骤**：

```
1. 使用 Nsight Compute 测量缓存命中率
2. 识别缓存未命中的原因：
   - 访问模式不佳（随机访问）
   - 数据集太大（超过缓存容量）
   - 缓存污染（热数据被冷数据驱逐）
3. 应用优化技术：
   - Tiling 提高数据重用
   - 使用 __ldg() 避免 L1 污染
   - L2 持久化策略
   - 数据布局优化
4. 重新测试和分析
5. 迭代优化
```

## 4.5 实战案例：优化卷积操作

**朴素实现**：

```cpp
__global__ void conv2d_naive(
    float* output, const float* input, const float* kernel,
    int width, int height, int kernel_size
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row < height && col < width) {
        float sum = 0.0f;
        int k_half = kernel_size / 2;
        
        for (int ky = -k_half; ky <= k_half; ky++) {
            for (int kx = -k_half; kx <= k_half; kx++) {
                int y = row + ky;
                int x = col + kx;
                if (y >= 0 && y < height && x >= 0 && x < width) {
                    sum += input[y * width + x] * 
                           kernel[(ky + k_half) * kernel_size + (kx + k_half)];
                }
            }
        }
        
        output[row * width + col] = sum;
    }
}
// 问题：重复访问 input，L1 Cache 命中率低
```

**优化实现（使用 Shared Memory）**：

```cpp
#define TILE_SIZE 32
#define KERNEL_SIZE 5

__global__ void conv2d_optimized(
    float* output, const float* input, const float* kernel,
    int width, int height
) {
    __shared__ float tile[TILE_SIZE + KERNEL_SIZE - 1][TILE_SIZE + KERNEL_SIZE - 1];
    __shared__ float kernel_shared[KERNEL_SIZE][KERNEL_SIZE];
    
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    
    // 加载 kernel 到 Shared Memory
    if (threadIdx.x < KERNEL_SIZE && threadIdx.y < KERNEL_SIZE) {
        kernel_shared[threadIdx.y][threadIdx.x] = 
            kernel[threadIdx.y * KERNEL_SIZE + threadIdx.x];
    }
    
    // 加载 input tile 到 Shared Memory（包括 halo）
    for (int dy = 0; dy < TILE_SIZE + KERNEL_SIZE - 1; dy += blockDim.y) {
        for (int dx = 0; dx < TILE_SIZE + KERNEL_SIZE - 1; dx += blockDim.x) {
            int ty = threadIdx.y + dy;
            int tx = threadIdx.x + dx;
            int y = row + dy - KERNEL_SIZE / 2;
            int x = col + dx - KERNEL_SIZE / 2;
            
            if (ty < TILE_SIZE + KERNEL_SIZE - 1 && 
                tx < TILE_SIZE + KERNEL_SIZE - 1) {
                if (y >= 0 && y < height && x >= 0 && x < width) {
                    tile[ty][tx] = input[y * width + x];
                } else {
                    tile[ty][tx] = 0.0f;
                }
            }
        }
    }
    __syncthreads();
    
    // 计算卷积
    if (row < height && col < width) {
        float sum = 0.0f;
        for (int ky = 0; ky < KERNEL_SIZE; ky++) {
            for (int kx = 0; kx < KERNEL_SIZE; kx++) {
                sum += tile[threadIdx.y + ky][threadIdx.x + kx] * 
                       kernel_shared[ky][kx];
            }
        }
        output[row * width + col] = sum;
    }
}
// 优势：数据重用，减少 Global Memory 访问
```

## 本节小结

本节探讨了 GPU 缓存系统的行为和优化技术：

- **L1 Cache**：快速，SM 内共享，可配置大小
- **L2 Cache**：全局共享，支持持久化策略
- **优化技术**：Tiling、预取、避免污染、对齐访问
- **分析工具**：Nsight Compute 的缓存命中率指标

理解和优化缓存行为是提高 GPU 性能的重要手段。下一节我们将探讨不同内存空间的使用场景。

