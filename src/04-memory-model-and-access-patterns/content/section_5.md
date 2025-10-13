# 5. 不同内存空间的使用场景

CUDA 提供了多种内存空间，每种都有其独特的特性和最佳使用场景。正确选择内存空间是优化 GPU 程序的关键。

## 5.1 Global Memory（全局内存）

### 特性

- **容量**：最大（Hopper H100: 80 GB）
- **延迟**：最高（400-800 周期）
- **带宽**：3 TB/s（理论峰值）
- **作用域**：所有线程可访问
- **生命周期**：应用程序控制

### 使用场景

**1. 大规模数据存储**：

```cpp
// 主机代码
float* d_data;
size_t size = 1024 * 1024 * 1024;  // 1 GB
cudaMalloc(&d_data, size * sizeof(float));

__global__ void process_large_data(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        data[tid] = data[tid] * 2.0f;
    }
}
```

**2. Kernel 间数据传递**：

```cpp
__global__ void kernel1(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        data[tid] = tid * 1.0f;
    }
}

__global__ void kernel2(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        data[tid] = data[tid] * data[tid];
    }
}

// 主机代码
kernel1<<<grid, block>>>(d_data, n);
kernel2<<<grid, block>>>(d_data, n);  // 使用 kernel1 的输出
```

**3. 输入输出数据**：

```cpp
// 主机到设备
cudaMemcpy(d_input, h_input, size, cudaMemcpyHostToDevice);

// Kernel 处理
my_kernel<<<grid, block>>>(d_output, d_input, n);

// 设备到主机
cudaMemcpy(h_output, d_output, size, cudaMemcpyDeviceToHost);
```

### 优化技巧

**使用 Unified Memory**：

```cpp
float* data;
cudaMallocManaged(&data, size * sizeof(float));

// 主机和设备都可以直接访问
for (int i = 0; i < n; i++) {
    data[i] = i;
}

my_kernel<<<grid, block>>>(data, n);
cudaDeviceSynchronize();

// 主机读取结果
float result = data[0];
```

## 5.2 Shared Memory（共享内存）

### 特性

- **容量**：228 KB/SM（Hopper H100）
- **延迟**：低（20-30 周期）
- **带宽**：极高（~15 TB/s）
- **作用域**：Block 内共享
- **生命周期**：Kernel 执行期间

### 使用场景

**1. Block 内数据共享**：

```cpp
__global__ void block_reduction(float* output, float* input, int n) {
    __shared__ float shared[256];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 加载到 Shared Memory
    shared[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();
    
    // Reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}
```

**2. 数据重用（Tiling）**：

```cpp
#define TILE_SIZE 32

__global__ void matrix_multiply(float* C, float* A, float* B, int N) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    
    float sum = 0.0f;
    
    for (int t = 0; t < N / TILE_SIZE; t++) {
        As[threadIdx.y][threadIdx.x] = A[row * N + t * TILE_SIZE + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * N + col];
        __syncthreads();
        
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }
    
    C[row * N + col] = sum;
}
```

**3. 线程间通信**：

```cpp
__global__ void prefix_sum(float* output, float* input, int n) {
    __shared__ float temp[256];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    temp[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();
    
    // Parallel prefix sum (Blelloch scan)
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        int index = (tid + 1) * stride * 2 - 1;
        if (index < blockDim.x) {
            temp[index] += temp[index - stride];
        }
        __syncthreads();
    }
    
    if (gid < n) {
        output[gid] = temp[tid];
    }
}
```

## 5.3 Constant Memory（常量内存）

### 特性

- **容量**：64 KB
- **延迟**：低（如果缓存命中）
- **带宽**：高（广播机制）
- **作用域**：所有线程只读
- **生命周期**：应用程序控制

### 使用场景

**1. 只读参数**：

```cpp
__constant__ float const_params[1024];

// 主机代码
float h_params[1024];
// 初始化 h_params...
cudaMemcpyToSymbol(const_params, h_params, sizeof(h_params));

__global__ void use_constant_memory(float* output, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        // 所有线程读取相同的常量，广播机制高效
        float coeff = const_params[tid % 1024];
        output[tid] = output[tid] * coeff;
    }
}
```

**2. 查找表**：

```cpp
__constant__ float lookup_table[256];

__global__ void apply_lookup(float* output, unsigned char* input, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        unsigned char index = input[tid];
        output[tid] = lookup_table[index];
    }
}
```

**3. 卷积核**：

```cpp
__constant__ float conv_kernel[25];  // 5x5 卷积核

__global__ void convolution(float* output, float* input, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row < height && col < width) {
        float sum = 0.0f;
        for (int ky = -2; ky <= 2; ky++) {
            for (int kx = -2; kx <= 2; kx++) {
                int y = row + ky;
                int x = col + kx;
                if (y >= 0 && y < height && x >= 0 && x < width) {
                    sum += input[y * width + x] * 
                           conv_kernel[(ky + 2) * 5 + (kx + 2)];
                }
            }
        }
        output[row * width + col] = sum;
    }
}
```

### 注意事项

```
- 容量限制：只有 64 KB
- 只读：不能在 Kernel 中修改
- 广播优化：Warp 内所有线程访问相同地址时最高效
- 缓存：通过专用的 Constant Cache 访问
```

## 5.4 Texture Memory（纹理内存）

### 特性

- **容量**：与 Global Memory 共享
- **延迟**：低（如果缓存命中）
- **带宽**：高
- **特殊功能**：硬件插值、边界处理
- **作用域**：所有线程只读

### 使用场景

**1. 图像处理**：

```cpp
// 定义纹理对象
texture<float, 2, cudaReadModeElementType> tex;

__global__ void image_filter(float* output, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row < height && col < width) {
        // 使用纹理内存，支持硬件插值
        float value = tex2D(tex, col + 0.5f, row + 0.5f);
        output[row * width + col] = value;
    }
}
```

**2. 空间局部性访问**：

```cpp
// CUDA 11+ 使用纹理对象
cudaTextureObject_t tex_obj;

cudaResourceDesc res_desc;
memset(&res_desc, 0, sizeof(res_desc));
res_desc.resType = cudaResourceTypeLinear;
res_desc.res.linear.devPtr = d_data;
res_desc.res.linear.sizeInBytes = size;
res_desc.res.linear.desc = cudaCreateChannelDesc<float>();

cudaTextureDesc tex_desc;
memset(&tex_desc, 0, sizeof(tex_desc));
tex_desc.readMode = cudaReadModeElementType;

cudaCreateTextureObject(&tex_obj, &res_desc, &tex_desc, NULL);

__global__ void use_texture(float* output, cudaTextureObject_t tex, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        float value = tex1Dfetch<float>(tex, tid);
        output[tid] = value * 2.0f;
    }
}
```

## 5.5 Local Memory（局部内存）

### 特性

- **物理位置**：实际上是 Global Memory
- **延迟**：高（与 Global Memory 相同）
- **作用域**：线程私有
- **用途**：寄存器溢出

### 使用场景

**自动使用（寄存器溢出）**：

```cpp
__global__ void register_spilling() {
    int tid = threadIdx.x;
    
    // 大数组可能溢出到 Local Memory
    float temp[100];
    
    for (int i = 0; i < 100; i++) {
        temp[i] = tid + i;
    }
    
    // 使用 temp...
}
```

**避免 Local Memory**：

```cpp
// 使用 Shared Memory 代替大数组
__global__ void avoid_local_memory() {
    __shared__ float shared_temp[256][100];
    int tid = threadIdx.x;
    
    for (int i = 0; i < 100; i++) {
        shared_temp[tid][i] = tid + i;
    }
}
```

## 5.6 Register（寄存器）

### 特性

- **容量**：256 KB/SM（Hopper H100）
- **延迟**：0（流水线化）
- **带宽**：极高
- **作用域**：线程私有
- **生命周期**：线程执行期间

### 使用场景

**1. 局部变量**：

```cpp
__global__ void use_registers(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 这些变量存储在寄存器中
    float a = data[tid];
    float b = data[tid + 1];
    float c = a + b;
    float d = a * b;
    
    data[tid] = c + d;
}
```

**2. 循环变量**：

```cpp
__global__ void loop_variables(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    float sum = 0.0f;  // 寄存器
    for (int i = 0; i < 100; i++) {  // i 在寄存器中
        sum += data[tid + i * blockDim.x * gridDim.x];
    }
    
    data[tid] = sum;
}
```

**3. 临时计算结果**：

```cpp
__global__ void temporary_results(float* data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    float x = data[tid];
    
    // 中间结果存储在寄存器中
    float x2 = x * x;
    float x3 = x2 * x;
    float x4 = x3 * x;
    
    data[tid] = x4 + x3 + x2 + x;
}
```

## 5.7 内存空间选择指南

### 决策树

```
需要存储数据？
├─ 是否需要在 Kernel 间持久化？
│  ├─ 是 → Global Memory
│  └─ 否 → 继续
│     ├─ 数据大小 < 256 KB 且需要 Block 内共享？
│     │  └─ 是 → Shared Memory
│     ├─ 数据是只读常量且 < 64 KB？
│     │  └─ 是 → Constant Memory
│     ├─ 需要硬件插值或特殊纹理功能？
│     │  └─ 是 → Texture Memory
│     └─ 线程私有的小数据？
│        └─ 是 → Register
```

### 性能对比表

| 内存类型 | 延迟 | 带宽 | 容量 | 作用域 | 最佳用途 |
|---------|------|------|------|--------|---------|
| Register | 0 | 最高 | 256 KB/SM | 线程 | 局部变量、临时值 |
| Shared Memory | 20-30 | 极高 | 228 KB/SM | Block | 数据共享、Tiling |
| Constant Memory | 低 | 高 | 64 KB | 全局只读 | 参数、查找表 |
| Texture Memory | 低 | 高 | 大 | 全局只读 | 图像、空间局部性 |
| L1 Cache | 30-40 | 高 | 最大 256 KB/SM | SM | 自动缓存 |
| L2 Cache | 200-300 | 中 | 50 MB | 全局 | 自动缓存 |
| Global Memory | 400-800 | 3 TB/s | 80 GB | 全局 | 大数据、持久化 |

### 优化建议

**1. 优先使用寄存器**：
```cpp
// 好：使用寄存器
float temp = data[tid];
temp = temp * temp + 1.0f;
data[tid] = temp;

// 不好：重复访问 Global Memory
data[tid] = data[tid] * data[tid] + 1.0f;
```

**2. 利用 Shared Memory 进行数据重用**：
```cpp
// 将频繁访问的数据加载到 Shared Memory
__shared__ float shared[256];
shared[tid] = data[tid];
__syncthreads();
// 多次使用 shared[tid]
```

**3. 只读数据使用 Constant Memory**：
```cpp
__constant__ float params[1024];
// 所有线程读取相同参数时非常高效
```

**4. 避免 Local Memory（寄存器溢出）**：
```cpp
// 使用 Shared Memory 或减少局部变量
```

## 本节小结

本节介绍了 CUDA 的各种内存空间及其使用场景：

- **Global Memory**：大容量，Kernel 间持久化
- **Shared Memory**：高速，Block 内共享
- **Constant Memory**：只读，广播优化
- **Texture Memory**：只读，硬件插值
- **Local Memory**：避免使用（寄存器溢出）
- **Register**：最快，线程私有

正确选择内存空间是优化 GPU 程序的关键。下一节我们将通过实战案例展示如何使用 Nsight Compute 进行性能分析和优化。

