# 3. TMA编程接口

在前两节中，我们建立了对TMA概念模型和Tensor Map的深入理解。现在，是时候学习如何实际使用TMA了。本节将详细介绍TMA的编程接口，包括主机端的Tensor Map创建API、设备端的TMA复制API，以及完整的同步机制。通过本节的学习，读者将能够编写完整的TMA程序。

## 3.1 主机端API：创建和管理Tensor Map

TMA编程的第一步是在主机端创建Tensor Map。CUDA提供了一套完整的Driver API用于创建和管理Tensor Map。

### 3.1.1 cuTensorMapEncodeTiled：核心创建函数

`cuTensorMapEncodeTiled`是创建Tensor Map的核心函数。这个函数将张量的元数据编码成一个Tensor Map对象，供设备端使用。

**函数签名**

```c
CUresult cuTensorMapEncodeTiled(
    CUtensorMap *tensorMap,                    // 输出：Tensor Map对象
    CUtensorMapDataType tensorDataType,        // 数据类型
    cuuint32_t tensorRank,                     // 维度数量（1-5）
    void *globalAddress,                       // 全局内存基地址
    const cuuint64_t *globalDim,               // 张量维度
    const cuuint64_t *globalStrides,           // 步长（字节）
    const cuuint32_t *boxDim,                  // Box维度
    const cuuint32_t *elementStrides,          // 元素步长
    CUtensorMapInterleave interleave,          // Interleave模式
    CUtensorMapSwizzle swizzle,                // Swizzle模式
    CUtensorMapL2promotion l2Promotion,        // L2提示
    CUtensorMapFloatOOBfill oobFill            // 越界填充
);
```

**参数详解**

让我们详细了解每个参数的含义和使用方法：

1. **tensorMap**（输出参数）：
   - 类型：`CUtensorMap*`
   - 这是一个输出参数，函数会将创建的Tensor Map写入这个指针指向的内存
   - `CUtensorMap`是一个不透明的结构体，大小为128字节
   - 程序员不应该直接访问或修改这个结构体的内容

2. **tensorDataType**：
   - 类型：`CUtensorMapDataType`
   - 指定张量元素的数据类型
   - 支持的类型包括：FP32, FP16, BF16, INT8, INT32等
   - 这个参数影响元素大小的计算和某些操作（如归约）的行为

3. **tensorRank**：
   - 类型：`cuuint32_t`
   - 张量的维度数量，范围是1到5
   - 这个参数决定了后续数组参数（globalDim, globalStrides等）的有效长度

4. **globalAddress**：
   - 类型：`void*`
   - 张量在全局内存中的起始地址
   - 必须是有效的设备内存地址（通过cudaMalloc分配）
   - 必须满足对齐要求（通常是16字节对齐）

5. **globalDim**：
   - 类型：`const cuuint64_t*`
   - 数组，包含每个维度的大小（以元素为单位）
   - 数组长度必须至少为tensorRank
   - 维度顺序从最外层到最内层

6. **globalStrides**：
   - 类型：`const cuuint64_t*`
   - 数组，包含每个维度的步长（以字节为单位）
   - 数组长度必须至少为tensorRank
   - 步长描述了内存布局

7. **boxDim**：
   - 类型：`const cuuint32_t*`
   - 数组，包含每次TMA操作传输的tile大小
   - 数组长度必须至少为tensorRank
   - Box维度必须小于或等于对应的张量维度

8. **elementStrides**：
   - 类型：`const cuuint32_t*`
   - 数组，包含每个维度的元素步长
   - 通常都是1（连续访问）
   - 可以大于1实现strided访问

9. **interleave**：
   - 类型：`CUtensorMapInterleave`
   - Interleave模式，通常使用`CU_TENSOR_MAP_INTERLEAVE_NONE`

10. **swizzle**：
    - 类型：`CUtensorMapSwizzle`
    - Swizzle模式，用于避免bank conflict
    - 根据tile大小选择（NONE/32B/64B/128B）

11. **l2Promotion**：
    - 类型：`CUtensorMapL2promotion`
    - L2 Cache提示
    - 用于提高重复访问的性能

12. **oobFill**：
    - 类型：`CUtensorMapFloatOOBfill`
    - 越界填充模式
    - 用于简化边界处理

**返回值**

函数返回`CUresult`类型，表示操作是否成功：
- `CUDA_SUCCESS`：成功
- `CUDA_ERROR_INVALID_VALUE`：参数无效
- 其他错误码：其他错误

**完整示例：创建2D Tensor Map**

让我们通过一个完整的示例来理解如何使用`cuTensorMapEncodeTiled`：

```c
#include <cuda.h>
#include <stdio.h>

int main() {
    // 初始化CUDA Driver API
    cuInit(0);

    // 获取设备
    CUdevice device;
    cuDeviceGet(&device, 0);

    // 创建context
    CUcontext context;
    cuCtxCreate(&context, 0, device);

    // 矩阵参数
    int height = 128;
    int width = 128;
    size_t element_size = sizeof(float);

    // 分配设备内存
    CUdeviceptr d_matrix;
    size_t matrix_size = height * width * element_size;
    cuMemAlloc(&d_matrix, matrix_size);

    // 准备Tensor Map参数
    CUtensorMap tensor_map;

    // 数据类型
    CUtensorMapDataType data_type = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;

    // 维度数量
    cuuint32_t rank = 2;

    // 全局内存地址
    void *global_address = (void*)d_matrix;

    // 张量维度
    cuuint64_t global_dim[2] = {height, width};

    // 步长（Row-Major布局）
    cuuint64_t global_strides[2];
    global_strides[1] = element_size;           // width维度：1个元素
    global_strides[0] = width * element_size;   // height维度：1行

    // Box维度（每次传输32×32的tile）
    cuuint32_t box_dim[2] = {32, 32};

    // 元素步长（连续访问）
    cuuint32_t element_strides[2] = {1, 1};

    // Swizzle模式
    CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B;

    // L2 Promotion
    CUtensorMapL2promotion l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;

    // 创建Tensor Map
    CUresult result = cuTensorMapEncodeTiled(
        &tensor_map,
        data_type,
        rank,
        global_address,
        global_dim,
        global_strides,
        box_dim,
        element_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle,
        l2_promotion,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );

    if (result != CUDA_SUCCESS) {
        const char *error_string;
        cuGetErrorString(result, &error_string);
        printf("Failed to create tensor map: %s\n", error_string);
        return 1;
    }

    printf("Tensor Map created successfully!\n");

    // 后续可以将tensor_map传递给kernel...

    // 清理
    cuMemFree(d_matrix);
    cuCtxDestroy(context);

    return 0;
}
```

这个示例展示了创建Tensor Map的完整流程：
1. 初始化CUDA Driver API
2. 分配设备内存
3. 准备所有参数
4. 调用`cuTensorMapEncodeTiled`
5. 检查返回值
6. 使用Tensor Map（传递给kernel）
7. 清理资源

**常见错误和调试**

在使用`cuTensorMapEncodeTiled`时，常见的错误包括：

1. **地址未对齐**：
   ```c
   // 错误：地址未对齐
   cuMemAlloc(&d_matrix, 100);  // 100字节可能未对齐

   // 正确：确保对齐
   size_t size = ((100 + 15) / 16) * 16;  // 向上对齐到16字节
   cuMemAlloc(&d_matrix, size);
   ```

2. **步长计算错误**：
   ```c
   // 错误：步长单位错误（应该是字节，不是元素）
   global_strides[0] = width;  // 错误！

   // 正确：步长以字节为单位
   global_strides[0] = width * sizeof(float);
   ```

3. **Box维度超出张量维度**：
   ```c
   // 错误：Box维度大于张量维度
   cuuint64_t global_dim[2] = {64, 64};
   cuuint32_t box_dim[2] = {128, 128};  // 错误！

   // 正确：Box维度不能超过张量维度
   cuuint32_t box_dim[2] = {32, 32};
   ```

4. **维度数量不匹配**：
   ```c
   // 错误：rank与数组长度不匹配
   cuuint32_t rank = 3;
   cuuint64_t global_dim[2] = {128, 128};  // 只有2个元素！

   // 正确：确保数组长度至少为rank
   cuuint64_t global_dim[3] = {64, 128, 128};
   ```

### 3.1.2 Tensor Map的内存管理

Tensor Map是一个值类型（value type），大小为128字节。理解Tensor Map的内存管理对于正确使用TMA至关重要。

**Tensor Map的存储**

Tensor Map可以存储在主机内存或设备内存中：

1. **主机内存中的Tensor Map**：
   ```c
   // 在栈上分配
   CUtensorMap tensor_map;
   cuTensorMapEncodeTiled(&tensor_map, ...);

   // 或在堆上分配
   CUtensorMap *tensor_map_ptr = (CUtensorMap*)malloc(sizeof(CUtensorMap));
   cuTensorMapEncodeTiled(tensor_map_ptr, ...);
   ```

2. **设备内存中的Tensor Map**：
   ```c
   // 分配设备内存
   CUdeviceptr d_tensor_map;
   cuMemAlloc(&d_tensor_map, sizeof(CUtensorMap));

   // 在主机端创建Tensor Map
   CUtensorMap h_tensor_map;
   cuTensorMapEncodeTiled(&h_tensor_map, ...);

   // 复制到设备内存
   cuMemcpyHtoD(d_tensor_map, &h_tensor_map, sizeof(CUtensorMap));
   ```

**传递给Kernel**

Tensor Map必须作为`__grid_constant__`参数传递给kernel。这有两种方式：

1. **直接传递值**（推荐）：
   ```c
   // 主机端
   CUtensorMap tensor_map;
   cuTensorMapEncodeTiled(&tensor_map, ...);



## 3.2 设备端API：使用TMA进行数据传输

在主机端创建好Tensor Map后，我们需要在设备端（kernel中）使用TMA进行实际的数据传输。CUDA提供了一套C++级别的API，封装在`cuda::` namespace中。

### 3.2.1 cuda::memcpy_async：核心传输函数

`cuda::memcpy_async`是TMA的核心传输函数，用于从全局内存异步复制数据到Shared Memory，或从Shared Memory异步复制数据到全局内存。

**函数签名（Load方向）**

```cuda
template <typename Group>
__device__ void cuda::memcpy_async(
    Group group,                    // 线程组
    void *shared_memory,            // Shared Memory目标地址
    const CUtensorMap &tensor_map,  // Tensor Map
    const int32_t *coordinates,     // Tile坐标
    cuda::barrier<cuda::thread_scope_block> &barrier  // Barrier
);
```

**函数签名（Store方向）**

```cuda
template <typename Group>
__device__ void cuda::memcpy_async(
    Group group,                    // 线程组
    const CUtensorMap &tensor_map,  // Tensor Map
    const int32_t *coordinates,     // Tile坐标
    const void *shared_memory,      // Shared Memory源地址
    cuda::barrier<cuda::thread_scope_block> &barrier  // Barrier
);
```

**参数详解**

1. **group**：
   - 类型：`Group`（通常是`cooperative_groups::thread_block`）
   - 表示参与这次操作的线程组
   - 虽然只有一个线程实际发起TMA操作，但需要提供线程组用于同步

2. **shared_memory**：
   - 类型：`void*`（Load）或`const void*`（Store）
   - Shared Memory的地址
   - 必须是Shared Memory地址，不能是全局内存或寄存器

3. **tensor_map**：
   - 类型：`const CUtensorMap&`
   - Tensor Map对象的引用
   - 必须是通过`__grid_constant__`参数传递的Tensor Map

4. **coordinates**：
   - 类型：`const int32_t*`
   - Tile的坐标数组
   - 数组长度必须与Tensor Map的rank匹配
   - 坐标是tile的索引，不是元素的索引

5. **barrier**：
   - 类型：`cuda::barrier<cuda::thread_scope_block>&`
   - Barrier对象的引用
   - 用于同步TMA操作的完成

**基本使用示例**

让我们通过一个简单的例子来理解如何使用`cuda::memcpy_async`：

```cuda
#include <cuda/barrier>
#include <cooperative_groups.h>

__global__ void __grid_constant__ simple_tma_load(
    CUtensorMap tensor_map,
    float *output,
    int height,
    int width
) {
    // 分配Shared Memory
    __shared__ float tile[32][32];

    // 创建barrier
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        init(&barrier, blockDim.x * blockDim.y);
    }
    __syncthreads();

    // 计算tile坐标
    int tile_coords[2] = {blockIdx.y, blockIdx.x};

    // 只有一个线程发起TMA加载
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            tile,                // Shared Memory目标
            tensor_map,          // Tensor Map
            tile_coords,         // Tile坐标
            barrier              // Barrier
        );
    }

    // 等待TMA完成
    barrier.arrive_and_wait();

    // 现在可以使用tile中的数据
    float value = tile[threadIdx.y][threadIdx.x];

    // 写回全局内存
    int row = blockIdx.y * 32 + threadIdx.y;
    int col = blockIdx.x * 32 + threadIdx.x;
    if (row < height && col < width) {
        output[row * width + col] = value;
    }
}
```

这个示例展示了TMA Load的基本流程：
1. 分配Shared Memory
2. 创建并初始化barrier
3. 计算tile坐标
4. 单线程发起TMA加载
5. 所有线程等待barrier
6. 使用加载的数据

**TMA Store示例**

TMA Store的使用方式类似，但方向相反：

```cuda
__global__ void __grid_constant__ simple_tma_store(
    CUtensorMap tensor_map,
    const float *input,
    int height,
    int width
) {
    __shared__ float tile[32][32];
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        init(&barrier, blockDim.x * blockDim.y);
    }
    __syncthreads();

    // 从全局内存加载数据到Shared Memory
    int row = blockIdx.y * 32 + threadIdx.y;
    int col = blockIdx.x * 32 + threadIdx.x;
    if (row < height && col < width) {
        tile[threadIdx.y][threadIdx.x] = input[row * width + col];
    } else {
        tile[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();

    // 计算tile坐标
    int tile_coords[2] = {blockIdx.y, blockIdx.x};

    // 只有一个线程发起TMA存储
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            tensor_map,          // Tensor Map
            tile_coords,         // Tile坐标
            tile,                // Shared Memory源
            barrier              // Barrier
        );
    }

    // 等待TMA完成
    barrier.arrive_and_wait();
}
```

**Tile坐标的计算**

Tile坐标是TMA操作的关键。坐标的计算取决于张量的维度和tiling策略。

对于2D张量：
```cuda
// 简单的2D tiling
int tile_coords[2] = {blockIdx.y, blockIdx.x};
```

对于3D张量：
```cuda
// 3D tiling（在所有维度上分块）
int tile_coords[3] = {blockIdx.z, blockIdx.y, blockIdx.x};

// 或者只在空间维度上分块
int tile_coords[3] = {
    blockIdx.z,      // 通道索引（不分块）
    blockIdx.y,      // H维度的tile索引
    blockIdx.x       // W维度的tile索引
};
```

对于4D张量：
```cuda
// NCHW布局，只在H和W维度上分块
int tile_coords[4] = {
    blockIdx.w,      // Batch索引（需要4D grid）
    blockIdx.z,      // Channel索引
    blockIdx.y,      // H维度的tile索引
    blockIdx.x       // W维度的tile索引
};
```

注意：CUDA的Grid最多支持3个维度（x, y, z）。对于4D和5D张量，需要将某些维度合并：

```cuda
// 将Batch和Channel维度合并到z维度
int batch_channel = blockIdx.z;
int batch = batch_channel / num_channels;
int channel = batch_channel % num_channels;

int tile_coords[4] = {batch, channel, blockIdx.y, blockIdx.x};
```

### 3.2.2 cuda::memcpy_async的变体

除了基本的`cuda::memcpy_async`，CUDA还提供了一些变体，用于特殊的场景。

**1. 带归约的Store：cuda::memcpy_async_reduce**

`cuda::memcpy_async_reduce`在Store时执行归约操作：

```cuda
template <typename Group, typename Op>
__device__ void cuda::memcpy_async_reduce(
    Group group,
    const CUtensorMap &tensor_map,
    const int32_t *coordinates,
    const void *shared_memory,
    Op reduce_op,                // 归约操作
    cuda::barrier<cuda::thread_scope_block> &barrier
);
```

支持的归约操作：
- `cuda::reduce_op::add`：加法归约
- `cuda::reduce_op::min`：最小值归约
- `cuda::reduce_op::max`：最大值归约
- `cuda::reduce_op::bit_and`：按位与归约
- `cuda::reduce_op::bit_or`：按位或归约

使用示例：

```cuda
// 将Shared Memory中的数据累加到全局内存
if (threadIdx.x == 0 && threadIdx.y == 0) {
    cuda::memcpy_async_reduce(
        cooperative_groups::this_thread_block(),
        tensor_map,
        tile_coords,
        tile,
        cuda::reduce_op::add,  // 加法归约
        barrier
    );
}
```

这在直方图、归约求和等算法中非常有用。

**2. Multicast：cuda::memcpy_async_multicast**

`cuda::memcpy_async_multicast`将数据从全局内存同时传输到Cluster内多个Block的Shared Memory：

```cuda
template <typename Group>
__device__ void cuda::memcpy_async_multicast(
    Group group,
    void *shared_memory,
    const CUtensorMap &tensor_map,
    const int32_t *coordinates,
    uint16_t multicast_mask,     // Multicast掩码
    cuda::barrier<cuda::thread_scope_block> &barrier
);
```

`multicast_mask`指定哪些Block接收数据。例如，`0xFF`表示Cluster内的前8个Block都接收数据。

使用示例：

```cuda
// 在Cluster编程中使用
__global__ void __grid_constant__ __cluster_dims__(2, 2, 1) cluster_kernel(
    CUtensorMap tensor_map,
    ...
) {
    __shared__ float tile[32][32];
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;

    // 初始化barrier...

    // 只有Cluster中的第一个Block发起multicast
    if (cluster::this_cluster().block_rank() == 0) {
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            cuda::memcpy_async_multicast(
                cooperative_groups::this_thread_block(),
                tile,
                tensor_map,
                tile_coords,
                0xF,  // 前4个Block（2×2 Cluster）
                barrier
            );
        }
    }

    barrier.arrive_and_wait();

    // 所有Block现在都有相同的数据
}
```

Multicast在Cluster编程中非常有用，可以避免重复的数据加载。

### 3.2.3 Shared Memory的要求

使用TMA时，Shared Memory必须满足一些特殊的要求。

**对齐要求**

Shared Memory的地址必须满足对齐要求：
- 对于FP32/INT32：16字节对齐
- 对于FP16/BF16：16字节对齐
- 对于INT8：16字节对齐

通常，使用`__shared__`声明的数组会自动满足对齐要求：

```cuda
__shared__ float tile[32][32];  // 自动对齐
```

但如果手动计算地址，需要确保对齐：

```cuda
__shared__ char buffer[4096];

// 确保对齐
float *tile = (float*)((uintptr_t)buffer & ~15);  // 向下对齐到16字节
```

**大小要求**

Shared Memory的大小必须与Box维度匹配：

```cuda
// Tensor Map的Box维度是32×32
cuuint32_t box_dim[2] = {32, 32};

// Shared Memory必须至少有32×32个元素
__shared__ float tile[32][32];  // 正确

__shared__ float tile[16][16];  // 错误！太小
```

**Swizzle的影响**

如果Tensor Map使用了Swizzle，Shared Memory的访问模式会受到影响。但这对程序员是透明的——访问方式不变，硬件会自动处理Swizzle。

```cuda
// 即使使用了Swizzle，访问方式也不变
float value = tile[threadIdx.y][threadIdx.x];
```

**动态Shared Memory**

TMA也可以与动态Shared Memory一起使用：

```cuda
extern __shared__ float dynamic_tile[];

__global__ void __grid_constant__ kernel_with_dynamic_smem(
    CUtensorMap tensor_map,
    ...
) {
    // 将动态Shared Memory转换为2D数组
    float (*tile)[32] = (float (*)[32])dynamic_tile;

    // 使用TMA加载
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            tile,
            tensor_map,
            tile_coords,
            barrier
        );
    }

    barrier.arrive_and_wait();

    // 访问数据
    float value = tile[threadIdx.y][threadIdx.x];
}
```

启动kernel时需要指定Shared Memory大小：

```c
size_t smem_size = 32 * 32 * sizeof(float);
kernel_with_dynamic_smem<<<grid, block, smem_size>>>(tensor_map, ...);
```



## 3.3 同步机制：Barrier的使用

TMA操作是异步的，这意味着发起TMA操作的线程不会等待数据传输完成就继续执行。为了确保数据在使用前已经传输完成，我们需要使用同步机制。CUDA提供了`cuda::barrier`用于TMA的同步。

### 3.3.1 cuda::barrier的基本概念

`cuda::barrier`是一个同步原语，用于协调多个线程的执行。在TMA的上下文中，barrier有两个主要作用：

1. **跟踪TMA操作的完成**：当TMA操作完成时，硬件会自动更新barrier的计数器
2. **同步线程**：线程可以等待barrier，直到所有TMA操作完成

**Barrier的类型**

CUDA提供了不同作用域的barrier：

```cuda
// Block作用域的barrier（最常用）
cuda::barrier<cuda::thread_scope_block> barrier;

// Device作用域的barrier
cuda::barrier<cuda::thread_scope_device> barrier;

// System作用域的barrier
cuda::barrier<cuda::thread_scope_system> barrier;
```

对于TMA，通常使用`cuda::thread_scope_block`，因为TMA操作通常在Thread Block内部。

**Barrier的创建和初始化**

Barrier必须在Shared Memory中创建，并由一个线程初始化：

```cuda
__shared__ cuda::barrier<cuda::thread_scope_block> barrier;

// 只有一个线程初始化barrier
if (threadIdx.x == 0 && threadIdx.y == 0) {
    init(&barrier, blockDim.x * blockDim.y);  // 参数是线程数量
}

// 所有线程等待初始化完成
__syncthreads();
```

`init`函数的参数是参与barrier的线程数量。通常是整个Thread Block的线程数量（`blockDim.x * blockDim.y * blockDim.z`）。

### 3.3.2 Barrier的操作

Barrier提供了几个关键操作：

**1. arrive()**

`arrive()`表示一个线程到达barrier，但不等待：

```cuda
barrier.arrive();
// 线程继续执行，不等待
```

**2. wait()**

`wait()`等待barrier完成（所有线程都到达，且所有TMA操作都完成）：

```cuda
barrier.wait();
// 阻塞，直到barrier完成
```

**3. arrive_and_wait()**

`arrive_and_wait()`是`arrive()`和`wait()`的组合，表示到达并等待：

```cuda
barrier.arrive_and_wait();
// 等价于：
// barrier.arrive();
// barrier.wait();
```

这是最常用的操作。

**4. arrive_and_drop()**

`arrive_and_drop()`表示到达barrier，但不再参与后续的等待：

```cuda
barrier.arrive_and_drop();
// 线程不再参与这个barrier
```

这在某些高级场景中有用，例如warp专业化。

### 3.3.3 TMA与Barrier的交互

TMA操作会自动与barrier交互。当TMA操作完成时，硬件会自动更新barrier的计数器。

**TMA Load的同步模式**

```cuda
__shared__ float tile[32][32];
__shared__ cuda::barrier<cuda::thread_scope_block> barrier;

// 初始化barrier
if (threadIdx.x == 0 && threadIdx.y == 0) {
    init(&barrier, blockDim.x * blockDim.y);
}
__syncthreads();

// 发起TMA加载
if (threadIdx.x == 0 && threadIdx.y == 0) {
    cuda::memcpy_async(
        cooperative_groups::this_thread_block(),
        tile,
        tensor_map,
        tile_coords,
        barrier  // TMA会自动更新这个barrier
    );
}

// 所有线程等待TMA完成
barrier.arrive_and_wait();

// 现在可以安全地使用tile中的数据
float value = tile[threadIdx.y][threadIdx.x];
```

在这个例子中：
1. 只有一个线程发起TMA操作
2. TMA操作会自动与barrier关联
3. 所有线程调用`barrier.arrive_and_wait()`
4. 当TMA完成且所有线程都到达时，barrier完成
5. 所有线程继续执行

**TMA Store的同步模式**

TMA Store的同步模式类似：

```cuda
__shared__ float tile[32][32];
__shared__ cuda::barrier<cuda::thread_scope_block> barrier;

// 初始化barrier
if (threadIdx.x == 0 && threadIdx.y == 0) {
    init(&barrier, blockDim.x * blockDim.y);
}
__syncthreads();

// 准备数据
tile[threadIdx.y][threadIdx.x] = some_value;

__syncthreads();  // 确保所有数据都准备好

// 发起TMA存储
if (threadIdx.x == 0 && threadIdx.y == 0) {
    cuda::memcpy_async(
        cooperative_groups::this_thread_block(),
        tensor_map,
        tile_coords,
        tile,
        barrier
    );
}

// 等待TMA完成
barrier.arrive_and_wait();

// 现在可以安全地重用tile或退出kernel
```

### 3.3.4 多阶段Pipeline：使用多个Barrier

在高性能的kernel中，通常使用多阶段pipeline来重叠计算和数据传输。这需要使用多个barrier。

**双缓冲示例**

```cuda
__global__ void __grid_constant__ double_buffered_kernel(
    CUtensorMap tensor_map,
    float *output,
    int num_tiles
) {
    // 双缓冲：两个tile和两个barrier
    __shared__ float tile[2][32][32];
    __shared__ cuda::barrier<cuda::thread_scope_block> barriers[2];

    // 初始化两个barrier
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        init(&barriers[0], blockDim.x * blockDim.y);
        init(&barriers[1], blockDim.x * blockDim.y);
    }
    __syncthreads();

    // 预加载第一个tile
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        int tile_coords[2] = {0, blockIdx.x};
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            tile[0],
            tensor_map,
            tile_coords,
            barriers[0]
        );
    }

    // Pipeline循环
    for (int i = 0; i < num_tiles; i++) {
        int current = i % 2;
        int next = (i + 1) % 2;

        // 如果不是最后一个tile，预加载下一个tile
        if (i + 1 < num_tiles) {
            if (threadIdx.x == 0 && threadIdx.y == 0) {
                int tile_coords[2] = {i + 1, blockIdx.x};
                cuda::memcpy_async(
                    cooperative_groups::this_thread_block(),
                    tile[next],
                    tensor_map,
                    tile_coords,
                    barriers[next]
                );
            }
        }

        // 等待当前tile加载完成
        barriers[current].arrive_and_wait();

        // 处理当前tile
        float value = tile[current][threadIdx.y][threadIdx.x];
        value = value * 2.0f;  // 示例计算

        // 写回结果
        int row = i * 32 + threadIdx.y;
        int col = blockIdx.x * 32 + threadIdx.x;
        output[row * gridDim.x * 32 + col] = value;

        // 重新初始化当前barrier，用于下一轮
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            init(&barriers[current], blockDim.x * blockDim.y);
        }
        __syncthreads();
    }
}
```

这个双缓冲示例展示了如何使用两个barrier来重叠数据加载和计算：
1. 使用两个tile和两个barrier
2. 在处理当前tile的同时，预加载下一个tile
3. 每个tile使用独立的barrier
4. 处理完一个tile后，重新初始化其barrier用于下一轮

这种技术可以显著提高性能，因为数据加载和计算可以并行进行。

### 3.3.5 Barrier的高级用法：Transaction Bytes

Barrier还可以跟踪传输的字节数。这在某些高级场景中很有用。

**设置Expected Bytes**

```cuda
// 创建barrier时指定期望的字节数
__shared__ cuda::barrier<cuda::thread_scope_block> barrier;

if (threadIdx.x == 0 && threadIdx.y == 0) {
    size_t expected_bytes = 32 * 32 * sizeof(float);
    init(&barrier, blockDim.x * blockDim.y, expected_bytes);
}
```

**查询Barrier状态**

```cuda
// 检查barrier是否完成
bool is_complete = barrier.try_wait();

if (is_complete) {
    // Barrier已完成，可以使用数据
} else {
    // Barrier未完成，继续等待或做其他事情
}
```

这在非阻塞的编程模式中很有用。

## 3.4 完整的TMA编程流程

让我们通过一个完整的示例来总结TMA的编程流程，从主机端的Tensor Map创建到设备端的TMA使用。

### 3.4.1 完整示例：矩阵加法

这个示例实现了一个简单的矩阵加法，使用TMA加载两个输入矩阵，计算结果，然后使用TMA存储输出矩阵。

**主机端代码**

```c
#include <cuda.h>
#include <stdio.h>

int main() {
    // 初始化CUDA
    cuInit(0);
    CUdevice device;
    cuDeviceGet(&device, 0);
    CUcontext context;
    cuCtxCreate(&context, 0, device);

    // 矩阵参数
    const int height = 128;
    const int width = 128;
    const size_t matrix_size = height * width * sizeof(float);

    // 分配主机内存
    float *h_A = (float*)malloc(matrix_size);
    float *h_B = (float*)malloc(matrix_size);
    float *h_C = (float*)malloc(matrix_size);

    // 初始化输入矩阵
    for (int i = 0; i < height * width; i++) {
        h_A[i] = (float)i;
        h_B[i] = (float)(i * 2);
    }

    // 分配设备内存
    CUdeviceptr d_A, d_B, d_C;
    cuMemAlloc(&d_A, matrix_size);
    cuMemAlloc(&d_B, matrix_size);
    cuMemAlloc(&d_C, matrix_size);

    // 复制输入数据到设备
    cuMemcpyHtoD(d_A, h_A, matrix_size);
    cuMemcpyHtoD(d_B, h_B, matrix_size);

    // 创建Tensor Map for A
    CUtensorMap tensor_map_A;
    cuuint64_t global_dim[2] = {height, width};
    cuuint64_t global_strides[2] = {width * sizeof(float), sizeof(float)};
    cuuint32_t box_dim[2] = {32, 32};
    cuuint32_t element_strides[2] = {1, 1};

    cuTensorMapEncodeTiled(
        &tensor_map_A,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        2,
        (void*)d_A,
        global_dim,
        global_strides,
        box_dim,
        element_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );

    // 创建Tensor Map for B（参数相同）
    CUtensorMap tensor_map_B;
    cuTensorMapEncodeTiled(
        &tensor_map_B,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        2,
        (void*)d_B,
        global_dim,
        global_strides,
        box_dim,
        element_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );

    // 创建Tensor Map for C
    CUtensorMap tensor_map_C;
    cuTensorMapEncodeTiled(
        &tensor_map_C,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        2,
        (void*)d_C,
        global_dim,
        global_strides,
        box_dim,
        element_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,  // 输出不需要L2 promotion
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );

    // 加载kernel模块
    CUmodule module;
    cuModuleLoad(&module, "matrix_add.cubin");
    CUfunction kernel;
    cuModuleGetFunction(&kernel, module, "matrix_add_kernel");

    // 设置kernel参数
    void *args[] = {&tensor_map_A, &tensor_map_B, &tensor_map_C};

    // 启动kernel
    dim3 grid(width / 32, height / 32);
    dim3 block(32, 32);
    cuLaunchKernel(
        kernel,
        grid.x, grid.y, grid.z,
        block.x, block.y, block.z,
        0,  // shared memory
        NULL,  // stream
        args,
        NULL
    );

    // 等待kernel完成
    cuCtxSynchronize();

    // 复制结果回主机
    cuMemcpyDtoH(h_C, d_C, matrix_size);

    // 验证结果
    bool correct = true;
    for (int i = 0; i < height * width; i++) {
        float expected = h_A[i] + h_B[i];
        if (fabs(h_C[i] - expected) > 1e-5) {
            printf("Error at index %d: expected %f, got %f\n", i, expected, h_C[i]);
            correct = false;
            break;
        }
    }

    if (correct) {
        printf("Matrix addition completed successfully!\n");
    }

    // 清理
    free(h_A);
    free(h_B);
    free(h_C);
    cuMemFree(d_A);
    cuMemFree(d_B);
    cuMemFree(d_C);
    cuModuleUnload(module);
    cuCtxDestroy(context);

    return 0;
}
```

**设备端代码**

```cuda
#include <cuda/barrier>
#include <cooperative_groups.h>

extern "C" __global__ void __grid_constant__ matrix_add_kernel(
    CUtensorMap tensor_map_A,
    CUtensorMap tensor_map_B,
    CUtensorMap tensor_map_C
) {
    // 分配Shared Memory
    __shared__ float tile_A[32][32];
    __shared__ float tile_B[32][32];
    __shared__ float tile_C[32][32];

    // 创建barriers
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier_A;
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier_B;
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier_C;

    // 初始化barriers
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        init(&barrier_A, blockDim.x * blockDim.y);
        init(&barrier_B, blockDim.x * blockDim.y);
        init(&barrier_C, blockDim.x * blockDim.y);
    }
    __syncthreads();

    // 计算tile坐标
    int tile_coords[2] = {blockIdx.y, blockIdx.x};

    // 加载tile A
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            tile_A,
            tensor_map_A,
            tile_coords,
            barrier_A
        );
    }

    // 加载tile B
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            tile_B,
            tensor_map_B,
            tile_coords,
            barrier_B
        );
    }

    // 等待两个tile都加载完成
    barrier_A.arrive_and_wait();
    barrier_B.arrive_and_wait();

    // 计算：C = A + B
    tile_C[threadIdx.y][threadIdx.x] =
        tile_A[threadIdx.y][threadIdx.x] + tile_B[threadIdx.y][threadIdx.x];

    __syncthreads();

    // 存储tile C
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            tensor_map_C,
            tile_coords,
            tile_C,
            barrier_C
        );
    }

    // 等待存储完成
    barrier_C.arrive_and_wait();
}
```

这个完整的示例展示了TMA编程的所有关键步骤：

**主机端**：
1. 初始化CUDA
2. 分配和初始化内存
3. 创建三个Tensor Map（两个输入，一个输出）
4. 启动kernel
5. 验证结果
6. 清理资源

**设备端**：
1. 分配Shared Memory
2. 创建和初始化barriers
3. 使用TMA加载输入tiles
4. 等待加载完成
5. 执行计算
6. 使用TMA存储输出tile
7. 等待存储完成

## 3.5 本节总结

通过本节的学习，我们掌握了TMA的完整编程接口。让我们回顾一下关键要点：

**主机端API**：
- `cuTensorMapEncodeTiled`：创建Tensor Map的核心函数
- 12个参数，描述张量的所有元数据
- Tensor Map是值类型，大小128字节
- 必须作为`__grid_constant__`参数传递给kernel

**设备端API**：
- `cuda::memcpy_async`：核心传输函数，支持Load和Store
- `cuda::memcpy_async_reduce`：带归约的Store
- `cuda::memcpy_async_multicast`：Cluster内的Multicast
- Shared Memory必须满足对齐和大小要求

**同步机制**：
- `cuda::barrier`：用于同步TMA操作
- `arrive_and_wait()`：最常用的同步操作
- 多个barrier可以实现pipeline和双缓冲
- Barrier自动跟踪TMA操作的完成

**编程流程**：
1. 主机端创建Tensor Map
2. 传递给kernel
3. 设备端使用TMA加载数据
4. 等待barrier
5. 执行计算
6. 使用TMA存储结果
7. 等待barrier

在下一节中，我们将深入分析TMA的性能特征，包括带宽、延迟、Occupancy等，以及如何优化TMA程序以获得最佳性能。

