# 2. Tensor Map深入解析

在上一节中，我们建立了对TMA概念模型的整体理解，并初步介绍了Tensor Map这个核心抽象。本节将深入探讨Tensor Map的方方面面，包括它的概念模型、创建方法、不同维度的特点、以及高级特性如Swizzle和L2 Promotion。通过本节的学习，读者将能够熟练地创建和使用Tensor Map，为后续的TMA编程打下坚实的基础。

## 2.1 Tensor Map的概念模型

Tensor Map是TMA编程的核心抽象。要有效地使用TMA，我们必须深刻理解Tensor Map的概念模型——它是什么，为什么需要它，以及它如何工作。

### 2.1.1 为什么需要Tensor Map：多维数组的本质挑战

在深入Tensor Map的技术细节之前，让我们先理解为什么需要这样一个抽象。这个问题的答案根植于多维数组在计算机内存中的表示方式。

**内存的一维本质**

计算机的内存本质上是一维的。无论是主机内存（DRAM）还是GPU的全局内存（HBM），它们都是一个线性的地址空间。每个字节都有一个唯一的地址，从0开始递增。

然而，我们在编程中经常需要处理多维数据结构：
- 图像：二维数组（高度 × 宽度）
- 视频：三维数组（时间 × 高度 × 宽度）
- 深度学习特征图：四维数组（批次 × 通道 × 高度 × 宽度）
- 3D卷积特征图：五维数组（批次 × 通道 × 深度 × 高度 × 宽度）

这就产生了一个根本性的矛盾：**多维的逻辑结构必须映射到一维的物理内存**。

**多维到一维的映射：Row-Major vs Column-Major**

最常见的映射方式是Row-Major（行主序）和Column-Major（列主序）。让我们通过一个简单的2×3矩阵来理解这两种布局：

```
逻辑结构（2×3矩阵）：
[0, 1, 2]
[3, 4, 5]

Row-Major布局（C/C++/CUDA默认）：
内存：[0, 1, 2, 3, 4, 5]
元素[i][j]的地址 = base + i * width + j

Column-Major布局（Fortran/MATLAB默认）：
内存：[0, 3, 1, 4, 2, 5]
元素[i][j]的地址 = base + j * height + i
```

对于二维数组，这两种布局还比较简单。但当维度增加时，情况会变得复杂得多。

**三维数组的复杂性**

考虑一个3×4×5的三维数组（深度×高度×宽度）。在Row-Major布局中，有多种可能的维度顺序：

1. **DHW顺序**（深度最外层）：
   ```
   元素[d][h][w]的地址 = base + d * (H * W) + h * W + w
   ```

2. **HWD顺序**（宽度最外层）：
   ```
   元素[d][h][w]的地址 = base + h * (W * D) + w * D + d
   ```

3. **WHD顺序**（宽度最外层，不同的内层顺序）：
   ```
   元素[d][h][w]的地址 = base + w * (H * D) + h * D + d
   ```

每种顺序都会导致不同的内存布局，影响访问模式和性能。更糟糕的是，程序员必须记住使用的是哪种布局，并在所有访问代码中保持一致。

**四维和五维数组：复杂性爆炸**

在深度学习中，四维和五维数组非常常见。例如，一个卷积层的输入通常是四维的：

```
[Batch, Channel, Height, Width]
```

但是，这个逻辑结构可以有多种物理布局：

1. **NCHW布局**（NVIDIA cuDNN默认）：
   ```
   元素[n][c][h][w]的地址 = base + n * (C * H * W) + c * (H * W) + h * W + w
   ```

2. **NHWC布局**（TensorFlow默认）：
   ```
   元素[n][c][h][w]的地址 = base + n * (H * W * C) + h * (W * C) + w * C + c
   ```

3. **CHWN布局**（某些优化场景）：
   ```
   元素[n][c][h][w]的地址 = base + c * (H * W * N) + h * (W * N) + w * N + n
   ```

每种布局都有其优缺点：
- **NCHW**：对于卷积操作友好，因为同一通道的数据是连续的
- **NHWC**：对于某些硬件（如某些移动GPU）更友好
- **CHWN**：对于某些批处理操作更高效

**Tiled布局：进一步的复杂性**

为了优化内存访问模式，有时会使用Tiled（分块）布局。例如，一个矩阵可能被分成多个32×32的tile，每个tile在内存中是连续的：

```
逻辑结构（128×128矩阵）：
[0,0]   [0,1]   [0,2]   [0,3]   ...
[1,0]   [1,1]   [1,2]   [1,3]   ...
...

Tiled布局（32×32 tiles）：
内存：[Tile(0,0)的所有元素] [Tile(0,1)的所有元素] [Tile(0,2)的所有元素] ...

元素[i][j]的地址计算：
tile_row = i / 32
tile_col = j / 32
in_tile_row = i % 32
in_tile_col = j % 32
tile_idx = tile_row * (width / 32) + tile_col
in_tile_idx = in_tile_row * 32 + in_tile_col
address = base + tile_idx * (32 * 32) + in_tile_idx
```

这种布局的地址计算非常复杂，涉及除法、取模、多次乘法和加法。

**Tensor Map的解决方案**

面对这些复杂性，Tensor Map提供了一个优雅的解决方案：**将布局信息封装成一个独立的对象**。

程序员只需要在创建Tensor Map时指定一次布局信息（维度、步长、数据类型等），之后在使用TMA时，只需要提供逻辑坐标（如[n, c, h, w]），硬件会自动根据Tensor Map计算物理地址。

这种抽象带来了多方面的好处：

1. **简化编程**：不需要在每次访问时计算复杂的地址
2. **减少错误**：布局信息集中管理，不易出错
3. **提高性能**：硬件实现的地址计算比软件快得多
4. **增强可移植性**：相同的kernel代码可以处理不同的布局，只需要修改Tensor Map

### 2.1.2 Tensor Map的组成：元数据的完整描述

Tensor Map是一个包含了描述多维张量所需的所有元数据的对象。让我们详细了解Tensor Map包含哪些信息，以及每个信息的作用。

**1. 基地址（Base Address）**

基地址是张量在全局内存中的起始地址。这是一个64位指针，指向张量的第一个元素。

```c
void *globalAddress;  // 64位指针
```

基地址是所有地址计算的起点。当TMA访问张量的某个元素时，它会从基地址开始，根据其他元数据计算出该元素的实际地址。

**重要注意事项**：
- 基地址必须是有效的全局内存地址
- 基地址必须满足对齐要求（通常是16字节对齐）
- 基地址指向的内存必须在kernel执行期间保持有效

**2. 张量维度（Tensor Dimensions）**

张量维度描述了张量在每个维度上的大小（以元素为单位）。TMA支持1D到5D的张量，因此最多可以有5个维度。

```c
cuuint64_t globalDim[5];  // 每个维度的大小
```

例如，对于一个形状为[32, 64, 128, 128]的四维张量（NCHW布局）：
```c
globalDim[0] = 32;   // Batch
globalDim[1] = 64;   // Channel
globalDim[2] = 128;  // Height
globalDim[3] = 128;  // Width
```

**维度的顺序**：
- 维度的顺序从最外层到最内层
- 例如，对于NCHW布局，globalDim[0]是N，globalDim[3]是W
- 这个顺序必须与步长（stride）的顺序一致

**3. 步长（Strides）**

步长描述了在每个维度上移动一个元素时，内存地址需要增加多少字节。步长是理解内存布局的关键。

```c
cuuint64_t globalStrides[5];  // 每个维度的步长（字节）
```

对于一个NCHW布局的四维张量[N, C, H, W]，步长的计算如下：

```c
size_t element_size = sizeof(float);  // 假设是FP32

globalStrides[3] = element_size;                    // W维度：1个元素
globalStrides[2] = W * element_size;                // H维度：1行
globalStrides[1] = H * W * element_size;            // C维度：1个通道
globalStrides[0] = C * H * W * element_size;        // N维度：1个batch
```

让我们通过一个具体的例子来理解步长。假设有一个[2, 3, 4, 5]的四维张量（NCHW布局），元素类型是float（4字节）：

```c
N = 2, C = 3, H = 4, W = 5
element_size = 4

globalStrides[3] = 4              // W: 4字节
globalStrides[2] = 5 * 4 = 20     // H: 20字节（1行）
globalStrides[1] = 4 * 5 * 4 = 80 // C: 80字节（1个通道）
globalStrides[0] = 3 * 4 * 5 * 4 = 240  // N: 240字节（1个batch）
```

现在，如果我们要访问元素[1, 2, 3, 4]（第2个batch，第3个channel，第4行，第5列），地址计算如下：

```c
address = base + 1 * 240 + 2 * 80 + 3 * 20 + 4 * 4
        = base + 240 + 160 + 60 + 16
        = base + 476
```

**步长的灵活性**：

步长的概念非常灵活，可以表示各种内存布局：

1. **NHWC布局**：
   ```c
   globalStrides[3] = element_size;                // C
   globalStrides[2] = C * element_size;            // W
   globalStrides[1] = W * C * element_size;        // H
   globalStrides[0] = H * W * C * element_size;    // N
   ```

2. **带Padding的布局**：
   ```c
   // 假设每行padding到64字节对齐
   int padded_width = ((W * element_size + 63) / 64) * 64 / element_size;
   globalStrides[2] = padded_width * element_size;  // H维度使用padded width
   ```

3. **转置布局**：
   ```c
   // 对于转置矩阵，交换步长
   globalStrides[0] = element_size;      // 原来的列变成行
   globalStrides[1] = H * element_size;  // 原来的行变成列
   ```

**4. 数据类型（Element Type）**

数据类型描述了张量中每个元素的类型。TMA支持多种数据类型：

```c
typedef enum CUtensorMapDataType_enum {
    CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CU_TENSOR_MAP_DATA_TYPE_UINT16,
    CU_TENSOR_MAP_DATA_TYPE_UINT32,
    CU_TENSOR_MAP_DATA_TYPE_INT32,
    CU_TENSOR_MAP_DATA_TYPE_UINT64,
    CU_TENSOR_MAP_DATA_TYPE_INT64,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT64,
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ,
    CU_TENSOR_MAP_DATA_TYPE_TFLOAT32,
    CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ
} CUtensorMapDataType;
```

数据类型的作用：
- 确定元素的大小（用于地址计算）
- 确定数据的解释方式（整数、浮点数等）
- 影响某些操作（如归约）的行为

**5. Box维度（Box Dimensions）**

Box维度描述了每次TMA操作传输的tile的大小。这与张量的维度可以不同。

```c
cuuint32_t boxDim[5];  // 每个维度的box大小（元素）
```

例如，对于一个[128, 128]的矩阵，我们可能希望每次传输一个[32, 32]的tile：

```c
globalDim[0] = 128;
globalDim[1] = 128;

boxDim[0] = 32;
boxDim[1] = 32;
```

这意味着，整个矩阵被逻辑上分成了(128/32) × (128/32) = 4 × 4 = 16个tile。每次TMA操作传输其中一个tile。

**Box维度的约束**：
- Box维度必须小于或等于对应的张量维度
- Box维度必须满足硬件的对齐要求
- Box维度的总大小（所有维度的乘积）不能超过硬件限制

**6. 元素步长（Element Strides）**

元素步长描述了在box内，每个维度上相邻元素之间的距离（以元素为单位，而不是字节）。

```c
cuuint32_t elementStrides[5];  // 每个维度的元素步长
```

在大多数情况下，元素步长都是1（表示连续访问）：



### 2.1.3 Tensor Map的生命周期：从创建到使用

理解了Tensor Map包含的信息后，让我们看看Tensor Map的完整生命周期——它是如何创建的，如何传递给kernel的，以及如何在设备端使用的。

**阶段1：主机端创建**

Tensor Map必须在主机端（CPU）创建。这是因为创建Tensor Map需要访问全局内存的地址，而这些地址在主机端是已知的。

创建Tensor Map的API是`cuTensorMapEncodeTiled`：

```c
CUresult cuTensorMapEncodeTiled(
    CUtensorMap *tensorMap,                    // 输出：Tensor Map对象
    CUtensorMapDataType tensorDataType,        // 数据类型
    cuuint32_t tensorRank,                     // 维度数量（1-5）
    void *globalAddress,                       // 全局内存基地址
    const cuuint64_t *globalDim,               // 张量维度
    const cuuint64_t *globalStrides,           // 步长
    const cuuint32_t *boxDim,                  // Box维度
    const cuuint32_t *elementStrides,          // 元素步长
    CUtensorMapInterleave interleave,          // Interleave模式
    CUtensorMapSwizzle swizzle,                // Swizzle模式
    CUtensorMapL2promotion l2Promotion,        // L2提示
    CUtensorMapFloatOOBfill oobFill            // 越界填充
);
```

让我们通过一个完整的例子来理解如何创建Tensor Map：

```c
// 假设我们有一个[32, 64, 128, 128]的四维张量（NCHW布局）
int N = 32, C = 64, H = 128, W = 128;
size_t element_size = sizeof(float);

// 分配全局内存
float *d_tensor;
size_t tensor_size = N * C * H * W * element_size;
cudaMalloc(&d_tensor, tensor_size);

// 准备Tensor Map参数
CUtensorMap tensor_map;

// 数据类型
CUtensorMapDataType data_type = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;

// 维度数量
cuuint32_t rank = 4;

// 全局内存地址
void *global_address = (void*)d_tensor;

// 张量维度
cuuint64_t global_dim[4] = {N, C, H, W};

// 步长（NCHW布局）
cuuint64_t global_strides[4];
global_strides[3] = element_size;                    // W
global_strides[2] = W * element_size;                // H
global_strides[1] = H * W * element_size;            // C
global_strides[0] = C * H * W * element_size;        // N

// Box维度（每次传输32×32的tile）
cuuint32_t box_dim[4] = {1, 1, 32, 32};  // 在H和W维度上分块

// 元素步长（连续访问）
cuuint32_t element_strides[4] = {1, 1, 1, 1};

// Swizzle模式（避免bank conflict）
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B;

// L2 Promotion（提高缓存命中率）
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
    // 错误处理
    printf("Failed to create tensor map\n");
}
```

**阶段2：传递给Kernel**

创建好Tensor Map后，需要将它传递给kernel。Tensor Map必须作为`__grid_constant__`参数传递：

```cuda
__global__ void __grid_constant__ my_kernel(
    CUtensorMap tensor_map,  // 必须是__grid_constant__
    float *output,
    int N
) {
    // kernel代码...
}
```

`__grid_constant__`是一个特殊的参数修饰符，表示这个参数在整个Grid中是常量。这使得硬件可以对Tensor Map进行优化（如缓存）。

启动kernel时，直接传递Tensor Map对象：

```c
dim3 grid(4, 4);
dim3 block(32, 32);

my_kernel<<<grid, block>>>(tensor_map, d_output, N);
```

**阶段3：设备端使用**

在设备端，使用Tensor Map进行TMA操作。最常见的操作是`cuda::memcpy_async`：

```cuda
__global__ void __grid_constant__ my_kernel(
    CUtensorMap tensor_map,
    float *output,
    int N
) {
    __shared__ float tile[32][32];
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;

    // 初始化barrier
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        init(&barrier, blockDim.x * blockDim.y);
    }
    __syncthreads();

    // 计算tile坐标
    int tile_coords[4] = {
        blockIdx.z,              // N维度
        blockIdx.w,              // C维度
        blockIdx.y,              // H维度的tile索引
        blockIdx.x               // W维度的tile索引
    };

    // 发起TMA加载（只有一个线程）
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            tile,
            tensor_map,
            tile_coords,
            barrier
        );
    }

    // 等待数据加载完成
    barrier.arrive_and_wait();

    // 使用数据进行计算...
    float value = tile[threadIdx.y][threadIdx.x];
    // ...
}
```

**阶段4：生命周期管理**

Tensor Map的生命周期管理相对简单：

1. **创建**：在主机端使用`cuTensorMapEncodeTiled`创建
2. **使用**：在kernel中使用，可以多次使用同一个Tensor Map
3. **销毁**：Tensor Map是一个值类型（struct），不需要显式销毁

但是，需要注意以下几点：

- **全局内存的生命周期**：Tensor Map指向的全局内存必须在kernel执行期间保持有效
- **Tensor Map的修改**：一旦创建，Tensor Map通常不应该被修改（虽然技术上可以）
- **多个Tensor Map**：可以为同一块内存创建多个Tensor Map，用于不同的访问模式

### 2.1.4 Tensor Map的类比：文件系统的inode

为了更好地理解Tensor Map的概念，让我们将它与文件系统中的inode（索引节点）进行类比。

**文件系统中的inode**

在Unix/Linux文件系统中，inode是一个包含文件元数据的数据结构：

```c
struct inode {
    mode_t mode;           // 文件类型和权限
    uid_t uid;             // 所有者ID
    gid_t gid;             // 组ID
    off_t size;            // 文件大小
    time_t atime;          // 最后访问时间
    time_t mtime;          // 最后修改时间
    time_t ctime;          // 最后状态改变时间
    blkcnt_t blocks;       // 分配的块数
    blksize_t blksize;     // 块大小
    dev_t dev;             // 设备ID
    ino_t ino;             // inode编号
    nlink_t nlink;         // 硬链接数
    // ... 以及指向数据块的指针
};
```

当我们访问一个文件时，文件系统首先查找inode，获取文件的元数据，然后根据这些元数据找到实际的数据块。

**Tensor Map与inode的相似性**

Tensor Map与inode有着惊人的相似性：

| 特性 | inode | Tensor Map |
|------|-------|------------|
| **元数据容器** | 包含文件的元数据 | 包含张量的元数据 |
| **数据位置** | 指向数据块的位置 | 指向全局内存的地址 |
| **大小信息** | 文件大小 | 张量维度 |
| **布局信息** | 块大小、块数量 | 步长、Box维度 |
| **访问优化** | 预读、缓存策略 | L2 Promotion、Swizzle |
| **创建时机** | 创建文件时 | 主机端创建 |
| **使用方式** | 通过文件名引用 | 作为kernel参数传递 |
| **生命周期** | 文件存在期间 | kernel执行期间 |

**类比的深层含义**

这个类比揭示了Tensor Map的深层设计哲学：

1. **分离关注点**：
   - inode将文件的元数据与数据分离
   - Tensor Map将张量的布局信息与数据分离

2. **抽象层次**：
   - 文件名是对inode的高级抽象
   - Tensor Map是对内存指针的高级抽象

3. **性能优化**：
   - 文件系统可以缓存inode，加速访问
   - TMA硬件可以缓存Tensor Map，优化地址计算

4. **灵活性**：
   - 同一个文件可以有多个文件名（硬链接）
   - 同一块内存可以有多个Tensor Map（不同的访问模式）

**类比的局限性**

当然，这个类比也有其局限性：

- inode是持久化的（存储在磁盘上），而Tensor Map是临时的（只在kernel执行期间有效）
- inode可以被修改（如改变权限），而Tensor Map通常是不可变的
- inode的访问是通过文件系统API，而Tensor Map的访问是通过硬件

但总的来说，这个类比帮助我们理解Tensor Map的本质：**它是一个描述数据布局的元数据对象，使得硬件可以高效地访问多维数据**。

## 2.2 不同维度的Tensor Map

TMA支持1D到5D的张量，每个维度都有其特点和使用场景。本节将详细探讨不同维度的Tensor Map，包括它们的创建方法、使用场景和性能特征。

### 2.2.1 一维Tensor Map：最简单的情况

一维Tensor Map是最简单的情况，用于处理连续的一维数组。虽然简单，但它仍然展示了TMA的核心优势。

**创建一维Tensor Map**

```c
// 假设我们有一个包含1024个float的一维数组
int N = 1024;
float *d_array;
cudaMalloc(&d_array, N * sizeof(float));

// 创建Tensor Map
CUtensorMap tensor_map;

cuuint64_t global_dim[1] = {N};
cuuint64_t global_strides[1] = {sizeof(float)};
cuuint32_t box_dim[1] = {128};  // 每次传输128个元素
cuuint32_t element_strides[1] = {1};

cuTensorMapEncodeTiled(
    &tensor_map,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    1,  // rank = 1
    (void*)d_array,
    global_dim,
    global_strides,
    box_dim,
    element_strides,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_NONE,  // 1D通常不需要swizzle
    CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
```

**使用一维Tensor Map**

```cuda
__global__ void __grid_constant__ process_1d(
    CUtensorMap tensor_map,
    float *output
) {
    __shared__ float tile[128];
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;

    if (threadIdx.x == 0) {
        init(&barrier, blockDim.x);
    }
    __syncthreads();

    // Tile坐标（只有一个维度）
    int tile_coords[1] = {blockIdx.x};

    // 加载数据
    if (threadIdx.x == 0) {
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            tile,
            tensor_map,
            tile_coords,
            barrier
        );
    }

    barrier.arrive_and_wait();

    // 处理数据
    if (threadIdx.x < 128) {
        float value = tile[threadIdx.x];
        output[blockIdx.x * 128 + threadIdx.x] = value * 2.0f;
    }
}
```

**一维Tensor Map的特点**

1. **简单性**：
   - 只有一个维度，地址计算最简单
   - 不需要考虑复杂的内存布局

2. **性能**：
   - 对于连续访问，性能接近理论峰值
   - 不需要Swizzle（因为没有bank conflict的问题）

3. **使用场景**：
   - 向量操作（向量加法、点积等）
   - 一维卷积
   - 序列处理（如RNN的输入）

**一维vs传统方法的对比**

对于一维数组，TMA的优势可能不如多维数组明显，但仍然有其价值：

| 特性 | 传统方法 | TMA（1D） |
|------|---------|----------|
| 寄存器使用 | 每个线程需要缓冲 | 零 |
| 线程参与 | 所有线程 | 单线程发起 |
| 代码复杂度 | 简单 | 稍复杂（需要Tensor Map） |
| 性能 | 基准 | 相近或稍好 |

对于一维数组，TMA的主要优势在于：
- 减少寄存器压力
- 支持Warp专业化
- 统一的编程模型（与多维情况一致）


### 2.2.2 二维Tensor Map：矩阵的世界

二维Tensor Map是最常用的情况之一，用于处理矩阵。矩阵在科学计算、图形学、深度学习中无处不在，因此理解二维Tensor Map至关重要。

**矩阵的内存布局**

矩阵是一个二维数组，但在内存中必须以一维方式存储。有两种主要的布局方式：

1. **Row-Major（行主序）**：C/C++/CUDA的默认方式
   ```
   矩阵：
   [0, 1, 2]
   [3, 4, 5]

   内存：[0, 1, 2, 3, 4, 5]

   元素[i][j]的地址 = base + i * width + j
   ```

2. **Column-Major（列主序）**：Fortran/MATLAB的默认方式
   ```
   矩阵：
   [0, 1, 2]
   [3, 4, 5]

   内存：[0, 3, 1, 4, 2, 5]

   元素[i][j]的地址 = base + j * height + i
   ```

**创建Row-Major的二维Tensor Map**

让我们创建一个用于128×128矩阵的Tensor Map，采用Row-Major布局：

```c
// 矩阵参数
int height = 128;
int width = 128;
size_t element_size = sizeof(float);

// 分配全局内存
float *d_matrix;
cudaMalloc(&d_matrix, height * width * element_size);

// 创建Tensor Map
CUtensorMap tensor_map;

// 维度（从外到内：height, width）
cuuint64_t global_dim[2] = {height, width};

// 步长（Row-Major）
cuuint64_t global_strides[2];
global_strides[1] = element_size;           // width维度：1个元素
global_strides[0] = width * element_size;   // height维度：1行

// Box维度（每次传输32×32的tile）
cuuint32_t box_dim[2] = {32, 32};

// 元素步长（连续访问）
cuuint32_t element_strides[2] = {1, 1};

// 创建Tensor Map
cuTensorMapEncodeTiled(
    &tensor_map,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    2,  // rank = 2
    (void*)d_matrix,
    global_dim,
    global_strides,
    box_dim,
    element_strides,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,  // 避免bank conflict
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
```

**创建Column-Major的二维Tensor Map**

如果矩阵是Column-Major布局，只需要修改步长：

```c
// 步长（Column-Major）
cuuint64_t global_strides[2];
global_strides[0] = element_size;           // height维度：1个元素
global_strides[1] = height * element_size;  // width维度：1列
```

注意步长的顺序与Row-Major相反。这就是Tensor Map的强大之处：**相同的kernel代码可以处理不同的内存布局，只需要修改Tensor Map**。

**使用二维Tensor Map：矩阵转置**

让我们通过一个矩阵转置的例子来理解如何使用二维Tensor Map：

```cuda
__global__ void __grid_constant__ matrix_transpose(
    CUtensorMap input_map,   // 输入矩阵的Tensor Map
    CUtensorMap output_map,  // 输出矩阵的Tensor Map
    int height,
    int width
) {
    // 分配Shared Memory用于输入和输出tile
    __shared__ float input_tile[32][32];
    __shared__ float output_tile[32][32];

    // 创建barrier
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        init(&barrier, blockDim.x * blockDim.y);
    }
    __syncthreads();

    // 计算tile坐标
    int tile_row = blockIdx.y;
    int tile_col = blockIdx.x;

    // 输入tile的坐标（row, col）
    int input_coords[2] = {tile_row, tile_col};

    // 加载输入tile
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            input_tile,
            input_map,
            input_coords,
            barrier
        );
    }

    barrier.arrive_and_wait();

    // 转置：output_tile[j][i] = input_tile[i][j]
    output_tile[threadIdx.x][threadIdx.y] = input_tile[threadIdx.y][threadIdx.x];

    __syncthreads();

    // 输出tile的坐标（注意：行列互换）
    int output_coords[2] = {tile_col, tile_row};

    // 存储输出tile
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            output_map,
            output_tile,
            output_coords,
            barrier
        );
    }

    barrier.arrive_and_wait();
}
```

这个矩阵转置的实现展示了TMA的几个关键特性：

1. **简洁的地址计算**：只需要提供tile坐标`[tile_row, tile_col]`，硬件自动计算所有元素的地址
2. **对称的读写**：使用相同的API进行读取（load）和写入（store）
3. **高效的转置**：在Shared Memory中进行转置，避免了全局内存的非合并访问

**二维Tensor Map的性能考虑**

使用二维Tensor Map时，有几个性能考虑：

1. **Tile大小的选择**：
   - 太小：TMA发起开销占比高
   - 太大：Shared Memory不足
   - 推荐：32×32或64×64（取决于数据类型）

2. **Swizzle的重要性**：
   - 对于二维数据，Swizzle可以显著减少bank conflict
   - 推荐使用`CU_TENSOR_MAP_SWIZZLE_128B`

3. **内存对齐**：
   - 确保矩阵的宽度是16字节的倍数（对于FP32，即4个元素）
   - 这可以提高内存访问效率

**二维Tensor Map的应用场景**

二维Tensor Map在以下场景中特别有用：

1. **矩阵运算**：
   - 矩阵乘法（GEMM）
   - 矩阵转置
   - 矩阵加法/减法

2. **图像处理**：
   - 图像滤波
   - 图像变换
   - 特征提取

3. **科学计算**：
   - 偏微分方程求解
   - 有限元分析
   - 信号处理

### 2.2.3 三维Tensor Map：卷积的利器

三维Tensor Map用于处理三维张量，这在深度学习的卷积操作中非常常见。一个典型的三维张量是卷积层的特征图：[Channel, Height, Width]。

**三维张量的内存布局**

三维张量有多种可能的内存布局。最常见的是CHW（Channel-Height-Width）布局：

```
逻辑结构：[C, H, W]

内存布局（CHW）：
[Channel 0的所有H×W数据] [Channel 1的所有H×W数据] ...

元素[c][h][w]的地址 = base + c * (H * W) + h * W + w
```

**创建三维Tensor Map**

让我们创建一个用于[64, 128, 128]张量的Tensor Map（64个通道，每个通道128×128）：

```c
// 张量参数
int C = 64;   // 通道数
int H = 128;  // 高度
int W = 128;  // 宽度
size_t element_size = sizeof(float);

// 分配全局内存
float *d_tensor;
cudaMalloc(&d_tensor, C * H * W * element_size);

// 创建Tensor Map
CUtensorMap tensor_map;

// 维度（从外到内：C, H, W）
cuuint64_t global_dim[3] = {C, H, W};

// 步长（CHW布局）
cuuint64_t global_strides[3];
global_strides[2] = element_size;           // W维度：1个元素
global_strides[1] = W * element_size;       // H维度：1行
global_strides[0] = H * W * element_size;   // C维度：1个通道

// Box维度（每次传输1×32×32的tile）
cuuint32_t box_dim[3] = {1, 32, 32};

// 元素步长
cuuint32_t element_strides[3] = {1, 1, 1};

// 创建Tensor Map
cuTensorMapEncodeTiled(
    &tensor_map,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    3,  // rank = 3
    (void*)d_tensor,
    global_dim,
    global_strides,
    box_dim,
    element_strides,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
```

**使用三维Tensor Map：卷积特征图处理**

让我们通过一个简单的特征图处理例子来理解三维Tensor Map的使用：

```cuda
__global__ void __grid_constant__ process_feature_map(
    CUtensorMap input_map,
    float *output,
    int C, int H, int W
) {
    // Shared Memory用于存储一个tile
    __shared__ float tile[1][32][32];  // [C, H, W]

    // 创建barrier
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        init(&barrier, blockDim.x * blockDim.y);
    }
    __syncthreads();

    // 计算tile坐标
    int tile_c = blockIdx.z;        // 通道索引
    int tile_h = blockIdx.y;        // H维度的tile索引
    int tile_w = blockIdx.x;        // W维度的tile索引

    // Tile坐标（3D）
    int tile_coords[3] = {tile_c, tile_h, tile_w};

    // 加载tile
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            tile,
            input_map,
            tile_coords,
            barrier
        );
    }

    barrier.arrive_and_wait();

    // 处理数据（例如：ReLU激活）
    float value = tile[0][threadIdx.y][threadIdx.x];
    value = fmaxf(value, 0.0f);  // ReLU

    // 计算输出位置
    int out_c = tile_c;
    int out_h = tile_h * 32 + threadIdx.y;
    int out_w = tile_w * 32 + threadIdx.x;

    if (out_h < H && out_w < W) {
        int out_idx = out_c * (H * W) + out_h * W + out_w;
        output[out_idx] = value;
    }
}
```

**三维Tensor Map的高级用法：多通道处理**

在某些情况下，我们可能希望一次处理多个通道。可以通过调整Box维度来实现：

```c
// Box维度（每次传输4×32×32的tile，即4个通道）
cuuint32_t box_dim[3] = {4, 32, 32};
```

相应的Shared Memory也需要调整：

```cuda
__shared__ float tile[4][32][32];  // 4个通道
```

这种方法可以提高数据重用率，特别是在需要跨通道操作时（如批归一化）。

**三维Tensor Map的性能优化**

1. **通道维度的处理**：
   - 如果通道数较少（如RGB图像的3个通道），可以一次加载所有通道
   - 如果通道数较多（如深度学习中的64、128个通道），分批处理

2. **空间维度的Tiling**：
   - H和W维度通常使用32×32或64×64的tile
   - 这与Warp大小（32）和Shared Memory的bank数量（32）匹配

3. **内存访问模式**：
   - CHW布局对于卷积操作友好（同一通道的数据连续）
   - HWC布局对于某些硬件更友好（如移动GPU）

### 2.2.4 四维和五维Tensor Map：深度学习的标配

四维和五维Tensor Map在深度学习中非常常见，用于处理批量数据和高维特征。

**四维Tensor Map：NCHW布局**

四维张量的典型形状是[Batch, Channel, Height, Width]，即NCHW布局：

```c
// 张量参数
int N = 32;   // Batch size
int C = 64;   // 通道数
int H = 128;  // 高度
int W = 128;  // 宽度

// 维度
cuuint64_t global_dim[4] = {N, C, H, W};

// 步长（NCHW布局）
cuuint64_t global_strides[4];
global_strides[3] = sizeof(float);                    // W
global_strides[2] = W * sizeof(float);                // H
global_strides[1] = H * W * sizeof(float);            // C
global_strides[0] = C * H * W * sizeof(float);        // N

// Box维度（每次传输1×1×32×32）
cuuint32_t box_dim[4] = {1, 1, 32, 32};
```

**四维Tensor Map：NHWC布局**

NHWC布局将通道维度放在最内层，这在某些框架（如TensorFlow）中是默认布局：

```c
// 步长（NHWC布局）
cuuint64_t global_strides[4];
global_strides[3] = sizeof(float);                    // C
global_strides[2] = C * sizeof(float);                // W
global_strides[1] = W * C * sizeof(float);            // H
global_strides[0] = H * W * C * sizeof(float);        // N
```

注意，虽然步长不同，但维度的逻辑顺序仍然是[N, C, H, W]。Tensor Map通过步长来描述实际的内存布局。

**五维Tensor Map：3D卷积**

五维张量用于3D卷积，形状是[Batch, Channel, Depth, Height, Width]：

```c
// 张量参数
int N = 16;   // Batch size
int C = 32;   // 通道数
int D = 64;   // 深度
int H = 64;   // 高度
int W = 64;   // 宽度

// 维度
cuuint64_t global_dim[5] = {N, C, D, H, W};

// 步长（NCDHW布局）
cuuint64_t global_strides[5];
global_strides[4] = sizeof(float);                        // W
global_strides[3] = W * sizeof(float);                    // H
global_strides[2] = H * W * sizeof(float);                // D
global_strides[1] = D * H * W * sizeof(float);            // C
global_strides[0] = C * D * H * W * sizeof(float);        // N

// Box维度（每次传输1×1×16×16×16）
cuuint32_t box_dim[5] = {1, 1, 16, 16, 16};
```

**高维Tensor Map的使用示例**

```cuda
__global__ void __grid_constant__ process_4d_tensor(
    CUtensorMap input_map,
    float *output,
    int N, int C, int H, int W
) {
    __shared__ float tile[1][1][32][32];  // [N, C, H, W]
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        init(&barrier, blockDim.x * blockDim.y);
    }
    __syncthreads();

    // 4D tile坐标
    int tile_coords[4] = {
        blockIdx.w,  // N维度（需要4D grid）
        blockIdx.z,  // C维度
        blockIdx.y,  // H维度
        blockIdx.x   // W维度
    };

    // 加载tile
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        cuda::memcpy_async(
            cooperative_groups::this_thread_block(),
            tile,
            input_map,
            tile_coords,
            barrier
        );
    }

    barrier.arrive_and_wait();

    // 处理数据...
    float value = tile[0][0][threadIdx.y][threadIdx.x];
    // ...
}
```

**高维Tensor Map的性能考虑**

1. **维度的选择**：
   - 通常只在空间维度（H, W, D）上进行tiling
   - Batch和Channel维度通常设置为1（每次处理一个）

2. **Box大小的限制**：
   - Box的总大小（所有维度的乘积）不能超过硬件限制
   - 对于Hopper，单次TMA操作的最大数据量是256 KB

3. **Grid维度的限制**：
   - CUDA的Grid最多支持3个维度
   - 对于4D和5D张量，需要将某些维度合并到Grid的维度中

**不同维度Tensor Map的对比**

| 维度 | 典型应用 | Box大小建议 | 复杂度 | 性能 |
|------|---------|------------|--------|------|
| 1D | 向量操作 | 128-256 | 低 | 高 |
| 2D | 矩阵运算 | 32×32, 64×64 | 中 | 高 |
| 3D | 卷积特征图 | 1×32×32 | 中 | 高 |
| 4D | 批量卷积 | 1×1×32×32 | 高 | 中-高 |
| 5D | 3D卷积 | 1×1×16×16×16 | 很高 | 中 |

从这个对比可以看出，随着维度的增加，复杂度增加，但TMA的优势也更加明显（因为地址计算更复杂）。


## 2.3 Swizzle模式详解：避免Bank Conflict的利器

Swizzle是Tensor Map的一个高级特性，用于优化Shared Memory的访问模式，避免bank conflict。理解Swizzle对于充分发挥TMA的性能至关重要。

### 2.3.1 Bank Conflict的本质问题

在深入Swizzle之前，我们需要先理解bank conflict这个问题。

**Shared Memory的Bank结构**

Shared Memory在物理上被组织成多个bank（银行）。在Hopper架构中，Shared Memory有32个bank，每个bank的宽度是4字节（32位）。

```
Shared Memory的Bank结构：
Bank 0: [地址0, 地址32, 地址64, 地址96, ...]
Bank 1: [地址4, 地址36, 地址68, 地址100, ...]
Bank 2: [地址8, 地址40, 地址72, 地址104, ...]
...
Bank 31: [地址124, 地址156, 地址188, 地址220, ...]
```

地址到bank的映射公式是：
```
bank_id = (address / 4) % 32
```

**Bank Conflict的发生**

当一个warp（32个线程）同时访问Shared Memory时，如果多个线程访问同一个bank的不同地址，就会发生bank conflict。

例如，考虑以下访问模式：

```cuda
__shared__ float data[32][32];

// 访问模式1：每个线程访问同一列的不同行
float value = data[threadIdx.x][0];  // 所有线程访问列0
```

在这个例子中：
- Thread 0访问`data[0][0]`，地址 = 0，bank = 0
- Thread 1访问`data[1][0]`，地址 = 128（假设每行32个float），bank = 0
- Thread 2访问`data[2][0]`，地址 = 256，bank = 0
- ...

所有32个线程都访问bank 0的不同地址，这导致了32-way bank conflict！硬件必须将这32次访问串行化，性能降低32倍。

**无Bank Conflict的访问模式**

相反，如果访问模式是：

```cuda
// 访问模式2：每个线程访问同一行的不同列
float value = data[0][threadIdx.x];  // 所有线程访问行0
```

现在：
- Thread 0访问`data[0][0]`，地址 = 0，bank = 0
- Thread 1访问`data[0][1]`，地址 = 4，bank = 1
- Thread 2访问`data[0][2]`，地址 = 8，bank = 2
- ...
- Thread 31访问`data[0][31]`，地址 = 124，bank = 31

每个线程访问不同的bank，没有bank conflict，所有访问可以并行完成！

**矩阵转置中的Bank Conflict**

Bank conflict在矩阵转置等操作中特别常见。考虑一个简单的矩阵转置：

```cuda
__shared__ float tile[32][32];

// 加载：无bank conflict（每个线程访问不同列）
tile[threadIdx.y][threadIdx.x] = input[...];

__syncthreads();

// 转置写入：有bank conflict！（每个线程访问不同行的同一列）
output[...] = tile[threadIdx.x][threadIdx.y];
```

在转置写入时，warp内的线程访问`tile[0][threadIdx.y]`, `tile[1][threadIdx.y]`, ..., `tile[31][threadIdx.y]`，这些地址都映射到同一个bank，导致32-way bank conflict。

### 2.3.2 Swizzle的工作原理

Swizzle通过重新排列地址，打破了地址到bank的规则映射，从而避免bank conflict。

**Swizzle的基本思想**

Swizzle的基本思想是：对地址进行XOR（异或）操作，使得原本映射到同一bank的地址分散到不同的bank。

具体来说，Swizzle会将地址的某些位进行XOR：

```
原始地址：[... | row_bits | col_bits]
Swizzled地址：[... | row_bits XOR col_bits | col_bits]
```

通过这种方式，即使row不同但col相同的地址，也会映射到不同的bank。

**Swizzle模式**

TMA支持几种Swizzle模式：

1. **SWIZZLE_NONE**：不进行Swizzle
2. **SWIZZLE_32B**：对32字节（8个float）进行Swizzle
3. **SWIZZLE_64B**：对64字节（16个float）进行Swizzle
4. **SWIZZLE_128B**：对128字节（32个float）进行Swizzle

不同的Swizzle模式适用于不同的tile大小。一般规则是：
- 对于32×32的tile（FP32），使用SWIZZLE_128B
- 对于16×16的tile（FP32），使用SWIZZLE_64B
- 对于8×8的tile（FP32），使用SWIZZLE_32B

**Swizzle的数学原理**

让我们以SWIZZLE_128B为例，详细了解Swizzle的数学原理。

对于一个32×32的float矩阵（每行128字节），地址计算如下：

```
原始地址 = base + row * 128 + col * 4

地址的二进制表示：
[... | row[4:0] | 0 | col[4:0] | 00]
      \_______/     \_______/
       5 bits        5 bits
```

SWIZZLE_128B会对row的低5位和col的低5位进行XOR：

```
swizzled_address = base + (row XOR col) * 128 + col * 4

或者更准确地说：
swizzled_row = row XOR (col >> 2)  // col除以4（因为每个float是4字节）
swizzled_address = base + swizzled_row * 128 + col * 4
```

这样，即使多个线程访问同一列（col相同）的不同行（row不同），由于XOR操作，它们会映射到不同的bank。

**Swizzle的效果示例**

让我们通过一个具体的例子来理解Swizzle的效果。考虑访问`tile[threadIdx.x][0]`（所有线程访问列0）：

**不使用Swizzle**：
```
Thread 0: tile[0][0], address = 0,   bank = 0
Thread 1: tile[1][0], address = 128, bank = 0
Thread 2: tile[2][0], address = 256, bank = 0
...
→ 32-way bank conflict
```

**使用SWIZZLE_128B**：
```
Thread 0: tile[0][0], swizzled_row = 0 XOR 0 = 0,  address = 0,   bank = 0
Thread 1: tile[1][0], swizzled_row = 1 XOR 0 = 1,  address = 128, bank = 0
Thread 2: tile[2][0], swizzled_row = 2 XOR 0 = 2,  address = 256, bank = 0
...
```

等等，这看起来还是有bank conflict！这是因为列0的col >> 2 = 0，XOR 0不改变row。

但是，如果访问列4（col = 4，col >> 2 = 1）：
```
Thread 0: tile[0][4], swizzled_row = 0 XOR 1 = 1,  address = 128 + 16, bank = 4
Thread 1: tile[1][4], swizzled_row = 1 XOR 1 = 0,  address = 0 + 16,   bank = 4
Thread 2: tile[2][4], swizzled_row = 2 XOR 1 = 3,  address = 384 + 16, bank = 4
...
```

仍然有bank conflict。实际上，Swizzle并不能完全消除所有情况下的bank conflict，但它可以显著减少bank conflict的发生频率，特别是在典型的访问模式下。

### 2.3.3 Swizzle在TMA中的应用

在TMA中，Swizzle是在数据传输过程中自动应用的。程序员只需要在创建Tensor Map时指定Swizzle模式，硬件会自动处理地址重排。

**创建带Swizzle的Tensor Map**

```c
cuTensorMapEncodeTiled(
    &tensor_map,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    2,  // 2D矩阵
    (void*)d_matrix,
    global_dim,
    global_strides,
    box_dim,
    element_strides,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,  // 使用128B Swizzle
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
```

**Swizzle的透明性**

Swizzle对程序员是透明的。在kernel代码中，访问Shared Memory的方式与不使用Swizzle时完全相同：

```cuda
__shared__ float tile[32][32];

// 访问方式不变
float value = tile[threadIdx.y][threadIdx.x];
```

硬件会自动应用Swizzle，将逻辑地址转换为物理地址。

**Swizzle的性能影响**

使用Swizzle可以显著提高性能，特别是在有大量非合并访问的情况下。根据NVIDIA的测试：

- 矩阵转置：使用Swizzle后性能提升约2-3倍
- GEMM：使用Swizzle后性能提升约10-20%
- 卷积：使用Swizzle后性能提升约5-15%

具体的性能提升取决于访问模式和数据大小。

### 2.3.4 选择合适的Swizzle模式

选择合适的Swizzle模式对于性能至关重要。以下是一些指导原则：

**根据Tile大小选择**

| Tile大小（FP32） | 每行字节数 | 推荐Swizzle模式 |
|-----------------|-----------|----------------|
| 8×8 | 32 bytes | SWIZZLE_32B |
| 16×16 | 64 bytes | SWIZZLE_64B |
| 32×32 | 128 bytes | SWIZZLE_128B |
| 64×64 | 256 bytes | SWIZZLE_128B |

**根据数据类型选择**

对于不同的数据类型，Tile大小和Swizzle模式的对应关系会有所不同：

| 数据类型 | Tile大小 | 每行字节数 | 推荐Swizzle模式 |
|---------|---------|-----------|----------------|
| FP32 | 32×32 | 128 bytes | SWIZZLE_128B |
| FP16 | 32×32 | 64 bytes | SWIZZLE_64B |
| FP16 | 64×64 | 128 bytes | SWIZZLE_128B |
| INT8 | 32×32 | 32 bytes | SWIZZLE_32B |
| INT8 | 64×64 | 64 bytes | SWIZZLE_64B |

**根据访问模式选择**

如果访问模式主要是行优先（row-major），Swizzle的效果可能不明显。但如果有大量的列访问或转置操作，Swizzle可以带来显著的性能提升。

**实验验证**

最好的方法是通过实验来验证Swizzle的效果。可以尝试不同的Swizzle模式，测量性能，选择最优的配置。

## 2.4 Tensor Map的高级特性

除了Swizzle，Tensor Map还有一些其他的高级特性，用于进一步优化性能和简化编程。

### 2.4.1 L2 Promotion：提高缓存命中率

L2 Promotion是一个缓存提示，告诉硬件将数据优先保留在L2 Cache中。这对于重复访问的数据特别有用。

**L2 Cache的角色**

在Hopper架构中，L2 Cache是一个50 MB的全局缓存，所有SM共享。当数据从全局内存加载时，它会先经过L2 Cache。如果数据在L2 Cache中，访问延迟约为200周期；如果不在，需要访问HBM，延迟约为400周期。

**L2 Promotion的工作原理**

L2 Promotion通过设置缓存策略，提示硬件将数据保留在L2 Cache中更长时间。这可以提高重复访问的性能。

TMA支持几种L2 Promotion模式：

```c
typedef enum CUtensorMapL2promotion_enum {
    CU_TENSOR_MAP_L2_PROMOTION_NONE = 0,      // 不提升
    CU_TENSOR_MAP_L2_PROMOTION_L2_64B = 1,    // 提升64字节
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2,   // 提升128字节
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B = 3    // 提升256字节
} CUtensorMapL2promotion;
```

**何时使用L2 Promotion**

L2 Promotion适用于以下场景：

1. **数据被多次访问**：
   - 例如，在GEMM中，A和B的tile可能被多个输出tile重用
   - 使用L2 Promotion可以提高重用时的性能

2. **数据被多个kernel访问**：
   - 如果数据在多个kernel之间共享
   - L2 Promotion可以避免重复的HBM访问

3. **数据大小适中**：
   - 太小的数据不需要L2 Promotion（已经在L1中）
   - 太大的数据可能会污染L2 Cache

**L2 Promotion的性能影响**

根据NVIDIA的测试，在数据重用率高的场景下，L2 Promotion可以带来10-30%的性能提升。但在数据只访问一次的场景下，L2 Promotion可能没有效果，甚至可能略微降低性能（因为污染了L2 Cache）。

**使用L2 Promotion**

```c
cuTensorMapEncodeTiled(
    &tensor_map,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    2,
    (void*)d_matrix,
    global_dim,
    global_strides,
    box_dim,
    element_strides,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,  // 使用L2 Promotion
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
```

### 2.4.2 Out-of-Bounds Fill：简化边界处理

Out-of-Bounds (OOB) Fill是一个方便的特性，用于处理访问超出张量边界的情况。

**边界处理的挑战**

在处理图像或张量时，经常需要处理边界情况。例如，在卷积操作中，边界像素可能需要padding。传统的做法是在kernel中添加边界检查：

```cuda
if (row < height && col < width) {
    value = input[row * width + col];
} else {
    value = 0.0f;  // padding
}
```

这种边界检查会导致warp divergence，降低性能。

**OOB Fill的解决方案**

OOB Fill允许在Tensor Map中指定越界访问的填充值。当TMA访问超出张量边界的地址时，硬件会自动返回填充值，而不需要软件进行边界检查。

TMA支持的OOB Fill模式：

```c
typedef enum CUtensorMapFloatOOBfill_enum {
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA = 1
} CUtensorMapFloatOOBfill;
```

`CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA`模式会将越界访问填充为NaN（对于浮点数）或0（对于整数）。

**使用OOB Fill**

```c
cuTensorMapEncodeTiled(
    &tensor_map,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    2,
    (void*)d_matrix,
    global_dim,
    global_strides,
    box_dim,
    element_strides,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA  // 使用OOB Fill
);
```

**OOB Fill的应用场景**

OOB Fill特别适用于：

1. **卷积操作**：
   - 边界padding可以自动处理
   - 不需要在kernel中添加边界检查

2. **图像处理**：
   - 边界像素的处理更简单
   - 避免了warp divergence

3. **不规则数据**：
   - 当tile大小不能整除张量大小时
   - 自动填充边界

### 2.4.3 Interleave模式：特殊的内存布局

Interleave模式用于处理特殊的交错内存布局。这是一个较少使用的高级特性。

**Interleave的概念**

Interleave是指数据以交错的方式存储。例如，RGB图像可能以RGBRGBRGB...的方式存储，而不是RRR...GGG...BBB...。

TMA支持的Interleave模式：

```c
typedef enum CUtensorMapInterleave_enum {
    CU_TENSOR_MAP_INTERLEAVE_NONE = 0,
    CU_TENSOR_MAP_INTERLEAVE_16B = 1,
    CU_TENSOR_MAP_INTERLEAVE_32B = 2
} CUtensorMapInterleave;
```

**何时使用Interleave**

Interleave模式主要用于：

1. **特殊的硬件格式**：
   - 某些硬件（如视频编解码器）使用交错格式
   - TMA可以直接处理这种格式

2. **优化内存访问**：
   - 在某些情况下，交错格式可以提高内存访问效率

在大多数情况下，使用`CU_TENSOR_MAP_INTERLEAVE_NONE`即可。

## 2.5 本节总结

通过本节的学习，我们深入理解了Tensor Map的方方面面。让我们回顾一下关键要点：

**Tensor Map的概念模型**：
- Tensor Map是描述多维张量布局的元数据对象
- 它包含基地址、维度、步长、数据类型等10个组成部分
- Tensor Map的生命周期：主机端创建 → 传递给kernel → 设备端使用
- Tensor Map类似于文件系统的inode

**不同维度的Tensor Map**：
- 1D：最简单，用于向量操作
- 2D：用于矩阵运算，支持Row-Major和Column-Major
- 3D：用于卷积特征图，支持CHW等布局
- 4D/5D：用于批量数据和高维特征，支持NCHW、NHWC等布局

**Swizzle模式**：
- Swizzle用于避免Shared Memory的bank conflict
- 通过XOR操作重排地址
- 根据tile大小选择合适的Swizzle模式（32B/64B/128B）
- 可以带来2-3倍的性能提升（在某些场景下）

**高级特性**：
- L2 Promotion：提高缓存命中率，适用于重复访问的数据
- OOB Fill：简化边界处理，避免warp divergence
- Interleave：处理特殊的交错内存布局

在下一节中，我们将学习如何使用TMA的编程接口，包括主机端的Tensor Map创建API和设备端的TMA复制API，以及完整的同步机制。





