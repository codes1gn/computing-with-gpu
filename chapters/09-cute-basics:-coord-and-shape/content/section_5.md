# 5. 实战案例

本节通过几个实际案例，展示如何使用 Coord 和 Shape 解决实际的 GPU 编程问题，并对比 CuTe 与传统 CUDA 的差异。

## 5.1 使用 Coord 和 Shape 描述矩阵

### 案例：矩阵转置

矩阵转置是一个经典的 GPU 编程问题。让我们看看如何使用 CuTe 的 Coord 和 Shape 来实现。

**问题定义：**
- 输入：一个 MxN 的矩阵 A（行主序）
- 输出：一个 NxM 的矩阵 B（行主序），其中 B[j][i] = A[i][j]

**传统 CUDA 实现：**

```cuda
__global__ void transpose_cuda(
    const float* A, float* B,
    int M, int N
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < M && j < N) {
        // 手动计算索引
        int idx_A = i * N + j;  // A[i][j]
        int idx_B = j * M + i;  // B[j][i]
        B[idx_B] = A[idx_A];
    }
}
```

问题：
- 索引计算容易出错
- 布局信息（行主序）隐含在代码中
- 难以修改为其他布局
- 没有类型检查

**CuTe 实现（概念版）：**

```cpp
#include <cute/tensor.hpp>

using namespace cute;

__global__ void transpose_cute(
    const float* A_ptr, float* B_ptr,
    int M, int N
) {
    // 定义输入矩阵的 Layout（MxN，行主序）
    auto layout_A = make_layout(
        make_shape(M, N),
        make_stride(N, _1{})  // 行主序：行步长=N，列步长=1
    );
    
    // 定义输出矩阵的 Layout（NxM，行主序）
    auto layout_B = make_layout(
        make_shape(N, M),
        make_stride(M, _1{})  // 行主序：行步长=M，列步长=1
    );
    
    // 创建 Tensor
    Tensor A = make_tensor(A_ptr, layout_A);
    Tensor B = make_tensor(B_ptr, layout_B);
    
    // 计算线程的坐标
    auto coord = make_coord(
        blockIdx.y * blockDim.y + threadIdx.y,
        blockIdx.x * blockDim.x + threadIdx.x
    );
    
    // 边界检查
    if (elem_less(coord, layout_A.shape())) {
        // 转置：B[j][i] = A[i][j]
        auto coord_T = make_coord(get<1>(coord), get<0>(coord));
        B(coord_T) = A(coord);
    }
}
```

CuTe 版本的优势：
- **自文档化**：Layout 明确表达了数据的组织方式
- **类型安全**：Tensor 提供类型检查
- **易于修改**：改变布局只需修改 Layout，访问代码不变
- **可读性**：`B(coord_T) = A(coord)` 清晰表达了转置操作

### 案例：分块矩阵

**问题定义：**
描述一个 128x128 的矩阵，它被分成 8x8 个 16x16 的块。

**传统 CUDA 方式：**

```cuda
// 使用宏定义
#define MATRIX_SIZE 128
#define BLOCK_SIZE 16
#define NUM_BLOCKS 8

// 访问第 (bi, bj) 块中的第 (ei, ej) 元素
int block_i = bi;
int block_j = bj;
int elem_i = ei;
int elem_j = ej;

int global_i = block_i * BLOCK_SIZE + elem_i;
int global_j = block_j * BLOCK_SIZE + elem_j;
int idx = global_i * MATRIX_SIZE + global_j;
```

问题：
- 使用宏定义，不是类型安全的
- 层次结构不明显
- 容易出错（维度混淆）

**CuTe 方式：**

```cpp
// 定义层次化 Shape
auto tile_shape = make_shape(_16{}, _16{});   // 每个块：16x16
auto grid_shape = make_shape(_8{}, _8{});     // 块网格：8x8

auto matrix_shape = make_shape(grid_shape, tile_shape);
// 结构：((_8, _8), (_16, _16))

// 定义对应的 Stride
auto tile_stride = make_stride(_128{}, _1{});  // 块内：行主序
auto grid_stride = make_stride(_2048{}, _16{}); // 块间步长

auto matrix_stride = make_stride(grid_stride, tile_stride);

// 创建 Layout
auto layout = make_layout(matrix_shape, matrix_stride);

// 访问第 (bi, bj) 块中的第 (ei, ej) 元素
auto coord = make_coord(
    make_coord(bi, bj),  // 块坐标
    make_coord(ei, ej)   // 块内坐标
);

int idx = layout(coord);  // 自动计算线性索引
```

优势：
- **层次清晰**：嵌套结构明确表达了分块关系
- **类型安全**：编译期检查
- **灵活**：易于修改块大小或布局

## 5.2 使用 Coord 和 Shape 实现多维索引

### 案例：3D 卷积的索引

**问题定义：**
在 3D 卷积中，需要访问一个 5D 张量：(Batch, Channel, Depth, Height, Width)

**传统 CUDA 实现：**

```cuda
__global__ void conv3d_cuda(
    const float* input,
    int B, int C, int D, int H, int W
) {
    int b = blockIdx.z;
    int c = blockIdx.y;
    int d = blockIdx.x / (H * W);
    int h = (blockIdx.x % (H * W)) / W;
    int w = (blockIdx.x % (H * W)) % W;
    
    if (b < B && c < C && d < D && h < H && w < W) {
        // 计算线性索引 - 容易出错！
        int idx = b * (C * D * H * W) +
                  c * (D * H * W) +
                  d * (H * W) +
                  h * W +
                  w;
        
        float value = input[idx];
        // 处理...
    }
}
```

问题：
- 索引计算复杂，容易出错
- 维度顺序隐含在代码中
- 难以修改为其他布局（如 NHWC）

**CuTe 实现：**

```cpp
__global__ void conv3d_cute(
    const float* input_ptr,
    int B, int C, int D, int H, int W
) {
    // 定义 5D Shape（BCDHW 布局）
    auto shape = make_shape(B, C, D, H, W);
    
    // 定义 Stride（行主序）
    auto stride = make_stride(
        C * D * H * W,  // Batch 步长
        D * H * W,      // Channel 步长
        H * W,          // Depth 步长
        W,              // Height 步长
        _1{}            // Width 步长
    );
    
    // 创建 Layout 和 Tensor
    auto layout = make_layout(shape, stride);
    auto input = make_tensor(input_ptr, layout);
    
    // 计算 5D 坐标
    int linear_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (linear_idx < size(shape)) {
        auto coord = idx2crd(linear_idx, shape);
        
        // 直接使用多维坐标访问
        float value = input(coord);
        // 处理...
    }
}
```

如果要改成 NHWC 布局，只需修改 Shape 和 Stride：

```cpp
// NHWC 布局：(Batch, Height, Width, Depth, Channel)
auto shape_nhwc = make_shape(B, H, W, D, C);
auto stride_nhwc = make_stride(
    H * W * D * C,  // Batch 步长
    W * D * C,      // Height 步长
    D * C,          // Width 步长
    C,              // Depth 步长
    _1{}            // Channel 步长
);
```

访问代码完全不需要改变！

### 案例：Shared Memory 的分块访问

**问题定义：**
在 GEMM kernel 中，需要将全局内存的数据加载到 Shared Memory，使用分块访问模式。

**传统 CUDA 实现：**

```cuda
__shared__ float smem[16][16];

__global__ void gemm_cuda(const float* A, int M, int N) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    // 加载数据到 shared memory
    int global_i = blockIdx.y * 16 + ty;
    int global_j = blockIdx.x * 16 + tx;
    
    if (global_i < M && global_j < N) {
        smem[ty][tx] = A[global_i * N + global_j];
    }
    __syncthreads();
    
    // 使用 shared memory
    float value = smem[ty][tx];
    // 计算...
}
```

**CuTe 实现：**

```cpp
__global__ void gemm_cute(const float* A_ptr, int M, int N) {
    // Shared memory
    __shared__ float smem_data[256];  // 16x16 = 256
    
    // 定义 Shared Memory 的 Layout
    auto smem_layout = make_layout(
        make_shape(_16{}, _16{}),
        make_stride(_16{}, _1{})  // 行主序
    );
    auto smem = make_tensor(smem_data, smem_layout);
    
    // 定义全局内存的 Layout
    auto gmem_layout = make_layout(
        make_shape(M, N),
        make_stride(N, _1{})
    );
    auto gmem = make_tensor(A_ptr, gmem_layout);
    
    // 线程坐标
    auto thread_coord = make_coord(threadIdx.y, threadIdx.x);
    
    // 全局坐标
    auto global_coord = make_coord(
        blockIdx.y * _16{} + threadIdx.y,
        blockIdx.x * _16{} + threadIdx.x
    );
    
    // 加载数据
    if (elem_less(global_coord, gmem_layout.shape())) {
        smem(thread_coord) = gmem(global_coord);
    }
    __syncthreads();
    
    // 使用数据
    float value = smem(thread_coord);
    // 计算...
}
```

优势：
- **统一接口**：Shared Memory 和 Global Memory 使用相同的 Tensor 接口
- **清晰的坐标映射**：`thread_coord` vs `global_coord`
- **易于修改布局**：改变 Stride 即可切换布局

## 5.3 CuTe vs 传统 CUDA 的代码对比

让我们通过一个完整的例子来对比两种方法。

### 场景：矩阵加法（分块处理）

**问题定义：**
- 两个 1024x1024 的矩阵 A 和 B
- 计算 C = A + B
- 使用 16x16 的线程块

**传统 CUDA 完整实现：**

```cuda
#define N 1024
#define BLOCK_SIZE 16

__global__ void matrix_add_cuda(
    const float* A,
    const float* B,
    float* C
) {
    // 计算全局索引
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 边界检查
    if (row < N && col < N) {
        // 计算线性索引
        int idx = row * N + col;
        
        // 执行加法
        C[idx] = A[idx] + B[idx];
    }
}

// 主机代码
void launch_cuda() {
    float *d_A, *d_B, *d_C;
    
    // 分配内存...
    
    // 配置 kernel
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid(
        (N + BLOCK_SIZE - 1) / BLOCK_SIZE,
        (N + BLOCK_SIZE - 1) / BLOCK_SIZE
    );
    
    // 启动 kernel
    matrix_add_cuda<<<grid, block>>>(d_A, d_B, d_C);
}
```

**CuTe 完整实现：**

```cpp
#include <cute/tensor.hpp>

using namespace cute;

__global__ void matrix_add_cute(
    const float* A_ptr,
    const float* B_ptr,
    float* C_ptr
) {
    // 定义矩阵 Layout
    auto layout = make_layout(
        make_shape(_1024{}, _1024{}),
        make_stride(_1024{}, _1{})
    );
    
    // 创建 Tensor
    auto A = make_tensor(A_ptr, layout);
    auto B = make_tensor(B_ptr, layout);
    auto C = make_tensor(C_ptr, layout);
    
    // 计算线程坐标
    auto coord = make_coord(
        blockIdx.y * blockDim.y + threadIdx.y,
        blockIdx.x * blockDim.x + threadIdx.x
    );
    
    // 边界检查和计算
    if (elem_less(coord, layout.shape())) {
        C(coord) = A(coord) + B(coord);
    }
}

// 主机代码
void launch_cute() {
    float *d_A, *d_B, *d_C;
    
    // 分配内存...
    
    // 配置 kernel
    dim3 block(16, 16);
    dim3 grid(64, 64);  // 1024/16 = 64
    
    // 启动 kernel
    matrix_add_cute<<<grid, block>>>(d_A, d_B, d_C);
}
```

### 对比总结

| 方面 | 传统 CUDA | CuTe |
|------|-----------|------|
| **索引计算** | 手动计算 `row * N + col` | `layout(coord)` 自动计算 |
| **类型安全** | 无类型检查 | 编译期类型检查 |
| **布局修改** | 需要修改所有索引计算 | 只需修改 Layout 定义 |
| **可读性** | `C[idx] = A[idx] + B[idx]` | `C(coord) = A(coord) + B(coord)` |
| **错误检测** | 运行时错误（越界、维度混淆） | 编译期错误（类型不匹配） |
| **性能** | 高效 | 同样高效（零开销抽象） |
| **维护性** | 难以维护（魔数、隐含假设） | 易于维护（自文档化） |

### 性能验证

重要的是，CuTe 的抽象是**零开销**的。让我们看看编译后的汇编代码：

**传统 CUDA 生成的 PTX（简化）：**
```ptx
mad.lo.s32 %r1, %r_row, 1024, %r_col  // idx = row * 1024 + col
mul.wide.s32 %rd1, %r1, 4              // offset = idx * sizeof(float)
ld.global.f32 %f1, [%rd_A + %rd1]      // load A[idx]
ld.global.f32 %f2, [%rd_B + %rd1]      // load B[idx]
add.f32 %f3, %f1, %f2                  // C = A + B
st.global.f32 [%rd_C + %rd1], %f3      // store C[idx]
```

**CuTe 生成的 PTX（简化）：**
```ptx
mad.lo.s32 %r1, %r_row, 1024, %r_col  // layout(coord)
mul.wide.s32 %rd1, %r1, 4              // offset
ld.global.f32 %f1, [%rd_A + %rd1]      // A(coord)
ld.global.f32 %f2, [%rd_B + %rd1]      // B(coord)
add.f32 %f3, %f1, %f2                  // add
st.global.f32 [%rd_C + %rd1], %f3      // C(coord) = ...
```

**结论**：生成的机器码完全相同！CuTe 的抽象在编译期被完全优化掉了。

## 小结

通过这些实战案例，我们看到了 CuTe 的 Coord 和 Shape 在实际应用中的优势：

1. **矩阵描述**：清晰表达数据的组织方式
2. **多维索引**：简化复杂的索引计算
3. **代码质量**：提高可读性、可维护性和类型安全性
4. **零开销**：保持与手写代码相同的性能

CuTe 不是为了替代传统 CUDA，而是提供了一个更高层次的抽象，使得复杂的 GPU 编程变得更加简单和安全。对于简单的 kernel，传统 CUDA 可能更直接；但对于复杂的内存布局和数据访问模式，CuTe 的优势就非常明显了。

在后续章节中，我们将学习 CuTe 的其他核心概念（Stride、Layout、Tensor），以及如何使用它们构建高性能的 GPU 应用。

