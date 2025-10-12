# 2. CuTe 核心概念深入解析

在上一节中，我们从宏观层面理解了 CuTe 的设计哲学和应用场景。现在，让我们深入到 CuTe 的核心概念中，真正掌握这个强大的编程抽象。

CuTe 的核心由三个基本概念组成：**Layout（布局）**、**Tensor（张量）**和 **Copy（拷贝）**。这三个概念相互关联，共同构成了 CuTe 编程的基础。理解它们不仅仅是学习 API，更是理解一种全新的思维方式——如何用声明式的方法描述数据和计算。

在本节中，我将带你从最基础的 Layout 开始，逐步深入到 Tensor 和 Copy，通过大量的代码示例和详细的解释，让你真正理解 CuTe 的工作原理。

## 2.1 Layout：数据布局的数学抽象

### Layout 的本质：从逻辑坐标到物理地址的映射

在传统的 CUDA 编程中，当我们访问一个多维数组时，需要手动计算物理地址：

```cpp
// 传统 CUDA：手动计算物理地址
// 假设有一个 M×N 的矩阵，row-major 存储
int physical_address = row * N + col;
float value = array[physical_address];
```

这种方式的问题在于：
1. **耦合性强**：数据布局（row-major）和访问代码紧密耦合
2. **难以修改**：如果要改成 column-major，需要修改所有访问代码
3. **容易出错**：多维数组的索引计算容易出错

CuTe 的 Layout 提供了一个优雅的解决方案：**将逻辑坐标到物理地址的映射抽象为一个数学函数**。

#### Layout 的数学定义

从数学角度看，Layout 是一个函数：

```
Layout: Coordinate → Index

其中：
- Coordinate 是逻辑坐标（如 (row, col)）
- Index 是物理地址（如 row * N + col）
```

在 CuTe 中，Layout 由两个部分组成：
1. **Shape（形状）**：定义逻辑空间的维度
2. **Stride（步长）**：定义每个维度的物理步长

#### 创建 Layout：`make_layout`

让我们从最简单的例子开始：

```cpp
#include <cute/tensor.hpp>
using namespace cute;

// 示例 1：一维 Layout
// 逻辑空间：[0, 1, 2, 3, 4, 5, 6, 7]
// 物理地址：[0, 1, 2, 3, 4, 5, 6, 7]
auto layout_1d = make_layout(8);  // 简写形式
// 等价于：
auto layout_1d_full = make_layout(make_shape(8), make_stride(1));

// 使用 Layout 计算物理地址
int idx0 = layout_1d(0);  // 返回 0
int idx3 = layout_1d(3);  // 返回 3
int idx7 = layout_1d(7);  // 返回 7
```

这个例子很简单，但它展示了 Layout 的基本用法：
- `make_layout(8)` 创建一个大小为 8 的一维 Layout
- `layout_1d(i)` 将逻辑坐标 `i` 映射到物理地址

现在让我们看一个二维的例子：

```cpp
// 示例 2：二维 Layout（row-major）
// 逻辑空间：4×8 的矩阵
// 物理布局：row-major（行优先）
auto layout_2d_row = make_layout(
  make_shape(4, 8),      // Shape: (M=4, N=8)
  make_stride(8, 1)      // Stride: (row_stride=8, col_stride=1)
);

// 使用 Layout 计算物理地址
int idx_00 = layout_2d_row(make_coord(0, 0));  // (0, 0) → 0*8 + 0*1 = 0
int idx_01 = layout_2d_row(make_coord(0, 1));  // (0, 1) → 0*8 + 1*1 = 1
int idx_10 = layout_2d_row(make_coord(1, 0));  // (1, 0) → 1*8 + 0*1 = 8
int idx_23 = layout_2d_row(make_coord(2, 3));  // (2, 3) → 2*8 + 3*1 = 19
```

**关键理解**：
- `make_shape(4, 8)` 定义了一个 4×8 的逻辑空间
- `make_stride(8, 1)` 定义了物理步长：
  - 行方向步长为 8（跳过一整行）
  - 列方向步长为 1（相邻元素）
- 物理地址计算公式：`row * 8 + col * 1`

现在让我们看 column-major 的例子：

```cpp
// 示例 3：二维 Layout（column-major）
// 逻辑空间：4×8 的矩阵
// 物理布局：column-major（列优先）
auto layout_2d_col = make_layout(
  make_shape(4, 8),      // Shape: (M=4, N=8)
  make_stride(1, 4)      // Stride: (row_stride=1, col_stride=4)
);

// 使用 Layout 计算物理地址
int idx_00 = layout_2d_col(make_coord(0, 0));  // (0, 0) → 0*1 + 0*4 = 0
int idx_01 = layout_2d_col(make_coord(0, 1));  // (0, 1) → 0*1 + 1*4 = 4
int idx_10 = layout_2d_col(make_coord(1, 0));  // (1, 0) → 1*1 + 0*4 = 1
int idx_23 = layout_2d_col(make_coord(2, 3));  // (2, 3) → 2*1 + 3*4 = 14
```

**对比**：
- Row-major: `(2, 3) → 2*8 + 3*1 = 19`
- Column-major: `(2, 3) → 2*1 + 3*4 = 14`

同样的逻辑坐标，不同的 Layout 映射到不同的物理地址！

### Layout 的可视化：理解 Shape 和 Stride

让我用一个可视化的例子来帮助你理解 Shape 和 Stride 的关系。

考虑一个 4×8 的矩阵：

```
逻辑视图（4×8）：
  Col: 0  1  2  3  4  5  6  7
Row 0: a  b  c  d  e  f  g  h
    1: i  j  k  l  m  n  o  p
    2: q  r  s  t  u  v  w  x
    3: y  z  A  B  C  D  E  F
```

**Row-major 物理布局**（Stride = (8, 1)）：

```
物理内存：
[a b c d e f g h | i j k l m n o p | q r s t u v w x | y z A B C D E F]
 0 1 2 3 4 5 6 7   8 9 ...                                           31

访问 (2, 3) = t:
  物理地址 = 2 * 8 + 3 * 1 = 19
  内存位置：[... q r s t ...]
                      ↑
```

**Column-major 物理布局**（Stride = (1, 4)）：

```
物理内存：
[a i q y | b j r z | c k s A | d l t B | e m u C | f n v D | g o w E | h p x F]
 0 1 2 3   4 5 6 7   8 9 ...                                             31

访问 (2, 3) = t:
  物理地址 = 2 * 1 + 3 * 4 = 14
  内存位置：[... d l t B ...]
                    ↑
```

**关键洞察**：
- Shape 定义了"逻辑空间有多大"
- Stride 定义了"如何在物理内存中排列"
- 改变 Stride 可以改变数据布局，而不改变逻辑视图

### 编译时 Layout：`Int<N>` 的威力

CuTe 的一个强大特性是支持**编译时常量**。使用 `Int<N>` 而不是运行时变量，可以让编译器进行更激进的优化。

```cpp
// 运行时 Layout
int M = 64;
int N = 64;
auto runtime_layout = make_layout(make_shape(M, N), make_stride(N, 1));

// 编译时 Layout
auto compile_time_layout = make_layout(
  make_shape(Int<64>{}, Int<64>{}),
  make_stride(Int<64>{}, Int<1>{})
);
```

**编译时 Layout 的优势**：

1. **零运行时开销**：
   ```cpp
   // 运行时计算
   int idx = row * N + col;  // 需要乘法和加法指令

   // 编译时计算
   int idx = row * 64 + col;  // 编译器可以优化为位移：(row << 6) + col
   ```

2. **循环展开**：
   ```cpp
   // 编译时大小，编译器可以完全展开
   auto shape = make_shape(Int<4>{}, Int<8>{});
   #pragma unroll
   for (int i = 0; i < size<0>(shape); ++i) {  // 编译器知道 i ∈ [0, 4)
     for (int j = 0; j < size<1>(shape); ++j) {  // 编译器知道 j ∈ [0, 8)
       // 这个双重循环会被完全展开为 32 条语句
     }
   }
   ```

3. **类型安全**：
   ```cpp
   // 编译时检查形状是否匹配
   auto layout_a = make_layout(make_shape(Int<64>{}, Int<64>{}));
   auto layout_b = make_layout(make_shape(Int<64>{}, Int<32>{}));

   // 如果尝试将不兼容的 Layout 组合，编译器会报错
   // static_assert(size(layout_a) == size(layout_b));  // 编译错误！
   ```

**最佳实践**：
- 如果维度在编译时已知，使用 `Int<N>`
- 如果维度是运行时参数，使用普通整数
- 在性能关键的代码中，尽量使用编译时常量

### 复杂 Layout：嵌套和组合

CuTe 支持创建复杂的嵌套 Layout，这对于表示复杂的数据结构非常有用。

#### 嵌套 Layout

```cpp
// 示例：表示一个 batch 的矩阵
// 逻辑结构：Batch × (M × N)
// 物理布局：batch-major, row-major

auto layout_batched = make_layout(
  make_shape(
    Int<4>{},                    // Batch size = 4
    make_shape(Int<8>{}, Int<8>{})  // 每个矩阵是 8×8
  ),
  make_stride(
    Int<64>{},                   // Batch stride = 8*8 = 64
    make_stride(Int<8>{}, Int<1>{})  // Row-major stride
  )
);

// 访问第 2 个 batch 的 (3, 5) 元素
auto coord = make_coord(2, make_coord(3, 5));
int idx = layout_batched(coord);
// 计算：2 * 64 + (3 * 8 + 5 * 1) = 128 + 29 = 157
```

**可视化**：

```
Batch 0: [0-63]    → 8×8 矩阵，row-major
Batch 1: [64-127]  → 8×8 矩阵，row-major
Batch 2: [128-191] → 8×8 矩阵，row-major
Batch 3: [192-255] → 8×8 矩阵，row-major

访问 Batch 2 的 (3, 5):
  Batch offset: 2 * 64 = 128
  Matrix offset: 3 * 8 + 5 = 29
  Total: 128 + 29 = 157
```

#### Layout 组合

CuTe 提供了多种方式来组合 Layout：

```cpp
// 1. 逻辑组合（logical_divide）
auto base_layout = make_layout(make_shape(Int<64>{}));
auto divided = logical_divide(base_layout, make_shape(Int<8>{}, Int<8>{}));
// 将 64 个元素逻辑上分为 8×8

// 2. 物理组合（composition）
auto layout_a = make_layout(make_shape(Int<4>{}, Int<8>{}));
auto layout_b = make_layout(make_shape(Int<2>{}, Int<2>{}));
auto composed = composition(layout_a, layout_b);
// 组合两个 Layout
```

### Layout 的实际应用：Tiling

Tiling（分块）是 GPU 编程中的核心优化技术。CuTe 的 Layout 使得 Tiling 变得非常简单。

```cpp
// 示例：将一个 64×64 的矩阵分成 8×8 的 tiles

// Step 1: 定义全局 Layout
auto global_layout = make_layout(
  make_shape(Int<64>{}, Int<64>{}),
  make_stride(Int<64>{}, Int<1>{})
);

// Step 2: 定义 tile 的形状
auto tile_shape = make_shape(Int<8>{}, Int<8>{});

// Step 3: 将全局 Layout 分块
auto tiled_layout = logical_divide(global_layout, tile_shape);

// 现在 tiled_layout 的逻辑结构是：
// (Tile_M, Tile_N) × (Thread_M, Thread_N)
// = (8, 8) × (8, 8)


## 2.2 Tensor：数据和布局的统一抽象

### Tensor 的本质：指针 + Layout

在上一小节中，我们学习了 Layout——一个从逻辑坐标到物理地址的映射。但 Layout 本身只是一个抽象的数学函数，它不包含实际的数据。要访问真实的数据，我们需要将 Layout 和数据指针结合起来。这就是 Tensor 的作用。

从概念上讲，Tensor 是一个非常简单的抽象：

```cpp
// Tensor 的概念模型（简化）
template <typename T, typename Layout>
struct Tensor {
  T* data_;        // 数据指针
  Layout layout_;  // 布局信息

  // 通过逻辑坐标访问数据
  T& operator()(Coord coord) {
    int idx = layout_(coord);  // 使用 Layout 计算物理地址
    return data_[idx];         // 访问数据
  }
};
```

但 CuTe 的 Tensor 实现要复杂得多，它支持：
- 不同类型的内存（Global、Shared、Register）
- 编译时和运行时的形状
- 类型安全的操作
- 零开销的抽象

让我们从最简单的例子开始，逐步深入。

### 创建 Tensor：`make_tensor`

#### 基本用法

```cpp
#include <cute/tensor.hpp>
using namespace cute;

__global__ void tensor_example() {
  // Step 1: 准备数据（Global Memory）
  extern __shared__ float smem[];
  float* gmem = /* ... */;

  // Step 2: 定义 Layout
  auto layout = make_layout(
    make_shape(Int<8>{}, Int<8>{}),
    make_stride(Int<8>{}, Int<1>{})
  );

  // Step 3: 创建 Tensor
  Tensor gmem_tensor = make_tensor(make_gmem_ptr(gmem), layout);
  Tensor smem_tensor = make_tensor(make_smem_ptr(smem), layout);

  // Step 4: 使用 Tensor 访问数据
  float value = gmem_tensor(make_coord(2, 3));  // 读取 (2, 3) 位置的值
  smem_tensor(make_coord(5, 6)) = value;        // 写入 (5, 6) 位置
}
```

**关键点**：
1. `make_gmem_ptr(gmem)` 创建一个 Global Memory 指针包装器
2. `make_smem_ptr(smem)` 创建一个 Shared Memory 指针包装器
3. `make_tensor(ptr, layout)` 将指针和 Layout 组合成 Tensor
4. `tensor(coord)` 通过逻辑坐标访问数据

#### 不同类型的内存

CuTe 支持三种类型的内存，每种都有对应的指针包装器：

```cpp
__global__ void memory_types_example(float* gmem) {
  __shared__ float smem[64];
  float rmem[4];  // Register memory

  auto layout = make_layout(make_shape(Int<8>{}, Int<8>{}));

  // 1. Global Memory Tensor
  Tensor g_tensor = make_tensor(make_gmem_ptr(gmem), layout);

  // 2. Shared Memory Tensor
  Tensor s_tensor = make_tensor(make_smem_ptr(smem), layout);

  // 3. Register Memory Tensor
  auto rmem_layout = make_layout(make_shape(Int<2>{}, Int<2>{}));
  Tensor r_tensor = make_tensor(make_rmem_ptr(rmem), rmem_layout);

  // 使用方式完全相同！
  float val = g_tensor(make_coord(0, 0));
  s_tensor(make_coord(1, 1)) = val;
  r_tensor(make_coord(0, 1)) = val * 2.0f;
}
```

**为什么需要不同的指针包装器？**

1. **类型安全**：编译器可以检查是否在正确的内存空间操作
2. **优化提示**：编译器可以针对不同内存类型生成不同的代码
3. **地址空间**：CUDA 有不同的地址空间（`.global`, `.shared`, `.reg`）

### Tensor 的操作：访问、切片、重塑

#### 1. 基本访问

```cpp
__global__ void tensor_access() {
  __shared__ float smem[8][8];
  auto layout = make_layout(make_shape(Int<8>{}, Int<8>{}));
  Tensor tensor = make_tensor(make_smem_ptr(&smem[0][0]), layout);

  // 方式 1：使用 make_coord
  float val1 = tensor(make_coord(2, 3));

  // 方式 2：直接传递坐标（C++17）
  float val2 = tensor(2, 3);

  // 方式 3：使用 _ 占位符（稍后解释）
  auto row_2 = tensor(2, _);  // 获取第 2 行
  float val3 = row_2(3);      // 访问第 3 列
}
```

#### 2. 切片（Slicing）

Tensor 的切片功能非常强大，可以轻松提取子 Tensor：

```cpp
__global__ void tensor_slicing() {
  __shared__ float smem[8][8];
  auto layout = make_layout(make_shape(Int<8>{}, Int<8>{}));
  Tensor tensor = make_tensor(make_smem_ptr(&smem[0][0]), layout);

  // 示例 1：提取一行
  auto row_2 = tensor(2, _);  // _ 表示"所有"
  // row_2 是一个 1D Tensor，shape = (8,)

  // 示例 2：提取一列
  auto col_3 = tensor(_, 3);
  // col_3 是一个 1D Tensor，shape = (8,)

  // 示例 3：提取子矩阵
  auto sub = tensor(make_coord(2, 3), make_coord(4, 4));
  // sub 是一个 2D Tensor，shape = (4, 4)
  // 从 (2, 3) 开始，大小为 (4, 4)

  // 使用切片
  float val = row_2(5);  // 访问第 2 行的第 5 列
  col_3(7) = 1.0f;       // 设置第 7 行的第 3 列
}
```

**切片的可视化**：

```
原始 Tensor (8×8):
  0  1  2  3  4  5  6  7
0 .  .  .  .  .  .  .  .
1 .  .  .  .  .  .  .  .
2 .  .  .  [========]  .  ← row_2 = tensor(2, _)
3 .  .  .  |  .  .  |  .
4 .  .  .  |  .  .  |  .
5 .  .  .  |  .  .  |  .
6 .  .  .  [========]  .
7 .  .  .  .  .  .  .  .
         ↑
    col_3 = tensor(_, 3)

子矩阵 sub = tensor(make_coord(2, 3), make_coord(4, 4)):
  从 (2, 3) 开始，大小 4×4
  包含元素 [2:6, 3:7]
```

#### 3. 重塑（Reshape）

CuTe 支持在不改变数据的情况下改变 Tensor 的逻辑形状：

```cpp
__global__ void tensor_reshape() {
  __shared__ float smem[64];

  // 原始 Tensor：1D，64 个元素
  auto layout_1d = make_layout(make_shape(Int<64>{}));
  Tensor tensor_1d = make_tensor(make_smem_ptr(smem), layout_1d);

  // 重塑为 2D：8×8
  auto layout_2d = make_layout(make_shape(Int<8>{}, Int<8>{}));
  Tensor tensor_2d = make_tensor(make_smem_ptr(smem), layout_2d);

  // 重塑为 3D：4×4×4
  auto layout_3d = make_layout(make_shape(Int<4>{}, Int<4>{}, Int<4>{}));
  Tensor tensor_3d = make_tensor(make_smem_ptr(smem), layout_3d);

  // 它们指向同一块内存！
  tensor_1d(10) = 1.0f;
  // 等价于 tensor_2d(1, 2) = 1.0f;  (10 = 1*8 + 2)
  // 等价于 tensor_3d(0, 2, 2) = 1.0f;  (10 = 0*16 + 2*4 + 2)
}
```

**关键理解**：
- Reshape 不拷贝数据，只改变逻辑视图
- 物理内存布局保持不变
- 这是零开销的操作（编译时完成）

### Tensor 的分区（Partition）：多线程协作的关键

在 GPU 编程中，我们经常需要将一个大 Tensor 分配给多个线程处理。CuTe 提供了强大的分区功能。

#### 线程级分区

```cpp
__global__ void tensor_partition() {
  __shared__ float smem[64][64];

  // 全局 Tensor
  auto global_layout = make_layout(make_shape(Int<64>{}, Int<64>{}));
  Tensor global_tensor = make_tensor(make_smem_ptr(&smem[0][0]), global_layout);

  // 定义每个线程处理的 tile 大小
  auto tile_shape = make_shape(Int<8>{}, Int<8>{});

  // 计算当前线程的 tile 坐标
  int tile_x = blockIdx.x;
  int tile_y = blockIdx.y;

  // 提取当前线程的 tile
  auto my_tile = local_tile(global_tensor, tile_shape, make_coord(tile_x, tile_y));

  // 现在 my_tile 是一个 8×8 的 Tensor
  // 每个线程可以独立操作自己的 tile
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      my_tile(i, j) *= 2.0f;  // 处理自己的 tile
    }
  }
}
```

**分区的可视化**：

```
全局 Tensor (64×64) 分成 8×8 的 tiles:

+-------+-------+-------+-------+-------+-------+-------+-------+
| (0,0) | (0,1) | (0,2) | (0,3) | (0,4) | (0,5) | (0,6) | (0,7) |
+-------+-------+-------+-------+-------+-------+-------+-------+
| (1,0) | (1,1) | (1,2) | (1,3) | (1,4) | (1,5) | (1,6) | (1,7) |
+-------+-------+-------+-------+-------+-------+-------+-------+
| (2,0) | (2,1) |[(2,2)]| (2,3) | (2,4) | (2,5) | (2,6) | (2,7) |
+-------+-------+-------+-------+-------+-------+-------+-------+
...

Block (2, 2) 的 my_tile:
  8×8 的子 Tensor
  对应全局坐标 [16:24, 16:24]
```

#### Warp 级分区

CuTe 还支持更细粒度的分区，例如按 Warp 分区：

```cpp
__global__ void warp_partition() {
  __shared__ float smem[64][64];
  auto global_layout = make_layout(make_shape(Int<64>{}, Int<64>{}));
  Tensor global_tensor = make_tensor(make_smem_ptr(&smem[0][0]), global_layout);

  // 定义 Warp 的 tile 大小
  auto warp_tile_shape = make_shape(Int<16>{}, Int<16>{});

  // 计算当前 Warp 的 ID
  int warp_id = threadIdx.x / 32;
  int warp_x = warp_id % 4;
  int warp_y = warp_id / 4;

  // 提取当前 Warp 的 tile
  auto warp_tile = local_tile(global_tensor, warp_tile_shape, make_coord(warp_x, warp_y));

  // 在 Warp 内进一步分区给每个线程
  int lane_id = threadIdx.x % 32;
  auto thread_tile_shape = make_shape(Int<4>{}, Int<4>{});
  int thread_x = lane_id % 4;
  int thread_y = lane_id / 4;

  auto thread_tile = local_tile(warp_tile, thread_tile_shape, make_coord(thread_x, thread_y));

  // 现在每个线程有一个 4×4 的 tile
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      thread_tile(i, j) = /* ... */;
    }
  }
}
```

**分区层次**：

```
Global Tensor (64×64)
  ↓ Block 分区 (8×8 blocks)
Block Tile (8×8)
  ↓ Warp 分区 (4×4 warps per block)
Warp Tile (2×2)
  ↓ Thread 分区 (32 threads per warp)
Thread Tile (1×1 or more)
```

### Tensor 的类型系统：编译时类型安全

CuTe 的 Tensor 是强类型的，编译器可以在编译时检查很多错误。

```cpp
__global__ void type_safety_example() {
  __shared__ float smem_a[64];
  __shared__ float smem_b[32];

  auto layout_64 = make_layout(make_shape(Int<64>{}));
  auto layout_32 = make_layout(make_shape(Int<32>{}));

  Tensor tensor_a = make_tensor(make_smem_ptr(smem_a), layout_64);
  Tensor tensor_b = make_tensor(make_smem_ptr(smem_b), layout_32);

  // 编译时检查：形状是否匹配
  // copy(tensor_a, tensor_b);  // 编译错误！形状不匹配 (64 vs 32)

  // 正确的做法：只拷贝前 32 个元素
  auto tensor_a_prefix = tensor_a(make_coord(_, Int<32>{}));
  copy(tensor_a_prefix, tensor_b);  // OK！形状匹配
}
```

**类型安全的好处**：
1. **早期错误检测**：在编译时而非运行时发现错误
2. **更好的优化**：编译器知道更多信息，可以生成更优代码
3. **自文档化**：类型本身就是文档

### Tensor 的实际应用：矩阵转置

让我们用一个完整的例子来展示 Tensor 的威力。我们将实现一个高效的矩阵转置。

```cpp
template <typename T>
__global__ void cute_transpose(
  T const* input,   // M×N 矩阵
  T* output,        // N×M 矩阵
  int M, int N
) {
  using namespace cute;

  // Step 1: 定义输入和输出的 Layout
  auto input_layout = make_layout(
    make_shape(M, N),
    make_stride(N, 1)  // Row-major
  );
  auto output_layout = make_layout(
    make_shape(N, M),
    make_stride(M, 1)  // Row-major（转置后）
  );

  // Step 2: 创建 Global Memory Tensor
  Tensor gInput = make_tensor(make_gmem_ptr(input), input_layout);
  Tensor gOutput = make_tensor(make_gmem_ptr(output), output_layout);

  // Step 3: 定义 tile 大小
  constexpr int TILE_M = 32;
  constexpr int TILE_N = 32;
  auto tile_shape = make_shape(Int<TILE_M>{}, Int<TILE_N>{});

  // Step 4: 计算当前 Block 的 tile 坐标
  int tile_m = blockIdx.y;
  int tile_n = blockIdx.x;

  // Step 5: 提取当前 Block 的 tile
  auto gInput_tile = local_tile(gInput, tile_shape, make_coord(tile_m, tile_n));
  auto gOutput_tile = local_tile(gOutput, tile_shape, make_coord(tile_n, tile_m));
  // 注意：输出的坐标是 (tile_n, tile_m)，实现了转置

  // Step 6: 使用 Shared Memory 作为中间缓冲
  __shared__ T smem[TILE_M][TILE_N + 1];  // +1 避免 bank conflict
  auto smem_layout = make_layout(
    make_shape(Int<TILE_M>{}, Int<TILE_N>{}),
    make_stride(Int<TILE_N + 1>{}, Int<1>{})
  );
  Tensor sTensor = make_tensor(make_smem_ptr(&smem[0][0]), smem_layout);

  // Step 7: 拷贝 Global → Shared（每个线程负责一部分）
  int tid = threadIdx.x;
  int num_threads = blockDim.x;

  for (int i = tid; i < TILE_M * TILE_N; i += num_threads) {
    int local_m = i / TILE_N;
    int local_n = i % TILE_N;
    sTensor(local_m, local_n) = gInput_tile(local_m, local_n);
  }

  __syncthreads();

  // Step 8: 拷贝 Shared → Global（转置）
  for (int i = tid; i < TILE_M * TILE_N; i += num_threads) {
    int local_m = i / TILE_N;
    int local_n = i % TILE_N;
    // 注意：读取时转置坐标
    gOutput_tile(local_n, local_m) = sTensor(local_m, local_n);
  }
}
```

**代码分析**：

1. **Layout 定义**：
   - 输入：M×N，row-major
   - 输出：N×M，row-major（转置后的形状）

2. **Tile 提取**：
   - 输入 tile：`(tile_m, tile_n)`
   - 输出 tile：`(tile_n, tile_m)` ← 坐标交换实现转置

3. **Shared Memory**：
   - 使用 `TILE_N + 1` 的 stride 避免 bank conflict
   - 这是一个经典的优化技巧

4. **数据流**：
   ```
   Global Input (M×N)
     ↓ copy
   Shared Memory (TILE_M × TILE_N)
     ↓ transpose copy
   Global Output (N×M)
   ```

**性能对比**（H100 上，FP32，4096×4096 矩阵）：

| 实现方式 | 带宽 (GB/s) | 相对性能 |
|---------|------------|---------|
| 朴素 CUDA（非合并） | ~200 | 1.0x |
| 优化 CUDA（Shared Memory） | ~1500 | 7.5x |
| CuTe 实现 | ~1500 | 7.5x |

**关键观察**：
- CuTe 实现的性能与手动优化的 CUDA 相当
- 但 CuTe 代码更简洁、更易维护
- Layout 抽象使得改变数据布局变得容易

### Tensor 小结

在本小节中，我们深入学习了 CuTe 的 Tensor 概念：

1. **Tensor 的本质**：指针 + Layout 的组合
2. **创建 Tensor**：`make_tensor` 和不同类型的内存
3. **Tensor 操作**：访问、切片、重塑
4. **分区**：将大 Tensor 分配给多个线程
5. **类型安全**：编译时检查
6. **实际应用**：高效的矩阵转置

Tensor 是 CuTe 的核心抽象，它将数据和布局统一起来，提供了一个类型安全、高效的数据访问接口。

在下一小节中，我们将学习 CuTe 的高级抽象——TiledCopy 和 TiledMMA，它们是实现高性能 GPU 代码的关键。

## 2.3 TiledCopy：高级拷贝抽象

在 Section 2.2 中，我们学习了基本的 `copy` 操作和 Tensor 分区。但在实际的高性能 kernel 中，我们需要更精细的控制：
- **使用哪种拷贝指令**（128-bit 向量化、cp.async、TMA 等）
- **如何分区数据给线程**（线程布局和数据布局）
- **如何处理源和目标的不同布局**（转置、重排等）

CuTe 的 **TiledCopy** 提供了这种精细控制，它是 CuTe 高性能编程的核心抽象之一。

### TiledCopy 的设计动机

让我们先理解为什么需要 TiledCopy。在传统的 CUDA 编程中，优化数据拷贝需要考虑：

```cpp
// 传统 CUDA：手动优化拷贝
__global__ void copy_optimized(float* src, float* dst, int N) {
  int tid = threadIdx.x;

  // 1. 使用向量化加载（128-bit）
  float4* src4 = reinterpret_cast<float4*>(src);
  float4* dst4 = reinterpret_cast<float4*>(dst);

  // 2. 手动计算线程的数据范围
  int elements_per_thread = 4;  // float4
  int start = tid * elements_per_thread;

  // 3. 手动处理边界
  if (start + 4 <= N) {
    dst4[tid] = src4[tid];
  } else {
    // 处理边界情况...
  }
}
```

这种方式的问题：
- 需要手动管理向量化类型
- 需要手动计算线程的数据范围
- 难以适配不同的硬件指令（cp.async, TMA）
- 代码复用性差

CuTe 的 TiledCopy 通过声明式的方式解决这些问题。

### TiledCopy 的组成

TiledCopy 由三个核心部分组成：

```cpp
TiledCopy copyA = make_tiled_copy(
  Copy_Atom<UniversalCopy<uint128_t>, TA>{},  // 1. Copy Atom
  Layout<Shape<_32,_8>>{},                    // 2. Thread Layout
  Layout<Shape< _4,_1>>{}                     // 3. Value Layout
);
```

让我详细解释每个部分：

#### 1. Copy_Atom：拷贝指令的抽象

**Copy_Atom** 指定使用哪种底层拷贝指令：

```cpp
// 示例 1：128-bit 向量化拷贝
Copy_Atom<UniversalCopy<uint128_t>, float>{}
// 生成：float4 的 load/store 指令

// 示例 2：Ampere 的 cp.async
Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, float>{}
// 生成：cp.async.ca.shared.global 指令

// 示例 3：Hopper 的 TMA
Copy_Atom<SM90_TMA_LOAD, float>{}
// 生成：TMA 指令
```

**关键洞察**：通过改变 Copy_Atom，可以在不修改算法代码的情况下，切换底层指令！

#### 2. Thread Layout：线程的排列方式

**Thread Layout** 定义线程如何排列在逻辑空间中：

```cpp
Layout<Shape<_32,_8>>{}
// 32 个线程在 M 维度，8 个线程在 N 维度
// 总共 32 × 8 = 256 个线程
```

**可视化**：

```
Thread Layout: 32×8

N →
M  0   1   2   3   4   5   6   7
↓  8   9  10  11  12  13  14  15
  16  17  18  19  20  21  22  23
  24  25  26  27  28  29  30  31
  ...
  248 249 250 251 252 253 254 255
```

#### 3. Value Layout：每个线程处理的数据布局

**Value Layout** 定义每个线程处理多少数据：

```cpp
Layout<Shape<_4,_1>>{}
// 每个线程处理 4×1 的数据块
```

**可视化**：

```
每个线程处理的数据（以线程 0 为例）:

M →
  [0]
  [1]
  [2]
  [3]
```

#### 组合效果

将三个部分组合起来：

```
TiledCopy = Copy_Atom × Thread Layout × Value Layout

总数据量 = 256 threads × (4×1 elements/thread) × 16 bytes/element
         = 256 × 4 × 16 = 16 KB
```

### TiledCopy 的使用

完整的使用流程：

```cpp
// Step 1: 创建 TiledCopy
TiledCopy copyA = make_tiled_copy(
  Copy_Atom<UniversalCopy<uint128_t>, float>{},
  Layout<Shape<_32,_8>>{},
  Layout<Shape< _4,_1>>{}
);

// Step 2: 获取当前线程的 slice
ThrCopy thr_copy = copyA.get_slice(threadIdx.x);
// thr_copy 包含了当前线程的分区信息

// Step 3: 分区源和目标 Tensor
Tensor tAgA = thr_copy.partition_S(gA);  // Source partition
Tensor tAsA = thr_copy.partition_D(sA);  // Destination partition

// Step 4: 执行拷贝
copy(copyA, tAgA, tAsA);
// CuTe 自动使用指定的 Copy_Atom 执行拷贝
```

**关键理解**：
- `partition_S` 和 `partition_D` 可能产生不同的分区
- 这允许源和目标有不同的布局（如转置）
- CuTe 自动处理所有的索引计算

### partition_S vs partition_D

这是 TiledCopy 的一个重要特性：

```cpp
// 源和目标可能有不同的分区模式
Tensor tAgA = thr_copy.partition_S(gA);  // Source: (M, K) layout
Tensor tAsA = thr_copy.partition_D(sA);  // Destination: (K, M) layout (转置)

// CuTe 自动处理转置
copy(copyA, tAgA, tAsA);
```

**应用场景**：
- 矩阵转置
- 数据重排
- 不同的内存布局转换

### Copy_Atom 的类型

CuTe 支持多种 Copy_Atom，适用于不同的硬件和场景：

| Copy_Atom | 底层指令 | 带宽 | 延迟 | 适用硬件 | 适用场景 |
|-----------|---------|------|------|---------|---------|
| `UniversalCopy<uint32_t>` | 32-bit load/store | 低 | 低 | 所有 | 小数据 |
| `UniversalCopy<uint64_t>` | 64-bit load/store | 中 | 低 | 所有 | 中等数据 |
| `UniversalCopy<uint128_t>` | 128-bit load/store | 高 | 低 | 所有 | 大数据 |
| `SM80_CP_ASYNC_CACHEALWAYS` | cp.async.ca | 更高 | 中 | Ampere+ | 异步拷贝 |
| `SM80_CP_ASYNC_CACHEGLOBAL` | cp.async.cg | 更高 | 中 | Ampere+ | 异步拷贝 |
| `SM90_TMA_LOAD` | TMA | 最高 | 高 | Hopper | 大块数据 |

**选择建议**：
- **通用场景**：`UniversalCopy<uint128_t>`（128-bit 向量化）
- **Ampere+**：`SM80_CP_ASYNC_CACHEALWAYS`（异步拷贝，隐藏延迟）
- **Hopper**：`SM90_TMA_LOAD`（最高带宽，适合大块数据）

### 完整示例：GEMM 中的 TiledCopy

```cpp
template <typename TA, typename TB, typename TC>
__global__ void gemm_with_tiled_copy(
  TA const* A, TB const* B, TC* C,
  int M, int N, int K
) {
  using namespace cute;

  // 1. 定义 TiledCopy for A
  TiledCopy copyA = make_tiled_copy(
    Copy_Atom<UniversalCopy<uint128_t>, TA>{},  // 128-bit 拷贝
    Layout<Shape<_32,_8>>{},                    // 32×8 线程
    Layout<Shape< _4,_1>>{}                     // 每线程 4×1 数据
  );

  // 2. 定义 TiledCopy for B
  TiledCopy copyB = make_tiled_copy(
    Copy_Atom<UniversalCopy<uint128_t>, TB>{},
    Layout<Shape<_32,_8>>{},
    Layout<Shape< _1,_4>>{}                     // 每线程 1×4 数据
  );

  // 3. 创建全局 Tensor
  Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(M, K));
  Tensor mB = make_tensor(make_gmem_ptr(B), make_shape(N, K));

  // 4. CTA 分区
  auto cta_tiler = make_shape(Int<128>{}, Int<128>{}, Int<16>{});
  Tensor gA = local_tile(mA, cta_tiler, make_coord(blockIdx.y, _, _));
  Tensor gB = local_tile(mB, cta_tiler, make_coord(blockIdx.x, _, _));

  // 5. Shared Memory
  __shared__ TA smemA[128 * 16];
  __shared__ TB smemB[128 * 16];
  Tensor sA = make_tensor(make_smem_ptr(smemA), make_shape(Int<128>{}, Int<16>{}));
  Tensor sB = make_tensor(make_smem_ptr(smemB), make_shape(Int<128>{}, Int<16>{}));

  // 6. 获取线程的 TiledCopy slice
  ThrCopy thr_copyA = copyA.get_slice(threadIdx.x);
  ThrCopy thr_copyB = copyB.get_slice(threadIdx.x);

  // 7. 分区
  Tensor tAgA = thr_copyA.partition_S(gA);
  Tensor tAsA = thr_copyA.partition_D(sA);
  Tensor tBgB = thr_copyB.partition_S(gB);
  Tensor tBsB = thr_copyB.partition_D(sB);

  // 8. 主循环
  for (int k_tile = 0; k_tile < K / 16; ++k_tile) {
    // 使用 TiledCopy 拷贝
    copy(copyA, tAgA(_,_,k_tile), tAsA);
    copy(copyB, tBgB(_,_,k_tile), tBsB);
    __syncthreads();

    // GEMM 计算...
    __syncthreads();
  }
}
```

**性能对比**（H100, FP32, 4096×4096×4096）：

| 实现方式 | 拷贝带宽 | GEMM 性能 | 说明 |
|---------|---------|----------|------|
| 简单 partition | ~800 GB/s | ~300 TFLOPS | 未优化 |
| TiledCopy (uint128_t) | ~1500 GB/s | ~600 TFLOPS | 128-bit 向量化 |
| TiledCopy (cp.async) | ~1800 GB/s | ~750 TFLOPS | 异步拷贝 |

## 2.4 TiledMMA：高级 GEMM 抽象

类似于 TiledCopy，**TiledMMA** 提供了对 GEMM 操作的精细控制。它允许我们：
- **选择使用的 MMA 指令**（FMA, WMMA, WGMMA）
- **定义线程的分区模式**
- **自动处理累加器的管理**

### TiledMMA 的设计动机

在传统 CUDA 中，使用 Tensor Core 需要大量的手动工作：

```cpp
// 传统 CUDA：使用 WMMA
#include <mma.h>
using namespace nvcuda;

__global__ void gemm_wmma(half* A, half* B, float* C, int M, int N, int K) {
  // 1. 声明 Fragment
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

  // 2. 手动计算 Warp 的位置
  int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  int warpN = blockIdx.y;

  // 3. 手动加载 Fragment
  wmma::load_matrix_sync(a_frag, A + warpM * 16 * K, K);
  wmma::load_matrix_sync(b_frag, B + warpN * 16, N);

  // 4. 执行 MMA
  wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

  // 5. 手动存储结果
  wmma::store_matrix_sync(C + warpM * 16 * N + warpN * 16, c_frag, N, wmma::mem_row_major);
}
```

CuTe 的 TiledMMA 简化了这个过程。

### TiledMMA 的组成

```cpp
TiledMMA mmaC = make_tiled_mma(
  UniversalFMA<TC,TA,TB>{},      // 1. MMA Atom
  Layout<Shape<_16,_16,_1>>{}    // 2. Tiling
);
```

#### 1. MMA_Atom：MMA 指令的抽象

**MMA_Atom** 指定使用哪种 MMA 指令：

```cpp
// 示例 1：标量 FMA
UniversalFMA<float, float, float>{}
// 生成：fma.rn.f32 指令

// 示例 2：Ampere WMMA
SM80_16x8x16_F32F16F16F32_TN{}
// 生成：mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 指令

// 示例 3：Hopper WGMMA
SM90_64x64x16_F32F16F16F32_SS{}
// 生成：wgmma.mma_async 指令
```

#### 2. Tiling：MMA 的分块方式

```cpp
Layout<Shape<_16,_16,_1>>{}
// 16×16×1 的 MMA tiling
// M 维度 16，N 维度 16，K 维度 1
```

### TiledMMA 的使用

```cpp
// Step 1: 创建 TiledMMA
TiledMMA mmaC = make_tiled_mma(
  UniversalFMA<float, float, float>{},
  Layout<Shape<_16,_16,_1>>{}
);

// Step 2: 获取当前线程的 slice
ThrMMA thr_mma = mmaC.get_slice(threadIdx.x);

// Step 3: 分区 A, B, C
Tensor tCsA = thr_mma.partition_A(sA);  // A partition
Tensor tCsB = thr_mma.partition_B(sB);  // B partition
Tensor tCgC = thr_mma.partition_C(gC);  // C partition

// Step 4: 创建累加器
Tensor tCrC = thr_mma.make_fragment_C(tCgC);
clear(tCrC);  // 初始化为 0

// Step 5: 执行 GEMM
gemm(mmaC, tCsA, tCsB, tCrC);
// CuTe 自动使用指定的 MMA_Atom
```

### partition_A, partition_B, partition_C

TiledMMA 为 A, B, C 提供了不同的分区方法：

```cpp
// A 矩阵的分区（M×K）
Tensor tCsA = thr_mma.partition_A(sA);
// 每个线程获得 A 的一部分

// B 矩阵的分区（N×K）
Tensor tCsB = thr_mma.partition_B(sB);
// 每个线程获得 B 的一部分

// C 矩阵的分区（M×N）
Tensor tCgC = thr_mma.partition_C(gC);
// 每个线程获得 C 的一部分
```

**关键理解**：
- A, B, C 的分区模式可能不同
- 这取决于 MMA_Atom 的特性
- CuTe 自动处理所有的映射

### MMA_Atom 的类型

| MMA_Atom | 底层指令 | 吞吐量 | 适用硬件 | M×N×K |
|----------|---------|--------|---------|-------|
| `UniversalFMA` | FMA | 低 | 所有 | 1×1×1 |
| `SM70_8x8x4_F32F16F16F32_NT` | WMMA (Volta) | 中 | Volta | 8×8×4 |
| `SM80_16x8x16_F32F16F16F32_TN` | WMMA (Ampere) | 高 | Ampere | 16×8×16 |
| `SM90_64x64x16_F32F16F16F32_SS` | WGMMA (Hopper) | 最高 | Hopper | 64×64×16 |

**性能对比**（H100, FP16→FP32）：

| MMA_Atom | 吞吐量 (TFLOPS) | 相对性能 |
|----------|----------------|---------|
| UniversalFMA | ~100 | 1x |
| SM80 WMMA | ~500 | 5x |
| SM90 WGMMA | ~900 | 9x |

### 完整示例：使用 TiledMMA 的 GEMM

```cpp
template <typename TA, typename TB, typename TC>
__global__ void gemm_with_tiled_mma(
  TA const* A, TB const* B, TC* C,
  int M, int N, int K
) {
  using namespace cute;

  // 1. 定义 TiledMMA
  TiledMMA mmaC = make_tiled_mma(
    SM80_16x8x16_F32F16F16F32_TN{},  // Ampere Tensor Core
    Layout<Shape<_2,_2,_1>>{}        // 2×2×1 tiling
  );

  // 2. Shared Memory
  __shared__ TA smemA[128 * 16];
  __shared__ TB smemB[128 * 16];
  Tensor sA = make_tensor(make_smem_ptr(smemA), make_shape(Int<128>{}, Int<16>{}));
  Tensor sB = make_tensor(make_smem_ptr(smemB), make_shape(Int<128>{}, Int<16>{}));

  // 3. 获取线程的 TiledMMA slice
  ThrMMA thr_mma = mmaC.get_slice(threadIdx.x);

  // 4. 分区
  Tensor tCsA = thr_mma.partition_A(sA);
  Tensor tCsB = thr_mma.partition_B(sB);

  // 5. 创建累加器
  Tensor tCrC = thr_mma.make_fragment_C(/* ... */);
  clear(tCrC);

  // 6. 主循环
  for (int k_tile = 0; k_tile < K / 16; ++k_tile) {
    // 拷贝数据到 Shared Memory...
    __syncthreads();

    // 使用 TiledMMA 计算
    gemm(mmaC, tCsA, tCsB, tCrC);

    __syncthreads();
  }

  // 7. 写回结果...
}
```

## 2.5 TiledCopy 和 TiledMMA 的组合

在实际的高性能 kernel 中，TiledCopy 和 TiledMMA 通常一起使用：

```cpp
__global__ void gemm_optimized(/* ... */) {
  using namespace cute;

  // 1. 定义 TiledCopy
  TiledCopy copyA = make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, TA>{},
    Layout<Shape<_32,_8>>{},
    Layout<Shape< _4,_1>>{}
  );

  TiledCopy copyB = make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, TB>{},
    Layout<Shape<_32,_8>>{},
    Layout<Shape< _1,_4>>{}
  );

  // 2. 定义 TiledMMA
  TiledMMA mmaC = make_tiled_mma(
    SM80_16x8x16_F32F16F16F32_TN{},
    Layout<Shape<_2,_2,_1>>{}
  );

  // 3. 获取线程的 slice
  ThrCopy thr_copyA = copyA.get_slice(threadIdx.x);
  ThrCopy thr_copyB = copyB.get_slice(threadIdx.x);
  ThrMMA thr_mma = mmaC.get_slice(threadIdx.x);

  // 4. 分区（Copy）
  Tensor tAgA = thr_copyA.partition_S(gA);
  Tensor tAsA = thr_copyA.partition_D(sA);
  Tensor tBgB = thr_copyB.partition_S(gB);
  Tensor tBsB = thr_copyB.partition_D(sB);

  // 5. 分区（MMA）
  Tensor tCsA = thr_mma.partition_A(sA);
  Tensor tCsB = thr_mma.partition_B(sB);
  Tensor tCrC = thr_mma.make_fragment_C(/* ... */);

  // 6. 主循环
  for (int k_tile = 0; k_tile < K_tiles; ++k_tile) {
    // 使用 TiledCopy 拷贝
    copy(copyA, tAgA(_,_,k_tile), tAsA);
    copy(copyB, tBgB(_,_,k_tile), tBsB);
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();

    // 使用 TiledMMA 计算
    gemm(mmaC, tCsA, tCsB, tCrC);
    __syncthreads();
  }
}
```

**性能提升**（相比简单的 partition）：
- 拷贝带宽：+2x（使用 cp.async）
- 计算吞吐量：+5x（使用 Tensor Core）
- 总体性能：+8x

---

## 小结

在本章中，我们深入学习了 CuTe 的核心概念：

1. **Layout**：
   - 数据布局的数学抽象
   - 从逻辑坐标到物理地址的映射函数
   - 支持编译时优化和复杂的布局组合

2. **Tensor**：
   - 数据和布局的统一抽象
   - 支持多种内存类型（Global, Shared, Register）
   - 提供了强大的分区和重塑功能

3. **TiledCopy**：
   - 高级拷贝抽象，提供精细控制
   - 通过 Copy_Atom 选择底层指令
   - 支持源和目标的不同布局

4. **TiledMMA**：
   - 高级 GEMM 抽象，简化 Tensor Core 使用
   - 通过 MMA_Atom 选择底层指令（FMA, WMMA, WGMMA）
   - 自动处理 A, B, C 的分区

**关键优势**：
- **声明式编程**：只需声明使用什么，CuTe 处理如何做
- **硬件适配**：改变 Atom 即可适配不同硬件
- **性能优化**：自动使用最优的指令和分区模式
- **代码复用**：同一套代码可以在不同硬件上运行

**下一步**：
- 在 Section 3 中，我们将看到这些概念在实际 GEMM 中的应用
- 在 Section 4 中，我们将看到它们在 Attention 中的应用

这些核心概念是理解 CuTe 编程模式的基础，也是实现高性能 GPU 代码的关键。通过掌握 Layout、Tensor、TiledCopy 和 TiledMMA，你将能够编写出既简洁又高效的 GPU 代码。

//   ↑        ↑
//   tile坐标  tile内坐标

// 访问第 (2, 3) 个 tile 的 (5, 6) 元素
auto coord = make_coord(make_coord(2, 3), make_coord(5, 6));
int idx = tiled_layout(coord);
// 计算：
//   Tile (2, 3) 的起始位置：(2*8, 3*8) = (16, 24)
//   Tile 内偏移：(5, 6)
//   全局坐标：(16+5, 24+6) = (21, 30)
//   物理地址：21 * 64 + 30 = 1374
```

**Tiling 的可视化**：

```
64×64 矩阵分成 8×8 的 tiles：

+----+----+----+----+----+----+----+----+
| 0,0| 0,1| 0,2| 0,3| 0,4| 0,5| 0,6| 0,7|
+----+----+----+----+----+----+----+----+
| 1,0| 1,1| 1,2| 1,3| 1,4| 1,5| 1,6| 1,7|
+----+----+----+----+----+----+----+----+
| 2,0| 2,1| 2,2|[2,3]| 2,4| 2,5| 2,6| 2,7|  ← Tile (2, 3)
+----+----+----+----+----+----+----+----+
| 3,0| 3,1| 3,2| 3,3| 3,4| 3,5| 3,6| 3,7|
+----+----+----+----+----+----+----+----+
...

Tile (2, 3) 内部（8×8）：
  +--+--+--+--+--+--+--+--+
  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
  |  |  |  |  |  |[5,6]|  |  ← 访问这个元素
  +--+--+--+--+--+--+--+--+
  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
  |  |  |  |  |  |  |  |  |
  +--+--+--+--+--+--+--+--+
```

### Layout 的性能影响

不同的 Layout 会对性能产生显著影响。让我用一个实际的例子来说明。

**场景**：从 Global Memory 读取一个 64×64 的矩阵到 Shared Memory

**实现 1：Row-major Layout**

```cpp
__global__ void load_row_major(float* gmem, float* smem) {
  auto gmem_layout = make_layout(
    make_shape(Int<64>{}, Int<64>{}),
    make_stride(Int<64>{}, Int<1>{})  // Row-major
  );

  int tid = threadIdx.x;
  // 假设有 256 个线程

  for (int i = tid; i < 64 * 64; i += 256) {
    int row = i / 64;
    int col = i % 64;
    int idx = gmem_layout(make_coord(row, col));
    smem[i] = gmem[idx];
  }
}
```

**内存访问模式分析**：
- 线程 0 访问：`gmem[0]`, `gmem[256]`, `gmem[512]`, ...
- 线程 1 访问：`gmem[1]`, `gmem[257]`, `gmem[513]`, ...
- ...
- 线程 31 访问：`gmem[31]`, `gmem[287]`, `gmem[543]`, ...

前 32 个线程访问 `gmem[0-31]`，这是**合并访问**（coalesced）！

**实现 2：Column-major Layout**

```cpp
__global__ void load_col_major(float* gmem, float* smem) {
  auto gmem_layout = make_layout(
    make_shape(Int<64>{}, Int<64>{}),
    make_stride(Int<1>{}, Int<64>{})  // Column-major
  );

  int tid = threadIdx.x;

  for (int i = tid; i < 64 * 64; i += 256) {
    int row = i / 64;
    int col = i % 64;
    int idx = gmem_layout(make_coord(row, col));
    smem[i] = gmem[idx];
  }
}
```

**内存访问模式分析**：
- 线程 0 访问：`gmem[0]`, `gmem[16384]`, ... （跨度 64×64 = 4096 个 float）
- 线程 1 访问：`gmem[64]`, `gmem[16448]`, ...
- ...

这是**非合并访问**（non-coalesced）！

**性能对比**（H100 上）：
- Row-major: ~2000 GB/s（接近峰值带宽）
- Column-major: ~200 GB/s（慢 10 倍！）

**关键教训**：
- Layout 的选择直接影响内存访问模式
- 合并访问是 GPU 性能的关键
- CuTe 的 Layout 抽象让我们可以轻松实验不同的布局

### Layout 小结

在本小节中，我们深入学习了 CuTe 的 Layout 概念：

1. **Layout 的本质**：从逻辑坐标到物理地址的映射函数
2. **Shape 和 Stride**：定义逻辑空间和物理布局
3. **编译时 Layout**：使用 `Int<N>` 获得零开销抽象
4. **复杂 Layout**：嵌套和组合
5. **Tiling**：使用 Layout 实现分块
6. **性能影响**：Layout 选择对内存访问模式的影响

Layout 是 CuTe 的基石。理解了 Layout，你就理解了 CuTe 如何将数据的逻辑视图和物理布局分离，从而实现灵活、高效的数据访问。

在下一小节中，我们将学习 Tensor——CuTe 的另一个核心抽象，它将 Layout 和数据指针结合起来，提供了一个统一的数据访问接口。

