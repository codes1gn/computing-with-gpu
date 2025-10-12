# Chapter 12: CuTe 操作 - Partition 和 Tile

## 1.1 为什么需要分区和分块

在 GPU 编程中，数据的组织和分配是性能优化的核心。一个典型的 GPU 程序需要处理以下问题：

### 问题 1：如何将大数据分配给多个线程块？

假设我们有一个 1024×1024 的矩阵，需要用 256 个线程块处理。每个线程块应该处理哪部分数据？

```cuda
// 传统 CUDA 方式：手动计算
__global__ void kernel(float* data, int M, int N) {
    int block_m = blockIdx.y * TILE_M;
    int block_n = blockIdx.x * TILE_N;
    
    // 每个 block 处理 [block_m:block_m+TILE_M, block_n:block_n+TILE_N]
    for (int i = 0; i < TILE_M; ++i) {
        for (int j = 0; j < TILE_N; ++j) {
            int global_i = block_m + i;
            int global_j = block_n + j;
            if (global_i < M && global_j < N) {
                data[global_i * N + global_j] = /* ... */;
            }
        }
    }
}
```

这种方式的问题：
- 索引计算复杂且容易出错
- 边界检查繁琐
- 难以改变分块策略

### 问题 2：如何在线程块内进一步分配数据给线程？

每个线程块内有 256 个线程，如何分配 64×64 的数据块？

```cuda
// 传统方式：更复杂的索引计算
__global__ void kernel(float* data) {
    int thread_m = threadIdx.y;
    int thread_n = threadIdx.x;
    
    // 每个线程处理多个元素
    for (int i = thread_m; i < TILE_M; i += blockDim.y) {
        for (int j = thread_n; j < TILE_N; j += blockDim.x) {
            // 处理 data[i][j]
        }
    }
}
```

### 问题 3：如何实现复杂的数据分配模式？

某些算法需要特殊的数据分配模式，例如：
- 交错分配（避免 bank conflict）
- 循环分配（负载均衡）
- 分层分配（多级并行）

传统 CUDA 实现这些模式需要大量的索引计算代码。

## 1.2 CuTe 的解决方案

CuTe 通过 **Layout 代数** 提供了优雅的解决方案。核心思想是：

> **将数据分配问题转化为 Layout 的数学运算**

### Division（除法）操作

Division 将一个 Layout 分解成两部分：
- **Tile**：每个分块的内部结构
- **Rest**：分块的排列方式

```cpp
// 原始 Layout：1024×1024
auto layout = make_layout(make_shape(1024, 1024));

// 分成 64×64 的 tile
auto tiler = make_shape(_64{}, _64{});

// Division 操作
auto divided = logical_divide(layout, tiler);
// 结果：((64, 64), (16, 16))
//       ^^^^^^^^  ^^^^^^^^^^
//       tile 内部  tile 排列
```

### Product（乘法）操作

Product 将一个 Layout 复制多次，形成更大的 Layout：

```cpp
// 基础 tile：64×64
auto tile = make_layout(make_shape(_64{}, _64{}));

// 复制成 16×16 的排列
auto replication = make_layout(make_shape(_16{}, _16{}));

// Product 操作
auto product = logical_product(tile, replication);
// 结果：((64, 16), (64, 16))
//       ^^^^^^^^  ^^^^^^^^^^
//       tile 内部  tile 排列
```

## 1.3 Division 和 Product 的关系

Division 和 Product 是互逆的操作：

```cpp
auto layout = make_layout(make_shape(1024, 1024));
auto tiler = make_shape(_64{}, _64{});

// Division
auto divided = logical_divide(layout, tiler);  // ((64,64), (16,16))

// Product（逆操作）
auto tile = layout<0>(divided);     // (64, 64)
auto rest = layout<1>(divided);     // (16, 16)
auto reconstructed = logical_product(tile, rest);
// reconstructed 等价于 layout
```

这种对偶性使得我们可以灵活地在"整体视图"和"分块视图"之间切换。

## 1.4 分区和分块的应用场景

### 场景 1：Threadblock 级别的数据分配

```cpp
// 全局数据
auto gmem = make_tensor(ptr, make_shape(M, N));

// 分成 threadblock tile
auto tb_tiler = make_shape(_128{}, _128{});
auto tiled = zipped_divide(gmem, tb_tiler);

// 每个 threadblock 获取自己的 tile
int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
auto tb_tile = tiled(_, tb_idx);  // (128, 128)
```

### 场景 2：Thread 级别的数据分配

```cpp
// Threadblock 的数据
auto tb_data = make_tensor(smem_ptr, make_shape(_128{}, _128{}));

// 分配给 256 个线程
auto thread_tiler = make_shape(_8{}, _8{});
auto tiled = zipped_divide(tb_data, thread_tiler);

// 每个线程获取自己的数据
auto thread_data = tiled(threadIdx.x, _);
```

### 场景 3：多级分块

```cpp
// 全局 -> Threadblock -> Warp -> Thread
auto gmem = make_tensor(ptr, make_shape(1024, 1024));

// 第一级：Threadblock
auto tb_tile = inner_partition(gmem, make_shape(_128{}, _128{}), 
                               blockIdx.x);

// 第二级：Warp
auto warp_tile = inner_partition(tb_tile, make_shape(_32{}, _32{}), 
                                warp_id);

// 第三级：Thread
auto thread_tile = local_partition(warp_tile, make_shape(_8{}, _8{}), 
                                  lane_id);
```

### 场景 4：复杂的分配模式

```cpp
// 使用 TV Layout 实现交错分配
auto tv_layout = make_layout(
    make_shape(make_shape(_32{}, _4{}), _8{}),  // (Thread, Value)
    make_stride(make_stride(_4{}, _1{}), _128{})
);

auto tensor = make_tensor(ptr, make_shape(_128{}, _256{}));
auto tv_tensor = composition(tensor, tv_layout);

// 每个线程获取交错的数据
auto thread_data = tv_tensor(threadIdx.x, _);
```

## 1.5 本章学习路线

本章将深入学习 CuTe 的分区和分块操作，内容组织如下：

### 第 2 节：Division 操作详解

- **logical_divide**：基础的除法操作
- **zipped_divide**：压缩分块（最常用）
- **tiled_divide**：分层分块
- **flat_divide**：扁平分块
- Division 的数学原理和实现

### 第 3 节：Product 操作详解

- **logical_product**：基础的乘法操作
- **blocked_product**：块状复制
- **raked_product**：交错复制
- **zipped_product** 和 **tiled_product**
- Product 的数学原理和实现

### 第 4 节：Partitioning 策略

- **inner_partition**：保留 tile 模式
- **outer_partition**：保留 rest 模式
- **local_partition**：基于 Layout 的分区
- **Thread-Value (TV) partitioning**
- 多级分区策略

### 第 5 节：实战案例

- GEMM 中的分块策略
- 卷积中的数据分配
- 优化内存访问模式
- 避免 bank conflict 的分区技巧

## 1.6 核心概念预览

在深入学习之前，先了解几个核心概念：

### Tiler（分块器）

Tiler 定义了如何分块。它可以是：

```cpp
// 1. 简单的 Shape
auto tiler = make_shape(_64{}, _64{});

// 2. Layout（包含 Shape 和 Stride）
auto tiler = make_layout(make_shape(_64{}, _64{}),
                        make_stride(_1{}, _64{}));

// 3. Tuple of Tilers（多模式）
auto tiler = make_tile(
    make_shape(_64{}, _64{}),  // 第一个模式的 tiler
    make_shape(_32{}, _32{})   // 第二个模式的 tiler
);
```

### Coordinate（坐标）

用于索引分块后的 Tensor：

```cpp
auto tiled = zipped_divide(tensor, tiler);

// 使用 _ 保留维度
auto tile_i = tiled(_, i);        // 第 i 个 tile
auto element_j = tiled(j, _);     // 每个 tile 的第 j 个元素

// 使用具体坐标
auto element = tiled(make_coord(2, 3), make_coord(1, 4));
// tile (1, 4) 的元素 (2, 3)
```

### Composition（组合）

Composition 是 Division 和 Product 的基础：

```cpp
// Division 的定义
auto divided = composition(layout, make_layout(tiler, complement(tiler)));

// Product 的定义
auto product = composition(layout, complement(layout));
```

理解 Composition 有助于理解 Division 和 Product 的工作原理。

## 1.7 数学基础

CuTe 的分区和分块操作建立在严格的数学基础上。

### Layout 作为函数

回顾 Layout 的定义：

> Layout 是从整数到整数的函数

```cpp
Layout: ℕ → ℕ
```

例如，`(4, 8):(2, 1)` 定义了函数：
```
f(i, j) = i * 2 + j * 1
```

### Division 的数学定义

Division 将函数 A 分解为两个函数的组合：

```
A ÷ B = A ∘ (B, B*)
```

其中：
- `B` 是 tiler（定义 tile 的内部结构）
- `B*` 是 B 的补集（定义 tile 的排列）
- `∘` 是函数组合

### Product 的数学定义

Product 将函数 A 复制多次：

```
A ⊗ B = (A, A* ∘ B)
```

其中：
- `A` 是基础 tile
- `A*` 是 A 的补集（定义复制的位置）
- `B` 定义复制的次数和顺序

### 对偶性

Division 和 Product 满足对偶关系：

```
(A ÷ B) ⊗ B ≈ A
(A ⊗ B) ÷ A ≈ B
```

这种对偶性在实际编程中非常有用。

## 1.8 性能考虑

### 静态 vs 动态

```cpp
// 静态：编译期计算，零开销
auto tiler = make_shape(_64{}, _64{});
auto divided = logical_divide(layout, tiler);

// 动态：运行时计算，可能有开销
int tile_size = 64;
auto tiler = make_shape(tile_size, tile_size);
auto divided = logical_divide(layout, tiler);
```

**建议**：尽可能使用静态 Shape 和 Stride。

### 内存访问模式

不同的分块策略会导致不同的内存访问模式：

```cpp
// 列主序分块：连续访问
auto tiler_col = make_layout(make_shape(_64{}, _64{}), LayoutLeft{});

// 行主序分块：跨步访问
auto tiler_row = make_layout(make_shape(_64{}, _64{}), LayoutRight{});
```

**建议**：根据算法特点选择合适的分块策略。

### 寄存器压力

分块大小会影响寄存器使用：

```cpp
// 小 tile：寄存器压力小，但可能增加循环开销
auto small_tile = make_shape(_8{}, _8{});

// 大 tile：寄存器压力大，但减少循环开销
auto large_tile = make_shape(_32{}, _32{});
```

**建议**：通过实验找到最佳的 tile 大小。

## 1.9 小结

本节介绍了分区和分块操作的基本概念：

1. **问题背景**：GPU 编程中的数据分配挑战
2. **CuTe 解决方案**：通过 Layout 代数实现优雅的分区和分块
3. **核心操作**：Division 和 Product
4. **应用场景**：多级分块、复杂分配模式
5. **数学基础**：Layout 作为函数，Division 和 Product 的定义
6. **性能考虑**：静态 vs 动态、内存访问、寄存器压力

在接下来的章节中，我们将深入学习每种操作的细节和应用。



---

## 2.1 logical_divide 的数学原理

`logical_divide` 是所有 division 操作的基础。它将一个 Layout 分解成两个模式：tile 和 rest。

### 数学定义

给定 Layout A 和 Tiler B，logical_divide 的定义为：

```
A ÷ B := A ∘ (B, B*)
```

其中：
- `B` 是 tiler，定义 tile 的内部结构
- `B*` 是 B 的补集（complement），定义 tile 的排列
- `∘` 是函数组合（composition）

### 实现步骤

```cpp
template <class LayoutA, class LayoutB>
auto logical_divide(LayoutA const& layout, LayoutB const& tiler) {
    // 1. 计算 tiler 的补集
    auto rest = complement(tiler, size(layout));
    
    // 2. 连接 tiler 和 rest
    auto combined = make_layout(tiler, rest);
    
    // 3. 组合 layout 和 combined
    return composition(layout, combined);
}
```

### 一维示例

```cpp
// Layout A: 24 个元素，步长为 2
auto A = make_layout(24, 2);  // 24:2

// Tiler B: 4 个元素，步长为 2
auto B = make_layout(4, 2);   // 4:2

// 计算 complement
// B* = (2, 3):(1, 8)  // 2 个元素步长 1，然后 3 个元素步长 8

// 连接 B 和 B*
// (B, B*) = (4, (2, 3)):(2, (1, 8))

// 组合 A 和 (B, B*)
auto result = logical_divide(A, B);
// result = ((2, 2), (2, 3)):((4, 1), (2, 8))
```

**可视化**：

```
原始 Layout A (24:2):
索引: 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
值:   0  2  4  6  8 10 12 14 16 18 20 22 24 26 28 30 32 34 36 38 40 42 44 46

Tiler B (4:2) 选择的元素（灰色标记）:
0  2  4  6 | 8 10 12 14 | 16 18 20 22 | ...
^^^^^^^^^   ^^^^^^^^^^^   ^^^^^^^^^^^
 tile 0      tile 1        tile 2

Division 结果：
- 第一个模式 (4)：tile 内的 4 个元素
- 第二个模式 (6)：6 个 tile
```

### 二维示例

```cpp
// Layout A: 9×32 的矩阵
auto A = make_layout(make_shape(9, 32),
                    make_stride(59, 13));

// Tiler B: 3×8
auto B = make_tile(make_layout(3, 3),    // 第一维：3 个元素，步长 3
                  make_layout(8, 2));    // 第二维：8 个元素，步长 2

// Division
auto result = logical_divide(A, B);
// result = ((3, 8), (3, 4))
//          ^^^^^^  ^^^^^^^^
//          tile    rest
```

**解释**：
- 原始矩阵是 9×32
- 分成 3×8 的 tile
- 第一维：9 / 3 = 3 个 tile
- 第二维：32 / 8 = 4 个 tile
- 结果：每个 tile 是 3×8，共有 3×4 = 12 个 tile

## 2.2 zipped_divide - 压缩分块

`zipped_divide` 是最常用的 division 操作。它将 tile 和 rest 模式"压缩"成两个独立的模式。

### 定义

```cpp
template <class Layout, class Tiler>
auto zipped_divide(Layout const& layout, Tiler const& tiler) {
    auto divided = logical_divide(layout, tiler);
    // 重新组织模式：((tile_modes...), (rest_modes...))
    return zip_modes(divided);
}
```

### 示例

```cpp
auto layout = make_layout(make_shape(8, 24));  // (8, 24)
auto tiler = make_shape(_4{}, _8{});           // 4×8 tile

auto result = zipped_divide(layout, tiler);
// result = ((4, 8), (2, 3))
//          ^^^^^^  ^^^^^^^^
//          tile    rest

// 访问方式
auto tile_1_2 = result(_, make_coord(1, 2));  // 第 (1, 2) 个 tile
auto elem_3_5 = result(make_coord(3, 5), _);  // 每个 tile 的第 (3, 5) 个元素
```

### 与 logical_divide 的区别

```cpp
auto layout = make_layout(make_shape(8, 24));
auto tiler = make_shape(_4{}, _8{});

// logical_divide: 保持原始维度结构
auto ld = logical_divide(layout, tiler);
// ((4, 2), (8, 3))
//  ^^^^    ^^^^
//  dim0    dim1

// zipped_divide: 压缩成 tile 和 rest
auto zd = zipped_divide(layout, tiler);
// ((4, 8), (2, 3))
//  ^^^^^^  ^^^^^^
//  tile    rest
```

### 使用场景

**场景 1：提取单个 tile**

```cpp
auto tiled = zipped_divide(tensor, make_shape(_16{}, _16{}));

// 提取第 5 个 tile（一维索引）
auto tile_5 = tiled(_, 5);

// 提取第 (2, 3) 个 tile（二维索引）
auto tile_2_3 = tiled(_, make_coord(2, 3));
```

**场景 2：遍历所有 tile**

```cpp
auto tiled = zipped_divide(tensor, make_shape(_16{}, _16{}));

for (int i = 0; i < size<1, 0>(tiled); ++i) {
    for (int j = 0; j < size<1, 1>(tiled); ++j) {
        auto tile = tiled(_, make_coord(i, j));
        process_tile(tile);
    }
}
```

**场景 3：Threadblock 分配**

```cpp
auto gmem = make_tensor(ptr, make_shape(M, N));
auto tiled = zipped_divide(gmem, make_shape(_128{}, _128{}));

// 每个 threadblock 获取一个 tile
int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
auto tb_tile = tiled(_, tb_idx);
```

## 2.3 tiled_divide - 分层分块

`tiled_divide` 保持原始的维度结构，在每个维度内部分成 tile 和 rest。

### 定义

```cpp
template <class Layout, class Tiler>
auto tiled_divide(Layout const& layout, Tiler const& tiler) {
    auto divided = logical_divide(layout, tiler);
    // 保持维度结构：((tile_0, rest_0), (tile_1, rest_1), ...)
    return divided;
}
```

### 示例

```cpp
auto layout = make_layout(make_shape(8, 24));
auto tiler = make_shape(_4{}, _8{});

auto result = tiled_divide(layout, tiler);
// result = ((4, 2), (8, 3))
//          ^^^^^^  ^^^^^^
//          dim0    dim1
//          tile,   tile,
//          rest    rest
```

### 访问方式

```cpp
auto tiled = tiled_divide(tensor, make_shape(_4{}, _8{}));

// 访问第一维的第 i 个 tile，第二维的第 j 个 tile
auto tile = tiled(make_coord(_, i), make_coord(_, j));

// 访问第一维的第 m 个元素（在 tile 内），第二维的第 n 个元素
auto elem = tiled(make_coord(m, _), make_coord(n, _));
```

### 使用场景

**场景：独立处理每个维度**

```cpp
auto tiled = tiled_divide(tensor, make_shape(_16{}, _32{}));

// 遍历第一维的 tile
for (int i = 0; i < size<0, 1>(tiled); ++i) {
    auto row_tiles = tiled(make_coord(_, i), _);
    process_row_tiles(row_tiles);
}

// 遍历第二维的 tile
for (int j = 0; j < size<1, 1>(tiled); ++j) {
    auto col_tiles = tiled(_, make_coord(_, j));
    process_col_tiles(col_tiles);
}
```

## 2.4 flat_divide - 扁平分块

`flat_divide` 将所有模式完全展平。

### 定义

```cpp
template <class Layout, class Tiler>
auto flat_divide(Layout const& layout, Tiler const& tiler) {
    auto divided = logical_divide(layout, tiler);
    // 完全展平：(tile_0, tile_1, ..., rest_0, rest_1, ...)
    return flatten(divided);
}
```

### 示例

```cpp
auto layout = make_layout(make_shape(8, 24));
auto tiler = make_shape(_4{}, _8{});

auto result = flat_divide(layout, tiler);
// result = (4, 8, 2, 3)
//          ^  ^  ^  ^
//          |  |  |  +-- rest_1 (第二维的 tile 数量)
//          |  |  +----- rest_0 (第一维的 tile 数量)
//          |  +-------- tile_1 (第二维的 tile 大小)
//          +----------- tile_0 (第一维的 tile 大小)
```

### 使用场景

**场景：需要独立访问每个维度的 tile 和 rest**

```cpp
auto tiled = flat_divide(tensor, make_shape(_16{}, _32{}));

// 访问第 (i, j) 个 tile 的第 (m, n) 个元素
auto elem = tiled(m, n, i, j);

// 遍历
for (int i = 0; i < size<2>(tiled); ++i) {      // rest_0
    for (int j = 0; j < size<3>(tiled); ++j) {  // rest_1
        for (int m = 0; m < size<0>(tiled); ++m) {  // tile_0
            for (int n = 0; n < size<1>(tiled); ++n) {  // tile_1
                process(tiled(m, n, i, j));
            }
        }
    }
}
```

## 2.5 Division 操作对比

| 操作 | 结果形状 | 适用场景 |
|------|---------|---------|
| `logical_divide` | `((tile_0, rest_0), (tile_1, rest_1), ...)` | 保持维度结构 |
| `zipped_divide` | `((tile_0, tile_1, ...), (rest_0, rest_1, ...))` | 提取完整 tile |
| `tiled_divide` | 同 `logical_divide` | 独立处理维度 |
| `flat_divide` | `(tile_0, tile_1, ..., rest_0, rest_1, ...)` | 完全展平访问 |

### 选择指南

```cpp
// 1. 需要提取完整的 tile -> zipped_divide
auto tile = zipped_divide(tensor, tiler)(_, tile_idx);

// 2. 需要独立处理每个维度 -> tiled_divide
auto row_tiles = tiled_divide(tensor, tiler)(make_coord(_, i), _);

// 3. 需要完全控制索引 -> flat_divide
auto elem = flat_divide(tensor, tiler)(m, n, i, j);

// 4. 需要保持原始结构 -> logical_divide
auto divided = logical_divide(tensor, tiler);
```

## 2.6 Complement 操作

Complement 是 division 的核心组件，它计算"剩余"的部分。

### 定义

给定 Layout A 和目标大小 M，complement 计算一个 Layout B，使得：

```
(A, B) 的 cosize >= M
```

并且 A 和 B 的值域不相交。

### 示例

```cpp
// A = 4:1，目标大小 24
auto A = make_layout(4, 1);
auto B = complement(A, 24);
// B = 6:4
// (A, B) = (4, 6):(1, 4) 的 cosize = 24

// A = 6:4，目标大小 24
auto A = make_layout(6, 4);
auto B = complement(A, 24);
// B = 4:1
// (A, B) = (6, 4):(4, 1) 的 cosize = 24

// A = 4:2，目标大小 24
auto A = make_layout(4, 2);
auto B = complement(A, 24);
// B = (2, 3):(1, 8)
// (A, B) = (4, (2, 3)):(2, (1, 8)) 的 cosize = 24
```

### Complement 的可视化

```
A = 4:2 (选择 0, 2, 4, 6)
目标大小 = 24

0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
^     ^     ^     ^
A 选择的元素

B = (2, 3):(1, 8) 填充剩余部分
0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
   ^        ^        ^        ^        ^        ^
   B 的第一层 (2:1)

0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
   ^                 ^                 ^
   B 的第二层 (3:8)
```

## 2.7 Division 的实际应用

### 应用 1：矩阵分块加载

```cpp
template <class GmemTensor, class SmemTensor>
__device__ void load_matrix_tiles(GmemTensor const& gmem, 
                                  SmemTensor& smem) {
    // 分成 16×16 的 tile
    auto tiled_gmem = zipped_divide(gmem, make_shape(_16{}, _16{}));
    
    // 计算当前 threadblock 负责的 tile
    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x;
    
    // 提取 tile
    auto gmem_tile = tiled_gmem(_, make_coord(tile_m, tile_n));
    
    // 加载到共享内存
    copy(gmem_tile, smem);
}
```

### 应用 2：多级分块

```cpp
__device__ void multi_level_tiling() {
    auto gmem = make_tensor(ptr, make_shape(1024, 1024));
    
    // 第一级：Threadblock tile (128×128)
    auto tb_tiled = zipped_divide(gmem, make_shape(_128{}, _128{}));
    auto tb_tile = tb_tiled(_, blockIdx.x);
    
    // 第二级：Warp tile (32×32)
    auto warp_tiled = zipped_divide(tb_tile, make_shape(_32{}, _32{}));
    int warp_id = threadIdx.x / 32;
    auto warp_tile = warp_tiled(_, warp_id);
    
    // 第三级：Thread tile (8×8)
    auto thread_tiled = zipped_divide(warp_tile, make_shape(_8{}, _8{}));
    int lane_id = threadIdx.x % 32;
    auto thread_tile = thread_tiled(_, lane_id);
}
```

### 应用 3：流水线分块

```cpp
template <int NUM_STAGES>
__device__ void pipelined_gemm() {
    auto gmem_A = make_tensor(A_ptr, make_shape(M, K));
    
    // 将 K 维度分成多个 stage
    auto tiled_A = zipped_divide(gmem_A, 
                                make_shape(TILE_M, TILE_K));
    
    // 流水线循环
    for (int k = 0; k < size<1, 1>(tiled_A); ++k) {
        // 提取第 k 个 K-tile
        auto A_k = tiled_A(_, make_coord(_, k));
        
        // 异步加载
        copy_async(A_k, smem[k % NUM_STAGES]);
        
        // 计算前一个 stage
        if (k >= NUM_STAGES) {
            compute(smem[(k - NUM_STAGES) % NUM_STAGES]);
        }
    }
}
```

## 2.8 性能优化技巧

### 技巧 1：使用静态 Tiler

```cpp
// 好：编译期已知，零开销
auto tiled = zipped_divide(tensor, make_shape(_16{}, _16{}));

// 不好：运行时确定
int tile_size = 16;
auto tiled = zipped_divide(tensor, make_shape(tile_size, tile_size));
```

### 技巧 2：选择合适的 Division 操作

```cpp
// 如果只需要提取 tile -> zipped_divide
auto tile = zipped_divide(tensor, tiler)(_, idx);

// 如果需要遍历 tile 内的元素 -> logical_divide 或 tiled_divide
auto divided = logical_divide(tensor, tiler);
for (int i = 0; i < size<0, 0>(divided); ++i) {
    // ...
}
```

### 技巧 3：避免不必要的 Division

```cpp
// 不好：重复 divide
for (int i = 0; i < N; ++i) {
    auto tiled = zipped_divide(tensor, tiler);  // 每次都重新计算
    auto tile = tiled(_, i);
}

// 好：只 divide 一次
auto tiled = zipped_divide(tensor, tiler);
for (int i = 0; i < N; ++i) {
    auto tile = tiled(_, i);
}
```

## 2.9 小结

本节深入讲解了 Division 操作：

1. **logical_divide**：基础操作，A ÷ B = A ∘ (B, B*)
2. **zipped_divide**：压缩分块，最常用
3. **tiled_divide**：分层分块，保持维度结构
4. **flat_divide**：扁平分块，完全展开
5. **complement**：计算补集，Division 的核心
6. **实际应用**：矩阵分块、多级分块、流水线
7. **性能优化**：静态 tiler、选择合适的操作、避免重复计算

在下一节中，我们将学习 Product 操作，它是 Division 的对偶操作。



---

## 3.1 Product 的数学定义

Product 是 Division 的对偶操作。它将一个 Layout 复制多次，形成更大的 Layout。

### 数学定义

给定 Layout A 和 Layout B，它们的 Product C = A ⊗ B 定义为：

```
C = (A, A* ∘ B)
```

其中：
- `A` 是基础 tile
- `A*` 是 A 的补集（complement）
- `B` 定义复制的次数和顺序
- `∘` 是函数组合（composition）

### 对偶性

Product 和 Division 满足对偶关系：

```
(A ÷ B) ⊗ B ≈ A
(A ⊗ B) ÷ A ≈ B
```

这意味着：
- Division 将大 Layout 分解成小 tile
- Product 将小 tile 复制成大 Layout

## 3.2 logical_product 的基本原理

`logical_product` 是所有 product 操作的基础。

### 实现步骤

```cpp
template <class LayoutA, class LayoutB>
auto logical_product(LayoutA const& layout_a, LayoutB const& layout_b) {
    // 1. 计算 A 的补集
    auto rest = complement(layout_a);
    
    // 2. 组合 rest 和 B
    auto composed_rest = composition(rest, layout_b);
    
    // 3. 连接 A 和 composed_rest
    return make_layout(layout_a, composed_rest);
}
```

### 一维示例

```cpp
// Layout A: 4 个元素，步长为 1
auto A = make_layout(4, 1);  // 4:1

// Layout B: 6 个元素，步长为 1
auto B = make_layout(6, 1);  // 6:1

// Product C = A ⊗ B
auto C = logical_product(A, B);
// C = (4, 6):(1, 4)
// 总共 24 个元素

// 验证
C(0, 0) == 0   // 第 0 个 tile 的第 0 个元素
C(1, 0) == 1   // 第 0 个 tile 的第 1 个元素
C(0, 1) == 4   // 第 1 个 tile 的第 0 个元素
C(1, 1) == 5   // 第 1 个 tile 的第 1 个元素
```

**可视化**：

```
Layout A (4:1):
0  1  2  3

Layout B (6:1) 定义复制 6 次:
复制 0: 0  1  2  3
复制 1: 4  5  6  7
复制 2: 8  9 10 11
复制 3: 12 13 14 15
复制 4: 16 17 18 19
复制 5: 20 21 22 23

Product C (4, 6):(1, 4):
索引 (i, j): C(i, j) = i + j * 4
```

### 二维示例

```cpp
// Layout A: 4×8 的 tile
auto A = make_layout(make_shape(4, 8),
                    make_stride(1, 4));

// Layout B: 复制成 3×2 的排列
auto B = make_layout(make_shape(3, 2),
                    make_stride(1, 3));

// Product C = A ⊗ B
auto C = logical_product(A, B);
// C = ((4, 8), (3, 2)):((1, 4), (32, 96))
// 总形状：12×16
```

## 3.3 blocked_product - 块状复制

`blocked_product` 将 tile 按块状方式复制，保持原始的维度结构。

### 定义

```cpp
template <class LayoutA, class LayoutB>
auto blocked_product(LayoutA const& layout_a, LayoutB const& layout_b) {
    auto product = logical_product(layout_a, layout_b);
    // 保持维度结构：((tile_0, rest_0), (tile_1, rest_1), ...)
    return product;
}
```

### 示例

```cpp
auto A = make_layout(make_shape(4, 8));   // 4×8 tile
auto B = make_layout(make_shape(3, 2));   // 3×2 复制

auto C = blocked_product(A, B);
// C = ((4, 3), (8, 2)):((1, 4), (4, 32))
//     ^^^^^^  ^^^^^^
//     dim0    dim1
//     tile,   tile,
//     rest    rest
```

**可视化**：

```
原始 tile A (4×8):
+---+---+---+---+---+---+---+---+
|   |   |   |   |   |   |   |   |  4 行
+---+---+---+---+---+---+---+---+
            8 列

复制模式 B (3×2):
+---+---+
|   |   |  3 行
+---+---+
  2 列

结果 C (12×16):
+-------+-------+
|  A    |  A    |
|       |       |
+-------+-------+
|  A    |  A    |
|       |       |
+-------+-------+
|  A    |  A    |
|       |       |
+-------+-------+
```

### 使用场景

**场景 1：创建重复的 tile 模式**

```cpp
// 创建一个 8×8 的基础 tile
auto tile = make_layout(make_shape(_8{}, _8{}));

// 复制成 4×4 的排列（总共 32×32）
auto replication = make_layout(make_shape(_4{}, _4{}));

auto tiled_layout = blocked_product(tile, replication);
// 可以用于定义 threadblock 的数据分配
```

**场景 2：扩展小矩阵**

```cpp
// 小矩阵：2×2
auto small = make_layout(make_shape(_2{}, _2{}));

// 扩展成 8×8（每个维度复制 4 次）
auto large = blocked_product(small, make_shape(_4{}, _4{}));
```

## 3.4 raked_product - 交错复制

`raked_product` 将 tile 按交错方式复制，用于实现特殊的访问模式。

### 定义

```cpp
template <class LayoutA, class LayoutB>
auto raked_product(LayoutA const& layout_a, LayoutB const& layout_b) {
    auto product = logical_product(layout_a, layout_b);
    // 交错排列：将 rest 模式插入到 tile 模式中
    return interleave_modes(product);
}
```

### 示例

```cpp
auto A = make_layout(make_shape(4, 8));   // 4×8 tile
auto B = make_layout(make_shape(3, 2));   // 3×2 复制

auto C = raked_product(A, B);
// C = ((4, 3), (8, 2)):((1, 4), (4, 32))
// 但访问模式是交错的
```

**可视化**：

```
blocked_product (块状):
Tile 0 | Tile 1
Tile 2 | Tile 3
Tile 4 | Tile 5

raked_product (交错):
T0 T2 T4 | T1 T3 T5
每个 tile 的元素交错排列
```

### 使用场景

**场景：避免 bank conflict**

```cpp
// 定义交错的访问模式
auto tile = make_layout(make_shape(_32{}, _8{}));
auto replication = make_layout(make_shape(_4{}, _1{}));

// 使用 raked_product 创建交错模式
auto raked = raked_product(tile, replication);

// 这样可以让相邻的线程访问不同的 bank
```

## 3.5 zipped_product 和 tiled_product

这两个操作是 `zipped_divide` 和 `tiled_divide` 的逆操作。

### zipped_product

```cpp
template <class LayoutA, class LayoutB>
auto zipped_product(LayoutA const& layout_a, LayoutB const& layout_b) {
    auto product = logical_product(layout_a, layout_b);
    // 压缩成两个模式：(tile_modes..., rest_modes...)
    return zip_modes(product);
}
```

**示例**：

```cpp
auto A = make_layout(make_shape(4, 8));
auto B = make_layout(make_shape(3, 2));

auto C = zipped_product(A, B);
// C = ((4, 8), (3, 2)):((1, 4), (32, 96))
//     ^^^^^^  ^^^^^^
//     tile    rest
```

### tiled_product

```cpp
template <class LayoutA, class LayoutB>
auto tiled_product(LayoutA const& layout_a, LayoutB const& layout_b) {
    // 等价于 logical_product
    return logical_product(layout_a, layout_b);
}
```

## 3.6 Product 操作对比

| 操作 | 结果形状 | 适用场景 |
|------|---------|---------|
| `logical_product` | `(A, A* ∘ B)` | 基础操作 |
| `blocked_product` | `((tile_0, rest_0), (tile_1, rest_1), ...)` | 块状复制 |
| `raked_product` | 交错排列 | 避免 bank conflict |
| `zipped_product` | `((tile_modes...), (rest_modes...))` | 压缩表示 |
| `tiled_product` | 同 `logical_product` | 保持维度结构 |

### 选择指南

```cpp
// 1. 需要块状复制 -> blocked_product
auto tiled = blocked_product(tile, replication);

// 2. 需要交错访问 -> raked_product
auto raked = raked_product(tile, replication);

// 3. 需要压缩表示 -> zipped_product
auto zipped = zipped_product(tile, replication);

// 4. 基础操作 -> logical_product
auto product = logical_product(tile, replication);
```

## 3.7 Product 和 Division 的互逆性

### 验证互逆性

```cpp
// 原始 Layout
auto layout = make_layout(make_shape(12, 16));

// Division
auto tiler = make_shape(_4{}, _8{});
auto divided = zipped_divide(layout, tiler);
// divided = ((4, 8), (3, 2))

// 提取 tile 和 rest
auto tile = layout<0>(divided);  // (4, 8)
auto rest = layout<1>(divided);  // (3, 2)

// Product（重建）
auto reconstructed = zipped_product(tile, rest);
// reconstructed 应该等价于 layout

// 验证
assert(size(reconstructed) == size(layout));
assert(cosize(reconstructed) == cosize(layout));
```

### 实际应用

```cpp
// 1. 分解大矩阵
auto matrix = make_tensor(ptr, make_shape(128, 256));
auto tiled = zipped_divide(matrix, make_shape(_16{}, _32{}));

// 2. 处理每个 tile
for (int i = 0; i < size<1>(tiled); ++i) {
    auto tile = tiled(_, i);
    process_tile(tile);
}

// 3. 如果需要，可以用 product 重建
auto tile_layout = layout<0>(tiled);
auto rest_layout = layout<1>(tiled);
auto rebuilt = zipped_product(tile_layout, rest_layout);
```

## 3.8 Product 的实际应用

### 应用 1：创建重复模式

```cpp
// 创建一个 swizzle 模式并复制
template <int TILE_M, int TILE_N, int NUM_TILES>
auto create_swizzled_layout() {
    // 基础 swizzle tile
    auto tile = make_layout(
        make_shape(Int<TILE_M>{}, Int<TILE_N>{}),
        make_stride(Int<TILE_N + 1>{}, Int<1>{})  // +1 避免 bank conflict
    );
    
    // 复制多次
    auto replication = make_layout(Int<NUM_TILES>{});
    
    return blocked_product(tile, replication);
}
```

### 应用 2：扩展小 Layout

```cpp
// 将一个小的访问模式扩展到大矩阵
template <class SmallLayout>
auto expand_layout(SmallLayout const& small, int num_repeats_m, int num_repeats_n) {
    auto replication = make_layout(make_shape(num_repeats_m, num_repeats_n));
    return blocked_product(small, replication);
}

// 使用
auto small = make_layout(make_shape(_8{}, _8{}));
auto large = expand_layout(small, 16, 32);  // 扩展到 128×256
```

### 应用 3：构建分层结构

```cpp
// 构建多级 tile 结构
auto thread_tile = make_layout(make_shape(_8{}, _8{}));
auto warp_replication = make_layout(make_shape(_4{}, _4{}));
auto warp_tile = blocked_product(thread_tile, warp_replication);

auto block_replication = make_layout(make_shape(_2{}, _2{}));
auto block_tile = blocked_product(warp_tile, block_replication);

// block_tile 现在是 64×64 的 Layout
```

### 应用 4：TV Layout 的构建

```cpp
// 使用 product 构建 Thread-Value Layout
auto value_layout = make_layout(make_shape(_8{}));  // 每个线程 8 个值
auto thread_layout = make_layout(make_shape(_32{})); // 32 个线程

// 构建 TV Layout
auto tv_layout = blocked_product(value_layout, thread_layout);
// tv_layout = (8, 32):(1, 8)
// 可以用 tv_layout(v, t) 访问线程 t 的第 v 个值
```

## 3.9 Product 的性能考虑

### 考虑 1：静态 vs 动态

```cpp
// 好：编译期计算
auto tile = make_layout(Shape<_4, _8>{});
auto replication = make_layout(Shape<_3, _2>{});
auto product = blocked_product(tile, replication);

// 不好：运行时计算
int m = 4, n = 8;
auto tile = make_layout(make_shape(m, n));
auto product = blocked_product(tile, replication);
```

### 考虑 2：内存访问模式

```cpp
// blocked_product: 连续的块
auto blocked = blocked_product(tile, replication);
// 访问模式：tile0 完整，然后 tile1 完整，...

// raked_product: 交错访问
auto raked = raked_product(tile, replication);
// 访问模式：tile0[0], tile1[0], ..., tile0[1], tile1[1], ...
```

**建议**：根据算法的访问模式选择合适的 product 操作。

### 考虑 3：寄存器使用

```cpp
// 小 tile：寄存器压力小
auto small_tile = make_layout(make_shape(_4{}, _4{}));
auto product = blocked_product(small_tile, replication);

// 大 tile：寄存器压力大
auto large_tile = make_layout(make_shape(_16{}, _16{}));
auto product = blocked_product(large_tile, replication);
```

## 3.10 Product 的调试

### 使用 print_layout 可视化

```cpp
auto tile = make_layout(make_shape(_4{}, _8{}));
auto replication = make_layout(make_shape(_3{}, _2{}));
auto product = blocked_product(tile, replication);

print_layout(product);
// 输出 2D 表格，显示 product 的映射关系
```

### 验证 Product 的正确性

```cpp
auto tile = make_layout(...);
auto replication = make_layout(...);
auto product = blocked_product(tile, replication);

// 验证大小
assert(size(product) == size(tile) * size(replication));

// 验证 cosize
assert(cosize(product) >= cosize(tile) * cosize(replication));
```

### 检查对偶性

```cpp
auto layout = make_layout(make_shape(12, 16));
auto tiler = make_shape(_4{}, _8{});

// Division
auto divided = zipped_divide(layout, tiler);
auto tile = layout<0>(divided);
auto rest = layout<1>(divided);

// Product（重建）
auto rebuilt = zipped_product(tile, rest);

// 验证
assert(size(rebuilt) == size(layout));
```

## 3.11 小结

本节深入讲解了 Product 操作：

1. **数学定义**：C = (A, A* ∘ B)
2. **logical_product**：基础操作
3. **blocked_product**：块状复制
4. **raked_product**：交错复制
5. **zipped_product** 和 **tiled_product**：不同的表示方式
6. **互逆性**：Product 和 Division 的对偶关系
7. **实际应用**：重复模式、扩展 Layout、分层结构、TV Layout
8. **性能考虑**：静态 vs 动态、内存访问、寄存器使用
9. **调试技巧**：print_layout、验证、对偶性检查

在下一节中，我们将学习 Partitioning 策略，它是 Division 和 Product 的高级应用。



---

## 4.1 Partitioning 的核心概念

Partitioning（分区）是将数据在多个执行单元（线程、warp、threadblock）之间分配的过程。它是并行编程的核心。

### 两种基本策略

CuTe 提供了两种互补的 partitioning 策略：

1. **Inner Partitioning**：保留 tile 模式，分配完整的 tile
2. **Outer Partitioning**：保留 rest 模式，分配跨 tile 的元素

### 数学基础

Partitioning 基于 Division 操作：

```cpp
// Division: Tensor -> ((tile), (rest))
auto divided = zipped_divide(tensor, tiler);

// Inner partition: 选择一个 tile
auto tile = divided(_, tile_idx);  // 保留 tile 模式

// Outer partition: 选择一个位置，跨所有 tile
auto elements = divided(elem_idx, _);  // 保留 rest 模式
```

## 4.2 Inner Partitioning（内部分区）

Inner partitioning 给每个执行单元分配一个完整的 tile。

### 定义

```cpp
template <class Tensor, class Tiler, class Index>
auto inner_partition(Tensor const& tensor, 
                    Tiler const& tiler,
                    Index const& index) {
    auto divided = zipped_divide(tensor, tiler);
    return divided(_, index);  // 保留 tile 模式
}
```

### 一维示例

```cpp
// 原始 Tensor：128 个元素
auto tensor = make_tensor(ptr, 128);

// Tiler：每个 tile 16 个元素
auto tiler = make_shape(_16{});

// Inner partition：给第 3 个执行单元分配第 3 个 tile
auto tile_3 = inner_partition(tensor, tiler, 3);
// tile_3 包含元素 [48, 49, ..., 63]（16 个元素）
```

**可视化**：

```
原始 Tensor (128 个元素):
[0...15][16...31][32...47][48...63][64...79]...[112...127]
  tile0   tile1    tile2    tile3    tile4       tile7

inner_partition(tensor, 16, 3):
返回 tile3: [48...63]
```

### 二维示例

```cpp
// 原始 Tensor：128×256 的矩阵
auto tensor = make_tensor(ptr, make_shape(128, 256));

// Tiler：每个 tile 是 16×32
auto tiler = make_shape(_16{}, _32{});

// Inner partition：给 threadblock (2, 3) 分配对应的 tile
int tb_idx = make_coord(2, 3);
auto tb_tile = inner_partition(tensor, tiler, tb_idx);
// tb_tile 是一个 16×32 的子矩阵
```

### 使用场景

**场景 1：Threadblock 级别的分配**

```cpp
__global__ void kernel(float* data, int M, int N) {
    // 全局内存 Tensor
    auto gmem = make_tensor(make_gmem_ptr(data), make_shape(M, N));
    
    // 每个 threadblock 处理一个 128×128 的 tile
    auto tiler = make_shape(_128{}, _128{});
    
    // 当前 threadblock 的 tile
    int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
    auto tb_tile = inner_partition(gmem, tiler, tb_idx);
    
    // tb_tile 是当前 threadblock 负责的数据
}
```

**场景 2：Warp 级别的分配**

```cpp
__device__ void warp_level_partition() {
    __shared__ float smem[128 * 128];
    auto smem_tensor = make_tensor(make_smem_ptr(smem), 
                                  make_shape(_128{}, _128{}));
    
    // 每个 warp 处理一个 32×32 的 tile
    auto tiler = make_shape(_32{}, _32{});
    
    int warp_id = threadIdx.x / 32;
    auto warp_tile = inner_partition(smem_tensor, tiler, warp_id);
    
    // warp_tile 是当前 warp 负责的数据
}
```

### local_tile 别名

`local_tile` 是 `inner_partition` 的另一个名字：

```cpp
// 这两个是等价的
auto tile1 = inner_partition(tensor, tiler, idx);
auto tile2 = local_tile(tensor, tiler, idx);
```

## 4.3 Outer Partitioning（外部分区）

Outer partitioning 给每个执行单元分配跨多个 tile 的相同位置的元素。

### 定义

```cpp
template <class Tensor, class Tiler, class Index>
auto outer_partition(Tensor const& tensor,
                    Tiler const& tiler,
                    Index const& index) {
    auto divided = zipped_divide(tensor, tiler);
    return divided(index, _);  // 保留 rest 模式
}
```

### 一维示例

```cpp
// 原始 Tensor：128 个元素
auto tensor = make_tensor(ptr, 128);

// Tiler：每个 tile 16 个元素
auto tiler = make_shape(_16{});

// Outer partition：给第 5 个线程分配每个 tile 的第 5 个元素
auto thread_elements = outer_partition(tensor, tiler, 5);
// thread_elements 包含元素 [5, 21, 37, 53, 69, 85, 101, 117]（8 个元素）
```

**可视化**：

```
原始 Tensor (128 个元素):
[0...15][16...31][32...47][48...63][64...79]...[112...127]
  tile0   tile1    tile2    tile3    tile4       tile7

outer_partition(tensor, 16, 5):
返回: [5, 21, 37, 53, 69, 85, 101, 117]
      ↑   ↑   ↑   ↑   ↑   ↑    ↑    ↑
    tile0 tile1 ...              tile7
    的第5个元素
```

### 二维示例

```cpp
// 原始 Tensor：128×256 的矩阵
auto tensor = make_tensor(ptr, make_shape(128, 256));

// Tiler：每个 tile 是 16×32
auto tiler = make_shape(_16{}, _32{});

// Outer partition：给线程 (3, 5) 分配每个 tile 的 (3, 5) 位置
auto thread_elements = outer_partition(tensor, tiler, make_coord(3, 5));
// thread_elements 是一个 8×8 的矩阵（因为有 8×8 个 tile）
```

### 使用场景

**场景 1：Thread 级别的分配**

```cpp
__device__ void thread_level_partition() {
    __shared__ float smem[128 * 128];
    auto smem_tensor = make_tensor(make_smem_ptr(smem), 
                                  make_shape(_128{}, _128{}));
    
    // 定义 tile 大小
    auto tiler = make_shape(_8{}, _8{});
    
    // 每个线程处理每个 tile 的相同位置
    int tid = threadIdx.x;
    auto thread_elements = outer_partition(smem_tensor, tiler, tid);
    
    // thread_elements 包含跨所有 tile 的元素
}
```

**场景 2：循环处理**

```cpp
__device__ void process_all_tiles() {
    auto tensor = make_tensor(ptr, make_shape(128, 256));
    auto tiler = make_shape(_16{}, _32{});
    
    int tid = threadIdx.x;
    auto thread_elements = outer_partition(tensor, tiler, tid);
    
    // 遍历所有 tile
    for (int i = 0; i < size(thread_elements); ++i) {
        // 处理当前线程在第 i 个 tile 中的元素
        process(thread_elements(i));
    }
}
```

## 4.4 Local Partitioning（局部分区）

`local_partition` 是一个更高级的分区函数，它接受一个 Layout 而不是简单的 tiler。

### 定义

```cpp
template <class Tensor, class Layout, class Index>
auto local_partition(Tensor const& tensor,
                    Layout const& layout,
                    Index const& index) {
    // 1. 将 index 转换为坐标
    auto coord = layout.get_hier_coord(index);
    
    // 2. 使用 layout 的 shape 作为 tiler
    auto tiler = shape(layout);
    
    // 3. 执行 outer_partition
    return outer_partition(tensor, tiler, coord);
}
```

### 示例

```cpp
// 定义线程布局：8×8 的线程，行主序
auto thread_layout = make_layout(make_shape(_8{}, _8{}),
                                make_stride(_8{}, _1{}));

auto tensor = make_tensor(ptr, make_shape(128, 256));

// 线程 ID 5 对应的坐标是 (0, 5)（行主序）
int tid = 5;
auto thread_data = local_partition(tensor, thread_layout, tid);
```

### 与 outer_partition 的区别

```cpp
// outer_partition: 直接使用坐标
auto data1 = outer_partition(tensor, tiler, make_coord(0, 5));

// local_partition: 使用线程 ID，自动转换为坐标
auto thread_layout = make_layout(make_shape(_8{}, _8{}), LayoutRight{});
auto data2 = local_partition(tensor, thread_layout, 5);

// data1 和 data2 是等价的
```

### 使用场景

**场景：复杂的线程布局**

```cpp
// 定义一个复杂的线程布局（避免 bank conflict）
auto thread_layout = make_layout(
    make_shape(make_shape(_4{}, _8{}), _8{}),
    make_stride(make_stride(_8{}, _1{}), _32{})
);

auto tensor = make_tensor(smem_ptr, make_shape(_128{}, _128{}));

int tid = threadIdx.x;
auto thread_data = local_partition(tensor, thread_layout, tid);

// thread_data 根据复杂的布局分配数据
```

## 4.5 Thread-Value (TV) Partitioning

TV partitioning 是一种更灵活的分区策略，它显式地定义了线程和值之间的映射关系。

### 核心思想

TV Layout 定义了一个从 (Thread, Value) 到数据坐标的映射：

```
TV_Layout: (Thread_ID, Value_ID) -> (Data_Coord)
```

### 创建 TV Layout

```cpp
// 示例：8 个线程，每个线程 4 个值，映射到 4×8 的数据
auto tv_layout = make_layout(
    make_shape(make_shape(_2{}, _4{}), make_shape(_2{}, _2{})),
    //         ^^^^^^^^^^^^^^^^       ^^^^^^^^^^^^^^^^
    //         Thread shape           Value shape
    make_stride(make_stride(_4{}, _1{}), make_stride(_2{}, _16{}))
    //          ^^^^^^^^^^^^^^^^^^       ^^^^^^^^^^^^^^^^^^^
    //          Thread stride            Value stride
);

// 这个 TV Layout 定义了：
// - 8 个线程（2×4 的布局）
// - 每个线程 4 个值（2×2 的布局）
// - 总共映射到 4×8 的数据
```

### 使用 TV Layout

```cpp
auto tensor = make_tensor(ptr, make_shape(_4{}, _8{}));

// 应用 TV Layout
auto tv_tensor = composition(tensor, tv_layout);
// tv_tensor 的形状是 ((2, 4), (2, 2))
//                     ^^^^^^  ^^^^^^
//                     Thread  Value

// 每个线程获取自己的值
int tid = threadIdx.x;
auto thread_values = tv_tensor(tid, _);  // 形状是 (2, 2)
```

### TV Layout 的优势

1. **完全控制**：精确控制每个线程访问哪些数据
2. **优化访问模式**：可以设计避免 bank conflict 的模式
3. **灵活性**：支持复杂的交错和分块模式

### 实际示例

**示例 1：列主序访问**

```cpp
// 每个线程处理一列
auto tv_col_major = make_layout(
    make_shape(Int<128>{}, Int<32>{}),  // (Thread, Value)
    make_stride(Int<1>{}, Int<128>{})   // 列主序
);

auto tensor = make_tensor(ptr, make_shape(_128{}, _256{}));
auto tv_tensor = composition(tensor, tv_col_major);

int tid = threadIdx.x;
auto thread_column = tv_tensor(tid, _);  // 一列数据
```

**示例 2：交错访问**

```cpp
// 交错访问模式（避免 bank conflict）
auto tv_interleaved = make_layout(
    make_shape(make_shape(_32{}, _4{}), _8{}),
    make_stride(make_stride(_4{}, _1{}), _128{})
);

auto smem_tensor = make_tensor(smem_ptr, make_shape(_128{}, _256{}));
auto tv_tensor = composition(smem_tensor, tv_interleaved);

int tid = threadIdx.x;
auto thread_data = tv_tensor(tid, _);
```

## 4.6 多级 Partitioning

在实际应用中，经常需要多级 partitioning。

### 三级 Partitioning 示例

```cpp
__global__ void multi_level_partition_kernel(float* data, int M, int N) {
    // 全局内存 Tensor
    auto gmem = make_tensor(make_gmem_ptr(data), make_shape(M, N));
    
    // 第一级：Threadblock 分区
    auto tb_tiler = make_shape(_128{}, _128{});
    int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
    auto tb_tile = inner_partition(gmem, tb_tiler, tb_idx);
    
    // 第二级：Warp 分区
    auto warp_tiler = make_shape(_32{}, _32{});
    int warp_id = threadIdx.x / 32;
    auto warp_tile = inner_partition(tb_tile, warp_tiler, warp_id);
    
    // 第三级：Thread 分区
    auto thread_layout = make_layout(make_shape(_8{}, _4{}));
    int lane_id = threadIdx.x % 32;
    auto thread_data = local_partition(warp_tile, thread_layout, lane_id);
    
    // thread_data 是当前线程负责的数据
}
```

### 混合 Inner 和 Outer Partitioning

```cpp
__device__ void mixed_partition() {
    auto tensor = make_tensor(ptr, make_shape(1024, 1024));
    
    // Inner partition：每个 threadblock 一个 tile
    auto tb_tile = inner_partition(tensor, make_shape(_128{}, _128{}), 
                                   blockIdx.x);
    
    // Outer partition：每个线程跨 tile 的元素
    auto thread_elements = outer_partition(tb_tile, make_shape(_8{}, _8{}),
                                          threadIdx.x);
    
    // 处理数据
    for (int i = 0; i < size(thread_elements); ++i) {
        process(thread_elements(i));
    }
}
```

## 4.7 Partitioning 的性能优化

### 优化 1：合并访问

```cpp
// 好：连续访问（合并）
auto thread_layout = make_layout(make_shape(_32{}, _8{}),
                                make_stride(_1{}, _32{}));  // 列主序

// 不好：跨步访问（不合并）
auto thread_layout = make_layout(make_shape(_32{}, _8{}),
                                make_stride(_8{}, _1{}));   // 行主序
```

### 优化 2：避免 Bank Conflict

```cpp
// 使用 TV Layout 设计避免 bank conflict 的访问模式
auto tv_layout = make_layout(
    make_shape(make_shape(_32{}, _4{}), _8{}),
    make_stride(make_stride(_4{}, _1{}), _128{})
);
// 相邻线程访问不同的 bank
```

### 优化 3：负载均衡

```cpp
// 确保每个线程的工作量相同
auto thread_layout = make_layout(make_shape(_256{}));
auto thread_data = local_partition(tensor, thread_layout, threadIdx.x);

// 检查每个线程的数据量
assert(size(thread_data) == size(tensor) / 256);
```

## 4.8 Partitioning 的调试

### 可视化分区

```cpp
auto tensor = make_tensor(ptr, make_shape(16, 16));
auto tiler = make_shape(_4{}, _4{});

// Inner partition
for (int i = 0; i < 16; ++i) {
    auto tile = inner_partition(tensor, tiler, i);
    printf("Tile %d: size=%d\n", i, size(tile));
    print_tensor(tile);
}

// Outer partition
for (int i = 0; i < 16; ++i) {
    auto elements = outer_partition(tensor, tiler, i);
    printf("Thread %d: size=%d\n", i, size(elements));
    print_tensor(elements);
}
```

### 验证分区的完整性

```cpp
// 验证所有 tile 覆盖了整个 tensor
auto tensor = make_tensor(ptr, make_shape(128, 256));
auto tiler = make_shape(_16{}, _32{});

int num_tiles = size(tensor) / size(tiler);
for (int i = 0; i < num_tiles; ++i) {
    auto tile = inner_partition(tensor, tiler, i);
    assert(size(tile) == size(tiler));
}
```

## 4.9 小结

本节深入讲解了 Partitioning 策略：

1. **Inner Partitioning**：分配完整的 tile
2. **Outer Partitioning**：分配跨 tile 的元素
3. **Local Partitioning**：基于 Layout 的分区
4. **TV Partitioning**：Thread-Value 映射
5. **多级 Partitioning**：组合使用多种策略
6. **性能优化**：合并访问、避免 bank conflict、负载均衡
7. **调试技巧**：可视化、验证完整性

在下一节中，我们将通过实战案例展示如何在实际 GPU 程序中使用这些 partitioning 策略。



---

本节通过完整的实战案例，展示如何在实际 GPU 程序中使用 Division、Product 和 Partitioning 操作。

## 5.1 案例 1：高效的 GEMM 分块策略

这是一个完整的分块 GEMM 实现，展示了多级 partitioning 的应用。

### 完整实现

```cpp
template <int BM, int BN, int BK, int WM, int WN, int TM, int TN>
__global__ void gemm_hierarchical(float* A, float* B, float* C,
                                 int M, int N, int K) {
    // 全局内存 Tensor
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, K));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(K, N));
    auto gmem_C = make_tensor(make_gmem_ptr(C), make_shape(M, N));
    
    // 共享内存
    __shared__ float smem_A_data[BM * BK];
    __shared__ float smem_B_data[BK * BN];
    
    auto smem_A = make_tensor(make_smem_ptr(smem_A_data),
                             make_shape(Int<BM>{}, Int<BK>{}));
    auto smem_B = make_tensor(make_smem_ptr(smem_B_data),
                             make_shape(Int<BK>{}, Int<BN>{}));
    
    // 第一级：Threadblock 分区
    auto tb_tiler = make_shape(Int<BM>{}, Int<BN>{});
    int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
    
    auto tb_C = inner_partition(gmem_C, tb_tiler, tb_idx);
    
    // 寄存器累加器
    auto acc = make_tensor<float>(Shape<Int<TM>, Int<TN>>{});
    clear(acc);
    
    // K 维度循环
    int num_k_tiles = (K + BK - 1) / BK;
    
    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        // 1. 加载数据到共享内存
        
        // Threadblock 的 A tile
        auto gmem_A_tile = gmem_A(make_coord(blockIdx.y * BM, _),
                                 make_coord(_, k_tile * BK));
        
        // Threadblock 的 B tile
        auto gmem_B_tile = gmem_B(make_coord(k_tile * BK, _),
                                 make_coord(_, blockIdx.x * BN));
        
        // 使用 outer_partition 分配给线程
        auto load_tiler = make_shape(Int<4>{}, Int<4>{});
        
        auto thr_gmem_A = outer_partition(gmem_A_tile, load_tiler, threadIdx.x);
        auto thr_smem_A = outer_partition(smem_A, load_tiler, threadIdx.x);
        copy(thr_gmem_A, thr_smem_A);
        
        auto thr_gmem_B = outer_partition(gmem_B_tile, load_tiler, threadIdx.x);
        auto thr_smem_B = outer_partition(smem_B, load_tiler, threadIdx.x);
        copy(thr_gmem_B, thr_smem_B);
        
        __syncthreads();
        
        // 2. 第二级：Warp 分区
        constexpr int NUM_WARPS = 256 / 32;  // 假设 256 个线程
        int warp_id = threadIdx.x / 32;
        int lane_id = threadIdx.x % 32;
        
        auto warp_tiler = make_shape(Int<WM>{}, Int<WN>{});
        
        auto warp_A = inner_partition(smem_A, make_shape(Int<WM>{}, Int<BK>{}), 
                                     warp_id / (BN / WN));
        auto warp_B = inner_partition(smem_B, make_shape(Int<BK>{}, Int<WN>{}),
                                     warp_id % (BN / WN));
        
        // 3. 第三级：Thread 分区
        auto thread_tiler = make_shape(Int<TM>{}, Int<TN>{});
        
        // 使用 TV Layout 进行 thread-value 分区
        auto tv_layout_A = make_layout(
            make_shape(Int<32>{}, make_shape(Int<TM>{}, Int<1>{})),
            make_stride(Int<1>{}, make_stride(Int<32>{}, Int<0>{}))
        );
        
        auto tv_layout_B = make_layout(
            make_shape(Int<32>{}, make_shape(Int<1>{}, Int<TN>{})),
            make_stride(Int<1>{}, make_stride(Int<0>{}, Int<32>{}))
        );
        
        // 计算
        for (int k = 0; k < BK; ++k) {
            // 提取当前 k 的数据
            auto A_k = warp_A(_, k);
            auto B_k = warp_B(k, _);
            
            // Thread 级别的数据
            auto thread_A = local_partition(A_k, make_shape(Int<32>{}), lane_id);
            auto thread_B = local_partition(B_k, make_shape(Int<32>{}), lane_id);
            
            // 外积累加
            for (int m = 0; m < TM; ++m) {
                for (int n = 0; n < TN; ++n) {
                    acc(m, n) += thread_A(m) * thread_B(n);
                }
            }
        }
        
        __syncthreads();
    }
    
    // 4. 写回结果
    auto thread_C = local_partition(tb_C, make_shape(Int<256>{}), threadIdx.x);
    auto thread_acc = local_partition(acc, make_shape(Int<256>{}), threadIdx.x);
    copy(thread_acc, thread_C);
}
```

### 关键技术点

1. **三级分区**：Threadblock -> Warp -> Thread
2. **Inner vs Outer Partitioning**：根据需求选择
3. **TV Layout**：优化线程-值映射
4. **Division 和 Product**：分块和复制

## 5.2 案例 2：卷积的分块策略

展示如何使用 Division 和 Partitioning 优化卷积操作。

### Im2Col + GEMM 方式

```cpp
template <int TILE_H, int TILE_W, int KERNEL_SIZE>
__global__ void conv2d_im2col(float* input, float* kernel, float* output,
                              int H, int W, int C_in, int C_out) {
    // 输入：H×W×C_in
    auto img = make_tensor(make_gmem_ptr(input),
                          make_shape(H, W, C_in));
    
    // 卷积核：C_out×KERNEL_SIZE×KERNEL_SIZE×C_in
    auto kern = make_tensor(make_gmem_ptr(kernel),
                           make_shape(C_out, 
                                     Int<KERNEL_SIZE>{}, 
                                     Int<KERNEL_SIZE>{}, 
                                     C_in));
    
    // 输出：H×W×C_out
    auto out = make_tensor(make_gmem_ptr(output),
                          make_shape(H, W, C_out));
    
    // 第一级：Threadblock 分区（空间维度）
    auto spatial_tiler = make_shape(Int<TILE_H>{}, Int<TILE_W>{});
    int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
    
    auto out_tile = inner_partition(out, 
                                   make_shape(Int<TILE_H>{}, Int<TILE_W>{}, C_out),
                                   tb_idx);
    
    // 共享内存：存储输入 tile（包含 halo）
    constexpr int SMEM_H = TILE_H + KERNEL_SIZE - 1;
    constexpr int SMEM_W = TILE_W + KERNEL_SIZE - 1;
    
    __shared__ float smem_img[SMEM_H * SMEM_W * 64];  // 假设 C_in <= 64
    auto smem_tile = make_tensor(make_smem_ptr(smem_img),
                                make_shape(Int<SMEM_H>{}, Int<SMEM_W>{}, C_in));
    
    // 加载输入 tile
    int tile_h = blockIdx.y * TILE_H;
    int tile_w = blockIdx.x * TILE_W;
    
    for (int i = threadIdx.y; i < SMEM_H; i += blockDim.y) {
        for (int j = threadIdx.x; j < SMEM_W; j += blockDim.x) {
            int gh = tile_h + i - KERNEL_SIZE/2;
            int gw = tile_w + j - KERNEL_SIZE/2;
            
            if (gh >= 0 && gh < H && gw >= 0 && gw < W) {
                auto src = img(gh, gw, _);
                auto dst = smem_tile(i, j, _);
                for (int c = 0; c < C_in; ++c) {
                    dst(c) = src(c);
                }
            }
        }
    }
    
    __syncthreads();
    
    // 计算卷积
    int h = threadIdx.y;
    int w = threadIdx.x;
    
    if (h < TILE_H && w < TILE_W) {
        // 对每个输出通道
        for (int co = 0; co < C_out; ++co) {
            float sum = 0.0f;
            
            // 卷积核的当前输出通道
            auto kern_co = kern(co, _, _, _);
            
            // 遍历卷积核
            for (int kh = 0; kh < KERNEL_SIZE; ++kh) {
                for (int kw = 0; kw < KERNEL_SIZE; ++kw) {
                    int sh = h + kh;
                    int sw = w + kw;
                    
                    auto img_pixel = smem_tile(sh, sw, _);
                    auto kern_pixel = kern_co(kh, kw, _);
                    
                    // 点积
                    for (int ci = 0; ci < C_in; ++ci) {
                        sum += img_pixel(ci) * kern_pixel(ci);
                    }
                }
            }
            
            out_tile(h, w, co) = sum;
        }
    }
}
```

## 5.3 案例 3：优化内存访问模式

使用 Division 和 Product 优化内存访问，避免 bank conflict。

### Bank Conflict 避免策略

```cpp
template <int M, int N>
__global__ void optimized_transpose(float* A, float* B) {
    // 共享内存：添加 padding
    constexpr int PADDING = 1;
    __shared__ float smem[M][N + PADDING];
    
    // 创建带 padding 的 Layout
    auto smem_layout = make_layout(make_shape(Int<M>{}, Int<N>{}),
                                  make_stride(Int<N + PADDING>{}, Int<1>{}));
    auto smem_tensor = make_tensor(make_smem_ptr(&smem[0][0]), smem_layout);
    
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, N));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(N, M));
    
    // 使用 TV Layout 优化加载模式
    auto tv_load = make_layout(
        make_shape(make_shape(Int<32>{}, Int<4>{}), Int<8>{}),
        make_stride(make_stride(Int<4>{}, Int<1>{}), Int<128>{})
    );
    
    // 应用 TV Layout
    auto tv_gmem_A = composition(gmem_A, tv_load);
    auto tv_smem = composition(smem_tensor, tv_load);
    
    int tid = threadIdx.x;
    
    // 加载：使用优化的访问模式
    auto thread_gmem = tv_gmem_A(tid, _);
    auto thread_smem = tv_smem(tid, _);
    copy(thread_gmem, thread_smem);
    
    __syncthreads();
    
    // 转置：创建转置视图
    auto smem_T = transpose_view(smem_tensor);
    
    // 写回
    auto tv_gmem_B = composition(gmem_B, tv_load);
    auto thread_gmem_B = tv_gmem_B(tid, _);
    auto thread_smem_T = composition(smem_T, tv_load)(tid, _);
    copy(thread_smem_T, thread_gmem_B);
}
```

### Swizzle 模式

```cpp
// 创建 swizzle Layout 避免 bank conflict
template <int M, int N, int SWIZZLE_BITS>
auto create_swizzle_layout() {
    // 基础 Layout
    auto base = make_layout(make_shape(Int<M>{}, Int<N>{}),
                           make_stride(Int<N>{}, Int<1>{}));
    
    // Swizzle：XOR 操作
    // 这是一个简化版本，实际的 swizzle 更复杂
    constexpr int SWIZZLE_MASK = (1 << SWIZZLE_BITS) - 1;
    
    // 使用 composition 应用 swizzle
    // 实际实现需要自定义 Layout
    return base;  // 简化版本
}

__global__ void swizzle_gemm_kernel(float* A, float* B, float* C,
                                   int M, int N, int K) {
    // 使用 swizzle Layout 的共享内存
    __shared__ float smem_A[128 * 128];
    __shared__ float smem_B[128 * 128];
    
    auto swizzle_A = create_swizzle_layout<128, 128, 3>();
    auto swizzle_B = create_swizzle_layout<128, 128, 3>();
    
    auto smem_A_tensor = make_tensor(make_smem_ptr(smem_A), swizzle_A);
    auto smem_B_tensor = make_tensor(make_smem_ptr(smem_B), swizzle_B);
    
    // 使用 swizzle Layout 进行计算
    // ...
}
```

## 5.4 案例 4：流水线和预取

使用 Division 实现多级流水线。

### 双缓冲流水线

```cpp
template <int BM, int BN, int BK, int NUM_STAGES>
__global__ void gemm_pipelined(float* A, float* B, float* C,
                              int M, int N, int K) {
    // 共享内存：双缓冲
    __shared__ float smem_A[NUM_STAGES][BM * BK];
    __shared__ float smem_B[NUM_STAGES][BK * BN];
    
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, K));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(K, N));
    auto gmem_C = make_tensor(make_gmem_ptr(C), make_shape(M, N));
    
    // 分块
    auto tiled_A = zipped_divide(gmem_A, make_shape(Int<BM>{}, Int<BK>{}));
    auto tiled_B = zipped_divide(gmem_B, make_shape(Int<BK>{}, Int<BN>{}));
    
    // Threadblock tile
    int tb_m = blockIdx.y;
    int tb_n = blockIdx.x;
    
    auto tb_A = tiled_A(_, make_coord(tb_m, _));  // (BM, BK, num_k_tiles)
    auto tb_B = tiled_B(_, make_coord(_, tb_n));  // (BK, BN, num_k_tiles)
    
    // 累加器
    auto acc = make_tensor<float>(Shape<Int<BM>, Int<BN>>{});
    clear(acc);
    
    int num_k_tiles = size<2>(tb_A);
    
    // 预加载第一个 stage
    for (int s = 0; s < min(NUM_STAGES, num_k_tiles); ++s) {
        auto smem_A_s = make_tensor(make_smem_ptr(smem_A[s]),
                                   make_shape(Int<BM>{}, Int<BK>{}));
        auto smem_B_s = make_tensor(make_smem_ptr(smem_B[s]),
                                   make_shape(Int<BK>{}, Int<BN>{}));
        
        auto gmem_A_tile = tb_A(_, _, s);
        auto gmem_B_tile = tb_B(_, _, s);
        
        // 异步加载
        copy_async(gmem_A_tile, smem_A_s);
        copy_async(gmem_B_tile, smem_B_s);
    }
    
    // 流水线主循环
    for (int k = 0; k < num_k_tiles; ++k) {
        int stage = k % NUM_STAGES;
        
        // 等待当前 stage 的数据
        cp_async_wait_group<NUM_STAGES - 1>();
        __syncthreads();
        
        // 计算当前 stage
        auto smem_A_s = make_tensor(make_smem_ptr(smem_A[stage]),
                                   make_shape(Int<BM>{}, Int<BK>{}));
        auto smem_B_s = make_tensor(make_smem_ptr(smem_B[stage]),
                                   make_shape(Int<BK>{}, Int<BN>{}));
        
        // GEMM 计算
        gemm_compute(smem_A_s, smem_B_s, acc);
        
        // 预取下一个 stage
        if (k + NUM_STAGES < num_k_tiles) {
            int next_k = k + NUM_STAGES;
            int next_stage = next_k % NUM_STAGES;
            
            auto smem_A_next = make_tensor(make_smem_ptr(smem_A[next_stage]),
                                          make_shape(Int<BM>{}, Int<BK>{}));
            auto smem_B_next = make_tensor(make_smem_ptr(smem_B[next_stage]),
                                          make_shape(Int<BK>{}, Int<BN>{}));
            
            auto gmem_A_next = tb_A(_, _, next_k);
            auto gmem_B_next = tb_B(_, _, next_k);
            
            copy_async(gmem_A_next, smem_A_next);
            copy_async(gmem_B_next, smem_B_next);
        }
    }
    
    // 写回结果
    auto tb_C = gmem_C(make_coord(tb_m * BM, _),
                      make_coord(_, tb_n * BN));
    copy(acc, tb_C);
}
```

## 5.5 案例 5：负载均衡

使用 Partitioning 实现动态负载均衡。

### 动态任务分配

```cpp
__global__ void dynamic_load_balance(float* data, int* tasks, int num_tasks) {
    __shared__ int task_counter;
    
    if (threadIdx.x == 0) {
        task_counter = 0;
    }
    __syncthreads();
    
    while (true) {
        // 原子获取任务
        int task_id;
        if (threadIdx.x == 0) {
            task_id = atomicAdd(&task_counter, 1);
        }
        task_id = __shfl_sync(0xffffffff, task_id, 0);
        
        if (task_id >= num_tasks) break;
        
        // 处理任务
        int task_size = tasks[task_id];
        
        // 使用 Division 分配任务给线程
        auto task_data = make_tensor(data + task_id * 1024, task_size);
        auto tiled = zipped_divide(task_data, make_shape(Int<32>{}));
        
        // 每个线程处理一部分
        auto thread_data = tiled(_, threadIdx.x);
        
        for (int i = 0; i < size(thread_data); ++i) {
            process(thread_data(i));
        }
    }
}
```

## 5.6 性能优化总结

### 分块策略选择

| 场景 | 推荐策略 | 原因 |
|------|---------|------|
| GEMM | 三级分区 | 充分利用内存层次 |
| 卷积 | 空间分块 + Halo | 减少重复加载 |
| 转置 | Swizzle + Padding | 避免 bank conflict |
| 稀疏矩阵 | 动态分配 | 负载均衡 |

### 关键优化技巧

1. **使用静态大小**
   ```cpp
   auto tiler = make_shape(_16{}, _32{});  // 编译期已知
   ```

2. **选择合适的 Partitioning**
   ```cpp
   // Inner: 完整 tile
   auto tile = inner_partition(tensor, tiler, idx);
   
   // Outer: 跨 tile 元素
   auto elements = outer_partition(tensor, tiler, idx);
   ```

3. **优化内存访问**
   ```cpp
   // 使用 TV Layout 优化访问模式
   auto tv_layout = make_layout(...);
   auto optimized = composition(tensor, tv_layout);
   ```

4. **流水线和预取**
   ```cpp
   // 双缓冲 + 异步复制
   copy_async(gmem, smem[stage]);
   ```

## 5.7 小结

本节通过 5 个完整的实战案例展示了 Division、Product 和 Partitioning 的实际应用：

1. **GEMM 分块**：三级分区策略
2. **卷积优化**：空间分块 + Halo 处理
3. **内存访问优化**：Swizzle 和 TV Layout
4. **流水线**：双缓冲和预取
5. **负载均衡**：动态任务分配

这些案例涵盖了 GPU 编程中最重要的优化技术，掌握这些技术后，你将能够使用 CuTe 实现高性能的 GPU 算法。

**关键要点**：
- Division 用于分块数据
- Product 用于复制模式
- Partitioning 用于分配数据给线程
- 组合使用这些操作可以实现复杂的优化策略
- 始终考虑内存层次、访问模式和负载均衡

至此，Chapter 12 的所有内容已经完成！

