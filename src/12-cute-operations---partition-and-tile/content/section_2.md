# 2. Division 操作详解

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

