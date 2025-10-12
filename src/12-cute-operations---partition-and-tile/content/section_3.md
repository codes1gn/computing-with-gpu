# 3. Product 操作详解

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

