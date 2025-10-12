# 4. Coord 和 Shape 的协同

Coord 和 Shape 是 CuTe 中相辅相成的两个概念。Coord 表示位置，Shape 定义边界，它们共同构成了多维索引的基础。本节将深入探讨它们如何协同工作。

## 4.1 坐标在形状内的有效性检查

在访问多维数据时，首要问题是确保坐标在有效范围内。CuTe 提供了多种方式来检查和保证坐标的有效性。

### 基本边界检查

最简单的检查是验证 Coord 的每个维度都小于对应的 Shape 维度：

```cpp
auto shape = make_shape(_16{}, _32{});
auto coord1 = make_coord(5, 10);
auto coord2 = make_coord(20, 10);

// 逐元素比较
auto check1 = coord1 < shape;  // (true, true) - 有效
auto check2 = coord2 < shape;  // (false, true) - 无效
```

### 使用 `elem_less()` 函数

CuTe 提供了 `elem_less()` 函数来检查所有维度是否都满足条件：

```cpp
auto shape = make_shape(_16{}, _32{});
auto coord = make_coord(5, 10);

// 检查 coord 的所有维度是否都 < shape
bool is_valid = elem_less(coord, shape);  // true

// 等价于
bool is_valid_manual = (get<0>(coord) < get<0>(shape)) && 
                       (get<1>(coord) < get<1>(shape));
```

### 编译期边界检查

对于静态 Coord 和 Shape，可以在编译期进行检查：

```cpp
auto shape = make_shape(_16{}, _32{});
auto coord = make_coord(_5{}, _10{});

// 编译期检查
static_assert(elem_less(coord, shape), "Coord out of bounds");

// 如果坐标越界，编译会失败
auto bad_coord = make_coord(_20{}, _10{});
// static_assert(elem_less(bad_coord, shape));  // 编译错误！
```

这是 CuTe 类型安全的一个重要体现：许多错误可以在编译期被捕获。

### 运行时边界检查

对于动态 Coord 和 Shape，需要运行时检查：

```cpp
__device__ float safe_access(float* data, auto layout, auto coord) {
    auto shape = layout.shape();
    
    // 运行时检查
    if (elem_less(coord, shape)) {
        return data[layout(coord)];
    } else {
        // 处理越界情况
        return 0.0f;  // 或者其他默认值
    }
}
```

### 嵌套 Coord 和 Shape 的检查

对于嵌套结构，检查需要递归进行：

```cpp
// 嵌套 Shape：((_4, _4), (_16, _16))
auto shape = make_shape(
    make_shape(_4{}, _4{}),
    make_shape(_16{}, _16{})
);

// 嵌套 Coord：((2, 3), (5, 7))
auto coord = make_coord(
    make_coord(2, 3),
    make_coord(5, 7)
);

// 检查外层
bool outer_valid = elem_less(get<0>(coord), get<0>(shape));  // (2,3) < (4,4) ✓

// 检查内层
bool inner_valid = elem_less(get<1>(coord), get<1>(shape));  // (5,7) < (16,16) ✓

// 整体检查
bool valid = elem_less(coord, shape);  // true
```

## 4.2 坐标到线性索引的转换

多维坐标需要转换为一维的线性索引才能访问内存。这个转换依赖于数据的布局（Layout），但理解基本原理很重要。

### 行主序（Row-Major）布局

在行主序布局中，最后一个维度变化最快：

```cpp
// 16x32 矩阵，行主序
auto shape = make_shape(_16{}, _32{});

// 坐标 (r, c) 到线性索引的转换
auto coord = make_coord(3, 5);
int linear_index = get<0>(coord) * get<1>(shape) + get<1>(coord);
// = 3 * 32 + 5 = 101
```

通用公式（行主序）：
```
index = coord[0] * shape[1] * shape[2] * ... 
      + coord[1] * shape[2] * shape[3] * ...
      + coord[2] * shape[3] * ...
      + ...
      + coord[n-1]
```

### 列主序（Column-Major）布局

在列主序布局中，第一个维度变化最快：

```cpp
// 16x32 矩阵，列主序
auto shape = make_shape(_16{}, _32{});

// 坐标 (r, c) 到线性索引的转换
auto coord = make_coord(3, 5);
int linear_index = get<1>(coord) * get<0>(shape) + get<0>(coord);
// = 5 * 16 + 3 = 83
```

### 使用 Stride 进行转换

CuTe 使用 Stride（步长）来统一处理不同的布局。Stride 定义了在每个维度上移动一个单位需要跨越的线性距离：

```cpp
// 行主序：stride = (32, 1)
auto stride_row = make_stride(_32{}, _1{});

// 列主序：stride = (1, 16)
auto stride_col = make_stride(_1{}, _16{});

// 计算线性索引
auto coord = make_coord(3, 5);

// 行主序
int idx_row = get<0>(coord) * get<0>(stride_row) + 
              get<1>(coord) * get<1>(stride_row);
// = 3 * 32 + 5 * 1 = 101

// 列主序
int idx_col = get<0>(coord) * get<0>(stride_col) + 
              get<1>(coord) * get<1>(stride_col);
// = 3 * 1 + 5 * 16 = 83
```

### Layout 的作用

Layout 封装了 Shape 和 Stride，提供了统一的坐标转换接口：

```cpp
// 创建行主序 Layout
auto layout_row = make_layout(
    make_shape (_16{}, _32{}),
    make_stride(_32{}, _1{})
);

// 创建列主序 Layout
auto layout_col = make_layout(
    make_shape (_16{}, _32{}),
    make_stride(_1{}, _16{})
);

// 使用 Layout 进行转换
auto coord = make_coord(3, 5);
int idx_row = layout_row(coord);  // 101
int idx_col = layout_col(coord);  // 83
```

Layout 的优势：
- **抽象**：隐藏了具体的索引计算细节
- **灵活**：可以轻松切换不同的布局
- **高效**：编译期优化，零运行时开销

### 嵌套坐标的转换

对于嵌套 Coord 和 Shape，转换过程是层次化的：

```cpp
// 嵌套 Shape：((_4, _4), (_16, _16))
// 表示 4x4 个 16x16 的块

// 嵌套 Coord：((2, 3), (5, 7))
// 表示第 (2, 3) 块中的第 (5, 7) 元素

// 转换步骤：
// 1. 计算块的线性索引
int block_idx = 2 * 4 + 3;  // = 11

// 2. 计算块内元素的线性索引
int elem_idx = 5 * 16 + 7;  // = 87

// 3. 计算全局线性索引
int global_idx = block_idx * (16 * 16) + elem_idx;
// = 11 * 256 + 87 = 2903
```

使用 Layout 可以自动处理这个过程：

```cpp
// 定义嵌套 Layout
auto layout = make_layout(
    make_shape(
        make_shape(_4{}, _4{}),
        make_shape(_16{}, _16{})
    ),
    make_stride(
        make_stride(_256{}, _64{}),  // 块间步长
        make_stride(_16{}, _1{})     // 块内步长
    )
);

// 直接转换
auto coord = make_coord(make_coord(2, 3), make_coord(5, 7));
int idx = layout(coord);  // 自动计算，结果为 2903
```

## 4.3 多维迭代

遍历 Shape 内的所有 Coord 是常见的操作。CuTe 提供了多种方式来实现高效的多维迭代。

### 线性迭代

最简单的方法是线性遍历所有元素：

```cpp
auto shape = make_shape(_4{}, _8{});
int total = size(shape);  // 32

for (int i = 0; i < total; ++i) {
    // 处理第 i 个元素
    // 需要将 i 转换回多维坐标（如果需要）
}
```

### 从线性索引到坐标的转换

CuTe 提供了 `idx2crd()` 函数将线性索引转换回坐标：

```cpp
auto shape = make_shape(_4{}, _8{});

for (int i = 0; i < size(shape); ++i) {
    auto coord = idx2crd(i, shape);
    // coord 依次为 (0,0), (0,1), ..., (0,7), (1,0), ..., (3,7)
    
    // 使用 coord 进行处理
    process(coord);
}
```

`idx2crd()` 的工作原理（行主序）：

```cpp
// 对于 shape = (4, 8)
// i = 13
auto coord = idx2crd(13, shape);
// coord[0] = 13 / 8 = 1
// coord[1] = 13 % 8 = 5
// 结果：(1, 5)
```

### 嵌套循环迭代

传统的嵌套循环方式：

```cpp
auto shape = make_shape(_4{}, _8{});

for (int i = 0; i < get<0>(shape); ++i) {
    for (int j = 0; j < get<1>(shape); ++j) {
        auto coord = make_coord(i, j);
        process(coord);
    }
}
```

### 使用 CuTe 的迭代工具

CuTe 提供了更高级的迭代工具（在后续章节详细介绍）：

```cpp
auto shape = make_shape(_4{}, _8{});

// 使用 for_each
for_each(shape, [&](auto coord) {
    process(coord);
});

// 使用 transform
auto result = transform(shape, [&](auto coord) {
    return compute(coord);
});
```

### GPU 并行迭代

在 GPU kernel 中，通常使用线程索引进行并行迭代：

```cpp
__global__ void kernel(float* data, auto layout) {
    auto shape = layout.shape();
    
    // 计算全局线程索引
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 检查边界
    if (tid < size(shape)) {
        // 转换为多维坐标
        auto coord = idx2crd(tid, shape);
        
        // 使用 layout 访问数据
        data[layout(coord)] = compute(coord);
    }
}
```

### 分块迭代

对于大型数据，通常需要分块处理：

```cpp
// 总形状：128x128
auto total_shape = make_shape(_128{}, _128{});

// 块形状：16x16
auto tile_shape = make_shape(_16{}, _16{});

// 块网格：8x8
auto grid_shape = make_shape(_8{}, _8{});

// 迭代所有块
for (int block_i = 0; block_i < get<0>(grid_shape); ++block_i) {
    for (int block_j = 0; block_j < get<1>(grid_shape); ++block_j) {
        auto block_coord = make_coord(block_i, block_j);
        
        // 迭代块内元素
        for (int elem_i = 0; elem_i < get<0>(tile_shape); ++elem_i) {
            for (int elem_j = 0; elem_j < get<1>(tile_shape); ++elem_j) {
                auto elem_coord = make_coord(elem_i, elem_j);
                
                // 计算全局坐标
                auto global_coord = make_coord(
                    block_i * get<0>(tile_shape) + elem_i,
                    block_j * get<1>(tile_shape) + elem_j
                );
                
                process(global_coord);
            }
        }
    }
}
```

使用嵌套 Coord 可以简化这个过程：

```cpp
auto hierarchical_shape = make_shape(grid_shape, tile_shape);

for (int i = 0; i < size(hierarchical_shape); ++i) {
    auto coord = idx2crd(i, hierarchical_shape);
    // coord 是嵌套的：((block_i, block_j), (elem_i, elem_j))
    
    process_hierarchical(coord);
}
```

## 4.4 Coord 和 Shape 的模式匹配

CuTe 的一个强大特性是 Coord 和 Shape 的结构必须匹配。这种模式匹配在编译期进行，提供了额外的类型安全。

### 基本模式匹配

Coord 和 Shape 的秩（维度数）必须相同：

```cpp
auto shape = make_shape(_16{}, _32{});

// 匹配：秩都是 2
auto coord1 = make_coord(3, 5);  // OK

// 不匹配：秩不同
// auto coord2 = make_coord(3);  // 编译错误（如果强制类型检查）
// auto coord3 = make_coord(3, 5, 7);  // 编译错误
```

### 嵌套结构的匹配

对于嵌套 Shape，Coord 必须有相同的嵌套结构：

```cpp
// 嵌套 Shape
auto shape = make_shape(
    make_shape(_4{}, _4{}),
    make_shape(_16{}, _16{})
);

// 匹配的 Coord
auto coord1 = make_coord(
    make_coord(2, 3),
    make_coord(5, 7)
);  // OK

// 不匹配的 Coord
// auto coord2 = make_coord(2, 3, 5, 7);  // 错误：结构不匹配
// auto coord3 = make_coord(
//     make_coord(2, 3, 5),
//     make_coord(7)
// );  // 错误：内部结构不匹配
```

### 编译期验证

CuTe 使用模板元编程在编译期验证模式匹配：

```cpp
template <class Shape, class Coord>
__device__ auto safe_access(float* data, Shape shape, Coord coord) {
    // 编译期检查：Coord 和 Shape 的秩必须相同
    static_assert(rank_v<Shape> == rank_v<Coord>, 
                  "Coord and Shape must have the same rank");
    
    // 编译期检查：Coord 必须在 Shape 内（如果都是静态的）
    if constexpr (is_static_v<Shape> && is_static_v<Coord>) {
        static_assert(elem_less(coord, shape), 
                      "Coord out of bounds");
    }
    
    // 访问数据
    return data[crd2idx(coord, shape)];
}
```

### 模式匹配的应用

模式匹配使得代码更加健壮和自文档化：

```cpp
// 定义一个处理分块矩阵的函数
template <class BlockShape, class ElemShape>
void process_tiled_matrix(
    float* data,
    Shape<BlockShape, ElemShape> shape  // 明确要求嵌套 Shape
) {
    // 编译器知道 shape 是嵌套的
    auto block_shape = get<0>(shape);
    auto elem_shape = get<1>(shape);
    
    // 处理逻辑...
}

// 调用
auto shape = make_shape(
    make_shape(_8{}, _8{}),
    make_shape(_16{}, _16{})
);
process_tiled_matrix(data, shape);  // OK

// auto flat_shape = make_shape(_128{}, _128{});
// process_tiled_matrix(data, flat_shape);  // 编译错误：Shape 结构不匹配
```

### 动态模式匹配

对于运行时确定的 Shape 和 Coord，可以使用运行时检查：

```cpp
template <class Shape, class Coord>
bool matches(Shape shape, Coord coord) {
    // 检查秩
    if (rank(shape) != rank(coord)) {
        return false;
    }
    
    // 检查每个维度
    return elem_less(coord, shape);
}
```

## 小结

Coord 和 Shape 的协同工作是 CuTe 多维索引的基础：

1. **边界检查**：确保 Coord 在 Shape 定义的范围内
   - 编译期检查（静态）
   - 运行时检查（动态）

2. **索引转换**：将多维 Coord 转换为线性索引
   - 使用 Stride 定义布局
   - Layout 封装转换逻辑

3. **多维迭代**：遍历 Shape 内的所有 Coord
   - 线性迭代 + `idx2crd()`
   - 嵌套循环
   - 并行迭代（GPU）

4. **模式匹配**：Coord 和 Shape 的结构必须匹配
   - 编译期类型检查
   - 运行时验证

在下一节中，我们将通过实战案例来综合运用 Coord 和 Shape，展示它们在实际 GPU 编程中的应用。

