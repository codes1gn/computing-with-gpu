# 4. Slicing 操作详解

## 4.1 Slicing 的核心概念

Slicing（切片）是从 Tensor 或 Layout 中提取子集的操作。与访问单个元素不同，slicing 返回的是一个新的 Tensor 或 Layout，它是原始数据的一个视图。

### 下划线 `_` 的含义

在 CuTe 中，`_` 是一个特殊的占位符，表示"保留这个维度"：

```cpp
// _ 的定义
struct Underscore {};
constexpr Underscore _ = {};
```

### Slicing 的基本原理

Slicing 执行两个操作：

1. **计算偏移**：使用非 `_` 的坐标计算偏移量
2. **创建新 Layout**：保留 `_` 对应的模式

```cpp
// 伪代码实现
template <class Tensor, class Coord>
auto slice(Tensor const& tensor, Coord const& coord) {
    // 1. 计算偏移（只使用非 _ 的坐标）
    auto offset = compute_offset(tensor.layout(), coord);
    
    // 2. 创建新的 Layout（只保留 _ 对应的模式）
    auto new_layout = extract_underscore_modes(tensor.layout(), coord);
    
    // 3. 创建新的 Tensor
    return make_tensor(tensor.data() + offset, new_layout);
}
```

## 4.2 一维 Slicing

### 基本示例

```cpp
// 一维 Tensor：16 个元素
auto tensor = make_tensor(ptr, 16);

// 访问单个元素（不是 slicing）
float value = tensor(5);  // 返回 float

// Slicing：保留维度
auto all = tensor(_);  // 返回 Tensor，形状 (16)

// 实际上，tensor(_) 等价于 tensor
assert(size(all) == size(tensor));
```

### 提取子序列

```cpp
// 虽然 CuTe 的 _ 不支持范围，但可以通过 composition 实现
auto tensor = make_tensor(ptr, 100);

// 提取前 10 个元素
auto sub_layout = make_layout(10, 1);
auto first_10 = composition(tensor, sub_layout);

// 提取从索引 20 开始的 10 个元素
auto offset_tensor = make_tensor(ptr + 20, 80);
auto elements_20_30 = composition(offset_tensor, sub_layout);
```

## 4.3 二维 Slicing

### 提取行

```cpp
// 二维 Tensor：8×16 的矩阵
auto matrix = make_tensor(ptr, make_shape(8, 16));

// 提取第 3 行（保留列维度）
auto row_3 = matrix(3, _);  // 形状 (16)

// 访问行中的元素
float value = row_3(5);  // 第 3 行第 5 列的元素
```

**实现原理**：

```cpp
// matrix(3, _) 的计算过程
// 1. 计算偏移：layout(3, 0) = 3 * stride<0> + 0 * stride<1>
// 2. 新 Layout：只保留第二维的模式
// 3. 返回：make_tensor(ptr + offset, layout<1>(matrix))
```

### 提取列

```cpp
// 提取第 5 列（保留行维度）
auto col_5 = matrix(_, 5);  // 形状 (8)

// 访问列中的元素
float value = col_5(3);  // 第 3 行第 5 列的元素
```

### 保留所有维度

```cpp
// 保留所有维度（返回原 Tensor）
auto all = matrix(_, _);  // 形状 (8, 16)

// all 和 matrix 是等价的（但可能是不同的对象）
assert(size(all) == size(matrix));
```

## 4.4 多维 Slicing

### 三维 Tensor

```cpp
// 三维 Tensor：4×8×16
auto tensor_3d = make_tensor(ptr, make_shape(4, 8, 16));

// 提取第 2 个"切片"（保留后两维）
auto slice_2 = tensor_3d(2, _, _);  // 形状 (8, 16)

// 提取第 (1, 3) 个"列"（保留最后一维）
auto col_1_3 = tensor_3d(1, 3, _);  // 形状 (16)

// 提取第 5 个"深度切片"（保留前两维）
auto depth_5 = tensor_3d(_, _, 5);  // 形状 (4, 8)

// 混合：固定第一维，保留其他
auto partial = tensor_3d(2, _, _);  // 形状 (8, 16)
```

### 四维及更高维

```cpp
// 四维 Tensor：2×3×4×5
auto tensor_4d = make_tensor(ptr, make_shape(2, 3, 4, 5));

// 各种 slicing 组合
auto s1 = tensor_4d(1, _, _, _);     // (3, 4, 5)
auto s2 = tensor_4d(_, 2, _, _);     // (2, 4, 5)
auto s3 = tensor_4d(_, _, 3, _);     // (2, 3, 5)
auto s4 = tensor_4d(_, _, _, 4);     // (2, 3, 4)
auto s5 = tensor_4d(1, 2, _, _);     // (4, 5)
auto s6 = tensor_4d(_, _, 3, 4);     // (2, 3)
auto s7 = tensor_4d(1, _, 3, _);     // (3, 5)
```

## 4.5 层次化 Slicing

对于层次化的 Tensor，可以使用 `make_coord` 进行更精细的 slicing。

### 层次化 Tensor 示例

```cpp
// 层次化 Tensor：((4, 2), (8, 3))
auto tensor = make_tensor(ptr, 
                         make_shape(make_shape(4, 2), 
                                   make_shape(8, 3)));

// 形状是 ((4, 2), (8, 3))
// 第一个模式：(4, 2) - 4×2 的子结构
// 第二个模式：(8, 3) - 8×3 的子结构
```

### 使用 make_coord 进行 Slicing

```cpp
// 切片第一个模式的第二个子模式
auto slice1 = tensor(make_coord(_, 1), _);
// 保留第一个模式的第一个子模式 (4)
// 保留第二个模式的所有 (8, 3)
// 结果形状：(4, (8, 3))

// 切片两个模式的特定子模式
auto slice2 = tensor(make_coord(2, _), make_coord(_, 2));
// 固定第一个模式的第一个子模式为 2
// 保留第一个模式的第二个子模式 (2)
// 保留第二个模式的第一个子模式 (8)
// 固定第二个模式的第二个子模式为 2
// 结果形状：(2, 8)

// 完全展平的访问
auto slice3 = tensor(make_coord(1, 0), make_coord(3, 1));
// 访问单个元素
```

### 分块 Tensor 的 Slicing

```cpp
// 分块的 Tensor（来自 zipped_divide）
auto matrix = make_tensor(ptr, make_shape(128, 256));
auto tiled = zipped_divide(matrix, make_shape(_16{}, _32{}));
// tiled 的形状：((16, 32), (8, 8))

// 提取第 (2, 3) 个 tile
auto tile_2_3 = tiled(_, make_coord(2, 3));
// 形状：(16, 32)

// 提取所有 tile 的第 (5, 7) 个元素
auto elements_5_7 = tiled(make_coord(5, 7), _);
// 形状：(8, 8)

// 提取第 (2, 3) 个 tile 的第 (5, 7) 个元素
auto element = tiled(make_coord(5, 7), make_coord(2, 3));
// 单个元素
```

## 4.6 Slicing 的实现细节

### 偏移计算

```cpp
// 示例：matrix(3, _)
auto matrix = make_tensor(ptr, make_shape(8, 16), make_stride(16, 1));

// 计算偏移
// offset = 3 * stride<0> + 0 * stride<1>
//        = 3 * 16 + 0 * 1
//        = 48

// 新的起始指针
auto new_ptr = ptr + 48;

// 新的 Layout（只保留第二维）
auto new_layout = layout<1>(matrix);  // 16:1

// 结果
auto row_3 = make_tensor(new_ptr, new_layout);
```

### Layout 提取

```cpp
// 示例：matrix(_, 5)
auto matrix = make_tensor(ptr, make_shape(8, 16), make_stride(16, 1));

// 计算偏移
// offset = 0 * stride<0> + 5 * stride<1>
//        = 0 * 16 + 5 * 1
//        = 5

// 新的起始指针
auto new_ptr = ptr + 5;

// 新的 Layout（只保留第一维）
auto new_layout = layout<0>(matrix);  // 8:16

// 结果
auto col_5 = make_tensor(new_ptr, new_layout);
```

### 多维 Slicing 的实现

```cpp
// 示例：tensor_3d(2, _, 5)
auto tensor_3d = make_tensor(ptr, 
                            make_shape(4, 8, 16),
                            make_stride(128, 16, 1));

// 计算偏移
// offset = 2 * stride<0> + 0 * stride<1> + 5 * stride<2>
//        = 2 * 128 + 0 * 16 + 5 * 1
//        = 256 + 0 + 5
//        = 261

// 新的起始指针
auto new_ptr = ptr + 261;

// 新的 Layout（只保留第二维）
auto new_layout = layout<1>(tensor_3d);  // 8:16

// 结果
auto slice = make_tensor(new_ptr, new_layout);
```

## 4.7 Slicing 的实际应用

### 应用 1：遍历矩阵的行

```cpp
template <class Matrix>
__device__ void process_rows(Matrix const& matrix) {
    for (int i = 0; i < size<0>(matrix); ++i) {
        // 提取第 i 行
        auto row = matrix(i, _);
        
        // 处理这一行
        for (int j = 0; j < size(row); ++j) {
            process_element(row(j));
        }
    }
}
```

### 应用 2：遍历矩阵的列

```cpp
template <class Matrix>
__device__ void process_columns(Matrix const& matrix) {
    for (int j = 0; j < size<1>(matrix); ++j) {
        // 提取第 j 列
        auto col = matrix(_, j);
        
        // 处理这一列
        for (int i = 0; i < size(col); ++i) {
            process_element(col(i));
        }
    }
}
```

### 应用 3：提取子矩阵

```cpp
template <class Matrix>
auto extract_submatrix(Matrix const& matrix, 
                      int start_row, int start_col,
                      int num_rows, int num_cols) {
    // 创建子矩阵的 Layout
    auto sub_layout = make_layout(make_shape(num_rows, num_cols),
                                 stride(matrix));
    
    // 计算起始偏移
    auto offset = matrix.layout()(start_row, start_col);
    
    // 创建子矩阵
    return make_tensor(matrix.data() + offset, sub_layout);
}

// 使用
auto matrix = make_tensor(ptr, make_shape(128, 256));
auto sub = extract_submatrix(matrix, 10, 20, 32, 64);
// sub 是从 (10, 20) 开始的 32×64 子矩阵
```

### 应用 4：分块处理

```cpp
template <class Tensor>
__device__ void process_tiles(Tensor const& tensor) {
    // 分成 16×16 的 tile
    auto tiled = zipped_divide(tensor, make_shape(_16{}, _16{}));
    
    // 遍历每个 tile
    for (int i = 0; i < size<1, 0>(tiled); ++i) {
        for (int j = 0; j < size<1, 1>(tiled); ++j) {
            // 提取第 (i, j) 个 tile
            auto tile = tiled(_, make_coord(i, j));
            
            // 处理这个 tile
            process_tile(tile);
        }
    }
}
```

### 应用 5：边界处理

```cpp
template <class Tensor>
__device__ void process_with_boundary(Tensor const& tensor) {
    int M = size<0>(tensor);
    int N = size<1>(tensor);
    
    // 处理内部（不包括边界）
    for (int i = 1; i < M - 1; ++i) {
        for (int j = 1; j < N - 1; ++j) {
            auto value = tensor(i, j);
            // 可以安全访问邻居
            auto neighbors = {
                tensor(i-1, j), tensor(i+1, j),
                tensor(i, j-1), tensor(i, j+1)
            };
            process_with_neighbors(value, neighbors);
        }
    }
    
    // 处理边界
    auto top_row = tensor(0, _);
    auto bottom_row = tensor(M-1, _);
    auto left_col = tensor(_, 0);
    auto right_col = tensor(_, N-1);
    
    process_boundary(top_row, bottom_row, left_col, right_col);
}
```

## 4.8 Slicing 的性能考虑

### 零开销抽象

Slicing 不复制数据，只创建新的视图：

```cpp
auto matrix = make_tensor(ptr, make_shape(1024, 1024));
auto row = matrix(100, _);  // 零开销，只是指针偏移和 Layout 提取

// row 和 matrix 共享同一块内存
row(5) = 1.0f;
assert(matrix(100, 5) == 1.0f);  // 修改 row 会影响 matrix
```

### 编译期优化

使用静态坐标可以在编译期完成所有计算：

```cpp
// 静态坐标：编译期计算偏移
auto row = matrix(_3{}, _);  // 偏移在编译期计算

// 动态坐标：运行时计算偏移
int i = 3;
auto row = matrix(i, _);  // 偏移在运行时计算
```

### 内存访问模式

Slicing 不改变内存访问模式：

```cpp
// 行主序矩阵
auto matrix = make_tensor(ptr, make_shape(M, N), LayoutRight{});

// 提取行：连续访问
auto row = matrix(i, _);  // 访问 row 是连续的

// 提取列：跨步访问
auto col = matrix(_, j);  // 访问 col 是跨步的（stride = N）
```

## 4.9 Slicing 的调试

### 可视化 Slicing 结果

```cpp
auto matrix = make_tensor(ptr, make_shape(8, 16));

printf("Original matrix:\n");
print_tensor(matrix);

auto row_3 = matrix(3, _);
printf("Row 3:\n");
print_tensor(row_3);

auto col_5 = matrix(_, 5);
printf("Column 5:\n");
print_tensor(col_5);
```

### 验证 Slicing 的正确性

```cpp
auto matrix = make_tensor(ptr, make_shape(8, 16));

// 验证行 slicing
auto row_3 = matrix(3, _);
for (int j = 0; j < size(row_3); ++j) {
    assert(row_3(j) == matrix(3, j));
}

// 验证列 slicing
auto col_5 = matrix(_, 5);
for (int i = 0; i < size(col_5); ++i) {
    assert(col_5(i) == matrix(i, 5));
}
```

### 检查 Slicing 的形状

```cpp
auto matrix = make_tensor(ptr, make_shape(8, 16));

auto row = matrix(3, _);
assert(rank(row) == 1);
assert(size(row) == 16);

auto col = matrix(_, 5);
assert(rank(col) == 1);
assert(size(col) == 8);

auto all = matrix(_, _);
assert(rank(all) == 2);
assert(size<0>(all) == 8);
assert(size<1>(all) == 16);
```

## 4.10 高级 Slicing 技巧

### 链式 Slicing

```cpp
// 三维 Tensor
auto tensor_3d = make_tensor(ptr, make_shape(4, 8, 16));

// 链式 slicing
auto slice1 = tensor_3d(2, _, _);  // (8, 16)
auto slice2 = slice1(_, 5);        // (8)
auto value = slice2(3);            // 单个元素

// 等价于
auto value = tensor_3d(2, 3, 5);
```

### 条件 Slicing

```cpp
template <class Tensor>
auto conditional_slice(Tensor const& tensor, bool slice_row, int index) {
    if (slice_row) {
        return tensor(index, _);  // 返回行
    } else {
        return tensor(_, index);  // 返回列
    }
}
```

### Slicing 与 Composition 的组合

```cpp
// 先 composition，再 slicing
auto tensor = make_tensor(ptr, 128);
auto reshaped = composition(tensor, make_shape(8, 16));
auto row = reshaped(3, _);

// 先 slicing，再 composition
auto matrix = make_tensor(ptr, make_shape(8, 16));
auto row = matrix(3, _);
auto reshaped_row = composition(row, make_shape(4, 4));
```

## 4.11 小结

本节深入讲解了 Slicing 操作：

1. **核心概念**：使用 `_` 保留维度，提取子 Tensor
2. **一维 Slicing**：基本用法和子序列提取
3. **二维 Slicing**：提取行、列、子矩阵
4. **多维 Slicing**：三维及更高维的 slicing
5. **层次化 Slicing**：使用 `make_coord` 处理复杂结构
6. **实现细节**：偏移计算和 Layout 提取
7. **实际应用**：遍历、提取、分块、边界处理
8. **性能考虑**：零开销、编译期优化、内存访问模式
9. **调试技巧**：可视化、验证、形状检查
10. **高级技巧**：链式 slicing、条件 slicing、与 composition 组合

在下一节中，我们将通过实战案例展示如何组合使用 Composition 和 Slicing 操作。

