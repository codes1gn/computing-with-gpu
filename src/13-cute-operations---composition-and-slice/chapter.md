# Chapter 13: CuTe 操作 - Composition 和 Slice

## 1.1 为什么需要组合和切片

在 GPU 编程中，我们经常需要对数据进行重组和提取：

### 问题 1：如何重新解释数据的布局？

假设我们有一个一维数组，但想把它当作二维矩阵来访问：

```cuda
// 传统 CUDA 方式
float* data = ...;  // 1D 数组，128 个元素

// 手动计算 2D 索引
int row = i / 16;
int col = i % 16;
float value = data[row * 16 + col];
```

这种方式的问题：
- 索引计算容易出错
- 难以改变重组方式
- 无法利用编译器优化

### 问题 2：如何提取数据的子集？

从一个大矩阵中提取某些行或列：

```cuda
// 传统方式：手动复制
for (int i = start_row; i < end_row; ++i) {
    for (int j = start_col; j < end_col; ++j) {
        sub_matrix[...] = matrix[i * N + j];
    }
}
```

### 问题 3：如何实现复杂的数据重排？

某些算法需要特殊的数据访问模式，如：
- 转置访问
- 交错访问
- 分块访问

传统实现需要大量的索引计算代码。

## 1.2 CuTe 的解决方案

CuTe 通过 **Composition（组合）** 和 **Slicing（切片）** 提供了优雅的解决方案。

### Composition（组合）

Composition 是函数组合，它将两个 Layout 组合成一个新的 Layout：

```cpp
// Layout A: 定义数据的物理布局
auto A = make_layout(make_shape(20, 16), 
                    make_stride(16, 1));  // 行主序

// Layout B: 定义逻辑访问模式
auto B = make_layout(make_shape(5, 4),
                    make_stride(4, 1));   // 5×4 的子矩阵

// Composition: 用 B 的模式访问 A 的数据
auto C = composition(A, B);
// C 定义了如何用 5×4 的坐标访问 20×16 的数据
```

**数学定义**：
```
C(i, j) = A(B(i, j))
```

### Slicing（切片）

Slicing 从 Tensor 中提取子 Tensor：

```cpp
auto tensor = make_tensor(ptr, make_shape(8, 16));

// 提取第 3 行
auto row_3 = tensor(3, _);  // (16)

// 提取第 5 列
auto col_5 = tensor(_, 5);  // (8)

// 提取子矩阵
auto sub = tensor(make_coord(2, _), make_coord(_, 8));  // (6, 8)
```

## 1.3 Composition 的核心概念

### 函数组合

Composition 基于数学中的函数组合概念：

```
(f ∘ g)(x) = f(g(x))
```

在 CuTe 中：
- Layout 是从坐标到索引的函数
- Composition 将两个 Layout 函数组合

```cpp
// Layout A: coord -> index_A
// Layout B: coord -> index_B
// Composition C = A ∘ B: coord -> A(B(coord))
```

### Composition 的类型

CuTe 提供了多种 composition 操作：

1. **基础 composition**：组合两个 Layout
   ```cpp
   auto C = composition(A, B);
   ```

2. **By-mode composition**：对每个模式分别组合
   ```cpp
   auto C = composition(A, make_tile(B0, B1));
   ```

3. **Coalesce**：简化 Layout
   ```cpp
   auto C = coalesce(A);
   ```

## 1.4 Slicing 的核心概念

### 下划线 `_` 的含义

在 CuTe 中，`_` 是一个特殊符号，表示"保留这个维度"：

```cpp
auto tensor = make_tensor(ptr, make_shape(8, 16));

// _ 在第一个位置：保留第一维，固定第二维
auto col = tensor(_, 5);  // 形状 (8)

// _ 在第二个位置：固定第一维，保留第二维
auto row = tensor(3, _);  // 形状 (16)

// _ 在两个位置：保留所有维度
auto all = tensor(_, _);  // 形状 (8, 16)
```

### Slicing 的实现原理

Slicing 执行两个操作：

1. **计算偏移**：使用非 `_` 的坐标计算偏移量
2. **创建新 Layout**：保留 `_` 对应的模式

```cpp
// 伪代码
auto slice(tensor, coord) {
    offset = tensor.layout()(coord);  // 计算偏移
    new_layout = extract_underscore_modes(tensor.layout(), coord);
    return make_tensor(tensor.data() + offset, new_layout);
}
```

## 1.5 Composition 和 Slicing 的关系

Composition 和 Slicing 是互补的操作：

- **Composition**：改变访问模式，不改变数据
- **Slicing**：提取子集，创建新视图

它们可以组合使用：

```cpp
// 1. 先 composition：重新解释布局
auto reshaped = composition(tensor, reshape_layout);

// 2. 再 slicing：提取子集
auto sub = reshaped(make_coord(_, 5), _);
```

## 1.6 应用场景

### 场景 1：矩阵重塑

```cpp
// 将 1D 数组重塑为 2D 矩阵
auto data_1d = make_tensor(ptr, 128);  // (128)
auto reshape = make_layout(make_shape(8, 16));
auto data_2d = composition(data_1d, reshape);  // 可以用 (i, j) 访问
```

### 场景 2：数据转置

```cpp
// 原始矩阵：行主序
auto matrix = make_tensor(ptr, make_shape(M, N), LayoutRight{});

// 转置访问模式
auto transpose_layout = make_layout(make_shape(N, M),
                                   make_stride(1, N));

// 转置视图
auto transposed = composition(matrix, transpose_layout);
```

### 场景 3：分块访问

```cpp
// 大矩阵
auto matrix = make_tensor(ptr, make_shape(128, 256));

// 提取 32×64 的子块
auto block = matrix(make_coord(32, _), make_coord(_, 64));
// block 的形状是 (96, 64)
```

### 场景 4：复杂的数据重排

```cpp
// 使用 composition 实现交错访问
auto interleave_layout = make_layout(
    make_shape(make_shape(4, 8), 16),
    make_stride(make_stride(8, 1), 32)
);

auto data = make_tensor(ptr, 512);
auto interleaved = composition(data, interleave_layout);
```

## 1.7 本章学习路线

本章将深入学习 Composition 和 Slicing 操作：

### 第 2 节：Composition 操作详解

- **基础 composition**：函数组合的数学原理
- **By-mode composition**：对每个模式分别组合
- **Composition tilers**：使用 tiler 进行组合
- **实际应用**：矩阵重塑、转置、重排

### 第 3 节：Coalesce 操作

- **Coalesce 的定义**：简化 Layout
- **By-mode coalesce**：对每个模式分别简化
- **Coalesce 的规则**：何时可以合并模式
- **性能优化**：减少索引计算开销

### 第 4 节：Slicing 操作详解

- **基础 slicing**：使用 `_` 提取子 Tensor
- **多维 slicing**：处理高维 Tensor
- **层次化 slicing**：处理嵌套结构
- **Slicing 的性能**：零开销抽象

### 第 5 节：实战案例

- 矩阵转置的多种实现
- 分块矩阵操作
- 数据重排优化
- Composition 和 Slicing 的组合使用

## 1.8 核心概念预览

### Composition 的数学性质

Composition 满足结合律：

```
(A ∘ B) ∘ C = A ∘ (B ∘ C)
```

这意味着我们可以链式组合多个 Layout：

```cpp
auto result = composition(composition(A, B), C);
// 等价于
auto result = composition(A, composition(B, C));
```

### Coalesce 的作用

Coalesce 简化 Layout，减少模式数量：

```cpp
// 原始 Layout：多个模式
auto layout = make_layout(make_shape(2, 2, 3),
                         make_stride(1, 2, 4));  // (2,2,3):(1,2,4)

// Coalesce：合并连续的模式
auto simplified = coalesce(layout);  // 12:1
```

### Slicing 的零开销

Slicing 不复制数据，只创建新的视图：

```cpp
auto tensor = make_tensor(ptr, make_shape(1024, 1024));
auto sub = tensor(make_coord(100, _), make_coord(_, 200));

// sub 和 tensor 共享同一块内存
// 修改 sub 会影响 tensor
```

## 1.9 性能考虑

### 编译期 vs 运行时

```cpp
// 编译期：零开销
auto layout = make_layout(Shape<_8, _16>{});
auto reshaped = composition(layout, Shape<_4, _32>{});

// 运行时：可能有开销
int m = 8, n = 16;
auto layout = make_layout(make_shape(m, n));
auto reshaped = composition(layout, make_shape(4, 32));
```

### 内存访问模式

Composition 可能改变内存访问模式：

```cpp
// 原始：连续访问
auto layout = make_layout(make_shape(8, 16), LayoutLeft{});

// Composition 后：可能变成跨步访问
auto reshaped = composition(layout, some_layout);
```

**建议**：使用 `print_layout` 可视化访问模式。

### Coalesce 的优化

Coalesce 可以减少索引计算：

```cpp
// 未 coalesce：多次乘法和加法
auto layout = make_layout(make_shape(2, 2, 2, 2),
                         make_stride(1, 2, 4, 8));

// Coalesce 后：单次乘法
auto simplified = coalesce(layout);  // 16:1
```

## 1.10 小结

本节介绍了组合和切片操作的基本概念：

1. **问题背景**：数据重组和提取的需求
2. **CuTe 解决方案**：Composition 和 Slicing
3. **核心概念**：
   - Composition：函数组合
   - Slicing：使用 `_` 提取子集
   - Coalesce：简化 Layout
4. **应用场景**：重塑、转置、分块、重排
5. **性能考虑**：编译期 vs 运行时、内存访问模式

在接下来的章节中，我们将深入学习每种操作的细节和应用。



---

## 2.1 Composition 的数学定义

Composition 是函数组合的直接应用。给定两个 Layout A 和 B，它们的组合 C = A ∘ B 定义为：

```
C(coord) = A(B(coord))
```

### 数学性质

**后置条件**（Post-conditions）：

```cpp
// 1. B 的形状与 C 的形状兼容
compatible(layout_b, result);

// 2. 对于所有有效坐标 i，C(i) == A(B(i))
for all i, 0 <= i < size(layout_b):
    result(i) == layout_a(layout_b(i))
```

### 实现原理

```cpp
template <class LayoutA, class LayoutB>
auto composition(LayoutA const& layout_a, LayoutB const& layout_b) {
    // 计算新的 Shape（来自 B）
    auto new_shape = shape(layout_b);
    
    // 计算新的 Stride（通过组合 A 和 B 的 stride）
    auto new_stride = compute_composed_stride(layout_a, layout_b);
    
    return make_layout(new_shape, new_stride);
}
```

## 2.2 一维 Composition 示例

### 示例 1：简单重塑

```cpp
// Layout A: 20 个元素，步长为 2
auto A = make_layout(20, 2);  // 20:2

// Layout B: 5 个元素，步长为 4
auto B = make_layout(5, 4);   // 5:4

// Composition C = A ∘ B
auto C = composition(A, B);   // 5:8

// 验证
C(0) == A(B(0)) == A(0) == 0
C(1) == A(B(1)) == A(4) == 8
C(2) == A(B(2)) == A(8) == 16
C(3) == A(B(3)) == A(12) == 24
C(4) == A(B(4)) == A(16) == 32
```

**可视化**：

```
Layout A (20:2):
索引: 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19
值:   0  2  4  6  8 10 12 14 16 18 20 22 24 26 28 30 32 34 36 38

Layout B (5:4) 选择的索引:
      0        4        8        12       16
      ↓        ↓        ↓        ↓        ↓
值:   0        8        16       24       32

Composition C (5:8):
索引: 0  1  2  3  4
值:   0  8 16 24 32
```

### 示例 2：提取子序列

```cpp
// Layout A: 100 个元素，步长为 1
auto A = make_layout(100, 1);  // 100:1

// Layout B: 10 个元素，步长为 1（从索引 0 开始）
auto B = make_layout(10, 1);   // 10:1

// Composition: 提取前 10 个元素
auto C = composition(A, B);    // 10:1
```

### 示例 3：跨步访问

```cpp
// Layout A: 32 个元素，步长为 1
auto A = make_layout(32, 1);   // 32:1

// Layout B: 8 个元素，步长为 4（每隔 4 个取一个）
auto B = make_layout(8, 4);    // 8:4

// Composition: 提取索引 0, 4, 8, 12, ..., 28
auto C = composition(A, B);    // 8:4
```

## 2.3 二维 Composition 示例

### 示例 1：矩阵重塑

```cpp
// Layout A: 20×16 的矩阵，行主序
auto A = make_layout(make_shape(20, 16),
                    make_stride(16, 1));

// Layout B: 5×4 的子矩阵，列主序
auto B = make_layout(make_shape(5, 4),
                    make_stride(1, 5));

// Composition
auto C = composition(A, B);
// C 定义了如何用 5×4 的坐标访问 20×16 的数据

// 计算过程示例
C(0, 0) == A(B(0, 0)) == A(0, 0) == 0
C(1, 0) == A(B(1, 0)) == A(1, 0) == 16
C(0, 1) == A(B(0, 1)) == A(5, 0) == 80
C(1, 1) == A(B(1, 1)) == A(6, 0) == 96
```

### 示例 2：矩阵转置

```cpp
// Layout A: 8×16 的矩阵，行主序
auto A = make_layout(make_shape(8, 16),
                    make_stride(16, 1));

// Layout B: 16×8 的矩阵，列主序（转置的访问模式）
auto B = make_layout(make_shape(16, 8),
                    make_stride(1, 16));

// Composition: 转置访问
auto C = composition(A, B);

// 验证
C(i, j) == A(B(i, j)) == A(j, i)  // 转置
```

### 示例 3：提取子矩阵

```cpp
// Layout A: 12×16 的矩阵
auto A = make_layout(make_shape(12, 16),
                    make_stride(16, 1));

// Layout B: 从 (2, 3) 开始的 4×8 子矩阵
auto B = make_layout(make_shape(4, 8),
                    make_stride(16, 1));  // 保持相同的 stride
// 需要额外的偏移：2 * 16 + 3 = 35

// Composition（需要配合偏移使用）
auto C = composition(A, B);
// 实际使用时需要调整起始指针
```

## 2.4 By-Mode Composition

By-mode composition 对每个模式分别应用 composition。

### 定义

```cpp
// 对于 rank-2 的 Layout
auto A = make_layout(make_shape(M0, M1), make_stride(S0, S1));
auto tiler = make_tile(B0, B1);

// By-mode composition
auto C = composition(A, tiler);
// 等价于
auto C = make_layout(composition(layout<0>(A), B0),
                    composition(layout<1>(A), B1));
```

### 示例

```cpp
// Layout A: 12×32 的矩阵
auto A = make_layout(make_shape(12, 32),
                    make_stride(59, 13));

// Tiler: 对每个模式分别定义
auto tiler = make_tile(
    make_layout(3, 4),   // 第一维：3 个元素，步长 4
    make_layout(8, 2)    // 第二维：8 个元素，步长 2
);

// By-mode composition
auto C = composition(A, tiler);
// C 的形状是 (3, 8)
// C 的 stride 是根据 A 和 tiler 计算得出
```

**可视化**：

```
原始矩阵 A (12×32):
+--+--+--+--+--+--+--+--+--+--+--+--+
|  |  |  |  |  |  |  |  |  |  |  |  |  12 行
+--+--+--+--+--+--+--+--+--+--+--+--+
              32 列

Tiler 选择的元素（灰色标记）:
- 第一维：每隔 4 个取 1 个，共 3 个
- 第二维：每隔 2 个取 1 个，共 8 个

结果 C (3×8):
+--+--+--+--+--+--+--+--+
|  |  |  |  |  |  |  |  |  3 行
+--+--+--+--+--+--+--+--+
        8 列
```

## 2.5 Composition Tilers

Tiler 可以是多种形式：

### 1. Layout Tiler

```cpp
auto tiler = make_layout(make_shape(4, 8),
                        make_stride(2, 1));
auto result = composition(layout, tiler);
```

### 2. Shape Tiler（隐式 stride-1）

```cpp
auto tiler = make_shape(4, 8);  // 等价于 make_layout(make_shape(4, 8), make_stride(1, 4))
auto result = composition(layout, tiler);
```

### 3. Tuple of Tilers（by-mode）

```cpp
auto tiler = make_tile(
    make_layout(4, 2),   // 第一个模式的 tiler
    make_layout(8, 1)    // 第二个模式的 tiler
);
auto result = composition(layout, tiler);
```

### 4. 混合 Tiler

```cpp
auto tiler = make_tile(
    make_shape(4),       // 第一个模式：Shape（隐式 stride-1）
    make_layout(8, 2)    // 第二个模式：Layout
);
auto result = composition(layout, tiler);
```

## 2.6 计算 Composition 的算法

### 基本算法

对于整数 Shape 和 Stride：

```cpp
// A = s_a:d_a, B = s_b:d_b
// C = A ∘ B = s_b:(d_a * d_b)

auto A = make_layout(s_a, d_a);
auto B = make_layout(s_b, d_b);
auto C = make_layout(s_b, d_a * d_b);
```

### 多模式算法

对于多模式 Layout，需要：

1. **Divide out stride**：计算跨步后的 shape
2. **Mod out shape**：保持 shape 兼容

```cpp
// 示例：(6, 2):(8, 4) ∘ 4:5

// 1. Divide out stride 5
//    (6, 2) / 5 => (6/5, 2) => (2, 2)  // 向上取整
//    stride: (8*5, 4) => (40, 4)

// 2. Mod out shape 4
//    (2, 2) % 4 => (2, 2)  // 保持前 4 个元素
//    stride: (40, 4)

// 结果：(2, 2):(40, 4)
```

## 2.7 Composition 的实际应用

### 应用 1：矩阵重塑

```cpp
// 将 1D 数组重塑为 2D 矩阵
template <class Tensor>
auto reshape_to_matrix(Tensor const& tensor, int M, int N) {
    auto reshape_layout = make_layout(make_shape(M, N));
    return composition(tensor, reshape_layout);
}

// 使用
auto data_1d = make_tensor(ptr, 128);
auto data_2d = reshape_to_matrix(data_1d, 8, 16);
// 现在可以用 data_2d(i, j) 访问
```

### 应用 2：提取子块

```cpp
// 从大矩阵中提取规则的子块
template <class Tensor>
auto extract_subblock(Tensor const& tensor, 
                     int tile_m, int tile_n,
                     int stride_m, int stride_n) {
    auto subblock_layout = make_layout(
        make_shape(tile_m, tile_n),
        make_stride(stride_m, stride_n)
    );
    return composition(tensor, subblock_layout);
}

// 使用：提取每隔一个元素
auto matrix = make_tensor(ptr, make_shape(16, 32));
auto subblock = extract_subblock(matrix, 8, 16, 2, 2);
// subblock 包含原矩阵的每隔一个元素
```

### 应用 3：数据转置

```cpp
// 转置访问（不复制数据）
template <class Tensor>
auto transpose_view(Tensor const& tensor) {
    auto M = size<0>(tensor);
    auto N = size<1>(tensor);
    
    // 创建转置的访问模式
    auto transpose_layout = make_layout(
        make_shape(N, M),
        make_stride(1, N)  // 假设原始是行主序
    );
    
    return composition(tensor, transpose_layout);
}

// 使用
auto matrix = make_tensor(ptr, make_shape(8, 16), LayoutRight{});
auto transposed = transpose_view(matrix);
// transposed(i, j) == matrix(j, i)
```

### 应用 4：复杂的数据重排

```cpp
// 实现 swizzle 模式（避免 bank conflict）
template <class Tensor>
auto swizzle_view(Tensor const& tensor) {
    // 定义 swizzle 模式
    auto swizzle_layout = make_layout(
        make_shape(make_shape(4, 8), 16),
        make_stride(make_stride(8, 1), 32)
    );
    
    return composition(tensor, swizzle_layout);
}
```

## 2.8 Composition 的性能优化

### 优化 1：使用静态 Layout

```cpp
// 好：编译期计算
auto tiler = make_layout(Shape<_4, _8>{}, Stride<_2, _1>{});
auto result = composition(layout, tiler);

// 不好：运行时计算
int m = 4, n = 8;
auto tiler = make_layout(make_shape(m, n), make_stride(2, 1));
auto result = composition(layout, tiler);
```

### 优化 2：避免重复 Composition

```cpp
// 不好：每次循环都重新计算
for (int i = 0; i < N; ++i) {
    auto reshaped = composition(tensor, tiler);  // 重复计算
    process(reshaped(i));
}

// 好：只计算一次
auto reshaped = composition(tensor, tiler);
for (int i = 0; i < N; ++i) {
    process(reshaped(i));
}
```

### 优化 3：Composition 链的优化

```cpp
// 可以优化：多次 composition
auto C1 = composition(A, B);
auto C2 = composition(C1, D);

// 由于结合律，可以重新组合
auto C2 = composition(A, composition(B, D));
// 如果 B 和 D 是静态的，composition(B, D) 可以在编译期计算
```

## 2.9 Composition 的调试

### 使用 print_layout 可视化

```cpp
auto A = make_layout(make_shape(8, 16), make_stride(16, 1));
auto B = make_layout(make_shape(4, 8), make_stride(2, 1));
auto C = composition(A, B);

print_layout(C);
// 输出 2D 表格，显示 C 的映射关系
```

### 验证 Composition 的正确性

```cpp
// 验证：C(i) == A(B(i))
auto A = make_layout(...);
auto B = make_layout(...);
auto C = composition(A, B);

for (int i = 0; i < size(B); ++i) {
    assert(C(i) == A(B(i)));
}
```

### 检查 Shape 兼容性

```cpp
auto A = make_layout(...);
auto B = make_layout(...);

// 检查 B 的所有坐标是否在 A 的范围内
assert(cosize(B) <= size(A));
```

## 2.10 小结

本节深入讲解了 Composition 操作：

1. **数学定义**：C(coord) = A(B(coord))
2. **一维示例**：重塑、提取、跨步访问
3. **二维示例**：矩阵重塑、转置、子矩阵
4. **By-mode composition**：对每个模式分别组合
5. **Composition tilers**：Layout、Shape、Tuple
6. **计算算法**：divide out stride, mod out shape
7. **实际应用**：重塑、提取、转置、重排
8. **性能优化**：静态 Layout、避免重复、链优化
9. **调试技巧**：print_layout、验证、兼容性检查

在下一节中，我们将学习 Coalesce 操作，它用于简化 Layout。



---

## 3.1 Coalesce 的核心概念

Coalesce（合并）是一种 Layout 简化操作，它将多个可以合并的模式合并成一个模式，从而减少 Layout 的复杂度和索引计算开销。

### 为什么需要 Coalesce？

在 Layout 操作过程中，经常会产生冗余的模式：

```cpp
// 经过多次操作后的 Layout
auto layout = make_layout(make_shape(2, 2, 3, 4),
                         make_stride(1, 2, 4, 12));
// (2,2,3,4):(1,2,4,12)

// 这个 Layout 可以简化
auto simplified = coalesce(layout);
// 48:1（单一模式）
```

**好处**：
1. **减少索引计算**：更少的模式意味着更少的乘法和加法
2. **提高可读性**：简化的 Layout 更容易理解
3. **优化编译**：编译器更容易优化简单的 Layout

## 3.2 Coalesce 的数学定义

### 合并条件

两个相邻的模式可以合并，当且仅当：

```
stride[i] * shape[i] == stride[i+1]
```

这意味着第 i 个模式的"结束"正好是第 i+1 个模式的"开始"。

### 示例

```cpp
// 可以合并的情况
auto layout1 = make_layout(make_shape(2, 3),
                          make_stride(1, 2));
// stride[0] * shape[0] = 1 * 2 = 2 = stride[1] ✓
// 可以合并成 6:1

// 不能合并的情况
auto layout2 = make_layout(make_shape(2, 3),
                          make_stride(1, 3));
// stride[0] * shape[0] = 1 * 2 = 2 ≠ 3 = stride[1] ✗
// 不能合并，保持 (2,3):(1,3)
```

## 3.3 一维 Coalesce 示例

### 示例 1：完全合并

```cpp
// 原始 Layout：4 个模式
auto layout = make_layout(make_shape(2, 2, 2, 2),
                         make_stride(1, 2, 4, 8));
// (2,2,2,2):(1,2,4,8)

// Coalesce
auto simplified = coalesce(layout);
// 16:1

// 验证
// stride[0] * shape[0] = 1 * 2 = 2 = stride[1] ✓
// stride[1] * shape[1] = 2 * 2 = 4 = stride[2] ✓
// stride[2] * shape[2] = 4 * 2 = 8 = stride[3] ✓
// 所有模式都可以合并
```

### 示例 2：部分合并

```cpp
// 原始 Layout
auto layout = make_layout(make_shape(2, 2, 3),
                         make_stride(1, 2, 5));
// (2,2,3):(1,2,5)

// Coalesce
auto simplified = coalesce(layout);
// (4,3):(1,5)

// 验证
// stride[0] * shape[0] = 1 * 2 = 2 = stride[1] ✓ 可以合并
// stride[1] * shape[1] = 2 * 2 = 4 ≠ 5 = stride[2] ✗ 不能合并
// 前两个模式合并，第三个保持独立
```

### 示例 3：无法合并

```cpp
// 原始 Layout
auto layout = make_layout(make_shape(2, 3, 4),
                         make_stride(1, 3, 10));
// (2,3,4):(1,3,10)

// Coalesce
auto simplified = coalesce(layout);
// (2,3,4):(1,3,10)（保持不变）

// 验证
// stride[0] * shape[0] = 1 * 2 = 2 ≠ 3 = stride[1] ✗
// stride[1] * shape[1] = 3 * 3 = 9 ≠ 10 = stride[2] ✗
// 没有模式可以合并
```

## 3.4 多维 Coalesce 示例

### 示例 1：矩阵 Layout

```cpp
// 行主序矩阵：8×16
auto layout = make_layout(make_shape(8, 16),
                         make_stride(16, 1));
// (8,16):(16,1)

// Coalesce
auto simplified = coalesce(layout);
// 128:1（完全展平）

// 验证
// 第二维：stride[1] * shape[1] = 1 * 16 = 16 = stride[0] ✓
// 可以合并（注意：coalesce 从最内层开始）
```

### 示例 2：分块矩阵

```cpp
// 分块的矩阵 Layout
auto layout = make_layout(make_shape(make_shape(4, 2), make_shape(8, 3)),
                         make_stride(make_stride(1, 4), make_stride(8, 64)));
// ((4,2),(8,3)):((1,4),(8,64))

// Coalesce
auto simplified = coalesce(layout);
// ((8),(24)):(1,8)

// 验证
// 第一个模式：stride[0,0] * shape[0,0] = 1 * 4 = 4 = stride[0,1] ✓
// 第二个模式：stride[1,0] * shape[1,0] = 8 * 8 = 64 = stride[1,1] ✓
```

## 3.5 By-Mode Coalesce

By-mode coalesce 对每个顶层模式分别执行 coalesce。

### 定义

```cpp
template <class Layout>
auto coalesce(Layout const& layout) {
    // 对每个顶层模式分别 coalesce
    return make_layout(
        coalesce(layout<0>(layout)),
        coalesce(layout<1>(layout)),
        ...
    );
}
```

### 示例

```cpp
// 层次化 Layout
auto layout = make_layout(
    make_shape(make_shape(2, 2), make_shape(3, 4)),
    make_stride(make_stride(1, 2), make_stride(4, 12))
);
// ((2,2),(3,4)):((1,2),(4,12))

// By-mode coalesce
auto simplified = coalesce(layout);
// (4,12):(1,4)

// 第一个模式：(2,2):(1,2) -> 4:1
// 第二个模式：(3,4):(4,12) -> 12:4
```

## 3.6 Coalesce 的实现算法

### 基本算法

```cpp
template <class Shape, class Stride>
auto coalesce_impl(Shape const& shape, Stride const& stride) {
    if (rank(shape) <= 1) {
        return make_layout(shape, stride);
    }
    
    vector<int> new_shape;
    vector<int> new_stride;
    
    new_shape.push_back(shape[0]);
    new_stride.push_back(stride[0]);
    
    for (int i = 1; i < rank(shape); ++i) {
        // 检查是否可以合并
        if (new_stride.back() * new_shape.back() == stride[i]) {
            // 可以合并：扩展当前模式
            new_shape.back() *= shape[i];
        } else {
            // 不能合并：添加新模式
            new_shape.push_back(shape[i]);
            new_stride.push_back(stride[i]);
        }
    }
    
    return make_layout(new_shape, new_stride);
}
```

### 递归算法（处理层次化 Layout）

```cpp
template <class Layout>
auto coalesce_recursive(Layout const& layout) {
    // 1. 对每个子模式递归 coalesce
    auto coalesced_modes = transform(layout, [](auto const& mode) {
        return coalesce_recursive(mode);
    });
    
    // 2. 尝试合并相邻的模式
    return merge_adjacent_modes(coalesced_modes);
}
```

## 3.7 Coalesce 的实际应用

### 应用 1：简化复杂 Layout

```cpp
// 经过多次操作后的复杂 Layout
auto layout = composition(
    composition(A, B),
    composition(C, D)
);

// 简化
auto simplified = coalesce(layout);

// 使用简化后的 Layout
auto tensor = make_tensor(ptr, simplified);
```

### 应用 2：优化索引计算

```cpp
// 未优化：多次乘法和加法
auto complex_layout = make_layout(make_shape(2, 2, 2, 2, 2),
                                 make_stride(1, 2, 4, 8, 16));
int index = complex_layout(i0, i1, i2, i3, i4);
// index = i0*1 + i1*2 + i2*4 + i3*8 + i4*16

// 优化：单次乘法
auto simple_layout = coalesce(complex_layout);  // 32:1
int index = simple_layout(i);
// index = i * 1
```

### 应用 3：检测连续性

```cpp
// 检查 Layout 是否表示连续内存
template <class Layout>
bool is_contiguous(Layout const& layout) {
    auto coalesced = coalesce(layout);
    // 如果 coalesce 后只有一个模式，且 stride 为 1，则是连续的
    return rank(coalesced) == 1 && stride<0>(coalesced) == 1;
}

// 使用
auto layout1 = make_layout(make_shape(8, 16), make_stride(16, 1));
assert(is_contiguous(layout1));  // true（行主序，连续）

auto layout2 = make_layout(make_shape(8, 16), make_stride(1, 8));
assert(is_contiguous(layout2));  // true（列主序，连续）

auto layout3 = make_layout(make_shape(8, 16), make_stride(2, 16));
assert(!is_contiguous(layout3)); // false（有间隙）
```

### 应用 4：向量化优化

```cpp
// 检查是否可以向量化访问
template <class Layout, int VecSize>
bool can_vectorize(Layout const& layout) {
    auto coalesced = coalesce(layout);
    
    // 检查最内层模式是否对齐
    if (rank(coalesced) == 0) return false;
    
    auto inner_stride = stride<0>(coalesced);
    auto inner_size = size<0>(coalesced);
    
    return inner_stride == 1 && inner_size % VecSize == 0;
}

// 使用
auto layout = make_layout(make_shape(8, 16), LayoutLeft{});
if (can_vectorize<decltype(layout), 4>(layout)) {
    // 可以使用 float4 向量化加载
}
```

## 3.8 Coalesce 的性能影响

### 性能提升示例

```cpp
// 测试：复杂 Layout vs 简化 Layout

// 复杂 Layout
auto complex = make_layout(make_shape(2, 2, 2, 2, 2, 2),
                          make_stride(1, 2, 4, 8, 16, 32));

// 简化 Layout
auto simple = coalesce(complex);  // 64:1

// 索引计算性能
// complex(i0, i1, i2, i3, i4, i5): 6 次乘法 + 5 次加法
// simple(i): 1 次乘法

// 性能提升：约 5-10x（取决于编译器优化）
```

### 编译期优化

```cpp
// 静态 Layout：编译期 coalesce
auto static_layout = make_layout(Shape<_2, _2, _2>{}, 
                                Stride<_1, _2, _4>{});
auto coalesced = coalesce(static_layout);
// 编译器可以在编译期完成所有计算

// 动态 Layout：运行时 coalesce
int s0 = 2, s1 = 2, s2 = 2;
auto dynamic_layout = make_layout(make_shape(s0, s1, s2),
                                 make_stride(1, 2, 4));
auto coalesced = coalesce(dynamic_layout);
// 需要运行时计算
```

## 3.9 Coalesce 的限制和注意事项

### 限制 1：不改变语义

Coalesce 只是简化表示，不改变 Layout 的语义：

```cpp
auto layout = make_layout(make_shape(2, 3), make_stride(1, 2));
auto coalesced = coalesce(layout);  // 6:1

// 这两个 Layout 映射相同
for (int i = 0; i < 6; ++i) {
    assert(layout(i) == coalesced(i));
}
```

### 限制 2：可能丢失结构信息

```cpp
// 原始：2D 结构
auto layout_2d = make_layout(make_shape(8, 16), LayoutLeft{});

// Coalesce：1D 结构
auto layout_1d = coalesce(layout_2d);  // 128:1

// 丢失了 2D 结构信息
// 如果需要保持 2D 访问，不应该 coalesce
```

### 限制 3：层次化 Layout 的处理

```cpp
// 层次化 Layout
auto layout = make_layout(
    make_shape(make_shape(2, 2), make_shape(3, 4)),
    make_stride(make_stride(1, 2), make_stride(4, 12))
);

// Coalesce 可能改变层次结构
auto coalesced = coalesce(layout);
// 可能从 ((2,2),(3,4)) 变成 (4,12) 或其他形式
```

## 3.10 Coalesce 的调试

### 可视化 Coalesce 的效果

```cpp
auto layout = make_layout(make_shape(2, 2, 3),
                         make_stride(1, 2, 4));

printf("Before coalesce:\n");
print_layout(layout);

auto coalesced = coalesce(layout);

printf("After coalesce:\n");
print_layout(coalesced);
```

### 验证 Coalesce 的正确性

```cpp
template <class Layout>
void verify_coalesce(Layout const& layout) {
    auto coalesced = coalesce(layout);
    
    // 验证：映射相同
    for (int i = 0; i < size(layout); ++i) {
        assert(layout(i) == coalesced(i));
    }
    
    // 验证：大小相同
    assert(size(layout) == size(coalesced));
    assert(cosize(layout) == cosize(coalesced));
    
    printf("Coalesce verification passed!\n");
}
```

## 3.11 Coalesce 的高级用法

### 条件 Coalesce

```cpp
// 只在满足特定条件时 coalesce
template <class Layout>
auto conditional_coalesce(Layout const& layout, bool should_coalesce) {
    if (should_coalesce) {
        return coalesce(layout);
    } else {
        return layout;
    }
}
```

### 部分 Coalesce

```cpp
// 只 coalesce 特定的模式
template <class Layout, int... Modes>
auto partial_coalesce(Layout const& layout) {
    // 只对指定的模式执行 coalesce
    // 实现略
}
```

### Coalesce 与其他操作的组合

```cpp
// Composition + Coalesce
auto composed = composition(layout_a, layout_b);
auto simplified = coalesce(composed);

// Division + Coalesce
auto divided = zipped_divide(layout, tiler);
auto tile_simplified = coalesce(layout<0>(divided));
auto rest_simplified = coalesce(layout<1>(divided));
```

## 3.12 小结

本节深入讲解了 Coalesce 操作：

1. **核心概念**：合并可以合并的模式，简化 Layout
2. **合并条件**：`stride[i] * shape[i] == stride[i+1]`
3. **一维示例**：完全合并、部分合并、无法合并
4. **多维示例**：矩阵、分块矩阵
5. **By-mode coalesce**：对每个模式分别处理
6. **实现算法**：基本算法和递归算法
7. **实际应用**：简化 Layout、优化索引、检测连续性、向量化
8. **性能影响**：减少索引计算开销
9. **限制和注意事项**：不改变语义、可能丢失结构信息
10. **调试技巧**：可视化、验证正确性

在下一节中，我们将学习 Slicing 操作的详细内容。



---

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



---

本节通过完整的实战案例，展示如何在实际 GPU 编程中组合使用 Composition、Coalesce 和 Slicing 操作。

## 5.1 案例 1：矩阵转置的多种实现

矩阵转置是一个经典问题，我们将展示使用 CuTe 的多种实现方式。

### 方法 1：使用 Composition 创建转置视图

```cpp
template <class Tensor>
auto transpose_view(Tensor const& tensor) {
    auto M = size<0>(tensor);
    auto N = size<1>(tensor);
    
    // 创建转置的访问模式
    auto transpose_layout = make_layout(make_shape(N, M),
                                       make_stride(1, N));
    
    // 使用 composition 创建转置视图
    return composition(tensor, transpose_layout);
}

// 使用
__global__ void transpose_kernel_v1(float* A, float* B, int M, int N) {
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, N));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(N, M));
    
    // 创建 A 的转置视图
    auto A_T = transpose_view(gmem_A);
    
    // 直接复制（A_T 和 B 的形状相同）
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < size(gmem_B)) {
        gmem_B(tid) = A_T(tid);
    }
}
```

### 方法 2：使用共享内存优化

```cpp
template <int TILE_M, int TILE_N>
__global__ void transpose_kernel_v2(float* A, float* B, int M, int N) {
    // 共享内存（添加 padding 避免 bank conflict）
    __shared__ float smem[TILE_M][TILE_N + 1];
    auto smem_tensor = make_tensor(make_smem_ptr(&smem[0][0]),
                                  make_shape(Int<TILE_M>{}, Int<TILE_N>{}),
                                  make_stride(Int<TILE_N + 1>{}, Int<1>{}));
    
    // 全局内存 Tensor
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, N));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(N, M));
    
    // 计算当前 tile 的位置
    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x;
    
    // 从 A 加载到共享内存
    auto gmem_A_tile = gmem_A(make_coord(tile_m * TILE_M, _),
                             make_coord(_, tile_n * TILE_N));
    
    // 线程级分区
    auto thread_layout = make_layout(make_shape(Int<256>{}));
    auto thread_gmem = local_partition(gmem_A_tile, thread_layout, threadIdx.x);
    auto thread_smem = local_partition(smem_tensor, thread_layout, threadIdx.x);
    
    // 复制：gmem -> smem
    copy(thread_gmem, thread_smem);
    __syncthreads();
    
    // 转置：从共享内存读取时交换索引
    auto gmem_B_tile = gmem_B(make_coord(tile_n * TILE_N, _),
                             make_coord(_, tile_m * TILE_M));
    
    // 创建转置的共享内存视图
    auto smem_T = transpose_view(smem_tensor);
    
    auto thread_gmem_B = local_partition(gmem_B_tile, thread_layout, threadIdx.x);
    auto thread_smem_T = local_partition(smem_T, thread_layout, threadIdx.x);
    
    // 复制：smem (transposed) -> gmem
    copy(thread_smem_T, thread_gmem_B);
}
```

### 方法 3：使用 Slicing 逐行/列处理

```cpp
__global__ void transpose_kernel_v3(float* A, float* B, int M, int N) {
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, N));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(N, M));
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M) {
        // 提取 A 的第 row 行
        auto A_row = gmem_A(row, _);
        
        // 写入 B 的第 row 列
        for (int j = 0; j < N; ++j) {
            gmem_B(j, row) = A_row(j);
        }
    }
}
```

## 5.2 案例 2：分块矩阵乘法优化

使用 Composition 和 Slicing 实现高效的分块 GEMM。

### 完整实现

```cpp
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_tiled(float* A, float* B, float* C, int M, int N, int K) {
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
    
    // 寄存器累加器
    auto acc = make_tensor<float>(Shape<Int<TM>, Int<TN>>{});
    clear(acc);
    
    // Threadblock tile
    int bm = blockIdx.y;
    int bn = blockIdx.x;
    
    auto gmem_C_tile = gmem_C(make_coord(bm * BM, _),
                             make_coord(_, bn * BN));
    
    // 主循环：遍历 K 维度
    int num_k_tiles = (K + BK - 1) / BK;
    
    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        // 1. 加载 A 和 B 的 tile 到共享内存
        auto gmem_A_tile = gmem_A(make_coord(bm * BM, _),
                                 make_coord(_, k_tile * BK));
        auto gmem_B_tile = gmem_B(make_coord(k_tile * BK, _),
                                 make_coord(_, bn * BN));
        
        // 使用 composition 重塑为线程友好的布局
        auto thread_layout = make_layout(make_shape(Int<256>{}));
        
        auto thr_gmem_A = local_partition(gmem_A_tile, thread_layout, threadIdx.x);
        auto thr_smem_A = local_partition(smem_A, thread_layout, threadIdx.x);
        copy(thr_gmem_A, thr_smem_A);
        
        auto thr_gmem_B = local_partition(gmem_B_tile, thread_layout, threadIdx.x);
        auto thr_smem_B = local_partition(smem_B, thread_layout, threadIdx.x);
        copy(thr_gmem_B, thr_smem_B);
        
        __syncthreads();
        
        // 2. 计算：使用 slicing 提取每个线程的数据
        int tid = threadIdx.x;
        int tm = tid / (BN / TN);
        int tn = tid % (BN / TN);
        
        // 每个线程负责的 A 和 B 的子块
        for (int k = 0; k < BK; ++k) {
            // 使用 slicing 提取当前 k 的数据
            auto A_k = smem_A(_, k);  // 列向量
            auto B_k = smem_B(k, _);  // 行向量
            
            // 外积累加
            for (int m = 0; m < TM; ++m) {
                for (int n = 0; n < TN; ++n) {
                    acc(m, n) += A_k(tm * TM + m) * B_k(tn * TN + n);
                }
            }
        }
        
        __syncthreads();
    }
    
    // 3. 写回结果
    for (int m = 0; m < TM; ++m) {
        for (int n = 0; n < TN; ++n) {
            int gm = (threadIdx.x / (BN / TN)) * TM + m;
            int gn = (threadIdx.x % (BN / TN)) * TN + n;
            if (gm < BM && gn < BN) {
                gmem_C_tile(gm, gn) = acc(m, n);
            }
        }
    }
}
```

## 5.3 案例 3：图像卷积

使用 Slicing 实现高效的图像卷积。

### 2D 卷积实现

```cpp
template <int KERNEL_SIZE>
__global__ void conv2d_kernel(float* input, float* kernel, float* output,
                             int H, int W, int C) {
    // 输入图像：H×W×C
    auto img = make_tensor(make_gmem_ptr(input),
                          make_shape(H, W, C));
    
    // 卷积核：KERNEL_SIZE×KERNEL_SIZE×C
    auto kern = make_tensor(make_gmem_ptr(kernel),
                           make_shape(Int<KERNEL_SIZE>{}, 
                                     Int<KERNEL_SIZE>{}, C));
    
    // 输出：H×W
    auto out = make_tensor(make_gmem_ptr(output),
                          make_shape(H, W));
    
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (h >= KERNEL_SIZE/2 && h < H - KERNEL_SIZE/2 &&
        w >= KERNEL_SIZE/2 && w < W - KERNEL_SIZE/2) {
        
        float sum = 0.0f;
        
        // 遍历卷积核
        for (int kh = 0; kh < KERNEL_SIZE; ++kh) {
            for (int kw = 0; kw < KERNEL_SIZE; ++kw) {
                int ih = h + kh - KERNEL_SIZE/2;
                int iw = w + kw - KERNEL_SIZE/2;
                
                // 使用 slicing 提取通道维度
                auto img_pixel = img(ih, iw, _);  // C 个通道
                auto kern_pixel = kern(kh, kw, _); // C 个通道
                
                // 点积
                for (int c = 0; c < C; ++c) {
                    sum += img_pixel(c) * kern_pixel(c);
                }
            }
        }
        
        out(h, w) = sum;
    }
}
```

### 使用共享内存优化

```cpp
template <int TILE_H, int TILE_W, int KERNEL_SIZE>
__global__ void conv2d_smem_kernel(float* input, float* kernel, float* output,
                                  int H, int W, int C) {
    // 共享内存：包含 halo 区域
    constexpr int SMEM_H = TILE_H + KERNEL_SIZE - 1;
    constexpr int SMEM_W = TILE_W + KERNEL_SIZE - 1;
    
    __shared__ float smem[SMEM_H * SMEM_W * 32];  // 假设 C <= 32
    auto smem_tile = make_tensor(make_smem_ptr(smem),
                                make_shape(Int<SMEM_H>{}, Int<SMEM_W>{}, C));
    
    auto img = make_tensor(make_gmem_ptr(input), make_shape(H, W, C));
    auto kern = make_tensor(make_gmem_ptr(kernel),
                           make_shape(Int<KERNEL_SIZE>{}, 
                                     Int<KERNEL_SIZE>{}, C));
    auto out = make_tensor(make_gmem_ptr(output), make_shape(H, W));
    
    // 计算当前 tile 的位置
    int tile_h = blockIdx.y * TILE_H;
    int tile_w = blockIdx.x * TILE_W;
    
    // 加载到共享内存（包含 halo）
    for (int i = threadIdx.y; i < SMEM_H; i += blockDim.y) {
        for (int j = threadIdx.x; j < SMEM_W; j += blockDim.x) {
            int gh = tile_h + i - KERNEL_SIZE/2;
            int gw = tile_w + j - KERNEL_SIZE/2;
            
            if (gh >= 0 && gh < H && gw >= 0 && gw < W) {
                // 使用 slicing 复制整个通道
                auto src = img(gh, gw, _);
                auto dst = smem_tile(i, j, _);
                for (int c = 0; c < C; ++c) {
                    dst(c) = src(c);
                }
            }
        }
    }
    
    __syncthreads();
    
    // 计算卷积
    int h = tile_h + threadIdx.y;
    int w = tile_w + threadIdx.x;
    
    if (h < H && w < W) {
        float sum = 0.0f;
        
        for (int kh = 0; kh < KERNEL_SIZE; ++kh) {
            for (int kw = 0; kw < KERNEL_SIZE; ++kw) {
                int sh = threadIdx.y + kh;
                int sw = threadIdx.x + kw;
                
                auto smem_pixel = smem_tile(sh, sw, _);
                auto kern_pixel = kern(kh, kw, _);
                
                for (int c = 0; c < C; ++c) {
                    sum += smem_pixel(c) * kern_pixel(c);
                }
            }
        }
        
        out(h, w) = sum;
    }
}
```

## 5.4 案例 4：数据重排和 Swizzle

使用 Composition 实现复杂的数据重排模式。

### Swizzle 模式（避免 Bank Conflict）

```cpp
template <int M, int N>
auto create_swizzle_layout() {
    // 基础布局：M×N
    auto base = make_layout(make_shape(Int<M>{}, Int<N>{}));
    
    // Swizzle 模式：XOR 第二维的低位
    // 这是一个简化的 swizzle，实际的 swizzle 更复杂
    auto swizzle = make_layout(
        make_shape(Int<M>{}, Int<N>{}),
        make_stride(Int<N + 1>{}, Int<1>{})  // 添加 padding
    );
    
    return swizzle;
}

__global__ void swizzle_copy_kernel(float* src, float* dst, int M, int N) {
    __shared__ float smem[128 * 128];
    
    // 创建 swizzle 布局
    auto swizzle_layout = create_swizzle_layout<128, 128>();
    auto smem_tensor = make_tensor(make_smem_ptr(smem), swizzle_layout);
    
    auto gmem_src = make_tensor(make_gmem_ptr(src), make_shape(M, N));
    auto gmem_dst = make_tensor(make_gmem_ptr(dst), make_shape(M, N));
    
    // 加载到共享内存（使用 swizzle 布局）
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < M * N) {
        smem_tensor(tid) = gmem_src(tid);
    }
    
    __syncthreads();
    
    // 从共享内存写回（避免了 bank conflict）
    if (tid < M * N) {
        gmem_dst(tid) = smem_tensor(tid);
    }
}
```

### 复杂的数据重排

```cpp
// 将 NHWC 格式转换为 NCHW 格式
__global__ void nhwc_to_nchw(float* nhwc, float* nchw,
                            int N, int H, int W, int C) {
    // NHWC: (N, H, W, C)
    auto src = make_tensor(make_gmem_ptr(nhwc),
                          make_shape(N, H, W, C));
    
    // NCHW: (N, C, H, W)
    auto dst = make_tensor(make_gmem_ptr(nchw),
                          make_shape(N, C, H, W));
    
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int total = N * H * W * C;
    
    if (tid < total) {
        // 计算 NHWC 坐标
        int c = tid % C;
        int w = (tid / C) % W;
        int h = (tid / (C * W)) % H;
        int n = tid / (C * W * H);
        
        // 转换
        dst(n, c, h, w) = src(n, h, w, c);
    }
}
```

## 5.5 案例 5：稀疏矩阵操作

使用 Composition 和 Slicing 处理稀疏矩阵。

### CSR 格式的稀疏矩阵-向量乘法

```cpp
__global__ void spmv_csr(float* values, int* col_indices, int* row_ptrs,
                        float* x, float* y, int num_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < num_rows) {
        float sum = 0.0f;
        
        int row_start = row_ptrs[row];
        int row_end = row_ptrs[row + 1];
        
        // 创建当前行的 Tensor 视图
        auto row_values = make_tensor(values + row_start, row_end - row_start);
        auto row_cols = make_tensor(col_indices + row_start, row_end - row_start);
        
        // 计算点积
        for (int i = 0; i < size(row_values); ++i) {
            int col = row_cols(i);
            sum += row_values(i) * x[col];
        }
        
        y[row] = sum;
    }
}
```

## 5.6 性能优化总结

### 优化技巧汇总

1. **使用静态 Shape 和 Stride**
   ```cpp
   // 好
   auto layout = make_layout(Shape<_8, _16>{});
   
   // 不好
   auto layout = make_layout(make_shape(8, 16));
   ```

2. **合理使用 Coalesce**
   ```cpp
   auto complex = composition(composition(A, B), C);
   auto simplified = coalesce(complex);  // 减少索引计算
   ```

3. **避免重复的 Composition**
   ```cpp
   // 不好
   for (int i = 0; i < N; ++i) {
       auto reshaped = composition(tensor, layout);
       process(reshaped(i));
   }
   
   // 好
   auto reshaped = composition(tensor, layout);
   for (int i = 0; i < N; ++i) {
       process(reshaped(i));
   }
   ```

4. **利用 Slicing 的零开销**
   ```cpp
   // Slicing 不复制数据，可以自由使用
   auto row = matrix(i, _);
   auto col = matrix(_, j);
   ```

5. **组合使用多种操作**
   ```cpp
   // Composition + Slicing + Partitioning
   auto reshaped = composition(tensor, new_layout);
   auto tiled = zipped_divide(reshaped, tiler);
   auto tile = tiled(_, tile_idx);
   ```

## 5.7 小结

本节通过 5 个完整的实战案例展示了 Composition 和 Slicing 的实际应用：

1. **矩阵转置**：3 种不同的实现方式
2. **分块 GEMM**：组合使用多种操作
3. **图像卷积**：使用 Slicing 处理多维数据
4. **数据重排**：Swizzle 和格式转换
5. **稀疏矩阵**：处理不规则数据结构

这些案例涵盖了 GPU 编程中最常见的模式，掌握这些技术后，你将能够使用 CuTe 编写高效、可维护的 GPU 代码。

**关键要点**：
- Composition 用于改变数据的访问模式
- Slicing 用于提取数据的子集
- Coalesce 用于简化和优化 Layout
- 组合使用这些操作可以实现复杂的数据处理模式
- 始终考虑性能：使用静态类型、避免重复计算、利用零开销抽象

至此，Chapter 13 的所有内容已经完成！

