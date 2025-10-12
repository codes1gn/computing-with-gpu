# 2. Composition 操作详解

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

