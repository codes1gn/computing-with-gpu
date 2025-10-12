# 1. 组合和切片操作概述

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

