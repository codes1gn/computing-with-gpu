# Chapter 09: CuTe 基础：Coord 和 Shape

> **学习目标**：
> 1. 理解 CuTe 的设计理念和核心抽象
> 2. 掌握 Coord（坐标）的概念和使用
> 3. 掌握 Shape（形状）的概念和使用
> 4. 应用 Coord 和 Shape 描述多维数据结构
> 5. 理解 CuTe 与传统 CUDA 的区别

---

## 章节概述

本章是 CuTe 编程模型的入门章节，介绍 CuTe 的两个最基础的概念：Coord（坐标）和 Shape（形状）。CuTe 是 NVIDIA 开发的现代 C++ 库，为 GPU 编程提供了更高层次的抽象，特别是在处理多维数据和复杂内存布局时。

Coord 是 CuTe 中表示坐标的抽象，可以是一维、二维、三维或更高维度。Shape 表示数据的形状，定义了每个维度的大小。CuTe 使用编译期计算和类型系统来确保坐标和形状的正确性，避免运行时错误。

本章将详细讲解 Coord 和 Shape 的定义、操作、以及如何使用它们描述多维数据结构。我们将通过实际代码示例展示 CuTe 相比传统 CUDA 的优势，为后续学习 CuTe 的其他概念打下坚实基础。

---


# 1. CuTe 概述

## 1.1 CuTe 的设计理念

CuTe（CUDA Templates）是 NVIDIA 开发的一个现代 C++ 模板库，专门为 GPU 编程提供高层次的抽象。它是 CUTLASS（CUDA Templates for Linear Algebra Subroutines）库的核心组件，旨在简化复杂的 GPU 内存布局和数据访问模式的表达。

### 类型安全（Type Safety）

传统 CUDA 编程中，多维数组的索引计算通常使用整数运算，容易出现越界访问、维度混淆等错误。例如：

```cuda
// 传统 CUDA 代码 - 容易出错
int idx = blockIdx.x * blockDim.x + threadIdx.x;
int row = idx / width;  // 可能出错：维度混淆
int col = idx % width;
```

CuTe 通过强类型系统在编译期捕获这类错误。每个坐标和形状都有明确的类型，编译器可以验证操作的正确性：

```cpp
// CuTe 代码 - 类型安全
auto coord = make_coord(threadIdx.x, threadIdx.y);
auto shape = make_shape(_32{}, _16{});  // 编译期常量
// 如果 coord 和 shape 不匹配，编译器会报错
```

### 编译期计算（Compile-Time Computation）

CuTe 大量使用 C++ 模板元编程和 `constexpr`，将许多计算移到编译期完成。这带来两个重要优势：

1. **零运行时开销**：许多布局计算在编译期完成，生成的代码与手写的优化代码一样高效
2. **更好的优化机会**：编译器可以利用编译期已知的信息进行更激进的优化

例如，对于一个编译期已知大小的矩阵：

```cpp
// 形状在编译期已知
auto shape = make_shape(_16{}, _32{});
// size() 在编译期计算，返回 512
constexpr int total_size = size(shape);  // 编译期常量
```

### 可组合性（Composability）

CuTe 的设计遵循函数式编程的组合原则。基本的抽象（Coord、Shape、Stride、Layout）可以自由组合，构建复杂的数据结构和访问模式。

```cpp
// 基本形状可以组合成层次化形状
auto shape_2d = make_shape(_4{}, _8{});           // 4x8 矩阵
auto shape_3d = make_shape(_2{}, shape_2d);       // 2x(4x8) 张量
auto shape_4d = make_shape(shape_2d, shape_2d);   // (4x8)x(4x8) 张量
```

这种组合性使得 CuTe 可以优雅地表达复杂的内存布局，如分块矩阵、层次化 Tiling 等。

## 1.2 CuTe 的核心抽象

CuTe 建立在五个核心抽象之上，它们形成了一个完整的类型系统：

### Coord（坐标）

Coord 表示多维空间中的一个点。它可以是：
- 一维坐标：`_3{}` 或 `make_coord(3)`
- 多维坐标：`make_coord(2, 3)` 表示 (2, 3)
- 层次化坐标：`make_coord(make_coord(1, 2), 3)` 表示 ((1, 2), 3)

Coord 的关键特性：
- **类型区分**：编译期常量（如 `_3{}`）和运行时变量（如 `int`）有不同的类型
- **维度信息**：Coord 的类型包含了维度信息，编译器可以验证操作的正确性
- **嵌套结构**：支持任意层次的嵌套，用于表达复杂的索引模式

### Shape（形状）

Shape 描述多维数据的大小。它定义了每个维度的范围：
- 一维形状：`_32{}` 表示大小为 32
- 多维形状：`make_shape(_16{}, _32{})` 表示 16x32
- 层次化形状：`make_shape(make_shape(_4{}, _4{}), _8{})` 表示 (4x4)x8

Shape 的关键特性：
- **静态 vs 动态**：可以是编译期常量或运行时变量
- **总大小计算**：`size(shape)` 返回所有元素的总数
- **秩（Rank）**：`rank(shape)` 返回维度数量

### Stride（步长）

Stride 描述在内存中移动到下一个元素需要跨越的距离。它与 Shape 配合使用，定义了数据在内存中的布局：
- 行主序（Row-major）：`make_stride(_1{}, _32{})` - 列方向步长为1，行方向步长为32
- 列主序（Column-major）：`make_stride(_16{}, _1{})` - 行方向步长为1，列方向步长为16

### Layout（布局）

Layout 是 Shape 和 Stride 的组合，定义了从逻辑坐标到物理内存地址的映射：

```cpp
// 创建一个 16x32 的行主序布局
auto layout = make_layout(
    make_shape (_16{}, _32{}),   // 形状：16行32列
    make_stride(_32{}, _1{})     // 步长：行主序
);

// 使用布局计算内存偏移
auto coord = make_coord(3, 5);
int offset = layout(coord);  // 返回 3*32 + 5 = 101
```

Layout 是 CuTe 最核心的抽象，它封装了所有的内存布局逻辑。

### Tensor（张量）

Tensor 是数据指针和 Layout 的组合，提供了类型安全的多维数组访问：

```cpp
// 创建一个张量
float* data = ...;
auto tensor = make_tensor(data, layout);

// 使用多维坐标访问元素
tensor(make_coord(3, 5)) = 1.0f;  // 等价于 data[layout(make_coord(3, 5))]
```

### 抽象之间的关系

这五个抽象形成了一个层次化的体系：

```
Coord + Shape → 定义逻辑空间
Shape + Stride → Layout（定义内存映射）
Layout + Pointer → Tensor（可访问的数据）
```

## 1.3 CuTe 与传统 CUDA 的对比

让我们通过一个具体例子来对比 CuTe 和传统 CUDA 的区别。

### 场景：访问一个分块矩阵

假设我们有一个 64x64 的矩阵，被分成 4x4 的块，每个块是 16x16。我们需要访问第 (2, 3) 块中的第 (5, 7) 个元素。

**传统 CUDA 代码：**

```cuda
// 手动计算索引 - 容易出错
const int BLOCK_SIZE = 16;
const int MATRIX_SIZE = 64;

int block_row = 2;
int block_col = 3;
int elem_row = 5;
int elem_col = 7;

// 计算全局索引
int global_row = block_row * BLOCK_SIZE + elem_row;
int global_col = block_col * BLOCK_SIZE + elem_col;
int idx = global_row * MATRIX_SIZE + global_col;

float value = matrix[idx];
```

这段代码的问题：
- 索引计算容易出错（维度混淆、越界等）
- 没有类型检查，编译器无法帮助发现错误
- 布局信息（行主序）隐含在代码中，难以修改
- 如果要改成列主序或其他布局，需要重写所有索引计算

**CuTe 代码：**

```cpp
// 定义层次化形状：4x4 个块，每个块 16x16
auto shape = make_shape(
    make_shape(_4{}, _4{}),      // 块的形状：4x4
    make_shape(_16{}, _16{})     // 每个块内的形状：16x16
);

// 定义对应的步长（行主序）
auto stride = make_stride(
    make_stride(_1024{}, _16{}), // 块间步长
    make_stride(_64{}, _1{})     // 块内步长
);

// 创建布局和张量
auto layout = make_layout(shape, stride);
auto tensor = make_tensor(matrix, layout);

// 使用层次化坐标访问
auto coord = make_coord(
    make_coord(2, 3),  // 第 (2, 3) 块
    make_coord(5, 7)   // 块内第 (5, 7) 元素
);
float value = tensor(coord);
```

CuTe 代码的优势：
- **类型安全**：坐标和形状的类型必须匹配，编译器会检查
- **自文档化**：代码清晰地表达了数据的层次结构
- **易于修改**：改变布局只需修改 stride，访问代码不变
- **零开销**：编译期计算，生成的机器码与手写代码一样高效

### 性能对比

重要的是，CuTe 的抽象是**零开销**的。编译器会将 CuTe 代码优化成与手写代码完全相同的机器指令。例如，上面的 `tensor(coord)` 会被优化成：

```assembly
; 编译后的汇编代码（简化）
mov r1, 2          ; block_row
shl r1, 10         ; * 1024
mov r2, 3          ; block_col
shl r2, 4          ; * 16
add r1, r2         ; block offset
mov r3, 5          ; elem_row
shl r3, 6          ; * 64
add r1, r3
mov r4, 7          ; elem_col
add r1, r4         ; final offset
ld.global r0, [matrix + r1*4]
```

这与手写的索引计算生成的代码完全相同。

## 1.4 CuTe 的应用场景

CuTe 在以下场景中特别有用：

### CUTLASS 库

CUTLASS 是 NVIDIA 的高性能线性代数库，完全基于 CuTe 构建。CuTe 使得 CUTLASS 能够：
- 支持各种矩阵布局（行主序、列主序、分块、交错等）
- 实现复杂的 Tiling 策略
- 生成高度优化的 GEMM kernel

### TMA（Tensor Memory Accelerator）编程

Hopper 架构引入的 TMA 硬件需要精确描述内存布局。CuTe 提供了自然的方式来描述 TMA 所需的张量映射：

```cpp
// 使用 CuTe 描述 TMA 张量
auto tma_layout = make_layout(
    make_shape (_128{}, _128{}),
    make_stride(_128{}, _1{})
);
// TMA 可以直接使用这个布局
```

### 复杂内存布局

对于需要特殊内存布局的应用（如图像处理、科学计算），CuTe 提供了灵活的表达能力：

```cpp
// Swizzled 布局（用于避免 bank conflict）
auto swizzled_layout = composition(
    base_layout,
    swizzle_function
);

// Z-order curve（用于空间局部性）
auto zorder_layout = make_layout(
    shape,
    zorder_stride
);
```

### 代码生成和元编程

CuTe 的编译期计算能力使其非常适合代码生成：

```cpp
// 根据模板参数生成不同的布局
template <int BlockM, int BlockN>
auto make_block_layout() {
    return make_layout(
        make_shape (Int<BlockM>{}, Int<BlockN>{}),
        make_stride(Int<BlockN>{}, _1{})
    );
}

// 编译期实例化不同的版本
auto layout_16x16 = make_block_layout<16, 16>();
auto layout_32x32 = make_block_layout<32, 32>();
```

## 小结

CuTe 是一个强大的 GPU 编程抽象层，它通过类型安全、编译期计算和可组合性，使得复杂的内存布局和数据访问模式变得简单而高效。本章接下来将深入讲解 CuTe 的两个最基础的概念：Coord 和 Shape，它们是理解整个 CuTe 体系的基石。

在下一节中，我们将详细探讨 Coord（坐标）的各个方面，包括它的定义、创建方法、操作以及类型系统。

# 2. Coord（坐标）深入解析

## 2.1 Coord 的定义

在 CuTe 中，Coord（坐标）是表示多维空间中位置的基本抽象。与传统编程中使用整数或整数数组表示坐标不同，CuTe 的 Coord 是一个**类型化的、可嵌套的、编译期可计算的**数据结构。

### 一维坐标

最简单的 Coord 是一维坐标，表示一个单一的索引值：

```cpp
// 运行时变量
int coord_runtime = 5;

// 编译期常量
auto coord_static = _5{};  // 类型为 Int<5>

// 使用 make_coord 创建
auto coord1 = make_coord(5);      // 运行时
auto coord2 = make_coord(_5{});   // 编译期
```

关键区别：
- `int` 类型的坐标是运行时变量，值在运行时确定
- `_5{}` 类型的坐标是编译期常量，值在编译期已知
- 编译期常量允许编译器进行更多优化

### 二维坐标

二维坐标表示平面上的一个点：

```cpp
// 创建二维坐标 (3, 5)
auto coord = make_coord(3, 5);

// 混合编译期和运行时
auto coord_mixed = make_coord(_3{}, 5);  // 第一维编译期，第二维运行时

// 访问各个维度
int x = get<0>(coord);  // 返回 3
int y = get<1>(coord);  // 返回 5
```

### 多维坐标

CuTe 支持任意维度的坐标：

```cpp
// 三维坐标 (2, 3, 4)
auto coord_3d = make_coord(2, 3, 4);

// 四维坐标
auto coord_4d = make_coord(_1{}, _2{}, _3{}, _4{});

// 获取坐标的秩（维度数）
constexpr int rank = rank_v<decltype(coord_4d)>;  // 返回 4
```

### Coord 的内部表示

在 CuTe 的实现中，Coord 实际上是一个 `cute::tuple`，这是一个编译期优化的元组类型：

```cpp
// Coord 的简化定义
template <class... Ts>
using Coord = cute::tuple<Ts...>;

// 例如
make_coord(3, 5)  // 类型为 cute::tuple<int, int>
make_coord(_3{}, _5{})  // 类型为 cute::tuple<Int<3>, Int<5>>
```

这种设计使得 Coord 可以：
- 存储不同类型的元素（编译期常量和运行时变量混合）
- 在编译期进行类型检查
- 支持嵌套结构

## 2.2 Coord 的创建

CuTe 提供了多种创建 Coord 的方法，每种方法适用于不同的场景。

### 使用 `make_coord()`

这是最常用的方法，可以创建任意维度的坐标：

```cpp
// 一维
auto c1 = make_coord(5);

// 二维
auto c2 = make_coord(3, 7);

// 三维
auto c3 = make_coord(1, 2, 3);

// 混合类型
auto c4 = make_coord(_2{}, 5, _3{});
```

### 使用编译期常量 `_N{}`

CuTe 预定义了编译期整数常量 `_0{}`, `_1{}`, `_2{}`, ... `_1024{}`：

```cpp
// 单个编译期常量
auto c1 = _5{};  // 类型为 Int<5>

// 组合成多维坐标
auto c2 = make_coord(_3{}, _7{});

// 为什么使用编译期常量？
// 1. 编译器可以优化掉计算
// 2. 可以用于模板参数
// 3. 可以在 constexpr 上下文中使用
```

编译期常量的优势示例：

```cpp
// 编译期常量版本
auto coord = make_coord(_16{}, _32{});
auto shape = make_shape(_64{}, _64{});
// 编译器可以在编译期验证 coord < shape

// 运行时版本
auto coord_rt = make_coord(16, 32);
auto shape_rt = make_shape(64, 64);
// 需要运行时检查
```

### 使用 `make_coord` 的变体

CuTe 还提供了一些便利函数：

```cpp
// 创建全零坐标
auto zero_coord = repeat<3>(Int<0>{});  // (0, 0, 0)

// 从现有坐标创建
auto coord1 = make_coord(1, 2);
auto coord2 = append(coord1, 3);  // (1, 2, 3)

// 替换某个维度
auto coord3 = replace<1>(coord1, 5);  // (1, 5)
```

### 从线程索引创建坐标

在 CUDA kernel 中，常见的模式是从线程索引创建坐标：

```cpp
__global__ void kernel() {
    // 一维线程索引
    auto coord_1d = make_coord(
        blockIdx.x * blockDim.x + threadIdx.x
    );
    
    // 二维线程索引
    auto coord_2d = make_coord(
        blockIdx.x * blockDim.x + threadIdx.x,
        blockIdx.y * blockDim.y + threadIdx.y
    );
    
    // 使用编译期常量（如果 blockDim 已知）
    auto coord_static = make_coord(
        blockIdx.x * _32{} + threadIdx.x,
        blockIdx.y * _16{} + threadIdx.y
    );
}
```

## 2.3 Coord 的操作

CuTe 为 Coord 提供了丰富的操作，这些操作都是类型安全的。

### 算术运算

Coord 支持逐元素的算术运算：

```cpp
auto c1 = make_coord(1, 2, 3);
auto c2 = make_coord(4, 5, 6);

// 加法
auto c_add = c1 + c2;  // (5, 7, 9)

// 减法
auto c_sub = c2 - c1;  // (3, 3, 3)

// 乘法（逐元素）
auto c_mul = c1 * c2;  // (4, 10, 18)

// 标量乘法
auto c_scale = c1 * 2;  // (2, 4, 6)
```

重要特性：
- 运算是**逐元素**的（element-wise）
- 两个 Coord 的秩（维度）必须相同
- 编译期常量参与运算时，结果也是编译期常量

```cpp
// 编译期计算
auto c1 = make_coord(_2{}, _3{});
auto c2 = make_coord(_4{}, _5{});
auto c_sum = c1 + c2;  // 类型为 Coord<Int<6>, Int<8>>
// 加法在编译期完成！
```

### 比较运算

Coord 支持逐元素的比较：

```cpp
auto c1 = make_coord(1, 2, 3);
auto c2 = make_coord(4, 5, 6);

// 逐元素小于
auto cmp_lt = c1 < c2;  // (true, true, true)

// 逐元素小于等于
auto cmp_le = c1 <= c2;  // (true, true, true)

// 逐元素等于
auto cmp_eq = c1 == c1;  // (true, true, true)
```

比较结果也是一个 Coord，每个元素是 `bool` 类型。

### 访问和修改

访问 Coord 的各个维度：

```cpp
auto coord = make_coord(1, 2, 3);

// 使用 get<N>() 访问第 N 维
int x = get<0>(coord);  // 1
int y = get<1>(coord);  // 2
int z = get<2>(coord);  // 3

// 修改某个维度（返回新的 Coord）
auto new_coord = replace<1>(coord, 5);  // (1, 5, 3)

// 获取前 N 维
auto prefix = take<2>(coord);  // (1, 2)

// 获取后 N 维
auto suffix = drop<1>(coord);  // (2, 3)
```

### 变换操作

CuTe 提供了多种变换操作：

```cpp
auto coord = make_coord(1, 2, 3);

// 追加元素
auto appended = append(coord, 4);  // (1, 2, 3, 4)

// 前置元素
auto prepended = prepend(0, coord);  // (0, 1, 2, 3)

// 连接两个 Coord
auto c1 = make_coord(1, 2);
auto c2 = make_coord(3, 4);
auto concatenated = cat(c1, c2);  // (1, 2, 3, 4)

// 展平嵌套 Coord
auto nested = make_coord(make_coord(1, 2), 3);
auto flattened = flatten(nested);  // (1, 2, 3)
```

## 2.4 Coord 的类型

CuTe 的类型系统区分编译期常量和运行时变量，这是其强大功能的基础。

### 编译期常量 vs 运行时变量

```cpp
// 编译期常量
auto coord_static = make_coord(_3{}, _5{});
// 类型：Coord<Int<3>, Int<5>>

// 运行时变量
int x = 3, y = 5;
auto coord_dynamic = make_coord(x, y);
// 类型：Coord<int, int>

// 混合
auto coord_mixed = make_coord(_3{}, y);
// 类型：Coord<Int<3>, int>
```

### 类型的影响

编译期常量和运行时变量的区别不仅仅是语法上的，它们对性能和功能都有重要影响：

**1. 编译期优化**

```cpp
// 编译期版本
auto coord = make_coord(_16{}, _32{});
auto offset = get<0>(coord) * _64{} + get<1>(coord);
// 编译器计算：16 * 64 + 32 = 1056
// 生成的代码：mov r0, 1056

// 运行时版本
auto coord = make_coord(16, 32);
auto offset = get<0>(coord) * 64 + get<1>(coord);
// 生成的代码：
// mov r0, 16
// mul r0, 64
// add r0, 32
```

**2. 模板参数**

编译期常量可以用作模板参数：

```cpp
template <int N>
void process() { ... }

auto coord = make_coord(_16{}, _32{});
process<get<0>(coord)>();  // OK：_16{} 是编译期常量

int x = 16;
auto coord2 = make_coord(x, 32);
// process<get<0>(coord2)>();  // 错误：x 是运行时变量
```

**3. constexpr 上下文**

编译期常量可以在 constexpr 上下文中使用：

```cpp
constexpr auto coord = make_coord(_3{}, _5{});
constexpr int x = get<0>(coord);  // OK

int y = 3;
auto coord2 = make_coord(y, 5);
// constexpr int z = get<0>(coord2);  // 错误：不是 constexpr
```

### 类型推导

CuTe 使用 C++ 的类型推导来自动确定 Coord 的类型：

```cpp
// 自动推导为编译期常量
auto c1 = make_coord(_3{}, _5{});

// 自动推导为运行时变量
int x = 3;
auto c2 = make_coord(x, 5);

// 使用 decltype 获取类型
using CoordType = decltype(c1);
```

## 2.5 Coord 的嵌套

CuTe 的一个强大特性是支持嵌套 Coord，这使得它可以表达层次化的索引结构。

### 基本嵌套

```cpp
// 创建嵌套 Coord
auto inner = make_coord(1, 2);
auto outer = make_coord(inner, 3);
// outer 的结构：((1, 2), 3)

// 访问嵌套元素
auto first = get<0>(outer);   // (1, 2)
auto second = get<1>(outer);  // 3
auto nested = get<0>(get<0>(outer));  // 1
```

### 层次化索引

嵌套 Coord 非常适合表达层次化的数据结构，如分块矩阵：

```cpp
// 一个 64x64 矩阵，分成 4x4 个 16x16 的块
// 访问第 (2, 3) 块中的第 (5, 7) 元素

// 块索引
auto block_coord = make_coord(2, 3);

// 块内索引
auto elem_coord = make_coord(5, 7);

// 层次化坐标
auto hierarchical_coord = make_coord(block_coord, elem_coord);
// 结构：((2, 3), (5, 7))
```

### 嵌套的深度

CuTe 支持任意深度的嵌套：

```cpp
// 三层嵌套
auto c1 = make_coord(1, 2);
auto c2 = make_coord(c1, 3);
auto c3 = make_coord(c2, 4);
// 结构：(((1, 2), 3), 4)

// 获取嵌套深度
constexpr int depth = depth_v<decltype(c3)>;  // 返回 3
```

### 展平嵌套 Coord

有时需要将嵌套 Coord 展平成一维：

```cpp
auto nested = make_coord(make_coord(1, 2), make_coord(3, 4));
// 结构：((1, 2), (3, 4))

auto flattened = flatten(nested);
// 结果：(1, 2, 3, 4)

// 计算展平后的大小
constexpr int size = size(flattened);  // 返回 4
```

### 实际应用：分块矩阵访问

让我们看一个完整的例子，展示如何使用嵌套 Coord 访问分块矩阵：

```cpp
// 矩阵参数
constexpr int MATRIX_SIZE = 64;
constexpr int BLOCK_SIZE = 16;
constexpr int NUM_BLOCKS = MATRIX_SIZE / BLOCK_SIZE;  // 4

// 定义层次化坐标
// 第一层：块索引 (block_row, block_col)
// 第二层：块内索引 (elem_row, elem_col)

__global__ void access_blocked_matrix(float* matrix) {
    // 计算块索引
    int block_row = blockIdx.y;
    int block_col = blockIdx.x;
    auto block_coord = make_coord(block_row, block_col);
    
    // 计算块内索引
    int elem_row = threadIdx.y;
    int elem_col = threadIdx.x;
    auto elem_coord = make_coord(elem_row, elem_col);
    
    // 组合成层次化坐标
    auto coord = make_coord(block_coord, elem_coord);
    // coord 的结构：((block_row, block_col), (elem_row, elem_col))
    
    // 使用这个坐标访问数据（需要配合 Layout，将在后续章节讲解）
    // ...
}
```

### 嵌套 Coord 的类型

嵌套 Coord 的类型也是嵌套的：

```cpp
auto c1 = make_coord(_1{}, _2{});
auto c2 = make_coord(c1, _3{});

// c2 的类型：
// Coord<Coord<Int<1>, Int<2>>, Int<3>>

// 类型信息在编译期完全已知
static_assert(rank_v<decltype(c2)> == 2);
static_assert(rank_v<decltype(get<0>(c2))> == 2);
```

## 小结

Coord 是 CuTe 的基础抽象之一，它提供了：

1. **类型安全**：编译期和运行时坐标有不同的类型
2. **灵活性**：支持任意维度和嵌套结构
3. **高效性**：编译期常量允许零开销抽象
4. **表达力**：可以自然地表达复杂的索引模式

在下一节中，我们将学习 Shape（形状），它与 Coord 配合使用，定义了多维数据的边界和大小。

# 3. Shape（形状）深入解析

## 3.1 Shape 的定义

在 CuTe 中，Shape（形状）描述了多维数据结构的大小和维度。Shape 定义了每个维度的范围，从而确定了有效坐标的边界。

### 概念理解

Shape 可以理解为多维空间的"边界框"：
- 一维 Shape：定义一个线段的长度
- 二维 Shape：定义一个矩形的宽度和高度
- 三维 Shape：定义一个长方体的三个维度
- 更高维度：类似推广

与 Coord 的关系：
- **Coord** 表示空间中的一个点
- **Shape** 表示空间的大小
- 有效的 Coord 必须在 Shape 定义的范围内

### 一维形状

最简单的 Shape 是一维形状，表示一个维度的大小：

```cpp
// 编译期常量形状
auto shape1 = _32{};  // 大小为 32

// 运行时变量形状
int n = 32;
auto shape2 = n;

// 使用 make_shape 创建
auto shape3 = make_shape(_32{});
auto shape4 = make_shape(n);
```

### 二维形状

二维形状描述矩阵或二维数组的大小：

```cpp
// 创建 16x32 的形状
auto shape = make_shape(_16{}, _32{});

// 混合编译期和运行时
int m = 16;
auto shape_mixed = make_shape(m, _32{});

// 访问各个维度
auto dim0 = get<0>(shape);  // 16
auto dim1 = get<1>(shape);  // 32
```

### 多维形状

CuTe 支持任意维度的形状：

```cpp
// 三维形状：2x3x4
auto shape_3d = make_shape(_2{}, _3{}, _4{});

// 四维形状
auto shape_4d = make_shape(_2{}, _3{}, _4{}, _5{});

// 获取形状的秩（维度数）
constexpr int rank = rank_v<decltype(shape_4d)>;  // 返回 4

// 计算总元素数
constexpr int total = size(shape_4d);  // 返回 2*3*4*5 = 120
```

### Shape 的内部表示

与 Coord 类似，Shape 也是基于 `cute::tuple` 实现的：

```cpp
// Shape 的简化定义
template <class... Ts>
using Shape = cute::tuple<Ts...>;

// 例如
make_shape(_16{}, _32{})  // 类型为 cute::tuple<Int<16>, Int<32>>
```

这使得 Shape 可以：
- 存储编译期常量和运行时变量
- 在编译期进行类型检查和计算
- 支持嵌套结构

## 3.2 Shape 的创建

CuTe 提供了多种创建 Shape 的方法。

### 使用 `make_shape()`

这是最常用的方法：

```cpp
// 一维
auto s1 = make_shape(_32{});

// 二维
auto s2 = make_shape(_16{}, _32{});

// 三维
auto s3 = make_shape(_8{}, _16{}, _32{});

// 混合类型
auto s4 = make_shape(_16{}, 32, _64{});
```

### 直接使用整数常量

对于简单的情况，可以直接使用整数常量：

```cpp
// 编译期常量
auto shape1 = _32{};  // 一维形状，大小为 32

// 运行时变量
int n = 32;
auto shape2 = n;  // 一维形状，大小为 n
```

### 使用 `Shape<...>` 模板

对于完全静态的形状，可以使用模板形式：

```cpp
// 使用 Shape 模板（需要包含相应头文件）
using MyShape = Shape<_16, _32>;
MyShape shape;

// 等价于
auto shape = make_shape(_16{}, _32{});
```

### 从其他 Shape 派生

```cpp
// 复制形状
auto shape1 = make_shape(_16{}, _32{});
auto shape2 = shape1;

// 修改某个维度
auto shape3 = replace<1>(shape1, _64{});  // (16, 64)

// 追加维度
auto shape4 = append(shape1, _8{});  // (16, 32, 8)

// 连接两个形状
auto s1 = make_shape(_16{}, _32{});
auto s2 = make_shape(_8{}, _4{});
auto s_cat = cat(s1, s2);  // (16, 32, 8, 4)
```

### 常见形状模式

```cpp
// 正方形矩阵
auto square = make_shape(_32{}, _32{});

// 长方形矩阵
auto rect = make_shape(_16{}, _32{});

// 立方体
auto cube = make_shape(_8{}, _8{}, _8{});

// 批处理矩阵（batch, rows, cols）
auto batched = make_shape(_4{}, _16{}, _32{});
```

## 3.3 Shape 的操作

CuTe 为 Shape 提供了丰富的操作函数。

### `size()` - 计算总元素数

`size()` 函数返回 Shape 中所有元素的总数：

```cpp
// 一维
auto s1 = make_shape(_32{});
constexpr int size1 = size(s1);  // 32

// 二维
auto s2 = make_shape(_16{}, _32{});
constexpr int size2 = size(s2);  // 16 * 32 = 512

// 三维
auto s3 = make_shape(_2{}, _3{}, _4{});
constexpr int size3 = size(s3);  // 2 * 3 * 4 = 24

// 嵌套形状
auto s4 = make_shape(make_shape(_2{}, _3{}), _4{});
constexpr int size4 = size(s4);  // (2 * 3) * 4 = 24
```

重要特性：
- 对于编译期常量 Shape，`size()` 在编译期计算
- 对于运行时 Shape，`size()` 在运行时计算
- `size()` 递归计算嵌套 Shape 的总大小

### `rank()` - 获取维度数

`rank()` 返回 Shape 的维度数（秩）：

```cpp
// 一维
auto s1 = make_shape(_32{});
constexpr int rank1 = rank(s1);  // 1

// 二维
auto s2 = make_shape(_16{}, _32{});
constexpr int rank2 = rank(s2);  // 2

// 三维
auto s3 = make_shape(_2{}, _3{}, _4{});
constexpr int rank3 = rank(s3);  // 3

// 嵌套形状
auto s4 = make_shape(make_shape(_2{}, _3{}), _4{});
constexpr int rank4 = rank(s4);  // 2（外层有两个元素）
```

注意：对于嵌套 Shape，`rank()` 返回的是外层的维度数，而不是展平后的维度数。

### `get<N>()` - 访问特定维度

使用 `get<N>()` 访问 Shape 的第 N 个维度：

```cpp
auto shape = make_shape(_16{}, _32{}, _64{});

// 访问各个维度
auto dim0 = get<0>(shape);  // 16
auto dim1 = get<1>(shape);  // 32
auto dim2 = get<2>(shape);  // 64

// 编译期常量
static_assert(get<0>(shape) == 16);
static_assert(get<1>(shape) == 32);
```

### `shape<N>()` - 获取第 N 维的形状

对于嵌套 Shape，`shape<N>()` 返回第 N 维的完整形状：

```cpp
auto s = make_shape(make_shape(_2{}, _3{}), make_shape(_4{}, _5{}));

// 获取第 0 维的形状
auto s0 = shape<0>(s);  // (_2, _3)

// 获取第 1 维的形状
auto s1 = shape<1>(s);  // (_4, _5)
```

### `cosize()` - 计算互补大小

`cosize()` 计算除了指定维度外其他维度的乘积：

```cpp
auto shape = make_shape(_2{}, _3{}, _4{});

// cosize<0> = 3 * 4 = 12（除了第 0 维）
constexpr int cosize0 = cosize<0>(shape);

// cosize<1> = 2 * 4 = 8（除了第 1 维）
constexpr int cosize1 = cosize<1>(shape);

// cosize<2> = 2 * 3 = 6（除了第 2 维）
constexpr int cosize2 = cosize<2>(shape);
```

这在计算步长（Stride）时非常有用。

### 形状比较

Shape 支持比较操作：

```cpp
auto s1 = make_shape(_16{}, _32{});
auto s2 = make_shape(_16{}, _32{});
auto s3 = make_shape(_32{}, _16{});

// 相等比较
bool eq1 = (s1 == s2);  // true
bool eq2 = (s1 == s3);  // false

// 逐元素比较
auto cmp = s1 < s3;  // (true, false)
```

## 3.4 Shape 的类型

与 Coord 类似，Shape 也区分静态（编译期）和动态（运行时）类型。

### 静态 Shape vs 动态 Shape

```cpp
// 静态 Shape（编译期常量）
auto static_shape = make_shape(_16{}, _32{});
// 类型：Shape<Int<16>, Int<32>>
// 所有信息在编译期已知

// 动态 Shape（运行时变量）
int m = 16, n = 32;
auto dynamic_shape = make_shape(m, n);
// 类型：Shape<int, int>
// 大小在运行时确定

// 混合 Shape
auto mixed_shape = make_shape(_16{}, n);
// 类型：Shape<Int<16>, int>
// 第一维编译期已知，第二维运行时确定
```

### 静态 Shape 的优势

**1. 编译期计算**

```cpp
// 静态 Shape
auto shape = make_shape(_16{}, _32{});
constexpr int total = size(shape);  // 编译期计算：512
// 生成的代码：mov r0, 512

// 动态 Shape
int m = 16, n = 32;
auto shape_dyn = make_shape(m, n);
int total_dyn = size(shape_dyn);  // 运行时计算
// 生成的代码：
// mov r0, m
// mul r0, n
```

**2. 更好的优化**

编译器可以利用静态 Shape 的信息进行循环展开、向量化等优化：

```cpp
// 静态 Shape - 编译器可以完全展开循环
auto shape = make_shape(_4{}, _8{});
for (int i = 0; i < size(shape); ++i) {
    // 编译器知道循环次数是 32，可以展开
}

// 动态 Shape - 编译器无法展开
auto shape_dyn = make_shape(m, n);
for (int i = 0; i < size(shape_dyn); ++i) {
    // 编译器不知道循环次数，无法展开
}
```

**3. 类型安全**

静态 Shape 可以在编译期检查兼容性：

```cpp
template <class Shape>
void process(Shape shape) {
    static_assert(size(shape) == 512, "Shape must have 512 elements");
}

auto s1 = make_shape(_16{}, _32{});
process(s1);  // OK

auto s2 = make_shape(_8{}, _8{});
// process(s2);  // 编译错误：static_assert 失败
```

### 何时使用静态 vs 动态 Shape

**使用静态 Shape 的场景：**
- 形状在编译期已知（如固定大小的矩阵块）
- 需要最大性能（编译期优化）
- 需要类型安全（编译期检查）
- 用于模板参数

**使用动态 Shape 的场景：**
- 形状在运行时确定（如用户输入）
- 需要灵活性（不同的运行可以有不同的形状）
- 形状来自外部数据（如文件、网络）

**使用混合 Shape 的场景：**
- 部分维度固定，部分维度可变
- 例如：批处理大小可变，但每个样本的形状固定

```cpp
// 批处理：batch_size 可变，但每个图像是 224x224
int batch_size = get_batch_size();
auto shape = make_shape(batch_size, _224{}, _224{}, _3{});
```

## 3.5 Shape 的嵌套

与 Coord 类似，Shape 也支持嵌套，这是 CuTe 表达复杂数据结构的关键特性。

### 基本嵌套

```cpp
// 创建嵌套 Shape
auto inner = make_shape(_2{}, _3{});
auto outer = make_shape(inner, _4{});
// outer 的结构：((_2, _3), _4)

// 访问嵌套元素
auto first = get<0>(outer);   // (_2, _3)
auto second = get<1>(outer);  // _4
```

### 层次化形状的语义

嵌套 Shape 表达了数据的层次结构。例如：

```cpp
// 一个 64x64 矩阵，分成 4x4 个 16x16 的块
auto block_shape = make_shape(_16{}, _16{});  // 每个块的形状
auto grid_shape = make_shape(_4{}, _4{});     // 块的网格
auto matrix_shape = make_shape(grid_shape, block_shape);
// 结构：((_4, _4), (_16, _16))
```

这个嵌套 Shape 表示：
- 外层：4x4 的块网格
- 内层：每个块是 16x16
- 总大小：(4*4) * (16*16) = 16 * 256 = 4096 = 64*64

### 计算嵌套 Shape 的大小

```cpp
auto shape = make_shape(make_shape(_2{}, _3{}), make_shape(_4{}, _5{}));

// 总大小
constexpr int total = size(shape);  // (2*3) * (4*5) = 6 * 20 = 120

// 各部分的大小
constexpr int size0 = size(get<0>(shape));  // 2 * 3 = 6
constexpr int size1 = size(get<1>(shape));  // 4 * 5 = 20
```

### 展平嵌套 Shape

有时需要将嵌套 Shape 展平：

```cpp
auto nested = make_shape(make_shape(_2{}, _3{}), make_shape(_4{}, _5{}));
// 结构：((_2, _3), (_4, _5))

auto flattened = flatten(nested);
// 结果：(_2, _3, _4, _5)

// 展平后的秩
constexpr int rank_flat = rank(flattened);  // 4

// 展平前后的总大小相同
static_assert(size(nested) == size(flattened));
```

### 实际应用：分块矩阵

让我们看一个完整的例子，使用嵌套 Shape 描述分块矩阵：

```cpp
// 场景：一个 128x128 的矩阵，分成 8x8 个 16x16 的块

// 方法 1：使用嵌套 Shape
auto tile_shape = make_shape(_16{}, _16{});   // 每个块：16x16
auto grid_shape = make_shape(_8{}, _8{});     // 块网格：8x8
auto matrix_shape = make_shape(grid_shape, tile_shape);
// 结构：((_8, _8), (_16, _16))

// 方法 2：使用展平 Shape
auto flat_shape = make_shape(_128{}, _128{});
// 结构：(_128, _128)

// 两种方法的总大小相同
static_assert(size(matrix_shape) == size(flat_shape));  // 都是 16384

// 但嵌套 Shape 保留了层次信息，更适合分块算法
```

### 多层嵌套

CuTe 支持任意深度的嵌套：

```cpp
// 三层嵌套：块 -> 子块 -> 元素
auto elem_shape = make_shape(_4{}, _4{});
auto subtile_shape = make_shape(_2{}, _2{});
auto tile_shape = make_shape(_2{}, _2{});

auto shape = make_shape(
    make_shape(tile_shape, subtile_shape),
    elem_shape
);
// 结构：(((_2, _2), (_2, _2)), (_4, _4))

// 总大小
constexpr int total = size(shape);  // (2*2) * (2*2) * (4*4) = 4 * 4 * 16 = 256
```

### 嵌套 Shape 与 Coord 的配合

嵌套 Shape 需要与相同结构的嵌套 Coord 配合使用：

```cpp
// 嵌套 Shape
auto shape = make_shape(make_shape(_4{}, _4{}), make_shape(_16{}, _16{}));

// 匹配的嵌套 Coord
auto coord = make_coord(make_coord(2, 3), make_coord(5, 7));

// 检查 Coord 是否在 Shape 内
// 外层：(2, 3) < (4, 4) ✓
// 内层：(5, 7) < (16, 16) ✓
```

## 小结

Shape 是 CuTe 的核心抽象之一，它提供了：

1. **明确的边界定义**：清晰地描述多维数据的大小
2. **编译期计算**：静态 Shape 允许编译期优化
3. **层次化表达**：嵌套 Shape 可以表达复杂的数据结构
4. **类型安全**：编译器可以检查 Shape 的兼容性

关键操作：
- `size()`：计算总元素数
- `rank()`：获取维度数
- `get<N>()`：访问特定维度
- `flatten()`：展平嵌套结构

在下一节中，我们将学习 Coord 和 Shape 如何协同工作，以及如何使用它们进行多维索引和迭代。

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

