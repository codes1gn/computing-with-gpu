# Chapter 09: CuTe 基础：Coord 和 Shape

> **学习目标**：
> 1. 深入理解 CuTe 的设计理念和核心抽象
> 2. 全面掌握 Coord（坐标）的概念、类型系统和使用方法
> 3. 全面掌握 Shape（形状）的概念、操作和应用场景
> 4. 熟练应用 Coord 和 Shape 描述复杂的多维数据结构
> 5. 理解 CuTe 与传统 CUDA 的本质区别和各自的适用场景

---

## 章节概述

在现代 GPU 编程中，我们经常需要处理复杂的多维数据结构——从简单的矩阵到高维张量，从规则的行主序布局到复杂的分块、交错、swizzled 布局。传统的 CUDA 编程方式要求程序员手动计算索引，这不仅容易出错，而且代码难以维护和扩展。当我们需要改变数据布局时（比如从行主序改为列主序，或者引入分块），往往需要重写大量的索引计算代码。

CuTe（CUDA Templates for Everything）是 NVIDIA 开发的一个现代 C++ 模板库，它为 GPU 编程提供了一套全新的抽象层。CuTe 的核心思想是将数据的**逻辑结构**（形状、维度）与**物理布局**（内存中的实际排列）分离，通过类型系统和编译期计算来确保正确性，同时保持零运行时开销。

本章将深入探讨 CuTe 的两个最基础、最重要的概念：**Coord（坐标）**和 **Shape（形状）**。这两个概念是整个 CuTe 体系的基石。Coord 表示多维空间中的一个位置，而 Shape 定义了这个空间的边界和大小。理解它们的工作原理、类型系统、以及如何协同工作，是掌握 CuTe 编程的关键。

我们将从 CuTe 的设计理念开始，逐步深入到 Coord 和 Shape 的每一个细节，包括它们的定义、创建方法、操作、类型系统、嵌套结构等。通过大量的代码示例和实际应用场景，您将学会如何使用这些抽象来简化复杂的 GPU 编程任务。最后，我们将通过与传统 CUDA 的详细对比，展示 CuTe 的优势和适用场景。

让我们开始这段探索 CuTe 世界的旅程。

---

# 1. CuTe 概述：重新思考 GPU 编程的抽象

## 1.1 为什么需要 CuTe？传统 CUDA 编程的挑战

在深入 CuTe 的技术细节之前，让我们先理解为什么需要这样一个库。传统的 CUDA 编程虽然强大，但在处理复杂数据结构时面临着诸多挑战。

### 1.1.1 索引计算的复杂性和脆弱性

考虑一个看似简单的任务：访问一个二维矩阵的元素。在传统 CUDA 中，我们需要手动计算线性索引：

```cuda
// 访问 M×N 矩阵的 (i, j) 元素（行主序）
int idx = i * N + j;
float value = matrix[idx];
```

这看起来很简单，但问题在于：

1. **隐含的假设**：这段代码隐含地假设了矩阵是行主序存储的。如果我们需要改用列主序，就必须修改索引计算：
   ```cuda
   int idx = j * M + i;  // 列主序
   ```

2. **容易出错**：当维度增加时，索引计算变得更加复杂。对于一个 4D 张量 (N, C, H, W)：
   ```cuda
   int idx = n * (C * H * W) + c * (H * W) + h * W + w;
   ```
   这种计算很容易写错，而且编译器无法帮助我们发现错误。

3. **维护困难**：如果我们需要改变数据布局（比如从 NCHW 改为 NHWC），就需要修改所有相关的索引计算代码。

4. **缺乏类型安全**：所有的索引都是 `int` 类型，编译器无法检查我们是否混淆了不同的维度。

### 1.1.2 复杂布局的表达困难

现代 GPU 编程中，我们经常需要使用复杂的内存布局来优化性能：

- **分块（Tiled）布局**：将大矩阵分成小块，每个块连续存储
- **Swizzled 布局**：通过位操作重新排列数据，避免 bank conflict
- **交错（Interleaved）布局**：将不同通道的数据交错存储
- **层次化布局**：多层嵌套的分块结构

用传统 CUDA 表达这些布局需要复杂的索引计算，代码难以理解和维护。

### 1.1.3 代码重用性差

当我们为一种特定的数据布局编写了 kernel 后，如果需要支持另一种布局，通常需要重写整个 kernel。这导致：

- 代码重复
- 维护成本高
- 容易引入 bug
- 难以进行性能实验（比如比较不同布局的性能）

### 1.1.4 CuTe 的解决方案

CuTe 通过引入一套类型化的抽象来解决这些问题：

1. **分离关注点**：将数据的逻辑结构（Coord、Shape）与物理布局（Stride、Layout）分离
2. **类型安全**：使用 C++ 类型系统在编译期检查错误
3. **零开销**：所有抽象在编译期解析，生成的代码与手写的一样高效
4. **可组合性**：基本抽象可以组合成复杂的结构
5. **代码重用**：同一个 kernel 可以通过不同的 Layout 参数支持多种数据布局

让我们通过一个具体的例子来感受 CuTe 的威力。

### 1.1.5 一个激励性的例子：分块矩阵访问

假设我们有一个 64×64 的矩阵，被分成 4×4 个 16×16 的块。我们需要访问第 (2, 3) 块中的第 (5, 7) 个元素。

**传统 CUDA 方式**：

```cuda
const int MATRIX_SIZE = 64;
const int BLOCK_SIZE = 16;
const int NUM_BLOCKS = 4;

// 手动计算全局索引
int block_row = 2, block_col = 3;
int elem_row = 5, elem_col = 7;

int global_row = block_row * BLOCK_SIZE + elem_row;  // 2*16 + 5 = 37
int global_col = block_col * BLOCK_SIZE + elem_col;  // 3*16 + 7 = 55
int idx = global_row * MATRIX_SIZE + global_col;     // 37*64 + 55 = 2423

float value = matrix[idx];
```

这段代码的问题：
- 魔数（16, 64）散布在代码中
- 层次结构（块和块内元素）不明显
- 如果改变块大小，需要修改多处
- 没有类型检查，容易混淆不同层次的索引

**CuTe 方式**：

```cpp
// 定义层次化的 Shape
auto tile_shape = make_shape(_16{}, _16{});   // 每个块：16×16
auto grid_shape = make_shape(_4{}, _4{});     // 块网格：4×4
auto matrix_shape = make_shape(grid_shape, tile_shape);

// 定义对应的 Stride
auto tile_stride = make_stride(_64{}, _1{});  // 块内：行主序
auto grid_stride = make_stride(_1024{}, _16{}); // 块间步长
auto matrix_stride = make_stride(grid_stride, tile_stride);

// 创建 Layout
auto layout = make_layout(matrix_shape, matrix_stride);

// 使用层次化坐标访问
auto coord = make_coord(
    make_coord(2, 3),  // 块坐标
    make_coord(5, 7)   // 块内坐标
);

int idx = layout(coord);  // 自动计算，结果：2423
float value = matrix[idx];
```

CuTe 代码的优势：
- **自文档化**：代码清晰地表达了数据的层次结构
- **类型安全**：坐标和形状的类型必须匹配
- **易于修改**：改变块大小只需修改 Shape 定义
- **零开销**：所有计算在编译期完成，`idx` 的值在编译期就是 2423

更重要的是，这个 Layout 可以被重用。任何需要访问这个分块矩阵的代码都可以使用同一个 Layout，而不需要重复索引计算逻辑。

## 1.2 CuTe 的设计理念：三大支柱

CuTe 的设计建立在三个核心理念之上：**类型安全**、**编译期计算**和**可组合性**。理解这三个理念对于掌握 CuTe 至关重要。

### 1.2.1 类型安全（Type Safety）：让编译器成为你的盟友

在传统 CUDA 编程中，所有的索引、维度、大小都是 `int` 类型。这意味着编译器无法帮助我们发现很多常见的错误。

**问题示例**：

```cuda
int M = 16, N = 32;
int row = 5, col = 10;

// 错误：混淆了行和列
int idx = col * M + row;  // 应该是 row * N + col
// 编译器无法发现这个错误，因为所有变量都是 int
```

CuTe 通过强类型系统来防止这类错误。每个 Coord 和 Shape 都有自己的类型，编译器可以检查它们是否匹配。

**CuTe 的类型安全**：

```cpp
auto shape = make_shape(_16{}, _32{});
auto coord = make_coord(_5{}, _10{});

// 类型检查：coord 和 shape 的秩（维度数）必须相同
static_assert(rank_v<decltype(coord)> == rank_v<decltype(shape)>);

// 如果我们不小心创建了错误维度的 coord
auto wrong_coord = make_coord(_5{}, _10{}, _15{});  // 3D
// 使用 wrong_coord 访问 shape 会导致编译错误
```

更进一步，CuTe 区分**编译期常量**和**运行时变量**：

```cpp
// 编译期常量
auto static_coord = make_coord(_5{}, _10{});
// 类型：Coord<Int<5>, Int<10>>

// 运行时变量
int x = 5, y = 10;
auto dynamic_coord = make_coord(x, y);
// 类型：Coord<int, int>
```

这种区分允许编译器进行更激进的优化，我们稍后会详细讨论。

### 1.2.2 编译期计算（Compile-Time Computation）：零开销抽象

CuTe 的一个核心目标是提供**零开销抽象**（Zero-Overhead Abstraction）。这意味着使用 CuTe 的代码应该和手写的优化代码一样快，甚至更快（因为编译器可以利用更多信息进行优化）。

CuTe 通过大量使用 C++ 的编译期计算特性来实现这一目标：

- **`constexpr`**：允许函数在编译期执行
- **模板元编程**：在编译期进行类型计算和代码生成
- **`if constexpr`**：编译期条件分支

**示例：编译期索引计算**：

```cpp
// 定义一个静态的 Shape 和 Coord
auto shape = make_shape(_16{}, _32{});
auto coord = make_coord(_3{}, _5{});

// 定义行主序 Stride
auto stride = make_stride(_32{}, _1{});

// 计算线性索引
auto idx = get<0>(coord) * get<0>(stride) + get<1>(coord) * get<1>(stride);
// idx 的类型是 Int<101>，值在编译期就是 101

// 这意味着生成的汇编代码直接是：
// mov r0, 101
// 而不是：
// mov r0, 3
// mul r0, 32
// mov r1, 5
// add r0, r1
```

让我们看看实际生成的汇编代码来验证这一点。对于以下 CuTe 代码：

```cpp
__device__ float access_element(float* data) {
    auto layout = make_layout(
        make_shape(_16{}, _32{}),
        make_stride(_32{}, _1{})
    );
    auto coord = make_coord(_3{}, _5{});
    return data[layout(coord)];
}
```

生成的 PTX 代码（简化）：

```ptx
ld.global.f32 %f0, [%rd0 + 404];  // 404 = 101 * 4 (sizeof(float))
```

索引计算完全在编译期完成！

**对比传统 CUDA**：

```cuda
__device__ float access_element(float* data) {
    int row = 3, col = 5;
    int idx = row * 32 + col;
    return data[idx];
}
```

生成的 PTX 代码：

```ptx
mov.s32 %r1, 3;
mov.s32 %r2, 32;
mul.lo.s32 %r1, %r1, %r2;
mov.s32 %r3, 5;
add.s32 %r1, %r1, %r3;
mul.wide.s32 %rd1, %r1, 4;
ld.global.f32 %f0, [%rd0 + %rd1];
```

可以看到，传统 CUDA 需要多条指令来计算索引，而 CuTe 直接使用常量。

### 1.2.3 可组合性（Composability）：构建复杂系统的基石

CuTe 的设计遵循函数式编程的组合原则。简单的抽象可以组合成复杂的结构，而不会失去类型安全和性能。

**基本组合**：

```cpp
// 基本 Shape
auto shape_2d = make_shape(_4{}, _8{});  // 4×8

// 组合成 3D
auto shape_3d = make_shape(_2{}, shape_2d);  // 2×(4×8)

// 进一步组合
auto shape_4d = make_shape(shape_2d, shape_2d);  // (4×8)×(4×8)
```

**层次化组合**：

```cpp
// 定义一个 GEMM 的分块结构
auto thread_layout = make_shape(_8{}, _4{});      // 每个 warp：8×4 线程
auto warp_layout = make_shape(_4{}, _2{});        // 每个 block：4×2 warps
auto block_layout = make_shape(warp_layout, thread_layout);

// 这个 block_layout 清晰地表达了：
// - 外层：4×2 个 warps
// - 内层：每个 warp 有 8×4 个线程
// - 总共：(4×2) × (8×4) = 8 × 32 = 256 个线程
```

**Layout 的组合**：

```cpp
// 基础 Layout
auto base_layout = make_layout(
    make_shape(_16{}, _16{}),
    make_stride(_16{}, _1{})
);

// 通过组合创建 swizzled layout
auto swizzled_layout = composition(base_layout, swizzle_function);

// 通过组合创建分块 layout
auto tiled_layout = composition(base_layout, tiling_function);
```

可组合性的威力在于：
1. **代码重用**：基本的 Layout 可以在多个地方使用
2. **模块化**：复杂的结构可以分解成简单的部分
3. **易于理解**：层次化的定义比扁平的计算更容易理解
4. **易于修改**：改变一个组件不影响其他部分

## 1.3 CuTe 的核心抽象体系：五个基本概念

CuTe 建立在五个核心抽象之上，它们形成了一个完整的类型系统。理解这五个概念以及它们之间的关系，是掌握 CuTe 的关键。

### 1.3.1 Coord（坐标）：多维空间中的位置

**Coord** 是 CuTe 中最基础的抽象，它表示多维空间中的一个点。与传统编程中使用整数或整数数组不同，CuTe 的 Coord 是一个类型化的、可嵌套的数据结构。

**基本特性**：

```cpp
// 一维坐标
auto c1 = _5{};                    // 编译期常量，类型：Int<5>
auto c2 = make_coord(5);           // 运行时变量，类型：int

// 二维坐标
auto c3 = make_coord(_3{}, _7{});  // 类型：tuple<Int<3>, Int<7>>
auto c4 = make_coord(3, 7);        // 类型：tuple<int, int>

// 嵌套坐标（层次化）
auto block = make_coord(_2{}, _3{});
auto elem = make_coord(_5{}, _7{});
auto hierarchical = make_coord(block, elem);
// 结构：((2, 3), (5, 7))
```

**为什么需要类型化的 Coord？**

在传统 CUDA 中，坐标只是普通的整数：

```cuda
int row = 3, col = 5;
```

这种方式的问题是：
1. 编译器无法区分不同维度的索引
2. 容易混淆行和列
3. 无法在编译期进行优化
4. 不支持层次化结构

CuTe 的 Coord 通过类型系统解决了这些问题：

```cpp
auto coord = make_coord(_3{}, _5{});
// 编译器知道这是一个 2D 坐标
// 第一个元素是编译期常量 3
// 第二个元素是编译期常量 5
```

**Coord 的内部表示**：

在 CuTe 的实现中，Coord 实际上是一个 `cute::tuple`：

```cpp
template <class... Ts>
using Coord = cute::tuple<Ts...>;
```

这个 tuple 是编译期优化的，与 `std::tuple` 不同，它专门为 CuTe 的需求设计，支持：
- 编译期常量和运行时变量的混合
- 嵌套结构
- 零开销的访问

### 1.3.2 Shape（形状）：多维空间的边界

**Shape** 描述多维数据的大小，定义了每个维度的范围。它与 Coord 配合使用，确保坐标在有效范围内。

**基本特性**：

```cpp
// 一维形状
auto s1 = _32{};                      // 大小为 32

// 二维形状
auto s2 = make_shape(_16{}, _32{});   // 16×32 矩阵

// 三维形状
auto s3 = make_shape(_2{}, _3{}, _4{}); // 2×3×4 张量

// 嵌套形状（分块矩阵）
auto tile = make_shape(_16{}, _16{});
auto grid = make_shape(_4{}, _4{});
auto matrix = make_shape(grid, tile);
// 表示：4×4 个 16×16 的块
```

**Shape 的关键操作**：

```cpp
auto shape = make_shape(_16{}, _32{}, _64{});

// 总元素数
constexpr int total = size(shape);  // 16 * 32 * 64 = 32768

// 维度数（秩）
constexpr int r = rank(shape);      // 3

// 访问特定维度
constexpr int dim0 = get<0>(shape); // 16
constexpr int dim1 = get<1>(shape); // 32
constexpr int dim2 = get<2>(shape); // 64
```

**Shape 与 Coord 的关系**：

Shape 定义了有效 Coord 的范围。一个 Coord 是有效的，当且仅当它的每个维度都小于对应的 Shape 维度：

```cpp
auto shape = make_shape(_16{}, _32{});
auto coord1 = make_coord(_5{}, _10{});  // 有效：5 < 16, 10 < 32
auto coord2 = make_coord(_20{}, _10{}); // 无效：20 >= 16

// 编译期检查（对于静态 Coord 和 Shape）
static_assert(get<0>(coord1) < get<0>(shape));
static_assert(get<1>(coord1) < get<1>(shape));
```

### 1.3.3 Stride（步长）：内存中的跨度

**Stride** 描述在内存中移动到下一个元素需要跨越的距离。它与 Shape 配合使用，定义了数据在内存中的实际布局。

**为什么需要 Stride？**

考虑一个 4×3 的矩阵。在内存中，它可以有不同的存储方式：

**行主序（Row-major）**：
```
内存布局：[0,1,2, 3,4,5, 6,7,8, 9,10,11]
矩阵视图：
  0  1  2
  3  4  5
  6  7  8
  9 10 11

Stride: (3, 1)
- 行方向步长：3（移动到下一行需要跨越 3 个元素）
- 列方向步长：1（移动到下一列需要跨越 1 个元素）
```

**列主序（Column-major）**：
```
内存布局：[0,3,6,9, 1,4,7,10, 2,5,8,11]
矩阵视图：
  0  1  2
  3  4  5
  6  7  8
  9 10 11

Stride: (1, 4)
- 行方向步长：1（移动到下一行需要跨越 1 个元素）
- 列方向步长：4（移动到下一列需要跨越 4 个元素）
```

**CuTe 中的 Stride**：

```cpp
// 4×3 矩阵的不同布局
auto shape = make_shape(_4{}, _3{});

// 行主序
auto stride_row = make_stride(_3{}, _1{});

// 列主序
auto stride_col = make_stride(_1{}, _4{});

// 自定义步长（例如，带 padding）
auto stride_padded = make_stride(_4{}, _1{});  // 每行占 4 个元素
```

**Stride 的作用**：

Stride 将逻辑坐标转换为物理内存偏移：

```cpp
// 对于坐标 (i, j)，内存偏移为：
offset = i * stride[0] + j * stride[1]

// 行主序示例：访问 (2, 1)
offset = 2 * 3 + 1 * 1 = 7

// 列主序示例：访问 (2, 1)
offset = 2 * 1 + 1 * 4 = 6
```

### 1.3.4 Layout（布局）：Shape 和 Stride 的组合

**Layout** 是 Shape 和 Stride 的组合，它定义了从逻辑坐标到物理内存地址的完整映射。

**创建 Layout**：

```cpp
// 16×32 矩阵，行主序
auto layout = make_layout(
    make_shape(_16{}, _32{}),   // 形状
    make_stride(_32{}, _1{})    // 步长
);

// 使用 Layout 计算内存偏移
auto coord = make_coord(_3{}, _5{});
int offset = layout(coord);  // 返回 3*32 + 5 = 101
```

**Layout 的强大之处**：

1. **封装了所有布局逻辑**：
   ```cpp
   // 改变布局只需修改 Layout 定义
   auto layout_col = make_layout(
       make_shape(_16{}, _32{}),
       make_stride(_1{}, _16{})  // 列主序
   );
   // 访问代码不需要改变
   int offset = layout_col(coord);
   ```

2. **支持复杂的嵌套布局**：
   ```cpp
   // 分块矩阵的 Layout
   auto layout = make_layout(
       make_shape(
           make_shape(_4{}, _4{}),    // 块网格
           make_shape(_16{}, _16{})   // 每个块
       ),
       make_stride(
           make_stride(_1024{}, _16{}), // 块间步长
           make_stride(_64{}, _1{})     // 块内步长
       )
   );
   ```

3. **编译期优化**：
   ```cpp
   // 对于静态 Layout，所有计算在编译期完成
   auto static_layout = make_layout(
       make_shape(_16{}, _32{}),
       make_stride(_32{}, _1{})
   );
   auto static_coord = make_coord(_3{}, _5{});
   constexpr int offset = static_layout(static_coord);
   // offset 在编译期就是 101
   ```

### 1.3.5 Tensor（张量）：数据指针和 Layout 的组合

**Tensor** 是 CuTe 的最高层抽象，它将数据指针和 Layout 组合在一起，提供类型安全的多维数组访问。

**创建 Tensor**：

```cpp
// 分配数据
float* data = new float[16 * 32];

// 定义 Layout
auto layout = make_layout(
    make_shape(_16{}, _32{}),
    make_stride(_32{}, _1{})
);

// 创建 Tensor
auto tensor = make_tensor(data, layout);

// 使用多维坐标访问
auto coord = make_coord(3, 5);
tensor(coord) = 1.0f;  // 等价于 data[layout(coord)] = 1.0f

// 读取
float value = tensor(coord);
```

**Tensor 的优势**：

1. **类型安全**：
   ```cpp
   // Tensor 知道自己的 Shape
   auto shape = tensor.shape();

   // 可以在访问前检查边界
   if (elem_less(coord, shape)) {
       tensor(coord) = value;
   }
   ```

2. **自文档化**：
   ```cpp
   // 代码清晰地表达了意图
   tensor(make_coord(row, col)) = value;

   // 而不是晦涩的：
   data[row * N + col] = value;
   ```

3. **易于传递和操作**：
   ```cpp
   // Tensor 可以作为参数传递
   template <class Tensor>
   __device__ void process(Tensor tensor) {
       auto shape = tensor.shape();
       // 处理逻辑...
   }
   ```

### 1.3.6 五个抽象的关系图

让我们通过一个图来理解这五个抽象之间的关系：

```
Coord ─────┐
           ├──> 定义逻辑空间
Shape ─────┘

Shape ─────┐
           ├──> Layout（定义内存映射）
Stride ────┘

Layout ────┐
           ├──> Tensor（可访问的数据）
Pointer ───┘

Coord + Tensor ──> 访问元素
```

**完整的使用流程**：

```cpp
// 1. 定义数据的逻辑结构
auto shape = make_shape(_16{}, _32{});

// 2. 定义内存布局
auto stride = make_stride(_32{}, _1{});

// 3. 组合成 Layout
auto layout = make_layout(shape, stride);

// 4. 关联数据指针，创建 Tensor
float* data = ...;
auto tensor = make_tensor(data, layout);

// 5. 使用 Coord 访问数据
auto coord = make_coord(3, 5);
tensor(coord) = 1.0f;
```

这个流程清晰地分离了关注点：
- **Shape** 关注"有多少数据"
- **Stride** 关注"数据如何排列"
- **Layout** 关注"如何找到数据"
- **Tensor** 关注"数据在哪里"
- **Coord** 关注"访问哪个数据"

## 1.4 CuTe 与传统 CUDA 的深度对比

为了更好地理解 CuTe 的价值，让我们通过几个具体的例子来对比 CuTe 和传统 CUDA 的方法。

### 1.4.1 简单场景：矩阵元素访问

**场景**：访问一个 1024×1024 矩阵的 (512, 768) 元素。

**传统 CUDA**：

```cuda
const int N = 1024;
float* matrix = ...;

// 访问 (512, 768)
int row = 512, col = 768;
int idx = row * N + col;  // 手动计算
float value = matrix[idx];
```

**问题**：
- 布局信息（行主序）隐含在代码中
- 如果改成列主序，需要修改索引计算
- 没有边界检查
- 魔数 N 的含义不明确

**CuTe**：

```cpp
auto layout = make_layout(
    make_shape(_1024{}, _1024{}),
    make_stride(_1024{}, _1{})  // 明确指定行主序
);
auto tensor = make_tensor(matrix, layout);

auto coord = make_coord(_512{}, _768{});
float value = tensor(coord);
```

**优势**：
- 布局明确定义
- 改变布局只需修改 stride
- 可以添加边界检查
- 编译期计算（coord 是静态的）

### 1.4.2 中等复杂度：4D 张量访问

**场景**：访问一个 NCHW 格式的 4D 张量 (batch=2, channel=64, height=224, width=224)。

**传统 CUDA**：

```cuda
const int N = 2, C = 64, H = 224, W = 224;
float* tensor = ...;

// 访问 (1, 32, 112, 156)
int n = 1, c = 32, h = 112, w = 156;
int idx = n * (C * H * W) + c * (H * W) + h * W + w;
// = 1 * 3211264 + 32 * 50176 + 112 * 224 + 156
// = 3211264 + 1605632 + 25088 + 156
// = 4842140
float value = tensor[idx];
```

**问题**：
- 索引计算复杂，容易出错
- 如果改成 NHWC 格式，需要重写
- 维度顺序隐含在代码中
- 难以验证正确性

**CuTe**：

```cpp
// NCHW 布局
auto layout_nchw = make_layout(
    make_shape(_2{}, _64{}, _224{}, _224{}),
    make_stride(
        Int<64*224*224>{},  // N stride
        Int<224*224>{},     // C stride
        _224{},             // H stride
        _1{}                // W stride
    )
);
auto tensor_nchw = make_tensor(data, layout_nchw);

auto coord = make_coord(_1{}, _32{}, _112{}, _156{});
float value = tensor_nchw(coord);

// 改成 NHWC 只需修改 Layout
auto layout_nhwc = make_layout(
    make_shape(_2{}, _224{}, _224{}, _64{}),
    make_stride(
        Int<224*224*64>{},  // N stride
        Int<224*64>{},      // H stride
        _64{},              // W stride
        _1{}                // C stride
    )
);
// 访问代码不需要改变！
```

**优势**：
- 布局明确且可配置
- 改变布局不影响访问代码
- 编译期计算索引
- 自文档化

### 1.4.3 高复杂度：分块矩阵的层次化访问

**场景**：128×128 矩阵，分成 8×8 个 16×16 的块，访问第 (3, 5) 块中的第 (7, 9) 元素。

**传统 CUDA**：

```cuda
const int MATRIX_SIZE = 128;
const int BLOCK_SIZE = 16;
const int NUM_BLOCKS = 8;

float* matrix = ...;

// 访问块 (3, 5) 中的元素 (7, 9)
int block_row = 3, block_col = 5;
int elem_row = 7, elem_col = 9;

// 计算全局坐标
int global_row = block_row * BLOCK_SIZE + elem_row;  // 3*16+7 = 55
int global_col = block_col * BLOCK_SIZE + elem_col;  // 5*16+9 = 89

// 计算线性索引
int idx = global_row * MATRIX_SIZE + global_col;  // 55*128+89 = 7129

float value = matrix[idx];
```

**问题**：
- 层次结构不明显
- 需要手动计算全局坐标
- 改变块大小需要修改多处
- 容易混淆不同层次的索引

**CuTe**：

```cpp
// 定义层次化 Layout
auto layout = make_layout(
    make_shape(
        make_shape(_8{}, _8{}),      // 块网格：8×8
        make_shape(_16{}, _16{})     // 每个块：16×16
    ),
    make_stride(
        make_stride(_2048{}, _16{}), // 块间步长
        make_stride(_128{}, _1{})    // 块内步长
    )
);

auto tensor = make_tensor(matrix, layout);

// 使用层次化坐标访问
auto coord = make_coord(
    make_coord(_3{}, _5{}),  // 块坐标
    make_coord(_7{}, _9{})   // 块内坐标
);

float value = tensor(coord);  // 自动计算，结果索引：7129
```

**优势**：
- 层次结构清晰表达
- 不需要手动计算全局坐标
- 改变块大小只需修改 Shape
- 类型系统确保坐标结构匹配

### 1.4.4 性能对比：零开销验证

让我们验证 CuTe 确实是零开销的。考虑以下两个函数：

**传统 CUDA**：

```cuda
__device__ float access_cuda(float* data, int row, int col) {
    const int N = 32;
    return data[row * N + col];
}
```

**CuTe**：

```cpp
__device__ float access_cute(float* data, int row, int col) {
    auto layout = make_layout(
        make_shape(_16{}, _32{}),
        make_stride(_32{}, _1{})
    );
    auto tensor = make_tensor(data, layout);
    return tensor(make_coord(row, col));
}
```

**生成的 PTX 代码（简化）**：

CUDA 版本：
```ptx
mul.lo.s32 %r1, %r_row, 32;
add.s32 %r1, %r1, %r_col;
mul.wide.s32 %rd1, %r1, 4;
ld.global.f32 %f0, [%rd_data + %rd1];
```

CuTe 版本：
```ptx
mul.lo.s32 %r1, %r_row, 32;
add.s32 %r1, %r1, %r_col;
mul.wide.s32 %rd1, %r1, 4;
ld.global.f32 %f0, [%rd_data + %rd1];
```

**结论**：生成的代码完全相同！CuTe 的所有抽象在编译期被完全优化掉了。

## 1.5 CuTe 的应用场景和生态系统

理解了 CuTe 的设计理念和核心抽象后，让我们看看它在实际中的应用场景。

### 1.5.1 CUTLASS：高性能线性代数库

CuTe 最初是为 CUTLASS（CUDA Templates for Linear Algebra Subroutines）开发的。CUTLASS 是 NVIDIA 的高性能 GEMM（通用矩阵乘法）库，它完全基于 CuTe 构建。

**CuTe 在 CUTLASS 中的作用**：

1. **描述复杂的 Tiling 策略**：
   ```cpp
   // GEMM 的多层 Tiling
   auto threadblock_tile = make_shape(_128{}, _128{}, _32{});  // M, N, K
   auto warp_tile = make_shape(_64{}, _64{}, _32{});
   auto thread_tile = make_shape(_8{}, _8{}, _1{});
   ```

2. **支持多种矩阵布局**：
   - 行主序、列主序
   - 分块布局
   - Swizzled 布局（避免 bank conflict）
   - TN、NT、TT 等各种组合

3. **类型安全的 Tensor 操作**：
   ```cpp
   // 从 Global Memory 加载到 Shared Memory
   auto gmem_tensor = make_tensor(gmem_ptr, gmem_layout);
   auto smem_tensor = make_tensor(smem_ptr, smem_layout);
   copy(gmem_tensor, smem_tensor);
   ```

### 1.5.2 TMA（Tensor Memory Accelerator）编程

Hopper 架构引入的 TMA 硬件需要精确描述张量的内存布局。CuTe 提供了自然的方式来描述 TMA 所需的张量映射。

**TMA 描述符的创建**：

```cpp
// 定义张量的 Layout
auto tma_layout = make_layout(
    make_shape(_128{}, _128{}),
    make_stride(_128{}, _1{})
);

// TMA 可以直接使用这个 Layout
// 硬件会根据 Layout 自动计算地址
```

**CuTe 的优势**：
- 精确描述张量的形状和步长
- 编译期验证 Layout 的正确性
- 与 TMA 硬件的自然对接

### 1.5.3 自定义 Kernel 开发

对于需要处理复杂数据结构的自定义 kernel，CuTe 可以大大简化开发：

**场景 1：图像处理**

```cpp
// 处理 NHWC 格式的图像批次
auto image_layout = make_layout(
    make_shape(batch_size, height, width, channels),
    make_stride(height*width*channels, width*channels, channels, _1{})
);

__global__ void process_images(float* data, ...) {
    auto images = make_tensor(data, image_layout);

    // 使用多维坐标访问
    auto coord = make_coord(batch_id, y, x, c);
    float pixel = images(coord);
    // 处理...
}
```

**场景 2：科学计算**

```cpp
// 3D 网格的 Stencil 计算
auto grid_layout = make_layout(
    make_shape(nx, ny, nz),
    make_stride(ny*nz, nz, _1{})
);

__global__ void stencil_3d(float* grid, ...) {
    auto tensor = make_tensor(grid, grid_layout);

    // 访问邻居节点
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                auto neighbor = make_coord(x+dx, y+dy, z+dz);
                if (elem_less(neighbor, tensor.shape())) {
                    float value = tensor(neighbor);
                    // 计算...
                }
            }
        }
    }
}
```

### 1.5.4 何时使用 CuTe vs 传统 CUDA

**推荐使用 CuTe 的场景**：

1. **复杂的内存布局**
   - 多维张量（3D, 4D, 5D+）
   - 分块/Tiled 布局
   - Swizzled 布局
   - 需要支持多种布局的代码

2. **库开发**
   - 需要高度可配置的代码
   - 需要支持多种数据格式
   - 需要最大化性能

3. **大型项目**
   - 代码需要长期维护
   - 多人协作开发
   - 需要清晰的代码结构

4. **性能关键的代码**
   - 需要编译期优化
   - 需要零开销抽象
   - 需要利用最新硬件特性（如 TMA）

**传统 CUDA 仍然适用的场景**：

1. **简单的 Kernel**
   - 一维数组操作
   - 简单的矩阵操作
   - 原型开发

2. **学习和教学**
   - 理解 GPU 编程基础
   - 学习 CUDA 核心概念

3. **快速实验**
   - 一次性的脚本
   - 性能不是主要关注点

### 1.5.5 学习路径建议

对于想要掌握 CuTe 的开发者，建议的学习路径是：

1. **基础阶段**（本章）
   - 理解 Coord 和 Shape
   - 掌握基本的类型系统
   - 学会创建简单的 Layout

2. **进阶阶段**（后续章节）
   - 深入理解 Stride 和 Layout
   - 学习 Tensor 操作
   - 掌握 Copy 和 Partition

3. **高级阶段**
   - 学习 CUTLASS 的使用
   - 理解 TMA 编程
   - 开发自定义的高性能 Kernel

4. **专家阶段**
   - 贡献 CUTLASS 代码
   - 设计新的 Layout 抽象
   - 优化特定领域的性能

## 小结

在本节中，我们深入探讨了 CuTe 的设计理念和核心抽象：

1. **为什么需要 CuTe**：传统 CUDA 在处理复杂数据结构时面临索引计算复杂、易错、难维护等问题。

2. **三大设计支柱**：
   - **类型安全**：利用 C++ 类型系统在编译期捕获错误
   - **编译期计算**：实现零开销抽象
   - **可组合性**：通过组合构建复杂系统

3. **五个核心抽象**：
   - **Coord**：表示多维空间中的位置
   - **Shape**：定义多维空间的边界
   - **Stride**：描述内存中的跨度
   - **Layout**：Shape 和 Stride 的组合
   - **Tensor**：数据指针和 Layout 的组合

4. **实际应用**：CuTe 在 CUTLASS、TMA 编程、自定义 Kernel 开发中都有广泛应用。

在接下来的章节中，我们将深入学习 Coord 和 Shape 的每一个细节，包括它们的创建、操作、类型系统、嵌套结构等。通过大量的代码示例和实际应用，您将掌握如何使用这些抽象来简化 GPU 编程。

---

# 2. Coord（坐标）深入解析

Coord 是 CuTe 中最基础的抽象之一。理解 Coord 的工作原理、类型系统和使用方法，是掌握 CuTe 的第一步。在本节中，我们将深入探讨 Coord 的方方面面。

## 2.1 Coord 的本质：类型化的多维索引

### 2.1.1 从整数到类型化坐标的演进

在传统编程中，我们使用整数来表示索引：

```cpp
int i = 3;
int j = 5;
```

这种方式简单直接，但存在几个根本性的问题：

**问题 1：缺乏语义信息**

```cpp
int x = 3, y = 5;
// x 和 y 都是 int，编译器无法区分它们的含义
// 下面的代码可以编译，但可能是错误的：
int idx = y * width + x;  // 应该是 x * width + y？
```

**问题 2：无法表达层次结构**

```cpp
// 如何表示"第 2 个块中的第 3 个元素"？
int block_id = 2;
int elem_id = 3;
// 这两个变量之间的关系不明确
```

**问题 3：编译期优化受限**

```cpp
int i = 3;  // 即使值是常量，类型仍然是 int
// 编译器可能无法进行某些优化
```

CuTe 的 Coord 通过引入类型系统来解决这些问题：

```cpp
// CuTe 的 Coord
auto coord = make_coord(_3{}, _5{});
// 类型：Coord<Int<3>, Int<5>>
// 编译器知道：
// - 这是一个 2D 坐标
// - 第一个维度的值是 3（编译期常量）
// - 第二个维度的值是 5（编译期常量）
```

### 2.1.2 Coord 的类型层次

CuTe 的 Coord 有一个丰富的类型层次，支持不同的使用场景：

**层次 1：编译期整数常量**

```cpp
// 使用 _N{} 语法创建编译期常量
auto c = _5{};
// 类型：Int<5>
// 这是一个类型，不仅仅是一个值

// 可以在编译期使用
constexpr int value = c;  // OK
static_assert(value == 5);

// 可以作为模板参数
template <int N>
void foo();
foo<c>();  // OK
```

**实现原理**：

`_N{}` 实际上是一个类型的实例：

```cpp
template <int N>
struct Int {
    static constexpr int value = N;
    constexpr operator int() const { return N; }
};

// _5{} 是 Int<5>{} 的简写
```

**层次 2：运行时整数**

```cpp
int x = 5;  // 运行时变量
auto c = make_coord(x);
// 类型：int
// 值在运行时确定
```

**层次 3：多维 Coord**

```cpp
// 2D Coord
auto c2d = make_coord(_3{}, _5{});
// 类型：tuple<Int<3>, Int<5>>

// 混合类型
int y = 5;
auto c_mixed = make_coord(_3{}, y);
// 类型：tuple<Int<3>, int>
```

**层次 4：嵌套 Coord**

```cpp
// 嵌套 Coord
auto inner = make_coord(_2{}, _3{});
auto outer = make_coord(inner, _5{});
// 类型：tuple<tuple<Int<2>, Int<3>>, Int<5>>
// 结构：((2, 3), 5)
```

### 2.1.3 为什么需要编译期常量？

编译期常量（如 `_5{}`）相比运行时变量（如 `int`）有几个重要优势：

**优势 1：编译期计算**

```cpp
// 编译期版本
auto coord = make_coord(_3{}, _5{});
auto offset = get<0>(coord) * _32{} + get<1>(coord);
// offset 的类型是 Int<101>
// 值在编译期就是 101

// 生成的汇编代码：
// mov r0, 101

// 运行时版本
int x = 3, y = 5;
auto coord_rt = make_coord(x, y);
auto offset_rt = get<0>(coord_rt) * 32 + get<1>(coord_rt);
// offset_rt 的类型是 int
// 值在运行时计算

// 生成的汇编代码：
// mov r0, 3
// mul r0, 32
// mov r1, 5
// add r0, r1
```

**优势 2：类型级别的信息**

```cpp
// 编译期常量携带类型信息
auto coord = make_coord(_16{}, _32{});

// 可以在编译期查询
constexpr int rank = rank_v<decltype(coord)>;  // 2
constexpr int dim0 = get<0>(coord);  // 16
constexpr int dim1 = get<1>(coord);  // 32

// 可以用于 static_assert
static_assert(dim0 == 16);
static_assert(dim1 == 32);
```

**优势 3：更好的优化机会**

编译器可以利用编译期已知的信息进行更激进的优化：

- **循环展开**：如果循环次数在编译期已知
- **常量传播**：将常量值传播到使用点
- **死代码消除**：消除永远不会执行的分支
- **向量化**：更容易识别向量化机会

**示例：循环展开**

```cpp
// 编译期已知的大小
auto shape = make_shape(_4{}, _8{});

// 编译器可以完全展开这个循环
for (int i = 0; i < size(shape); ++i) {
    // 编译器知道 size(shape) == 32
    // 可以展开成 32 次迭代
}
```

### 2.1.4 Coord 的内部实现

理解 Coord 的内部实现有助于我们更好地使用它。CuTe 的 Coord 基于 `cute::tuple`：

```cpp
// 简化的实现
template <class... Ts>
struct tuple {
    // 存储每个元素
    // 使用递归继承或其他技术
};

// Coord 是 tuple 的别名
template <class... Ts>
using Coord = tuple<Ts...>;
```

**为什么使用 tuple 而不是数组？**

1. **支持异构类型**：
   ```cpp
   // tuple 可以存储不同类型
   auto c = make_coord(_3{}, 5, _7{});
   // 类型：tuple<Int<3>, int, Int<7>>

   // 数组不行
   // int arr[] = {_3{}, 5, _7{}};  // 错误！
   ```

2. **编译期大小**：
   ```cpp
   // tuple 的大小在编译期已知
   constexpr int size = sizeof(tuple<Int<3>, Int<5>>);

   // 可以优化掉不必要的存储
   // Int<3> 和 Int<5> 实际上不需要存储空间
   ```

3. **类型安全的访问**：
   ```cpp
   auto c = make_coord(_3{}, _5{});

   // get<N> 返回正确的类型
   auto x = get<0>(c);  // 类型：Int<3>
   auto y = get<1>(c);  // 类型：Int<5>
   ```

## 2.2 创建 Coord：多种方式和最佳实践

创建 Coord 有多种方式，每种方式适用于不同的场景。理解这些方式的区别和适用场景，是高效使用 CuTe 的关键。

### 2.2.1 使用 `make_coord()` 函数

`make_coord()` 是创建 Coord 的最常用方法：

```cpp
// 一维 Coord
auto c1 = make_coord(5);
auto c2 = make_coord(_5{});

// 二维 Coord
auto c3 = make_coord(3, 7);
auto c4 = make_coord(_3{}, _7{});
auto c5 = make_coord(_3{}, 7);  // 混合

// 三维 Coord
auto c6 = make_coord(1, 2, 3);
auto c7 = make_coord(_1{}, _2{}, _3{});

// 任意维度
auto c8 = make_coord(1, 2, 3, 4, 5);
```

**`make_coord()` 的工作原理**：

```cpp
// 简化的实现
template <class... Ts>
constexpr auto make_coord(Ts&&... ts) {
    return cute::tuple<Ts...>(std::forward<Ts>(ts)...);
}
```

它只是将参数打包成一个 tuple。关键在于参数的类型决定了 Coord 的类型。

### 2.2.2 直接使用编译期常量

对于一维 Coord，可以直接使用 `_N{}` 语法：

```cpp
auto c = _5{};
// 等价于
auto c = make_coord(_5{});

// 但更简洁
```

**何时使用**：
- 一维坐标
- 值在编译期已知
- 需要简洁的代码

**示例：线程索引**

```cpp
__global__ void kernel() {
    // 如果 blockDim.x 是编译期常量（通过模板参数）
    auto tid = threadIdx.x + blockIdx.x * _32{};
    // 假设 block size 是 32
}
```

### 2.2.3 从线程索引创建 Coord

在 CUDA kernel 中，常见的模式是从线程索引创建 Coord：

```cpp
__global__ void kernel_2d() {
    // 方法 1：直接计算
    auto coord = make_coord(
        blockIdx.y * blockDim.y + threadIdx.y,
        blockIdx.x * blockDim.x + threadIdx.x
    );

    // 方法 2：如果 block size 是编译期常量
    auto coord_static = make_coord(
        blockIdx.y * _16{} + threadIdx.y,
        blockIdx.x * _16{} + threadIdx.x
    );
}
```

**最佳实践**：

1. **尽可能使用编译期常量**：
   ```cpp
   // 好：block size 是编译期常量
   template <int BlockSize>
   __global__ void kernel() {
       auto tid = threadIdx.x + blockIdx.x * Int<BlockSize>{};
   }

   // 不太好：block size 是运行时变量
   __global__ void kernel() {
       auto tid = threadIdx.x + blockIdx.x * blockDim.x;
   }
   ```

2. **使用有意义的变量名**：
   ```cpp
   // 好：清晰的语义
   auto row = blockIdx.y * blockDim.y + threadIdx.y;
   auto col = blockIdx.x * blockDim.x + threadIdx.x;
   auto coord = make_coord(row, col);

   // 不好：含义不明
   auto x = blockIdx.x * blockDim.x + threadIdx.x;
   auto y = blockIdx.y * blockDim.y + threadIdx.y;
   auto coord = make_coord(x, y);  // x 是行还是列？
   ```

### 2.2.4 创建嵌套 Coord

嵌套 Coord 用于表达层次化的索引结构：

```cpp
// 方法 1：逐步构建
auto block_coord = make_coord(_2{}, _3{});
auto elem_coord = make_coord(_5{}, _7{});
auto nested = make_coord(block_coord, elem_coord);

// 方法 2：一次性创建
auto nested = make_coord(
    make_coord(_2{}, _3{}),
    make_coord(_5{}, _7{})
);

// 结构：((2, 3), (5, 7))
```

**实际应用：分块矩阵访问**

```cpp
__global__ void tiled_kernel() {
    // 块索引
    auto block_coord = make_coord(blockIdx.y, blockIdx.x);

    // 块内线程索引
    auto thread_coord = make_coord(threadIdx.y, threadIdx.x);

    // 层次化坐标
    auto hierarchical_coord = make_coord(block_coord, thread_coord);

    // 使用这个坐标访问分块矩阵
    // ...
}
```

### 2.2.5 从其他 Coord 派生

有时我们需要基于现有的 Coord 创建新的 Coord：

**追加元素**：

```cpp
auto coord = make_coord(_1{}, _2{});
auto extended = append(coord, _3{});
// 结果：(1, 2, 3)
```

**前置元素**：

```cpp
auto coord = make_coord(_2{}, _3{});
auto prepended = prepend(_1{}, coord);
// 结果：(1, 2, 3)
```

**连接两个 Coord**：

```cpp
auto c1 = make_coord(_1{}, _2{});
auto c2 = make_coord(_3{}, _4{});
auto concatenated = cat(c1, c2);
// 结果：(1, 2, 3, 4)
```

**替换某个维度**：

```cpp
auto coord = make_coord(_1{}, _2{}, _3{});
auto modified = replace<1>(coord, _5{});
// 结果：(1, 5, 3)
```

**取前 N 个元素**：

```cpp
auto coord = make_coord(_1{}, _2{}, _3{}, _4{});
auto prefix = take<2>(coord);
// 结果：(1, 2)
```

**丢弃前 N 个元素**：

```cpp
auto coord = make_coord(_1{}, _2{}, _3{}, _4{});
auto suffix = drop<2>(coord);
// 结果：(3, 4)
```

### 2.2.6 创建 Coord 的最佳实践

**实践 1：优先使用编译期常量**

```cpp
// 好：编译期常量
auto coord = make_coord(_16{}, _32{});

// 可以接受：部分编译期
int n = get_size();
auto coord = make_coord(_16{}, n);

// 避免：完全运行时（除非必要）
int m = get_rows(), n = get_cols();
auto coord = make_coord(m, n);
```

**实践 2：使用有意义的中间变量**

```cpp
// 好：清晰的语义
auto batch_id = blockIdx.z;
auto row = blockIdx.y * _16{} + threadIdx.y;
auto col = blockIdx.x * _16{} + threadIdx.x;
auto coord = make_coord(batch_id, row, col);

// 不好：一行代码太长
auto coord = make_coord(
    blockIdx.z,
    blockIdx.y * _16{} + threadIdx.y,
    blockIdx.x * _16{} + threadIdx.x
);
```

**实践 3：为复杂的 Coord 使用类型别名**

```cpp
// 定义类型别名
using BlockCoord = decltype(make_coord(_0{}, _0{}));
using ElemCoord = decltype(make_coord(_0{}, _0{}));
using HierarchicalCoord = decltype(make_coord(
    make_coord(_0{}, _0{}),
    make_coord(_0{}, _0{})
));

// 使用类型别名
HierarchicalCoord create_coord(int bx, int by, int tx, int ty) {
    return make_coord(
        make_coord(bx, by),
        make_coord(tx, ty)
    );
}
```

## 2.3 Coord 的操作：算术、比较和变换

Coord 支持丰富的操作，这些操作都是类型安全的，并且大多数可以在编译期完成。

### 2.3.1 算术运算：逐元素操作

Coord 支持逐元素的算术运算：

**加法**：

```cpp
auto c1 = make_coord(_2{}, _3{});
auto c2 = make_coord(_4{}, _5{});
auto c_sum = c1 + c2;
// 结果：(6, 8)
// 类型：Coord<Int<6>, Int<8>>

// 编译期计算！
static_assert(get<0>(c_sum) == 6);
static_assert(get<1>(c_sum) == 8);
```

**减法**：

```cpp
auto c1 = make_coord(_7{}, _9{});
auto c2 = make_coord(_2{}, _3{});
auto c_diff = c1 - c2;
// 结果：(5, 6)
```

**乘法（逐元素）**：

```cpp
auto c1 = make_coord(_2{}, _3{});
auto c2 = make_coord(_4{}, _5{});
auto c_prod = c1 * c2;
// 结果：(8, 15)
```

**标量乘法**：

```cpp
auto c = make_coord(_2{}, _3{});
auto c_scaled = c * _2{};
// 结果：(4, 6)

// 也可以
auto c_scaled2 = _2{} * c;
// 结果：(4, 6)
```

**除法（逐元素）**：

```cpp
auto c1 = make_coord(_8{}, _15{});
auto c2 = make_coord(_2{}, _3{});
auto c_quot = c1 / c2;
// 结果：(4, 5)
```

**取模（逐元素）**：

```cpp
auto c1 = make_coord(_7{}, _10{});
auto c2 = make_coord(_3{}, _4{});
auto c_mod = c1 % c2;
// 结果：(1, 2)
```

**实际应用：坐标变换**

```cpp
// 将线性索引转换为 2D 坐标
auto linear_idx = _37{};
auto shape = make_shape(_8{}, _5{});

auto row = linear_idx / get<1>(shape);  // 37 / 5 = 7
auto col = linear_idx % get<1>(shape);  // 37 % 5 = 2
auto coord = make_coord(row, col);
// 结果：(7, 2)
```

### 2.3.2 比较运算：逐元素比较

Coord 支持逐元素的比较运算：

**小于**：

```cpp
auto c1 = make_coord(_3{}, _5{});
auto c2 = make_coord(_4{}, _6{});
auto cmp = c1 < c2;
// 结果：(true, true)
// 类型：Coord<bool, bool>
```

**小于等于**：

```cpp
auto c1 = make_coord(_3{}, _5{});
auto c2 = make_coord(_3{}, _6{});
auto cmp = c1 <= c2;
// 结果：(true, true)
```

**等于**：

```cpp
auto c1 = make_coord(_3{}, _5{});
auto c2 = make_coord(_3{}, _5{});
auto cmp = c1 == c2;
// 结果：(true, true)
```

**不等于**：

```cpp
auto c1 = make_coord(_3{}, _5{});
auto c2 = make_coord(_3{}, _6{});
auto cmp = c1 != c2;
// 结果：(false, true)
```

**实际应用：边界检查**

```cpp
// 检查坐标是否在 Shape 内
auto coord = make_coord(_5{}, _10{});
auto shape = make_shape(_16{}, _32{});

auto check = coord < shape;
// 结果：(true, true)

// 检查所有维度
bool all_valid = get<0>(check) && get<1>(check);
// 结果：true
```

**使用 `elem_less()` 函数**：

CuTe 提供了 `elem_less()` 函数来简化边界检查：

```cpp
auto coord = make_coord(_5{}, _10{});
auto shape = make_shape(_16{}, _32{});

bool is_valid = elem_less(coord, shape);
// 等价于：
// get<0>(coord) < get<0>(shape) && get<1>(coord) < get<1>(shape)
```

### 2.3.3 访问操作：获取和修改元素

**使用 `get<N>()` 访问**：

```cpp
auto coord = make_coord(_3{}, _5{}, _7{});

auto x = get<0>(coord);  // 3
auto y = get<1>(coord);  // 5
auto z = get<2>(coord);  // 7

// 对于编译期常量，get 也返回编译期常量
static_assert(get<0>(coord) == 3);
```

**获取秩（维度数）**：

```cpp
auto coord = make_coord(_1{}, _2{}, _3{});
constexpr int r = rank_v<decltype(coord)>;
// r == 3

// 或者使用函数
constexpr int r2 = rank(coord);
// r2 == 3
```

**获取大小（对于嵌套 Coord）**：

```cpp
auto nested = make_coord(
    make_coord(_2{}, _3{}),
    make_coord(_4{}, _5{})
);

constexpr int outer_rank = rank(nested);  // 2
constexpr int inner_rank_0 = rank(get<0>(nested));  // 2
constexpr int inner_rank_1 = rank(get<1>(nested));  // 2
```

### 2.3.4 变换操作：修改 Coord 的结构

**展平嵌套 Coord**：

```cpp
auto nested = make_coord(
    make_coord(_1{}, _2{}),
    make_coord(_3{}, _4{})
);
// 结构：((1, 2), (3, 4))

auto flattened = flatten(nested);
// 结果：(1, 2, 3, 4)
```

**重塑 Coord**：

虽然 CuTe 没有直接的 reshape 函数，但可以通过组合操作实现：

```cpp
// 将 1D Coord 转换为 2D
auto linear = _37{};
auto shape = make_shape(_8{}, _5{});

auto row = linear / get<1>(shape);
auto col = linear % get<1>(shape);
auto coord_2d = make_coord(row, col);
```

**反向操作**：

```cpp
// 将 2D Coord 转换为 1D
auto coord = make_coord(_7{}, _2{});
auto shape = make_shape(_8{}, _5{});

auto linear = get<0>(coord) * get<1>(shape) + get<1>(coord);
// 结果：7 * 5 + 2 = 37
```

## 2.4 IntTuple：Coord 的理论基础

在深入 Coord 的类型系统之前，我们需要理解 **IntTuple** 这个基础概念。IntTuple 是 CuTe 类型系统的核心，它是 Coord、Shape、Stride 等所有抽象的理论基础。

### 2.4.1 IntTuple 的递归定义

IntTuple 是一个递归定义的概念：

**定义**：IntTuple 是以下两者之一：
1. 一个整数（静态或动态）
2. 一个 IntTuple 的 tuple

这个递归定义允许我们构建任意复杂的层次化结构。

**示例**：

```cpp
// 层次 0：单个整数
int a = 5;              // IntTuple
Int<3> b = _3{};        // IntTuple

// 层次 1：整数的 tuple
auto c = make_tuple(2, 3);                    // IntTuple
auto d = make_tuple(_2{}, _3{});              // IntTuple

// 层次 2：包含 tuple 的 tuple
auto e = make_tuple(
    make_tuple(2, 3),
    4
);  // IntTuple

// 层次 3：更深的嵌套
auto f = make_tuple(
    make_tuple(
        make_tuple(1, 2),
        3
    ),
    4
);  // IntTuple
```

### 2.4.2 IntTuple 的核心操作

CuTe 为 IntTuple 定义了四个核心操作：

**1. rank(IntTuple)：秩（维度数）**

`rank` 返回 IntTuple 的元素个数：

```cpp
// 单个整数的 rank 是 1
auto a = 5;
constexpr int r1 = rank(a);  // 1

// tuple 的 rank 是元素个数
auto b = make_tuple(2, 3, 4);
constexpr int r2 = rank(b);  // 3

// 嵌套 tuple 的 rank 是外层元素个数
auto c = make_tuple(
    make_tuple(2, 3),
    4
);
constexpr int r3 = rank(c);  // 2（外层有 2 个元素）
```

**2. depth(IntTuple)：深度（嵌套层数）**

`depth` 返回 IntTuple 的嵌套层数：

```cpp
// 单个整数的 depth 是 0
auto a = 5;
constexpr int d1 = depth(a);  // 0

// 整数 tuple 的 depth 是 1
auto b = make_tuple(2, 3, 4);
constexpr int d2 = depth(b);  // 1

// 嵌套 tuple 的 depth 是最大嵌套层数
auto c = make_tuple(
    make_tuple(2, 3),
    4
);
constexpr int d3 = depth(c);  // 2

auto d = make_tuple(
    make_tuple(
        make_tuple(1, 2),
        3
    ),
    4
);
constexpr int d4 = depth(d);  // 3
```

**3. size(IntTuple)：总大小（所有元素的乘积）**

`size` 返回 IntTuple 中所有整数的乘积：

```cpp
// 单个整数的 size 就是它自己
auto a = 5;
constexpr int s1 = size(a);  // 5

// tuple 的 size 是所有元素的乘积
auto b = make_tuple(2, 3, 4);
constexpr int s2 = size(b);  // 2 * 3 * 4 = 24

// 嵌套 tuple 的 size 是所有整数的乘积
auto c = make_tuple(
    make_tuple(2, 3),
    4
);
constexpr int s3 = size(c);  // 2 * 3 * 4 = 24

// 无论如何嵌套，size 都是所有整数的乘积
auto d = make_tuple(
    make_tuple(
        make_tuple(2, 3),
        4
    ),
    5
);
constexpr int s4 = size(d);  // 2 * 3 * 4 * 5 = 120
```

**4. get<N>(IntTuple)：访问第 N 个元素**

`get<N>` 返回 IntTuple 的第 N 个元素：

```cpp
auto a = make_tuple(2, 3, 4);
auto e0 = get<0>(a);  // 2
auto e1 = get<1>(a);  // 3
auto e2 = get<2>(a);  // 4

// 对于嵌套 tuple
auto b = make_tuple(
    make_tuple(2, 3),
    4
);
auto b0 = get<0>(b);  // make_tuple(2, 3)
auto b1 = get<1>(b);  // 4

// 可以链式访问
auto b00 = get<0>(get<0>(b));  // 2
auto b01 = get<1>(get<0>(b));  // 3
```

### 2.4.3 rank vs depth：关键区别

理解 `rank` 和 `depth` 的区别对于掌握 CuTe 至关重要：

**rank**：
- 表示"有多少个维度"
- 只看外层有多少个元素
- 不关心内部结构

**depth**：
- 表示"嵌套有多深"
- 看最深的嵌套层数
- 反映层次化程度

**对比示例**：

```cpp
// 示例 1：扁平结构
auto flat = make_tuple(2, 3, 4, 5);
// rank = 4（4 个元素）
// depth = 1（只有一层 tuple）
// size = 120（2*3*4*5）

// 示例 2：一层嵌套
auto nested1 = make_tuple(
    make_tuple(2, 3),
    make_tuple(4, 5)
);
// rank = 2（外层 2 个元素）
// depth = 2（两层嵌套）
// size = 120（2*3*4*5）

// 示例 3：不对称嵌套
auto asymmetric = make_tuple(
    make_tuple(2, 3),
    4,
    make_tuple(5, 6)
);
// rank = 3（外层 3 个元素）
// depth = 2（最深 2 层）
// size = 720（2*3*4*5*6）

// 示例 4：深度嵌套
auto deep = make_tuple(
    make_tuple(
        make_tuple(2, 3),
        4
    ),
    5
);
// rank = 2（外层 2 个元素）
// depth = 3（三层嵌套）
// size = 120（2*3*4*5）
```

**关键观察**：
- 相同的 size 可以有不同的 rank 和 depth
- rank 和 depth 独立变化
- 嵌套结构不改变 size，但改变 rank 和 depth

### 2.4.4 IntTuple 在 CuTe 中的应用

IntTuple 是 CuTe 中多个概念的基础：

**1. Coord 是 IntTuple**

```cpp
// 所有这些都是 IntTuple，因此都是有效的 Coord
auto c1 = 5;                              // IntTuple, Coord
auto c2 = make_coord(3, 7);               // IntTuple, Coord
auto c3 = make_coord(
    make_coord(2, 3),
    make_coord(5, 7)
);  // IntTuple, Coord
```

**2. Shape 是 IntTuple**

```cpp
// 所有这些都是 IntTuple，因此都是有效的 Shape
auto s1 = _32{};                          // IntTuple, Shape
auto s2 = make_shape(_16{}, _32{});       // IntTuple, Shape
auto s3 = make_shape(
    make_shape(_4{}, _4{}),
    make_shape(_16{}, _16{})
);  // IntTuple, Shape
```

**3. Stride 是 IntTuple**

```cpp
// Stride 也是 IntTuple
auto stride1 = _1{};                      // IntTuple, Stride
auto stride2 = make_stride(_32{}, _1{}); // IntTuple, Stride
```

**统一的操作**：

因为 Coord、Shape、Stride 都是 IntTuple，所以它们都支持相同的操作：

```cpp
auto coord = make_coord(_3{}, _5{});
auto shape = make_shape(_16{}, _32{});
auto stride = make_stride(_32{}, _1{});

// 所有这些操作都有效
constexpr int coord_rank = rank(coord);    // 2
constexpr int shape_rank = rank(shape);    // 2
constexpr int stride_rank = rank(stride);  // 2

constexpr int coord_size = size(coord);    // 15
constexpr int shape_size = size(shape);    // 512
constexpr int stride_size = size(stride);  // 32

constexpr int coord_depth = depth(coord);  // 1
constexpr int shape_depth = depth(shape);  // 1
constexpr int stride_depth = depth(stride);// 1
```

### 2.4.5 IntTuple 的实现原理

理解 IntTuple 的实现有助于我们更好地使用它：

**简化的实现**：

```cpp
// 基础情况：单个整数
template <class T>
concept IntTuple = is_integral<T>::value;

// 递归情况：tuple of IntTuples
template <class... Ts>
concept IntTuple = (IntTuple<Ts> && ...);

// rank 的实现
template <class T>
constexpr int rank(T const&) {
    if constexpr (is_tuple<T>::value) {
        return tuple_size<T>::value;
    } else {
        return 1;
    }
}

// depth 的实现
template <class T>
constexpr int depth(T const&) {
    if constexpr (is_tuple<T>::value) {
        return 1 + max(depth(get<Is>(t))...);
    } else {
        return 0;
    }
}

// size 的实现
template <class T>
constexpr auto size(T const& t) {
    if constexpr (is_tuple<T>::value) {
        return (size(get<0>(t)) * ... * size(get<Is>(t)));
    } else {
        return t;
    }
}
```

**关键点**：
- IntTuple 的操作都是递归定义的
- 编译器会在编译期展开所有递归
- 对于静态 IntTuple，所有计算都在编译期完成

## 2.5 坐标映射：idx2crd 和 crd2idx

在多维数组编程中，我们经常需要在线性索引和多维坐标之间转换。CuTe 提供了 `idx2crd` 和 `crd2idx` 两个核心函数来完成这些转换。

### 2.5.1 Colexicographical Order（列字典序）

在理解坐标映射之前，我们需要了解 CuTe 使用的索引顺序：**colexicographical order**（列字典序，也称为从右到左的字典序）。

**什么是 Colexicographical Order？**

对于一个 Shape `(M, N)`，colexicographical order 意味着：
- 最右边的维度变化最快
- 最左边的维度变化最慢

这与 C/C++ 的行主序数组一致。

**示例：Shape (3, 4)**

```cpp
auto shape = make_shape(_3{}, _4{});

// Colexicographical order 的遍历顺序：
// (0,0), (0,1), (0,2), (0,3),  // 第一行，列变化
// (1,0), (1,1), (1,2), (1,3),  // 第二行，列变化
// (2,0), (2,1), (2,2), (2,3)   // 第三行，列变化

// 对应的线性索引：
// 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
```

### 2.5.2 idx2crd：从线性索引到多维坐标

`idx2crd` 函数将线性索引转换为多维坐标。

**示例**：

```cpp
auto shape = make_shape(_3{}, _4{});

// 线性索引 5 -> 坐标 (1, 1)
auto c5 = idx2crd(5, shape);
// 计算：col = 5 % 4 = 1, row = 5 / 4 = 1
```

### 2.5.3 crd2idx：从多维坐标到线性索引

`crd2idx` 函数将多维坐标转换为线性索引，需要 Stride 参数。

**示例**：

```cpp
auto shape = make_shape(_3{}, _4{});
auto stride = make_stride(_4{}, _1{});  // 行主序

auto coord = make_coord(_1{}, _2{});
int idx = crd2idx(coord, shape, stride);
// 计算：idx = 1 * 4 + 2 * 1 = 6
```

## 2.6 Coord 的类型系统：编译期 vs 运行时

Coord 的类型系统是 CuTe 最强大的特性之一。理解编译期常量和运行时变量的区别，以及如何在它们之间做出选择，对于编写高效的 CuTe 代码至关重要。

### 2.6.1 编译期常量的深入理解

**什么是编译期常量？**

编译期常量是在编译时就确定值的常量。在 CuTe 中，使用 `_N{}` 语法创建的就是编译期常量：

```cpp
auto c = _5{};
// 类型：Int<5>
// 值：5（在编译期已知）
```

**编译期常量的实现**：

```cpp
template <int N>
struct Int {
    static constexpr int value = N;

    // 隐式转换为 int
    constexpr operator int() const { return N; }

    // 可以在 constexpr 上下文中使用
    constexpr int operator()() const { return N; }
};

// _5{} 是 Int<5>{} 的简写
inline constexpr Int<5> _5{};
```

**编译期常量的优势**：

1. **零运行时开销**：
   ```cpp
   auto coord = make_coord(_3{}, _5{});
   auto idx = get<0>(coord) * _32{} + get<1>(coord);
   // idx 的值在编译期就是 101
   // 生成的代码：mov r0, 101
   ```

2. **可用于模板参数**：
   ```cpp
   template <int N>
   void process();

   auto c = _16{};
   process<c>();  // OK：c 是编译期常量

   int x = 16;
   // process<x>();  // 错误：x 是运行时变量
   ```

3. **可用于 constexpr 上下文**：
   ```cpp
   constexpr auto coord = make_coord(_3{}, _5{});
   constexpr int x = get<0>(coord);  // OK

   int y = 3;
   auto coord2 = make_coord(y, 5);
   // constexpr int z = get<0>(coord2);  // 错误
   ```

4. **更好的编译器优化**：
   ```cpp
   // 编译期版本
   auto shape = make_shape(_32{}, _32{});
   for (int i = 0; i < size(shape); ++i) {
       // 编译器知道循环 1024 次，可以展开或向量化
   }

   // 运行时版本
   int n = 32;
   auto shape_rt = make_shape(n, n);
   for (int i = 0; i < size(shape_rt); ++i) {
       // 编译器不知道循环次数，优化受限
   }
   ```

### 2.4.2 运行时变量的使用场景

虽然编译期常量有很多优势，但运行时变量在某些场景下是必需的：

**场景 1：动态大小**

```cpp
// 从用户输入或配置文件读取
int m = read_config("matrix_rows");
int n = read_config("matrix_cols");
auto shape = make_shape(m, n);
```

**场景 2：依赖于运行时数据**

```cpp
__global__ void kernel(int* sizes) {
    int tid = threadIdx.x;
    int size = sizes[tid];  // 每个线程的大小不同
    auto coord = make_coord(tid, size);
}
```

**场景 3：灵活性需求**

```cpp
// 支持多种矩阵大小的通用 kernel
template <typename Shape>
__global__ void generic_kernel(float* data, Shape shape) {
    // shape 可以是静态的或动态的
}
```

### 2.4.3 混合使用：最佳实践

在实际应用中，通常会混合使用编译期常量和运行时变量：

**实践 1：固定维度，动态大小**

```cpp
// 批处理：batch size 可变，但每个样本的形状固定
int batch_size = get_batch_size();
auto shape = make_shape(
    batch_size,     // 运行时
    _224{},         // 编译期
    _224{},         // 编译期
    _3{}            // 编译期
);
```

**实践 2：部分维度编译期已知**

```cpp
// GEMM：M 和 N 可变，但 K 固定
int M = get_M(), N = get_N();
auto shape = make_shape(M, N, _32{});  // K = 32
```

**实践 3：使用模板参数传递编译期信息**

```cpp
template <int BlockSize>
__global__ void kernel() {
    auto tid = threadIdx.x + blockIdx.x * Int<BlockSize>{};
    // BlockSize 是编译期常量
}

// 启动
kernel<256><<<grid, 256>>>();
```

### 2.4.4 类型推导和 decltype

理解 Coord 的类型推导对于编写泛型代码很重要：

```cpp
// 推导编译期常量
auto c1 = make_coord(_3{}, _5{});
// 类型：Coord<Int<3>, Int<5>>

// 推导运行时变量
int x = 3, y = 5;
auto c2 = make_coord(x, y);
// 类型：Coord<int, int>

// 混合
auto c3 = make_coord(_3{}, y);
// 类型：Coord<Int<3>, int>

// 使用 decltype 获取类型
using CoordType1 = decltype(c1);
using CoordType2 = decltype(c2);

// 可以用于模板参数
template <typename Coord>
void process(Coord coord) {
    constexpr int rank = rank_v<Coord>;
    // ...
}
```

## 2.5 嵌套 Coord：表达层次化结构

嵌套 Coord 是 CuTe 表达复杂数据结构的关键特性。它允许我们自然地表达层次化的索引模式。

### 2.5.1 嵌套 Coord 的概念

嵌套 Coord 就是 Coord 的 Coord：

```cpp
// 简单的 2D Coord
auto simple = make_coord(_3{}, _5{});
// 结构：(3, 5)

// 嵌套的 Coord
auto nested = make_coord(
    make_coord(_2{}, _3{}),  // 外层第一个元素
    make_coord(_5{}, _7{})   // 外层第二个元素
);
// 结构：((2, 3), (5, 7))
```

**嵌套的层次**：

```cpp
// 两层嵌套
auto level2 = make_coord(
    make_coord(_1{}, _2{}),
    _3{}
);
// 结构：((1, 2), 3)

// 三层嵌套
auto level3 = make_coord(
    make_coord(
        make_coord(_1{}, _2{}),
        _3{}
    ),
    _4{}
);
// 结构：(((1, 2), 3), 4)
```

### 2.5.2 嵌套 Coord 的应用场景

**场景 1：分块矩阵**

```cpp
// 64×64 矩阵，分成 4×4 个 16×16 的块
// 访问第 (2, 3) 块中的第 (5, 7) 元素

auto block_coord = make_coord(_2{}, _3{});  // 块索引
auto elem_coord = make_coord(_5{}, _7{});   // 块内索引
auto hierarchical = make_coord(block_coord, elem_coord);

// 这个坐标清晰地表达了两层结构：
// - 外层：哪个块
// - 内层：块内哪个元素
```

**场景 2：GPU 线程层次**

```cpp
__global__ void kernel() {
    // GPU 的线程层次：grid -> block -> thread
    auto grid_coord = make_coord(blockIdx.y, blockIdx.x);
    auto block_coord = make_coord(threadIdx.y, threadIdx.x);
    auto thread_coord = make_coord(grid_coord, block_coord);

    // thread_coord 表达了完整的线程层次
}
```

**场景 3：多级缓存**

```cpp
// L2 cache -> L1 cache -> Register
auto l2_coord = make_coord(l2_set, l2_way);
auto l1_coord = make_coord(l1_set, l1_way);
auto reg_coord = make_coord(reg_bank, reg_idx);

auto cache_hierarchy = make_coord(
    make_coord(l2_coord, l1_coord),
    reg_coord
);
```

### 2.5.3 访问嵌套 Coord

**访问外层元素**：

```cpp
auto nested = make_coord(
    make_coord(_2{}, _3{}),
    make_coord(_5{}, _7{})
);

auto outer_0 = get<0>(nested);  // (2, 3)
auto outer_1 = get<1>(nested);  // (5, 7)
```

**访问内层元素**：

```cpp
// 方法 1：逐层访问
auto inner_00 = get<0>(get<0>(nested));  // 2
auto inner_01 = get<1>(get<0>(nested));  // 3
auto inner_10 = get<0>(get<1>(nested));  // 5
auto inner_11 = get<1>(get<1>(nested));  // 7

// 方法 2：使用中间变量
auto block = get<0>(nested);
auto block_row = get<0>(block);  // 2
auto block_col = get<1>(block);  // 3
```

**展平嵌套结构**：

```cpp
auto nested = make_coord(
    make_coord(_2{}, _3{}),
    make_coord(_5{}, _7{})
);

auto flattened = flatten(nested);
// 结果：(2, 3, 5, 7)

// 展平后可以用单层索引访问
auto val0 = get<0>(flattened);  // 2
auto val1 = get<1>(flattened);  // 3
auto val2 = get<2>(flattened);  // 5
auto val3 = get<3>(flattened);  // 7
```

### 2.5.4 嵌套 Coord 的实际应用

让我们通过一个完整的例子来展示嵌套 Coord 的威力：

**示例：分块 GEMM 的坐标系统**

```cpp
// GEMM: C = A * B
// 矩阵大小：M×K, K×N -> M×N
// 分块策略：
// - Threadblock tile: 128×128×32 (M, N, K)
// - Warp tile: 64×64×32
// - Thread tile: 8×8×1

template <int BM, int BN, int BK,  // Threadblock tile
          int WM, int WN, int WK,  // Warp tile
          int TM, int TN, int TK>  // Thread tile
__global__ void gemm_tiled() {
    // 1. Threadblock 坐标
    auto tb_coord = make_coord(blockIdx.y, blockIdx.x);

    // 2. Warp 坐标（在 threadblock 内）
    int warp_id = threadIdx.x / 32;
    int warp_row = warp_id / (BN / WN);
    int warp_col = warp_id % (BN / WN);
    auto warp_coord = make_coord(warp_row, warp_col);

    // 3. Thread 坐标（在 warp 内）
    int lane_id = threadIdx.x % 32;
    int thread_row = lane_id / (WN / TN);
    int thread_col = lane_id % (WN / TN);
    auto thread_coord = make_coord(thread_row, thread_col);

    // 4. 层次化坐标
    auto hierarchical_coord = make_coord(
        make_coord(tb_coord, warp_coord),
        thread_coord
    );
    // 结构：(((tb_y, tb_x), (warp_y, warp_x)), (thread_y, thread_x))

    // 这个坐标清晰地表达了三层 tiling 结构
}
```

## 2.8 调试工具：print 函数家族

在开发和调试 CuTe 代码时，能够清晰地查看 Coord、Shape 等对象的内容至关重要。CuTe 提供了一系列 `print` 函数来帮助我们。

### 2.8.1 print()：通用打印函数

`print()` 是最基本的打印函数，可以打印任何 CuTe 对象：

```cpp
auto coord = make_coord(_3{}, _5{});
print(coord);
// 输出：(3,5)

auto nested = make_coord(
    make_coord(_2{}, _3{}),
    make_coord(_5{}, _7{})
);
print(nested);
// 输出：((2,3),(5,7))
```

**打印 Shape**：

```cpp
auto shape = make_shape(_16{}, _32{});
print(shape);
// 输出：(16,32)

auto nested_shape = make_shape(
    make_shape(_4{}, _4{}),
    make_shape(_16{}, _16{})
);
print(nested_shape);
// 输出：((4,4),(16,16))
```

### 2.8.2 print_layout()：打印 Layout 信息

`print_layout()` 专门用于打印 Layout 的详细信息：

```cpp
auto layout = make_layout(
    make_shape(_16{}, _32{}),
    make_stride(_32{}, _1{})
);

print_layout(layout);
// 输出：
// (_16,_32):(_32,_1)
// 格式：Shape:Stride
```

**嵌套 Layout**：

```cpp
auto layout = make_layout(
    make_shape(
        make_shape(_4{}, _4{}),
        make_shape(_16{}, _16{})
    ),
    make_stride(
        make_stride(_1024{}, _16{}),
        make_stride(_64{}, _1{})
    )
);

print_layout(layout);
// 输出：
// ((_4,_4),(_16,_16)):((_1024,_16),(_64,_1))
```

### 2.8.3 print_tensor()：打印 Tensor 内容

`print_tensor()` 可以打印 Tensor 的实际数据：

```cpp
float data[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
auto layout = make_layout(
    make_shape(_3{}, _4{}),
    make_stride(_4{}, _1{})
);
auto tensor = make_tensor(data, layout);

print_tensor(tensor);
// 输出（格式化）：
//  0  1  2  3
//  4  5  6  7
//  8  9 10 11
```

### 2.8.4 调试最佳实践

**实践 1：在开发时频繁使用 print**

```cpp
// 开发新的 Layout 时
auto shape = make_shape(_16{}, _32{});
auto stride = make_stride(_32{}, _1{});
auto layout = make_layout(shape, stride);

// 立即打印验证
print("Shape: "); print(shape); print("\n");
print("Stride: "); print(stride); print("\n");
print("Layout: "); print_layout(layout); print("\n");
```

**实践 2：使用条件编译控制调试输出**

```cpp
#ifdef DEBUG_CUTE
#define CUTE_PRINT(x) do { print(#x " = "); print(x); print("\n"); } while(0)
#else
#define CUTE_PRINT(x) do {} while(0)
#endif

// 使用
auto coord = make_coord(_3{}, _5{});
CUTE_PRINT(coord);  // 只在 DEBUG_CUTE 定义时打印
```

**实践 3：在 kernel 中使用 print（需要注意）**

```cpp
__global__ void kernel() {
    auto coord = make_coord(threadIdx.x, threadIdx.y);

    // 只让第一个线程打印
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        print("Thread coord: ");
        print(coord);
        print("\n");
    }
}
```

**注意**：在 device 代码中使用 print 需要：
1. 使用 `printf` 而不是 `std::cout`
2. 限制打印的线程数量
3. 注意性能影响

### 2.8.5 print_latex()：生成 LaTeX 格式

对于文档和论文，`print_latex()` 可以生成 LaTeX 格式的输出：

```cpp
auto layout = make_layout(
    make_shape(_16{}, _32{}),
    make_stride(_32{}, _1{})
);

print_latex(layout);
// 输出 LaTeX 代码，可以直接用于论文
```

## 小结

在本节中，我们深入探讨了 Coord 的方方面面：

1. **Coord 的本质**：类型化的多维索引，支持编译期常量和运行时变量

2. **创建 Coord**：多种方式，包括 `make_coord()`、`_N{}`、从线程索引创建、嵌套创建等

3. **Coord 的操作**：算术运算、比较运算、访问操作、变换操作，都是类型安全的

4. **IntTuple 理论基础**：理解 rank、depth、size 的区别，掌握递归定义的概念

5. **坐标映射机制**：掌握 idx2crd 和 crd2idx 函数，理解 colexicographical order

6. **类型系统**：编译期常量 vs 运行时变量，理解它们的区别和使用场景

7. **嵌套 Coord**：表达层次化结构的强大工具，适用于分块矩阵、GPU 线程层次等场景

8. **调试工具**：使用 print 函数家族进行开发和调试

**关键要点**：
- Coord 是 IntTuple，支持递归定义和嵌套结构
- idx2crd 和 crd2idx 是坐标映射的核心函数
- 编译期常量实现零开销抽象
- print 函数是调试的重要工具

Coord 是 CuTe 的基石。掌握了 Coord，我们就可以开始学习 Shape，它与 Coord 配合使用，定义了多维数据的边界。

---

# 3. Shape（形状）深入解析

Shape 是 CuTe 中与 Coord 配对的概念。如果说 Coord 表示"在哪里"，那么 Shape 就表示"有多大"。理解 Shape 的工作原理对于描述多维数据结构至关重要。

## 3.1 Shape 的本质：多维空间的边界

### 3.1.1 Shape 的定义和作用

**Shape** 描述多维数据的大小，定义了每个维度的范围。它回答了以下问题：
- 这个数据结构有几个维度？
- 每个维度有多大？
- 总共有多少个元素？

```cpp
// 一维 Shape：一个长度为 32 的数组
auto s1 = _32{};
// 或
auto s1 = make_shape(_32{});

// 二维 Shape：16×32 的矩阵
auto s2 = make_shape(_16{}, _32{});

// 三维 Shape：2×3×4 的张量
auto s3 = make_shape(_2{}, _3{}, _4{});
```

**Shape 与 Coord 的关系**：

Shape 定义了有效 Coord 的范围。对于一个 Shape `s`，有效的 Coord `c` 必须满足：

```cpp
// 对于每个维度 i：
0 <= get<i>(c) < get<i>(s)
```

示例：

```cpp
auto shape = make_shape(_16{}, _32{});

// 有效的 Coord
auto c1 = make_coord(_0{}, _0{});    // OK: (0, 0)
auto c2 = make_coord(_15{}, _31{});  // OK: (15, 31)
auto c3 = make_coord(_5{}, _10{});   // OK: (5, 10)

// 无效的 Coord
auto c4 = make_coord(_16{}, _10{});  // 错误: 16 >= 16
auto c5 = make_coord(_5{}, _32{});   // 错误: 32 >= 32
auto c6 = make_coord(_-1{}, _10{});  // 错误: -1 < 0
```

### 3.1.2 Shape 的内部表示

与 Coord 类似，Shape 也是基于 `cute::tuple` 实现的：

```cpp
template <class... Ts>
using Shape = cute::tuple<Ts...>;
```

这意味着 Shape 和 Coord 在类型层面是相同的，但它们的语义不同：
- **Coord**：表示位置
- **Shape**：表示大小

```cpp
auto coord = make_coord(_3{}, _5{});
auto shape = make_shape(_16{}, _32{});

// 类型上，它们都是 tuple
// 但语义上，coord 是位置，shape 是大小
```

## 3.2 创建 Shape：静态、动态和混合

### 3.2.1 静态 Shape（编译期常量）

静态 Shape 的所有维度在编译期已知：

```cpp
// 一维
auto s1 = _32{};
auto s2 = make_shape(_32{});

// 二维
auto s3 = make_shape(_16{}, _32{});

// 三维
auto s4 = make_shape(_2{}, _3{}, _4{});

// 所有维度都是编译期常量
static_assert(get<0>(s3) == 16);
static_assert(get<1>(s3) == 32);
```

**静态 Shape 的优势**：

1. **编译期计算总大小**：
   ```cpp
   auto shape = make_shape(_16{}, _32{});
   constexpr int total = size(shape);  // 512，编译期计算
   ```

2. **编译期验证**：
   ```cpp
   template <typename Shape>
   void process(Shape shape) {
       static_assert(size(shape) == 512, "Shape must have 512 elements");
   }
   ```

3. **更好的优化**：
   ```cpp
   auto shape = make_shape(_16{}, _32{});
   for (int i = 0; i < size(shape); ++i) {
       // 编译器知道循环 512 次
   }
   ```

### 3.2.2 动态 Shape（运行时变量）

动态 Shape 的维度在运行时确定：

```cpp
int m = get_rows();
int n = get_cols();
auto shape = make_shape(m, n);

// 大小在运行时计算
int total = size(shape);  // m * n
```

**动态 Shape 的使用场景**：

1. **用户输入**：
   ```cpp
   int rows = read_input("rows");
   int cols = read_input("cols");
   auto shape = make_shape(rows, cols);
   ```

2. **配置文件**：
   ```cpp
   auto config = load_config();
   auto shape = make_shape(config.m, config.n, config.k);
   ```

3. **运行时决策**：
   ```cpp
   int batch_size = get_batch_size();
   auto shape = make_shape(batch_size, _224{}, _224{}, _3{});
   ```

### 3.2.3 混合 Shape

混合 Shape 结合了静态和动态维度：

```cpp
int batch_size = get_batch_size();
auto shape = make_shape(
    batch_size,  // 动态
    _224{},      // 静态
    _224{},      // 静态
    _3{}         // 静态
);

// 部分信息在编译期已知
constexpr int height = get<1>(shape);  // 224
constexpr int width = get<2>(shape);   // 224
constexpr int channels = get<3>(shape); // 3

// 总大小需要运行时计算
int total = size(shape);  // batch_size * 224 * 224 * 3
```

**混合 Shape 的优势**：

1. **灵活性 + 性能**：
   - 动态维度提供灵活性
   - 静态维度允许编译期优化

2. **部分编译期验证**：
   ```cpp
   template <typename Shape>
   void process_image(Shape shape) {
       // 可以验证静态维度
       static_assert(get<1>(shape) == 224);
       static_assert(get<2>(shape) == 224);
       static_assert(get<3>(shape) == 3);

       // 动态维度在运行时处理
       int batch = get<0>(shape);
   }
   ```

---



## 3.3 Shape 的核心操作

### 3.3.1 size()：计算总元素数

`size()` 函数返回 Shape 中所有元素的总数：

```cpp
// 一维
auto s1 = make_shape(_32{});
constexpr int size1 = size(s1);  // 32

// 二维
auto s2 = make_shape(_16{}, _32{});
constexpr int size2 = size(s2);  // 512

// 三维
auto s3 = make_shape(_2{}, _3{}, _4{});
constexpr int size3 = size(s3);  // 24

// 嵌套
auto s4 = make_shape(make_shape(_2{}, _3{}), _4{});
constexpr int size4 = size(s4);  // (2*3)*4 = 24
```

**实现原理**：

```cpp
// 简化的实现
template <class Shape>
constexpr auto size(Shape const& shape) {
    if constexpr (rank(shape) == 1) {
        return get<0>(shape);
    } else {
        return get<0>(shape) * size(drop<1>(shape));
    }
}
```

### 3.3.2 rank() 和 depth()：维度数 vs 嵌套深度

正如我们在 IntTuple 中讨论的，`rank` 和 `depth` 是两个不同的概念：

**rank()：维度数（外层元素个数）**

```cpp
auto s1 = make_shape(_32{});
constexpr int r1 = rank(s1);  // 1

auto s2 = make_shape(_16{}, _32{});
constexpr int r2 = rank(s2);  // 2

auto s3 = make_shape(_2{}, _3{}, _4{});
constexpr int r3 = rank(s3);  // 3

// 嵌套 Shape 的 rank 是外层元素个数
auto s4 = make_shape(
    make_shape(_4{}, _4{}),
    make_shape(_16{}, _16{})
);
constexpr int r4 = rank(s4);  // 2（外层有 2 个元素）
```

**depth()：嵌套深度（最大嵌套层数）**

```cpp
auto s1 = make_shape(_32{});
constexpr int d1 = depth(s1);  // 0（单个整数）

auto s2 = make_shape(_16{}, _32{});
constexpr int d2 = depth(s2);  // 1（一层 tuple）

auto s3 = make_shape(
    make_shape(_4{}, _4{}),
    make_shape(_16{}, _16{})
);
constexpr int d3 = depth(s3);  // 2（两层嵌套）

auto s4 = make_shape(
    make_shape(
        make_shape(_2{}, _2{}),
        _4{}
    ),
    _8{}
);
constexpr int d4 = depth(s4);  // 3（三层嵌套）
```

**rank vs depth 的实际意义**：

```cpp
// 示例：分块矩阵
auto shape = make_shape(
    make_shape(_4{}, _4{}),    // 块网格：4×4
    make_shape(_16{}, _16{})   // 每个块：16×16
);

// rank = 2：有两个"维度"（块网格和块内）
// depth = 2：有两层嵌套
// size = 4*4*16*16 = 4096：总共 4096 个元素

// 如果展平：
auto flat = flatten(shape);
// rank = 4：(4, 4, 16, 16)
// depth = 1：只有一层 tuple
// size = 4096：总元素数不变
```

**何时使用 rank vs depth**：

- **rank**：当你关心"有多少个逻辑维度"时
  - 例如：2D 矩阵的 rank 是 2
  - 例如：分块矩阵的 rank 可能是 2（块级别）或 4（展平后）

- **depth**：当你关心"嵌套有多深"时
  - 例如：判断是否需要递归处理
  - 例如：确定需要多少层循环

### 3.3.3 cosize()：互补大小

`cosize<N>()` 计算除第 N 维外其他维度的乘积。这个函数在计算步长时非常有用。

**基本用法**：

```cpp
auto shape = make_shape(_2{}, _3{}, _4{});

constexpr int cosize0 = cosize<0>(shape);  // 3*4 = 12
constexpr int cosize1 = cosize<1>(shape);  // 2*4 = 8
constexpr int cosize2 = cosize<2>(shape);  // 2*3 = 6
```

**数学定义**：

对于 Shape `(s0, s1, ..., sn-1)`，`cosize<i>` 定义为：

```
cosize<i> = s0 * s1 * ... * s(i-1) * s(i+1) * ... * s(n-1)
```

即除了第 i 维外，所有维度的乘积。

**与 size 的关系**：

```cpp
auto shape = make_shape(_2{}, _3{}, _4{});

// size = 所有维度的乘积
constexpr int total = size(shape);  // 2*3*4 = 24

// cosize<i> * shape[i] = size
constexpr int check0 = cosize<0>(shape) * get<0>(shape);  // 12*2 = 24
constexpr int check1 = cosize<1>(shape) * get<1>(shape);  // 8*3 = 24
constexpr int check2 = cosize<2>(shape) * get<2>(shape);  // 6*4 = 24

static_assert(check0 == total);
static_assert(check1 == total);
static_assert(check2 == total);
```

**实际应用：计算 compact stride**：

`cosize` 最常见的用途是计算 compact（紧凑）stride：

```cpp
auto shape = make_shape(_2{}, _3{}, _4{});

// 行主序（colexicographical）stride
auto stride_row = make_stride(
    cosize<0>(shape),  // 12（跳过 3*4 个元素到下一个第 0 维）
    cosize<1>(shape),  // 4（跳过 4 个元素到下一个第 1 维）
    _1{}               // 1（连续）
);
// 结果：(12, 4, 1)

// 列主序（lexicographical）stride
auto stride_col = make_stride(
    _1{},              // 1（连续）
    get<0>(shape),     // 2
    get<0>(shape) * get<1>(shape)  // 6
);
// 结果：(1, 2, 6)
```

**嵌套 Shape 的 cosize**：

对于嵌套 Shape，`cosize` 的计算更复杂：

```cpp
auto shape = make_shape(
    make_shape(_2{}, _3{}),
    make_shape(_4{}, _5{})
);

// cosize<0> = size(get<1>(shape)) = 4*5 = 20
constexpr int cosize0 = cosize<0>(shape);  // 20

// cosize<1> = size(get<0>(shape)) = 2*3 = 6
constexpr int cosize1 = cosize<1>(shape);  // 6

// 验证
constexpr int total = size(shape);  // 2*3*4*5 = 120
static_assert(cosize0 * size(get<0>(shape)) == total);  // 20*6 = 120
static_assert(cosize1 * size(get<1>(shape)) == total);  // 6*20 = 120
```

**cosize 的实现原理**：

```cpp
// 简化的实现
template <int I, class Shape>
constexpr auto cosize(Shape const& shape) {
    if constexpr (I == 0) {
        return size(drop<1>(shape));
    } else if constexpr (I == rank(shape) - 1) {
        return size(take<rank(shape)-1>(shape));
    } else {
        return size(take<I>(shape)) * size(drop<I+1>(shape));
    }
}
```

### 3.3.4 compatible()：Shape 兼容性

`compatible` 是一个重要概念，用于判断两个 Shape 是否兼容。这在 Layout composition 等高级操作中至关重要。

**定义**：

Shape A 与 Shape B 兼容，当且仅当：
1. `size(A) == size(B)`（总大小相同）
2. A 的所有坐标都是 B 的有效坐标

**基本示例**：

```cpp
// 示例 1：相同 Shape 总是兼容
auto s1 = make_shape(_24{});
auto s2 = make_shape(_24{});
static_assert(compatible(s1, s2));  // ✓

// 示例 2：不同大小不兼容
auto s3 = make_shape(_24{});
auto s4 = make_shape(_32{});
static_assert(!compatible(s3, s4));  // ✗

// 示例 3：扁平 vs 嵌套（兼容）
auto flat = make_shape(_24{});
auto nested = make_shape(_4{}, _6{});
static_assert(compatible(flat, nested));  // ✓
// 因为：size(flat) = 24, size(nested) = 24
// 且 flat 的坐标 0-23 都是 nested 的有效坐标

// 示例 4：不同嵌套结构（兼容）
auto s5 = make_shape(_24{});
auto s6 = make_shape(
    make_shape(_2{}, _3{}),
    make_shape(_2{}, _2{})
);
static_assert(compatible(s5, s6));  // ✓
// 因为：size(s5) = 24, size(s6) = 2*3*2*2 = 24
```

**兼容性的方向性**：

compatible 不是对称的！`compatible(A, B)` 不一定意味着 `compatible(B, A)`。

```cpp
// 示例：方向性
auto s1 = make_shape(_24{});
auto s2 = make_shape(_4{}, _6{});

// s1 的坐标：0, 1, 2, ..., 23
// s2 的坐标：(0,0), (0,1), ..., (3,5)

static_assert(compatible(s1, s2));  // ✓
// s1 的所有坐标（0-23）都是 s2 的有效坐标

// 但是：
auto s3 = make_shape(_24{});
auto s4 = make_shape(make_shape(_4{}, _6{}));

static_assert(compatible(s3, s4));  // ✓
// s3 的坐标 0-23 都是 s4 的有效坐标

static_assert(!compatible(s4, s3));  // ✗
// s4 的坐标是 (0), (1), ..., (23)
// 但 s3 期望的是 0, 1, ..., 23（不是 tuple）
```

**实际应用**：

```cpp
// 应用 1：验证 Layout composition 的前提条件
auto layout_a = make_layout(make_shape(_6{}, _2{}));
auto layout_b = make_layout(make_shape(_4{}, _3{}));

// composition(layout_a, layout_b) 要求：
// compatible(shape(layout_b), shape(layout_a))
static_assert(compatible(shape(layout_b), shape(layout_a)));
// 因为 size(layout_b) = 12, size(layout_a) = 12

// 应用 2：验证坐标是否有效
template <typename Shape, typename Coord>
bool is_valid_coord(Shape const& shape, Coord const& coord) {
    // 简化版：检查 coord 是否在 shape 范围内
    return compatible(make_shape(coord), shape);
}
```

**兼容性的数学定义**：

对于 Shape A 和 Shape B，`compatible(A, B)` 成立当且仅当：

```
size(A) == size(B)
∧
∀i ∈ [0, size(A)), idx2crd(i, A) 是 B 的有效坐标
```

**常见兼容模式**：

```cpp
// 模式 1：整数与任何相同大小的 Shape 兼容
auto s1 = _24{};
auto s2 = make_shape(_4{}, _6{});
auto s3 = make_shape(make_shape(_2{}, _3{}), _4{});
static_assert(compatible(s1, s2));  // ✓
static_assert(compatible(s1, s3));  // ✓

// 模式 2：扁平 Shape 与嵌套 Shape 兼容（如果大小相同）
auto flat = make_shape(_2{}, _3{}, _4{});
auto nested = make_shape(
    make_shape(_2{}, _3{}),
    _4{}
);
static_assert(compatible(flat, nested));  // ✓

// 模式 3：不同嵌套结构可能兼容
auto s4 = make_shape(make_shape(_2{}, _3{}), _4{});
auto s5 = make_shape(_2{}, make_shape(_3{}, _4{}));
static_assert(compatible(s4, s5));  // ✓
// 因为都是 size = 24，且坐标集合相同
```

### 3.3.5 coalesce()：Shape 简化

`coalesce` 是一个"简化"操作，它可以减少 Shape 的模式数量，同时保持作为函数的等价性。

**基本概念**：

coalesce 尝试合并相邻的模式，使 Shape 更简单：

```cpp
// 示例 1：合并连续模式
auto s1 = make_shape(_2{}, _4{});
auto s2 = coalesce(s1);
// 结果：_8{}
// 因为 2*4 = 8，且是连续的

// 示例 2：无法合并的情况
auto s3 = make_shape(_2{}, _3{});
auto s4 = coalesce(s3);
// 结果：(_2, _3)
// 无法进一步简化
```

**coalesce 的规则**：

对于两个相邻的模式 `s0:d0` 和 `s1:d1`，可以合并的条件：

1. **忽略 size-1 模式**：
   ```cpp
   auto s = make_shape(_5{}, _1{}, _3{});
   auto r = coalesce(s);
   // 结果：(_5, _3)
   // size-1 的模式被忽略
   ```

2. **合并连续模式**：
   ```cpp
   // 如果 d1 == s0 * d0，则可以合并
   // 示例：(2:1, 4:2) => 8:1
   ```

**实际示例**：

```cpp
// 示例 1：嵌套 Shape 的 coalesce
auto s1 = make_shape(
    make_shape(_2{}, _1{}),
    make_shape(_1{}, _6{})
);
auto r1 = coalesce(s1);
// 结果：_12{}
// 步骤：
// 1. 展平：(_2, _1, _1, _6)
// 2. 忽略 size-1：(_2, _6)
// 3. 合并（如果可能）：_12{}

// 示例 2：部分 coalesce
auto s2 = make_shape(_2{}, _3{}, _4{});
auto r2 = coalesce(s2);
// 结果可能是：(_2, _12) 或 (_6, _4) 或 _24{}
// 取决于 stride（这里假设是 compact）

// 示例 3：by-mode coalesce
auto s3 = make_shape(
    make_shape(_2{}, _1{}, _6{}),
    make_shape(_3{}, _4{})
);
auto r3 = coalesce(s3, make_shape(_1{}, _1{}));
// 结果：(_12, _12)
// 对每个外层模式分别 coalesce
```

**coalesce 的保证**：

```cpp
// 后置条件：
// 1. size(coalesce(s)) == size(s)
// 2. depth(coalesce(s)) <= 1
// 3. ∀i, coalesce(s)(i) == s(i)
```

**何时使用 coalesce**：

1. **简化 Shape**：减少模式数量，提高效率
2. **规范化**：将不同表示的相同 Shape 统一
3. **优化**：减少运行时计算

```cpp
// 示例：优化前后对比
auto shape_before = make_shape(
    make_shape(_2{}, _2{}),
    make_shape(_2{}, _2{})
);
// rank = 2, depth = 2

auto shape_after = coalesce(shape_before);
// rank = 1, depth = 0
// 结果：_16{}

// 使用时的性能差异：
// before: 需要处理嵌套结构
// after: 直接访问，更快
```

## 3.4 嵌套 Shape：层次化数据结构

嵌套 Shape 用于表达层次化的数据组织：

```cpp
// 64×64 矩阵，分成 4×4 个 16×16 的块
auto tile_shape = make_shape(_16{}, _16{});
auto grid_shape = make_shape(_4{}, _4{});
auto matrix_shape = make_shape(grid_shape, tile_shape);

// 总大小
constexpr int total = size(matrix_shape);  // (4*4)*(16*16) = 4096

// 外层秩
constexpr int outer_rank = rank(matrix_shape);  // 2

// 内层大小
constexpr int tile_size = size(get<1>(matrix_shape));  // 256
```

### 3.4.1 flatten()：展平嵌套 Shape

`flatten` 操作将嵌套的 Shape 展平为单层 Shape：

```cpp
// 示例 1：基本 flatten
auto nested = make_shape(
    make_shape(_2{}, _3{}),
    make_shape(_4{}, _5{})
);
auto flat = flatten(nested);
// 结果：(_2, _3, _4, _5)

// 示例 2：深度嵌套
auto deep = make_shape(
    make_shape(
        make_shape(_2{}, _3{}),
        _4{}
    ),
    _5{}
);
auto flat2 = flatten(deep);
// 结果：(_2, _3, _4, _5)

// 示例 3：flatten 保持 size
static_assert(size(nested) == size(flat));  // ✓
static_assert(size(deep) == size(flat2));   // ✓
```

**flatten vs coalesce**：

```cpp
auto shape = make_shape(
    make_shape(_2{}, _3{}),
    make_shape(_4{}, _5{})
);

// flatten：展平结构，保持所有模式
auto f = flatten(shape);
// 结果：(_2, _3, _4, _5)
// rank = 4, depth = 1

// coalesce：简化，可能合并模式
auto c = coalesce(shape);
// 结果：_120{}（如果是 compact）
// rank = 1, depth = 0

// flatten 然后 coalesce
auto fc = coalesce(flatten(shape));
// 结果：_120{}
// 等价于 coalesce(shape)
```

**实际应用**：

```cpp
// 应用 1：将层次化 Shape 转换为扁平 Shape
auto tiled = make_shape(
    make_shape(_4{}, _4{}),  // 块网格
    make_shape(_16{}, _16{}) // 每个块
);
auto linear = flatten(tiled);
// 结果：(_4, _4, _16, _16)
// 可以用于逐维度迭代

// 应用 2：与 group 配合使用
auto flat = make_shape(_2{}, _3{}, _4{}, _5{});
auto grouped = group<0, 2>(flat);
// 结果：((_2, _3), _4, _5)

auto reflat = flatten(grouped);
// 结果：(_2, _3, _4, _5)
// 恢复原始结构
```

## 小结

Shape 定义了多维数据的边界和大小，与 Coord 配合使用：

**基础概念**：
- **静态 Shape**：编译期优化，零开销抽象
- **动态 Shape**：运行时灵活性
- **混合 Shape**：兼顾两者优势

**核心操作**：
- **size()**：计算总元素数（所有维度的乘积）
- **rank()**：获取维度数（外层元素个数）
- **depth()**：获取嵌套深度（最大嵌套层数）
- **cosize()**：计算互补大小（除某维外的乘积）
- **compatible()**：判断 Shape 兼容性
- **coalesce()**：简化 Shape，减少模式数量

**高级特性**：
- **嵌套 Shape**：表达层次化数据结构
- **flatten()**：展平嵌套 Shape
- **by-mode 操作**：对每个模式分别应用操作

**关键要点**：
- Shape 是 IntTuple，支持递归定义
- rank 和 depth 是不同的概念
- compatible 是方向性的（不对称）
- coalesce 和 flatten 有不同的用途
- by-mode 操作保持语义

---

# 4. Coord 和 Shape 的协同

Coord 和 Shape 必须协同工作才能实现安全、高效的多维索引。

## 4.1 边界检查

```cpp
auto shape = make_shape(_16{}, _32{});
auto coord = make_coord(_5{}, _10{});

// 编译期检查（静态）
static_assert(get<0>(coord) < get<0>(shape));
static_assert(get<1>(coord) < get<1>(shape));

// 运行时检查（动态）
bool valid = elem_less(coord, shape);
```

## 4.2 坐标到线性索引的转换

```cpp
// 行主序
auto shape = make_shape(_16{}, _32{});
auto stride = make_stride(_32{}, _1{});
auto coord = make_coord(_3{}, _5{});

int idx = get<0>(coord) * get<0>(stride) + 
          get<1>(coord) * get<1>(stride);
// = 3*32 + 5 = 101
```

## 4.3 多维迭代

```cpp
auto shape = make_shape(_4{}, _8{});

// 方法1：线性迭代
for (int i = 0; i < size(shape); ++i) {
    auto coord = idx2crd(i, shape);
    // 处理 coord
}

// 方法2：嵌套循环
for (int i = 0; i < get<0>(shape); ++i) {
    for (int j = 0; j < get<1>(shape); ++j) {
        auto coord = make_coord(i, j);
        // 处理 coord
    }
}
```

## 4.4 By-Mode 操作模式

CuTe 中有一个重要的设计模式：**by-mode 操作**。许多操作都有两个版本：
1. **全局版本**：将整个 Shape/Coord 视为一维
2. **by-mode 版本**：对每个模式分别应用操作

### 4.4.1 什么是 By-Mode 操作

By-mode 操作是指对 Shape 或 Coord 的每个模式分别应用某个操作，而不是将其视为整体。

**示例：coalesce**

```cpp
auto shape = make_shape(
    make_shape(_2{}, _1{}, _6{}),
    make_shape(_3{}, _4{})
);

// 全局 coalesce：将整个 shape 视为一维
auto global = coalesce(shape);
// 结果：_144{} 或类似的简化形式

// by-mode coalesce：对每个外层模式分别 coalesce
auto by_mode = coalesce(shape, make_shape(_1{}, _1{}));
// 结果：(_12, _12)
// 等价于：
auto same = make_shape(
    coalesce(get<0>(shape)),  // _12{}
    coalesce(get<1>(shape))   // _12{}
);
```

### 4.4.2 By-Mode 操作的通用模式

by-mode 操作通常接受一个额外的参数（称为 "profile" 或 "tiler"）来指定如何分组：

```cpp
// 通用形式：
operation(data, profile)

// 其中 profile 的结构决定了如何分组：
// - 如果 profile 是整数：对整个 data 应用操作
// - 如果 profile 是 tuple：递归地对每个模式应用操作
```

**示例：composition**

```cpp
auto layout_a = make_layout(
    make_shape(_12{}, make_shape(_4{}, _8{}))
);

// 全局 composition：将 layout_a 视为一维
auto tiler1 = make_shape(_16{});
auto result1 = composition(layout_a, tiler1);
// 对整个 layout 应用 16:1

// by-mode composition：对每个模式分别应用
auto tiler2 = make_tile(
    Layout<_3, _4>{},  // 对 mode-0 应用 3:4
    Layout<_8, _2>{}   // 对 mode-1 应用 8:2
);
auto result2 = composition(layout_a, tiler2);
// 等价于：
auto same2 = make_layout(
    composition(layout<0>(layout_a), get<0>(tiler2)),
    composition(layout<1>(layout_a), get<1>(tiler2))
);
```

### 4.4.3 为什么 By-Mode 操作重要

**1. 保持语义**

by-mode 操作保持了每个模式的语义：

```cpp
// 2D 矩阵：行和列
auto matrix = make_shape(_16{}, _32{});

// 全局操作：失去了行/列的语义
auto flat = coalesce(matrix);  // _512{}

// by-mode 操作：保持行/列的语义
auto tiled = composition(matrix, make_tile(_4{}, _8{}));
// 结果仍然是 2D，保持了行/列的概念
```

**2. 灵活的分块**

by-mode 操作允许对不同维度应用不同的分块策略：

```cpp
auto shape = make_shape(_64{}, _128{});

// 对行分块为 4×16，对列分块为 8×16
auto tiler = make_tile(
    make_shape(_4{}, _16{}),  // 行的分块
    make_shape(_8{}, _16{})   // 列的分块
);

auto tiled = composition(shape, tiler);
// 结果：((_4, _16), (_8, _16))
// 保持了行/列的独立性
```

**3. 层次化处理**

by-mode 操作支持层次化的数据处理：

```cpp
// 分块矩阵
auto shape = make_shape(
    make_shape(_4{}, _4{}),   // 块网格
    make_shape(_16{}, _16{})  // 每个块
);

// 对块网格和块内分别应用操作
auto tiler = make_tile(
    make_shape(_2{}, _2{}),   // 块网格的分块
    make_shape(_8{}, _8{})    // 块内的分块
);

auto result = composition(shape, tiler);
// 保持了两层结构
```

### 4.4.4 常见的 By-Mode 操作

CuTe 中许多操作都支持 by-mode 版本：

**1. coalesce**

```cpp
// 全局
auto r1 = coalesce(shape);

// by-mode
auto r2 = coalesce(shape, profile);
```

**2. composition**

```cpp
// 全局（将 shape 视为一维）
auto r1 = composition(layout, single_tiler);

// by-mode（对每个模式分别应用）
auto r2 = composition(layout, multi_tiler);
```

**3. logical_divide**

```cpp
// 全局
auto r1 = logical_divide(layout, single_tiler);

// by-mode（zipped_divide, tiled_divide 等）
auto r2 = zipped_divide(layout, multi_tiler);
```

**4. logical_product**

```cpp
// 全局
auto r1 = logical_product(layout, single_tiler);

// by-mode（blocked_product, raked_product 等）
auto r2 = blocked_product(layout, multi_tiler);
```

### 4.4.5 实际应用示例

**示例 1：矩阵分块**

```cpp
// 16×32 矩阵
auto matrix = make_shape(_16{}, _32{});

// 分成 4×8 的块
auto tile_shape = make_shape(_4{}, _8{});

// by-mode composition
auto tiled = composition(matrix, tile_shape);
// 结果：(_4, _8)
// 这是一个 4×8 的子矩阵

// 如果想要所有块的布局，需要 divide
auto divided = logical_divide(matrix, tile_shape);
// 结果：((_4, _8), (_4, _4))
// 第一个模式是块，第二个模式是块的布局
```

**示例 2：线程分配**

```cpp
// 256 个线程
auto threads = make_shape(_256{});

// 分成 8×32 的 2D 布局
auto thread_layout = make_shape(_8{}, _32{});

// 将线程映射到 2D 布局
auto mapped = composition(threads, thread_layout);
// 每个线程现在有一个 2D 坐标
```

## 4.5 展望：Layout Algebra

虽然本章重点是 Coord 和 Shape，但理解它们如何参与更高级的 Layout 操作对于深入学习 CuTe 很有帮助。

### 4.5.1 Layout = Shape + Stride

Layout 是 Shape 和 Stride 的组合：

```cpp
// Layout 的定义
Layout<Shape, Stride>

// 创建 Layout
auto layout = make_layout(
    make_shape(_16{}, _32{}),   // Shape
    make_stride(_32{}, _1{})    // Stride
);

// Layout 是从坐标到索引的映射
auto coord = make_coord(_3{}, _5{});
int idx = layout(coord);  // 3*32 + 5*1 = 101
```

### 4.5.2 Composition：Layout 的函数组合

composition 是 Layout Algebra 的核心操作：

```cpp
// R = A ∘ B
// R(c) = A(B(c))

auto layout_a = make_layout(
    make_shape(_6{}, _2{}),
    make_stride(_8{}, _2{})
);

auto layout_b = make_layout(
    make_shape(_4{}, _3{}),
    make_stride(_3{}, _1{})
);

auto result = composition(layout_a, layout_b);
// result 是一个新的 Layout
// result(c) = layout_a(layout_b(c))
```

**composition 的应用**：

1. **重塑 Layout**：将一维 Layout 重塑为二维
2. **提取子 Layout**：从大 Layout 中提取一部分
3. **重排元素**：改变元素的访问顺序

### 4.5.3 Complement：找到"剩余"元素

complement 操作找到 Layout 中未被访问的元素：

```cpp
// 示例：4:1 在大小为 24 的空间中
auto layout = make_layout(make_shape(_4{}), make_stride(_1{}));
auto comp = complement(layout, 24);
// comp = 6:4
// 意思是：layout 访问了 0,1,2,3
//         complement 访问了 4,8,12,16,20,24

// 组合起来：
auto combined = make_layout(layout, comp);
// combined = (4,6):(1,4)
// cosize(combined) = 24
```

**complement 的应用**：

1. **完成 Layout**：找到未被覆盖的元素
2. **分块**：与 composition 配合实现分块
3. **重复模式**：描述 Layout 的重复结构

### 4.5.4 Division 和 Product：分块和重复

**Division（logical_divide）**：将 Layout 分成块

```cpp
// 将 24 个元素分成 4 个一组
auto layout = make_layout(make_shape(_24{}));
auto tiler = make_layout(make_shape(_4{}));

auto divided = logical_divide(layout, tiler);
// 结果：(_4, _6):(_1, _4)
// 第一个模式：块内的 4 个元素
// 第二个模式：6 个块
```

**Product（logical_product）**：重复 Layout

```cpp
// 将 4 个元素重复 6 次
auto layout = make_layout(make_shape(_4{}));
auto repeater = make_layout(make_shape(_6{}));

auto product = logical_product(layout, repeater);
// 结果：(_4, _6):(_1, _4)
// 第一个模式：原始的 4 个元素
// 第二个模式：6 次重复
```

### 4.5.5 为什么这些操作重要

**1. 统一的抽象**

所有这些操作都基于"Layout 是函数"的抽象：
- composition：函数组合
- complement：函数的补集
- division：函数的分解
- product：函数的重复

**2. 可组合性**

这些操作可以组合使用，构建复杂的 Layout：

```cpp
// 复杂的分块策略
auto layout = /* 某个复杂的 Layout */;
auto tiler = /* 分块策略 */;

// 先分块
auto divided = logical_divide(layout, tiler);

// 再重排
auto rearranged = composition(divided, /* 重排策略 */);

// 最后提取子集
auto subset = composition(rearranged, /* 子集选择 */);
```

**3. 为 GEMM 等算法提供基础**

CUTLASS 的 GEMM 实现大量使用这些操作：
- 分块矩阵
- 分配线程
- 映射到 Tensor Core
- 处理边界情况

### 4.5.6 下一步学习

在掌握了 Coord 和 Shape 之后，下一步应该学习：

1. **Stride**：定义元素在内存中的布局
2. **Layout**：Shape + Stride 的完整抽象
3. **Layout Algebra**：composition、complement、divide、product
4. **Tensor**：Layout + 数据指针
5. **TiledCopy 和 TiledMMA**：高级的数据移动和计算模式

**推荐学习路径**：

```
Coord & Shape (本章)
    ↓
Stride & Layout
    ↓
Layout Algebra
    ↓
Tensor
    ↓
Algorithms (copy, fill, etc.)
    ↓
TiledCopy & TiledMMA
    ↓
GEMM Implementation
```

## 小结

Coord 和 Shape 的协同是 CuTe 的核心：
- **边界检查**：确保安全访问
- **索引转换**：从逻辑坐标到物理地址
- **多维迭代**：遍历所有元素
- **By-Mode 操作**：保持语义的灵活操作
- **Layout Algebra 预览**：为高级操作打下基础

---

# 5. 实战案例

## 5.1 矩阵转置

**传统 CUDA**：
```cuda
__global__ void transpose(const float* A, float* B, int M, int N) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M && j < N) {
        B[j*M + i] = A[i*N + j];
    }
}
```

**CuTe**：
```cpp
__global__ void transpose_cute(const float* A, float* B, int M, int N) {
    auto layout_A = make_layout(make_shape(M, N), make_stride(N, _1{}));
    auto layout_B = make_layout(make_shape(N, M), make_stride(M, _1{}));
    
    auto tensor_A = make_tensor(A, layout_A);
    auto tensor_B = make_tensor(B, layout_B);
    
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < M && j < N) {
        tensor_B(make_coord(j, i)) = tensor_A(make_coord(i, j));
    }
}
```

**优势**：
- 布局明确
- 易于修改
- 类型安全

## 5.2 分块矩阵访问

```cpp
// 定义层次化 Layout
auto layout = make_layout(
    make_shape(
        make_shape(_8{}, _8{}),    // 8×8 blocks
        make_shape(_16{}, _16{})   // 16×16 per block
    ),
    make_stride(
        make_stride(_2048{}, _16{}),
        make_stride(_128{}, _1{})
    )
);

// 使用层次化坐标访问
auto coord = make_coord(
    make_coord(block_y, block_x),
    make_coord(elem_y, elem_x)
);

float value = tensor(coord);
```

## 5.3 性能对比

CuTe 的抽象是零开销的：
- 生成的汇编代码与手写 CUDA 相同
- 编译期优化消除所有抽象
- 实际测试显示性能相当或更好

## 总结

本章深入探讨了 CuTe 的两个基础抽象：Coord 和 Shape。

**关键要点**：
1. **Coord**：类型化的多维索引，支持编译期常量和运行时变量
2. **Shape**：定义多维空间的边界，与 Coord 配合使用
3. **类型系统**：编译期计算实现零开销抽象
4. **嵌套结构**：表达层次化的数据组织
5. **实际应用**：简化复杂的 GPU 编程任务

**下一步**：
- 学习 Stride 和 Layout（第10章）
- 掌握 Tensor 操作（第11章）
- 应用于 CUTLASS 和 TMA（第12-13章）

通过掌握 Coord 和 Shape，您已经为深入学习 CuTe 打下了坚实的基础。

---

**参考资料**：
1. CUTLASS 官方文档：https://github.com/NVIDIA/cutlass
2. CuTe 设计文档：https://github.com/NVIDIA/cutlass/tree/main/media/docs/cute
3. CUDA C++ Programming Guide
4. 本章代码示例：chapters/09-cute-basics:-coord-and-shape/code/

**练习建议**：
1. 编译运行所有代码示例
2. 修改示例以支持不同的数据布局
3. 实现自己的多维索引 kernel
4. 对比 CuTe 和传统 CUDA 的性能

