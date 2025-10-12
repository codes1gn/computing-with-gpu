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

