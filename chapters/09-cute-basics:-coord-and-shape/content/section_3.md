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

