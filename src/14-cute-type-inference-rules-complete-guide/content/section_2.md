# 2. 深入类型推导规则

本节深入探讨 CuTe 中 Layout 和 Tensor 操作的类型推导规则，以及如何利用类型推导优化代码。

## 2.1 Layout 操作的类型推导

### Composition（组合）的类型推导

**组合操作的定义**：

Composition 将两个 Layout 组合在一起，第一个 Layout 的输出作为第二个 Layout 的输入。

```cpp
// 组合操作
auto layout_outer = make_layout(make_shape(Int<16>{}, Int<32>{}),
                                make_stride(Int<32>{}, Int<1>{}));

auto layout_inner = make_layout(make_shape(Int<4>{}, Int<4>{}),
                                make_stride(Int<4>{}, Int<1>{}));

auto composed = composition(layout_outer, layout_inner);
// 类型推导：
// - 输入：Coord<i, j>（inner 的坐标）
// - 中间：inner(i, j) → 线性索引 k
// - 输出：outer(k) → 最终索引
```

**类型推导规则**：

```cpp
// 规则：composition(outer, inner) 的类型
// Shape：inner 的 Shape
// Stride：根据 outer 和 inner 的 Stride 计算

// 示例
auto outer = make_layout(make_shape(Int<128>{}), make_stride(Int<1>{}));
auto inner = make_layout(make_shape(Int<4>{}, Int<32>{}),
                         make_stride(Int<32>{}, Int<1>{}));

auto comp = composition(outer, inner);
// Shape：<4, 32>（来自 inner）
// Stride：<32, 1>（来自 inner，因为 outer 是线性的）
```

### Partition（分区）的类型推导

**分区操作的定义**：

Partition 将一个 Layout 分割成多个子 Layout，常用于线程分区和 Tile 分区。

```cpp
// 分区操作
auto layout = make_layout(make_shape(Int<128>{}, Int<128>{}),
                          make_stride(Int<128>{}, Int<1>{}));

auto tile_shape = make_shape(Int<16>{}, Int<16>{});

auto partitioned = logical_divide(layout, tile_shape);
// 类型推导：
// - 外层：Tile 的数量 (8, 8)
// - 内层：每个 Tile 的大小 (16, 16)
// 最终 Shape：((16, 16), (8, 8))
```

**类型推导规则**：

```cpp
// logical_divide(layout, tile_shape) 的类型
// Shape：((tile_shape), (num_tiles))
// Stride：根据原 layout 的 Stride 计算

// 示例
auto layout = make_layout(make_shape(Int<128>{}, Int<64>{}),
                          make_stride(Int<64>{}, Int<1>{}));

auto tile = make_shape(Int<16>{}, Int<16>{});

auto divided = logical_divide(layout, tile);
// Shape：((16, 16), (8, 4))
//         ^^^^^^^^  ^^^^^^
//         Tile 大小  Tile 数量
```

### Tile（分块）的类型推导

**分块操作的定义**：

Tile 操作将 Layout 分成固定大小的块，类似于 Partition 但更简洁。

```cpp
// Tile 操作
auto layout = make_layout(make_shape(Int<128>{}, Int<128>{}));

auto tiled = zipped_divide(layout, make_shape(Int<16>{}, Int<16>{}));
// 类型推导：
// Shape：((16, 16), (8, 8))
//         ^^^^^^^^  ^^^^^^
//         Tile 内坐标  Tile 索引
```

**实际应用场景**：

```cpp
// 矩阵乘法中的 Tile 分区
auto gmem_layout = make_layout(make_shape(Int<1024>{}, Int<1024>{}));

// 分成 16×16 的 Tile
auto tiled_layout = zipped_divide(gmem_layout, 
                                  make_shape(Int<16>{}, Int<16>{}));

// 每个线程处理一个 Tile
int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
auto thread_tile = tiled_layout(thread_id);
```

## 2.2 Tensor 操作的类型推导

### Tensor 创建的类型推导

**`make_tensor` 的类型推导规则**：

```cpp
// 规则 1：Pointer + Layout
float* ptr = ...;
auto layout = make_layout(make_shape(Int<16>{}, Int<32>{}));

auto tensor = make_tensor(ptr, layout);
// 类型：Tensor<float*, Layout<Shape<Int<16>, Int<32>>, ...>>

// 规则 2：Pointer + Shape（自动推导 Stride）
auto tensor2 = make_tensor(ptr, make_shape(Int<16>{}, Int<32>{}));
// 类型：Tensor<float*, Layout<Shape<Int<16>, Int<32>>, Stride<Int<32>, Int<1>>>>
```

**Pointer 类型的影响**：

```cpp
// 不同的 Pointer 类型
float* global_ptr = ...;
__shared__ float* shared_ptr = ...;

auto global_tensor = make_tensor(global_ptr, layout);
// 类型：Tensor<float*, ...>

auto shared_tensor = make_tensor(shared_ptr, layout);
// 类型：Tensor<__shared__ float*, ...>
```

### Tensor 索引的类型推导

**`operator()` 的类型推导**：

```cpp
auto tensor = make_tensor(ptr, make_layout(make_shape(Int<16>{}, Int<32>{})));

// 编译时索引
auto elem1 = tensor(Int<5>{}, Int<10>{});
// 类型：float&
// 索引计算：编译时完成（5 * 32 + 10 = 170）

// 运行时索引
int i = 5, j = 10;
auto elem2 = tensor(i, j);
// 类型：float&
// 索引计算：运行时完成（i * 32 + j）
```

**Coord 类型的推导**：

```cpp
// 使用 Coord 索引
auto coord = make_coord(Int<5>{}, Int<10>{});
auto elem = tensor(coord);
// 类型：float&
// 索引计算：编译时完成
```

### Tensor 变换的类型推导

**`local_partition` 的类型推导**：

```cpp
// 线程分区
auto tensor = make_tensor(ptr, make_shape(Int<128>{}, Int<128>{}));

auto thread_layout = make_layout(make_shape(Int<32>{}));  // 32 个线程

auto partitioned = local_partition(tensor, thread_layout, threadIdx.x);
// 类型：Tensor<float*, Layout<...>>
// 每个线程得到一个子 Tensor
```

**`local_tile` 的类型推导**：

```cpp
// Tile 分区
auto tensor = make_tensor(ptr, make_shape(Int<128>{}, Int<128>{}));

auto tile_shape = make_shape(Int<16>{}, Int<16>{});

auto tiled = local_tile(tensor, tile_shape, make_coord(Int<0>{}, Int<0>{}));
// 类型：Tensor<float*, Layout<Shape<Int<16>, Int<16>>, ...>>
// 提取一个 16×16 的 Tile
```

## 2.3 高级类型推导技巧

### 使用 `decltype` 查看类型

**调试类型推导**：

```cpp
auto layout = make_layout(make_shape(Int<16>{}, Int<32>{}));

// 使用 decltype 查看类型
using LayoutType = decltype(layout);

// 打印类型（编译时）
static_assert(std::is_same_v<LayoutType, 
    Layout<Shape<Int<16>, Int<32>>, Stride<Int<32>, Int<1>>>>, 
    "Type mismatch");
```

### 使用 `cute::print` 打印类型信息

**运行时打印类型**：

```cpp
auto layout = make_layout(make_shape(Int<16>{}, Int<32>{}));

// 打印 Layout 信息
cute::print(layout);
// 输出：((16,32):(32,1))

auto tensor = make_tensor(ptr, layout);
cute::print(tensor);
// 输出：Tensor<float*>((16,32):(32,1))
```

### 最大化编译时计算

**优化技巧**：

```cpp
// 不好：使用运行时变量
int tile_m = 16, tile_n = 32;
auto layout = make_layout(make_shape(tile_m, tile_n));
// 运行时计算索引

// 好：使用编译时常量
constexpr int TILE_M = 16, TILE_N = 32;
auto layout = make_layout(make_shape(Int<TILE_M>{}, Int<TILE_N>{}));
// 编译时计算索引，零运行时开销
```

### 避免编译时常量丢失

**常见陷阱**：

```cpp
// 陷阱：编译时常量丢失
auto shape = make_shape(Int<16>{}, Int<32>{});

// 错误：转换为运行时变量
int m = get<0>(shape);  // m 是 int，丢失了编译时信息

// 正确：保持编译时常量
auto m = get<0>(shape);  // m 是 Int<16>，保留编译时信息
```

### 类型推导的常见陷阱

**陷阱 1：类型不匹配**

```cpp
// 错误：Shape 和 Stride 维度不匹配
auto shape = make_shape(Int<16>{}, Int<32>{});
auto stride = make_stride(Int<64>{});  // 只有一个维度

// auto layout = make_layout(shape, stride);  // 编译错误！
```

**陷阱 2：编译时常量丢失**

```cpp
// 错误：隐式转换导致编译时信息丢失
auto shape = make_shape(Int<16>{}, Int<32>{});

// 不好：转换为 int
int size = size(shape);  // 丢失编译时信息

// 好：保持编译时常量
auto size_val = size(shape);  // 保留编译时信息
```

**陷阱 3：类型推导失败**

```cpp
// 错误：无法推导类型
auto layout = make_layout(make_shape(Int<16>{}), 
                          make_stride(/* 缺少参数 */));  // 编译错误！
```

## 本节小结

本节深入探讨了 CuTe 的类型推导规则：

1. **Layout 操作**：Composition、Partition、Tile 的类型推导
2. **Tensor 操作**：创建、索引、变换的类型推导
3. **高级技巧**：调试、优化、避免陷阱

**关键要点**：

- 理解类型推导规则有助于编写高效的 CuTe 代码
- 使用 `decltype` 和 `cute::print` 调试类型推导
- 最大化编译时计算以实现零运行时开销
- 避免常见的类型推导陷阱

下一节我们将通过实战案例展示类型推导在实际应用中的使用。

