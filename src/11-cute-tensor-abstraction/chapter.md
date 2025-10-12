# Chapter 11: CuTe Tensor 抽象

## 1.1 Tensor 的核心概念

CuTe 的 Tensor 是一个强大的多维数组抽象，它将 Layout 概念与实际数据存储结合起来。从根本上说，Tensor 代表了一个多维数组，但它抽象掉了数组元素如何组织和存储的细节。这使得用户可以编写通用的算法来访问多维数组，并且可以根据 Tensor 的特征对算法进行特化。

### Tensor 的组成

一个 Tensor 由两个模板参数表示：**Engine** 和 **Layout**。

```cpp
template <class Engine, class Layout>
class Tensor {
  // ...
};
```

- **Layout**：定义了数据的逻辑组织方式（我们在第 10 章已经详细学习过）
- **Engine**：提供了实际的数据存储和访问机制

Tensor 呈现与 Layout 相同的形状和访问操作符，并使用 Layout 计算的结果来偏移和解引用 Engine 持有的随机访问迭代器。也就是说，数据的布局由 Layout 提供，而实际数据由迭代器提供。这些数据可以存在于任何类型的内存中——全局内存、共享内存、寄存器内存——甚至可以在运行时动态转换或生成。

### Tensor 与 Layout 的关系

理解 Tensor 和 Layout 的关系是掌握 CuTe 的关键：

- **Layout** 是一个纯粹的数学函数，它定义了从逻辑坐标到线性索引的映射
- **Tensor** 是 Layout 与数据的组合，它使用 Layout 的映射来访问实际的内存

```cpp
// Layout 定义了坐标到索引的映射
auto layout = make_layout(make_shape(8, 16),    // 8x16 的形状
                         make_stride(16, 1));   // 行主序

// Tensor 将 Layout 与实际数据结合
float* data = ...;
auto tensor = make_tensor(data, layout);

// 访问元素：tensor(i, j) 等价于 data[layout(i, j)]
float value = tensor(3, 5);  // 访问第 3 行第 5 列
```

## 1.2 为什么需要 Tensor 抽象

在传统的 CUDA 编程中，我们通常直接使用指针和手动计算的索引来访问多维数组：

```cuda
// 传统 CUDA 方式
__global__ void kernel(float* A, int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < M && j < N) {
        float value = A[i * N + j];  // 手动计算索引
        // ...
    }
}
```

这种方式存在几个问题：

1. **布局耦合**：索引计算公式（`i * N + j`）硬编码了行主序布局，如果需要改变布局，必须修改所有相关代码
2. **类型不安全**：编译器无法验证索引计算的正确性
3. **难以优化**：编译器难以识别访问模式并进行优化
4. **代码重复**：相同的索引计算逻辑在多处重复

CuTe 的 Tensor 抽象解决了这些问题：

```cpp
// CuTe 方式
template <class TensorA>
__global__ void kernel(TensorA A) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < size<0>(A) && j < size<1>(A)) {
        float value = A(i, j);  // Layout 自动处理索引计算
        // ...
    }
}
```

优势：

1. **布局无关**：相同的代码可以处理任何布局的 Tensor
2. **类型安全**：Tensor 的类型包含了布局信息，编译器可以进行验证
3. **优化友好**：编译器可以基于 Layout 的静态信息进行优化
4. **代码简洁**：索引计算逻辑封装在 Tensor 内部

## 1.3 Tensor 的设计目标

CuTe Tensor 的设计遵循以下核心目标：

### 1. 零开销抽象（Zero-Overhead Abstraction）

Tensor 的抽象不应该引入任何运行时开销。通过大量使用编译期计算和内联，CuTe 确保生成的代码与手写的优化代码一样高效。

```cpp
// 这段 CuTe 代码
auto tensor = make_tensor(ptr, make_shape(_8{}, _16{}));
float value = tensor(3, 5);

// 编译后等价于
float value = ptr[3 * 16 + 5];  // 完全内联，无函数调用开销
```

### 2. 类型安全和编译期验证

Tensor 的类型系统可以在编译期捕获许多常见错误：

```cpp
auto tensor = make_tensor(ptr, make_shape(_8{}, _16{}));

// 编译期错误：维度不匹配
// tensor(1, 2, 3);  // 错误：Tensor 是 2D 的，不能用 3D 坐标访问

// 编译期错误：越界访问（如果使用静态坐标）
// tensor(_8{}, _0{});  // 错误：第一维的有效范围是 [0, 8)
```

### 3. 灵活性和可组合性

Tensor 可以表示各种不同的数据组织方式：

- **不同的内存空间**：全局内存、共享内存、寄存器
- **不同的布局**：行主序、列主序、分块、交错等
- **不同的所有权**：拥有数据（owning）或引用数据（non-owning）

```cpp
// 全局内存 Tensor
auto gmem_tensor = make_tensor(make_gmem_ptr(ptr), shape);

// 共享内存 Tensor
__shared__ float smem[256];
auto smem_tensor = make_tensor(make_smem_ptr(smem), shape);

// 寄存器 Tensor（拥有数据）
auto reg_tensor = make_tensor<float>(Shape<_8, _16>{});
```

### 4. 算法通用性

通过 Tensor 抽象，我们可以编写与具体布局和内存空间无关的通用算法：

```cpp
// 通用的复制算法，适用于任何 Tensor
template <class SrcTensor, class DstTensor>
__device__ void copy_tensor(SrcTensor const& src, DstTensor& dst) {
    for (int i = 0; i < size(src); ++i) {
        dst(i) = src(i);
    }
}

// 可以用于各种场景
copy_tensor(gmem_tensor, smem_tensor);  // 全局内存 -> 共享内存
copy_tensor(smem_tensor, reg_tensor);   // 共享内存 -> 寄存器
copy_tensor(tensor_a, tensor_b);        // 任意布局之间的复制
```

## 1.4 Tensor 在 GPU 编程中的应用场景

### 场景 1：矩阵乘法（GEMM）

在 GEMM 实现中，Tensor 用于表示输入矩阵、输出矩阵以及各种中间结果：

```cpp
// 全局内存中的输入矩阵
auto A_gmem = make_tensor(make_gmem_ptr(A_ptr), 
                         make_layout(make_shape(M, K), LayoutLeft{}));
auto B_gmem = make_tensor(make_gmem_ptr(B_ptr), 
                         make_layout(make_shape(K, N), LayoutRight{}));

// 共享内存中的 tile
__shared__ float A_smem[TILE_M * TILE_K];
auto A_tile = make_tensor(make_smem_ptr(A_smem), 
                         make_shape(TILE_M, TILE_K));

// 寄存器中的累加器
auto C_reg = make_tensor<float>(make_shape(_8{}, _8{}));
```

### 场景 2：数据重排和转置

Tensor 使得复杂的数据重排操作变得简单：

```cpp
// 原始数据：行主序
auto src = make_tensor(src_ptr, make_shape(M, N), LayoutRight{});

// 目标数据：列主序（转置）
auto dst = make_tensor(dst_ptr, make_shape(N, M), LayoutLeft{});

// 转置操作
for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
        dst(j, i) = src(i, j);
    }
}
```

### 场景 3：分块和分区

Tensor 的 tiling 和 partitioning 操作使得数据分块变得优雅：

```cpp
// 将大矩阵分成小块
auto tensor = make_tensor(ptr, make_shape(128, 256));
auto tiled = zipped_divide(tensor, make_shape(_16{}, _32{}));

// tiled 的形状是 ((16, 32), (8, 8))
// 第一个模式是 tile 的形状，第二个模式是 tile 的数量

// 访问第 (2, 3) 个 tile
auto tile_2_3 = tiled(_, make_coord(2, 3));
```

### 场景 4：TMA（Tensor Memory Accelerator）

在 Hopper 架构中，Tensor 是使用 TMA 的基础：

```cpp
// 创建 TMA Tensor
auto tma_tensor = make_tensor(make_gmem_ptr(ptr), 
                             make_layout(shape, stride));

// TMA 加载操作
cute::copy(tma_load_atom, tma_tensor, smem_tensor);
```

## 1.5 本章学习路线图

本章将按照以下顺序深入学习 Tensor：

1. **Tensor 的基本操作**（第 2 节）
   - Tensor 的创建和初始化
   - 访问 Tensor 元素
   - Tensor 的属性查询

2. **Tensor Engine 详解**（第 3 节）
   - Engine 的概念和类型
   - 拥有型 Tensor vs 非拥有型 Tensor
   - 内存空间标记

3. **Tensor 的高级操作**（第 4 节）
   - Tiling：将 Tensor 分块
   - Slicing：提取 Tensor 的子集
   - Partitioning：在线程间分配 Tensor

4. **实战案例**（第 5 节）
   - 矩阵复制
   - 矩阵转置
   - 分块矩阵乘法

通过本章的学习，你将能够熟练使用 CuTe Tensor 来表示和操作多维数据，为后续学习更高级的 CuTe 操作和 CUTLASS 库打下坚实基础。



---

## 2.1 Tensor 的核心接口

CuTe Tensor 提供了一组类似容器的操作来访问元素和查询属性。理解这些基本操作是使用 Tensor 的基础。

### 数据访问接口

```cpp
template <class Engine, class Layout>
class Tensor {
public:
    // 获取底层迭代器
    iterator data();
    
    // 获取总的逻辑大小
    auto size() const;
    
    // 使用逻辑坐标访问元素（两种方式）
    decltype(auto) operator[](Coord const& coord);
    decltype(auto) operator()(Coord const& coord);
    
    // 使用多个坐标参数访问元素
    template <class... Coords>
    decltype(auto) operator()(Coords const&... coords);
};
```

### 层次化查询接口

Tensor 提供了与 Layout 类似的层次化操作：

```cpp
// 查询 Tensor 的属性
rank<I...>(tensor);    // 第 I... 个模式的秩
depth<I...>(tensor);   // 第 I... 个模式的深度
shape<I...>(tensor);   // 第 I... 个模式的形状
size<I...>(tensor);    // 第 I... 个模式的大小
layout<I...>(tensor);  // 第 I... 个模式的布局
tensor<I...>(tensor);  // 第 I... 个模式对应的子 Tensor
```

这些操作使得我们可以方便地查询和操作 Tensor 的各个维度。

## 2.2 创建非拥有型 Tensor

非拥有型（non-owning）Tensor 是对现有内存的视图。它们的行为类似于原始指针：

- 复制 Tensor 不会复制元素
- 销毁 Tensor 不会释放内存

这是最常用的 Tensor 类型，特别是在函数参数传递时。

### 基本创建方式

使用 `make_tensor` 函数创建非拥有型 Tensor，需要提供两个参数：
1. 随机访问迭代器（通常是指针）
2. Layout 或构造 Layout 的参数

```cpp
float* A = ...;  // 假设已分配内存

// 方式 1：使用完整的 Layout
auto tensor_1 = make_tensor(A, make_layout(Int<8>{}));

// 方式 2：只提供 Shape（使用默认的 LayoutLeft）
auto tensor_2 = make_tensor(A, Int<8>{});

// 方式 3：提供 Shape 和 Stride
auto tensor_3 = make_tensor(A, 8, 2);  // 8 个元素，步长为 2
```

### 多维 Tensor 创建

```cpp
float* matrix_data = ...;

// 创建 8x16 的矩阵 Tensor
// 静态形状（编译期已知）
auto static_tensor = make_tensor(matrix_data, 
                                make_shape(Int<8>{}, Int<16>{}));

// 动态形状（运行时确定）
auto dynamic_tensor = make_tensor(matrix_data, 
                                 make_shape(8, 16));

// 混合：部分静态，部分动态
auto mixed_tensor = make_tensor(matrix_data, 
                               make_shape(Int<8>{}, 16));
```

### 指定布局

```cpp
float* data = ...;

// 行主序（LayoutRight）
auto row_major = make_tensor(data, 
                            make_shape(Int<8>{}, Int<16>{}),
                            LayoutRight{});

// 列主序（LayoutLeft，默认）
auto col_major = make_tensor(data, 
                            make_shape(Int<8>{}, Int<16>{}),
                            LayoutLeft{});

// 自定义步长
auto custom = make_tensor(data,
                         make_shape(Int<8>{}, Int<16>{}),
                         make_stride(Int<16>{}, Int<1>{}));
```

## 2.3 内存空间标记

CuTe 允许我们"标记"迭代器以指示其访问的内存空间。这使得 CuTe 的算法可以针对特定内存类型使用最快的实现。

### 全局内存标记

```cpp
float* global_ptr = ...;

// 标记为全局内存指针
auto gmem_ptr = make_gmem_ptr(global_ptr);
// 或者指定类型
auto gmem_ptr_typed = make_gmem_ptr<float>(global_ptr);

// 创建全局内存 Tensor
auto gmem_tensor_static = make_tensor(make_gmem_ptr(global_ptr), 
                                     Int<8>{});
auto gmem_tensor_dynamic = make_tensor(make_gmem_ptr(global_ptr), 
                                      8);
auto gmem_tensor_2d = make_tensor(make_gmem_ptr(global_ptr), 
                                 make_shape(Int<8>{}, 16));
```

### 共享内存标记

```cpp
// 静态分配共享内存
__shared__ float smem_static[256];

// 标记为共享内存指针
auto smem_ptr = make_smem_ptr(smem_static);

// 创建共享内存 Tensor
Layout smem_layout = make_layout(make_shape(Int<4>{}, Int<8>{}));
auto smem_tensor = make_tensor(make_smem_ptr(smem_static), smem_layout);

// 使用不同的布局
auto smem_row_major = make_tensor(make_smem_ptr(smem_static), 
                                 shape(smem_layout), 
                                 LayoutRight{});
```

### 为什么需要内存空间标记？

内存空间标记有两个重要作用：

1. **性能优化**：CuTe 的算法可以根据内存类型选择最优实现
   ```cpp
   // copy 算法会根据源和目标的内存类型选择不同的实现
   copy(gmem_tensor, smem_tensor);  // 可能使用 cp.async
   copy(smem_tensor, reg_tensor);   // 使用 ld.shared
   ```

2. **类型安全**：某些操作要求特定的内存类型
   ```cpp
   // TMA 操作要求源必须是全局内存，目标必须是共享内存
   cute::copy(tma_atom, gmem_tensor, smem_tensor);  // OK
   // cute::copy(tma_atom, smem_tensor, gmem_tensor);  // 编译错误
   ```

### 打印 Tensor 信息

使用 `print` 函数可以查看 Tensor 的详细信息：

```cpp
float* ptr = ...;

auto tensor_8 = make_tensor(ptr, Int<8>{});
print(tensor_8);
// 输出: ptr[32b](0x7f42efc00000) o _8:_1

auto gmem_8 = make_tensor(make_gmem_ptr(ptr), Int<8>{});
print(gmem_8);
// 输出: gmem_ptr[32b](0x7f42efc00000) o _8:_1

auto gmem_2d = make_tensor(make_gmem_ptr(ptr), 
                          make_shape(Int<8>{}, 16));
print(gmem_2d);
// 输出: gmem_ptr[32b](0x7f42efc00000) o (_8,16):(_1,_8)

__shared__ float smem[32];
auto smem_4x8 = make_tensor(make_smem_ptr(smem), 
                           make_shape(Int<4>{}, Int<8>{}));
print(smem_4x8);
// 输出: smem_ptr[32b](0x7f4316000000) o (_4,_8):(_1,_4)
```

输出格式说明：
- `ptr[32b]` 或 `gmem_ptr[32b]`：指针类型和元素位宽
- `(0x...)`: 指针地址
- `o`: 连接符
- `_8:_1` 或 `(_8,16):(_1,_8)`: Layout（Shape:Stride）

## 2.4 创建拥有型 Tensor

拥有型（owning）Tensor 拥有自己的数据存储，行为类似于 `std::array`：

- 复制 Tensor 会深拷贝元素
- 销毁 Tensor 会释放内存

拥有型 Tensor 通常用于寄存器存储，因为 CuTe 不在 Tensor 中执行动态内存分配。

### 创建拥有型 Tensor

使用 `make_tensor<T>` 创建拥有型 Tensor，其中 `T` 是元素类型：

```cpp
// 创建一维寄存器 Tensor
auto reg_8 = make_tensor<float>(Shape<_8>{});

// 创建二维寄存器 Tensor（列主序）
auto reg_4x8_col = make_tensor<float>(Shape<_4, _8>{});

// 创建二维寄存器 Tensor（行主序）
auto reg_4x8_row = make_tensor<float>(Shape<_4, _8>{}, LayoutRight{});

// 创建自定义步长的 Tensor
auto reg_4x8_pad = make_tensor<float>(Shape<_4, _8>{}, 
                                     Stride<_32, _2>{});
```

**重要限制**：拥有型 Tensor 必须使用静态 Shape 和 Stride，因为它们类似于 `std::array<T, N>`，需要在编译期知道大小。

```cpp
// 正确：静态形状
auto reg_ok = make_tensor<float>(Shape<_8, _16>{});

// 错误：动态形状（编译失败）
// int m = 8, n = 16;
// auto reg_bad = make_tensor<float>(make_shape(m, n));
```

### 使用 make_tensor_like

`make_tensor_like` 函数创建一个与给定 Tensor 具有相同值类型和形状的拥有型 Tensor：

```cpp
// 创建一个非拥有型 Tensor
float* ptr = ...;
auto src = make_tensor(make_gmem_ptr(ptr), 
                      make_shape(Int<4>{}, Int<8>{}),
                      make_stride(Int<32>{}, Int<2>{}));

// 创建一个形状相同的拥有型 Tensor
auto dst = make_tensor_like(src);

// dst 的形状是 (4, 8)，但步长可能不同
// make_tensor_like 会尝试保持相同的步长顺序
```

### 拥有型 vs 非拥有型的选择

| 特性 | 拥有型 Tensor | 非拥有型 Tensor |
|------|--------------|----------------|
| 内存所有权 | 拥有 | 不拥有 |
| 复制行为 | 深拷贝 | 浅拷贝（只复制指针） |
| 销毁行为 | 释放内存 | 不释放内存 |
| 形状要求 | 必须静态 | 可以静态或动态 |
| 典型用途 | 寄存器存储 | 全局/共享内存视图 |
| 函数参数 | 按值传递 | 按引用传递 |

**最佳实践**：

```cpp
// 函数参数应该使用非拥有型 Tensor（按引用传递）
template <class TensorA, class TensorB>
__device__ void process(TensorA const& a, TensorB& b) {
    // ...
}

// 局部变量可以使用拥有型 Tensor
__device__ void kernel() {
    auto local = make_tensor<float>(Shape<_8, _8>{});
    // ...
}
```

## 2.5 访问 Tensor 元素

Tensor 提供了灵活的元素访问方式，支持多种坐标表示。

### 使用 operator() 和 operator[]

```cpp
auto tensor = make_tensor<float>(Shape<Shape<_4, _5>, Int<13>>{},
                                Stride<Stride<_12, _1>, _64>{});

// 使用自然坐标（嵌套坐标）
float v1 = tensor[make_coord(make_coord(2, 3), 5)];

// 使用变参 operator()
float v2 = tensor(2, 3, 5);  // 等价于上面

// 使用部分坐标
float v3 = tensor(make_coord(2, 3), 5);
```

### 遍历 Tensor

```cpp
// 示例：填充 Tensor
auto A = make_tensor<float>(Shape<Shape<_4, _5>, Int<13>>{},
                           Stride<Stride<_12, _1>, _64>{});

// 方式 1：使用自然坐标
for (int m0 = 0; m0 < size<0, 0>(A); ++m0) {
    for (int m1 = 0; m1 < size<0, 1>(A); ++m1) {
        for (int n = 0; n < size<1>(A); ++n) {
            A[make_coord(make_coord(m0, m1), n)] = n + 2 * m0;
        }
    }
}

// 方式 2：使用变参 operator()
for (int m = 0; m < size<0>(A); ++m) {
    for (int n = 0; n < size<1>(A); ++n) {
        A(m, n) = /* some value */;
    }
}

// 方式 3：作为一维数组遍历
for (int i = 0; i < A.size(); ++i) {
    A[i] = /* some value */;
}
```

### 实际示例：矩阵转置

```cpp
template <class TensorA, class TensorB>
__device__ void transpose(TensorA const& A, TensorB& B) {
    // A 的形状是 (M, N)
    // B 的形状是 (N, M)
    
    for (int m = 0; m < size<0>(A); ++m) {
        for (int n = 0; n < size<1>(A); ++n) {
            B(n, m) = A(m, n);
        }
    }
}

// 使用示例
__global__ void transpose_kernel(float* A_ptr, float* B_ptr, 
                                int M, int N) {
    auto A = make_tensor(make_gmem_ptr(A_ptr), make_shape(M, N));
    auto B = make_tensor(make_gmem_ptr(B_ptr), make_shape(N, M));
    
    transpose(A, B);
}
```

## 2.6 Tensor 的实现原理

理解 Tensor 的内部实现有助于更好地使用它。

### operator[] 的实现

```cpp
template <class Coord>
decltype(auto) operator[](Coord const& coord) {
    return data()[layout()(coord)];
}
```

这个简单的实现揭示了 Tensor 的核心机制：
1. `layout()(coord)` 将逻辑坐标映射到线性索引
2. `data()[...]` 使用该索引访问底层迭代器

### 零开销保证

由于大量使用内联和编译期计算，Tensor 的访问通常会被完全优化：

```cpp
// 源代码
auto tensor = make_tensor(ptr, make_shape(_8{}, _16{}));
float value = tensor(3, 5);

// 编译后的等价代码
float value = ptr[3 * 16 + 5];  // 直接计算，无函数调用
```

当使用静态 Shape 和 Stride 时，所有的索引计算都在编译期完成，生成的汇编代码与手写的索引计算完全相同。

## 2.7 小结

本节介绍了 Tensor 的基本操作：

1. **创建 Tensor**
   - 非拥有型：`make_tensor(ptr, layout)`
   - 拥有型：`make_tensor<T>(shape)`

2. **内存空间标记**
   - 全局内存：`make_gmem_ptr(ptr)`
   - 共享内存：`make_smem_ptr(ptr)`

3. **访问元素**
   - `tensor(i, j, k)` 或 `tensor[coord]`
   - 支持多种坐标表示

4. **查询属性**
   - `size()`, `shape()`, `layout()` 等

在下一节中，我们将深入学习 Tensor Engine 的概念和不同类型的 Engine。



---

## 3.1 Engine 的概念

Engine 是 Tensor 的数据存储层，它封装了对底层数据的访问。从概念上讲，Engine 是一个随机访问迭代器的包装器，提供了类似 `std::array` 的简化接口。

### Engine 的核心接口

```cpp
template <class T>
concept Engine = requires(T engine) {
    typename T::iterator;      // 迭代器类型
    typename T::value_type;    // 值类型
    typename T::reference;     // 引用类型
    { engine.begin() } -> std::same_as<typename T::iterator>;
};
```

Engine 必须提供：
- **iterator**：迭代器类型（通常是指针或包装的指针）
- **value_type**：元素的值类型（如 `float`, `int` 等）
- **reference**：引用类型（如 `float&`, `const float&`）
- **begin()**：返回指向数据起始位置的迭代器

### Engine 的作用

Engine 在 Tensor 中扮演三个关键角色：

1. **数据存储**：持有或引用实际的数据
2. **内存空间标识**：标记数据所在的内存空间（全局、共享、寄存器）
3. **访问语义**：定义数据的所有权（拥有 vs 引用）

## 3.2 CuTe 的 Engine 类型

CuTe 提供了几种内置的 Engine 类型，每种都有特定的用途。

### ArrayEngine - 拥有型 Engine

`ArrayEngine<T, N>` 是一个拥有数据的 Engine，类似于 `std::array<T, N>`。

```cpp
template <class T, size_t N>
struct ArrayEngine {
    using iterator = T*;
    using value_type = T;
    using reference = T&;
    
    T data_[N];
    
    iterator begin() { return data_; }
    iterator begin() const { return data_; }
};
```

**特点**：
- 拥有数据：销毁时释放内存
- 深拷贝：复制 Engine 会复制所有元素
- 静态大小：大小必须在编译期已知
- 典型用途：寄存器存储

**使用示例**：

```cpp
// 创建拥有型 Tensor 时，内部使用 ArrayEngine
auto reg_tensor = make_tensor<float>(Shape<_8, _16>{});

// 等价于
// ArrayEngine<float, 128> engine;
// Tensor<ArrayEngine<float, 128>, Layout<...>> tensor;
```

### ViewEngine - 非拥有型 Engine

`ViewEngine<Iter>` 是一个非拥有型 Engine，它只持有一个迭代器的副本。

```cpp
template <class Iter>
struct ViewEngine {
    using iterator = Iter;
    using value_type = typename std::iterator_traits<Iter>::value_type;
    using reference = typename std::iterator_traits<Iter>::reference;
    
    Iter iter_;
    
    iterator begin() { return iter_; }
    iterator begin() const { return iter_; }
};
```

**特点**：
- 不拥有数据：销毁时不释放内存
- 浅拷贝：复制 Engine 只复制迭代器
- 动态或静态大小：大小可以在运行时确定
- 典型用途：全局内存、共享内存的视图

**使用示例**：

```cpp
float* ptr = ...;

// 创建非拥有型 Tensor 时，内部使用 ViewEngine
auto tensor = make_tensor(ptr, make_shape(8, 16));

// 等价于
// ViewEngine<float*> engine(ptr);
// Tensor<ViewEngine<float*>, Layout<...>> tensor;
```

### ConstViewEngine - 常量视图 Engine

`ConstViewEngine<Iter>` 类似于 `ViewEngine`，但提供只读访问。

```cpp
template <class Iter>
struct ConstViewEngine {
    using iterator = Iter;
    using value_type = typename std::iterator_traits<Iter>::value_type;
    using reference = typename std::iterator_traits<Iter>::reference;
    
    Iter iter_;
    
    iterator begin() const { return iter_; }
};
```

**使用示例**：

```cpp
const float* const_ptr = ...;

// 创建常量 Tensor
auto const_tensor = make_tensor(const_ptr, make_shape(8, 16));

// 只能读取，不能修改
float value = const_tensor(3, 5);  // OK
// const_tensor(3, 5) = 1.0f;      // 编译错误
```

## 3.3 内存空间标记的实现

内存空间标记是通过特殊的迭代器包装器实现的。

### gmem_ptr - 全局内存指针

```cpp
template <class T>
struct gmem_ptr {
    T* ptr_;
    
    // 标记为全局内存
    using memory_space = GlobalMemory;
    
    // 迭代器接口
    T& operator*() const { return *ptr_; }
    T& operator[](size_t i) const { return ptr_[i]; }
    gmem_ptr operator+(size_t i) const { return {ptr_ + i}; }
    // ...
};

// 创建全局内存指针
template <class T>
gmem_ptr<T> make_gmem_ptr(T* ptr) {
    return gmem_ptr<T>{ptr};
}
```

**作用**：
1. **类型标记**：编译器可以识别这是全局内存
2. **算法分发**：CuTe 算法可以根据内存类型选择最优实现
3. **类型安全**：某些操作可以验证内存类型是否正确

### smem_ptr - 共享内存指针

```cpp
template <class T>
struct smem_ptr {
    T* ptr_;
    
    // 标记为共享内存
    using memory_space = SharedMemory;
    
    // 迭代器接口
    T& operator*() const { return *ptr_; }
    T& operator[](size_t i) const { return ptr_[i]; }
    smem_ptr operator+(size_t i) const { return {ptr_ + i}; }
    // ...
};

// 创建共享内存指针
template <class T>
smem_ptr<T> make_smem_ptr(T* ptr) {
    return smem_ptr<T>{ptr};
}
```

### 内存空间标记的应用

```cpp
// 示例：copy 算法根据内存类型分发

// 情况 1：全局内存 -> 共享内存（可能使用 cp.async）
template <class T>
void copy_impl(gmem_ptr<T> src, smem_ptr<T> dst, size_t n) {
    // 使用 cp.async 指令
    for (size_t i = 0; i < n; ++i) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" 
                    :: "r"(&dst[i]), "l"(&src[i]));
    }
}

// 情况 2：共享内存 -> 寄存器（使用 ld.shared）
template <class T>
void copy_impl(smem_ptr<T> src, T* dst, size_t n) {
    // 使用 ld.shared 指令
    for (size_t i = 0; i < n; ++i) {
        dst[i] = src[i];  // 编译器生成 ld.shared
    }
}

// 情况 3：通用复制（使用普通 load/store）
template <class T>
void copy_impl(T* src, T* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}
```

## 3.4 Engine 的选择和创建

CuTe 会根据 `make_tensor` 的参数自动选择合适的 Engine。

### 自动 Engine 选择规则

```cpp
// 规则 1：如果提供指针，使用 ViewEngine
float* ptr = ...;
auto t1 = make_tensor(ptr, shape);
// 类型：Tensor<ViewEngine<float*>, Layout<...>>

// 规则 2：如果提供 gmem_ptr，使用 ViewEngine<gmem_ptr<T>>
auto t2 = make_tensor(make_gmem_ptr(ptr), shape);
// 类型：Tensor<ViewEngine<gmem_ptr<float>>, Layout<...>>

// 规则 3：如果提供 smem_ptr，使用 ViewEngine<smem_ptr<T>>
__shared__ float smem[256];
auto t3 = make_tensor(make_smem_ptr(smem), shape);
// 类型：Tensor<ViewEngine<smem_ptr<float>>, Layout<...>>

// 规则 4：如果使用 make_tensor<T>，使用 ArrayEngine
auto t4 = make_tensor<float>(Shape<_8, _16>{});
// 类型：Tensor<ArrayEngine<float, 128>, Layout<...>>
```

### Engine 类型的影响

不同的 Engine 类型会影响 Tensor 的行为：

```cpp
// ArrayEngine：拥有数据
auto owned = make_tensor<float>(Shape<_8>{});
auto copy1 = owned;  // 深拷贝，复制所有 8 个元素
owned(0) = 1.0f;
// copy1(0) 仍然是原来的值

// ViewEngine：不拥有数据
float data[8];
auto view = make_tensor(data, Int<8>{});
auto copy2 = view;   // 浅拷贝，只复制指针
view(0) = 1.0f;
// copy2(0) 也变成了 1.0f（指向同一块内存）
```

## 3.5 自定义 Engine

虽然 CuTe 提供的内置 Engine 已经足够大多数场景使用，但在某些特殊情况下，你可能需要自定义 Engine。

### 自定义 Engine 的要求

自定义 Engine 必须满足以下要求：

```cpp
struct CustomEngine {
    // 必需的类型定义
    using iterator = /* 迭代器类型 */;
    using value_type = /* 值类型 */;
    using reference = /* 引用类型 */;
    
    // 必需的成员函数
    iterator begin();
    iterator begin() const;
};
```

### 示例：生成器 Engine

一个不存储数据，而是动态生成数据的 Engine：

```cpp
// 生成序列 0, 1, 2, 3, ...
struct SequenceEngine {
    struct Iterator {
        size_t index_;
        
        size_t operator*() const { return index_; }
        size_t operator[](size_t i) const { return index_ + i; }
        Iterator operator+(size_t i) const { return {index_ + i}; }
    };
    
    using iterator = Iterator;
    using value_type = size_t;
    using reference = size_t;
    
    iterator begin() const { return {0}; }
};

// 使用
Tensor<SequenceEngine, Layout<Shape<_8>>> seq_tensor;
// seq_tensor(0) == 0
// seq_tensor(1) == 1
// seq_tensor(7) == 7
```

### 示例：转换 Engine

一个对底层数据进行转换的 Engine：

```cpp
// 将 float 数据转换为 int
template <class BaseEngine>
struct CastEngine {
    BaseEngine base_;
    
    struct Iterator {
        typename BaseEngine::iterator base_iter_;
        
        int operator*() const { 
            return static_cast<int>(*base_iter_); 
        }
        int operator[](size_t i) const { 
            return static_cast<int>(base_iter_[i]); 
        }
        Iterator operator+(size_t i) const { 
            return {base_iter_ + i}; 
        }
    };
    
    using iterator = Iterator;
    using value_type = int;
    using reference = int;
    
    iterator begin() const { return {base_.begin()}; }
};

// 使用
float data[8] = {1.5f, 2.7f, 3.2f, ...};
ViewEngine<float*> base_engine{data};
CastEngine<ViewEngine<float*>> cast_engine{base_engine};
Tensor<CastEngine<ViewEngine<float*>>, Layout<...>> tensor{cast_engine, layout};
// tensor(0) == 1 (int)
// tensor(1) == 2 (int)
```

## 3.6 Engine 与性能

### 零开销抽象

Engine 的设计确保了零运行时开销：

```cpp
// 源代码
auto tensor = make_tensor(ptr, make_shape(_8{}, _16{}));
float value = tensor(3, 5);

// 编译后的等价代码
float value = ptr[3 * 16 + 5];
```

由于：
1. Engine 的 `begin()` 通常被内联
2. 迭代器的 `operator[]` 通常被内联
3. Layout 的索引计算在编译期完成（如果是静态的）

最终生成的代码与直接使用指针完全相同。

### 内存访问优化

标记的指针类型可以帮助编译器生成更优的代码：

```cpp
// 使用 gmem_ptr
auto gmem_tensor = make_tensor(make_gmem_ptr(ptr), shape);
float value = gmem_tensor(i, j);
// 编译器知道这是全局内存访问，可能生成：
// ld.global.ca.f32 %f0, [%rd0];

// 使用 smem_ptr
auto smem_tensor = make_tensor(make_smem_ptr(smem), shape);
float value = smem_tensor(i, j);
// 编译器知道这是共享内存访问，生成：
// ld.shared.f32 %f0, [%rd0];
```

## 3.7 Engine 的最佳实践

### 1. 函数参数传递

```cpp
// 推荐：按引用传递 Tensor（无论 Engine 类型）
template <class TensorA, class TensorB>
__device__ void process(TensorA const& a, TensorB& b) {
    // ...
}

// 不推荐：按值传递（可能导致意外的深拷贝）
template <class TensorA, class TensorB>
__device__ void process(TensorA a, TensorB b) {  // 不好
    // 如果是 ArrayEngine，会深拷贝所有数据
}
```

### 2. 局部变量

```cpp
__device__ void kernel() {
    // 推荐：使用 ArrayEngine 存储局部数据
    auto local = make_tensor<float>(Shape<_8, _8>{});
    
    // 不推荐：使用 ViewEngine 指向局部数组
    // float data[64];
    // auto local = make_tensor(data, Shape<_8, _8>{});
    // 虽然可以工作，但 make_tensor<T> 更清晰
}
```

### 3. 内存空间标记

```cpp
// 推荐：始终标记内存空间
auto gmem = make_tensor(make_gmem_ptr(ptr), shape);
__shared__ float smem[256];
auto smem_tensor = make_tensor(make_smem_ptr(smem), shape);

// 可以工作但不推荐：不标记内存空间
auto unmarked = make_tensor(ptr, shape);
// 失去了类型信息，算法无法优化
```

### 4. 常量数据

```cpp
// 推荐：使用 const 指针创建只读 Tensor
const float* const_data = ...;
auto readonly = make_tensor(const_data, shape);

// 或者显式使用 const Tensor
float* data = ...;
const auto tensor = make_tensor(data, shape);
```

## 3.8 小结

本节深入讲解了 Tensor Engine：

1. **Engine 概念**：迭代器的包装器，提供数据访问
2. **内置 Engine 类型**：
   - ArrayEngine：拥有数据
   - ViewEngine：引用数据
   - ConstViewEngine：只读引用
3. **内存空间标记**：gmem_ptr, smem_ptr
4. **自动选择**：CuTe 根据参数自动选择合适的 Engine
5. **性能保证**：零开销抽象
6. **最佳实践**：正确使用 Engine 以获得最佳性能

在下一节中，我们将学习 Tensor 的高级操作：tiling（分块）、slicing（切片）和 partitioning（分区）。



---

## 4.1 Tiling（分块）操作

Tiling 是将一个大的 Tensor 分解成多个小的 tile（块）的操作。这是 GPU 编程中最常用的优化技术之一，特别是在矩阵乘法等算法中。

### 基本 Tiling 概念

在 CuTe 中，Tensor 的 tiling 操作直接应用 Layout 代数中的操作：

```cpp
// 原始 Tensor：8x24 的矩阵
auto tensor = make_tensor(ptr, make_shape(8, 24));

// 定义 tile 的大小：4x8
auto tiler = make_shape(_4{}, _8{});

// 应用 tiling
auto tiled = zipped_divide(tensor, tiler);
```

### zipped_divide - 压缩分块

`zipped_divide` 将 Tensor 重组为两个模式：
- 第一个模式：tile 内的元素
- 第二个模式：tile 的索引

```cpp
auto tensor = make_tensor(ptr, make_shape(8, 24));  // (8, 24)
auto tiler = make_shape(_4{}, _8{});                // 4x8 的 tile

auto tiled = zipped_divide(tensor, tiler);          // ((4,8), (2,3))
// 第一个模式 (4,8)：tile 的形状
// 第二个模式 (2,3)：有 2x3 = 6 个 tile
```

**访问示例**：

```cpp
// 访问第 (1, 2) 个 tile
auto tile_1_2 = tiled(_, make_coord(1, 2));  // 形状为 (4, 8)

// 访问第 (1, 2) 个 tile 的第 (2, 3) 个元素
float value = tiled(make_coord(2, 3), make_coord(1, 2));
```

### tiled_divide - 分层分块

`tiled_divide` 保持原始的维度结构，但在每个维度内分成 tile 和 rest：

```cpp
auto tensor = make_tensor(ptr, make_shape(8, 24));
auto tiler = make_shape(_4{}, _8{});

auto tiled = tiled_divide(tensor, tiler);  // ((4,2), (8,3))
// 第一维：(4, 2) = tile 大小 4，有 2 个 tile
// 第二维：(8, 3) = tile 大小 8，有 3 个 tile
```

### logical_divide - 逻辑分块

`logical_divide` 是最基础的分块操作，它在每个模式内部分成两个子模式：

```cpp
auto tensor = make_tensor(ptr, make_shape(8, 24));
auto tiler = make_shape(_4{}, _8{});

auto tiled = logical_divide(tensor, tiler);  // ((4,2), (8,3))
// 与 tiled_divide 类似，但语义略有不同
```

### flat_divide - 扁平分块

`flat_divide` 将所有模式展平：

```cpp
auto tensor = make_tensor(ptr, make_shape(8, 24));
auto tiler = make_shape(_4{}, _8{});

auto tiled = flat_divide(tensor, tiler);  // (4, 8, 2, 3)
// 完全展平：tile_m, tile_n, num_tile_m, num_tile_n
```

### Tiling 的实际应用

**示例 1：矩阵分块加载**

```cpp
template <class GmemTensor, class SmemTensor>
__device__ void load_tile(GmemTensor const& gmem, 
                         SmemTensor& smem,
                         int tile_idx) {
    // 将全局内存矩阵分成 16x16 的 tile
    auto tiled_gmem = zipped_divide(gmem, make_shape(_16{}, _16{}));
    
    // 加载第 tile_idx 个 tile 到共享内存
    auto tile = tiled_gmem(_, tile_idx);
    copy(tile, smem);
}
```

**示例 2：多级 Tiling**

```cpp
// 大矩阵：128x256
auto matrix = make_tensor(ptr, make_shape(128, 256));

// 第一级：分成 32x64 的 threadblock tile
auto tb_tiled = zipped_divide(matrix, make_shape(_32{}, _64{}));
// ((32, 64), (4, 4))

// 第二级：每个 threadblock tile 再分成 8x16 的 warp tile
auto warp_tiled = zipped_divide(tb_tiled, 
                                make_tile(make_shape(_8{}, _16{}),
                                         make_shape(_1{}, _1{})));
// (((8, 16), (4, 4)), (4, 4))
```

## 4.2 Slicing（切片）操作

Slicing 是从 Tensor 中提取子 Tensor 的操作。与访问单个元素不同，slicing 返回的是一个新的 Tensor。

### 使用下划线 `_` 进行切片

在 CuTe 中，`_`（下划线）是一个特殊的符号，表示"保留这个维度"：

```cpp
auto tensor = make_tensor(ptr, make_shape(8, 16));  // (8, 16)

// 提取第 3 行（保留列维度）
auto row_3 = tensor(3, _);  // (16)

// 提取第 5 列（保留行维度）
auto col_5 = tensor(_, 5);  // (8)

// 保留所有维度（返回原 Tensor）
auto all = tensor(_, _);    // (8, 16)
```

### 多维切片

```cpp
// 3D Tensor
auto tensor = make_tensor(ptr, make_shape(4, 8, 16));  // (4, 8, 16)

// 提取第 2 个"切片"（保留后两维）
auto slice_2 = tensor(2, _, _);  // (8, 16)

// 提取第 (1, 3) 个"列"（保留最后一维）
auto col_1_3 = tensor(1, 3, _);  // (16)

// 提取第 5 个"深度切片"（保留前两维）
auto depth_5 = tensor(_, _, 5);  // (4, 8)
```

### 层次化切片

对于层次化的 Tensor，可以使用 `make_coord` 进行更精细的切片：

```cpp
// 层次化 Tensor：((4, 2), (8, 3))
auto tensor = make_tensor(ptr, 
                         make_shape(make_shape(_4{}, 2), 
                                   make_shape(_8{}, 3)));

// 切片第一个模式的第二个子模式
auto slice1 = tensor(make_coord(_, 1), _);  // (4, (8, 3))

// 切片两个模式的特定子模式
auto slice2 = tensor(make_coord(2, _), make_coord(_, 2));  // (2, 8)
```

### Slicing 的实现原理

Slicing 执行两个操作：

1. **偏移迭代器**：使用 Layout 计算部分坐标的偏移
2. **创建新 Layout**：保留 `_` 对应的模式

```cpp
// 伪代码实现
template <class Tensor, class Coord>
auto slice(Tensor const& tensor, Coord const& coord) {
    // 1. 计算偏移
    auto offset = tensor.layout()(coord);  // 只计算非 _ 的部分
    
    // 2. 创建新的迭代器
    auto new_iter = tensor.data() + offset;
    
    // 3. 创建新的 Layout（只保留 _ 对应的模式）
    auto new_layout = extract_underscore_modes(tensor.layout(), coord);
    
    // 4. 创建新的 Tensor
    return make_tensor(new_iter, new_layout);
}
```

### Slicing 示例

**示例 1：提取矩阵的行和列**

```cpp
template <class Matrix>
__device__ void process_row_col(Matrix const& mat, int row_idx, int col_idx) {
    // 提取一行
    auto row = mat(row_idx, _);
    for (int j = 0; j < size(row); ++j) {
        // 处理 row(j)
    }
    
    // 提取一列
    auto col = mat(_, col_idx);
    for (int i = 0; i < size(col); ++i) {
        // 处理 col(i)
    }
}
```

**示例 2：分块处理**

```cpp
template <class Tensor>
__device__ void process_tiles(Tensor const& tensor) {
    // 分成 8x8 的 tile
    auto tiled = zipped_divide(tensor, make_shape(_8{}, _8{}));
    
    // 处理每个 tile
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

## 4.3 Partitioning（分区）操作

Partitioning 是将 Tensor 在多个线程或线程组之间分配的操作。这是并行编程的核心。

### Inner Partitioning（内部分区）

Inner partitioning 保留"tile"模式，用于给每个线程分配一个完整的 tile：

```cpp
// 原始 Tensor
auto tensor = make_tensor(ptr, make_shape(128, 256));

// 定义 tile 大小
auto tiler = make_shape(_16{}, _32{});

// 分块
auto tiled = zipped_divide(tensor, tiler);  // ((16, 32), (8, 8))

// 给每个 threadblock 分配一个 tile
int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
auto tb_tile = tiled(_, tb_idx);  // (16, 32)
```

CuTe 提供了 `inner_partition` 函数简化这个操作：

```cpp
auto tensor = make_tensor(ptr, make_shape(128, 256));
auto tiler = make_shape(_16{}, _32{});
int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;

// 等价于上面的 zipped_divide + slice
auto tb_tile = inner_partition(tensor, tiler, tb_idx);  // (16, 32)
```

**别名**：`local_tile` 是 `inner_partition` 的另一个名字。

### Outer Partitioning（外部分区）

Outer partitioning 保留"rest"模式，用于给每个线程分配跨多个 tile 的元素：

```cpp
auto tensor = make_tensor(ptr, make_shape(128, 256));
auto tiler = make_shape(_16{}, _32{});

auto tiled = zipped_divide(tensor, tiler);  // ((16, 32), (8, 8))

// 给每个线程分配一个元素位置，跨所有 tile
int tid = threadIdx.x;
auto thread_elements = tiled(tid, _);  // (8, 8)
// 这个线程负责每个 tile 的第 tid 个元素
```

CuTe 提供了 `outer_partition` 函数：

```cpp
auto tensor = make_tensor(ptr, make_shape(128, 256));
auto tiler = make_shape(_16{}, _32{});
int tid = threadIdx.x;

auto thread_elements = outer_partition(tensor, tiler, tid);  // (8, 8)
```

### Local Partitioning（局部分区）

`local_partition` 是一个更高级的分区函数，它接受一个 Layout 而不是简单的 tiler：

```cpp
// 定义线程布局：8x8 的线程，行主序
auto thread_layout = make_layout(make_shape(_8{}, _8{}),
                                make_stride(_8{}, _1{}));

auto tensor = make_tensor(ptr, make_shape(128, 256));
int tid = threadIdx.x;

// 根据线程布局分区
auto thread_data = local_partition(tensor, thread_layout, tid);
```

`local_partition` 的工作流程：
1. 将线程 ID 转换为线程坐标（使用 Layout 的逆映射）
2. 创建一个 tiler（与 thread_layout 形状相同）
3. 调用 `outer_partition`

### Thread-Value (TV) Partitioning

TV partitioning 是一种更灵活的分区策略，它显式地定义了线程和值之间的映射关系。

```cpp
// 定义 TV Layout：8 个线程，每个线程 4 个值
// 映射到 4x8 的 Tensor
auto tv_layout = Layout<Shape <Shape <_2, _4>, Shape <_2, _2>>,
                       Stride<Stride<_8, _1>, Stride<_4, _16>>>{};
// (T8, V4) -> (M4, N8)

// 原始 Tensor
auto tensor = make_tensor<float>(Shape<_4, _8>{}, LayoutRight{});

// 应用 TV layout
auto tv_tensor = composition(tensor, tv_layout);  // (8, 4)

// 每个线程获取自己的 4 个值
int tid = threadIdx.x;
auto thread_values = tv_tensor(tid, _);  // (4)
```

**TV Layout 的优势**：
- 完全控制数据分配模式
- 可以实现复杂的交错模式
- 优化内存访问模式（如 bank conflict 避免）

### Partitioning 实战示例

**示例 1：Threadblock 级别的分区**

```cpp
__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K) {
    // 全局内存 Tensor
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, K));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(K, N));
    
    // Threadblock tile 大小
    auto tb_tiler = make_shape(_128{}, _128{});
    
    // 分配给当前 threadblock 的 tile
    int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
    auto tb_A = inner_partition(gmem_A, make_shape(_128{}, _K{}), blockIdx.y);
    auto tb_B = inner_partition(gmem_B, make_shape(_K{}, _128{}), blockIdx.x);
    
    // ... 继续处理
}
```

**示例 2：Thread 级别的分区**

```cpp
__device__ void thread_partition_example() {
    __shared__ float smem[128 * 128];
    auto smem_tensor = make_tensor(make_smem_ptr(smem), 
                                  make_shape(_128{}, _128{}));
    
    // 定义每个线程处理的数据模式：8x8
    auto thread_tiler = make_shape(_8{}, _8{});
    
    // 当前线程的数据
    int tid = threadIdx.x;
    auto thread_data = local_partition(smem_tensor, thread_tiler, tid);
    
    // thread_data 的形状取决于 smem_tensor 和 thread_tiler 的大小
    // 如果有 256 个线程，每个线程得到 (8, 8) / 256 的数据
}
```

**示例 3：多级分区**

```cpp
__global__ void multi_level_partition() {
    // 全局 Tensor：1024x1024
    auto gmem = make_tensor(make_gmem_ptr(ptr), make_shape(1024, 1024));
    
    // 第一级：Threadblock 分区（每个 TB 处理 128x128）
    auto tb_tile = inner_partition(gmem, make_shape(_128{}, _128{}), 
                                  blockIdx.x + blockIdx.y * gridDim.x);
    
    // 第二级：Warp 分区（每个 warp 处理 32x32）
    int warp_id = threadIdx.x / 32;
    auto warp_tile = inner_partition(tb_tile, make_shape(_32{}, _32{}), warp_id);
    
    // 第三级：Thread 分区（每个线程处理 8x8）
    int lane_id = threadIdx.x % 32;
    auto thread_tile = local_partition(warp_tile, make_shape(_8{}, _8{}), lane_id);
    
    // 现在 thread_tile 是当前线程负责的数据
}
```

## 4.4 组合使用：Tiling + Slicing + Partitioning

在实际应用中，这三种操作经常组合使用：

```cpp
template <class GmemA, class GmemB, class GmemC>
__global__ void gemm_kernel(GmemA gmem_A, GmemB gmem_B, GmemC gmem_C) {
    // 1. Threadblock 级别的 tiling
    auto tb_A = inner_partition(gmem_A, TB_TILE_M, blockIdx.y);
    auto tb_B = inner_partition(gmem_B, TB_TILE_N, blockIdx.x);
    auto tb_C = inner_partition(gmem_C, make_shape(TB_TILE_M, TB_TILE_N),
                               blockIdx.x + blockIdx.y * gridDim.x);
    
    // 2. 进一步分块用于流水线
    auto tiled_A = zipped_divide(tb_A, make_shape(TILE_M, TILE_K));
    auto tiled_B = zipped_divide(tb_B, make_shape(TILE_K, TILE_N));
    
    // 3. Thread 级别的分区
    auto thread_A = local_partition(tiled_A, THREAD_LAYOUT, threadIdx.x);
    auto thread_B = local_partition(tiled_B, THREAD_LAYOUT, threadIdx.x);
    
    // 4. 主循环：遍历 K 维度
    for (int k = 0; k < size<1>(tiled_A); ++k) {
        // 5. Slicing：提取当前 K-tile
        auto A_k = tiled_A(_, k);
        auto B_k = tiled_B(_, k);
        
        // 6. 加载到共享内存并计算
        // ...
    }
}
```

## 4.5 小结

本节介绍了 Tensor 的三大高级操作：

1. **Tiling（分块）**
   - `zipped_divide`：压缩分块
   - `tiled_divide`：分层分块
   - `logical_divide`：逻辑分块
   - `flat_divide`：扁平分块

2. **Slicing（切片）**
   - 使用 `_` 保留维度
   - 支持多维和层次化切片
   - 返回新的 Tensor 视图

3. **Partitioning（分区）**
   - `inner_partition`：保留 tile 模式
   - `outer_partition`：保留 rest 模式
   - `local_partition`：基于 Layout 的分区
   - TV partitioning：线程-值映射

这些操作是实现高性能 GPU 算法的基础，在下一节中，我们将通过实际案例展示如何组合使用这些操作。



---

本节通过几个完整的实战案例，展示如何在实际 GPU 编程中使用 CuTe Tensor。

## 5.1 案例 1：从全局内存复制子块到寄存器

这是一个基础但非常常见的操作：从全局内存中复制一个子块到寄存器进行处理。

### 问题描述

给定一个全局内存中的矩阵（任意 Layout），我们需要：
1. 提取矩阵的某些行
2. 将这些行复制到寄存器
3. 对寄存器中的数据执行某些操作

### 传统 CUDA 实现

```cuda
__global__ void process_rows_cuda(float* matrix, int M, int N) {
    int row_start = blockIdx.x * 8;  // 每个 block 处理 8 行
    
    // 手动分配寄存器数组
    float local_data[8 * 16];  // 假设每行取 16 个元素
    
    // 手动复制
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 16; ++j) {
            if (row_start + i < M && j < N) {
                local_data[i * 16 + j] = matrix[(row_start + i) * N + j];
            }
        }
    }
    
    // 处理数据
    for (int i = 0; i < 8 * 16; ++i) {
        local_data[i] = local_data[i] * 2.0f;  // 示例操作
    }
    
    // 写回（省略）
}
```

### CuTe 实现

```cpp
__global__ void process_rows_cute(float* matrix_ptr, int M, int N) {
    // 创建全局内存 Tensor（可以是任意 Layout）
    auto gmem = make_tensor(make_gmem_ptr(matrix_ptr), 
                           make_shape(M, N));
    
    // 创建寄存器 Tensor（静态大小）
    auto rmem = make_tensor<float>(Shape<_8, _16>{});
    
    // 计算当前 block 处理的行范围
    int row_start = blockIdx.x * 8;
    
    // 提取子块（使用 slicing）
    auto gmem_slice = gmem(make_coord(row_start, _), make_coord(_, 16));
    
    // 复制到寄存器
    copy(gmem_slice, rmem);
    
    // 处理数据（使用 Tensor 接口）
    for (int i = 0; i < size(rmem); ++i) {
        rmem(i) = rmem(i) * 2.0f;
    }
    
    // 写回（省略）
}
```

### 优势对比

| 方面 | 传统 CUDA | CuTe |
|------|-----------|------|
| 索引计算 | 手动计算 `(row_start + i) * N + j` | 自动处理 |
| 布局无关性 | 硬编码行主序 | 支持任意 Layout |
| 边界检查 | 手动检查 | 可以使用 `copy_if` |
| 代码可读性 | 较低 | 高 |
| 类型安全 | 无 | 编译期检查 |

## 5.2 案例 2：矩阵转置

矩阵转置是一个经典的内存访问模式优化问题。

### 问题描述

将一个 MxN 的矩阵转置为 NxM 的矩阵，要求：
- 使用共享内存避免全局内存的非合并访问
- 避免共享内存的 bank conflict

### CuTe 实现

```cpp
template <int TILE_M, int TILE_N>
__global__ void transpose_kernel(float* A_ptr, float* B_ptr, int M, int N) {
    // 全局内存 Tensor
    auto gmem_A = make_tensor(make_gmem_ptr(A_ptr), 
                             make_shape(M, N));
    auto gmem_B = make_tensor(make_gmem_ptr(B_ptr), 
                             make_shape(N, M));
    
    // 共享内存（添加 padding 避免 bank conflict）
    __shared__ float smem_data[TILE_M][TILE_N + 1];
    auto smem = make_tensor(make_smem_ptr(&smem_data[0][0]), 
                           make_shape(Int<TILE_M>{}, Int<TILE_N>{}),
                           make_stride(Int<TILE_N + 1>{}, Int<1>{}));
    
    // 计算当前 tile 的位置
    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x;
    
    // 从全局内存加载到共享内存
    auto gmem_tile = gmem_A(make_coord(tile_m * TILE_M, _),
                           make_coord(_, tile_n * TILE_N));
    
    // 线程级分区
    auto thread_layout = make_layout(make_shape(Int<32>{}, Int<8>{}));
    auto thread_gmem = local_partition(gmem_tile, thread_layout, threadIdx.x);
    auto thread_smem = local_partition(smem, thread_layout, threadIdx.x);
    
    // 复制：gmem -> smem
    copy(thread_gmem, thread_smem);
    __syncthreads();
    
    // 转置：从共享内存读取时交换索引
    auto gmem_tile_T = gmem_B(make_coord(tile_n * TILE_N, _),
                             make_coord(_, tile_m * TILE_M));
    
    // 重新分区（转置后的模式）
    auto thread_gmem_T = local_partition(gmem_tile_T, thread_layout, threadIdx.x);
    
    // 从共享内存读取时，使用转置的索引
    for (int i = 0; i < size(thread_smem); ++i) {
        // 计算转置后的坐标
        auto coord = thread_smem.layout()(i);
        auto coord_T = make_coord(get<1>(coord), get<0>(coord));
        thread_gmem_T(i) = smem(coord_T);
    }
}
```

### 关键技术点

1. **Padding 避免 bank conflict**：
   ```cpp
   make_stride(Int<TILE_N + 1>{}, Int<1>{})  // +1 padding
   ```

2. **线程级分区**：
   ```cpp
   auto thread_layout = make_layout(make_shape(Int<32>{}, Int<8>{}));
   auto thread_data = local_partition(tensor, thread_layout, threadIdx.x);
   ```

3. **坐标转置**：
   ```cpp
   auto coord_T = make_coord(get<1>(coord), get<0>(coord));
   ```

## 5.3 案例 3：分块矩阵乘法（简化版）

这是一个简化的 GEMM 实现，展示 Tensor 操作的组合使用。

### 问题描述

计算 C = A × B，其中：
- A: MxK 矩阵
- B: KxN 矩阵
- C: MxN 矩阵

使用分块算法，每个 threadblock 计算 C 的一个 tile。

### CuTe 实现

```cpp
template <int BM, int BN, int BK>
__global__ void gemm_simple(float* A_ptr, float* B_ptr, float* C_ptr,
                           int M, int N, int K) {
    // 全局内存 Tensor
    auto gmem_A = make_tensor(make_gmem_ptr(A_ptr), make_shape(M, K));
    auto gmem_B = make_tensor(make_gmem_ptr(B_ptr), make_shape(K, N));
    auto gmem_C = make_tensor(make_gmem_ptr(C_ptr), make_shape(M, N));
    
    // 共享内存
    __shared__ float smem_A_data[BM * BK];
    __shared__ float smem_B_data[BK * BN];
    
    auto smem_A = make_tensor(make_smem_ptr(smem_A_data), 
                             make_shape(Int<BM>{}, Int<BK>{}));
    auto smem_B = make_tensor(make_smem_ptr(smem_B_data), 
                             make_shape(Int<BK>{}, Int<BN>{}));
    
    // 寄存器累加器
    auto acc = make_tensor<float>(Shape<_8, _8>{});
    clear(acc);  // 初始化为 0
    
    // 当前 threadblock 负责的 C tile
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
        
        // 线程级分区并复制
        auto thread_layout = make_layout(make_shape(Int<256>{}));
        
        auto thr_gmem_A = local_partition(gmem_A_tile, thread_layout, threadIdx.x);
        auto thr_smem_A = local_partition(smem_A, thread_layout, threadIdx.x);
        copy(thr_gmem_A, thr_smem_A);
        
        auto thr_gmem_B = local_partition(gmem_B_tile, thread_layout, threadIdx.x);
        auto thr_smem_B = local_partition(smem_B, thread_layout, threadIdx.x);
        copy(thr_gmem_B, thr_smem_B);
        
        __syncthreads();
        
        // 2. 计算：从共享内存读取，累加到寄存器
        // 为简化，这里使用简单的循环（实际应该使用 MMA 或优化的 gemm）
        for (int k = 0; k < BK; ++k) {
            for (int m = 0; m < 8; ++m) {
                for (int n = 0; n < 8; ++n) {
                    int gm = threadIdx.x / 32 * 8 + m;
                    int gn = threadIdx.x % 32 * 8 + n;
                    if (gm < BM && gn < BN) {
                        acc(m, n) += smem_A(gm, k) * smem_B(k, gn);
                    }
                }
            }
        }
        
        __syncthreads();
    }
    
    // 3. 写回结果
    auto thr_acc = local_partition(acc, make_shape(Int<256>{}), threadIdx.x);
    auto thr_C = local_partition(gmem_C_tile, make_shape(Int<256>{}), threadIdx.x);
    copy(thr_acc, thr_C);
}
```

### 代码结构分析

1. **三级内存层次**：
   - 全局内存：`gmem_A`, `gmem_B`, `gmem_C`
   - 共享内存：`smem_A`, `smem_B`
   - 寄存器：`acc`

2. **分块策略**：
   - Threadblock 级：每个 block 处理 C 的一个 BM×BN tile
   - K 维度分块：每次加载 BK 列/行

3. **数据流**：
   ```
   gmem_A/B -> smem_A/B -> 计算 -> acc -> gmem_C
   ```

4. **Tensor 操作组合**：
   - Slicing：提取 tile
   - Partitioning：分配给线程
   - Copy：数据移动
   - Clear：初始化

## 5.4 案例 4：使用 TV Layout 的向量化加载

这个案例展示如何使用 Thread-Value Layout 实现高效的向量化内存访问。

### 问题描述

从全局内存加载一个 32×128 的矩阵到共享内存，要求：
- 使用 128 个线程
- 每个线程加载 32 个元素（向量化）
- 优化内存访问模式

### CuTe 实现

```cpp
__global__ void vectorized_load_kernel(float* gmem_ptr) {
    // 全局内存 Tensor：32×128
    auto gmem = make_tensor(make_gmem_ptr(gmem_ptr), 
                           make_shape(_32{}, _128{}));
    
    // 共享内存
    __shared__ float smem_data[32 * 128];
    auto smem = make_tensor(make_smem_ptr(smem_data), 
                           make_shape(_32{}, _128{}));
    
    // 定义 TV Layout：128 个线程，每个线程 32 个值
    // 映射策略：每个线程处理一列
    auto tv_layout = make_layout(
        make_shape(Int<128>{}, Int<32>{}),  // (Thread, Value)
        make_stride(Int<1>{}, Int<128>{})   // 列主序
    );
    
    // 应用 TV layout 到全局内存 Tensor
    auto tv_gmem = composition(gmem, tv_layout);  // (128, 32)
    auto tv_smem = composition(smem, tv_layout);  // (128, 32)
    
    // 每个线程获取自己的 32 个值
    int tid = threadIdx.x;
    auto thread_gmem = tv_gmem(tid, _);  // (32)
    auto thread_smem = tv_smem(tid, _);  // (32)
    
    // 向量化复制（CuTe 会自动向量化）
    copy(thread_gmem, thread_smem);
}
```

### TV Layout 的优势

1. **合并访问**：所有线程访问连续的内存地址
2. **向量化**：每个线程的 32 个元素可以用向量指令加载
3. **灵活性**：可以轻松改变访问模式

### 不同的 TV Layout 模式

```cpp
// 模式 1：列主序（每个线程一列）
auto tv_col = make_layout(
    make_shape(Int<128>{}, Int<32>{}),
    make_stride(Int<1>{}, Int<128>{})
);

// 模式 2：行主序（每个线程一行）
auto tv_row = make_layout(
    make_shape(Int<32>{}, Int<128>{}),
    make_stride(Int<128>{}, Int<1>{})
);

// 模式 3：交错模式（避免 bank conflict）
auto tv_interleaved = make_layout(
    make_shape(make_shape(Int<32>{}, Int<4>{}), Int<32>{}),
    make_stride(make_stride(Int<4>{}, Int<1>{}), Int<128>{})
);
```

## 5.5 性能优化技巧总结

### 1. 使用静态 Shape 和 Stride

```cpp
// 好：编译期已知，零开销
auto tensor = make_tensor(ptr, Shape<_8, _16>{});

// 不好：运行时确定，可能有开销
int m = 8, n = 16;
auto tensor = make_tensor(ptr, make_shape(m, n));
```

### 2. 合理使用内存空间标记

```cpp
// 好：标记内存空间，算法可以优化
auto gmem = make_tensor(make_gmem_ptr(ptr), shape);
auto smem = make_tensor(make_smem_ptr(smem_ptr), shape);

// 不好：未标记，失去优化机会
auto tensor = make_tensor(ptr, shape);
```

### 3. 避免不必要的 Tensor 复制

```cpp
// 好：按引用传递
template <class Tensor>
__device__ void process(Tensor const& tensor) { }

// 不好：按值传递（可能深拷贝）
template <class Tensor>
__device__ void process(Tensor tensor) { }
```

### 4. 利用 Tensor 的类型信息

```cpp
// 编译期检查
template <class Tensor>
__device__ void process(Tensor const& tensor) {
    static_assert(rank(tensor) == 2, "Requires 2D tensor");
    static_assert(is_static<decltype(size<0>(tensor))>::value, 
                 "First dimension must be static");
    // ...
}
```

## 5.6 小结

本节通过五个实战案例展示了 CuTe Tensor 的实际应用：

1. **子块复制**：基础的数据移动操作
2. **矩阵转置**：优化内存访问模式
3. **分块 GEMM**：组合使用多种 Tensor 操作
4. **向量化加载**：使用 TV Layout 优化访问
5. **性能优化**：最佳实践总结

这些案例涵盖了 GPU 编程中最常见的模式，掌握这些技术后，你将能够使用 CuTe 编写高效、可维护的 GPU 代码。

在后续章节中，我们将学习更高级的 CuTe 操作，如 composition、partition 的深入应用，以及如何在 CUTLASS 中使用这些技术实现高性能的 GEMM。

