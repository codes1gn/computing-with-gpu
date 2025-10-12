# 2. Tensor 的基本操作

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

