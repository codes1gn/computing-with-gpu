# 1. CuTe Tensor 抽象概述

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

