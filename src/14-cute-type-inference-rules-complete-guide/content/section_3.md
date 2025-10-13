# 3. 类型推导的实战应用与最佳实践

本节通过实际案例展示类型推导在 GEMM、数据分区等场景中的应用，并总结最佳实践。

## 3.1 矩阵乘法中的类型推导

### GEMM Tile 的类型推导

**完整的 GEMM Tile 示例**：

```cpp
#include <cute/tensor.hpp>
using namespace cute;

// GEMM 配置（编译时常量）
constexpr int TILE_M = 128;
constexpr int TILE_N = 128;
constexpr int TILE_K = 16;

template <typename TA, typename TB, typename TC>
__global__ void gemm_kernel(TA const* A, TB const* B, TC* C,
                            int M, int N, int K) {
    // 1. Global Memory Layout（编译时 Tile 大小）
    auto gmem_layout_a = make_layout(
        make_shape(Int<TILE_M>{}, Int<TILE_K>{}),
        make_stride(Int<K>{}, Int<1>{})  // 行主序
    );
    
    auto gmem_layout_b = make_layout(
        make_shape(Int<TILE_K>{}, Int<TILE_N>{}),
        make_stride(Int<N>{}, Int<1>{})
    );
    
    // 2. Shared Memory Layout（编译时大小）
    __shared__ TA smem_a[TILE_M * TILE_K];
    __shared__ TB smem_b[TILE_K * TILE_N];
    
    auto smem_layout_a = make_layout(
        make_shape(Int<TILE_M>{}, Int<TILE_K>{}),
        make_stride(Int<TILE_K>{}, Int<1>{})
    );
    
    // 3. Thread Layout（编译时线程数）
    auto thread_layout = make_layout(
        make_shape(Int<32>{}, Int<4>{})  // 32×4 = 128 threads
    );
    
    // 4. 创建 Tensor
    int block_m = blockIdx.x;
    int block_n = blockIdx.y;
    
    auto gA = make_tensor(make_gmem_ptr(A + block_m * TILE_M * K),
                          gmem_layout_a);
    auto gB = make_tensor(make_gmem_ptr(B + block_n * TILE_N),
                          gmem_layout_b);
    
    auto sA = make_tensor(make_smem_ptr(smem_a), smem_layout_a);
    auto sB = make_tensor(make_smem_ptr(smem_b), smem_layout_b);
    
    // 5. 线程分区（类型推导自动处理）
    auto thr_copy_a = local_partition(sA, thread_layout, threadIdx.x);
    auto thr_copy_b = local_partition(sB, thread_layout, threadIdx.x);
    
    // 类型推导结果：
    // thr_copy_a: Tensor<TA*, Layout<Shape<Int<4>, Int<4>>, ...>>
    // 每个线程负责 4×4 的数据块
}
```

**类型推导的传播**：

```
Global Memory Tensor:
├─ Pointer: TA const*
├─ Layout: Layout<Shape<Int<128>, Int<16>>, Stride<Int<K>, Int<1>>>
└─ 类型：Tensor<TA const*, Layout<...>>

Shared Memory Tensor:
├─ Pointer: __shared__ TA*
├─ Layout: Layout<Shape<Int<128>, Int<16>>, Stride<Int<16>, Int<1>>>
└─ 类型：Tensor<__shared__ TA*, Layout<...>>

Thread Partition:
├─ 输入：Shared Memory Tensor
├─ Thread Layout：Layout<Shape<Int<32>, Int<4>>, ...>
└─ 输出：Tensor<__shared__ TA*, Layout<Shape<Int<4>, Int<4>>, ...>>
```

### 数据分区的类型推导

**线程到数据的映射**：

```cpp
// A 矩阵的分区
auto gmem_a = make_tensor(ptr_a, make_shape(Int<128>{}, Int<16>{}));

// 线程布局：32×4 = 128 threads
auto thread_layout = make_layout(make_shape(Int<32>{}, Int<4>{}));

// 每个线程的数据分区
auto thread_data = local_partition(gmem_a, thread_layout, threadIdx.x);

// 类型推导：
// - gmem_a: Tensor<float*, Layout<Shape<Int<128>, Int<16>>, ...>>
// - thread_layout: Layout<Shape<Int<32>, Int<4>>, ...>
// - thread_data: Tensor<float*, Layout<Shape<Int<4>, Int<4>>, ...>>
//   每个线程负责 4×4 = 16 个元素
```

**完整的数据流**：

```cpp
// 1. Global Memory → Shared Memory
auto gA = make_tensor(gmem_ptr_a, gmem_layout_a);
auto sA = make_tensor(smem_ptr_a, smem_layout_a);

// 2. 线程分区
auto thr_gA = local_partition(gA, thread_layout, threadIdx.x);
auto thr_sA = local_partition(sA, thread_layout, threadIdx.x);

// 3. 拷贝（类型自动匹配）
copy(thr_gA, thr_sA);

// 类型推导确保：
// - thr_gA 和 thr_sA 的 Shape 匹配
// - 拷贝操作是类型安全的
```

## 3.2 TMA 操作中的类型推导

### TMA Descriptor 的类型推导

**TMA Tensor Map 创建**：

```cpp
// TMA 配置
auto tma_shape = make_shape(Int<128>{}, Int<128>{});
auto tma_stride = make_stride(Int<128>{}, Int<1>{});

// 创建 TMA Descriptor
auto tma_desc = make_tma_copy(
    SM90_TMA_LOAD{},
    make_tensor(gmem_ptr, make_layout(tma_shape, tma_stride)),
    smem_layout,
    make_shape(Int<16>{}, Int<16>{})  // Box shape
);

// 类型推导：
// - TMA Descriptor 包含编译时的 Shape 和 Stride 信息
// - 运行时只需要执行 TMA 指令，无需计算索引
```

### TMA Copy 的类型推导

**异步拷贝**：

```cpp
// TMA 拷贝
auto src_tensor = make_tensor(gmem_ptr, gmem_layout);
auto dst_tensor = make_tensor(smem_ptr, smem_layout);

// 类型推导确保：
// - src 和 dst 的 Shape 兼容
// - TMA 硬件支持的数据类型
copy(tma_desc, src_tensor, dst_tensor);
```

## 3.3 类型推导的最佳实践

### 设计原则

**原则 1：最大化编译时计算**

```cpp
// 好：使用编译时常量
constexpr int TILE_SIZE = 16;
auto layout = make_layout(make_shape(Int<TILE_SIZE>{}, Int<TILE_SIZE>{}));

// 不好：使用运行时变量
int tile_size = 16;
auto layout = make_layout(make_shape(tile_size, tile_size));
```

**原则 2：保持类型安全**

```cpp
// 好：使用强类型
auto shape = make_shape(Int<16>{}, Int<32>{});
auto m = get<0>(shape);  // m 是 Int<16>

// 不好：转换为 int
int m_int = get<0>(shape);  // 丢失编译时信息
```

**原则 3：简化类型推导**

```cpp
// 好：让编译器推导
auto layout = make_layout(make_shape(Int<16>{}, Int<32>{}));

// 不好：手动指定复杂类型
Layout<Shape<Int<16>, Int<32>>, Stride<Int<32>, Int<1>>> layout = 
    make_layout(make_shape(Int<16>{}, Int<32>{}));
```

### 调试技巧

**技巧 1：使用 `cute::print`**

```cpp
auto layout = make_layout(make_shape(Int<16>{}, Int<32>{}));

// 打印 Layout 信息
if (threadIdx.x == 0) {
    cute::print("Layout: ");
    cute::print(layout);
    cute::print("\n");
}
// 输出：Layout: ((16,32):(32,1))
```

**技巧 2：使用编译时断言**

```cpp
auto layout = make_layout(make_shape(Int<16>{}, Int<32>{}));

// 验证 Shape
static_assert(size<0>(layout) == 16, "Shape mismatch");
static_assert(size<1>(layout) == 32, "Shape mismatch");
```

**技巧 3：逐步调试**

```cpp
// 从简单开始
auto shape = make_shape(Int<16>{}, Int<32>{});
cute::print(shape);  // 验证 Shape

auto stride = make_stride(Int<32>{}, Int<1>{});
cute::print(stride);  // 验证 Stride

auto layout = make_layout(shape, stride);
cute::print(layout);  // 验证 Layout
```

### 性能优化指南

**优化 1：编译时 vs 运行时的权衡**

```cpp
// 场景 1：固定大小的 Tile（使用编译时常量）
constexpr int TILE_M = 128;
auto tile_shape = make_shape(Int<TILE_M>{}, Int<TILE_M>{});
// 优势：零运行时开销

// 场景 2：动态大小的矩阵（使用运行时变量）
int M = ...;  // 从输入获取
auto matrix_shape = make_shape(M, M);
// 必要性：支持不同的输入大小
```

**优化 2：减少类型复杂度**

```cpp
// 不好：过度嵌套的类型
auto complex_layout = composition(
    composition(layout1, layout2),
    composition(layout3, layout4)
);

// 好：简化类型层次
auto intermediate = composition(layout1, layout2);
auto final_layout = composition(intermediate, layout3);
```

**优化 3：利用编译器优化**

```cpp
// 编译器可以优化编译时常量
auto layout = make_layout(make_shape(Int<16>{}, Int<32>{}));

// 索引计算在编译时完成
auto idx = layout(Int<5>{}, Int<10>{});  // 编译时计算：170

// 运行时代码：
// mov eax, 170  ; 直接使用常量，无需计算
```

### 常见误区总结

**误区 1：过度使用编译时常量**

```cpp
// 不好：所有参数都是编译时常量
template <int M, int N, int K>
void gemm(...) {
    // 问题：需要为每种大小编译一个版本
}

// 好：平衡编译时和运行时
template <int TILE_M, int TILE_N>
void gemm(int M, int N, int K, ...) {
    // Tile 大小是编译时常量
    // 矩阵大小是运行时变量
}
```

**误区 2：忽略类型安全**

```cpp
// 不好：使用 int 丢失类型信息
int m = 16, n = 32;
auto layout = make_layout(make_shape(m, n));

// 好：使用编译时常量保持类型安全
auto layout = make_layout(make_shape(Int<16>{}, Int<32>{}));
```

**误区 3：不理解类型推导规则**

```cpp
// 错误：期望编译时计算，但使用了运行时变量
int tile_size = 16;
auto layout = make_layout(make_shape(tile_size, tile_size));
auto idx = layout(5, 10);  // 运行时计算，不是编译时！

// 正确：使用编译时常量
constexpr int TILE_SIZE = 16;
auto layout = make_layout(make_shape(Int<TILE_SIZE>{}, Int<TILE_SIZE>{}));
auto idx = layout(Int<5>{}, Int<10>{});  // 编译时计算
```

## 本节小结

本节通过实战案例展示了类型推导的应用：

1. **GEMM 案例**：完整的矩阵乘法类型推导流程
2. **TMA 案例**：TMA 操作中的类型推导
3. **最佳实践**：设计原则、调试技巧、性能优化

**关键要点**：

- 在实际应用中，平衡编译时常量和运行时变量
- 使用类型推导简化代码，提高安全性
- 理解类型推导规则有助于优化性能
- 避免常见误区，正确使用类型系统

**实践建议**：

1. 从简单的例子开始，逐步理解类型推导
2. 使用 `cute::print` 和编译时断言调试
3. 在实际项目中应用类型推导优化代码
4. 持续学习 CuTe 的高级特性

掌握类型推导是成为 CuTe 专家的关键一步。通过不断实践，你将能够编写高性能、类型安全的 GPU 代码。

