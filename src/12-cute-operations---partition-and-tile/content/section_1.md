# 1. 分区和分块操作概述

## 1.1 为什么需要分区和分块

在 GPU 编程中，数据的组织和分配是性能优化的核心。一个典型的 GPU 程序需要处理以下问题：

### 问题 1：如何将大数据分配给多个线程块？

假设我们有一个 1024×1024 的矩阵，需要用 256 个线程块处理。每个线程块应该处理哪部分数据？

```cuda
// 传统 CUDA 方式：手动计算
__global__ void kernel(float* data, int M, int N) {
    int block_m = blockIdx.y * TILE_M;
    int block_n = blockIdx.x * TILE_N;
    
    // 每个 block 处理 [block_m:block_m+TILE_M, block_n:block_n+TILE_N]
    for (int i = 0; i < TILE_M; ++i) {
        for (int j = 0; j < TILE_N; ++j) {
            int global_i = block_m + i;
            int global_j = block_n + j;
            if (global_i < M && global_j < N) {
                data[global_i * N + global_j] = /* ... */;
            }
        }
    }
}
```

这种方式的问题：
- 索引计算复杂且容易出错
- 边界检查繁琐
- 难以改变分块策略

### 问题 2：如何在线程块内进一步分配数据给线程？

每个线程块内有 256 个线程，如何分配 64×64 的数据块？

```cuda
// 传统方式：更复杂的索引计算
__global__ void kernel(float* data) {
    int thread_m = threadIdx.y;
    int thread_n = threadIdx.x;
    
    // 每个线程处理多个元素
    for (int i = thread_m; i < TILE_M; i += blockDim.y) {
        for (int j = thread_n; j < TILE_N; j += blockDim.x) {
            // 处理 data[i][j]
        }
    }
}
```

### 问题 3：如何实现复杂的数据分配模式？

某些算法需要特殊的数据分配模式，例如：
- 交错分配（避免 bank conflict）
- 循环分配（负载均衡）
- 分层分配（多级并行）

传统 CUDA 实现这些模式需要大量的索引计算代码。

## 1.2 CuTe 的解决方案

CuTe 通过 **Layout 代数** 提供了优雅的解决方案。核心思想是：

> **将数据分配问题转化为 Layout 的数学运算**

### Division（除法）操作

Division 将一个 Layout 分解成两部分：
- **Tile**：每个分块的内部结构
- **Rest**：分块的排列方式

```cpp
// 原始 Layout：1024×1024
auto layout = make_layout(make_shape(1024, 1024));

// 分成 64×64 的 tile
auto tiler = make_shape(_64{}, _64{});

// Division 操作
auto divided = logical_divide(layout, tiler);
// 结果：((64, 64), (16, 16))
//       ^^^^^^^^  ^^^^^^^^^^
//       tile 内部  tile 排列
```

### Product（乘法）操作

Product 将一个 Layout 复制多次，形成更大的 Layout：

```cpp
// 基础 tile：64×64
auto tile = make_layout(make_shape(_64{}, _64{}));

// 复制成 16×16 的排列
auto replication = make_layout(make_shape(_16{}, _16{}));

// Product 操作
auto product = logical_product(tile, replication);
// 结果：((64, 16), (64, 16))
//       ^^^^^^^^  ^^^^^^^^^^
//       tile 内部  tile 排列
```

## 1.3 Division 和 Product 的关系

Division 和 Product 是互逆的操作：

```cpp
auto layout = make_layout(make_shape(1024, 1024));
auto tiler = make_shape(_64{}, _64{});

// Division
auto divided = logical_divide(layout, tiler);  // ((64,64), (16,16))

// Product（逆操作）
auto tile = layout<0>(divided);     // (64, 64)
auto rest = layout<1>(divided);     // (16, 16)
auto reconstructed = logical_product(tile, rest);
// reconstructed 等价于 layout
```

这种对偶性使得我们可以灵活地在"整体视图"和"分块视图"之间切换。

## 1.4 分区和分块的应用场景

### 场景 1：Threadblock 级别的数据分配

```cpp
// 全局数据
auto gmem = make_tensor(ptr, make_shape(M, N));

// 分成 threadblock tile
auto tb_tiler = make_shape(_128{}, _128{});
auto tiled = zipped_divide(gmem, tb_tiler);

// 每个 threadblock 获取自己的 tile
int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
auto tb_tile = tiled(_, tb_idx);  // (128, 128)
```

### 场景 2：Thread 级别的数据分配

```cpp
// Threadblock 的数据
auto tb_data = make_tensor(smem_ptr, make_shape(_128{}, _128{}));

// 分配给 256 个线程
auto thread_tiler = make_shape(_8{}, _8{});
auto tiled = zipped_divide(tb_data, thread_tiler);

// 每个线程获取自己的数据
auto thread_data = tiled(threadIdx.x, _);
```

### 场景 3：多级分块

```cpp
// 全局 -> Threadblock -> Warp -> Thread
auto gmem = make_tensor(ptr, make_shape(1024, 1024));

// 第一级：Threadblock
auto tb_tile = inner_partition(gmem, make_shape(_128{}, _128{}), 
                               blockIdx.x);

// 第二级：Warp
auto warp_tile = inner_partition(tb_tile, make_shape(_32{}, _32{}), 
                                warp_id);

// 第三级：Thread
auto thread_tile = local_partition(warp_tile, make_shape(_8{}, _8{}), 
                                  lane_id);
```

### 场景 4：复杂的分配模式

```cpp
// 使用 TV Layout 实现交错分配
auto tv_layout = make_layout(
    make_shape(make_shape(_32{}, _4{}), _8{}),  // (Thread, Value)
    make_stride(make_stride(_4{}, _1{}), _128{})
);

auto tensor = make_tensor(ptr, make_shape(_128{}, _256{}));
auto tv_tensor = composition(tensor, tv_layout);

// 每个线程获取交错的数据
auto thread_data = tv_tensor(threadIdx.x, _);
```

## 1.5 本章学习路线

本章将深入学习 CuTe 的分区和分块操作，内容组织如下：

### 第 2 节：Division 操作详解

- **logical_divide**：基础的除法操作
- **zipped_divide**：压缩分块（最常用）
- **tiled_divide**：分层分块
- **flat_divide**：扁平分块
- Division 的数学原理和实现

### 第 3 节：Product 操作详解

- **logical_product**：基础的乘法操作
- **blocked_product**：块状复制
- **raked_product**：交错复制
- **zipped_product** 和 **tiled_product**
- Product 的数学原理和实现

### 第 4 节：Partitioning 策略

- **inner_partition**：保留 tile 模式
- **outer_partition**：保留 rest 模式
- **local_partition**：基于 Layout 的分区
- **Thread-Value (TV) partitioning**
- 多级分区策略

### 第 5 节：实战案例

- GEMM 中的分块策略
- 卷积中的数据分配
- 优化内存访问模式
- 避免 bank conflict 的分区技巧

## 1.6 核心概念预览

在深入学习之前，先了解几个核心概念：

### Tiler（分块器）

Tiler 定义了如何分块。它可以是：

```cpp
// 1. 简单的 Shape
auto tiler = make_shape(_64{}, _64{});

// 2. Layout（包含 Shape 和 Stride）
auto tiler = make_layout(make_shape(_64{}, _64{}),
                        make_stride(_1{}, _64{}));

// 3. Tuple of Tilers（多模式）
auto tiler = make_tile(
    make_shape(_64{}, _64{}),  // 第一个模式的 tiler
    make_shape(_32{}, _32{})   // 第二个模式的 tiler
);
```

### Coordinate（坐标）

用于索引分块后的 Tensor：

```cpp
auto tiled = zipped_divide(tensor, tiler);

// 使用 _ 保留维度
auto tile_i = tiled(_, i);        // 第 i 个 tile
auto element_j = tiled(j, _);     // 每个 tile 的第 j 个元素

// 使用具体坐标
auto element = tiled(make_coord(2, 3), make_coord(1, 4));
// tile (1, 4) 的元素 (2, 3)
```

### Composition（组合）

Composition 是 Division 和 Product 的基础：

```cpp
// Division 的定义
auto divided = composition(layout, make_layout(tiler, complement(tiler)));

// Product 的定义
auto product = composition(layout, complement(layout));
```

理解 Composition 有助于理解 Division 和 Product 的工作原理。

## 1.7 数学基础

CuTe 的分区和分块操作建立在严格的数学基础上。

### Layout 作为函数

回顾 Layout 的定义：

> Layout 是从整数到整数的函数

```cpp
Layout: ℕ → ℕ
```

例如，`(4, 8):(2, 1)` 定义了函数：
```
f(i, j) = i * 2 + j * 1
```

### Division 的数学定义

Division 将函数 A 分解为两个函数的组合：

```
A ÷ B = A ∘ (B, B*)
```

其中：
- `B` 是 tiler（定义 tile 的内部结构）
- `B*` 是 B 的补集（定义 tile 的排列）
- `∘` 是函数组合

### Product 的数学定义

Product 将函数 A 复制多次：

```
A ⊗ B = (A, A* ∘ B)
```

其中：
- `A` 是基础 tile
- `A*` 是 A 的补集（定义复制的位置）
- `B` 定义复制的次数和顺序

### 对偶性

Division 和 Product 满足对偶关系：

```
(A ÷ B) ⊗ B ≈ A
(A ⊗ B) ÷ A ≈ B
```

这种对偶性在实际编程中非常有用。

## 1.8 性能考虑

### 静态 vs 动态

```cpp
// 静态：编译期计算，零开销
auto tiler = make_shape(_64{}, _64{});
auto divided = logical_divide(layout, tiler);

// 动态：运行时计算，可能有开销
int tile_size = 64;
auto tiler = make_shape(tile_size, tile_size);
auto divided = logical_divide(layout, tiler);
```

**建议**：尽可能使用静态 Shape 和 Stride。

### 内存访问模式

不同的分块策略会导致不同的内存访问模式：

```cpp
// 列主序分块：连续访问
auto tiler_col = make_layout(make_shape(_64{}, _64{}), LayoutLeft{});

// 行主序分块：跨步访问
auto tiler_row = make_layout(make_shape(_64{}, _64{}), LayoutRight{});
```

**建议**：根据算法特点选择合适的分块策略。

### 寄存器压力

分块大小会影响寄存器使用：

```cpp
// 小 tile：寄存器压力小，但可能增加循环开销
auto small_tile = make_shape(_8{}, _8{});

// 大 tile：寄存器压力大，但减少循环开销
auto large_tile = make_shape(_32{}, _32{});
```

**建议**：通过实验找到最佳的 tile 大小。

## 1.9 小结

本节介绍了分区和分块操作的基本概念：

1. **问题背景**：GPU 编程中的数据分配挑战
2. **CuTe 解决方案**：通过 Layout 代数实现优雅的分区和分块
3. **核心操作**：Division 和 Product
4. **应用场景**：多级分块、复杂分配模式
5. **数学基础**：Layout 作为函数，Division 和 Product 的定义
6. **性能考虑**：静态 vs 动态、内存访问、寄存器压力

在接下来的章节中，我们将深入学习每种操作的细节和应用。

