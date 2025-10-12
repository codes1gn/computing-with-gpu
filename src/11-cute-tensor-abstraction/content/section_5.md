# 5. 实战案例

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

