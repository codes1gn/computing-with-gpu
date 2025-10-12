# 5. 实战案例

本节通过完整的实战案例，展示如何在实际 GPU 编程中组合使用 Composition、Coalesce 和 Slicing 操作。

## 5.1 案例 1：矩阵转置的多种实现

矩阵转置是一个经典问题，我们将展示使用 CuTe 的多种实现方式。

### 方法 1：使用 Composition 创建转置视图

```cpp
template <class Tensor>
auto transpose_view(Tensor const& tensor) {
    auto M = size<0>(tensor);
    auto N = size<1>(tensor);
    
    // 创建转置的访问模式
    auto transpose_layout = make_layout(make_shape(N, M),
                                       make_stride(1, N));
    
    // 使用 composition 创建转置视图
    return composition(tensor, transpose_layout);
}

// 使用
__global__ void transpose_kernel_v1(float* A, float* B, int M, int N) {
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, N));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(N, M));
    
    // 创建 A 的转置视图
    auto A_T = transpose_view(gmem_A);
    
    // 直接复制（A_T 和 B 的形状相同）
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < size(gmem_B)) {
        gmem_B(tid) = A_T(tid);
    }
}
```

### 方法 2：使用共享内存优化

```cpp
template <int TILE_M, int TILE_N>
__global__ void transpose_kernel_v2(float* A, float* B, int M, int N) {
    // 共享内存（添加 padding 避免 bank conflict）
    __shared__ float smem[TILE_M][TILE_N + 1];
    auto smem_tensor = make_tensor(make_smem_ptr(&smem[0][0]),
                                  make_shape(Int<TILE_M>{}, Int<TILE_N>{}),
                                  make_stride(Int<TILE_N + 1>{}, Int<1>{}));
    
    // 全局内存 Tensor
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, N));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(N, M));
    
    // 计算当前 tile 的位置
    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x;
    
    // 从 A 加载到共享内存
    auto gmem_A_tile = gmem_A(make_coord(tile_m * TILE_M, _),
                             make_coord(_, tile_n * TILE_N));
    
    // 线程级分区
    auto thread_layout = make_layout(make_shape(Int<256>{}));
    auto thread_gmem = local_partition(gmem_A_tile, thread_layout, threadIdx.x);
    auto thread_smem = local_partition(smem_tensor, thread_layout, threadIdx.x);
    
    // 复制：gmem -> smem
    copy(thread_gmem, thread_smem);
    __syncthreads();
    
    // 转置：从共享内存读取时交换索引
    auto gmem_B_tile = gmem_B(make_coord(tile_n * TILE_N, _),
                             make_coord(_, tile_m * TILE_M));
    
    // 创建转置的共享内存视图
    auto smem_T = transpose_view(smem_tensor);
    
    auto thread_gmem_B = local_partition(gmem_B_tile, thread_layout, threadIdx.x);
    auto thread_smem_T = local_partition(smem_T, thread_layout, threadIdx.x);
    
    // 复制：smem (transposed) -> gmem
    copy(thread_smem_T, thread_gmem_B);
}
```

### 方法 3：使用 Slicing 逐行/列处理

```cpp
__global__ void transpose_kernel_v3(float* A, float* B, int M, int N) {
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, N));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(N, M));
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M) {
        // 提取 A 的第 row 行
        auto A_row = gmem_A(row, _);
        
        // 写入 B 的第 row 列
        for (int j = 0; j < N; ++j) {
            gmem_B(j, row) = A_row(j);
        }
    }
}
```

## 5.2 案例 2：分块矩阵乘法优化

使用 Composition 和 Slicing 实现高效的分块 GEMM。

### 完整实现

```cpp
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_tiled(float* A, float* B, float* C, int M, int N, int K) {
    // 全局内存 Tensor
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, K));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(K, N));
    auto gmem_C = make_tensor(make_gmem_ptr(C), make_shape(M, N));
    
    // 共享内存
    __shared__ float smem_A_data[BM * BK];
    __shared__ float smem_B_data[BK * BN];
    
    auto smem_A = make_tensor(make_smem_ptr(smem_A_data),
                             make_shape(Int<BM>{}, Int<BK>{}));
    auto smem_B = make_tensor(make_smem_ptr(smem_B_data),
                             make_shape(Int<BK>{}, Int<BN>{}));
    
    // 寄存器累加器
    auto acc = make_tensor<float>(Shape<Int<TM>, Int<TN>>{});
    clear(acc);
    
    // Threadblock tile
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
        
        // 使用 composition 重塑为线程友好的布局
        auto thread_layout = make_layout(make_shape(Int<256>{}));
        
        auto thr_gmem_A = local_partition(gmem_A_tile, thread_layout, threadIdx.x);
        auto thr_smem_A = local_partition(smem_A, thread_layout, threadIdx.x);
        copy(thr_gmem_A, thr_smem_A);
        
        auto thr_gmem_B = local_partition(gmem_B_tile, thread_layout, threadIdx.x);
        auto thr_smem_B = local_partition(smem_B, thread_layout, threadIdx.x);
        copy(thr_gmem_B, thr_smem_B);
        
        __syncthreads();
        
        // 2. 计算：使用 slicing 提取每个线程的数据
        int tid = threadIdx.x;
        int tm = tid / (BN / TN);
        int tn = tid % (BN / TN);
        
        // 每个线程负责的 A 和 B 的子块
        for (int k = 0; k < BK; ++k) {
            // 使用 slicing 提取当前 k 的数据
            auto A_k = smem_A(_, k);  // 列向量
            auto B_k = smem_B(k, _);  // 行向量
            
            // 外积累加
            for (int m = 0; m < TM; ++m) {
                for (int n = 0; n < TN; ++n) {
                    acc(m, n) += A_k(tm * TM + m) * B_k(tn * TN + n);
                }
            }
        }
        
        __syncthreads();
    }
    
    // 3. 写回结果
    for (int m = 0; m < TM; ++m) {
        for (int n = 0; n < TN; ++n) {
            int gm = (threadIdx.x / (BN / TN)) * TM + m;
            int gn = (threadIdx.x % (BN / TN)) * TN + n;
            if (gm < BM && gn < BN) {
                gmem_C_tile(gm, gn) = acc(m, n);
            }
        }
    }
}
```

## 5.3 案例 3：图像卷积

使用 Slicing 实现高效的图像卷积。

### 2D 卷积实现

```cpp
template <int KERNEL_SIZE>
__global__ void conv2d_kernel(float* input, float* kernel, float* output,
                             int H, int W, int C) {
    // 输入图像：H×W×C
    auto img = make_tensor(make_gmem_ptr(input),
                          make_shape(H, W, C));
    
    // 卷积核：KERNEL_SIZE×KERNEL_SIZE×C
    auto kern = make_tensor(make_gmem_ptr(kernel),
                           make_shape(Int<KERNEL_SIZE>{}, 
                                     Int<KERNEL_SIZE>{}, C));
    
    // 输出：H×W
    auto out = make_tensor(make_gmem_ptr(output),
                          make_shape(H, W));
    
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (h >= KERNEL_SIZE/2 && h < H - KERNEL_SIZE/2 &&
        w >= KERNEL_SIZE/2 && w < W - KERNEL_SIZE/2) {
        
        float sum = 0.0f;
        
        // 遍历卷积核
        for (int kh = 0; kh < KERNEL_SIZE; ++kh) {
            for (int kw = 0; kw < KERNEL_SIZE; ++kw) {
                int ih = h + kh - KERNEL_SIZE/2;
                int iw = w + kw - KERNEL_SIZE/2;
                
                // 使用 slicing 提取通道维度
                auto img_pixel = img(ih, iw, _);  // C 个通道
                auto kern_pixel = kern(kh, kw, _); // C 个通道
                
                // 点积
                for (int c = 0; c < C; ++c) {
                    sum += img_pixel(c) * kern_pixel(c);
                }
            }
        }
        
        out(h, w) = sum;
    }
}
```

### 使用共享内存优化

```cpp
template <int TILE_H, int TILE_W, int KERNEL_SIZE>
__global__ void conv2d_smem_kernel(float* input, float* kernel, float* output,
                                  int H, int W, int C) {
    // 共享内存：包含 halo 区域
    constexpr int SMEM_H = TILE_H + KERNEL_SIZE - 1;
    constexpr int SMEM_W = TILE_W + KERNEL_SIZE - 1;
    
    __shared__ float smem[SMEM_H * SMEM_W * 32];  // 假设 C <= 32
    auto smem_tile = make_tensor(make_smem_ptr(smem),
                                make_shape(Int<SMEM_H>{}, Int<SMEM_W>{}, C));
    
    auto img = make_tensor(make_gmem_ptr(input), make_shape(H, W, C));
    auto kern = make_tensor(make_gmem_ptr(kernel),
                           make_shape(Int<KERNEL_SIZE>{}, 
                                     Int<KERNEL_SIZE>{}, C));
    auto out = make_tensor(make_gmem_ptr(output), make_shape(H, W));
    
    // 计算当前 tile 的位置
    int tile_h = blockIdx.y * TILE_H;
    int tile_w = blockIdx.x * TILE_W;
    
    // 加载到共享内存（包含 halo）
    for (int i = threadIdx.y; i < SMEM_H; i += blockDim.y) {
        for (int j = threadIdx.x; j < SMEM_W; j += blockDim.x) {
            int gh = tile_h + i - KERNEL_SIZE/2;
            int gw = tile_w + j - KERNEL_SIZE/2;
            
            if (gh >= 0 && gh < H && gw >= 0 && gw < W) {
                // 使用 slicing 复制整个通道
                auto src = img(gh, gw, _);
                auto dst = smem_tile(i, j, _);
                for (int c = 0; c < C; ++c) {
                    dst(c) = src(c);
                }
            }
        }
    }
    
    __syncthreads();
    
    // 计算卷积
    int h = tile_h + threadIdx.y;
    int w = tile_w + threadIdx.x;
    
    if (h < H && w < W) {
        float sum = 0.0f;
        
        for (int kh = 0; kh < KERNEL_SIZE; ++kh) {
            for (int kw = 0; kw < KERNEL_SIZE; ++kw) {
                int sh = threadIdx.y + kh;
                int sw = threadIdx.x + kw;
                
                auto smem_pixel = smem_tile(sh, sw, _);
                auto kern_pixel = kern(kh, kw, _);
                
                for (int c = 0; c < C; ++c) {
                    sum += smem_pixel(c) * kern_pixel(c);
                }
            }
        }
        
        out(h, w) = sum;
    }
}
```

## 5.4 案例 4：数据重排和 Swizzle

使用 Composition 实现复杂的数据重排模式。

### Swizzle 模式（避免 Bank Conflict）

```cpp
template <int M, int N>
auto create_swizzle_layout() {
    // 基础布局：M×N
    auto base = make_layout(make_shape(Int<M>{}, Int<N>{}));
    
    // Swizzle 模式：XOR 第二维的低位
    // 这是一个简化的 swizzle，实际的 swizzle 更复杂
    auto swizzle = make_layout(
        make_shape(Int<M>{}, Int<N>{}),
        make_stride(Int<N + 1>{}, Int<1>{})  // 添加 padding
    );
    
    return swizzle;
}

__global__ void swizzle_copy_kernel(float* src, float* dst, int M, int N) {
    __shared__ float smem[128 * 128];
    
    // 创建 swizzle 布局
    auto swizzle_layout = create_swizzle_layout<128, 128>();
    auto smem_tensor = make_tensor(make_smem_ptr(smem), swizzle_layout);
    
    auto gmem_src = make_tensor(make_gmem_ptr(src), make_shape(M, N));
    auto gmem_dst = make_tensor(make_gmem_ptr(dst), make_shape(M, N));
    
    // 加载到共享内存（使用 swizzle 布局）
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < M * N) {
        smem_tensor(tid) = gmem_src(tid);
    }
    
    __syncthreads();
    
    // 从共享内存写回（避免了 bank conflict）
    if (tid < M * N) {
        gmem_dst(tid) = smem_tensor(tid);
    }
}
```

### 复杂的数据重排

```cpp
// 将 NHWC 格式转换为 NCHW 格式
__global__ void nhwc_to_nchw(float* nhwc, float* nchw,
                            int N, int H, int W, int C) {
    // NHWC: (N, H, W, C)
    auto src = make_tensor(make_gmem_ptr(nhwc),
                          make_shape(N, H, W, C));
    
    // NCHW: (N, C, H, W)
    auto dst = make_tensor(make_gmem_ptr(nchw),
                          make_shape(N, C, H, W));
    
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int total = N * H * W * C;
    
    if (tid < total) {
        // 计算 NHWC 坐标
        int c = tid % C;
        int w = (tid / C) % W;
        int h = (tid / (C * W)) % H;
        int n = tid / (C * W * H);
        
        // 转换
        dst(n, c, h, w) = src(n, h, w, c);
    }
}
```

## 5.5 案例 5：稀疏矩阵操作

使用 Composition 和 Slicing 处理稀疏矩阵。

### CSR 格式的稀疏矩阵-向量乘法

```cpp
__global__ void spmv_csr(float* values, int* col_indices, int* row_ptrs,
                        float* x, float* y, int num_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < num_rows) {
        float sum = 0.0f;
        
        int row_start = row_ptrs[row];
        int row_end = row_ptrs[row + 1];
        
        // 创建当前行的 Tensor 视图
        auto row_values = make_tensor(values + row_start, row_end - row_start);
        auto row_cols = make_tensor(col_indices + row_start, row_end - row_start);
        
        // 计算点积
        for (int i = 0; i < size(row_values); ++i) {
            int col = row_cols(i);
            sum += row_values(i) * x[col];
        }
        
        y[row] = sum;
    }
}
```

## 5.6 性能优化总结

### 优化技巧汇总

1. **使用静态 Shape 和 Stride**
   ```cpp
   // 好
   auto layout = make_layout(Shape<_8, _16>{});
   
   // 不好
   auto layout = make_layout(make_shape(8, 16));
   ```

2. **合理使用 Coalesce**
   ```cpp
   auto complex = composition(composition(A, B), C);
   auto simplified = coalesce(complex);  // 减少索引计算
   ```

3. **避免重复的 Composition**
   ```cpp
   // 不好
   for (int i = 0; i < N; ++i) {
       auto reshaped = composition(tensor, layout);
       process(reshaped(i));
   }
   
   // 好
   auto reshaped = composition(tensor, layout);
   for (int i = 0; i < N; ++i) {
       process(reshaped(i));
   }
   ```

4. **利用 Slicing 的零开销**
   ```cpp
   // Slicing 不复制数据，可以自由使用
   auto row = matrix(i, _);
   auto col = matrix(_, j);
   ```

5. **组合使用多种操作**
   ```cpp
   // Composition + Slicing + Partitioning
   auto reshaped = composition(tensor, new_layout);
   auto tiled = zipped_divide(reshaped, tiler);
   auto tile = tiled(_, tile_idx);
   ```

## 5.7 小结

本节通过 5 个完整的实战案例展示了 Composition 和 Slicing 的实际应用：

1. **矩阵转置**：3 种不同的实现方式
2. **分块 GEMM**：组合使用多种操作
3. **图像卷积**：使用 Slicing 处理多维数据
4. **数据重排**：Swizzle 和格式转换
5. **稀疏矩阵**：处理不规则数据结构

这些案例涵盖了 GPU 编程中最常见的模式，掌握这些技术后，你将能够使用 CuTe 编写高效、可维护的 GPU 代码。

**关键要点**：
- Composition 用于改变数据的访问模式
- Slicing 用于提取数据的子集
- Coalesce 用于简化和优化 Layout
- 组合使用这些操作可以实现复杂的数据处理模式
- 始终考虑性能：使用静态类型、避免重复计算、利用零开销抽象

至此，Chapter 13 的所有内容已经完成！

