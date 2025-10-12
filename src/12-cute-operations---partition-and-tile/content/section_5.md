# 5. 实战案例

本节通过完整的实战案例，展示如何在实际 GPU 程序中使用 Division、Product 和 Partitioning 操作。

## 5.1 案例 1：高效的 GEMM 分块策略

这是一个完整的分块 GEMM 实现，展示了多级 partitioning 的应用。

### 完整实现

```cpp
template <int BM, int BN, int BK, int WM, int WN, int TM, int TN>
__global__ void gemm_hierarchical(float* A, float* B, float* C,
                                 int M, int N, int K) {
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
    
    // 第一级：Threadblock 分区
    auto tb_tiler = make_shape(Int<BM>{}, Int<BN>{});
    int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
    
    auto tb_C = inner_partition(gmem_C, tb_tiler, tb_idx);
    
    // 寄存器累加器
    auto acc = make_tensor<float>(Shape<Int<TM>, Int<TN>>{});
    clear(acc);
    
    // K 维度循环
    int num_k_tiles = (K + BK - 1) / BK;
    
    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        // 1. 加载数据到共享内存
        
        // Threadblock 的 A tile
        auto gmem_A_tile = gmem_A(make_coord(blockIdx.y * BM, _),
                                 make_coord(_, k_tile * BK));
        
        // Threadblock 的 B tile
        auto gmem_B_tile = gmem_B(make_coord(k_tile * BK, _),
                                 make_coord(_, blockIdx.x * BN));
        
        // 使用 outer_partition 分配给线程
        auto load_tiler = make_shape(Int<4>{}, Int<4>{});
        
        auto thr_gmem_A = outer_partition(gmem_A_tile, load_tiler, threadIdx.x);
        auto thr_smem_A = outer_partition(smem_A, load_tiler, threadIdx.x);
        copy(thr_gmem_A, thr_smem_A);
        
        auto thr_gmem_B = outer_partition(gmem_B_tile, load_tiler, threadIdx.x);
        auto thr_smem_B = outer_partition(smem_B, load_tiler, threadIdx.x);
        copy(thr_gmem_B, thr_smem_B);
        
        __syncthreads();
        
        // 2. 第二级：Warp 分区
        constexpr int NUM_WARPS = 256 / 32;  // 假设 256 个线程
        int warp_id = threadIdx.x / 32;
        int lane_id = threadIdx.x % 32;
        
        auto warp_tiler = make_shape(Int<WM>{}, Int<WN>{});
        
        auto warp_A = inner_partition(smem_A, make_shape(Int<WM>{}, Int<BK>{}), 
                                     warp_id / (BN / WN));
        auto warp_B = inner_partition(smem_B, make_shape(Int<BK>{}, Int<WN>{}),
                                     warp_id % (BN / WN));
        
        // 3. 第三级：Thread 分区
        auto thread_tiler = make_shape(Int<TM>{}, Int<TN>{});
        
        // 使用 TV Layout 进行 thread-value 分区
        auto tv_layout_A = make_layout(
            make_shape(Int<32>{}, make_shape(Int<TM>{}, Int<1>{})),
            make_stride(Int<1>{}, make_stride(Int<32>{}, Int<0>{}))
        );
        
        auto tv_layout_B = make_layout(
            make_shape(Int<32>{}, make_shape(Int<1>{}, Int<TN>{})),
            make_stride(Int<1>{}, make_stride(Int<0>{}, Int<32>{}))
        );
        
        // 计算
        for (int k = 0; k < BK; ++k) {
            // 提取当前 k 的数据
            auto A_k = warp_A(_, k);
            auto B_k = warp_B(k, _);
            
            // Thread 级别的数据
            auto thread_A = local_partition(A_k, make_shape(Int<32>{}), lane_id);
            auto thread_B = local_partition(B_k, make_shape(Int<32>{}), lane_id);
            
            // 外积累加
            for (int m = 0; m < TM; ++m) {
                for (int n = 0; n < TN; ++n) {
                    acc(m, n) += thread_A(m) * thread_B(n);
                }
            }
        }
        
        __syncthreads();
    }
    
    // 4. 写回结果
    auto thread_C = local_partition(tb_C, make_shape(Int<256>{}), threadIdx.x);
    auto thread_acc = local_partition(acc, make_shape(Int<256>{}), threadIdx.x);
    copy(thread_acc, thread_C);
}
```

### 关键技术点

1. **三级分区**：Threadblock -> Warp -> Thread
2. **Inner vs Outer Partitioning**：根据需求选择
3. **TV Layout**：优化线程-值映射
4. **Division 和 Product**：分块和复制

## 5.2 案例 2：卷积的分块策略

展示如何使用 Division 和 Partitioning 优化卷积操作。

### Im2Col + GEMM 方式

```cpp
template <int TILE_H, int TILE_W, int KERNEL_SIZE>
__global__ void conv2d_im2col(float* input, float* kernel, float* output,
                              int H, int W, int C_in, int C_out) {
    // 输入：H×W×C_in
    auto img = make_tensor(make_gmem_ptr(input),
                          make_shape(H, W, C_in));
    
    // 卷积核：C_out×KERNEL_SIZE×KERNEL_SIZE×C_in
    auto kern = make_tensor(make_gmem_ptr(kernel),
                           make_shape(C_out, 
                                     Int<KERNEL_SIZE>{}, 
                                     Int<KERNEL_SIZE>{}, 
                                     C_in));
    
    // 输出：H×W×C_out
    auto out = make_tensor(make_gmem_ptr(output),
                          make_shape(H, W, C_out));
    
    // 第一级：Threadblock 分区（空间维度）
    auto spatial_tiler = make_shape(Int<TILE_H>{}, Int<TILE_W>{});
    int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
    
    auto out_tile = inner_partition(out, 
                                   make_shape(Int<TILE_H>{}, Int<TILE_W>{}, C_out),
                                   tb_idx);
    
    // 共享内存：存储输入 tile（包含 halo）
    constexpr int SMEM_H = TILE_H + KERNEL_SIZE - 1;
    constexpr int SMEM_W = TILE_W + KERNEL_SIZE - 1;
    
    __shared__ float smem_img[SMEM_H * SMEM_W * 64];  // 假设 C_in <= 64
    auto smem_tile = make_tensor(make_smem_ptr(smem_img),
                                make_shape(Int<SMEM_H>{}, Int<SMEM_W>{}, C_in));
    
    // 加载输入 tile
    int tile_h = blockIdx.y * TILE_H;
    int tile_w = blockIdx.x * TILE_W;
    
    for (int i = threadIdx.y; i < SMEM_H; i += blockDim.y) {
        for (int j = threadIdx.x; j < SMEM_W; j += blockDim.x) {
            int gh = tile_h + i - KERNEL_SIZE/2;
            int gw = tile_w + j - KERNEL_SIZE/2;
            
            if (gh >= 0 && gh < H && gw >= 0 && gw < W) {
                auto src = img(gh, gw, _);
                auto dst = smem_tile(i, j, _);
                for (int c = 0; c < C_in; ++c) {
                    dst(c) = src(c);
                }
            }
        }
    }
    
    __syncthreads();
    
    // 计算卷积
    int h = threadIdx.y;
    int w = threadIdx.x;
    
    if (h < TILE_H && w < TILE_W) {
        // 对每个输出通道
        for (int co = 0; co < C_out; ++co) {
            float sum = 0.0f;
            
            // 卷积核的当前输出通道
            auto kern_co = kern(co, _, _, _);
            
            // 遍历卷积核
            for (int kh = 0; kh < KERNEL_SIZE; ++kh) {
                for (int kw = 0; kw < KERNEL_SIZE; ++kw) {
                    int sh = h + kh;
                    int sw = w + kw;
                    
                    auto img_pixel = smem_tile(sh, sw, _);
                    auto kern_pixel = kern_co(kh, kw, _);
                    
                    // 点积
                    for (int ci = 0; ci < C_in; ++ci) {
                        sum += img_pixel(ci) * kern_pixel(ci);
                    }
                }
            }
            
            out_tile(h, w, co) = sum;
        }
    }
}
```

## 5.3 案例 3：优化内存访问模式

使用 Division 和 Product 优化内存访问，避免 bank conflict。

### Bank Conflict 避免策略

```cpp
template <int M, int N>
__global__ void optimized_transpose(float* A, float* B) {
    // 共享内存：添加 padding
    constexpr int PADDING = 1;
    __shared__ float smem[M][N + PADDING];
    
    // 创建带 padding 的 Layout
    auto smem_layout = make_layout(make_shape(Int<M>{}, Int<N>{}),
                                  make_stride(Int<N + PADDING>{}, Int<1>{}));
    auto smem_tensor = make_tensor(make_smem_ptr(&smem[0][0]), smem_layout);
    
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, N));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(N, M));
    
    // 使用 TV Layout 优化加载模式
    auto tv_load = make_layout(
        make_shape(make_shape(Int<32>{}, Int<4>{}), Int<8>{}),
        make_stride(make_stride(Int<4>{}, Int<1>{}), Int<128>{})
    );
    
    // 应用 TV Layout
    auto tv_gmem_A = composition(gmem_A, tv_load);
    auto tv_smem = composition(smem_tensor, tv_load);
    
    int tid = threadIdx.x;
    
    // 加载：使用优化的访问模式
    auto thread_gmem = tv_gmem_A(tid, _);
    auto thread_smem = tv_smem(tid, _);
    copy(thread_gmem, thread_smem);
    
    __syncthreads();
    
    // 转置：创建转置视图
    auto smem_T = transpose_view(smem_tensor);
    
    // 写回
    auto tv_gmem_B = composition(gmem_B, tv_load);
    auto thread_gmem_B = tv_gmem_B(tid, _);
    auto thread_smem_T = composition(smem_T, tv_load)(tid, _);
    copy(thread_smem_T, thread_gmem_B);
}
```

### Swizzle 模式

```cpp
// 创建 swizzle Layout 避免 bank conflict
template <int M, int N, int SWIZZLE_BITS>
auto create_swizzle_layout() {
    // 基础 Layout
    auto base = make_layout(make_shape(Int<M>{}, Int<N>{}),
                           make_stride(Int<N>{}, Int<1>{}));
    
    // Swizzle：XOR 操作
    // 这是一个简化版本，实际的 swizzle 更复杂
    constexpr int SWIZZLE_MASK = (1 << SWIZZLE_BITS) - 1;
    
    // 使用 composition 应用 swizzle
    // 实际实现需要自定义 Layout
    return base;  // 简化版本
}

__global__ void swizzle_gemm_kernel(float* A, float* B, float* C,
                                   int M, int N, int K) {
    // 使用 swizzle Layout 的共享内存
    __shared__ float smem_A[128 * 128];
    __shared__ float smem_B[128 * 128];
    
    auto swizzle_A = create_swizzle_layout<128, 128, 3>();
    auto swizzle_B = create_swizzle_layout<128, 128, 3>();
    
    auto smem_A_tensor = make_tensor(make_smem_ptr(smem_A), swizzle_A);
    auto smem_B_tensor = make_tensor(make_smem_ptr(smem_B), swizzle_B);
    
    // 使用 swizzle Layout 进行计算
    // ...
}
```

## 5.4 案例 4：流水线和预取

使用 Division 实现多级流水线。

### 双缓冲流水线

```cpp
template <int BM, int BN, int BK, int NUM_STAGES>
__global__ void gemm_pipelined(float* A, float* B, float* C,
                              int M, int N, int K) {
    // 共享内存：双缓冲
    __shared__ float smem_A[NUM_STAGES][BM * BK];
    __shared__ float smem_B[NUM_STAGES][BK * BN];
    
    auto gmem_A = make_tensor(make_gmem_ptr(A), make_shape(M, K));
    auto gmem_B = make_tensor(make_gmem_ptr(B), make_shape(K, N));
    auto gmem_C = make_tensor(make_gmem_ptr(C), make_shape(M, N));
    
    // 分块
    auto tiled_A = zipped_divide(gmem_A, make_shape(Int<BM>{}, Int<BK>{}));
    auto tiled_B = zipped_divide(gmem_B, make_shape(Int<BK>{}, Int<BN>{}));
    
    // Threadblock tile
    int tb_m = blockIdx.y;
    int tb_n = blockIdx.x;
    
    auto tb_A = tiled_A(_, make_coord(tb_m, _));  // (BM, BK, num_k_tiles)
    auto tb_B = tiled_B(_, make_coord(_, tb_n));  // (BK, BN, num_k_tiles)
    
    // 累加器
    auto acc = make_tensor<float>(Shape<Int<BM>, Int<BN>>{});
    clear(acc);
    
    int num_k_tiles = size<2>(tb_A);
    
    // 预加载第一个 stage
    for (int s = 0; s < min(NUM_STAGES, num_k_tiles); ++s) {
        auto smem_A_s = make_tensor(make_smem_ptr(smem_A[s]),
                                   make_shape(Int<BM>{}, Int<BK>{}));
        auto smem_B_s = make_tensor(make_smem_ptr(smem_B[s]),
                                   make_shape(Int<BK>{}, Int<BN>{}));
        
        auto gmem_A_tile = tb_A(_, _, s);
        auto gmem_B_tile = tb_B(_, _, s);
        
        // 异步加载
        copy_async(gmem_A_tile, smem_A_s);
        copy_async(gmem_B_tile, smem_B_s);
    }
    
    // 流水线主循环
    for (int k = 0; k < num_k_tiles; ++k) {
        int stage = k % NUM_STAGES;
        
        // 等待当前 stage 的数据
        cp_async_wait_group<NUM_STAGES - 1>();
        __syncthreads();
        
        // 计算当前 stage
        auto smem_A_s = make_tensor(make_smem_ptr(smem_A[stage]),
                                   make_shape(Int<BM>{}, Int<BK>{}));
        auto smem_B_s = make_tensor(make_smem_ptr(smem_B[stage]),
                                   make_shape(Int<BK>{}, Int<BN>{}));
        
        // GEMM 计算
        gemm_compute(smem_A_s, smem_B_s, acc);
        
        // 预取下一个 stage
        if (k + NUM_STAGES < num_k_tiles) {
            int next_k = k + NUM_STAGES;
            int next_stage = next_k % NUM_STAGES;
            
            auto smem_A_next = make_tensor(make_smem_ptr(smem_A[next_stage]),
                                          make_shape(Int<BM>{}, Int<BK>{}));
            auto smem_B_next = make_tensor(make_smem_ptr(smem_B[next_stage]),
                                          make_shape(Int<BK>{}, Int<BN>{}));
            
            auto gmem_A_next = tb_A(_, _, next_k);
            auto gmem_B_next = tb_B(_, _, next_k);
            
            copy_async(gmem_A_next, smem_A_next);
            copy_async(gmem_B_next, smem_B_next);
        }
    }
    
    // 写回结果
    auto tb_C = gmem_C(make_coord(tb_m * BM, _),
                      make_coord(_, tb_n * BN));
    copy(acc, tb_C);
}
```

## 5.5 案例 5：负载均衡

使用 Partitioning 实现动态负载均衡。

### 动态任务分配

```cpp
__global__ void dynamic_load_balance(float* data, int* tasks, int num_tasks) {
    __shared__ int task_counter;
    
    if (threadIdx.x == 0) {
        task_counter = 0;
    }
    __syncthreads();
    
    while (true) {
        // 原子获取任务
        int task_id;
        if (threadIdx.x == 0) {
            task_id = atomicAdd(&task_counter, 1);
        }
        task_id = __shfl_sync(0xffffffff, task_id, 0);
        
        if (task_id >= num_tasks) break;
        
        // 处理任务
        int task_size = tasks[task_id];
        
        // 使用 Division 分配任务给线程
        auto task_data = make_tensor(data + task_id * 1024, task_size);
        auto tiled = zipped_divide(task_data, make_shape(Int<32>{}));
        
        // 每个线程处理一部分
        auto thread_data = tiled(_, threadIdx.x);
        
        for (int i = 0; i < size(thread_data); ++i) {
            process(thread_data(i));
        }
    }
}
```

## 5.6 性能优化总结

### 分块策略选择

| 场景 | 推荐策略 | 原因 |
|------|---------|------|
| GEMM | 三级分区 | 充分利用内存层次 |
| 卷积 | 空间分块 + Halo | 减少重复加载 |
| 转置 | Swizzle + Padding | 避免 bank conflict |
| 稀疏矩阵 | 动态分配 | 负载均衡 |

### 关键优化技巧

1. **使用静态大小**
   ```cpp
   auto tiler = make_shape(_16{}, _32{});  // 编译期已知
   ```

2. **选择合适的 Partitioning**
   ```cpp
   // Inner: 完整 tile
   auto tile = inner_partition(tensor, tiler, idx);
   
   // Outer: 跨 tile 元素
   auto elements = outer_partition(tensor, tiler, idx);
   ```

3. **优化内存访问**
   ```cpp
   // 使用 TV Layout 优化访问模式
   auto tv_layout = make_layout(...);
   auto optimized = composition(tensor, tv_layout);
   ```

4. **流水线和预取**
   ```cpp
   // 双缓冲 + 异步复制
   copy_async(gmem, smem[stage]);
   ```

## 5.7 小结

本节通过 5 个完整的实战案例展示了 Division、Product 和 Partitioning 的实际应用：

1. **GEMM 分块**：三级分区策略
2. **卷积优化**：空间分块 + Halo 处理
3. **内存访问优化**：Swizzle 和 TV Layout
4. **流水线**：双缓冲和预取
5. **负载均衡**：动态任务分配

这些案例涵盖了 GPU 编程中最重要的优化技术，掌握这些技术后，你将能够使用 CuTe 实现高性能的 GPU 算法。

**关键要点**：
- Division 用于分块数据
- Product 用于复制模式
- Partitioning 用于分配数据给线程
- 组合使用这些操作可以实现复杂的优化策略
- 始终考虑内存层次、访问模式和负载均衡

至此，Chapter 12 的所有内容已经完成！

