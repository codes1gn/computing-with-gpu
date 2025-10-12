# 4. Tensor 的高级操作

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

