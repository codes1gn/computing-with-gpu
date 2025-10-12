# 4. Partitioning 策略

## 4.1 Partitioning 的核心概念

Partitioning（分区）是将数据在多个执行单元（线程、warp、threadblock）之间分配的过程。它是并行编程的核心。

### 两种基本策略

CuTe 提供了两种互补的 partitioning 策略：

1. **Inner Partitioning**：保留 tile 模式，分配完整的 tile
2. **Outer Partitioning**：保留 rest 模式，分配跨 tile 的元素

### 数学基础

Partitioning 基于 Division 操作：

```cpp
// Division: Tensor -> ((tile), (rest))
auto divided = zipped_divide(tensor, tiler);

// Inner partition: 选择一个 tile
auto tile = divided(_, tile_idx);  // 保留 tile 模式

// Outer partition: 选择一个位置，跨所有 tile
auto elements = divided(elem_idx, _);  // 保留 rest 模式
```

## 4.2 Inner Partitioning（内部分区）

Inner partitioning 给每个执行单元分配一个完整的 tile。

### 定义

```cpp
template <class Tensor, class Tiler, class Index>
auto inner_partition(Tensor const& tensor, 
                    Tiler const& tiler,
                    Index const& index) {
    auto divided = zipped_divide(tensor, tiler);
    return divided(_, index);  // 保留 tile 模式
}
```

### 一维示例

```cpp
// 原始 Tensor：128 个元素
auto tensor = make_tensor(ptr, 128);

// Tiler：每个 tile 16 个元素
auto tiler = make_shape(_16{});

// Inner partition：给第 3 个执行单元分配第 3 个 tile
auto tile_3 = inner_partition(tensor, tiler, 3);
// tile_3 包含元素 [48, 49, ..., 63]（16 个元素）
```

**可视化**：

```
原始 Tensor (128 个元素):
[0...15][16...31][32...47][48...63][64...79]...[112...127]
  tile0   tile1    tile2    tile3    tile4       tile7

inner_partition(tensor, 16, 3):
返回 tile3: [48...63]
```

### 二维示例

```cpp
// 原始 Tensor：128×256 的矩阵
auto tensor = make_tensor(ptr, make_shape(128, 256));

// Tiler：每个 tile 是 16×32
auto tiler = make_shape(_16{}, _32{});

// Inner partition：给 threadblock (2, 3) 分配对应的 tile
int tb_idx = make_coord(2, 3);
auto tb_tile = inner_partition(tensor, tiler, tb_idx);
// tb_tile 是一个 16×32 的子矩阵
```

### 使用场景

**场景 1：Threadblock 级别的分配**

```cpp
__global__ void kernel(float* data, int M, int N) {
    // 全局内存 Tensor
    auto gmem = make_tensor(make_gmem_ptr(data), make_shape(M, N));
    
    // 每个 threadblock 处理一个 128×128 的 tile
    auto tiler = make_shape(_128{}, _128{});
    
    // 当前 threadblock 的 tile
    int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
    auto tb_tile = inner_partition(gmem, tiler, tb_idx);
    
    // tb_tile 是当前 threadblock 负责的数据
}
```

**场景 2：Warp 级别的分配**

```cpp
__device__ void warp_level_partition() {
    __shared__ float smem[128 * 128];
    auto smem_tensor = make_tensor(make_smem_ptr(smem), 
                                  make_shape(_128{}, _128{}));
    
    // 每个 warp 处理一个 32×32 的 tile
    auto tiler = make_shape(_32{}, _32{});
    
    int warp_id = threadIdx.x / 32;
    auto warp_tile = inner_partition(smem_tensor, tiler, warp_id);
    
    // warp_tile 是当前 warp 负责的数据
}
```

### local_tile 别名

`local_tile` 是 `inner_partition` 的另一个名字：

```cpp
// 这两个是等价的
auto tile1 = inner_partition(tensor, tiler, idx);
auto tile2 = local_tile(tensor, tiler, idx);
```

## 4.3 Outer Partitioning（外部分区）

Outer partitioning 给每个执行单元分配跨多个 tile 的相同位置的元素。

### 定义

```cpp
template <class Tensor, class Tiler, class Index>
auto outer_partition(Tensor const& tensor,
                    Tiler const& tiler,
                    Index const& index) {
    auto divided = zipped_divide(tensor, tiler);
    return divided(index, _);  // 保留 rest 模式
}
```

### 一维示例

```cpp
// 原始 Tensor：128 个元素
auto tensor = make_tensor(ptr, 128);

// Tiler：每个 tile 16 个元素
auto tiler = make_shape(_16{});

// Outer partition：给第 5 个线程分配每个 tile 的第 5 个元素
auto thread_elements = outer_partition(tensor, tiler, 5);
// thread_elements 包含元素 [5, 21, 37, 53, 69, 85, 101, 117]（8 个元素）
```

**可视化**：

```
原始 Tensor (128 个元素):
[0...15][16...31][32...47][48...63][64...79]...[112...127]
  tile0   tile1    tile2    tile3    tile4       tile7

outer_partition(tensor, 16, 5):
返回: [5, 21, 37, 53, 69, 85, 101, 117]
      ↑   ↑   ↑   ↑   ↑   ↑    ↑    ↑
    tile0 tile1 ...              tile7
    的第5个元素
```

### 二维示例

```cpp
// 原始 Tensor：128×256 的矩阵
auto tensor = make_tensor(ptr, make_shape(128, 256));

// Tiler：每个 tile 是 16×32
auto tiler = make_shape(_16{}, _32{});

// Outer partition：给线程 (3, 5) 分配每个 tile 的 (3, 5) 位置
auto thread_elements = outer_partition(tensor, tiler, make_coord(3, 5));
// thread_elements 是一个 8×8 的矩阵（因为有 8×8 个 tile）
```

### 使用场景

**场景 1：Thread 级别的分配**

```cpp
__device__ void thread_level_partition() {
    __shared__ float smem[128 * 128];
    auto smem_tensor = make_tensor(make_smem_ptr(smem), 
                                  make_shape(_128{}, _128{}));
    
    // 定义 tile 大小
    auto tiler = make_shape(_8{}, _8{});
    
    // 每个线程处理每个 tile 的相同位置
    int tid = threadIdx.x;
    auto thread_elements = outer_partition(smem_tensor, tiler, tid);
    
    // thread_elements 包含跨所有 tile 的元素
}
```

**场景 2：循环处理**

```cpp
__device__ void process_all_tiles() {
    auto tensor = make_tensor(ptr, make_shape(128, 256));
    auto tiler = make_shape(_16{}, _32{});
    
    int tid = threadIdx.x;
    auto thread_elements = outer_partition(tensor, tiler, tid);
    
    // 遍历所有 tile
    for (int i = 0; i < size(thread_elements); ++i) {
        // 处理当前线程在第 i 个 tile 中的元素
        process(thread_elements(i));
    }
}
```

## 4.4 Local Partitioning（局部分区）

`local_partition` 是一个更高级的分区函数，它接受一个 Layout 而不是简单的 tiler。

### 定义

```cpp
template <class Tensor, class Layout, class Index>
auto local_partition(Tensor const& tensor,
                    Layout const& layout,
                    Index const& index) {
    // 1. 将 index 转换为坐标
    auto coord = layout.get_hier_coord(index);
    
    // 2. 使用 layout 的 shape 作为 tiler
    auto tiler = shape(layout);
    
    // 3. 执行 outer_partition
    return outer_partition(tensor, tiler, coord);
}
```

### 示例

```cpp
// 定义线程布局：8×8 的线程，行主序
auto thread_layout = make_layout(make_shape(_8{}, _8{}),
                                make_stride(_8{}, _1{}));

auto tensor = make_tensor(ptr, make_shape(128, 256));

// 线程 ID 5 对应的坐标是 (0, 5)（行主序）
int tid = 5;
auto thread_data = local_partition(tensor, thread_layout, tid);
```

### 与 outer_partition 的区别

```cpp
// outer_partition: 直接使用坐标
auto data1 = outer_partition(tensor, tiler, make_coord(0, 5));

// local_partition: 使用线程 ID，自动转换为坐标
auto thread_layout = make_layout(make_shape(_8{}, _8{}), LayoutRight{});
auto data2 = local_partition(tensor, thread_layout, 5);

// data1 和 data2 是等价的
```

### 使用场景

**场景：复杂的线程布局**

```cpp
// 定义一个复杂的线程布局（避免 bank conflict）
auto thread_layout = make_layout(
    make_shape(make_shape(_4{}, _8{}), _8{}),
    make_stride(make_stride(_8{}, _1{}), _32{})
);

auto tensor = make_tensor(smem_ptr, make_shape(_128{}, _128{}));

int tid = threadIdx.x;
auto thread_data = local_partition(tensor, thread_layout, tid);

// thread_data 根据复杂的布局分配数据
```

## 4.5 Thread-Value (TV) Partitioning

TV partitioning 是一种更灵活的分区策略，它显式地定义了线程和值之间的映射关系。

### 核心思想

TV Layout 定义了一个从 (Thread, Value) 到数据坐标的映射：

```
TV_Layout: (Thread_ID, Value_ID) -> (Data_Coord)
```

### 创建 TV Layout

```cpp
// 示例：8 个线程，每个线程 4 个值，映射到 4×8 的数据
auto tv_layout = make_layout(
    make_shape(make_shape(_2{}, _4{}), make_shape(_2{}, _2{})),
    //         ^^^^^^^^^^^^^^^^       ^^^^^^^^^^^^^^^^
    //         Thread shape           Value shape
    make_stride(make_stride(_4{}, _1{}), make_stride(_2{}, _16{}))
    //          ^^^^^^^^^^^^^^^^^^       ^^^^^^^^^^^^^^^^^^^
    //          Thread stride            Value stride
);

// 这个 TV Layout 定义了：
// - 8 个线程（2×4 的布局）
// - 每个线程 4 个值（2×2 的布局）
// - 总共映射到 4×8 的数据
```

### 使用 TV Layout

```cpp
auto tensor = make_tensor(ptr, make_shape(_4{}, _8{}));

// 应用 TV Layout
auto tv_tensor = composition(tensor, tv_layout);
// tv_tensor 的形状是 ((2, 4), (2, 2))
//                     ^^^^^^  ^^^^^^
//                     Thread  Value

// 每个线程获取自己的值
int tid = threadIdx.x;
auto thread_values = tv_tensor(tid, _);  // 形状是 (2, 2)
```

### TV Layout 的优势

1. **完全控制**：精确控制每个线程访问哪些数据
2. **优化访问模式**：可以设计避免 bank conflict 的模式
3. **灵活性**：支持复杂的交错和分块模式

### 实际示例

**示例 1：列主序访问**

```cpp
// 每个线程处理一列
auto tv_col_major = make_layout(
    make_shape(Int<128>{}, Int<32>{}),  // (Thread, Value)
    make_stride(Int<1>{}, Int<128>{})   // 列主序
);

auto tensor = make_tensor(ptr, make_shape(_128{}, _256{}));
auto tv_tensor = composition(tensor, tv_col_major);

int tid = threadIdx.x;
auto thread_column = tv_tensor(tid, _);  // 一列数据
```

**示例 2：交错访问**

```cpp
// 交错访问模式（避免 bank conflict）
auto tv_interleaved = make_layout(
    make_shape(make_shape(_32{}, _4{}), _8{}),
    make_stride(make_stride(_4{}, _1{}), _128{})
);

auto smem_tensor = make_tensor(smem_ptr, make_shape(_128{}, _256{}));
auto tv_tensor = composition(smem_tensor, tv_interleaved);

int tid = threadIdx.x;
auto thread_data = tv_tensor(tid, _);
```

## 4.6 多级 Partitioning

在实际应用中，经常需要多级 partitioning。

### 三级 Partitioning 示例

```cpp
__global__ void multi_level_partition_kernel(float* data, int M, int N) {
    // 全局内存 Tensor
    auto gmem = make_tensor(make_gmem_ptr(data), make_shape(M, N));
    
    // 第一级：Threadblock 分区
    auto tb_tiler = make_shape(_128{}, _128{});
    int tb_idx = blockIdx.x + blockIdx.y * gridDim.x;
    auto tb_tile = inner_partition(gmem, tb_tiler, tb_idx);
    
    // 第二级：Warp 分区
    auto warp_tiler = make_shape(_32{}, _32{});
    int warp_id = threadIdx.x / 32;
    auto warp_tile = inner_partition(tb_tile, warp_tiler, warp_id);
    
    // 第三级：Thread 分区
    auto thread_layout = make_layout(make_shape(_8{}, _4{}));
    int lane_id = threadIdx.x % 32;
    auto thread_data = local_partition(warp_tile, thread_layout, lane_id);
    
    // thread_data 是当前线程负责的数据
}
```

### 混合 Inner 和 Outer Partitioning

```cpp
__device__ void mixed_partition() {
    auto tensor = make_tensor(ptr, make_shape(1024, 1024));
    
    // Inner partition：每个 threadblock 一个 tile
    auto tb_tile = inner_partition(tensor, make_shape(_128{}, _128{}), 
                                   blockIdx.x);
    
    // Outer partition：每个线程跨 tile 的元素
    auto thread_elements = outer_partition(tb_tile, make_shape(_8{}, _8{}),
                                          threadIdx.x);
    
    // 处理数据
    for (int i = 0; i < size(thread_elements); ++i) {
        process(thread_elements(i));
    }
}
```

## 4.7 Partitioning 的性能优化

### 优化 1：合并访问

```cpp
// 好：连续访问（合并）
auto thread_layout = make_layout(make_shape(_32{}, _8{}),
                                make_stride(_1{}, _32{}));  // 列主序

// 不好：跨步访问（不合并）
auto thread_layout = make_layout(make_shape(_32{}, _8{}),
                                make_stride(_8{}, _1{}));   // 行主序
```

### 优化 2：避免 Bank Conflict

```cpp
// 使用 TV Layout 设计避免 bank conflict 的访问模式
auto tv_layout = make_layout(
    make_shape(make_shape(_32{}, _4{}), _8{}),
    make_stride(make_stride(_4{}, _1{}), _128{})
);
// 相邻线程访问不同的 bank
```

### 优化 3：负载均衡

```cpp
// 确保每个线程的工作量相同
auto thread_layout = make_layout(make_shape(_256{}));
auto thread_data = local_partition(tensor, thread_layout, threadIdx.x);

// 检查每个线程的数据量
assert(size(thread_data) == size(tensor) / 256);
```

## 4.8 Partitioning 的调试

### 可视化分区

```cpp
auto tensor = make_tensor(ptr, make_shape(16, 16));
auto tiler = make_shape(_4{}, _4{});

// Inner partition
for (int i = 0; i < 16; ++i) {
    auto tile = inner_partition(tensor, tiler, i);
    printf("Tile %d: size=%d\n", i, size(tile));
    print_tensor(tile);
}

// Outer partition
for (int i = 0; i < 16; ++i) {
    auto elements = outer_partition(tensor, tiler, i);
    printf("Thread %d: size=%d\n", i, size(elements));
    print_tensor(elements);
}
```

### 验证分区的完整性

```cpp
// 验证所有 tile 覆盖了整个 tensor
auto tensor = make_tensor(ptr, make_shape(128, 256));
auto tiler = make_shape(_16{}, _32{});

int num_tiles = size(tensor) / size(tiler);
for (int i = 0; i < num_tiles; ++i) {
    auto tile = inner_partition(tensor, tiler, i);
    assert(size(tile) == size(tiler));
}
```

## 4.9 小结

本节深入讲解了 Partitioning 策略：

1. **Inner Partitioning**：分配完整的 tile
2. **Outer Partitioning**：分配跨 tile 的元素
3. **Local Partitioning**：基于 Layout 的分区
4. **TV Partitioning**：Thread-Value 映射
5. **多级 Partitioning**：组合使用多种策略
6. **性能优化**：合并访问、避免 bank conflict、负载均衡
7. **调试技巧**：可视化、验证完整性

在下一节中，我们将通过实战案例展示如何在实际 GPU 程序中使用这些 partitioning 策略。

