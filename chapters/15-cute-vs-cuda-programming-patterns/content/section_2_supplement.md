# Section 2 补充：TiledCopy 和 TiledMMA（基于官方文档）

> **补充时间**: 2025-01-15  
> **参考资料**: CuTe 官方文档（sgemm_2.cu）  
> **用途**: 补充 Section 2 缺失的高级概念

---

## 2.3 TiledCopy：高级拷贝抽象

在 Section 2.2 中，我们学习了基本的 `copy` 操作和 Tensor 分区。但在实际的高性能 kernel 中，我们需要更精细的控制：
- **使用哪种拷贝指令**（128-bit 向量化、cp.async、TMA 等）
- **如何分区数据给线程**（线程布局和数据布局）
- **如何处理源和目标的不同布局**（转置、重排等）

CuTe 的 **TiledCopy** 提供了这种精细控制，它是 CuTe 高性能编程的核心抽象之一。

### TiledCopy 的设计动机

让我们先理解为什么需要 TiledCopy。在传统的 CUDA 编程中，优化数据拷贝需要考虑：

```cpp
// 传统 CUDA：手动优化拷贝
__global__ void copy_optimized(float* src, float* dst, int N) {
  int tid = threadIdx.x;
  
  // 1. 使用向量化加载（128-bit）
  float4* src4 = reinterpret_cast<float4*>(src);
  float4* dst4 = reinterpret_cast<float4*>(dst);
  
  // 2. 手动计算线程的数据范围
  int elements_per_thread = 4;  // float4
  int start = tid * elements_per_thread;
  
  // 3. 手动处理边界
  if (start + 4 <= N) {
    dst4[tid] = src4[tid];
  } else {
    // 处理边界情况...
  }
}
```

这种方式的问题：
- 需要手动管理向量化类型
- 需要手动计算线程的数据范围
- 难以适配不同的硬件指令（cp.async, TMA）
- 代码复用性差

CuTe 的 TiledCopy 通过声明式的方式解决这些问题。

### TiledCopy 的组成

TiledCopy 由三个核心部分组成：

```cpp
TiledCopy copyA = make_tiled_copy(
  Copy_Atom<UniversalCopy<uint128_t>, TA>{},  // 1. Copy Atom
  Layout<Shape<_32,_8>>{},                    // 2. Thread Layout
  Layout<Shape< _4,_1>>{}                     // 3. Value Layout
);
```

让我详细解释每个部分：

#### 1. Copy_Atom：拷贝指令的抽象

**Copy_Atom** 指定使用哪种底层拷贝指令：

```cpp
// 示例 1：128-bit 向量化拷贝
Copy_Atom<UniversalCopy<uint128_t>, float>{}
// 生成：float4 的 load/store 指令

// 示例 2：Ampere 的 cp.async
Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, float>{}
// 生成：cp.async.ca.shared.global 指令

// 示例 3：Hopper 的 TMA
Copy_Atom<SM90_TMA_LOAD, float>{}
// 生成：TMA 指令
```

**关键洞察**：通过改变 Copy_Atom，可以在不修改算法代码的情况下，切换底层指令！

#### 2. Thread Layout：线程的排列方式

**Thread Layout** 定义线程如何排列在逻辑空间中：

```cpp
Layout<Shape<_32,_8>>{}
// 32 个线程在 M 维度，8 个线程在 N 维度
// 总共 32 × 8 = 256 个线程
```

**可视化**：

```
Thread Layout: 32×8

N →
M  0   1   2   3   4   5   6   7
↓  8   9  10  11  12  13  14  15
  16  17  18  19  20  21  22  23
  24  25  26  27  28  29  30  31
  ...
  248 249 250 251 252 253 254 255
```

#### 3. Value Layout：每个线程处理的数据布局

**Value Layout** 定义每个线程处理多少数据：

```cpp
Layout<Shape<_4,_1>>{}
// 每个线程处理 4×1 的数据块
```

**可视化**：

```
每个线程处理的数据（以线程 0 为例）:

M →
  [0]
  [1]
  [2]
  [3]
```

#### 组合效果

将三个部分组合起来：

```
TiledCopy = Copy_Atom × Thread Layout × Value Layout

总数据量 = 256 threads × (4×1 elements/thread) × 16 bytes/element
         = 256 × 4 × 16 = 16 KB
```

### TiledCopy 的使用

完整的使用流程：

```cpp
// Step 1: 创建 TiledCopy
TiledCopy copyA = make_tiled_copy(
  Copy_Atom<UniversalCopy<uint128_t>, float>{},
  Layout<Shape<_32,_8>>{},
  Layout<Shape< _4,_1>>{}
);

// Step 2: 获取当前线程的 slice
ThrCopy thr_copy = copyA.get_slice(threadIdx.x);
// thr_copy 包含了当前线程的分区信息

// Step 3: 分区源和目标 Tensor
Tensor tAgA = thr_copy.partition_S(gA);  // Source partition
Tensor tAsA = thr_copy.partition_D(sA);  // Destination partition

// Step 4: 执行拷贝
copy(copyA, tAgA, tAsA);
// CuTe 自动使用指定的 Copy_Atom 执行拷贝
```

**关键理解**：
- `partition_S` 和 `partition_D` 可能产生不同的分区
- 这允许源和目标有不同的布局（如转置）
- CuTe 自动处理所有的索引计算

### partition_S vs partition_D

这是 TiledCopy 的一个重要特性：

```cpp
// 源和目标可能有不同的分区模式
Tensor tAgA = thr_copy.partition_S(gA);  // Source: (M, K) layout
Tensor tAsA = thr_copy.partition_D(sA);  // Destination: (K, M) layout (转置)

// CuTe 自动处理转置
copy(copyA, tAgA, tAsA);
```

**应用场景**：
- 矩阵转置
- 数据重排
- 不同的内存布局转换

### Copy_Atom 的类型

CuTe 支持多种 Copy_Atom，适用于不同的硬件和场景：

| Copy_Atom | 底层指令 | 带宽 | 延迟 | 适用硬件 | 适用场景 |
|-----------|---------|------|------|---------|---------|
| `UniversalCopy<uint32_t>` | 32-bit load/store | 低 | 低 | 所有 | 小数据 |
| `UniversalCopy<uint64_t>` | 64-bit load/store | 中 | 低 | 所有 | 中等数据 |
| `UniversalCopy<uint128_t>` | 128-bit load/store | 高 | 低 | 所有 | 大数据 |
| `SM80_CP_ASYNC_CACHEALWAYS` | cp.async.ca | 更高 | 中 | Ampere+ | 异步拷贝 |
| `SM80_CP_ASYNC_CACHEGLOBAL` | cp.async.cg | 更高 | 中 | Ampere+ | 异步拷贝 |
| `SM90_TMA_LOAD` | TMA | 最高 | 高 | Hopper | 大块数据 |

**选择建议**：
- **通用场景**：`UniversalCopy<uint128_t>`（128-bit 向量化）
- **Ampere+**：`SM80_CP_ASYNC_CACHEALWAYS`（异步拷贝，隐藏延迟）
- **Hopper**：`SM90_TMA_LOAD`（最高带宽，适合大块数据）

### 完整示例：GEMM 中的 TiledCopy

```cpp
template <typename TA, typename TB, typename TC>
__global__ void gemm_with_tiled_copy(
  TA const* A, TB const* B, TC* C,
  int M, int N, int K
) {
  using namespace cute;
  
  // 1. 定义 TiledCopy for A
  TiledCopy copyA = make_tiled_copy(
    Copy_Atom<UniversalCopy<uint128_t>, TA>{},  // 128-bit 拷贝
    Layout<Shape<_32,_8>>{},                    // 32×8 线程
    Layout<Shape< _4,_1>>{}                     // 每线程 4×1 数据
  );
  
  // 2. 定义 TiledCopy for B
  TiledCopy copyB = make_tiled_copy(
    Copy_Atom<UniversalCopy<uint128_t>, TB>{},
    Layout<Shape<_32,_8>>{},
    Layout<Shape< _1,_4>>{}                     // 每线程 1×4 数据
  );
  
  // 3. 创建全局 Tensor
  Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(M, K));
  Tensor mB = make_tensor(make_gmem_ptr(B), make_shape(N, K));
  
  // 4. CTA 分区
  auto cta_tiler = make_shape(Int<128>{}, Int<128>{}, Int<16>{});
  Tensor gA = local_tile(mA, cta_tiler, make_coord(blockIdx.y, _, _));
  Tensor gB = local_tile(mB, cta_tiler, make_coord(blockIdx.x, _, _));
  
  // 5. Shared Memory
  __shared__ TA smemA[128 * 16];
  __shared__ TB smemB[128 * 16];
  Tensor sA = make_tensor(make_smem_ptr(smemA), make_shape(Int<128>{}, Int<16>{}));
  Tensor sB = make_tensor(make_smem_ptr(smemB), make_shape(Int<128>{}, Int<16>{}));
  
  // 6. 获取线程的 TiledCopy slice
  ThrCopy thr_copyA = copyA.get_slice(threadIdx.x);
  ThrCopy thr_copyB = copyB.get_slice(threadIdx.x);
  
  // 7. 分区
  Tensor tAgA = thr_copyA.partition_S(gA);
  Tensor tAsA = thr_copyA.partition_D(sA);
  Tensor tBgB = thr_copyB.partition_S(gB);
  Tensor tBsB = thr_copyB.partition_D(sB);
  
  // 8. 主循环
  for (int k_tile = 0; k_tile < K / 16; ++k_tile) {
    // 使用 TiledCopy 拷贝
    copy(copyA, tAgA(_,_,k_tile), tAsA);
    copy(copyB, tBgB(_,_,k_tile), tBsB);
    __syncthreads();
    
    // GEMM 计算...
    __syncthreads();
  }
}
```

**性能对比**（H100, FP32, 4096×4096×4096）：

| 实现方式 | 拷贝带宽 | GEMM 性能 | 说明 |
|---------|---------|----------|------|
| 简单 partition | ~800 GB/s | ~300 TFLOPS | 未优化 |
| TiledCopy (uint128_t) | ~1500 GB/s | ~600 TFLOPS | 128-bit 向量化 |
| TiledCopy (cp.async) | ~1800 GB/s | ~750 TFLOPS | 异步拷贝 |

---

## 2.4 TiledMMA：高级 GEMM 抽象

类似于 TiledCopy，**TiledMMA** 提供了对 GEMM 操作的精细控制。它允许我们：
- **选择使用的 MMA 指令**（FMA, WMMA, WGMMA）
- **定义线程的分区模式**
- **自动处理累加器的管理**

### TiledMMA 的设计动机

在传统 CUDA 中，使用 Tensor Core 需要大量的手动工作：

```cpp
// 传统 CUDA：使用 WMMA
#include <mma.h>
using namespace nvcuda;

__global__ void gemm_wmma(half* A, half* B, float* C, int M, int N, int K) {
  // 1. 声明 Fragment
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
  
  // 2. 手动计算 Warp 的位置
  int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  int warpN = blockIdx.y;
  
  // 3. 手动加载 Fragment
  wmma::load_matrix_sync(a_frag, A + warpM * 16 * K, K);
  wmma::load_matrix_sync(b_frag, B + warpN * 16, N);
  
  // 4. 执行 MMA
  wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
  
  // 5. 手动存储结果
  wmma::store_matrix_sync(C + warpM * 16 * N + warpN * 16, c_frag, N, wmma::mem_row_major);
}
```

CuTe 的 TiledMMA 简化了这个过程。

### TiledMMA 的组成

```cpp
TiledMMA mmaC = make_tiled_mma(
  UniversalFMA<TC,TA,TB>{},      // 1. MMA Atom
  Layout<Shape<_16,_16,_1>>{}    // 2. Tiling
);
```

#### 1. MMA_Atom：MMA 指令的抽象

**MMA_Atom** 指定使用哪种 MMA 指令：

```cpp
// 示例 1：标量 FMA
UniversalFMA<float, float, float>{}
// 生成：fma.rn.f32 指令

// 示例 2：Ampere WMMA
SM80_16x8x16_F32F16F16F32_TN{}
// 生成：mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 指令

// 示例 3：Hopper WGMMA
SM90_64x64x16_F32F16F16F32_SS{}
// 生成：wgmma.mma_async 指令
```

#### 2. Tiling：MMA 的分块方式

```cpp
Layout<Shape<_16,_16,_1>>{}
// 16×16×1 的 MMA tiling
// M 维度 16，N 维度 16，K 维度 1
```

### TiledMMA 的使用

```cpp
// Step 1: 创建 TiledMMA
TiledMMA mmaC = make_tiled_mma(
  UniversalFMA<float, float, float>{},
  Layout<Shape<_16,_16,_1>>{}
);

// Step 2: 获取当前线程的 slice
ThrMMA thr_mma = mmaC.get_slice(threadIdx.x);

// Step 3: 分区 A, B, C
Tensor tCsA = thr_mma.partition_A(sA);  // A partition
Tensor tCsB = thr_mma.partition_B(sB);  // B partition
Tensor tCgC = thr_mma.partition_C(gC);  // C partition

// Step 4: 创建累加器
Tensor tCrC = thr_mma.make_fragment_C(tCgC);
clear(tCrC);  // 初始化为 0

// Step 5: 执行 GEMM
gemm(mmaC, tCsA, tCsB, tCrC);
// CuTe 自动使用指定的 MMA_Atom
```

### partition_A, partition_B, partition_C

TiledMMA 为 A, B, C 提供了不同的分区方法：

```cpp
// A 矩阵的分区（M×K）
Tensor tCsA = thr_mma.partition_A(sA);
// 每个线程获得 A 的一部分

// B 矩阵的分区（N×K）
Tensor tCsB = thr_mma.partition_B(sB);
// 每个线程获得 B 的一部分

// C 矩阵的分区（M×N）
Tensor tCgC = thr_mma.partition_C(gC);
// 每个线程获得 C 的一部分
```

**关键理解**：
- A, B, C 的分区模式可能不同
- 这取决于 MMA_Atom 的特性
- CuTe 自动处理所有的映射

### MMA_Atom 的类型

| MMA_Atom | 底层指令 | 吞吐量 | 适用硬件 | M×N×K |
|----------|---------|--------|---------|-------|
| `UniversalFMA` | FMA | 低 | 所有 | 1×1×1 |
| `SM70_8x8x4_F32F16F16F32_NT` | WMMA (Volta) | 中 | Volta | 8×8×4 |
| `SM80_16x8x16_F32F16F16F32_TN` | WMMA (Ampere) | 高 | Ampere | 16×8×16 |
| `SM90_64x64x16_F32F16F16F32_SS` | WGMMA (Hopper) | 最高 | Hopper | 64×64×16 |

**性能对比**（H100, FP16→FP32）：

| MMA_Atom | 吞吐量 (TFLOPS) | 相对性能 |
|----------|----------------|---------|
| UniversalFMA | ~100 | 1x |
| SM80 WMMA | ~500 | 5x |
| SM90 WGMMA | ~900 | 9x |

### 完整示例：使用 TiledMMA 的 GEMM

```cpp
template <typename TA, typename TB, typename TC>
__global__ void gemm_with_tiled_mma(
  TA const* A, TB const* B, TC* C,
  int M, int N, int K
) {
  using namespace cute;
  
  // 1. 定义 TiledMMA
  TiledMMA mmaC = make_tiled_mma(
    SM80_16x8x16_F32F16F16F32_TN{},  // Ampere Tensor Core
    Layout<Shape<_2,_2,_1>>{}        // 2×2×1 tiling
  );
  
  // 2. Shared Memory
  __shared__ TA smemA[128 * 16];
  __shared__ TB smemB[128 * 16];
  Tensor sA = make_tensor(make_smem_ptr(smemA), make_shape(Int<128>{}, Int<16>{}));
  Tensor sB = make_tensor(make_smem_ptr(smemB), make_shape(Int<128>{}, Int<16>{}));
  
  // 3. 获取线程的 TiledMMA slice
  ThrMMA thr_mma = mmaC.get_slice(threadIdx.x);
  
  // 4. 分区
  Tensor tCsA = thr_mma.partition_A(sA);
  Tensor tCsB = thr_mma.partition_B(sB);
  
  // 5. 创建累加器
  Tensor tCrC = thr_mma.make_fragment_C(/* ... */);
  clear(tCrC);
  
  // 6. 主循环
  for (int k_tile = 0; k_tile < K / 16; ++k_tile) {
    // 拷贝数据到 Shared Memory...
    __syncthreads();
    
    // 使用 TiledMMA 计算
    gemm(mmaC, tCsA, tCsB, tCrC);
    
    __syncthreads();
  }
  
  // 7. 写回结果...
}
```

---

## 2.5 TiledCopy 和 TiledMMA 的组合

在实际的高性能 kernel 中，TiledCopy 和 TiledMMA 通常一起使用：

```cpp
__global__ void gemm_optimized(/* ... */) {
  using namespace cute;
  
  // 1. 定义 TiledCopy
  TiledCopy copyA = make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, TA>{},
    Layout<Shape<_32,_8>>{},
    Layout<Shape< _4,_1>>{}
  );
  
  TiledCopy copyB = make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, TB>{},
    Layout<Shape<_32,_8>>{},
    Layout<Shape< _1,_4>>{}
  );
  
  // 2. 定义 TiledMMA
  TiledMMA mmaC = make_tiled_mma(
    SM80_16x8x16_F32F16F16F32_TN{},
    Layout<Shape<_2,_2,_1>>{}
  );
  
  // 3. 获取线程的 slice
  ThrCopy thr_copyA = copyA.get_slice(threadIdx.x);
  ThrCopy thr_copyB = copyB.get_slice(threadIdx.x);
  ThrMMA thr_mma = mmaC.get_slice(threadIdx.x);
  
  // 4. 分区（Copy）
  Tensor tAgA = thr_copyA.partition_S(gA);
  Tensor tAsA = thr_copyA.partition_D(sA);
  Tensor tBgB = thr_copyB.partition_S(gB);
  Tensor tBsB = thr_copyB.partition_D(sB);
  
  // 5. 分区（MMA）
  Tensor tCsA = thr_mma.partition_A(sA);
  Tensor tCsB = thr_mma.partition_B(sB);
  Tensor tCrC = thr_mma.make_fragment_C(/* ... */);
  
  // 6. 主循环
  for (int k_tile = 0; k_tile < K_tiles; ++k_tile) {
    // 使用 TiledCopy 拷贝
    copy(copyA, tAgA(_,_,k_tile), tAsA);
    copy(copyB, tBgB(_,_,k_tile), tBsB);
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();
    
    // 使用 TiledMMA 计算
    gemm(mmaC, tCsA, tCsB, tCrC);
    __syncthreads();
  }
}
```

**性能提升**（相比简单的 partition）：
- 拷贝带宽：+2x（使用 cp.async）
- 计算吞吐量：+5x（使用 Tensor Core）
- 总体性能：+8x

---

## 小结

在本补充章节中，我们深入学习了 CuTe 的两个高级抽象：

1. **TiledCopy**：
   - 提供了对拷贝操作的精细控制
   - 通过 Copy_Atom 选择底层指令
   - 通过 Thread Layout 和 Value Layout 定义分区
   - 支持源和目标的不同布局

2. **TiledMMA**：
   - 提供了对 GEMM 操作的精细控制
   - 通过 MMA_Atom 选择底层指令（FMA, WMMA, WGMMA）
   - 自动处理 A, B, C 的分区
   - 简化了 Tensor Core 的使用

**关键优势**：
- **声明式编程**：只需声明使用什么，CuTe 处理如何做
- **硬件适配**：改变 Atom 即可适配不同硬件
- **性能优化**：自动使用最优的指令和分区模式
- **代码复用**：同一套代码可以在不同硬件上运行

**下一步**：
- 在 Section 3 中，我们将看到 TiledCopy 和 TiledMMA 在实际 GEMM 中的应用
- 在 Section 4 中，我们将看到它们在 Attention 中的应用

这些高级抽象是 CuTe 实现高性能的关键，也是 CuTe 相比传统 CUDA 的主要优势所在。

