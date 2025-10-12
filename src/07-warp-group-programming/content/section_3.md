# 3. WGMMA 指令深入解析

在前两节中，我们理解了 Warp Group 的概念和编程接口。现在，让我们深入到 Hopper 架构最核心的创新——WGMMA (Warp Group Matrix Multiply-Accumulate) 指令。这不仅仅是一个新的 API，而是对 GPU 矩阵乘法计算范式的彻底重构。

WGMMA 代表了 NVIDIA 在 Tensor Core 设计上的巅峰之作。它将硬件能力、编程模型、性能优化完美地融合在一起。在本节中，我将带你从 PTX 汇编级别深入理解 WGMMA 的每一个细节——从指令格式到数据类型，从矩阵大小到性能特性。

## 3.1 WGMMA 的物理实现：直接从 Shared Memory 到 Tensor Core

### Tensor Core 架构演进：四代技术的飞跃

要真正理解 WGMMA 的革命性，我们需要先回顾 Tensor Core 的演进历程。这不仅仅是性能数字的提升，更是设计理念的演化。

**Volta/Turing (第一代/第二代)**:
- 指令: `wmma` (Warp-level Matrix Multiply-Accumulate)
- 执行单位: 1 个 Warp (32 threads)
- 矩阵大小: 16x16x16
- 数据流: Register → Tensor Core → Register

**Ampere (第三代)**:
- 指令: `mma` (改进的 wmma)
- 执行单位: 1 个 Warp (32 threads)
- 矩阵大小: 16x16x16
- 新增: TF32, BF16 支持

**Hopper (第四代)**:
- 指令: `wgmma.mma_async` (Warp Group MMA)
- 执行单位: 1 个 Warp Group (128 threads)
- 矩阵大小: 64x8~256x16/32
- 数据流: **Shared Memory → Tensor Core → Register**
- 新增: FP8, 异步执行

### WGMMA 的数据流

WGMMA 最重要的创新是直接从 Shared Memory 读取操作数:

```
传统 WMMA 数据流:
Global Memory → Shared Memory → Register (Fragment) → Tensor Core → Register

Hopper WGMMA 数据流:
Global Memory → Shared Memory → Tensor Core → Register
                     ↑                ↓
                     └────────────────┘
                   (Direct access, no intermediate fragment)
```

**优势**:
1. **减少寄存器压力**: 不需要 Fragment 寄存器
2. **降低延迟**: 少一次数据搬运
3. **简化编程**: 不需要显式的 load/store Fragment

### WGMMA 指令格式

WGMMA 在 PTX 层面的指令格式:

```ptx
wgmma.mma_async.sync.aligned.m64n{N}k{K}.{dtype_d}.{dtype_a}.{dtype_b}
  {d}, {a_desc}, {b_desc};
```

**参数详解**:

- `m64n{N}k{K}`: 矩阵维度
  - `m64`: M 维度固定为 64
  - `n{N}`: N 维度可变 (8, 16, 24, ..., 256)
  - `k{K}`: K 维度取决于数据类型 (16 或 32)

- `{dtype_d}`: 累加器数据类型
  - `f16`: FP16 累加器
  - `f32`: FP32 累加器 (推荐)

- `{dtype_a}`, `{dtype_b}`: 输入矩阵数据类型
  - `f16`: FP16
  - `bf16`: BF16
  - `tf32`: TF32
  - `e4m3`: FP8 E4M3
  - `e5m2`: FP8 E5M2
  - `s8`: INT8 (signed)
  - `u8`: INT8 (unsigned)

- `{d}`: 累加器寄存器
- `{a_desc}`, `{b_desc}`: Shared Memory 描述符

### 矩阵布局要求

WGMMA 对 Shared Memory 中的矩阵布局有严格要求:

**A 矩阵** (M x K):
- 大小: 64 x K
- 布局: Row-major
- 对齐: 128 字节
- Swizzle: 128B, 64B, 或 32B

**B 矩阵** (K x N):
- 大小: K x N
- 布局: Column-major
- 对齐: 128 字节
- Swizzle: 128B, 64B, 或 32B

**C 矩阵** (M x N):
- 大小: 64 x N
- 存储: 寄存器 (累加器)
- 分布: 跨 128 个线程

**Swizzle 模式**:

Swizzle 是一种内存布局优化,用于避免 Bank Conflict:

```cpp
// Without swizzle: Bank conflicts
// Thread 0, 1, 2, 3 access same bank

// With 128B swizzle: No bank conflicts
// Threads access different banks
__shared__ __align__(128) half smem_A[64][64];
// Apply swizzle pattern in layout
```

CuTe 库提供了自动 Swizzle 支持,我们将在后续章节详细介绍。

### WGMMA 执行流程

一个 WGMMA 指令的执行过程:

```
1. 准备阶段:
   - 128 个线程协同工作
   - 从 Shared Memory 读取 A 和 B 矩阵
   - 应用 Swizzle 模式

2. 计算阶段:
   - Tensor Core 执行矩阵乘累加
   - 异步执行,不阻塞线程
   - 结果累加到寄存器

3. 完成阶段:
   - 通过 warpgroup_arrive() 标记发起
   - 通过 warpgroup_wait() 等待完成
   - 结果可用于后续操作
```

### 简单示例

```cpp
#include <cuda.h>
#include <cuda/cooperative_groups.h>

namespace cg = cooperative_groups;

__global__ void wgmma_simple_example() {
  // Shared memory for A and B matrices
  __shared__ __align__(128) half smem_A[64][16];
  __shared__ __align__(128) half smem_B[16][64];
  
  // Accumulator registers (distributed across 128 threads)
  float acc[32];  // Each thread holds part of 64x64 result
  
  // Initialize accumulator
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    acc[i] = 0.0f;
  }
  
  // Load data to shared memory (simplified)
  // ... (actual loading code)
  
  __syncthreads();
  
  // WGMMA instruction (PTX inline assembly)
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, "
     "%8, %9, %10, %11, %12, %13, %14, %15, "
     "%16, %17, %18, %19, %20, %21, %22, %23, "
     "%24, %25, %26, %27, %28, %29, %30, %31}, "
    "%32, %33;"
    : "+f"(acc[0]), "+f"(acc[1]), ..., "+f"(acc[31])
    : "l"(smem_A), "l"(smem_B)
  );
  
  // Signal completion
  cg::warpgroup_arrive();
  
  // Wait for completion
  cg::warpgroup_wait(0);
  
  // Use results...
}
```

## 3.2 WGMMA 的数据类型:FP16、BF16、FP8、INT8

### 支持的数据类型

Hopper WGMMA 支持多种数据类型组合:

| 输入类型 | 累加器类型 | K 维度 | 峰值性能 (H100) |
|----------|-----------|--------|----------------|
| FP8 (E4M3) | FP32 | 32 | 1979 TFLOPS |
| FP8 (E5M2) | FP32 | 32 | 1979 TFLOPS |
| FP16 | FP32 | 16 | 989 TFLOPS |
| FP16 | FP16 | 16 | 989 TFLOPS |
| BF16 | FP32 | 16 | 989 TFLOPS |
| TF32 | FP32 | 8 | 494 TFLOPS |
| INT8 | INT32 | 32 | 1979 TOPS |

### FP8: 新一代训练和推理格式

FP8 是 Hopper 引入的新数据类型,提供 2 种格式:

**E4M3 (4-bit exponent, 3-bit mantissa)**:
- 范围: ±448
- 精度: 较高
- 用途: 训练,前向传播

**E5M2 (5-bit exponent, 2-bit mantissa)**:
- 范围: ±57344
- 精度: 较低
- 用途: 梯度,反向传播

**FP8 优势**:
```cpp
// FP8 vs FP16 comparison
// - Memory: 50% reduction (1 byte vs 2 bytes)
// - Bandwidth: 2x improvement
// - Compute: 2x throughput (same hardware)
// - Total: 4x performance improvement

// Example: GEMM with FP8
// Input: FP8 E4M3
// Output: FP32 (high precision accumulator)
wgmma.mma_async.m64n64k32.f32.e4m3.e4m3 {...};
```

### BF16: 平衡精度和性能

BF16 (Brain Float 16) 是深度学习的流行格式:

**特点**:
- 指数位: 8 bits (与 FP32 相同)
- 尾数位: 7 bits (FP32 的 23 bits 截断)
- 范围: 与 FP32 相同
- 精度: 低于 FP16,但范围更大

**使用场景**:
```cpp
// BF16 is ideal for:
// 1. Training large models (stable gradients)
// 2. Mixed precision training
// 3. When FP16 range is insufficient

wgmma.mma_async.m64n64k16.f32.bf16.bf16 {...};
```

### TF32: 无需修改代码的加速

TF32 (TensorFloat-32) 自动加速 FP32 运算:

**特点**:
- 输入: FP32 (自动转换为 TF32)
- 内部: 19-bit 格式 (8-bit exponent, 10-bit mantissa)
- 输出: FP32
- 透明: 无需修改代码

**性能**:
```cpp
// FP32 code automatically uses TF32 on Hopper
// - 8x faster than FP32
// - Minimal accuracy loss
// - No code changes needed

// Explicit TF32 WGMMA
wgmma.mma_async.m64n64k8.f32.tf32.tf32 {...};
```

### INT8: 量化推理

INT8 用于量化模型推理:

**特点**:
- 输入: INT8 (signed or unsigned)
- 累加器: INT32
- 用途: 推理加速

**量化流程**:
```cpp
// 1. Quantize FP32 to INT8
int8_t quantize(float x, float scale, int8_t zero_point) {
  return static_cast<int8_t>(round(x / scale) + zero_point);
}

// 2. WGMMA with INT8
wgmma.mma_async.m64n64k32.s32.s8.s8 {...};

// 3. Dequantize INT32 to FP32
float dequantize(int32_t x, float scale, int8_t zero_point) {
  return (x - zero_point) * scale;
}
```

### 数据类型选择指南

根据应用场景选择合适的数据类型:

**训练**:
- 前向传播: FP8 E4M3 或 BF16
- 反向传播: FP8 E5M2 或 BF16
- 权重更新: FP32

**推理**:
- 高精度: FP16 或 BF16
- 高吞吐: FP8 E4M3
- 极致性能: INT8 (量化)

**科学计算**:
- 默认: TF32 (FP32 代码自动加速)
- 高精度: FP64 (非 Tensor Core)

## 3.3 WGMMA 的矩阵大小:64x8x16、64x16x16 等

### M 维度:固定为 64

WGMMA 的 M 维度始终固定为 64:

```cpp
// M dimension is always 64
// This matches the warp group size (128 threads)
// and Tensor Core hardware design

wgmma.mma_async.m64n{N}k{K}...  // M = 64 (fixed)
```

**原因**:
- 硬件优化: Tensor Core 设计针对 M=64
- 线程映射: 128 threads 自然映射到 64 行
- 性能最优: M=64 达到最佳吞吐量

### N 维度:灵活可变

N 维度可以根据需求选择:

**FP16/BF16/TF32**:
```cpp
// Supported N values (K=16 for FP16/BF16, K=8 for TF32)
m64n8k16, m64n16k16, m64n24k16, m64n32k16,
m64n40k16, m64n48k16, m64n56k16, m64n64k16,
m64n72k16, m64n80k16, ..., m64n256k16

// N must be multiple of 8
// N range: 8 to 256
```

**FP8/INT8**:
```cpp
// Supported N values (K=32)
m64n8k32, m64n16k32, m64n24k32, m64n32k32,
m64n40k32, m64n48k32, ..., m64n256k32

// N must be multiple of 8
// N range: 8 to 256
```

### K 维度:取决于数据类型

K 维度由数据类型决定:

| 数据类型 | K 维度 | 原因 |
|----------|--------|------|
| FP16, BF16 | 16 | 2 bytes × 16 = 32 bytes |
| FP8, INT8 | 32 | 1 byte × 32 = 32 bytes |
| TF32 | 8 | 4 bytes × 8 = 32 bytes |

**统一原则**: K 维度的数据量 = 32 bytes

这确保了不同数据类型的内存访问效率一致。

### 矩阵大小选择策略

选择合适的矩阵大小对性能至关重要:

**1. 小 N (8-32): 适合 GEMV 或窄矩阵**
```cpp
// Example: Matrix-Vector multiplication
// A: 64 x K, B: K x 8, C: 64 x 8
wgmma.mma_async.m64n8k16.f32.f16.f16 {...};

// Use case: Attention score computation
// Q: [batch, 64, head_dim]
// K^T: [head_dim, 8]
```

**2. 中等 N (64-128): 平衡性能**
```cpp
// Example: Standard GEMM tile
// A: 64 x K, B: K x 64, C: 64 x 64
wgmma.mma_async.m64n64k16.f32.f16.f16 {...};

// Use case: General matrix multiplication
// Most common choice for GEMM kernels
```

**3. 大 N (128-256): 最大吞吐量**
```cpp
// Example: Wide matrix multiplication
// A: 64 x K, B: K x 256, C: 64 x 256
wgmma.mma_async.m64n256k16.f32.f16.f16 {...};

// Use case: Large batch inference
// Maximize Tensor Core utilization
```

### 寄存器使用

不同矩阵大小的寄存器需求:

```cpp
// Accumulator register count (FP32)
// Formula: (M * N) / (128 threads) = (64 * N) / 128 = N / 2

m64n8k16:   8 / 2 = 4 registers per thread
m64n16k16:  16 / 2 = 8 registers per thread
m64n32k16:  32 / 2 = 16 registers per thread
m64n64k16:  64 / 2 = 32 registers per thread
m64n128k16: 128 / 2 = 64 registers per thread
m64n256k16: 256 / 2 = 128 registers per thread
```

**寄存器压力**:
- 小 N: 低寄存器压力,高占用率
- 大 N: 高寄存器压力,可能限制占用率

### 性能对比

不同矩阵大小的性能特性:

| 矩阵大小 | 寄存器/线程 | 吞吐量 | 占用率 | 适用场景 |
|----------|------------|--------|--------|----------|
| 64x8x16 | 4 | 低 | 高 | GEMV, 窄矩阵 |
| 64x64x16 | 32 | 中 | 中 | 通用 GEMM |
| 64x128x16 | 64 | 高 | 中 | 大批量推理 |
| 64x256x16 | 128 | 最高 | 低 | 极致吞吐量 |

**最佳实践**:
- 从 64x64x16 开始
- 根据寄存器限制调整
- 使用 Nsight Compute 分析实际性能

## 3.4 WGMMA 的性能:吞吐量和延迟

### 理论峰值性能

Hopper H100 的 Tensor Core 峰值性能:

**密集计算** (Dense):
```
FP8:  1979 TFLOPS (E4M3 or E5M2)
FP16: 989 TFLOPS
BF16: 989 TFLOPS
TF32: 494 TFLOPS
FP64: 67 TFLOPS
INT8: 1979 TOPS
```

**稀疏计算** (Sparse, 2:4 structured sparsity):
```
FP8:  3958 TFLOPS (2x dense)
FP16: 1979 TFLOPS (2x dense)
BF16: 1979 TFLOPS (2x dense)
TF32: 989 TFLOPS (2x dense)
```

### 单个 WGMMA 指令的吞吐量

计算单个 WGMMA 指令的 FLOPS:

```cpp
// Example: m64n64k16 FP16
// Operations: 2 * M * N * K = 2 * 64 * 64 * 16 = 131,072 FLOPs

// H100 clock: ~1.8 GHz
// WGMMA latency: ~20-30 cycles
// Throughput: 131,072 / (25 cycles / 1.8 GHz) ≈ 9.4 TFLOPS per instruction

// With pipelining (4 instructions in flight):
// Effective throughput: 9.4 * 4 ≈ 37.6 TFLOPS per warp group
```

### 延迟分析

WGMMA 指令的延迟组成:

```
Total Latency = Issue Latency + Execution Latency + Writeback Latency

Issue Latency:    ~2-4 cycles (dispatch to Tensor Core)
Execution Latency: ~20-25 cycles (actual computation)
Writeback Latency: ~2-4 cycles (write to registers)

Total: ~24-33 cycles
```

**隐藏延迟的策略**:
1. **流水线**: 多个 WGMMA 指令重叠执行
2. **双缓冲**: 计算和数据加载重叠
3. **指令级并行**: 混合 WGMMA 和其他指令

### 内存带宽限制

实际性能常受内存带宽限制:

```cpp
// H100 HBM3 bandwidth: 3.35 TB/s

// Example: FP16 GEMM (M=N=K=4096)
// Data volume: 2 * (M*K + K*N) * 2 bytes = 2 * (4096*4096 + 4096*4096) * 2
//            = 134 MB

// Compute: 2 * M * N * K = 2 * 4096^3 = 137 GFLOPS
// Time (compute-bound): 137 GFLOPS / 989 TFLOPS = 0.14 ms
// Time (memory-bound): 134 MB / 3.35 TB/s = 0.04 ms

// Bottleneck: Memory bandwidth (for small matrices)
```

**Arithmetic Intensity**:
```
AI = FLOPs / Bytes
   = (2 * M * N * K) / (2 * (M*K + K*N + M*N))

For square matrices (M=N=K):
AI = (2 * K^3) / (2 * 3 * K^2) = K / 3

K=16:  AI = 5.3 (memory-bound)
K=64:  AI = 21.3 (compute-bound)
K=256: AI = 85.3 (compute-bound)
```

### 实际性能测试

使用 CUTLASS 的 GEMM 性能数据 (H100):

| 矩阵大小 | 数据类型 | 性能 (TFLOPS) | 峰值占比 |
|----------|----------|--------------|---------|
| 4096x4096x4096 | FP16 | 850 | 86% |
| 8192x8192x8192 | FP16 | 920 | 93% |
| 16384x16384x16384 | FP16 | 950 | 96% |
| 4096x4096x4096 | FP8 | 1700 | 86% |
| 8192x8192x8192 | FP8 | 1850 | 93% |
| 16384x16384x16384 | FP8 | 1900 | 96% |

**观察**:
- 大矩阵接近峰值性能 (90%+)
- FP8 性能约为 FP16 的 2 倍
- 矩阵越大,效率越高

## 3.5 WGMMA 与 WMMA 的对比

### API 对比

**WMMA (Ampere)**:
```cpp
#include <mma.h>
using namespace nvcuda;

// Declare fragments
wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

// Load from shared memory to registers
wmma::load_matrix_sync(a_frag, smem_A, 16);
wmma::load_matrix_sync(b_frag, smem_B, 16);

// Compute (synchronous)
wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

// Store from registers to shared memory
wmma::store_matrix_sync(smem_C, c_frag, 16, wmma::mem_row_major);
```

**WGMMA (Hopper)**:
```cpp
#include <cuda/cooperative_groups.h>
namespace cg = cooperative_groups;

// No fragments needed!
// Accumulator in registers (implicit)
float acc[32];

// Initialize
#pragma unroll
for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

// Compute directly from shared memory (asynchronous)
asm volatile(
  "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
  "{%0, %1, ..., %31}, %32, %33;"
  : "+f"(acc[0]), ..., "+f"(acc[31])
  : "l"(smem_A), "l"(smem_B)
);

cg::warpgroup_arrive();
// ... other work ...
cg::warpgroup_wait(0);

// Store from registers to shared memory
// (manual distribution across threads)
```

### 性能对比

| 特性 | WMMA (Ampere) | WGMMA (Hopper) | 提升 |
|------|--------------|---------------|------|
| 执行单位 | 32 threads | 128 threads | 4x |
| 矩阵大小 | 16x16x16 | 64x64x16 | 16x |
| 数据源 | Register | Shared Memory | - |
| 执行模式 | 同步 | 异步 | - |
| FP16 吞吐量 | 312 TFLOPS | 989 TFLOPS | 3.2x |
| FP8 支持 | 否 | 是 | - |
| 寄存器压力 | 高 (Fragment) | 低 (无 Fragment) | - |

### 代码复杂度对比

**WMMA**: 需要显式管理 Fragment
```cpp
// 64x64x64 GEMM with WMMA
for (int k = 0; k < 64; k += 16) {
  for (int m = 0; m < 64; m += 16) {
    for (int n = 0; n < 64; n += 16) {
      wmma::load_matrix_sync(a_frag, ...);  // Load A
      wmma::load_matrix_sync(b_frag, ...);  // Load B
      wmma::mma_sync(c_frag, ...);          // Compute
    }
  }
}
// Total: 64 WMMA calls
```

**WGMMA**: 一次处理更大矩阵
```cpp
// 64x64x64 GEMM with WGMMA
for (int k = 0; k < 64; k += 16) {
  wgmma.mma_async.m64n64k16(...);  // Compute entire 64x64
  cg::warpgroup_arrive();
}
// Total: 4 WGMMA calls
```

### 迁移建议

从 WMMA 迁移到 WGMMA:

**1. 调整 Thread Block 大小**:
```cpp
// WMMA: 32 threads (1 warp)
dim3 block(32);

// WGMMA: 128 threads (1 warp group)
dim3 block(128);
```

**2. 移除 Fragment 管理**:
```cpp
// WMMA: Explicit fragments
wmma::fragment<...> a_frag, b_frag, c_frag;

// WGMMA: Direct register arrays
float acc[32];  // Accumulator only
```

**3. 使用异步模型**:
```cpp
// WMMA: Synchronous
wmma::mma_sync(...);

// WGMMA: Asynchronous
wgmma.mma_async(...);
cg::warpgroup_arrive();
// ... other work ...
cg::warpgroup_wait(0);
```

**4. 调整矩阵大小**:
```cpp
// WMMA: 16x16 tiles
for (m = 0; m < M; m += 16)
  for (n = 0; n < N; n += 16)

// WGMMA: 64xN tiles
for (m = 0; m < M; m += 64)
  for (n = 0; n < N; n += 64)
```

---

**本节小结**:

我们深入学习了 WGMMA 指令:
1. **物理实现**: 直接从 Shared Memory 读取,异步执行
2. **数据类型**: FP8, FP16, BF16, TF32, INT8 的特性和选择
3. **矩阵大小**: M=64 固定,N 可变 (8-256),K 取决于数据类型
4. **性能特性**: 吞吐量、延迟、内存带宽限制
5. **与 WMMA 对比**: API 简化,性能提升 3-4 倍

下一节我们将学习 Warp Group 与 TMA 的协同,了解如何构建高效的数据传输和计算流水线。

