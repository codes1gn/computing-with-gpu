# 4. Warp Group 与 TMA 的协同

Warp Group 和 TMA (Tensor Memory Accelerator) 是 Hopper 架构的两大核心创新,它们的协同工作模式代表了 GPU 编程的新范式。本节将深入探讨如何将 TMA 的高效数据传输与 WGMMA 的强大计算能力结合起来,构建高性能的 GEMM Kernel。

## 4.1 TMA 以 Warp Group 为单位传输数据

### TMA 简介

张量内存加速器(Tensor Memory Accelerator, TMA)是 Hopper 引入的专用硬件单元,用于在 Global Memory 和 Shared Memory 之间高效传输多维张量数据。

**TMA 的核心特性**:
- **硬件加速**: 专用 DMA 引擎,不占用 SM 计算资源
- **异步传输**: 与计算完全重叠
- **多维支持**: 原生支持 1D-5D 张量
- **自动 Swizzle**: 硬件自动应用内存布局优化

### TMA 与 Warp Group 的天然配合

TMA 和 Warp Group 在设计上是互补的:

```
TMA 特点:
- 传输单位: 以 Warp Group 为粒度
- 目标: Shared Memory
- 模式: 异步,非阻塞

WGMMA 特点:
- 执行单位: Warp Group (128 threads)
- 数据源: Shared Memory
- 模式: 异步,非阻塞

完美匹配:
TMA → Shared Memory → WGMMA
```

### TMA 传输流程

一个典型的 TMA 传输流程:

```cpp
#include <cuda.h>
#include <cuda/barrier>
#include <cuda/cooperative_groups.h>

namespace cg = cooperative_groups;

__global__ void tma_wgmma_example(
  const half* gmem_A,
  const half* gmem_B,
  float* gmem_C,
  CUtensorMap* tma_desc_A,
  CUtensorMap* tma_desc_B
) {
  // Shared memory for double buffering
  __shared__ __align__(128) half smem_A[2][64][16];
  __shared__ __align__(128) half smem_B[2][16][64];
  
  // Barrier for TMA synchronization
  __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
  
  auto wg = cg::this_warp_group();
  int wg_id = wg.meta_group_rank();
  
  // Initialize barrier (only one thread)
  if (threadIdx.x == 0) {
    init(&barrier, blockDim.x);
  }
  __syncthreads();
  
  // TMA load (only one thread issues the command)
  if (threadIdx.x == 0) {
    // Load A matrix tile
    cuda::memcpy_async(
      smem_A[0],
      gmem_A,
      tma_desc_A,
      barrier
    );
    
    // Load B matrix tile
    cuda::memcpy_async(
      smem_B[0],
      gmem_B,
      tma_desc_B,
      barrier
    );
  }
  
  // Wait for TMA to complete
  barrier.arrive_and_wait();
  
  // Now all threads can use the data
  // WGMMA computation...
}
```

### TMA Tensor Map

TMA 使用 Tensor Map 描述数据布局:

```cpp
// Create TMA descriptor on host
CUtensorMap tma_desc;

// Tensor dimensions
uint64_t tensor_dims[2] = {M, K};  // A matrix: M x K
uint64_t tensor_strides[1] = {K * sizeof(half)};  // Row stride

// Tile dimensions
uint32_t tile_dims[2] = {64, 16};  // WGMMA tile size

// Swizzle mode
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B;

// Create descriptor
cuTensorMapEncodeTiled(
  &tma_desc,
  CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
  2,  // Rank (2D)
  gmem_A,  // Global memory pointer
  tensor_dims,
  tensor_strides,
  tile_dims,
  CU_TENSOR_MAP_INTERLEAVE_NONE,
  swizzle,
  CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);

// Copy descriptor to device
CUtensorMap* d_tma_desc;
cudaMalloc(&d_tma_desc, sizeof(CUtensorMap));
cudaMemcpy(d_tma_desc, &tma_desc, sizeof(CUtensorMap), 
           cudaMemcpyHostToDevice);
```

### TMA 的优势

相比传统的 `cudaMemcpyAsync` 或手动加载:

**传统方法**:
```cpp
// Manual load: All threads participate
__shared__ half smem_A[64][16];

int tid = threadIdx.x;
for (int i = tid; i < 64 * 16; i += blockDim.x) {
  int row = i / 16;
  int col = i % 16;
  smem_A[row][col] = gmem_A[row * K + col];
}
__syncthreads();

// Drawbacks:
// - All threads busy (can't compute)
// - Manual indexing (error-prone)
// - No automatic swizzle
```

**TMA 方法**:
```cpp
// TMA load: Only one thread issues command
if (threadIdx.x == 0) {
  cuda::memcpy_async(smem_A, gmem_A, tma_desc, barrier);
}

// Other threads can do other work immediately!
// Hardware handles:
// - Data transfer
// - Swizzle application
// - Synchronization
```

**性能提升**:
- **带宽**: 接近理论峰值 (3.35 TB/s on H100)
- **延迟**: 硬件 DMA,低延迟
- **占用**: 释放线程做计算

## 4.2 Warp Group 等待 TMA 完成:`warpgroup_wait`

### 同步机制

TMA 和 WGMMA 都是异步操作,需要正确的同步:

```cpp
// Synchronization points:
// 1. TMA completion → Data ready for WGMMA
// 2. WGMMA completion → Result ready for use

__global__ void sync_example() {
  __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
  __shared__ half smem_A[64][16];
  
  auto wg = cg::this_warp_group();
  
  // 1. Issue TMA load
  if (threadIdx.x == 0) {
    cuda::memcpy_async(smem_A, gmem_A, tma_desc, barrier);
  }
  
  // 2. Wait for TMA (all threads)
  barrier.arrive_and_wait();
  
  // 3. Issue WGMMA
  wgmma.mma_async.m64n64k16(...);
  cg::warpgroup_arrive();
  
  // 4. Wait for WGMMA
  cg::warpgroup_wait(0);
  
  // 5. Use result
  // ...
}
```

### Barrier vs Warpgroup Wait

两种等待机制的区别:

**CUDA Barrier** (TMA 同步):
```cpp
cuda::barrier<cuda::thread_scope_block> barrier;

// All threads in block wait
barrier.arrive_and_wait();

// Use case: Wait for TMA completion
```

**Warpgroup Wait** (WGMMA 同步):
```cpp
cg::warpgroup_arrive();  // Signal WGMMA issued
cg::warpgroup_wait(0);   // Wait for WGMMA completion

// Use case: Wait for WGMMA computation
```

### 流水线同步

在流水线中,需要精确控制同步点:

```cpp
__global__ void pipelined_sync() {
  constexpr int STAGES = 2;
  
  __shared__ cuda::barrier<cuda::thread_scope_block> barriers[STAGES];
  __shared__ half smem_A[STAGES][64][16];
  
  auto wg = cg::this_warp_group();
  
  // Initialize barriers
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      init(&barriers[s], blockDim.x);
    }
  }
  __syncthreads();
  
  // Prologue: Fill pipeline
  for (int s = 0; s < STAGES; ++s) {
    if (threadIdx.x == 0) {
      cuda::memcpy_async(smem_A[s], gmem_A + s * tile_size, 
                         tma_desc, barriers[s]);
    }
  }
  
  // Main loop
  for (int k = 0; k < K_tiles - STAGES; ++k) {
    int read_stage = k % STAGES;
    int write_stage = (k + STAGES) % STAGES;
    
    // Wait for data to be ready
    barriers[read_stage].arrive_and_wait();
    
    // Compute with current stage
    wgmma.mma_async.m64n64k16(smem_A[read_stage], ...);
    cg::warpgroup_arrive();
    
    // Load next stage (overlapped)
    if (threadIdx.x == 0) {
      cuda::memcpy_async(smem_A[write_stage], 
                         gmem_A + (k + STAGES) * tile_size,
                         tma_desc, barriers[write_stage]);
    }
    
    // Wait for compute to finish before reusing buffer
    cg::warpgroup_wait(0);
  }
}
```

## 4.3 Warp Specialization:Producer-Consumer 模式

### 什么是 Warp Specialization

线程束特化(Warp Specialization)是 Hopper 引入的新编程模式,将 Warp Group 内的 4 个 Warp 分配不同的角色:

**传统模式** (所有 Warp 做相同工作):
```cpp
// All 4 warps do the same thing
for (int k = 0; k < K; ++k) {
  // All warps load data
  load_data(...);
  __syncthreads();
  
  // All warps compute
  compute(...);
  __syncthreads();
}

// Problem: Underutilization during load/compute phases
```

**Warp Specialization** (角色分工):
```cpp
int warp_id = threadIdx.x / 32;

if (warp_id == 0) {
  // Producer warp: Only load data
  for (int k = 0; k < K; ++k) {
    tma_load(...);
  }
} else {
  // Consumer warps: Only compute
  for (int k = 0; k < K; ++k) {
    wgmma_compute(...);
  }
}

// Benefit: Load and compute fully overlapped
```

### Producer Warp 的职责

Producer Warp 专门负责数据传输:

```cpp
__device__ void producer_warp(
  const half* gmem_A,
  const half* gmem_B,
  CUtensorMap* tma_desc_A,
  CUtensorMap* tma_desc_B,
  half smem_A[][64][16],
  half smem_B[][16][64],
  cuda::barrier<cuda::thread_scope_block> barriers[],
  int K_tiles
) {
  // Only warp 0 executes this
  if (threadIdx.x >= 32) return;
  
  // Only thread 0 issues TMA commands
  if (threadIdx.x != 0) return;
  
  for (int k = 0; k < K_tiles; ++k) {
    int stage = k % NUM_STAGES;
    
    // Load A tile
    cuda::memcpy_async(
      smem_A[stage],
      gmem_A + k * tile_offset_A,
      tma_desc_A,
      barriers[stage]
    );
    
    // Load B tile
    cuda::memcpy_async(
      smem_B[stage],
      gmem_B + k * tile_offset_B,
      tma_desc_B,
      barriers[stage]
    );
  }
}
```

### Consumer Warp 的职责

Consumer Warp 专门负责计算:

```cpp
__device__ void consumer_warps(
  half smem_A[][64][16],
  half smem_B[][16][64],
  cuda::barrier<cuda::thread_scope_block> barriers[],
  float acc[],
  int K_tiles
) {
  // Warps 1, 2, 3 execute this
  if (threadIdx.x < 32) return;
  
  auto wg = cg::this_warp_group();
  
  for (int k = 0; k < K_tiles; ++k) {
    int stage = k % NUM_STAGES;
    
    // Wait for data to be ready
    barriers[stage].arrive_and_wait();
    
    // Compute with WGMMA
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, ..., %31}, %32, %33;"
      : "+f"(acc[0]), ..., "+f"(acc[31])
      : "l"(smem_A[stage]), "l"(smem_B[stage])
    );
    
    cg::warpgroup_arrive();
    
    // Wait before reusing buffer
    cg::warpgroup_wait(NUM_STAGES - 1);
  }
}
```

### 完整的 Warp Specialization 示例

```cpp
__global__ void warp_specialized_gemm(
  const half* A,
  const half* B,
  float* C,
  CUtensorMap* tma_desc_A,
  CUtensorMap* tma_desc_B,
  int M, int N, int K
) {
  constexpr int NUM_STAGES = 2;
  
  // Shared memory
  __shared__ __align__(128) half smem_A[NUM_STAGES][64][16];
  __shared__ __align__(128) half smem_B[NUM_STAGES][16][64];
  __shared__ cuda::barrier<cuda::thread_scope_block> barriers[NUM_STAGES];
  
  // Accumulator (consumer warps only)
  float acc[32] = {0.0f};
  
  // Initialize barriers
  if (threadIdx.x == 0) {
    for (int s = 0; s < NUM_STAGES; ++s) {
      init(&barriers[s], blockDim.x);
    }
  }
  __syncthreads();
  
  int warp_id = threadIdx.x / 32;
  int K_tiles = K / 16;
  
  if (warp_id == 0) {
    // Producer warp
    producer_warp(A, B, tma_desc_A, tma_desc_B,
                  smem_A, smem_B, barriers, K_tiles);
  } else {
    // Consumer warps
    consumer_warps(smem_A, smem_B, barriers, acc, K_tiles);
    
    // Store results
    // ... (epilogue code)
  }
}
```

### Warp Specialization 的优势

**性能提升**:
```
传统模式:
Time = Load_Time + Compute_Time

Warp Specialization:
Time = max(Load_Time, Compute_Time)

Speedup = (Load_Time + Compute_Time) / max(Load_Time, Compute_Time)
        ≈ 1.5x - 2x (typical)
```

**资源利用**:
- Producer Warp: 1/4 的线程,100% 时间用于加载
- Consumer Warps: 3/4 的线程,100% 时间用于计算
- 总体: 更高的硬件利用率

## 4.4 流水线优化:重叠数据传输和计算

### 单缓冲 vs 双缓冲 vs 多缓冲

**单缓冲** (无重叠):
```cpp
for (int k = 0; k < K_tiles; ++k) {
  load(smem, k);      // Load
  wait_load();        // Wait
  compute(smem);      // Compute
  wait_compute();     // Wait
}

// Timeline:
// |Load0|Wait|Comp0|Wait|Load1|Wait|Comp1|Wait|...
// Efficiency: ~50%
```

**双缓冲** (部分重叠):
```cpp
load(smem[0], 0);     // Prologue
wait_load();

for (int k = 1; k < K_tiles; ++k) {
  int read = (k-1) % 2;
  int write = k % 2;
  
  load(smem[write], k);  // Load next
  compute(smem[read]);   // Compute current
  wait_compute();
  wait_load();
}

compute(smem[(K_tiles-1) % 2]);  // Epilogue

// Timeline:
// |Load0|Wait|Load1|Comp0|Load2|Comp1|...
// Efficiency: ~75%
```

**多缓冲** (完全重叠):
```cpp
constexpr int STAGES = 4;

// Prologue: Fill pipeline
for (int s = 0; s < STAGES; ++s) {
  load(smem[s], s);
}

// Main loop
for (int k = STAGES; k < K_tiles; ++k) {
  int read = (k - STAGES) % STAGES;
  int write = k % STAGES;
  
  wait_load(read);
  compute(smem[read]);
  load(smem[write], k);
}

// Epilogue: Drain pipeline
for (int s = 0; s < STAGES; ++s) {
  int read = (K_tiles - STAGES + s) % STAGES;
  wait_load(read);
  compute(smem[read]);
}

// Timeline:
// |L0|L1|L2|L3|C0+L4|C1+L5|C2+L6|...
// Efficiency: ~95%
```

### 流水线深度选择

选择合适的流水线深度:

**考虑因素**:
1. **Shared Memory 容量**:
```cpp
// H100: 228 KB shared memory per SM
// Example: FP16 64x64 tiles

// Single buffer: 64 * 64 * 2 * 2 = 16 KB (A + B)
// Double buffer: 16 KB * 2 = 32 KB
// 4-stage: 16 KB * 4 = 64 KB
// 8-stage: 16 KB * 8 = 128 KB

// Max stages: 228 KB / 16 KB ≈ 14 stages
```

2. **延迟隐藏**:
```cpp
// TMA latency: ~200-300 cycles
// WGMMA latency: ~25 cycles per instruction

// To hide TMA latency:
// Stages needed = TMA_latency / WGMMA_latency
//               = 250 / 25 = 10 stages

// Practical: 2-4 stages usually sufficient
```

3. **占用率影响**:
```cpp
// More stages → More shared memory → Lower occupancy
// Trade-off: Latency hiding vs Occupancy
```

### 完整的流水线 GEMM

```cpp
template<int STAGES>
__global__ void pipelined_gemm(
  const half* A, const half* B, float* C,
  CUtensorMap* tma_A, CUtensorMap* tma_B,
  int M, int N, int K
) {
  // Shared memory for pipeline
  __shared__ __align__(128) half smem_A[STAGES][64][16];
  __shared__ __align__(128) half smem_B[STAGES][16][64];
  __shared__ cuda::barrier<cuda::thread_scope_block> barriers[STAGES];
  
  // Accumulator
  float acc[32] = {0.0f};
  
  auto wg = cg::this_warp_group();
  int warp_id = threadIdx.x / 32;
  int K_tiles = K / 16;
  
  // Initialize barriers
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      init(&barriers[s], blockDim.x);
    }
  }
  __syncthreads();
  
  // Prologue: Fill pipeline
  if (warp_id == 0 && threadIdx.x == 0) {
    for (int s = 0; s < min(STAGES, K_tiles); ++s) {
      cuda::memcpy_async(smem_A[s], A + s * 64 * 16, 
                         tma_A, barriers[s]);
      cuda::memcpy_async(smem_B[s], B + s * 16 * 64,
                         tma_B, barriers[s]);
    }
  }
  
  // Main loop: Overlapped execution
  for (int k = 0; k < K_tiles; ++k) {
    int read_stage = k % STAGES;
    int write_stage = (k + STAGES) % STAGES;
    
    // Wait for data
    barriers[read_stage].arrive_and_wait();
    
    // Compute (consumer warps only)
    if (warp_id > 0) {
      asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0, %1, ..., %31}, %32, %33;"
        : "+f"(acc[0]), ..., "+f"(acc[31])
        : "l"(smem_A[read_stage]), "l"(smem_B[read_stage])
      );
      cg::warpgroup_arrive();
    }
    
    // Load next (producer warp only)
    if (warp_id == 0 && threadIdx.x == 0 && k + STAGES < K_tiles) {
      cuda::memcpy_async(smem_A[write_stage], 
                         A + (k + STAGES) * 64 * 16,
                         tma_A, barriers[write_stage]);
      cuda::memcpy_async(smem_B[write_stage],
                         B + (k + STAGES) * 16 * 64,
                         tma_B, barriers[write_stage]);
    }
    
    // Wait for compute before reusing buffer
    if (warp_id > 0) {
      cg::warpgroup_wait(STAGES - 1);
    }
  }
  
  // Store results
  if (warp_id > 0) {
    // Epilogue: Store C matrix
    // ... (distribution of acc[] to global memory)
  }
}
```

### 性能分析

流水线优化的性能提升:

| 配置 | 效率 | 性能 (TFLOPS) | 峰值占比 |
|------|------|--------------|---------|
| 无流水线 | 50% | 450 | 45% |
| 双缓冲 | 75% | 700 | 71% |
| 4-stage | 90% | 850 | 86% |
| 8-stage | 95% | 900 | 91% |

**观察**:
- 双缓冲已经能达到 70%+ 效率
- 4-stage 是性价比最高的选择
- 8-stage 提升有限,但占用更多 Shared Memory

---

**本节小结**:

我们学习了 Warp Group 与 TMA 的协同:
1. **TMA 传输**: 以 Warp Group 为单位,硬件加速的异步传输
2. **同步机制**: Barrier 等待 TMA,Warpgroup Wait 等待 WGMMA
3. **Warp Specialization**: Producer-Consumer 模式,角色分工
4. **流水线优化**: 多级缓冲,重叠数据传输和计算

下一节我们将学习性能优化的最佳实践,以及如何使用 Nsight Compute 分析 Warp Group 性能。

