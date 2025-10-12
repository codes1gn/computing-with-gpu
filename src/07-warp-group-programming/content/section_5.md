# 5. 性能优化与最佳实践

在掌握了 Warp Group 和 WGMMA 的基本使用后,本节将深入探讨性能优化技巧和最佳实践。我们将学习如何调优 Warp Group 调度、优化数据布局、减少同步开销,以及使用 Nsight Compute 进行性能分析。

## 5.1 Warp Group 的调度优化

### 硬件调度器的工作原理

Hopper H100 的每个 SM 包含 4 个 Warp Scheduler,负责调度 Warp 的执行:

```
SM (Streaming Multiprocessor)
├── Warp Scheduler 0 ──┐
├── Warp Scheduler 1   ├─ 管理 64 个 Warp
├── Warp Scheduler 2   │  (2048 threads)
└── Warp Scheduler 3 ──┘
```

**调度策略**:
- **Round-Robin**: 轮流调度各个 Warp
- **优先级**: 就绪的 Warp 优先调度
- **Warp Group 感知**: 同一 Warp Group 的 Warp 协同调度

### Warp Group 数量的选择

选择合适的 Warp Group 数量对性能至关重要:

**1 个 Warp Group (128 threads)**:
```cpp
dim3 block(128);

// Pros:
// - 低寄存器压力
// - 更多 Shared Memory per Warp Group
// - 适合复杂 Kernel

// Cons:
// - 低占用率 (128 / 2048 = 6.25%)
// - 难以隐藏延迟
// - SM 利用率低
```

**2 个 Warp Group (256 threads)**:
```cpp
dim3 block(256);

// Pros:
// - 平衡的占用率 (256 / 2048 = 12.5%)
// - 适中的资源压力
// - 推荐配置

// Cons:
// - 仍然较低的占用率
```

**4 个 Warp Group (512 threads)**:
```cpp
dim3 block(512);

// Pros:
// - 较高占用率 (512 / 2048 = 25%)
// - 更好的延迟隐藏
// - 适合内存密集型 Kernel

// Cons:
// - 更高的寄存器压力
// - Shared Memory 竞争
```

**8 个 Warp Group (1024 threads)**:
```cpp
dim3 block(1024);

// Pros:
// - 最高占用率 (1024 / 2048 = 50%)
// - 最佳延迟隐藏

// Cons:
// - 极高的寄存器压力
// - 可能限制每 SM 的 Block 数量
// - 需要仔细的资源管理
```

### 占用率计算器

使用 CUDA Occupancy API 计算最优配置:

```cpp
#include <cuda_runtime.h>
#include <stdio.h>

void calculate_optimal_config() {
  int device;
  cudaGetDevice(&device);
  
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, device);
  
  printf("Device: %s\n", prop.name);
  printf("Max threads per SM: %d\n", prop.maxThreadsPerMultiProcessor);
  printf("Max threads per block: %d\n", prop.maxThreadsPerBlock);
  printf("Registers per SM: %d\n", prop.regsPerMultiprocessor);
  printf("Shared memory per SM: %zu KB\n", prop.sharedMemPerMultiprocessor / 1024);
  
  // Test different block sizes
  int blockSizes[] = {128, 256, 512, 1024};
  
  for (int i = 0; i < 4; ++i) {
    int blockSize = blockSizes[i];
    int numBlocks;
    
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &numBlocks,
      my_warpgroup_kernel,
      blockSize,
      0  // Dynamic shared memory
    );
    
    int activeThreads = numBlocks * blockSize;
    float occupancy = 100.0f * activeThreads / prop.maxThreadsPerMultiProcessor;
    
    printf("\nBlock size: %d\n", blockSize);
    printf("  Active blocks per SM: %d\n", numBlocks);
    printf("  Active threads per SM: %d\n", activeThreads);
    printf("  Occupancy: %.1f%%\n", occupancy);
  }
}
```

### 指令级并行 (ILP)

在 Warp Group 内增加指令级并行:

```cpp
__global__ void ilp_optimized_gemm() {
  // Multiple accumulators for ILP
  float acc0[32] = {0.0f};
  float acc1[32] = {0.0f};
  float acc2[32] = {0.0f};
  float acc3[32] = {0.0f};
  
  for (int k = 0; k < K_tiles; k += 4) {
    // Issue 4 WGMMA instructions back-to-back
    wgmma.mma_async.m64n64k16(acc0, smem_A[k+0], smem_B[k+0]);
    wgmma.mma_async.m64n64k16(acc1, smem_A[k+1], smem_B[k+1]);
    wgmma.mma_async.m64n64k16(acc2, smem_A[k+2], smem_B[k+2]);
    wgmma.mma_async.m64n64k16(acc3, smem_A[k+3], smem_B[k+3]);
    
    cg::warpgroup_arrive();
    cg::warpgroup_arrive();
    cg::warpgroup_arrive();
    cg::warpgroup_arrive();
    
    // Wait for all 4 to complete
    cg::warpgroup_wait(0);
  }
  
  // Combine results
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    acc0[i] += acc1[i] + acc2[i] + acc3[i];
  }
}
```

**性能提升**:
- 隐藏 WGMMA 延迟
- 提高 Tensor Core 利用率
- 典型提升: 10-20%

## 5.2 WGMMA 的数据布局优化

### Swizzle 模式详解

Swizzle 是一种内存布局优化,用于避免 Shared Memory Bank Conflict:

**Shared Memory Bank 结构**:
```
Hopper H100:
- 128 banks
- 4 bytes per bank
- 128 banks * 4 bytes = 512 bytes per row
```

**Bank Conflict 示例**:
```cpp
// Without swizzle: Bank conflicts
__shared__ half smem[64][64];

// Thread 0, 32, 64, 96 access:
// smem[0][0], smem[0][1], smem[0][2], smem[0][3]
// All map to bank 0 → 4-way conflict!
```

**Swizzle 解决方案**:
```cpp
// With 128B swizzle
__shared__ __align__(128) half smem[64][64];

// Hardware applies XOR pattern:
// bank = (row ^ (col / 64)) % 128

// Thread 0, 32, 64, 96 now access different banks
// → No conflict!
```

### Swizzle 模式选择

Hopper 支持 3 种 Swizzle 模式:

**128B Swizzle** (推荐):
```cpp
__shared__ __align__(128) half smem[64][64];

// Best for:
// - 64x64 tiles
// - FP16/BF16 data
// - Maximum conflict avoidance
```

**64B Swizzle**:
```cpp
__shared__ __align__(128) half smem[64][32];

// Best for:
// - 64x32 tiles
// - Narrower matrices
```

**32B Swizzle**:
```cpp
__shared__ __align__(128) half smem[64][16];

// Best for:
// - 64x16 tiles
// - Minimal swizzle overhead
```

### 内存对齐要求

WGMMA 要求严格的内存对齐:

```cpp
// Correct: 128-byte aligned
__shared__ __align__(128) half smem_A[64][16];
__shared__ __align__(128) half smem_B[16][64];

// Incorrect: Not aligned
__shared__ half smem_A[64][16];  // ❌ May cause errors

// Verify alignment at runtime
assert(((uintptr_t)smem_A) % 128 == 0);
```

### CuTe Layout 的使用

CuTe 库提供了自动 Swizzle 支持:

```cpp
#include <cute/tensor.hpp>
using namespace cute;

// Define swizzled layout
auto smem_layout = make_layout(
  make_shape(Int<64>{}, Int<64>{}),
  make_stride(Int<64>{}, Int<1>{})
);

// Apply 128B swizzle
auto swizzled_layout = composition(
  Swizzle<3, 3, 3>{},  // 128B swizzle
  smem_layout
);

// Create tensor with swizzled layout
__shared__ half smem_raw[64 * 64];
auto smem_tensor = make_tensor(
  make_smem_ptr(smem_raw),
  swizzled_layout
);

// CuTe handles all swizzle details automatically!
```

## 5.3 Warp Group 同步的开销

### 同步开销对比

不同同步机制的开销:

```cpp
// Benchmark different sync methods
__global__ void sync_overhead_test() {
  auto wg = cg::this_warp_group();
  
  // 1. No sync (baseline)
  uint64_t start = clock64();
  // ... work ...
  uint64_t no_sync_time = clock64() - start;
  
  // 2. Warp sync
  start = clock64();
  __syncwarp();
  uint64_t warp_sync_time = clock64() - start;
  
  // 3. Warp Group sync
  start = clock64();
  cg::warpgroup_arrive();
  cg::warpgroup_wait(0);
  uint64_t wg_sync_time = clock64() - start;
  
  // 4. Block sync
  start = clock64();
  __syncthreads();
  uint64_t block_sync_time = clock64() - start;
}
```

**典型开销** (H100, cycles):
```
No sync:           0 cycles
__syncwarp():      2-4 cycles
warpgroup_wait():  5-10 cycles
__syncthreads():   20-40 cycles
```

### 减少同步次数

通过批处理减少同步:

```cpp
// Bad: Frequent sync
for (int k = 0; k < K_tiles; ++k) {
  wgmma.mma_async.m64n64k16(...);
  cg::warpgroup_arrive();
  cg::warpgroup_wait(0);  // Sync every iteration
}
// Total syncs: K_tiles

// Good: Batched sync
for (int k = 0; k < K_tiles; k += 4) {
  wgmma.mma_async.m64n64k16(...);  // Issue 4
  wgmma.mma_async.m64n64k16(...);
  wgmma.mma_async.m64n64k16(...);
  wgmma.mma_async.m64n64k16(...);
  
  cg::warpgroup_arrive();
  cg::warpgroup_arrive();
  cg::warpgroup_arrive();
  cg::warpgroup_arrive();
  
  cg::warpgroup_wait(0);  // Sync once for 4 ops
}
// Total syncs: K_tiles / 4
```

### 异步执行的优势

充分利用异步执行:

```cpp
// Synchronous (bad)
for (int k = 0; k < K_tiles; ++k) {
  load_data(k);
  __syncthreads();
  
  compute(k);
  __syncthreads();
}
// No overlap

// Asynchronous (good)
for (int k = 0; k < K_tiles; ++k) {
  load_data_async(k);
  cg::warpgroup_arrive();
  
  // Do other work while loading
  if (k > 0) {
    compute(k - 1);
  }
  
  cg::warpgroup_wait(0);
}
// Load and compute overlapped
```

## 5.4 使用 Nsight Compute 分析 Warp Group 性能

### 关键性能指标

使用 Nsight Compute 分析 Warp Group Kernel:

```bash
# Profile with Nsight Compute
ncu --set full --target-processes all \
    --kernel-name my_warpgroup_kernel \
    --launch-skip 10 --launch-count 10 \
    ./my_app

# Key metrics to check:
# 1. Tensor Core utilization
# 2. Memory throughput
# 3. Warp stall reasons
# 4. Occupancy
```

### Tensor Core 利用率

检查 Tensor Core 是否充分利用:

```
Metric: sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed

Target: > 80%

If low:
- Check if enough WGMMA instructions issued
- Verify data is ready (no stalls)
- Increase ILP (multiple accumulators)
```

### 内存吞吐量

分析内存带宽利用:

```
Metrics:
- dram__throughput.avg.pct_of_peak_sustained_elapsed
- l2__throughput.avg.pct_of_peak_sustained_elapsed
- lts__throughput.avg.pct_of_peak_sustained_elapsed

Target: > 70% for memory-bound kernels

If low:
- Check TMA efficiency
- Verify coalesced access
- Increase pipeline depth
```

### Warp Stall 原因

识别性能瓶颈:

```
Metric: smsp__warp_issue_stalled_*

Common stall reasons:
1. smsp__warp_issue_stalled_wait
   → Waiting for dependencies
   → Solution: Increase ILP, pipeline depth

2. smsp__warp_issue_stalled_barrier
   → Barrier synchronization
   → Solution: Reduce sync frequency

3. smsp__warp_issue_stalled_membar
   → Memory barrier
   → Solution: Optimize memory access pattern

4. smsp__warp_issue_stalled_mio_throttle
   → Memory I/O throttle
   → Solution: Reduce memory pressure
```

### 占用率分析

检查 SM 占用率:

```
Metric: sm__warps_active.avg.pct_of_peak_sustained_active

Target: > 50%

If low:
- Check register usage (reduce if possible)
- Check shared memory usage
- Increase block size
- Reduce per-thread resource usage
```

### 性能分析脚本

创建自动化分析脚本:

```bash
#!/bin/bash
# File: profile_warpgroup.sh

KERNEL_NAME="warpgroup_gemm_kernel"
APP="./gemm_benchmark"

echo "Profiling Warp Group Kernel..."

# 1. Basic metrics
ncu --metrics \
  sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,\
  dram__throughput.avg.pct_of_peak_sustained_elapsed,\
  sm__warps_active.avg.pct_of_peak_sustained_active \
  --kernel-name $KERNEL_NAME \
  $APP

# 2. Detailed analysis
ncu --set full \
  --kernel-name $KERNEL_NAME \
  --launch-skip 10 --launch-count 10 \
  --export report \
  $APP

# 3. Generate report
ncu --import report.ncu-rep --page details > analysis.txt

echo "Analysis complete. See analysis.txt"
```

### 优化迭代流程

基于 Nsight Compute 结果的优化流程:

```
1. Profile baseline
   ↓
2. Identify bottleneck
   ↓
3. Apply optimization
   ↓
4. Profile again
   ↓
5. Compare metrics
   ↓
6. Repeat until satisfied
```

**示例优化路径**:
```
Iteration 1: Baseline
- Tensor Core util: 45%
- Memory throughput: 60%
- Occupancy: 25%

Iteration 2: Add double buffering
- Tensor Core util: 65% (+20%)
- Memory throughput: 75% (+15%)
- Occupancy: 25% (unchanged)

Iteration 3: Increase ILP (4 accumulators)
- Tensor Core util: 85% (+20%)
- Memory throughput: 80% (+5%)
- Occupancy: 25% (unchanged)

Iteration 4: Optimize block size (512 threads)
- Tensor Core util: 88% (+3%)
- Memory throughput: 82% (+2%)
- Occupancy: 50% (+25%)

Final: 88% Tensor Core utilization achieved!
```

---

**本节小结**:

我们学习了 Warp Group 的性能优化技巧:
1. **调度优化**: Warp Group 数量选择,占用率计算,ILP 优化
2. **数据布局**: Swizzle 模式,内存对齐,CuTe Layout
3. **同步开销**: 减少同步次数,充分利用异步执行
4. **性能分析**: 使用 Nsight Compute 识别瓶颈,迭代优化

下一节我们将通过实战案例,展示如何将这些技术应用到实际的 GEMM 实现中。

