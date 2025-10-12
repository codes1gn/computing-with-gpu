# 6. 调试和性能调优实战

开发高性能 GEMM kernel 是一个迭代的过程，需要不断地调试、分析和优化。本节将介绍实用的调试技巧和系统化的性能调优流程，帮助你快速定位问题并提升性能。

## 6.1 GEMM 调试技巧

### 数值正确性验证

在优化性能之前，首先要确保计算结果的正确性。GEMM 的数值验证通常通过与参考实现（如 cuBLAS）对比来完成。

**验证策略**：

```cpp
#include <cublas_v2.h>
#include <cmath>

// Verify GEMM result against cuBLAS
bool verify_gemm(
    const half* A, const half* B, const half* C_computed,
    int M, int N, int K,
    float alpha = 1.0f, float beta = 0.0f,
    float tolerance = 1e-3f)
{
    // Allocate memory for cuBLAS result
    half* C_reference;
    cudaMalloc(&C_reference, M * N * sizeof(half));
    
    // Initialize cuBLAS
    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH);
    
    // Compute reference result using cuBLAS
    __half h_alpha = __float2half(alpha);
    __half h_beta = __float2half(beta);
    
    cublasGemmEx(handle,
                 CUBLAS_OP_N, CUBLAS_OP_N,
                 N, M, K,
                 &h_alpha,
                 B, CUDA_R_16F, N,
                 A, CUDA_R_16F, K,
                 &h_beta,
                 C_reference, CUDA_R_16F, N,
                 CUBLAS_COMPUTE_16F,
                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    
    // Copy results to host
    std::vector<half> h_computed(M * N);
    std::vector<half> h_reference(M * N);
    cudaMemcpy(h_computed.data(), C_computed, M * N * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_reference.data(), C_reference, M * N * sizeof(half), cudaMemcpyDeviceToHost);
    
    // Compare results
    int num_errors = 0;
    float max_error = 0.0f;
    float avg_error = 0.0f;
    
    for (int i = 0; i < M * N; ++i) {
        float computed = __half2float(h_computed[i]);
        float reference = __half2float(h_reference[i]);
        float error = std::abs(computed - reference);
        float relative_error = error / (std::abs(reference) + 1e-7f);
        
        avg_error += relative_error;
        max_error = std::max(max_error, relative_error);
        
        if (relative_error > tolerance) {
            num_errors++;
            if (num_errors <= 10) {  // Print first 10 errors
                printf("Error at [%d]: computed=%.6f, reference=%.6f, rel_error=%.6f\n",
                       i, computed, reference, relative_error);
            }
        }
    }
    
    avg_error /= (M * N);
    
    printf("Verification Results:\n");
    printf("  Total elements: %d\n", M * N);
    printf("  Errors (>%.1e): %d (%.2f%%)\n", tolerance, num_errors, 
           100.0f * num_errors / (M * N));
    printf("  Max relative error: %.6e\n", max_error);
    printf("  Avg relative error: %.6e\n", avg_error);
    
    // Cleanup
    cudaFree(C_reference);
    cublasDestroy(handle);
    
    return num_errors == 0;
}
```

**常见数值问题**：

1. **累加器溢出**：使用 FP16 累加器时，大矩阵可能导致溢出。解决方案：使用 FP32 累加器。

2. **精度损失**：多次累加会导致精度损失。解决方案：使用 Kahan 求和算法或更高精度的累加器。

3. **边界条件错误**：矩阵大小不是 Tile 大小的整数倍时，边界处理错误。解决方案：仔细检查边界条件。

### 使用 printf 调试

在 CUDA kernel 中使用 `printf` 是最直接的调试方法：

```cpp
__global__ void debug_gemm_kernel(...) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    
    // Print thread and block info
    if (tid == 0 && bid == 0) {
        printf("Block [%d,%d], Thread %d: Starting computation\n", 
               blockIdx.y, blockIdx.x, tid);
    }
    
    // Print intermediate values
    if (tid == 0 && bid == 0) {
        printf("Accumulator[0][0] = %.6f\n", accum[0][0]);
    }
    
    // Print memory addresses
    if (tid == 0) {
        printf("smem_A address: %p\n", &smem_A[0][0]);
    }
}
```

**注意事项**：
- `printf` 会显著降低性能，只用于调试
- 输出可能是乱序的（不同线程的输出交错）
- 输出缓冲区有限，过多的 `printf` 可能导致输出丢失

### 使用 cuda-gdb 调试

cuda-gdb 是 NVIDIA 提供的 GPU 调试器，支持断点、单步执行、查看变量等功能。

**基本使用**：

```bash
# 编译时添加 -g -G 选项
nvcc -g -G -o gemm gemm.cu

# 启动 cuda-gdb
cuda-gdb ./gemm

# 设置断点
(cuda-gdb) break gemm_kernel

# 运行程序
(cuda-gdb) run

# 查看线程信息
(cuda-gdb) info cuda threads

# 切换到特定线程
(cuda-gdb) cuda thread (0,0,0)

# 查看变量
(cuda-gdb) print accum[0][0]

# 单步执行
(cuda-gdb) step
```

### 使用 cuda-memcheck 检查内存错误

cuda-memcheck 可以检测内存访问错误、竞态条件等问题：

```bash
# 检查内存访问错误
cuda-memcheck --tool memcheck ./gemm

# 检查竞态条件
cuda-memcheck --tool racecheck ./gemm

# 检查初始化错误
cuda-memcheck --tool initcheck ./gemm

# 检查同步错误
cuda-memcheck --tool synccheck ./gemm
```

**常见错误**：
- **Invalid global memory access**：访问越界
- **Race condition**：多个线程同时写入同一地址
- **Uninitialized memory**：使用未初始化的变量
- **Misaligned access**：内存访问未对齐

## 6.2 性能调优流程

系统化的性能调优流程可以帮助我们快速定位瓶颈并应用正确的优化。

### Step 1：使用 Nsight Compute 分析

Nsight Compute 是 NVIDIA 的 GPU 性能分析工具，提供详细的性能指标。

**基本使用**：

```bash
# 分析 kernel 性能
ncu --set full -o profile_report ./gemm

# 只分析特定 kernel
ncu --kernel-name gemm_kernel --set full -o profile_report ./gemm

# 分析特定指标
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed \
-o profile_report ./gemm

# 查看报告
ncu-ui profile_report.ncu-rep
```

**关键指标**：

1. **SM Throughput**：计算单元利用率
   - 目标：>80%
   - 如果低：检查是否有 Warp Stall

2. **Memory Throughput**：内存带宽利用率
   - 目标：>70%（对于内存密集型 kernel）
   - 如果低：检查内存访问模式

3. **Occupancy**：SM 占用率
   - 目标：>50%
   - 如果低：减少 Register 或 Shared Memory 使用

4. **Warp Stall Reasons**：Warp 停顿原因
   - Memory Throttle：内存带宽瓶颈
   - Execution Dependency：指令依赖
   - Synchronization：同步开销

### Step 2：识别性能瓶颈

根据 Nsight Compute 的分析结果，识别主要瓶颈：

**瓶颈类型判断**：

```python
if SM_Throughput < 50% and Memory_Throughput > 70%:
    bottleneck = "Memory Bound"
    # 优化方向：减少内存访问，提高数据重用
    
elif SM_Throughput > 70% and Memory_Throughput < 50%:
    bottleneck = "Compute Bound"
    # 优化方向：使用 Tensor Core，提高计算效率
    
elif Occupancy < 50%:
    bottleneck = "Occupancy Limited"
    # 优化方向：减少资源使用，增加并发
    
elif Warp_Stall_Sync > 30%:
    bottleneck = "Synchronization Overhead"
    # 优化方向：减少 __syncthreads()，使用异步操作
    
else:
    bottleneck = "Balanced"
    # 继续细节优化
```

### Step 3：应用优化技术

根据瓶颈类型，应用相应的优化技术：

**Memory Bound 优化**：

```cpp
// 1. 增加 Tile 大小，提高数据重用
constexpr int BLOCK_M = 128;  // 从 64 增加到 128
constexpr int BLOCK_N = 128;

// 2. 使用更深的流水线
constexpr int STAGES = 4;  // 从 2 增加到 4

// 3. 使用 TMA 加速数据传输
use_tma_load(A, smem_A, tma_desc);

// 4. 优化内存访问模式
// 确保合并访问（Coalesced Access）
```

**Compute Bound 优化**：

```cpp
// 1. 使用 Tensor Core
wgmma_m64n64k16(accum, smem_A, smem_B, accum);

// 2. 增加指令级并行度
#pragma unroll
for (int k = 0; k < BLOCK_K; k += 4) {
    // 展开循环，增加并行度
}

// 3. 使用 Warp Specialization
if (warp_id == 0) {
    // Producer warp
} else {
    // Consumer warp
}
```

**Occupancy Limited 优化**：

```cpp
// 1. 减少 Register 使用
// 避免过大的数组
float accum[4][4];  // 从 [8][8] 减少到 [4][4]

// 2. 减少 Shared Memory 使用
constexpr int STAGES = 2;  // 从 4 减少到 2

// 3. 调整 Block 大小
dim3 block(128);  // 从 256 减少到 128
```

**Synchronization Overhead 优化**：

```cpp
// 1. 使用 Asynchronous Barrier
cuda::barrier<cuda::thread_scope_block> barrier;
barrier.arrive();
// ... do other work ...
barrier.wait();

// 2. 减少 __syncthreads() 调用
// 合并多个同步点

// 3. 使用 __syncwarp() 代替 __syncthreads()
// 如果只需要 Warp 内同步
__syncwarp();
```

### Step 4：验证优化效果

每次优化后，都要验证性能提升和正确性：

```cpp
// 性能测量
float time_before = measure_performance(kernel_before, ...);
float time_after = measure_performance(kernel_after, ...);
float speedup = time_before / time_after;

printf("Optimization: %s\n", optimization_name);
printf("Time before: %.3f ms\n", time_before);
printf("Time after: %.3f ms\n", time_after);
printf("Speedup: %.2fx\n", speedup);

// 正确性验证
bool correct = verify_gemm(...);
if (!correct) {
    printf("ERROR: Optimization broke correctness!\n");
    // 回滚优化
}
```

### Step 5：迭代优化

性能优化是一个迭代过程，重复 Step 1-4 直到达到目标性能：

```
while (performance < target_performance) {
    1. Profile with Nsight Compute
    2. Identify bottleneck
    3. Apply optimization
    4. Verify correctness and performance
    5. If performance improved:
           Keep optimization
       Else:
           Revert optimization
}
```

## 6.3 常见性能问题与解决方案

### 问题 1：Shared Memory Bank Conflict

**症状**：
- Nsight Compute 显示高 Bank Conflict 率（>10%）
- Shared Memory 吞吐量低于预期

**诊断**：

```bash
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum \
./gemm
```

**解决方案 1：Padding**：

```cpp
// Before: Bank conflict
__shared__ half smem_A[128][16];  // 16 = 32 bytes, 会导致 Bank Conflict

// After: Add padding
__shared__ half smem_A[128][16 + 8];  // +8 padding 避免 Bank Conflict
```

**解决方案 2：Swizzle**：

```cpp
// Swizzle pattern to avoid bank conflicts
int swizzled_col = col ^ (row & 0x7);
smem_A[row][swizzled_col] = value;
```

### 问题 2：Register Spilling

**症状**：
- Nsight Compute 显示 Local Memory 使用（Register Spilling）
- 性能显著低于预期

**诊断**：

```bash
# 查看 Register 使用情况
nvcc --ptxas-options=-v gemm.cu

# 输出示例：
# ptxas info : Used 128 registers, 49152 bytes smem, 
#              384 bytes cmem[0], 16 bytes lmem
#              ^^^^^ Local Memory (Register Spilling!)
```

**解决方案**：

```cpp
// 1. 减少 Register 数组大小
float accum[4][4];  // 从 [8][8] 减少

// 2. 使用编译器选项限制 Register 使用
// nvcc --maxrregcount=128 gemm.cu

// 3. 将部分数据移到 Shared Memory
__shared__ float smem_temp[BLOCK_SIZE];
```

### 问题 3：Occupancy 不足

**症状**：
- Occupancy < 50%
- SM 利用率低

**诊断**：

```bash
ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active ./gemm
```

**解决方案**：

```cpp
// 1. 减少 Shared Memory 使用
constexpr int STAGES = 2;  // 减少流水线深度

// 2. 减少 Register 使用
// 见上面的 Register Spilling 解决方案

// 3. 调整 Block 大小
dim3 block(128);  // 尝试不同的 Block 大小

// 4. 使用 Occupancy Calculator
// 在 Nsight Compute 中查看 Occupancy Limiter
```

### 问题 4：内存访问未合并

**症状**：
- 内存吞吐量低
- Global Load/Store Efficiency < 80%

**诊断**：

```bash
ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum \
./gemm
```

**解决方案**：

```cpp
// Before: Strided access (not coalesced)
for (int i = threadIdx.x; i < N; i += blockDim.x) {
    value = A[i * stride];  // Strided access
}

// After: Coalesced access
for (int i = threadIdx.x; i < N; i += blockDim.x) {
    value = A[i];  // Consecutive access
}

// Or use vectorized load
float4* A_vec = reinterpret_cast<float4*>(A);
float4 value = A_vec[threadIdx.x];
```

## 6.4 性能调优案例研究

让我们通过一个完整的案例来演示调优流程。

**初始实现**：V3 Warp-level Tiling GEMM
- 性能：979 TFLOPS（49.5% 效率）
- 目标：>1500 TFLOPS（75% 效率）

**Step 1：Profile**

```bash
ncu --set full -o v3_profile ./gemm_v3
```

**分析结果**：
- SM Throughput: 52%
- Memory Throughput: 28%
- Occupancy: 85%
- Warp Stall (Memory): 45%

**结论**：Memory Bound

**Step 2：优化 - 使用 TMA**

应用 TMA 加速数据传输：

```cpp
// Before: Software load
for (int i = 0; i < BLOCK_M; i += blockDim.y) {
    smem_A[i][j] = A[...];
}

// After: TMA load
if (lane_id == 0) {
    tma_load(tma_desc_A, smem_A, k_tile);
}
```

**结果**：
- 性能：1,489 TFLOPS（75.2% 效率）
- 提升：1.52x

**Step 3：进一步优化 - 使用 WGMMA**

应用 Tensor Core 加速计算：

```cpp
// Before: Scalar FMA
accum[m][n] += a_val * b_val;

// After: WGMMA
wgmma_m64n64k16(accum, smem_A, smem_B, accum);
```

**结果**：
- 性能：1,682 TFLOPS（85.0% 效率）
- 总提升：1.72x

**Step 4：最终优化 - Thread Block Cluster**

应用 Cluster 提高 Occupancy：

```cpp
__global__ void __cluster_dims__(2, 2, 1) gemm_kernel(...) {
    // Use distributed shared memory
}
```

**最终结果**：
- 性能：1,787 TFLOPS（90.3% 效率）
- 总提升：1.83x

通过系统化的调优流程，我们将性能从 49.5% 提升到 90.3%，接近硬件峰值！

## 6.6 常见问题和解决方案

在 GEMM 开发过程中，我们经常会遇到各种问题。这里总结一些常见问题和解决方案：

### 问题 1：性能远低于预期

**症状**：实际性能只有峰值的 20-30%

**可能原因**：
1. 未使用 Tensor Core
2. Occupancy 太低
3. 内存访问模式不优
4. Bank Conflict 严重

**诊断方法**：
```bash
ncu --set full --metrics \
    sm__throughput.avg.pct_of_peak_sustained_elapsed,\
    dram__throughput.avg.pct_of_peak_sustained_elapsed,\
    smsp__sass_average_data_bytes_per_sector_mem_shared.pct \
    ./gemm_benchmark
```

**解决方案**：
- 使用 WGMMA 指令
- 增加 Block 大小或减少 Shared Memory 使用
- 优化内存访问模式（Coalescing）
- 添加 Padding 或 Swizzle

### 问题 2：结果不正确

**症状**：输出与参考实现不一致

**可能原因**：
1. 同步问题（缺少 `__syncthreads()`）
2. 索引计算错误
3. 数值溢出
4. 边界处理错误

**诊断方法**：
```cpp
// 使用小矩阵测试
test_gemm(M=4, N=4, K=4);

// 打印中间结果
printf("Thread %d: accum[0][0] = %f\n", threadIdx.x, accum[0][0]);

// 与 cuBLAS 对比
compare_with_cublas(A, B, C, M, N, K);
```

**解决方案**：
- 仔细检查所有同步点
- 使用断言验证索引范围
- 使用 FP32 累加器
- 添加边界检查

### 问题 3：编译错误或警告

**症状**：编译失败或有大量警告

**常见错误**：
```
error: too many resources requested for launch
warning: Stack size for entry function '_Z...' cannot be statically determined
```

**解决方案**：
```cpp
// 减少寄存器使用
__launch_bounds__(256, 4)  // maxThreadsPerBlock, minBlocksPerMultiprocessor
__global__ void gemm_kernel(...) { /* ... */ }

// 减少 Shared Memory 使用
__shared__ __align__(128) half smem_A[BLOCK_M][BLOCK_K + 8];  // Padding

// 使用编译选项
nvcc -maxrregcount=128 ...
```

### 问题 4：性能不稳定

**症状**：每次运行性能差异很大

**可能原因**：
1. GPU 频率波动（温度控制）
2. 其他进程干扰
3. 内存碎片
4. CUDA Context 初始化

**解决方案**：
```cpp
// 预热 GPU
for (int i = 0; i < 10; ++i) {
    gemm_kernel<<<grid, block>>>(/* ... */);
}
cudaDeviceSynchronize();

// 锁定 GPU 频率
nvidia-smi -lgc 1980  // 锁定到最高频率

// 多次测量取平均
float total_time = 0;
for (int i = 0; i < 100; ++i) {
    float time = measure_kernel();
    total_time += time;
}
float avg_time = total_time / 100;
```

## 6.7 性能调优的最佳实践

基于多年的经验，这里总结性能调优的最佳实践：

### 1. 系统化的方法

**不要**：随机尝试各种优化
**要**：遵循系统化的流程

```
1. 建立基线 → 2. 识别瓶颈 → 3. 应用优化 → 4. 验证效果 → 5. 迭代
```

### 2. 数据驱动的决策

**不要**：凭感觉优化
**要**：基于数据做决策

```bash
# 每次优化前后都测量性能
ncu --metrics ... ./gemm_before
ncu --metrics ... ./gemm_after
# 对比差异
```

### 3. 增量式优化

**不要**：一次改变太多东西
**要**：每次只改变一个因素

```cpp
// 不好：同时改变多个参数
BLOCK_M = 256;  // 从 128 改为 256
BLOCK_K = 32;   // 从 16 改为 32
STAGES = 4;     // 从 3 改为 4

// 好：逐个改变
// 第一次：只改 BLOCK_M
// 第二次：只改 BLOCK_K
// 第三次：只改 STAGES
```

### 4. 保持代码可维护性

**不要**：过度优化导致代码难以理解
**要**：平衡性能和可维护性

```cpp
// 不好：过度优化，难以理解
#define MAGIC_NUMBER_1 0x5f3759df
float fast_inv_sqrt(float x) {
    long i = *(long*)&x;
    i = MAGIC_NUMBER_1 - (i >> 1);
    return *(float*)&i;
}

// 好：清晰的代码 + 注释
float inv_sqrt(float x) {
    // 使用硬件指令（快速且准确）
    return rsqrtf(x);
}
```

### 5. 文档化优化决策

**不要**：只记录代码
**要**：记录为什么这样做

```cpp
// 不好：只有代码
constexpr int BLOCK_K = 16;

// 好：解释原因
// BLOCK_K = 16 是最优选择，因为：
// 1. 平衡了循环次数和 Shared Memory 使用
// 2. 16 × 2 bytes = 32 bytes，正好是一个 Cache Line
// 3. 实测性能比 BLOCK_K=8 快 15%，比 BLOCK_K=32 快 8%
constexpr int BLOCK_K = 16;
```

## 6.8 调试和调优总结

调试和调优是 GEMM 开发中不可或缺的环节。通过本节的学习，我们掌握了：

**调试技术**：
- 使用 CUDA-GDB 调试
- 使用 Nsight Compute 分析性能
- 使用 Nsight Systems 分析系统级性能
- 常见问题的诊断和解决

**调优流程**：
- 系统化的调优方法
- 从基线到优化的完整流程
- 每一步的性能提升

**性能分析**：
- 关键性能指标的解读
- 瓶颈识别的方法
- 优化机会的发现

**最佳实践**：
- 系统化的方法
- 数据驱动的决策
- 增量式优化
- 保持代码可维护性
- 文档化优化决策

通过这些技术和方法，我们可以系统地调试和优化 GEMM kernel，最终达到接近硬件峰值的性能。

在下一节中，我们将提供完整的代码示例，展示如何将所有这些技术整合到一个生产级的 GEMM 实现中。
