# 6. 性能分析与优化实战

本节通过实际案例展示如何使用 Nsight Compute 分析内存性能问题，并应用前面章节学到的优化技术。

## 6.1 Nsight Compute 基础

### 安装和基本使用

**启动 Nsight Compute**：

```bash
# 命令行模式
ncu ./my_program

# 分析特定 Kernel
ncu --kernel-name my_kernel ./my_program

# 生成报告文件
ncu -o report ./my_program

# 在 GUI 中打开报告
ncu-ui report.ncu-rep
```

### 关键内存指标

**Global Memory 指标**：

```bash
ncu --metrics \
    dram__bytes_read.sum,\
    dram__bytes_write.sum,\
    dram__throughput.avg.pct_of_peak_sustained_elapsed,\
    smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct \
    ./my_program
```

**指标解释**：

```
dram__bytes_read.sum: 从 DRAM 读取的总字节数
dram__bytes_write.sum: 写入 DRAM 的总字节数
dram__throughput.avg.pct_of_peak_sustained_elapsed: DRAM 带宽利用率
smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct: 内存合并效率
```

**Shared Memory 指标**：

```bash
ncu --metrics \
    l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,\
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum \
    ./my_program
```

**Cache 指标**：

```bash
ncu --metrics \
    l1tex__t_set_accesses_hit_rate,\
    lts__t_sector_hit_rate \
    ./my_program
```

## 6.2 案例 1：优化向量加法

### 初始实现

```cpp
__global__ void vector_add_v1(float* c, const float* a, const float* b, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        c[tid] = a[tid] + b[tid];
    }
}

// 启动配置
int block_size = 256;
int grid_size = (n + block_size - 1) / block_size;
vector_add_v1<<<grid_size, block_size>>>(d_c, d_a, d_b, n);
```

### Nsight Compute 分析

```bash
ncu --set full vector_add_v1

# 关键发现：
# - DRAM Throughput: 45% of peak
# - Memory Coalescing Efficiency: 100% (好)
# - Occupancy: 50% (可以改进)
# - Register Usage: 16 registers/thread
```

### 优化版本 1：提高 Occupancy

```cpp
__global__ void vector_add_v2(float* c, const float* a, const float* b, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Grid-stride loop 提高 Occupancy
    for (int i = tid; i < n; i += stride) {
        c[i] = a[i] + b[i];
    }
}

// 启动配置
int block_size = 256;
int grid_size = 256;  // 固定 Grid 大小
vector_add_v2<<<grid_size, block_size>>>(d_c, d_a, d_b, n);
```

**性能提升**：

```
v1: 45% DRAM Throughput, 50% Occupancy
v2: 65% DRAM Throughput, 100% Occupancy
提升：~45%
```

### 优化版本 2：向量化访问

```cpp
__global__ void vector_add_v3(float4* c, const float4* a, const float4* b, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // 使用 float4 向量化访问
    for (int i = tid; i < n / 4; i += stride) {
        float4 a_val = a[i];
        float4 b_val = b[i];
        
        float4 c_val;
        c_val.x = a_val.x + b_val.x;
        c_val.y = a_val.y + b_val.y;
        c_val.z = a_val.z + b_val.z;
        c_val.w = a_val.w + b_val.w;
        
        c[i] = c_val;
    }
}
```

**性能提升**：

```
v2: 65% DRAM Throughput
v3: 85% DRAM Throughput
提升：~30%
```

## 6.3 案例 2：优化矩阵转置

### 初始实现（朴素版本）

```cpp
__global__ void transpose_naive(float* out, const float* in, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row < height && col < width) {
        out[col * height + row] = in[row * width + col];
    }
}
```

### Nsight Compute 分析

```bash
ncu --metrics \
    smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,\
    smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct \
    transpose_naive

# 关键发现：
# - Load Efficiency: 100% (读取是合并的)
# - Store Efficiency: 12.5% (写入是非合并的！)
# - DRAM Throughput: 25% of peak
```

### 优化版本 1：使用 Shared Memory

```cpp
#define TILE_DIM 32

__global__ void transpose_shared_v1(float* out, const float* in, int width, int height) {
    __shared__ float tile[TILE_DIM][TILE_DIM];
    
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;
    
    // 读取到 Shared Memory（合并访问）
    if (y < height && x < width) {
        tile[threadIdx.y][threadIdx.x] = in[y * width + x];
    }
    __syncthreads();
    
    // 转置后写入（合并访问）
    x = blockIdx.y * TILE_DIM + threadIdx.x;
    y = blockIdx.x * TILE_DIM + threadIdx.y;
    
    if (y < width && x < height) {
        out[y * height + x] = tile[threadIdx.x][threadIdx.y];
    }
}
```

### Nsight Compute 分析（v1）

```bash
ncu --metrics \
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum \
    transpose_shared_v1

# 关键发现：
# - Load Efficiency: 100%
# - Store Efficiency: 100% (改进！)
# - Shared Memory Bank Conflicts (Read): 32-way conflict!
# - DRAM Throughput: 60% of peak
```

### 优化版本 2：解决 Bank Conflict

```cpp
#define TILE_DIM 32
#define PADDING 1

__global__ void transpose_shared_v2(float* out, const float* in, int width, int height) {
    __shared__ float tile[TILE_DIM][TILE_DIM + PADDING];  // 添加 Padding
    
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;
    
    if (y < height && x < width) {
        tile[threadIdx.y][threadIdx.x] = in[y * width + x];
    }
    __syncthreads();
    
    x = blockIdx.y * TILE_DIM + threadIdx.x;
    y = blockIdx.x * TILE_DIM + threadIdx.y;
    
    if (y < width && x < height) {
        out[y * height + x] = tile[threadIdx.x][threadIdx.y];
    }
}
```

### 性能对比

```bash
ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed \
    transpose_naive transpose_shared_v1 transpose_shared_v2

# 结果：
# transpose_naive:      25% DRAM Throughput
# transpose_shared_v1:  60% DRAM Throughput (2.4x)
# transpose_shared_v2:  85% DRAM Throughput (3.4x)
```

## 6.4 案例 3：优化 Reduction

### 初始实现

```cpp
__global__ void reduction_v1(float* output, const float* input, int n) {
    __shared__ float shared[256];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    shared[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();
    
    // 朴素的 Reduction
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}
```

### Nsight Compute 分析

```bash
ncu --set full reduction_v1

# 关键发现：
# - Warp Execution Efficiency: 25% (大量线程空闲)
# - Shared Memory Bank Conflicts: 高
# - Occupancy: 100%
```

### 优化版本 1：改进 Reduction 模式

```cpp
__global__ void reduction_v2(float* output, const float* input, int n) {
    __shared__ float shared[256];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    shared[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();
    
    // 反向 stride，避免 Bank Conflict
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}
```

### 优化版本 2：使用 Warp Shuffle

```cpp
__device__ float warp_reduce_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void reduction_v3(float* output, const float* input, int n) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    float value = (gid < n) ? input[gid] : 0.0f;
    
    // Warp-level reduction（无需 Shared Memory）
    value = warp_reduce_sum(value);
    
    // 每个 Warp 的第一个线程写入 Shared Memory
    __shared__ float warp_sums[8];  // 256 / 32 = 8 Warps
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    
    if (lane_id == 0) {
        warp_sums[warp_id] = value;
    }
    __syncthreads();
    
    // 最后一个 Warp 完成最终 Reduction
    if (tid < 8) {
        value = warp_sums[tid];
        value = warp_reduce_sum(value);
        
        if (tid == 0) {
            output[blockIdx.x] = value;
        }
    }
}
```

### 性能对比

```bash
ncu --metrics \
    smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,\
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    reduction_v1 reduction_v2 reduction_v3

# 结果：
# reduction_v1: 100% 基准, 高 Bank Conflict
# reduction_v2: 150% 性能, 无 Bank Conflict
# reduction_v3: 200% 性能, 无 Shared Memory 访问
```

## 6.5 常见性能问题诊断

### 问题 1：低 DRAM 带宽利用率

**症状**：

```
dram__throughput.avg.pct_of_peak_sustained_elapsed < 50%
```

**可能原因**：

1. **非合并访问**：
```bash
# 检查
ncu --metrics smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct

# 如果 < 50%，说明有 Coalescing 问题
```

2. **低 Occupancy**：
```bash
# 检查
ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active

# 如果 < 50%，增加 Block 数量或减少寄存器使用
```

3. **计算密集型 Kernel**：
```bash
# 检查计算与内存比率
ncu --metrics \
    smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,\
    dram__bytes_read.sum

# 如果计算指令远多于内存访问，这是正常的
```

### 问题 2：高 Shared Memory Bank Conflict

**症状**：

```
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum > 0
```

**解决方案**：

1. **添加 Padding**：
```cpp
__shared__ float data[32][33];  // 而不是 [32][32]
```

2. **改变访问模式**：
```cpp
// 使用反向 stride
for (int stride = N/2; stride > 0; stride >>= 1)
```

3. **使用 Warp Shuffle**：
```cpp
value = __shfl_down_sync(0xffffffff, value, offset);
```

### 问题 3：低 Cache 命中率

**症状**：

```
l1tex__t_set_accesses_hit_rate < 50%
lts__t_sector_hit_rate < 50%
```

**解决方案**：

1. **Tiling**：
```cpp
// 将数据分块加载到 Shared Memory
__shared__ float tile[TILE_SIZE][TILE_SIZE];
```

2. **数据重用**：
```cpp
// 将数据加载到寄存器，多次使用
float value = data[tid];
for (int i = 0; i < N; i++) {
    value = compute(value);
}
```

3. **L2 持久化**：
```cpp
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
```

## 6.6 优化流程总结

### 系统化的优化方法

**步骤 1：建立基准**

```bash
# 测量初始性能
ncu --set full -o baseline ./my_program
```

**步骤 2：识别瓶颈**

```bash
# 查看 SOL (Speed of Light) 分析
ncu-ui baseline.ncu-rep

# 关注：
# - Memory Throughput
# - Compute Throughput
# - Occupancy
```

**步骤 3：应用优化**

```
- 内存瓶颈 → 优化 Coalescing, 使用 Shared Memory
- 计算瓶颈 → 优化算法, 使用更快的指令
- Occupancy 低 → 调整 Block 大小, 减少寄存器使用
```

**步骤 4：验证改进**

```bash
# 测量优化后的性能
ncu --set full -o optimized ./my_program

# 对比
ncu-ui baseline.ncu-rep optimized.ncu-rep
```

**步骤 5：迭代**

```
重复步骤 2-4 直到达到性能目标
```

### 优化检查清单

**内存优化**：
- [ ] Global Memory 访问是否合并？
- [ ] 是否使用 Shared Memory 进行数据重用？
- [ ] 是否有 Shared Memory Bank Conflict？
- [ ] Cache 命中率是否足够高？
- [ ] 是否使用了向量化类型（float4, int4 等）？

**计算优化**：
- [ ] Occupancy 是否足够高（> 50%）？
- [ ] 是否有 Warp Divergence？
- [ ] 是否使用了高效的数学函数（`__fmaf`, `__expf` 等）？
- [ ] 是否避免了不必要的同步？

**配置优化**：
- [ ] Block 大小是否合适（通常 128-512）？
- [ ] Grid 大小是否足够大？
- [ ] 是否使用了 `__launch_bounds__`？

## 本节小结

本节通过实战案例展示了如何使用 Nsight Compute 进行性能分析和优化：

- **向量加法**：提高 Occupancy 和向量化访问
- **矩阵转置**：使用 Shared Memory 和 Padding 避免 Bank Conflict
- **Reduction**：优化访问模式和使用 Warp Shuffle

**关键要点**：
1. 使用 Nsight Compute 识别性能瓶颈
2. 系统化地应用优化技术
3. 验证每次优化的效果
4. 迭代优化直到达到目标

掌握这些分析和优化技术是成为 GPU 性能优化专家的关键。

