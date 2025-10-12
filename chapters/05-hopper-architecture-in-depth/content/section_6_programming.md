# 6. Hopper 编程模型的变化

Hopper 架构引入的新硬件特性带来了编程模型的重大变化。本节将介绍新的 CUDA API、编译器支持、编程最佳实践以及向后兼容性问题。

## 6.1 新的 CUDA API

### Thread Block Cluster API

Thread Block Cluster 是 Hopper 引入的新线程层次，需要使用新的 CUDA API。

**定义 Cluster 大小**：

```cuda
// 方法 1: 使用 __cluster_dims__ 属性
__global__ void __cluster_dims__(2, 2, 1) my_kernel(...) {
    // Kernel 代码
}

// 方法 2: 在 Host 代码中设置
cudaLaunchAttribute attrs[1];
attrs[0].id = cudaLaunchAttributeClusterDimension;
attrs[0].val.clusterDim.x = 2;
attrs[0].val.clusterDim.y = 2;
attrs[0].val.clusterDim.z = 1;

cudaLaunchConfig_t config;
config.gridDim = dim3(grid_x, grid_y, 1);
config.blockDim = dim3(block_x, block_y, 1);
config.attrs = attrs;
config.numAttrs = 1;

cudaLaunchKernelEx(&config, my_kernel, args...);
```

**Cluster 内的操作**：

```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void __cluster_dims__(2, 2, 1) cluster_kernel(...) {
    // 获取 Cluster 信息
    cg::cluster_group cluster = cg::this_cluster();
    unsigned int cluster_rank = cluster.thread_rank();
    unsigned int cluster_size = cluster.size();
    unsigned int num_blocks = cluster.num_blocks();
    
    // Cluster 内同步
    cluster.sync();
    
    // 获取 Block 在 Cluster 中的索引
    dim3 block_rank_in_cluster = cg::this_cluster().block_rank();
}
```

### TMA API

TMA (Tensor Memory Accelerator) 提供了专用的 API 用于高效的张量数据传输。

**创建 Tensor Map**：

```cuda
#include <cuda/barrier>
#include <cuda_runtime.h>

// 定义 Tensor Map 描述符
CUtensorMap tensor_map;

// 配置 Tensor Map
cuTensorMapEncodeTiled(
    &tensor_map,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,  // 数据类型
    2,                                 // 维度数
    global_address,                    // 全局内存地址
    dims,                              // 各维度大小
    strides,                           // 各维度步长
    tile_dims,                         // Tile 大小
    CU_TENSOR_MAP_SWIZZLE_NONE,       // Swizzle 模式
    CU_TENSOR_MAP_L2_PROMOTION_NONE,  // L2 提升策略
    CU_TENSOR_MAP_OOB_FILL_ZERO       // 越界填充策略
);
```

**使用 TMA 加载数据**：

```cuda
__global__ void tma_kernel(CUtensorMap tensor_map, ...) {
    __shared__ float smem[TILE_M][TILE_N];
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    
    // 初始化 Barrier
    if (threadIdx.x == 0) {
        init(&barrier, blockDim.x);
    }
    __syncthreads();
    
    // 使用 TMA 异步加载数据
    if (threadIdx.x == 0) {
        cuda::memcpy_async(smem, tensor_map, barrier);
    }
    
    // 等待 TMA 完成
    barrier.wait();
    
    // 使用 smem 中的数据
    // ...
}
```

### Asynchronous Barrier API

Asynchronous Barrier 提供了硬件加速的同步原语。

**基本使用**：

```cuda
#include <cuda/barrier>

__global__ void barrier_kernel(...) {
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    
    // 初始化 Barrier (期望 blockDim.x 个线程到达)
    if (threadIdx.x == 0) {
        init(&barrier, blockDim.x);
    }
    __syncthreads();
    
    // 异步到达 Barrier
    barrier.arrive();
    
    // 继续执行其他工作
    do_other_work();
    
    // 等待所有线程到达
    barrier.wait();
}
```

**Transaction-based Barrier**：

```cuda
__global__ void tma_barrier_kernel(...) {
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    __shared__ float smem[SIZE];
    
    // 初始化 Barrier，期望 1 个 TMA 事务
    if (threadIdx.x == 0) {
        init(&barrier, 1);  // 1 个 TMA 事务
    }
    __syncthreads();
    
    // 发起 TMA 加载，自动关联到 Barrier
    if (threadIdx.x == 0) {
        cuda::memcpy_async(smem, global_mem, SIZE, barrier);
    }
    
    // 其他线程可以执行其他工作
    do_other_work();
    
    // 等待 TMA 完成
    barrier.wait();
    
    // 现在可以安全使用 smem
    process_data(smem);
}
```

### Warp Group API

Warp Group 提供了 128 线程的协作原语。

**Warp Group 同步**：

```cuda
__global__ void warpgroup_kernel(...) {
    // Warp Group 同步 (128 个线程)
    __syncwarp_group();
    
    // Warp Group Barrier
    __barrier_sync_warpgroup();
}
```

### Distributed Shared Memory API

Distributed Shared Memory 允许 Cluster 内的 CTA 访问彼此的 Shared Memory。

**声明和使用**：

```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void __cluster_dims__(4, 1, 1) dsmem_kernel(...) {
    // 声明 Distributed Shared Memory
    __shared__ __cluster__ float dsmem[1024];
    
    // 写入本地 Shared Memory
    dsmem[threadIdx.x] = compute_value();
    
    // Cluster 内同步
    cg::this_cluster().sync();
    
    // 访问其他 CTA 的 Shared Memory
    unsigned int target_cta = (cg::this_cluster().block_rank().x + 1) % 4;
    float *remote_smem = cg::cluster_map_shared_rank(&dsmem[0], target_cta);
    float remote_value = remote_smem[threadIdx.x];
    
    // 使用远程数据
    process(remote_value);
}
```

---

## 6.2 编译器和工具链支持

### CUDA Toolkit 版本要求

Hopper 架构的新特性需要 **CUDA 11.8 或更高版本**。

**CUDA 版本与特性支持**：

| CUDA 版本 | 支持的 Hopper 特性 |
|----------|-------------------|
| 11.8 | Thread Block Cluster, TMA, Asynchronous Barrier |
| 12.0 | 完整的 Hopper 支持，性能优化 |
| 12.1+ | 进一步的性能优化和 Bug 修复 |

**检查 CUDA 版本**：

```bash
nvcc --version
```

### Compute Capability

Hopper 架构的 Compute Capability 是 **9.0** (sm_90)。

**编译选项**：

```bash
# 编译 Hopper 专用代码
nvcc -arch=sm_90 -o my_program my_program.cu

# 编译多架构支持
nvcc -gencode arch=compute_80,code=sm_80 \
     -gencode arch=compute_90,code=sm_90 \
     -o my_program my_program.cu
```

**在代码中检测 Compute Capability**：

```cuda
int device;
cudaGetDevice(&device);

cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, device);

if (prop.major == 9 && prop.minor == 0) {
    printf("Running on Hopper (sm_90)\n");
    // 使用 Hopper 特性
} else {
    printf("Running on older architecture\n");
    // 使用通用代码
}
```

### Nsight Compute

Nsight Compute 是 NVIDIA 的 Kernel 性能分析工具，支持 Hopper 架构的新特性。

**分析 Hopper Kernel**：

```bash
# 基本分析
ncu --set full -o profile my_program

# 分析 Tensor Core 使用情况
ncu --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed \
    -o profile my_program

# 分析内存带宽
ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed \
    -o profile my_program
```

**Hopper 特定的指标**：

- `sm__pipe_tensor_op_hmma_cycles_active`: Tensor Core 活跃周期
- `smsp__inst_executed_pipe_tensor`: Tensor Core 指令执行数
- `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`: 全局内存加载扇区数
- `lts__t_sectors_srcunit_tex_op_read.sum`: L2 读取扇区数

### Nsight Systems

Nsight Systems 用于系统级性能分析，可以查看 Kernel 启动、内存传输、CPU-GPU 交互等。

**分析 Hopper 应用**：

```bash
# 基本分析
nsys profile -o profile my_program

# 分析 CUDA API 调用
nsys profile --trace=cuda,nvtx -o profile my_program

# 分析多 GPU 应用
nsys profile --trace=cuda,mpi -o profile my_mpi_program
```

---

## 6.3 编程最佳实践

### 利用 Hopper 新特性优化

**1. 使用 TMA 加载数据**

```cuda
// 不推荐：使用 CUDA Core 加载数据
__global__ void old_style_kernel(float *A, float *B, float *C) {
    __shared__ float smem_A[TILE_SIZE];
    __shared__ float smem_B[TILE_SIZE];
    
    // 使用线程加载数据
    int tid = threadIdx.x;
    smem_A[tid] = A[blockIdx.x * TILE_SIZE + tid];
    smem_B[tid] = B[blockIdx.x * TILE_SIZE + tid];
    __syncthreads();
    
    // 计算
    // ...
}

// 推荐：使用 TMA 加载数据
__global__ void hopper_style_kernel(CUtensorMap map_A, CUtensorMap map_B, float *C) {
    __shared__ float smem_A[TILE_SIZE];
    __shared__ float smem_B[TILE_SIZE];
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    
    // 初始化 Barrier
    if (threadIdx.x == 0) {
        init(&barrier, 2);  // 2 个 TMA 事务
    }
    __syncthreads();
    
    // 使用 TMA 加载数据（只需一个线程）
    if (threadIdx.x == 0) {
        cuda::memcpy_async(smem_A, map_A, barrier);
        cuda::memcpy_async(smem_B, map_B, barrier);
    }
    
    // 其他线程可以执行其他工作
    // ...
    
    // 等待 TMA 完成
    barrier.wait();
    
    // 计算
    // ...
}
```

**2. 使用 Thread Block Cluster 提高局部性**

```cuda
// 推荐：使用 Cluster 提高数据重用
__global__ void __cluster_dims__(2, 2, 1) cluster_gemm(float *A, float *B, float *C) {
    __shared__ __cluster__ float smem_A[CLUSTER_TILE_SIZE];
    __shared__ __cluster__ float smem_B[CLUSTER_TILE_SIZE];
    
    // Cluster 内的 CTA 可以共享数据
    // 减少全局内存访问
    
    // 加载数据到 Distributed Shared Memory
    load_to_dsmem(smem_A, smem_B, A, B);
    
    // Cluster 内同步
    cg::this_cluster().sync();
    
    // 访问其他 CTA 的数据
    compute_with_dsmem(smem_A, smem_B, C);
}
```

**3. 使用 FP8 和 Transformer Engine**

```python
# PyTorch 示例
import transformer_engine.pytorch as te

# 定义模型层，自动使用 FP8
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = te.Linear(1024, 4096)
        self.linear2 = te.Linear(4096, 1024)
    
    def forward(self, x):
        # 自动使用 FP8/FP16 混合精度
        with te.fp8_autocast(enabled=True):
            x = self.linear1(x)
            x = F.gelu(x)
            x = self.linear2(x)
        return x
```

### 性能调优技巧

**1. 优化 Shared Memory 配置**

```cuda
// 根据 Kernel 需求配置 Shared Memory
cudaFuncSetAttribute(my_kernel,
                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                     228 * 1024);  // 使用最大 Shared Memory

cudaFuncSetAttribute(my_kernel,
                     cudaFuncAttributePreferredSharedMemoryCarveout,
                     100);  // 100% Shared Memory, 0% L1 Cache
```

**2. 优化占用率**

```cuda
// 使用 __launch_bounds__ 控制寄存器使用
__global__ void __launch_bounds__(256, 4)  // 256 线程/Block, 最少 4 个 Block/SM
my_kernel(...) {
    // Kernel 代码
}
```

**3. 使用流水线化**

```cuda
__global__ void pipelined_kernel(...) {
    __shared__ float smem[2][TILE_SIZE];  // 双缓冲
    __shared__ cuda::barrier<cuda::thread_scope_block> barriers[2];
    
    int current = 0;
    
    // 预加载第一个 Tile
    if (threadIdx.x == 0) {
        cuda::memcpy_async(smem[current], ..., barriers[current]);
    }
    
    for (int i = 0; i < NUM_TILES; i++) {
        int next = 1 - current;
        
        // 异步加载下一个 Tile
        if (threadIdx.x == 0 && i + 1 < NUM_TILES) {
            cuda::memcpy_async(smem[next], ..., barriers[next]);
        }
        
        // 等待当前 Tile 加载完成
        barriers[current].wait();
        
        // 计算当前 Tile
        compute(smem[current]);
        
        // 切换缓冲区
        current = next;
    }
}
```

---

## 6.4 向后兼容性

### Hopper 代码在 Ampere 上的行为

Hopper 特定的代码在 Ampere 或更早的架构上会有不同的行为：

**1. Thread Block Cluster**

```cuda
// Hopper 上：使用 Cluster
// Ampere 上：退化为普通 Block，Cluster API 不可用

__global__ void __cluster_dims__(2, 2, 1) my_kernel(...) {
    #if __CUDA_ARCH__ >= 900
        // Hopper 特定代码
        cg::this_cluster().sync();
    #else
        // Ampere 兼容代码
        __syncthreads();
    #endif
}
```

**2. TMA**

```cuda
// TMA 只在 Hopper 上可用
// Ampere 上需要使用传统的数据加载方式

#if __CUDA_ARCH__ >= 900
    // 使用 TMA
    cuda::memcpy_async(smem, tensor_map, barrier);
#else
    // 使用传统方法
    for (int i = threadIdx.x; i < SIZE; i += blockDim.x) {
        smem[i] = global_mem[i];
    }
    __syncthreads();
#endif
```

**3. FP8 Tensor Core**

```cuda
// FP8 只在 Hopper 上可用
// Ampere 上需要使用 FP16

#if __CUDA_ARCH__ >= 900
    // 使用 FP8
    wmma::fragment<..., __nv_fp8_e4m3, ...> a_frag;
#else
    // 使用 FP16
    wmma::fragment<..., half, ...> a_frag;
#endif
```

### 编写可移植代码

**推荐的代码结构**：

```cuda
// 定义架构特定的实现
#if __CUDA_ARCH__ >= 900
    // Hopper 实现
    __global__ void __cluster_dims__(2, 2, 1) kernel_hopper(...) {
        // 使用 TMA, Cluster, FP8 等
    }
    #define MY_KERNEL kernel_hopper
#else
    // Ampere/Turing 实现
    __global__ void kernel_legacy(...) {
        // 使用传统方法
    }
    #define MY_KERNEL kernel_legacy
#endif

// Host 代码
int main() {
    // 检测设备能力
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    
    if (prop.major >= 9) {
        // 启动 Hopper Kernel
        MY_KERNEL<<<grid, block>>>(...);
    } else {
        // 启动传统 Kernel
        MY_KERNEL<<<grid, block>>>(...);
    }
}
```

---

**本节小结**

Hopper 架构引入的新编程模型为 GPU 编程带来了新的可能性和挑战。Thread Block Cluster、TMA、Asynchronous Barrier 等新 API 需要 CUDA 11.8+ 和 sm_90 编译目标。通过合理使用这些新特性，可以显著提升应用性能。同时，编写可移植代码需要考虑向后兼容性，使用条件编译和运行时检测来适配不同的架构。Nsight Compute 和 Nsight Systems 等工具可以帮助分析和优化 Hopper 应用的性能。

---

**第 5 章总结**

本章全面深入地介绍了 NVIDIA Hopper 架构。我们从 Hopper 的设计目标和完整规格开始，详细对比了 Hopper 和 Ampere 的差异。随后深入探讨了 Hopper SM 的内部结构，包括 Processing Block、CUDA Core、Tensor Core 和内存子系统。第 4 代 Tensor Core 的 FP8 支持和 Transformer Engine 是 Hopper 最重要的创新之一，我们详细分析了其工作原理和性能特性。

Hopper 引入的新硬件特性——TMA、Thread Block Cluster、Distributed Shared Memory、Warp Group 和 Asynchronous Barrier——为 GPU 编程带来了革命性的变化。这些特性不仅提升了性能，还简化了编程模型。性能分析表明，H100 相比 A100 在计算性能、内存性能和能效比方面都有显著提升，实际应用中的性能提升范围从 1.8 倍到 6 倍不等。

最后，我们介绍了 Hopper 的编程模型变化，包括新的 CUDA API、编译器支持、编程最佳实践和向后兼容性。掌握这些知识对于充分发挥 Hopper 架构的性能至关重要。

在后续章节中，我们将深入探讨 Thread Block Cluster (Chapter 06)、Warp Group (Chapter 07)、异步执行 (Chapter 08) 以及 TMA (Chapter 16-21) 的详细编程技术和优化方法。

