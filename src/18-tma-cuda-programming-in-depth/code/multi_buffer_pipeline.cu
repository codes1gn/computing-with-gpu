/**
 * 多缓冲流水线示例
 * 
 * 本示例展示如何使用 3 缓冲或 4 缓冲流水线来进一步隐藏数据加载延迟。
 * 当加载时间远大于计算时间时，多缓冲可以显著提升性能。
 */

#include <cuda.h>
#include <cuda/barrier>
#include <stdio.h>

// 矩阵维度
constexpr int M = 1024;
constexpr int N = 1024;
constexpr int TILE_SIZE = 16;

// 缓冲数量（可以调整为 2, 3, 4 等）
constexpr int NUM_BUFFERS = 3;

/**
 * 多缓冲流水线 Kernel
 * 
 * @param tensorMap TMA Tensor Map
 * @param output 输出数组
 * @param num_tiles 总共的 tile 数量
 */
__global__ void multiBufferPipelineKernel(
    CUtensorMap* tensorMap,
    float* output,
    int num_tiles
) {
    // 共享内存：NUM_BUFFERS 个缓冲区
    __shared__ alignas(128) float smem[NUM_BUFFERS][TILE_SIZE][TILE_SIZE];
    
    // 异步屏障：每个缓冲区一个屏障
    __shared__ cuda::barrier<cuda::thread_scope_block> barriers[NUM_BUFFERS];
    
    // ========== 初始化所有屏障 ==========
    if (threadIdx.x == 0) {
        for (int i = 0; i < NUM_BUFFERS; ++i) {
            init(&barriers[i], blockDim.x);
        }
    }
    __syncthreads();
    
    // ========== 预加载前 NUM_BUFFERS 批数据 ==========
    // 这是流水线的"启动"阶段
    for (int i = 0; i < NUM_BUFFERS && i < num_tiles; ++i) {
        if (threadIdx.x == 0) {
            barriers[i].arrive_and_expect_tx(1);
            
            // 使用 TMA 加载数据
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                " [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(__cvta_generic_to_shared(smem[i])),
                  "l"(tensorMap),
                  "r"(blockIdx.x),
                  "r"(i),
                  "r"(__cvta_generic_to_shared(&barriers[i]))
                : "memory"
            );
        } else {
            barriers[i].arrive_and_expect_tx(0);
        }
    }
    
    // ========== 主循环：流水线处理 ==========
    for (int i = 0; i < num_tiles; ++i) {
        int curr = i % NUM_BUFFERS;
        int next = (i + NUM_BUFFERS) % NUM_BUFFERS;
        
        // 等待当前批数据就绪
        barriers[curr].wait();
        
        // 预加载下一批数据（如果还有）
        if (i + NUM_BUFFERS < num_tiles) {
            if (threadIdx.x == 0) {
                barriers[next].arrive_and_expect_tx(1);
                
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                    " [%0], [%1, {%2, %3}], [%4];"
                    :
                    : "r"(__cvta_generic_to_shared(smem[next])),
                      "l"(tensorMap),
                      "r"(blockIdx.x),
                      "r"(i + NUM_BUFFERS),
                      "r"(__cvta_generic_to_shared(&barriers[next]))
                    : "memory"
                );
            } else {
                barriers[next].arrive_and_expect_tx(0);
            }
        }
        
        // 处理当前批的数据
        // 每个线程处理一部分数据
        int row = threadIdx.x / TILE_SIZE;
        int col = threadIdx.x % TILE_SIZE;
        
        if (row < TILE_SIZE && col < TILE_SIZE) {
            float value = smem[curr][row][col];
            
            // 简单的处理（例如：乘以 2）
            value *= 2.0f;
            
            // 写入输出
            int output_row = blockIdx.x * TILE_SIZE + row;
            int output_col = i * TILE_SIZE + col;
            int output_idx = output_row * (num_tiles * TILE_SIZE) + output_col;
            
            output[output_idx] = value;
        }
    }
}

/**
 * 主函数
 */
int main() {
    printf("多缓冲流水线示例\n");
    printf("缓冲数量: %d\n", NUM_BUFFERS);
    printf("矩阵大小: %d × %d\n", M, N);
    printf("Tile 大小: %d × %d\n", TILE_SIZE, TILE_SIZE);
    
    // 计算 tile 数量
    int num_tiles_m = (M + TILE_SIZE - 1) / TILE_SIZE;
    int num_tiles_n = (N + TILE_SIZE - 1) / TILE_SIZE;
    
    printf("Tile 数量: %d × %d = %d\n", num_tiles_m, num_tiles_n, num_tiles_m * num_tiles_n);
    
    // 分配设备内存
    float* d_matrix;
    float* d_output;
    size_t matrix_size = M * N * sizeof(float);
    
    cudaMalloc(&d_matrix, matrix_size);
    cudaMalloc(&d_output, matrix_size);
    
    // 初始化数据（省略）
    
    // 创建 Tensor Map
    CUtensorMap tensorMap;
    
    uint64_t globalDim[2] = {(uint64_t)num_tiles_m, (uint64_t)num_tiles_n};
    uint64_t globalStrides[2] = {
        num_tiles_n * TILE_SIZE * TILE_SIZE * sizeof(float),
        TILE_SIZE * TILE_SIZE * sizeof(float)
    };
    uint32_t boxDim[2] = {1, 1};  // 每次传输一个 tile
    uint32_t elementStride[2] = {TILE_SIZE, TILE_SIZE};
    
    cuTensorMapEncodeTiled(
        &tensorMap,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        2,
        d_matrix,
        globalDim,
        globalStrides,
        boxDim,
        elementStride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    
    // 将 Tensor Map 传递给设备
    CUtensorMap* d_tensorMap;
    cudaMalloc(&d_tensorMap, sizeof(CUtensorMap));
    cudaMemcpy(d_tensorMap, &tensorMap, sizeof(CUtensorMap), cudaMemcpyHostToDevice);
    
    // 配置 Grid 和 Block
    dim3 grid(num_tiles_m);
    dim3 block(256);
    
    printf("\nGrid: (%d, %d, %d)\n", grid.x, grid.y, grid.z);
    printf("Block: (%d, %d, %d)\n", block.x, block.y, block.z);
    
    // 启动 kernel
    printf("\n启动 kernel...\n");
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    multiBufferPipelineKernel<<<grid, block>>>(d_tensorMap, d_output, num_tiles_n);
    cudaEventRecord(stop);
    
    // 同步和检查错误
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA 错误: %s\n", cudaGetErrorString(err));
        return 1;
    }
    
    // 计算时间
    float time_ms;
    cudaEventElapsedTime(&time_ms, start, stop);
    
    printf("✓ Kernel 执行成功\n");
    printf("执行时间: %.3f ms\n", time_ms);
    
    // 计算性能
    float data_size_GB = matrix_size / 1e9;
    float bandwidth_GBps = data_size_GB / (time_ms / 1000.0f);
    
    printf("数据量: %.2f GB\n", data_size_GB);
    printf("带宽: %.2f GB/s\n", bandwidth_GBps);
    printf("带宽利用率: %.2f%%\n", bandwidth_GBps / 3350.0f * 100.0f);
    
    // 清理
    cudaFree(d_matrix);
    cudaFree(d_output);
    cudaFree(d_tensorMap);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    printf("\n✓ 程序完成\n");
    
    return 0;
}

/**
 * 编译命令：
 * nvcc -arch=sm_90 -std=c++20 multi_buffer_pipeline.cu -o multi_buffer_pipeline -lcuda
 * 
 * 运行命令：
 * ./multi_buffer_pipeline
 * 
 * 性能调优建议：
 * 1. 调整 NUM_BUFFERS（2, 3, 4）并测量性能
 * 2. 使用 Nsight Compute 分析：
 *    ncu --set full -o profile ./multi_buffer_pipeline
 * 3. 查看关键指标：
 *    - Memory Throughput
 *    - Compute Throughput
 *    - L2 Cache Hit Rate
 * 4. 根据 T_load / T_compute 的比例选择缓冲数量
 * 
 * 预期结果：
 * - 双缓冲：基准性能
 * - 三缓冲：如果 T_load / T_compute > 2，性能提升 10-30%
 * - 四缓冲：如果 T_load / T_compute > 3，性能提升 20-50%
 */

