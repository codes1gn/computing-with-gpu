/**
 * 5D 张量传输示例
 * 
 * 本示例展示如何使用 TMA 处理 5D 张量（视频数据）。
 * 形状：[Batch, Channel, Time, Height, Width]
 * 
 * 这是 TMA 支持的最高维度，常用于视频处理和 3D 卷积。
 */

#include <cuda.h>
#include <cuda/barrier>
#include <stdio.h>

// 5D 张量维度
constexpr int B = 4;     // Batch size
constexpr int C = 3;     // Channels (RGB)
constexpr int T = 8;     // Time (frames)
constexpr int H = 64;    // Height
constexpr int W = 64;    // Width

// 盒子维度（每次传输的块大小）
constexpr int BOX_B = 1;
constexpr int BOX_C = 1;
constexpr int BOX_T = 2;
constexpr int BOX_H = 16;
constexpr int BOX_W = 16;

/**
 * 5D 张量处理 Kernel
 * 
 * @param tensorMap TMA Tensor Map
 * @param output 输出数组
 */
__global__ void process5DTensor(
    CUtensorMap* tensorMap,
    float* output
) {
    // 共享内存：存储一个盒子的数据
    __shared__ alignas(128) float smem[BOX_B][BOX_C][BOX_T][BOX_H][BOX_W];
    
    // 异步屏障
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    
    // 初始化屏障
    if (threadIdx.x == 0) {
        init(&barrier, blockDim.x);
    }
    __syncthreads();
    
    // ========== 计算当前块处理的 5D 坐标 ==========
    // Grid 维度：[B, C * T, H * W]（合并维度以适应 3D Grid）
    int b = blockIdx.x;
    int ct = blockIdx.y;
    int hw = blockIdx.z;
    
    // 分解合并的维度
    int num_tiles_t = (T + BOX_T - 1) / BOX_T;
    int num_tiles_h = (H + BOX_H - 1) / BOX_H;
    int num_tiles_w = (W + BOX_W - 1) / BOX_W;
    
    int c = ct / num_tiles_t;
    int t = ct % num_tiles_t;
    int h = hw / num_tiles_w;
    int w = hw % num_tiles_w;
    
    // ========== 发起 TMA 加载 ==========
    if (threadIdx.x == 0) {
        barrier.arrive_and_expect_tx(1);
        
        // 5D TMA 加载
        asm volatile(
            "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
            " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
            :
            : "r"(__cvta_generic_to_shared(smem)),
              "l"(tensorMap),
              "r"(b), "r"(c), "r"(t), "r"(h), "r"(w),
              "r"(__cvta_generic_to_shared(&barrier))
            : "memory"
        );
    } else {
        barrier.arrive_and_expect_tx(0);
    }
    
    // 等待数据就绪
    barrier.wait();
    
    // ========== 处理数据 ==========
    // 每个线程处理一部分数据
    int total_elements = BOX_B * BOX_C * BOX_T * BOX_H * BOX_W;
    int elements_per_thread = (total_elements + blockDim.x - 1) / blockDim.x;
    
    for (int i = 0; i < elements_per_thread; ++i) {
        int idx = threadIdx.x * elements_per_thread + i;
        if (idx < total_elements) {
            // 将线性索引转换为 5D 索引
            int wb = idx % BOX_W;
            int hb = (idx / BOX_W) % BOX_H;
            int tb = (idx / (BOX_W * BOX_H)) % BOX_T;
            int cb = (idx / (BOX_W * BOX_H * BOX_T)) % BOX_C;
            int bb = idx / (BOX_W * BOX_H * BOX_T * BOX_C);
            
            // 读取数据
            float value = smem[bb][cb][tb][hb][wb];
            
            // 处理数据（例如：归一化到 [0, 1]）
            value = value / 255.0f;
            
            // 计算全局输出位置
            int global_b = b * BOX_B + bb;
            int global_c = c * BOX_C + cb;
            int global_t = t * BOX_T + tb;
            int global_h = h * BOX_H + hb;
            int global_w = w * BOX_W + wb;
            
            // 检查边界
            if (global_b < B && global_c < C && global_t < T && 
                global_h < H && global_w < W) {
                // 计算线性输出索引（BCTHW 布局）
                int output_idx = global_b * (C * T * H * W) +
                               global_c * (T * H * W) +
                               global_t * (H * W) +
                               global_h * W +
                               global_w;
                
                // 写入输出
                output[output_idx] = value;
            }
        }
    }
}

/**
 * 主函数
 */
int main() {
    printf("5D 张量传输示例\n");
    printf("张量形状: [%d, %d, %d, %d, %d]\n", B, C, T, H, W);
    printf("盒子大小: [%d, %d, %d, %d, %d]\n", BOX_B, BOX_C, BOX_T, BOX_H, BOX_W);
    
    // 计算总大小
    size_t total_elements = (size_t)B * C * T * H * W;
    size_t total_bytes = total_elements * sizeof(float);
    
    printf("总元素数: %zu\n", total_elements);
    printf("总大小: %.2f MB\n", total_bytes / 1e6);
    
    // 分配设备内存
    float* d_video;
    float* d_output;
    
    cudaMalloc(&d_video, total_bytes);
    cudaMalloc(&d_output, total_bytes);
    
    // 初始化数据（省略，实际应用中应该初始化）
    
    // 创建 5D Tensor Map
    CUtensorMap tensorMap;
    
    uint64_t globalDim[5] = {B, C, T, H, W};
    uint64_t globalStrides[5] = {
        C * T * H * W * sizeof(float),  // B 步长
        T * H * W * sizeof(float),      // C 步长
        H * W * sizeof(float),          // T 步长
        W * sizeof(float),              // H 步长
        sizeof(float)                   // W 步长
    };
    uint32_t boxDim[5] = {BOX_B, BOX_C, BOX_T, BOX_H, BOX_W};
    uint32_t elementStride[5] = {1, 1, 1, 1, 1};
    
    printf("\n创建 Tensor Map...\n");
    
    CUresult result = cuTensorMapEncodeTiled(
        &tensorMap,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        5,  // 5D
        d_video,
        globalDim,
        globalStrides,
        boxDim,
        elementStride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    
    if (result != CUDA_SUCCESS) {
        printf("创建 Tensor Map 失败\n");
        return 1;
    }
    
    printf("✓ Tensor Map 创建成功\n");
    
    // 将 Tensor Map 传递给设备
    CUtensorMap* d_tensorMap;
    cudaMalloc(&d_tensorMap, sizeof(CUtensorMap));
    cudaMemcpy(d_tensorMap, &tensorMap, sizeof(CUtensorMap), cudaMemcpyHostToDevice);
    
    // 配置 Grid 和 Block
    // Grid 维度需要映射 5D 坐标到 3D Grid
    int num_tiles_b = (B + BOX_B - 1) / BOX_B;
    int num_tiles_c = (C + BOX_C - 1) / BOX_C;
    int num_tiles_t = (T + BOX_T - 1) / BOX_T;
    int num_tiles_h = (H + BOX_H - 1) / BOX_H;
    int num_tiles_w = (W + BOX_W - 1) / BOX_W;
    
    dim3 grid(
        num_tiles_b,                    // B 维度
        num_tiles_c * num_tiles_t,      // C 和 T 合并
        num_tiles_h * num_tiles_w       // H 和 W 合并
    );
    dim3 block(256);
    
    printf("\nGrid: (%d, %d, %d)\n", grid.x, grid.y, grid.z);
    printf("Block: (%d, %d, %d)\n", block.x, block.y, block.z);
    printf("总 tiles: %d\n", grid.x * grid.y * grid.z);
    
    // 启动 kernel
    printf("\n启动 kernel...\n");
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    process5DTensor<<<grid, block>>>(d_tensorMap, d_output);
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
    float data_size_GB = total_bytes / 1e9;
    float bandwidth_GBps = data_size_GB / (time_ms / 1000.0f);
    
    printf("\n性能统计:\n");
    printf("数据量: %.2f GB\n", data_size_GB);
    printf("带宽: %.2f GB/s\n", bandwidth_GBps);
    printf("带宽利用率: %.2f%%\n", bandwidth_GBps / 3350.0f * 100.0f);
    
    // 清理
    cudaFree(d_video);
    cudaFree(d_output);
    cudaFree(d_tensorMap);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    printf("\n✓ 程序完成\n");
    
    return 0;
}

/**
 * 编译命令：
 * nvcc -arch=sm_90 -std=c++20 5d_tensor_example.cu -o 5d_tensor_example -lcuda
 * 
 * 运行命令：
 * ./5d_tensor_example
 * 
 * 关键要点：
 * 1. 5D 张量需要将坐标映射到 3D Grid
 * 2. 通常合并相邻的维度（如 C*T 或 H*W）
 * 3. 在 kernel 中分解合并的维度
 * 4. 注意边界检查（最后的 tiles 可能不完整）
 * 5. 步长计算必须正确（行主序）
 * 
 * 应用场景：
 * - 视频处理（Batch, Channel, Time, Height, Width）
 * - 3D 医学图像（Batch, Channel, Depth, Height, Width）
 * - 3D 卷积神经网络
 * - 时空数据分析
 */

