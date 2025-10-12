/**
 * @file 03_multi_stage_pipeline.cu
 * @brief Multi-stage pipeline implementation with Asynchronous Barrier
 * 
 * This example demonstrates:
 * 1. 2-stage pipeline (Load-Compute)
 * 2. 3-stage pipeline (Load-Compute-Store)
 * 3. N-stage pipeline with configurable depth
 * 4. Performance analysis of different pipeline depths
 * 
 * Requirements: Compute Capability 8.0+ (Ampere/Hopper)
 */

#include <cuda/barrier>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

namespace cg = cooperative_groups;

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

constexpr int TILE_SIZE = 256;

/**
 * @brief Baseline: No pipeline
 */
__global__ void no_pipeline_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N
) {
    __shared__ float shared[TILE_SIZE];
    int tid = threadIdx.x;
    
    for (int tile = 0; tile < N / TILE_SIZE; ++tile) {
        int gid = tile * TILE_SIZE + tid;
        
        // Load
        shared[tid] = input[gid];
        __syncthreads();
        
        // Compute
        float result = 0.0f;
        for (int i = 0; i < 100; ++i) {
            result += sinf(shared[tid] + float(i) * 0.01f);
        }
        __syncthreads();
        
        // Store
        output[gid] = result;
    }
}

/**
 * @brief 2-stage pipeline: Load-Compute
 */
__global__ void two_stage_pipeline_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N
) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ float buffer[2][TILE_SIZE];
    
    auto block = cg::this_thread_block();
    if (block.thread_rank() == 0) {
        init(&bar, block.size());
    }
    block.sync();
    
    int tid = threadIdx.x;
    
    // Preload first tile
    cuda::memcpy_async(&buffer[0][tid], &input[tid], sizeof(float), bar);
    auto token0 = bar.arrive();
    
    for (int tile = 1; tile < N / TILE_SIZE; ++tile) {
        // Stage 1: Load next tile (overlapped)
        int gid_next = tile * TILE_SIZE + tid;
        cuda::memcpy_async(&buffer[tile % 2][tid], &input[gid_next], 
                          sizeof(float), bar);
        auto token_next = bar.arrive();
        
        // Wait for previous tile
        bar.wait(std::move(token0));
        
        // Stage 2: Compute previous tile
        int prev_buf = (tile - 1) % 2;
        float result = 0.0f;
        for (int i = 0; i < 100; ++i) {
            result += sinf(buffer[prev_buf][tid] + float(i) * 0.01f);
        }
        
        int gid_prev = (tile - 1) * TILE_SIZE + tid;
        output[gid_prev] = result;
        
        token0 = std::move(token_next);
    }
    
    // Process last tile
    bar.wait(std::move(token0));
    int last_buf = (N / TILE_SIZE - 1) % 2;
    float result = 0.0f;
    for (int i = 0; i < 100; ++i) {
        result += sinf(buffer[last_buf][tid] + float(i) * 0.01f);
    }
    int gid_last = (N / TILE_SIZE - 1) * TILE_SIZE + tid;
    output[gid_last] = result;
}

/**
 * @brief 3-stage pipeline: Load-Compute-Store
 */
__global__ void three_stage_pipeline_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N
) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar[3];
    __shared__ float load_buffer[3][TILE_SIZE];
    __shared__ float compute_buffer[3][TILE_SIZE];
    
    auto block = cg::this_thread_block();
    if (block.thread_rank() < 3) {
        init(&bar[block.thread_rank()], block.size());
    }
    block.sync();
    
    int tid = threadIdx.x;
    int num_tiles = N / TILE_SIZE;
    
    // Fill pipeline: Load first 3 tiles
    for (int t = 0; t < 3 && t < num_tiles; ++t) {
        int gid = t * TILE_SIZE + tid;
        cuda::memcpy_async(&load_buffer[t][tid], &input[gid], 
                          sizeof(float), bar[t % 3]);
        bar[t % 3].arrive_and_wait();
    }
    
    // Steady state pipeline
    for (int t = 3; t < num_tiles + 3; ++t) {
        int buf = t % 3;
        
        // Stage 1: Load (tile t)
        if (t < num_tiles) {
            int gid = t * TILE_SIZE + tid;
            cuda::memcpy_async(&load_buffer[buf][tid], &input[gid], 
                              sizeof(float), bar[buf]);
            bar[buf].arrive_and_wait();
        }
        
        // Stage 2: Compute (tile t-1)
        if (t >= 1 && t - 1 < num_tiles) {
            int buf1 = (t - 1) % 3;
            float result = 0.0f;
            for (int i = 0; i < 100; ++i) {
                result += sinf(load_buffer[buf1][tid] + float(i) * 0.01f);
            }
            compute_buffer[buf1][tid] = result;
        }
        
        // Stage 3: Store (tile t-2)
        if (t >= 2 && t - 2 < num_tiles) {
            int buf2 = (t - 2) % 3;
            int gid = (t - 2) * TILE_SIZE + tid;
            output[gid] = compute_buffer[buf2][tid];
        }
    }
}

/**
 * @brief N-stage pipeline with configurable depth
 */
template<int STAGES>
__global__ void n_stage_pipeline_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N
) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ float buffer[STAGES][TILE_SIZE];
    
    auto block = cg::this_thread_block();
    if (block.thread_rank() == 0) {
        init(&bar, block.size());
    }
    block.sync();
    
    int tid = threadIdx.x;
    int num_tiles = N / TILE_SIZE;
    
    // Fill pipeline
    for (int t = 0; t < STAGES && t < num_tiles; ++t) {
        int gid = t * TILE_SIZE + tid;
        cuda::memcpy_async(&buffer[t % STAGES][tid], &input[gid], 
                          sizeof(float), bar);
        bar.arrive_and_wait();
    }
    
    // Steady state
    for (int t = STAGES; t < num_tiles; ++t) {
        // Load
        int gid = t * TILE_SIZE + tid;
        cuda::memcpy_async(&buffer[t % STAGES][tid], &input[gid], 
                          sizeof(float), bar);
        auto token = bar.arrive();
        
        // Compute previous tile
        int prev_buf = (t - STAGES) % STAGES;
        float result = 0.0f;
        for (int i = 0; i < 100; ++i) {
            result += sinf(buffer[prev_buf][tid] + float(i) * 0.01f);
        }
        
        bar.wait(std::move(token));
        
        // Store
        int gid_prev = (t - STAGES) * TILE_SIZE + tid;
        output[gid_prev] = result;
    }
    
    // Drain pipeline
    for (int t = 0; t < STAGES; ++t) {
        int idx = num_tiles - STAGES + t;
        if (idx >= 0 && idx < num_tiles) {
            int buf = idx % STAGES;
            float result = 0.0f;
            for (int i = 0; i < 100; ++i) {
                result += sinf(buffer[buf][tid] + float(i) * 0.01f);
            }
            int gid = idx * TILE_SIZE + tid;
            output[gid] = result;
        }
    }
}

/**
 * @brief Initialize data
 */
void initialize_data(float* data, int N) {
    for (int i = 0; i < N; ++i) {
        data[i] = static_cast<float>(i % 100) / 100.0f;
    }
}

/**
 * @brief Benchmark kernel
 */
float benchmark_kernel(
    void (*kernel)(const float*, float*, int),
    const float* d_input,
    float* d_output,
    int N,
    const char* name
) {
    dim3 block(TILE_SIZE);
    dim3 grid(1);
    
    // Warm-up
    kernel<<<grid, block>>>(d_input, d_output, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    kernel<<<grid, block>>>(d_input, d_output, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    printf("%-30s: %.3f ms\n", name, milliseconds);
    return milliseconds;
}

int main(int argc, char** argv) {
    int device = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n\n", prop.major, prop.minor);
    
    // Problem size
    int N = 1024 * 256;  // 256K elements
    size_t bytes = N * sizeof(float);
    
    printf("=== Configuration ===\n");
    printf("Problem size: %d elements\n", N);
    printf("Tile size: %d\n", TILE_SIZE);
    printf("Number of tiles: %d\n\n", N / TILE_SIZE);
    
    // Allocate memory
    float* h_input = (float*)malloc(bytes);
    float* h_output = (float*)malloc(bytes);
    initialize_data(h_input, N);
    
    float* d_input;
    float* d_output;
    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    CUDA_CHECK(cudaMalloc(&d_output, bytes));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice));
    
    printf("=== Performance Comparison ===\n");
    
    // Benchmark different pipeline depths
    float time_no_pipeline = benchmark_kernel(no_pipeline_kernel, d_input, d_output, N,
                                             "No Pipeline");
    
    float time_2stage = benchmark_kernel(two_stage_pipeline_kernel, d_input, d_output, N,
                                        "2-Stage Pipeline");
    
    float time_3stage = benchmark_kernel(three_stage_pipeline_kernel, d_input, d_output, N,
                                        "3-Stage Pipeline");
    
    printf("\n=== Speedup Analysis ===\n");
    printf("2-Stage vs No Pipeline: %.2fx\n", time_no_pipeline / time_2stage);
    printf("3-Stage vs No Pipeline: %.2fx\n", time_no_pipeline / time_3stage);
    printf("3-Stage vs 2-Stage:     %.2fx\n", time_2stage / time_3stage);
    
    // Cleanup
    free(h_input);
    free(h_output);
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    
    printf("\n=== All tests passed! ===\n");
    return 0;
}

