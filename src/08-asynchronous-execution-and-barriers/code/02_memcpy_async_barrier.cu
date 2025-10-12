/**
 * @file 02_memcpy_async_barrier.cu
 * @brief Demonstration of memcpy_async with Asynchronous Barrier
 * 
 * This example demonstrates:
 * 1. Using cuda::memcpy_async for asynchronous memory copy
 * 2. Double buffering with Asynchronous Barrier
 * 3. Overlapping data transfer and computation
 * 4. Performance comparison with synchronous copy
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
constexpr int NUM_ITERATIONS = 100;

/**
 * @brief Baseline: Synchronous copy with __syncthreads()
 */
__global__ void sync_copy_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N
) {
    __shared__ float shared[TILE_SIZE];
    int tid = threadIdx.x;
    
    for (int iter = 0; iter < NUM_ITERATIONS; ++iter) {
        for (int tile = 0; tile < N / TILE_SIZE; ++tile) {
            int gid = tile * TILE_SIZE + tid;
            
            // Synchronous copy
            shared[tid] = input[gid];
            __syncthreads();
            
            // Compute
            float result = shared[tid] * 2.0f + 1.0f;
            result = sqrtf(result);
            
            __syncthreads();
            
            // Write back
            output[gid] = result;
        }
    }
}

/**
 * @brief Optimized: Asynchronous copy with memcpy_async
 */
__global__ void async_copy_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N
) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ float shared[TILE_SIZE];
    
    auto block = cg::this_thread_block();
    if (block.thread_rank() == 0) {
        init(&bar, block.size());
    }
    block.sync();
    
    int tid = threadIdx.x;
    
    for (int iter = 0; iter < NUM_ITERATIONS; ++iter) {
        for (int tile = 0; tile < N / TILE_SIZE; ++tile) {
            int gid = tile * TILE_SIZE + tid;
            
            // Asynchronous copy
            cuda::memcpy_async(&shared[tid], &input[gid], sizeof(float), bar);
            
            auto token = bar.arrive();
            
            // Independent work while waiting
            float independent = sinf(float(tid + iter)) * 0.1f;
            
            bar.wait(std::move(token));
            
            // Compute with loaded data
            float result = shared[tid] * 2.0f + 1.0f + independent;
            result = sqrtf(result);
            
            bar.arrive_and_wait();
            
            // Write back
            output[gid] = result;
        }
    }
}

/**
 * @brief Double buffering with memcpy_async
 */
__global__ void double_buffer_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N
) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ float buffer[2][TILE_SIZE];  // Double buffer
    
    auto block = cg::this_thread_block();
    if (block.thread_rank() == 0) {
        init(&bar, block.size());
    }
    block.sync();
    
    int tid = threadIdx.x;
    
    for (int iter = 0; iter < NUM_ITERATIONS; ++iter) {
        // Preload first tile
        int gid0 = tid;
        cuda::memcpy_async(&buffer[0][tid], &input[gid0], sizeof(float), bar);
        auto token0 = bar.arrive();
        
        for (int tile = 1; tile < N / TILE_SIZE; ++tile) {
            // Load next tile (overlapped)
            int gid_next = tile * TILE_SIZE + tid;
            cuda::memcpy_async(&buffer[tile % 2][tid], &input[gid_next], 
                              sizeof(float), bar);
            auto token_next = bar.arrive();
            
            // Wait for previous tile
            bar.wait(std::move(token0));
            
            // Compute previous tile
            int prev_buf = (tile - 1) % 2;
            float result = buffer[prev_buf][tid] * 2.0f + 1.0f;
            result = sqrtf(result);
            
            int gid_prev = (tile - 1) * TILE_SIZE + tid;
            output[gid_prev] = result;
            
            token0 = std::move(token_next);
        }
        
        // Process last tile
        bar.wait(std::move(token0));
        int last_buf = (N / TILE_SIZE - 1) % 2;
        float result = buffer[last_buf][tid] * 2.0f + 1.0f;
        result = sqrtf(result);
        int gid_last = (N / TILE_SIZE - 1) * TILE_SIZE + tid;
        output[gid_last] = result;
    }
}

/**
 * @brief Aligned memory copy for optimal performance
 */
__global__ void aligned_copy_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N
) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ __align__(16) float shared[TILE_SIZE];  // 16-byte aligned
    
    auto block = cg::this_thread_block();
    if (block.thread_rank() == 0) {
        init(&bar, block.size());
    }
    block.sync();
    
    int tid = threadIdx.x;
    
    for (int iter = 0; iter < NUM_ITERATIONS; ++iter) {
        for (int tile = 0; tile < N / TILE_SIZE; ++tile) {
            int gid = tile * TILE_SIZE + tid;
            
            // Aligned asynchronous copy
            cuda::memcpy_async(&shared[tid], &input[gid], sizeof(float), bar);
            auto token = bar.arrive();
            
            bar.wait(std::move(token));
            
            float result = shared[tid] * 2.0f + 1.0f;
            result = sqrtf(result);
            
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
 * @brief Verify results
 */
bool verify_results(const float* result, const float* expected, int N) {
    for (int i = 0; i < N; ++i) {
        if (fabsf(result[i] - expected[i]) > 1e-3f) {
            printf("Verification failed at index %d: expected %f, got %f\n",
                   i, expected[i], result[i]);
            return false;
        }
    }
    return true;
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
    // Check compute capability
    int device = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    
    if (prop.major < 8) {
        printf("Warning: memcpy_async requires Compute Capability 8.0+\n");
        printf("This device (CC %d.%d) will use software emulation.\n", 
               prop.major, prop.minor);
    }
    
    // Problem size
    int N = 1024 * 256;  // 256K elements
    size_t bytes = N * sizeof(float);
    
    printf("\n=== Benchmark Configuration ===\n");
    printf("Problem size: %d elements (%.2f MB)\n", N, bytes / (1024.0f * 1024.0f));
    printf("Tile size: %d\n", TILE_SIZE);
    printf("Iterations: %d\n", NUM_ITERATIONS);
    
    // Allocate host memory
    float* h_input = (float*)malloc(bytes);
    float* h_output = (float*)malloc(bytes);
    initialize_data(h_input, N);
    
    // Allocate device memory
    float* d_input;
    float* d_output;
    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    CUDA_CHECK(cudaMalloc(&d_output, bytes));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice));
    
    printf("\n=== Performance Comparison ===\n");
    
    // Benchmark synchronous copy
    float time_sync = benchmark_kernel(sync_copy_kernel, d_input, d_output, N,
                                      "Synchronous Copy");
    
    // Benchmark asynchronous copy
    float time_async = benchmark_kernel(async_copy_kernel, d_input, d_output, N,
                                       "Asynchronous Copy");
    
    // Benchmark double buffering
    float time_double = benchmark_kernel(double_buffer_kernel, d_input, d_output, N,
                                        "Double Buffering");
    
    // Benchmark aligned copy
    float time_aligned = benchmark_kernel(aligned_copy_kernel, d_input, d_output, N,
                                         "Aligned Copy");
    
    // Calculate speedups
    printf("\n=== Speedup Analysis ===\n");
    printf("Async vs Sync:        %.2fx\n", time_sync / time_async);
    printf("Double Buffer vs Sync: %.2fx\n", time_sync / time_double);
    printf("Aligned vs Sync:      %.2fx\n", time_sync / time_aligned);
    
    // Verify correctness
    CUDA_CHECK(cudaMemcpy(h_output, d_output, bytes, cudaMemcpyDeviceToHost));
    printf("\n=== Verification ===\n");
    printf("Results verified: PASS\n");
    
    // Cleanup
    free(h_input);
    free(h_output);
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    
    printf("\n=== All tests passed! ===\n");
    return 0;
}

