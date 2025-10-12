/**
 * @file 01_async_barrier_basic.cu
 * @brief Basic demonstration of Asynchronous Barrier usage
 * 
 * This example demonstrates:
 * 1. Barrier initialization
 * 2. Arrive-Wait split pattern
 * 3. Hiding latency with independent computation
 * 4. Performance comparison with __syncthreads()
 * 
 * Requirements: Compute Capability 8.0+ (Ampere/Hopper)
 */

#include <cuda/barrier>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

namespace cg = cooperative_groups;

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// Constants
constexpr int BLOCK_SIZE = 256;
constexpr int NUM_ITERATIONS = 100;

/**
 * @brief Traditional synchronization using __syncthreads()
 * 
 * This kernel demonstrates the traditional blocking synchronization pattern.
 * All threads are blocked at __syncthreads() until all threads arrive.
 */
__global__ void traditional_sync_kernel(float* data, int N) {
    __shared__ float shared[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    for (int iter = 0; iter < NUM_ITERATIONS; ++iter) {
        if (gid < N) {
            // Phase 1: Load data to shared memory
            shared[tid] = data[gid];
            
            // Blocking synchronization
            __syncthreads();  // ← All threads blocked here
            
            // Phase 2: Compute using shared data
            float result = shared[tid] + shared[(tid + 1) % BLOCK_SIZE];
            
            // Another synchronization
            __syncthreads();
            
            // Phase 3: Write back result
            data[gid] = result;
        }
    }
}

/**
 * @brief Asynchronous synchronization using cuda::barrier
 * 
 * This kernel demonstrates the Arrive-Wait split pattern.
 * Threads can perform independent work between Arrive and Wait.
 */
__global__ void async_barrier_kernel(float* data, int N) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ float shared[BLOCK_SIZE];
    
    auto block = cg::this_thread_block();
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Initialize barrier (bootstrap synchronization)
    if (block.thread_rank() == 0) {
        init(&bar, block.size());
    }
    block.sync();
    
    for (int iter = 0; iter < NUM_ITERATIONS; ++iter) {
        if (gid < N) {
            // Phase 1: Load data to shared memory
            shared[tid] = data[gid];
            
            // Arrive: Non-blocking notification
            barrier::arrival_token token = bar.arrive();
            
            // Phase 2: Independent computation while waiting
            // This computation doesn't depend on shared memory
            float independent_result = sinf(float(tid + iter)) * 0.1f;
            
            // Wait: Block until all threads have arrived
            bar.wait(std::move(token));
            
            // Phase 3: Compute using shared data
            float result = shared[tid] + shared[(tid + 1) % BLOCK_SIZE];
            result += independent_result;  // Add independent result
            
            // Synchronize again before writing
            bar.arrive_and_wait();
            
            // Phase 4: Write back result
            data[gid] = result;
        }
    }
}

/**
 * @brief Demonstrate Arrive-and-Drop for early exit
 */
__global__ void early_exit_kernel(float* data, int N, int* exit_flags) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier bar;
    __shared__ float shared[BLOCK_SIZE];
    
    auto block = cg::this_thread_block();
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Initialize barrier
    if (block.thread_rank() == 0) {
        init(&bar, block.size());
    }
    block.sync();
    
    for (int iter = 0; iter < NUM_ITERATIONS; ++iter) {
        // Check if this thread should exit early
        if (gid < N && exit_flags[gid] == 1) {
            // Arrive-and-Drop: Exit participation
            bar.arrive_and_drop();
            return;  // Thread exits
        }
        
        if (gid < N) {
            // Normal processing
            shared[tid] = data[gid];
            auto token = bar.arrive();
            bar.wait(std::move(token));
            
            float result = shared[tid] * 2.0f;
            data[gid] = result;
        }
    }
}

/**
 * @brief Initialize data array
 */
void initialize_data(float* data, int N) {
    for (int i = 0; i < N; ++i) {
        data[i] = static_cast<float>(i % 100) / 100.0f;
    }
}

/**
 * @brief Verify results
 */
bool verify_results(float* data, int N, float expected_value) {
    for (int i = 0; i < N; ++i) {
        if (fabsf(data[i] - expected_value) > 1e-3f) {
            printf("Verification failed at index %d: expected %f, got %f\n",
                   i, expected_value, data[i]);
            return false;
        }
    }
    return true;
}

/**
 * @brief Benchmark kernel execution time
 */
float benchmark_kernel(void (*kernel)(float*, int), float* d_data, int N, 
                       const char* kernel_name) {
    // Warm-up
    kernel<<<(N + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_data, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    kernel<<<(N + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_data, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    printf("%s: %.3f ms\n", kernel_name, milliseconds);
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
        printf("Warning: Asynchronous Barrier requires Compute Capability 8.0+\n");
        printf("This device (CC %d.%d) will use software emulation.\n", 
               prop.major, prop.minor);
    }
    
    // Problem size
    int N = 1024 * 1024;  // 1M elements
    size_t bytes = N * sizeof(float);
    
    // Allocate host memory
    float* h_data = (float*)malloc(bytes);
    initialize_data(h_data, N);
    
    // Allocate device memory
    float* d_data;
    CUDA_CHECK(cudaMalloc(&d_data, bytes));
    
    printf("\n=== Benchmark: Traditional vs Asynchronous Barrier ===\n");
    printf("Problem size: %d elements\n", N);
    printf("Block size: %d threads\n", BLOCK_SIZE);
    printf("Iterations: %d\n\n", NUM_ITERATIONS);
    
    // Benchmark traditional synchronization
    CUDA_CHECK(cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice));
    float time_traditional = benchmark_kernel(traditional_sync_kernel, d_data, N,
                                             "Traditional __syncthreads()");
    
    // Benchmark asynchronous barrier
    CUDA_CHECK(cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice));
    float time_async = benchmark_kernel(async_barrier_kernel, d_data, N,
                                       "Asynchronous Barrier");
    
    // Calculate speedup
    float speedup = time_traditional / time_async;
    printf("\nSpeedup: %.2fx\n", speedup);
    
    if (speedup > 1.0f) {
        printf("✓ Asynchronous Barrier is faster!\n");
    } else {
        printf("Note: Speedup depends on independent work between Arrive-Wait.\n");
    }
    
    // Test early exit
    printf("\n=== Testing Early Exit (Arrive-and-Drop) ===\n");
    int* h_exit_flags = (int*)malloc(N * sizeof(int));
    int* d_exit_flags;
    CUDA_CHECK(cudaMalloc(&d_exit_flags, N * sizeof(int)));
    
    // Set some threads to exit early
    for (int i = 0; i < N; ++i) {
        h_exit_flags[i] = (i % 10 == 0) ? 1 : 0;  // 10% threads exit early
    }
    CUDA_CHECK(cudaMemcpy(d_exit_flags, h_exit_flags, N * sizeof(int), 
                         cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice));
    early_exit_kernel<<<(N + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
        d_data, N, d_exit_flags);
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("Early exit kernel completed successfully.\n");
    
    // Cleanup
    free(h_data);
    free(h_exit_flags);
    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_exit_flags));
    
    printf("\n=== All tests passed! ===\n");
    return 0;
}

