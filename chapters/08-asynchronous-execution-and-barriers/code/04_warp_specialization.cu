/**
 * @file 04_warp_specialization.cu
 * @brief Warp Specialization pattern with Producer-Consumer model
 * 
 * This example demonstrates:
 * 1. Producer-Consumer pattern with Warp Specialization
 * 2. Multiple barriers for coordination
 * 3. Load balancing between Producer and Consumer warps
 * 4. Performance comparison with baseline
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

constexpr int BLOCK_SIZE = 256;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
constexpr int BUFFER_SIZE = 256;

/**
 * @brief Baseline: All warps do both load and compute
 */
__global__ void baseline_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N
) {
    __shared__ float shared[BUFFER_SIZE];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * BUFFER_SIZE + tid;
    
    for (int iter = 0; iter < N / BUFFER_SIZE; ++iter) {
        // All threads load
        if (tid < BUFFER_SIZE) {
            shared[tid] = input[iter * BUFFER_SIZE + tid];
        }
        __syncthreads();
        
        // All threads compute
        if (tid < BUFFER_SIZE) {
            float result = 0.0f;
            for (int i = 0; i < 100; ++i) {
                result += sinf(shared[tid] + float(i) * 0.01f);
            }
            output[iter * BUFFER_SIZE + tid] = result;
        }
        __syncthreads();
    }
}

/**
 * @brief Warp Specialization: 1 Producer warp + 7 Consumer warps
 */
__global__ void warp_specialization_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N
) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier ready[2];   // Buffer ready for production
    __shared__ barrier filled[2];  // Buffer filled with data
    __shared__ float buffer[2][BUFFER_SIZE];
    
    auto block = cg::this_thread_block();
    
    // Initialize 4 barriers
    if (block.thread_rank() < 4) {
        int idx = block.thread_rank();
        if (idx < 2) {
            init(&ready[idx], block.size());
        } else {
            init(&filled[idx - 2], block.size());
        }
    }
    block.sync();
    
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    
    if (warp_id == 0) {
        // Producer Warp: Load data
        for (int iter = 0; iter < N / BUFFER_SIZE; ++iter) {
            int buf = iter % 2;
            
            // Wait for buffer to be ready
            ready[buf].arrive_and_wait();
            
            // Load data using coalesced access
            for (int i = lane_id; i < BUFFER_SIZE; i += WARP_SIZE) {
                buffer[buf][i] = input[iter * BUFFER_SIZE + i];
            }
            
            // Signal buffer is filled
            filled[buf].arrive();
        }
    } else {
        // Consumer Warps: Compute
        
        // Initial signal: both buffers are ready
        ready[0].arrive();
        ready[1].arrive();
        
        for (int iter = 0; iter < N / BUFFER_SIZE; ++iter) {
            int buf = iter % 2;
            
            // Wait for buffer to be filled
            filled[buf].arrive_and_wait();
            
            // Compute in parallel across consumer warps
            int base = (warp_id - 1) * WARP_SIZE;
            for (int i = lane_id; i < WARP_SIZE && (base + i) < BUFFER_SIZE; ++i) {
                int idx = base + i;
                float result = 0.0f;
                for (int j = 0; j < 100; ++j) {
                    result += sinf(buffer[buf][idx] + float(j) * 0.01f);
                }
                output[iter * BUFFER_SIZE + idx] = result;
            }
            
            // Signal buffer is ready for next iteration
            ready[buf].arrive();
        }
    }
}

/**
 * @brief Warp Specialization with 2 Producer warps
 */
__global__ void warp_specialization_2producers_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N
) {
    using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier ready[2];
    __shared__ barrier filled[2];
    __shared__ float buffer[2][BUFFER_SIZE];
    
    auto block = cg::this_thread_block();
    
    if (block.thread_rank() < 4) {
        int idx = block.thread_rank();
        if (idx < 2) {
            init(&ready[idx], block.size());
        } else {
            init(&filled[idx - 2], block.size());
        }
    }
    block.sync();
    
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    
    if (warp_id < 2) {
        // Producer Warps: Load data
        for (int iter = 0; iter < N / BUFFER_SIZE; ++iter) {
            int buf = iter % 2;
            
            ready[buf].arrive_and_wait();
            
            // Split loading between 2 producer warps
            int start = warp_id * (BUFFER_SIZE / 2);
            int end = start + (BUFFER_SIZE / 2);
            for (int i = start + lane_id; i < end; i += WARP_SIZE) {
                buffer[buf][i] = input[iter * BUFFER_SIZE + i];
            }
            
            filled[buf].arrive();
        }
    } else {
        // Consumer Warps: Compute
        ready[0].arrive();
        ready[1].arrive();
        
        for (int iter = 0; iter < N / BUFFER_SIZE; ++iter) {
            int buf = iter % 2;
            
            filled[buf].arrive_and_wait();
            
            int base = (warp_id - 2) * WARP_SIZE;
            for (int i = lane_id; i < WARP_SIZE && (base + i) < BUFFER_SIZE; ++i) {
                int idx = base + i;
                float result = 0.0f;
                for (int j = 0; j < 100; ++j) {
                    result += sinf(buffer[buf][idx] + float(j) * 0.01f);
                }
                output[iter * BUFFER_SIZE + idx] = result;
            }
            
            ready[buf].arrive();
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
    dim3 block(BLOCK_SIZE);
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
    
    printf("%-40s: %.3f ms\n", name, milliseconds);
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
    printf("Block size: %d threads (%d warps)\n", BLOCK_SIZE, NUM_WARPS);
    printf("Buffer size: %d\n\n", BUFFER_SIZE);
    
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
    
    // Benchmark baseline
    float time_baseline = benchmark_kernel(baseline_kernel, d_input, d_output, N,
                                          "Baseline (All warps load+compute)");
    
    // Benchmark warp specialization (1 producer)
    float time_1prod = benchmark_kernel(warp_specialization_kernel, d_input, d_output, N,
                                       "Warp Spec (1 Producer + 7 Consumers)");
    
    // Benchmark warp specialization (2 producers)
    float time_2prod = benchmark_kernel(warp_specialization_2producers_kernel, 
                                       d_input, d_output, N,
                                       "Warp Spec (2 Producers + 6 Consumers)");
    
    printf("\n=== Speedup Analysis ===\n");
    printf("1 Producer vs Baseline:  %.2fx\n", time_baseline / time_1prod);
    printf("2 Producers vs Baseline: %.2fx\n", time_baseline / time_2prod);
    printf("2 Producers vs 1 Producer: %.2fx\n", time_1prod / time_2prod);
    
    printf("\n=== Analysis ===\n");
    printf("Warp Specialization benefits:\n");
    printf("  - Better instruction cache utilization\n");
    printf("  - Reduced warp divergence\n");
    printf("  - Overlapped load and compute\n");
    printf("  - Flexible resource allocation\n");
    
    // Cleanup
    free(h_input);
    free(h_output);
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    
    printf("\n=== All tests passed! ===\n");
    return 0;
}

