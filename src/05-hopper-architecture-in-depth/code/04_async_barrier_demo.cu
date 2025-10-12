/**
 * @file 04_async_barrier_demo.cu
 * @brief Demonstrate Asynchronous Barrier usage in Hopper
 * 
 * This program shows how to use Hopper's hardware-accelerated
 * asynchronous barriers for efficient synchronization.
 * 
 * Compile: nvcc -arch=sm_90 -std=c++17 -o async_barrier 04_async_barrier_demo.cu
 * Run: ./async_barrier
 * 
 * Reference: CUDA C++ Programming Guide - Asynchronous Barrier
 */

#include <cuda_runtime.h>
#include <cuda/barrier>
#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>

namespace cg = cooperative_groups;

// Problem parameters
#define TILE_SIZE 256
#define NUM_TILES 16
#define BLOCK_SIZE 256

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

/**
 * @brief Traditional synchronization using __syncthreads()
 */
__global__ void traditional_sync_kernel(float *input, float *output, int n) {
    __shared__ float smem[TILE_SIZE];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    for (int tile = 0; tile < NUM_TILES; tile++) {
        int idx = tile * TILE_SIZE + tid;
        
        // Load data
        if (idx < n) {
            smem[tid] = input[idx];
        }
        
        // Synchronize - all threads must wait here
        __syncthreads();
        
        // Process data
        float result = 0.0f;
        if (idx < n) {
            for (int i = 0; i < TILE_SIZE; i++) {
                result += smem[i] * 0.01f;
            }
        }
        
        // Synchronize before next iteration
        __syncthreads();
        
        // Write result
        if (idx < n) {
            output[idx] = result;
        }
    }
}

/**
 * @brief Asynchronous barrier-based kernel
 * 
 * Demonstrates:
 * 1. Asynchronous barrier creation and initialization
 * 2. Arrive and wait operations
 * 3. Overlapping computation with synchronization
 */
__global__ void async_barrier_kernel(float *input, float *output, int n) {
    // Declare shared memory and barrier
    __shared__ float smem[2][TILE_SIZE];  // Double buffering
    __shared__ cuda::barrier<cuda::thread_scope_block> barriers[2];
    
    int tid = threadIdx.x;
    int current = 0;
    
    // Initialize barriers
    if (tid == 0) {
        init(&barriers[0], blockDim.x);
        init(&barriers[1], blockDim.x);
    }
    __syncthreads();
    
    // Process tiles with pipelining
    for (int tile = 0; tile < NUM_TILES; tile++) {
        int next = 1 - current;
        int idx = tile * TILE_SIZE + tid;
        
        // Load data into current buffer
        if (idx < n) {
            smem[current][tid] = input[idx];
        }
        
        // Arrive at barrier (non-blocking)
        barriers[current].arrive();
        
        // If not first tile, we can process previous tile while waiting
        if (tile > 0) {
            int prev = 1 - current;
            int prev_idx = (tile - 1) * TILE_SIZE + tid;
            
            // Wait for previous tile's barrier
            barriers[prev].wait();
            
            // Process previous tile's data
            float result = 0.0f;
            if (prev_idx < n) {
                for (int i = 0; i < TILE_SIZE; i++) {
                    result += smem[prev][i] * 0.01f;
                }
                output[prev_idx] = result;
            }
        }
        
        // Wait for current tile to be loaded
        barriers[current].wait();
        
        // Switch buffers
        current = next;
    }
    
    // Process last tile
    int last_idx = (NUM_TILES - 1) * TILE_SIZE + tid;
    float result = 0.0f;
    if (last_idx < n) {
        int last_buf = 1 - current;
        for (int i = 0; i < TILE_SIZE; i++) {
            result += smem[last_buf][i] * 0.01f;
        }
        output[last_idx] = result;
    }
}

/**
 * @brief Asynchronous copy with barrier (simulated TMA-like behavior)
 * 
 * This demonstrates the pattern used with TMA, where async copies
 * are synchronized using barriers.
 */
__global__ void async_copy_barrier_kernel(float *input, float *output, int n) {
    __shared__ float smem[TILE_SIZE];
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Initialize barrier (expecting blockDim.x arrivals)
    if (tid == 0) {
        init(&barrier, blockDim.x);
    }
    __syncthreads();
    
    for (int tile = 0; tile < NUM_TILES; tile++) {
        int idx = tile * TILE_SIZE + tid;
        
        // Simulate async copy (in real TMA, this would be a single thread operation)
        if (idx < n) {
            smem[tid] = input[idx];
        }
        
        // Arrive at barrier (indicating copy is initiated)
        auto token = barrier.arrive();
        
        // Can do other work here while copy is in flight
        // (In real TMA scenario, this would be actual computation)
        
        // Wait for all copies to complete
        barrier.wait(std::move(token));
        
        // Process data
        float result = 0.0f;
        if (idx < n) {
            for (int i = 0; i < TILE_SIZE; i++) {
                result += smem[i] * 0.01f;
            }
            output[idx] = result;
        }
        
        // Barrier for next iteration
        __syncthreads();
    }
}

/**
 * @brief Verify results
 */
bool verify_results(float *a, float *b, int n, float tolerance = 1e-3) {
    for (int i = 0; i < n; i++) {
        if (fabs(a[i] - b[i]) > tolerance) {
            printf("Mismatch at index %d: %.6f vs %.6f\n", i, a[i], b[i]);
            return false;
        }
    }
    return true;
}

/**
 * @brief Main function
 */
int main(int argc, char **argv) {
    printf("=================================================================\n");
    printf("           Asynchronous Barrier Demo\n");
    printf("=================================================================\n");
    
    // Check device capability
    int device;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    
    if (prop.major >= 9) {
        printf("✓ Asynchronous Barrier: Supported\n");
    } else {
        printf("✗ Asynchronous Barrier: Limited support (requires sm_90 for full features)\n");
    }
    printf("\n");
    
    // Problem size
    int n = TILE_SIZE * NUM_TILES;
    printf("Problem size: %d elements (%d tiles of %d)\n", n, NUM_TILES, TILE_SIZE);
    printf("Block size: %d threads\n\n", BLOCK_SIZE);
    
    // Allocate host memory
    float *h_input = (float*)malloc(n * sizeof(float));
    float *h_output_traditional = (float*)malloc(n * sizeof(float));
    float *h_output_async = (float*)malloc(n * sizeof(float));
    float *h_output_copy = (float*)malloc(n * sizeof(float));
    
    // Initialize input
    for (int i = 0; i < n; i++) {
        h_input[i] = (float)i * 0.01f;
    }
    
    // Allocate device memory
    float *d_input, *d_output_traditional, *d_output_async, *d_output_copy;
    CUDA_CHECK(cudaMalloc(&d_input, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output_traditional, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output_async, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output_copy, n * sizeof(float)));
    
    // Copy input to device
    CUDA_CHECK(cudaMemcpy(d_input, h_input, n * sizeof(float), cudaMemcpyHostToDevice));
    
    // Create events for timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    // Launch traditional kernel
    printf("Running traditional __syncthreads() kernel...\n");
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    CUDA_CHECK(cudaEventRecord(start));
    traditional_sync_kernel<<<gridDim, blockDim>>>(d_input, d_output_traditional, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float traditional_time;
    CUDA_CHECK(cudaEventElapsedTime(&traditional_time, start, stop));
    printf("Time: %.3f ms\n\n", traditional_time);
    
    // Launch async barrier kernel
    printf("Running asynchronous barrier kernel...\n");
    CUDA_CHECK(cudaEventRecord(start));
    async_barrier_kernel<<<gridDim, blockDim>>>(d_input, d_output_async, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float async_time;
    CUDA_CHECK(cudaEventElapsedTime(&async_time, start, stop));
    printf("Time: %.3f ms\n", async_time);
    printf("Speedup: %.2fx\n\n", traditional_time / async_time);
    
    // Launch async copy barrier kernel
    printf("Running async copy + barrier kernel...\n");
    CUDA_CHECK(cudaEventRecord(start));
    async_copy_barrier_kernel<<<gridDim, blockDim>>>(d_input, d_output_copy, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float copy_time;
    CUDA_CHECK(cudaEventElapsedTime(&copy_time, start, stop));
    printf("Time: %.3f ms\n\n", copy_time);
    
    // Copy results back
    CUDA_CHECK(cudaMemcpy(h_output_traditional, d_output_traditional, n * sizeof(float), 
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_output_async, d_output_async, n * sizeof(float), 
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_output_copy, d_output_copy, n * sizeof(float), 
                          cudaMemcpyDeviceToHost));
    
    // Verify results
    printf("Verifying results...\n");
    bool async_correct = verify_results(h_output_traditional, h_output_async, n);
    bool copy_correct = verify_results(h_output_traditional, h_output_copy, n);
    
    if (async_correct && copy_correct) {
        printf("✓ All results verified successfully!\n");
    } else {
        printf("✗ Verification failed!\n");
    }
    
    // Cleanup
    free(h_input);
    free(h_output_traditional);
    free(h_output_async);
    free(h_output_copy);
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output_traditional));
    CUDA_CHECK(cudaFree(d_output_async));
    CUDA_CHECK(cudaFree(d_output_copy));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    printf("\n");
    printf("=================================================================\n");
    printf("Demo completed successfully!\n");
    printf("=================================================================\n");
    
    return EXIT_SUCCESS;
}

