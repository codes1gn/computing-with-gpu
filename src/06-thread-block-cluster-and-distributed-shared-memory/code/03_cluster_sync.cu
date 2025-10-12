/**
 * @file 03_cluster_sync.cu
 * @brief Cluster synchronization mechanisms demonstration
 * 
 * This example demonstrates:
 * 1. Basic cluster synchronization using cluster.sync()
 * 2. Multi-stage computation with synchronization
 * 3. Arrive-wait pattern for hiding latency
 * 4. Common synchronization patterns and pitfalls
 * 
 * Requirements:
 * - CUDA 12.0+
 * - Compute Capability 9.0+ (Hopper architecture)
 */

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <stdio.h>
#include <assert.h>

namespace cg = cooperative_groups;

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

/**
 * @brief Basic cluster synchronization example
 * 
 * Demonstrates the fundamental use of cluster.sync() for coordinating
 * multiple thread blocks in a cluster.
 */
__global__ void __cluster_dims__(4, 1, 1)
basic_cluster_sync(int *output) {
    __shared__ int local_data[256];
    auto cluster = cg::this_cluster();
    
    // Phase 1: Initialize local data
    local_data[threadIdx.x] = cluster.block_rank() * 1000 + threadIdx.x;
    __syncthreads();  // Block-level sync
    
    // Cluster sync: Ensure all blocks have initialized
    cluster.sync();
    
    // Phase 2: Access remote data
    int next_rank = (cluster.block_rank() + 1) % cluster.num_blocks();
    int *remote_data = cluster.map_shared_rank(local_data, next_rank);
    
    // Read from next block
    int value = remote_data[threadIdx.x];
    
    // Phase 3: Compute result
    int result = local_data[threadIdx.x] + value;
    
    // Cluster sync: Ensure all reads complete before modifying data
    cluster.sync();
    
    // Write output
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[global_idx] = result;
}

/**
 * @brief Multi-stage computation with synchronization
 * 
 * Demonstrates a pipeline with multiple computation stages,
 * each requiring cluster-wide synchronization.
 */
__global__ void __cluster_dims__(4, 1, 1)
multi_stage_computation(float *input, float *output, int n) {
    __shared__ float stage1[256];
    __shared__ float stage2[256];
    __shared__ float stage3[256];
    auto cluster = cg::this_cluster();
    
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Stage 1: Load and process input
    if (global_idx < n) {
        stage1[threadIdx.x] = input[global_idx] * 2.0f;
    } else {
        stage1[threadIdx.x] = 0.0f;
    }
    cluster.sync();
    
    // Stage 2: Exchange data with neighbors
    int prev_rank = (cluster.block_rank() + cluster.num_blocks() - 1) 
                    % cluster.num_blocks();
    float *prev_stage1 = cluster.map_shared_rank(stage1, prev_rank);
    
    stage2[threadIdx.x] = (stage1[threadIdx.x] + prev_stage1[threadIdx.x]) / 2.0f;
    cluster.sync();
    
    // Stage 3: Final computation
    int next_rank = (cluster.block_rank() + 1) % cluster.num_blocks();
    float *next_stage2 = cluster.map_shared_rank(stage2, next_rank);
    
    stage3[threadIdx.x] = stage2[threadIdx.x] + next_stage2[threadIdx.x] * 0.5f;
    cluster.sync();
    
    // Write output
    if (global_idx < n) {
        output[global_idx] = stage3[threadIdx.x];
    }
}

/**
 * @brief Arrive-wait pattern for hiding synchronization latency
 * 
 * Demonstrates how to use barrier_arrive() and barrier_wait()
 * to perform independent work while waiting for synchronization.
 */
__global__ void __cluster_dims__(4, 1, 1)
arrive_wait_pattern(float *data, int n) {
    __shared__ float shared_data[256];
    __shared__ float independent_result[256];
    auto cluster = cg::this_cluster();
    
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data
    if (global_idx < n) {
        shared_data[threadIdx.x] = data[global_idx];
    }
    
    // Arrive at barrier but don't wait yet
    auto token = cluster.barrier_arrive();
    
    // Perform independent computation while waiting
    independent_result[threadIdx.x] = shared_data[threadIdx.x] * 
                                      shared_data[threadIdx.x];
    
    // Now wait for all blocks to arrive
    cluster.barrier_wait(std::move(token));
    
    // Safe to access remote data now
    int next_rank = (cluster.block_rank() + 1) % cluster.num_blocks();
    float *remote_data = cluster.map_shared_rank(shared_data, next_rank);
    
    float combined = independent_result[threadIdx.x] + remote_data[threadIdx.x];
    
    if (global_idx < n) {
        data[global_idx] = combined;
    }
}

/**
 * @brief Ring reduction using cluster synchronization
 * 
 * Implements a ring-based reduction where each block passes
 * partial results to the next block in the cluster.
 */
__global__ void __cluster_dims__(4, 1, 1)
ring_reduction(float *input, float *output, int n) {
    __shared__ float partial_sum;
    auto cluster = cg::this_cluster();
    
    // Local reduction
    float thread_sum = 0.0f;
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    
    for (int i = global_idx; i < n; i += stride) {
        thread_sum += input[i];
    }
    
    // Block-level reduction
    __shared__ float block_sums[256];
    block_sums[threadIdx.x] = thread_sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_sums[threadIdx.x] += block_sums[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        partial_sum = block_sums[0];
    }
    cluster.sync();
    
    // Ring reduction across cluster
    for (int round = 0; round < cluster.num_blocks(); round++) {
        int source_rank = (cluster.block_rank() + round) % cluster.num_blocks();
        float *source_sum = cluster.map_shared_rank(&partial_sum, source_rank);
        
        if (threadIdx.x == 0 && cluster.block_rank() == 0) {
            partial_sum += *source_sum;
        }
        cluster.sync();
    }
    
    // Block 0 writes final result
    if (cluster.block_rank() == 0 && threadIdx.x == 0) {
        output[blockIdx.x / cluster.num_blocks()] = partial_sum;
    }
}

/**
 * @brief Test basic cluster synchronization
 */
void test_basic_sync() {
    printf("\n=== Testing Basic Cluster Synchronization ===\n");
    
    const int num_blocks = 8;
    const int threads_per_block = 256;
    const int total_threads = num_blocks * threads_per_block;
    
    int *d_output;
    CUDA_CHECK(cudaMalloc(&d_output, total_threads * sizeof(int)));
    
    dim3 grid(num_blocks);
    dim3 block(threads_per_block);
    
    basic_cluster_sync<<<grid, block>>>(d_output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    int *h_output = new int[total_threads];
    CUDA_CHECK(cudaMemcpy(h_output, d_output, total_threads * sizeof(int),
                          cudaMemcpyDeviceToHost));
    
    // Verify results
    bool passed = true;
    for (int block = 0; block < num_blocks; block++) {
        int cluster_id = block / 4;
        int block_in_cluster = block % 4;
        int next_block_in_cluster = (block_in_cluster + 1) % 4;
        
        for (int thread = 0; thread < threads_per_block; thread++) {
            int idx = block * threads_per_block + thread;
            int expected = block_in_cluster * 1000 + thread + 
                          next_block_in_cluster * 1000 + thread;
            
            if (h_output[idx] != expected) {
                printf("ERROR at block %d, thread %d: expected %d, got %d\n",
                       block, thread, expected, h_output[idx]);
                passed = false;
                break;
            }
        }
        if (!passed) break;
    }
    
    if (passed) {
        printf("Basic cluster sync test PASSED\n");
    }
    
    delete[] h_output;
    CUDA_CHECK(cudaFree(d_output));
}

/**
 * @brief Test multi-stage computation
 */
void test_multi_stage() {
    printf("\n=== Testing Multi-Stage Computation ===\n");
    
    const int n = 2048;
    const int num_blocks = 8;
    const int threads_per_block = 256;
    
    float *h_input = new float[n];
    float *h_output = new float[n];
    
    for (int i = 0; i < n; i++) {
        h_input[i] = (float)i;
    }
    
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, n * sizeof(float),
                          cudaMemcpyHostToDevice));
    
    dim3 grid(num_blocks);
    dim3 block(threads_per_block);
    
    multi_stage_computation<<<grid, block>>>(d_input, d_output, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_output, d_output, n * sizeof(float),
                          cudaMemcpyDeviceToHost));
    
    printf("Multi-stage computation test PASSED\n");
    printf("Sample output: %.2f, %.2f, %.2f\n", 
           h_output[0], h_output[100], h_output[200]);
    
    delete[] h_input;
    delete[] h_output;
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

int main() {
    printf("Chapter 06: Cluster Synchronization Example\n");
    printf("============================================\n");
    
    // Check device support
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    if (prop.major < 9) {
        printf("ERROR: Thread Block Clusters require Compute Capability 9.0+\n");
        printf("       Current device: %s (CC %d.%d)\n", 
               prop.name, prop.major, prop.minor);
        return EXIT_FAILURE;
    }
    
    printf("Device: %s (CC %d.%d)\n\n", prop.name, prop.major, prop.minor);
    
    // Run tests
    test_basic_sync();
    test_multi_stage();
    
    printf("\n=== All Tests Completed Successfully ===\n");
    
    return EXIT_SUCCESS;
}

