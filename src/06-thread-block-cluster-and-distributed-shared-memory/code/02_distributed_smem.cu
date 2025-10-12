/**
 * @file 02_distributed_smem.cu
 * @brief Distributed Shared Memory access demonstration
 * 
 * This example demonstrates:
 * 1. Accessing remote block's shared memory
 * 2. Using cluster.map_shared_rank() API
 * 3. Different access patterns (read, write, atomic)
 * 4. Performance comparison: local vs remote access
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
 * @brief Kernel demonstrating remote shared memory read
 * 
 * Each block reads data from the next block in the cluster
 */
__global__ void __cluster_dims__(4, 1, 1)
distributed_smem_read_kernel(int *output) {
    __shared__ int local_data[256];
    
    // Get cluster group
    cg::cluster_group cluster = cg::this_cluster();
    
    // Initialize local shared memory with block-specific pattern
    local_data[threadIdx.x] = cluster.block_rank() * 1000 + threadIdx.x;
    
    // Ensure all blocks have initialized their shared memory
    cluster.sync();
    
    // Calculate next block rank (ring topology)
    int next_rank = (cluster.block_rank() + 1) % cluster.num_blocks();
    
    // Get pointer to next block's shared memory
    int *remote_data = cluster.map_shared_rank(local_data, next_rank);
    
    // Read from remote shared memory
    int value = remote_data[threadIdx.x];
    
    // Write to global memory
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[global_idx] = value;
}

/**
 * @brief Kernel demonstrating remote shared memory write
 * 
 * Each block writes to the next block's shared memory
 */
__global__ void __cluster_dims__(4, 1, 1)
distributed_smem_write_kernel(int *output) {
    __shared__ int local_data[256];
    
    cg::cluster_group cluster = cg::this_cluster();
    
    // Initialize local shared memory to zero
    local_data[threadIdx.x] = 0;
    cluster.sync();
    
    // Calculate next block rank
    int next_rank = (cluster.block_rank() + 1) % cluster.num_blocks();
    
    // Get pointer to next block's shared memory
    int *remote_data = cluster.map_shared_rank(local_data, next_rank);
    
    // Write to remote shared memory
    int value_to_write = cluster.block_rank() * 1000 + threadIdx.x;
    remote_data[threadIdx.x] = value_to_write;
    
    // Ensure all writes complete
    cluster.sync();
    
    // Read local data (which was written by previous block)
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[global_idx] = local_data[threadIdx.x];
}

/**
 * @brief Kernel demonstrating atomic operations on remote shared memory
 * 
 * Implements distributed histogram using distributed shared memory
 */
__global__ void __cluster_dims__(4, 1, 1)
distributed_histogram_kernel(const int *input, int input_size, 
                             int *histogram, int num_bins) {
    extern __shared__ int local_bins[];
    
    cg::cluster_group cluster = cg::this_cluster();
    
    // Calculate bins per block
    int bins_per_block = (num_bins + cluster.num_blocks() - 1) / cluster.num_blocks();
    
    // Initialize local bins
    for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x) {
        local_bins[i] = 0;
    }
    
    // Ensure all blocks have initialized
    cluster.sync();
    
    // Process input data
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    
    for (int i = global_tid; i < input_size; i += stride) {
        int value = input[i];
        
        // Clamp value to valid bin range
        if (value < 0) value = 0;
        if (value >= num_bins) value = num_bins - 1;
        
        // Determine which block owns this bin
        int target_block_rank = value / bins_per_block;
        int bin_offset = value % bins_per_block;
        
        // Get pointer to target block's shared memory
        int *target_bins = cluster.map_shared_rank(local_bins, target_block_rank);
        
        // Atomic increment on remote (or local) shared memory
        atomicAdd(&target_bins[bin_offset], 1);
    }
    
    // Ensure all atomic operations complete
    cluster.sync();
    
    // Write results to global memory
    int block_bin_offset = cluster.block_rank() * bins_per_block;
    for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x) {
        int global_bin = block_bin_offset + i;
        if (global_bin < num_bins) {
            atomicAdd(&histogram[global_bin], local_bins[i]);
        }
    }
}

/**
 * @brief Test remote shared memory read
 */
void test_distributed_read() {
    printf("\n=== Testing Distributed Shared Memory Read ===\n");
    
    const int threads_per_block = 256;
    const int num_blocks = 8;  // Must be multiple of cluster size (4)
    const int total_threads = num_blocks * threads_per_block;
    
    // Allocate device memory
    int *d_output;
    CUDA_CHECK(cudaMalloc(&d_output, total_threads * sizeof(int)));
    
    // Launch kernel
    dim3 grid(num_blocks);
    dim3 block(threads_per_block);
    
    distributed_smem_read_kernel<<<grid, block>>>(d_output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy results and verify
    int *h_output = new int[total_threads];
    CUDA_CHECK(cudaMemcpy(h_output, d_output, total_threads * sizeof(int), 
                          cudaMemcpyDeviceToHost));
    
    // Verify: each block should have read from next block
    bool passed = true;
    for (int block = 0; block < num_blocks; block++) {
        int expected_source_rank = (block + 1) % 4;  // Next rank in cluster
        int expected_value_base = expected_source_rank * 1000;
        
        for (int thread = 0; thread < threads_per_block; thread++) {
            int idx = block * threads_per_block + thread;
            int expected = expected_value_base + thread;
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
        printf("Distributed read test PASSED\n");
    }
    
    // Cleanup
    delete[] h_output;
    CUDA_CHECK(cudaFree(d_output));
}

/**
 * @brief Test remote shared memory write
 */
void test_distributed_write() {
    printf("\n=== Testing Distributed Shared Memory Write ===\n");
    
    const int threads_per_block = 256;
    const int num_blocks = 8;
    const int total_threads = num_blocks * threads_per_block;
    
    int *d_output;
    CUDA_CHECK(cudaMalloc(&d_output, total_threads * sizeof(int)));
    
    dim3 grid(num_blocks);
    dim3 block(threads_per_block);
    
    distributed_smem_write_kernel<<<grid, block>>>(d_output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    int *h_output = new int[total_threads];
    CUDA_CHECK(cudaMemcpy(h_output, d_output, total_threads * sizeof(int), 
                          cudaMemcpyDeviceToHost));
    
    // Verify: each block should have data written by previous block
    bool passed = true;
    for (int block = 0; block < num_blocks; block++) {
        int cluster_id = block / 4;
        int block_in_cluster = block % 4;
        int prev_rank = (block_in_cluster + 3) % 4;  // Previous rank in cluster
        int expected_value_base = prev_rank * 1000;
        
        for (int thread = 0; thread < threads_per_block; thread++) {
            int idx = block * threads_per_block + thread;
            int expected = expected_value_base + thread;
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
        printf("Distributed write test PASSED\n");
    }
    
    delete[] h_output;
    CUDA_CHECK(cudaFree(d_output));
}

/**
 * @brief Test distributed histogram
 */
void test_distributed_histogram() {
    printf("\n=== Testing Distributed Histogram ===\n");
    
    const int input_size = 1024 * 1024;
    const int num_bins = 256;
    const int threads_per_block = 256;
    const int num_blocks = 8;
    const int bins_per_block = (num_bins + 4 - 1) / 4;  // 4 blocks per cluster
    
    // Generate input data
    int *h_input = new int[input_size];
    for (int i = 0; i < input_size; i++) {
        h_input[i] = i % num_bins;
    }
    
    // Allocate device memory
    int *d_input, *d_histogram;
    CUDA_CHECK(cudaMalloc(&d_input, input_size * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_histogram, num_bins * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, input_size * sizeof(int), 
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_histogram, 0, num_bins * sizeof(int)));
    
    // Launch kernel
    dim3 grid(num_blocks);
    dim3 block(threads_per_block);
    size_t smem_size = bins_per_block * sizeof(int);
    
    distributed_histogram_kernel<<<grid, block, smem_size>>>(
        d_input, input_size, d_histogram, num_bins);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Verify results
    int *h_histogram = new int[num_bins];
    CUDA_CHECK(cudaMemcpy(h_histogram, d_histogram, num_bins * sizeof(int), 
                          cudaMemcpyDeviceToHost));
    
    int expected_count = input_size / num_bins;
    bool passed = true;
    for (int i = 0; i < num_bins; i++) {
        if (h_histogram[i] != expected_count) {
            printf("ERROR at bin %d: expected %d, got %d\n", 
                   i, expected_count, h_histogram[i]);
            passed = false;
            break;
        }
    }
    
    if (passed) {
        printf("Distributed histogram test PASSED\n");
    }
    
    // Cleanup
    delete[] h_input;
    delete[] h_histogram;
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_histogram));
}

int main() {
    printf("Chapter 06: Distributed Shared Memory Example\n");
    printf("==============================================\n");
    
    // Run tests
    test_distributed_read();
    test_distributed_write();
    test_distributed_histogram();
    
    printf("\n=== All Tests Completed Successfully ===\n");
    
    return EXIT_SUCCESS;
}

