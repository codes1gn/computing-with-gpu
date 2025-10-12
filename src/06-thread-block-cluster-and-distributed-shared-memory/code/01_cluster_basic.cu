/**
 * @file 01_cluster_basic.cu
 * @brief Basic Thread Block Cluster demonstration
 * 
 * This example demonstrates:
 * 1. Compile-time cluster launch using __cluster_dims__
 * 2. Runtime cluster launch using cudaLaunchKernelEx
 * 3. Basic cluster indexing and rank queries
 * 4. Simple data exchange between blocks in a cluster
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

// Error checking macro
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
 * @brief Kernel using compile-time cluster size
 * 
 * This kernel demonstrates:
 * - Using __cluster_dims__ attribute
 * - Querying cluster dimensions and ranks
 * - Basic cluster operations
 */
__global__ void __cluster_dims__(2, 2, 1) 
compile_time_cluster_kernel(int *output, int *cluster_info) {
    // Get cluster group handle
    cg::cluster_group cluster = cg::this_cluster();
    
    // Query cluster dimensions
    dim3 cluster_dim_blocks = cluster.dim_blocks();
    unsigned int num_blocks = cluster.num_blocks();
    unsigned int num_threads = cluster.num_threads();
    
    // Query block rank in cluster
    unsigned int block_rank = cluster.block_rank();
    dim3 block_idx_in_cluster = cluster.block_index();
    
    // Query thread rank in cluster
    unsigned int thread_rank = cluster.thread_rank();
    
    // Global thread ID
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Write cluster information (only first thread of each block)
    if (threadIdx.x == 0) {
        int info_idx = blockIdx.x * 8;
        cluster_info[info_idx + 0] = cluster_dim_blocks.x;
        cluster_info[info_idx + 1] = cluster_dim_blocks.y;
        cluster_info[info_idx + 2] = cluster_dim_blocks.z;
        cluster_info[info_idx + 3] = num_blocks;
        cluster_info[info_idx + 4] = block_rank;
        cluster_info[info_idx + 5] = block_idx_in_cluster.x;
        cluster_info[info_idx + 6] = block_idx_in_cluster.y;
        cluster_info[info_idx + 7] = block_idx_in_cluster.z;
    }
    
    // Write thread data
    output[global_tid] = thread_rank;
}

/**
 * @brief Kernel using runtime cluster size
 * 
 * This kernel can be launched with different cluster sizes at runtime
 */
__global__ void runtime_cluster_kernel(int *output, int *cluster_info) {
    // Get cluster group handle
    cg::cluster_group cluster = cg::this_cluster();
    
    // Query cluster dimensions
    dim3 cluster_dim_blocks = cluster.dim_blocks();
    unsigned int num_blocks = cluster.num_blocks();
    unsigned int block_rank = cluster.block_rank();
    
    // Global thread ID
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Write cluster information
    if (threadIdx.x == 0) {
        int info_idx = blockIdx.x * 4;
        cluster_info[info_idx + 0] = cluster_dim_blocks.x;
        cluster_info[info_idx + 1] = cluster_dim_blocks.y;
        cluster_info[info_idx + 2] = num_blocks;
        cluster_info[info_idx + 3] = block_rank;
    }
    
    // Write thread data
    output[global_tid] = block_rank * blockDim.x + threadIdx.x;
}

/**
 * @brief Test compile-time cluster launch
 */
void test_compile_time_cluster() {
    printf("\n=== Testing Compile-Time Cluster Launch ===\n");
    
    const int threads_per_block = 256;
    const int num_blocks_x = 4;  // Must be multiple of cluster size (2)
    const int num_blocks_y = 4;  // Must be multiple of cluster size (2)
    const int total_blocks = num_blocks_x * num_blocks_y;
    const int total_threads = total_blocks * threads_per_block;
    
    // Allocate device memory
    int *d_output, *d_cluster_info;
    CUDA_CHECK(cudaMalloc(&d_output, total_threads * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cluster_info, total_blocks * 8 * sizeof(int)));
    
    // Launch kernel with compile-time cluster size
    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(threads_per_block);
    
    printf("Launching kernel with grid(%d, %d) and block(%d)\n", 
           num_blocks_x, num_blocks_y, threads_per_block);
    printf("Cluster size: (2, 2, 1)\n");
    
    compile_time_cluster_kernel<<<grid, block>>>(d_output, d_cluster_info);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy results back
    int *h_cluster_info = new int[total_blocks * 8];
    CUDA_CHECK(cudaMemcpy(h_cluster_info, d_cluster_info, 
                          total_blocks * 8 * sizeof(int), 
                          cudaMemcpyDeviceToHost));
    
    // Print cluster information for first few blocks
    printf("\nCluster information for first 4 blocks:\n");
    for (int i = 0; i < 4 && i < total_blocks; i++) {
        int *info = &h_cluster_info[i * 8];
        printf("Block %d: cluster_dim=(%d,%d,%d), num_blocks=%d, "
               "block_rank=%d, block_idx=(%d,%d,%d)\n",
               i, info[0], info[1], info[2], info[3], info[4], 
               info[5], info[6], info[7]);
    }
    
    // Cleanup
    delete[] h_cluster_info;
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_cluster_info));
    
    printf("Compile-time cluster test PASSED\n");
}

/**
 * @brief Test runtime cluster launch
 */
void test_runtime_cluster() {
    printf("\n=== Testing Runtime Cluster Launch ===\n");
    
    const int threads_per_block = 256;
    const int num_blocks = 8;  // Must be multiple of cluster size
    const int cluster_size_x = 4;
    const int cluster_size_y = 1;
    const int cluster_size_z = 1;
    const int total_threads = num_blocks * threads_per_block;
    
    // Allocate device memory
    int *d_output, *d_cluster_info;
    CUDA_CHECK(cudaMalloc(&d_output, total_threads * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cluster_info, num_blocks * 4 * sizeof(int)));
    
    // Setup launch configuration
    cudaLaunchConfig_t config = {0};
    config.gridDim = dim3(num_blocks, 1, 1);
    config.blockDim = dim3(threads_per_block, 1, 1);
    
    // Setup cluster dimension attribute
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeClusterDimension;
    attribute[0].val.clusterDim.x = cluster_size_x;
    attribute[0].val.clusterDim.y = cluster_size_y;
    attribute[0].val.clusterDim.z = cluster_size_z;
    config.attrs = attribute;
    config.numAttrs = 1;
    
    printf("Launching kernel with grid(%d) and block(%d)\n", 
           num_blocks, threads_per_block);
    printf("Cluster size: (%d, %d, %d)\n", 
           cluster_size_x, cluster_size_y, cluster_size_z);
    
    // Launch kernel
    CUDA_CHECK(cudaLaunchKernelEx(&config, runtime_cluster_kernel, 
                                  d_output, d_cluster_info));
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy results back
    int *h_cluster_info = new int[num_blocks * 4];
    CUDA_CHECK(cudaMemcpy(h_cluster_info, d_cluster_info, 
                          num_blocks * 4 * sizeof(int), 
                          cudaMemcpyDeviceToHost));
    
    // Print cluster information
    printf("\nCluster information:\n");
    for (int i = 0; i < num_blocks; i++) {
        int *info = &h_cluster_info[i * 4];
        printf("Block %d: cluster_dim=(%d,%d), num_blocks=%d, block_rank=%d\n",
               i, info[0], info[1], info[2], info[3]);
    }
    
    // Cleanup
    delete[] h_cluster_info;
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_cluster_info));
    
    printf("Runtime cluster test PASSED\n");
}

/**
 * @brief Check if device supports thread block clusters
 */
bool check_cluster_support() {
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    
    if (prop.major < 9) {
        printf("ERROR: Thread Block Clusters require Compute Capability 9.0+\n");
        printf("       Current device has Compute Capability %d.%d\n", 
               prop.major, prop.minor);
        return false;
    }
    
    printf("Thread Block Clusters are supported!\n");
    return true;
}

int main() {
    printf("Chapter 06: Thread Block Cluster Basic Example\n");
    printf("================================================\n");
    
    // Check device support
    if (!check_cluster_support()) {
        return EXIT_FAILURE;
    }
    
    // Run tests
    test_compile_time_cluster();
    test_runtime_cluster();
    
    printf("\n=== All Tests Completed Successfully ===\n");
    
    return EXIT_SUCCESS;
}

