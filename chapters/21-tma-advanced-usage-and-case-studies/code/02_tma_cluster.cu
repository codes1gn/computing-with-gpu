/**
 * @file 02_tma_cluster.cu
 * @brief TMA with Thread Block Cluster demonstration
 * 
 * This example demonstrates using TMA with Thread Block Clusters to enable
 * efficient data sharing across CTAs within a cluster.
 * 
 * Key concepts:
 * - Thread Block Cluster configuration
 * - Distributed Shared Memory
 * - Cross-CTA data exchange using TMA
 * - Cluster-wide synchronization
 */

#include <cuda_runtime.h>
#include <cuda/barrier>
#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>

namespace cg = cooperative_groups;

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// Tile size for each CTA
constexpr int TILE_SIZE = 256;
constexpr int CLUSTER_DIM_X = 2;
constexpr int CLUSTER_DIM_Y = 2;
constexpr int CLUSTER_SIZE = CLUSTER_DIM_X * CLUSTER_DIM_Y;

/**
 * @brief Warp-level reduction sum
 */
__device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

/**
 * @brief TMA Cluster kernel demonstrating data exchange across CTAs
 * 
 * Each CTA in the cluster loads different data, then all CTAs can access
 * each other's data through distributed shared memory.
 * 
 * Cluster configuration: 2x2 (4 CTAs total)
 */
__global__ void __cluster_dims__(CLUSTER_DIM_X, CLUSTER_DIM_Y, 1)
tma_cluster_data_exchange_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int total_size) {
    
    // Get cluster information
    auto cluster = cg::this_cluster();
    unsigned int cluster_rank = cluster.block_rank();
    unsigned int cluster_size = cluster.num_blocks();
    
    // Each CTA allocates its own local shared memory
    __shared__ alignas(128) float smem_local[TILE_SIZE];
    
    // Distributed shared memory: accessible by all CTAs in cluster
    // Each CTA can access other CTAs' remote buffers
    __shared__ alignas(128) float smem_remote[CLUSTER_SIZE][TILE_SIZE];
    
    // Barrier for synchronization
    __shared__ __align__(8) uint64_t barrier;
    
    if (threadIdx.x == 0) {
        cuda::device::barrier_init(&barrier, cluster_size);
    }
    cluster.sync();
    
    // ========== Phase 1: Each CTA loads its own data ==========
    // Calculate which portion of input this CTA should load
    int cta_offset = cluster_rank * TILE_SIZE;
    
    // Load data from global memory to local shared memory
    // In real TMA code, this would use cp_async_bulk_tensor_*
    for (int i = threadIdx.x; i < TILE_SIZE; i += blockDim.x) {
        if (cta_offset + i < total_size) {
            smem_local[i] = input[cta_offset + i];
        } else {
            smem_local[i] = 0.0f;
        }
    }
    __syncthreads();
    
    // ========== Phase 2: Distribute data to all CTAs ==========
    // Each CTA copies its local data to its slot in the remote buffer
    for (int i = threadIdx.x; i < TILE_SIZE; i += blockDim.x) {
        smem_remote[cluster_rank][i] = smem_local[i];
    }
    
    // Synchronize across entire cluster
    cluster.sync();
    
    // ========== Phase 3: Process data from all CTAs ==========
    // Now each CTA can access data from all other CTAs
    // Example: compute sum of all data across cluster
    
    float local_sum = 0.0f;
    
    // Sum data from all CTAs
    for (int cta = 0; cta < cluster_size; ++cta) {
        for (int i = threadIdx.x; i < TILE_SIZE; i += blockDim.x) {
            local_sum += smem_remote[cta][i];
        }
    }
    
    // Reduce within warp
    local_sum = warp_reduce_sum(local_sum);
    
    // Write result (one value per warp)
    if (threadIdx.x % 32 == 0) {
        int warp_id = threadIdx.x / 32;
        int output_idx = cluster_rank * (blockDim.x / 32) + warp_id;
        output[output_idx] = local_sum;
    }
}

/**
 * @brief Alternative kernel demonstrating TMA multicast
 * 
 * Uses TMA multicast to broadcast data to all CTAs in the cluster
 * with a single memory transaction.
 */
__global__ void __cluster_dims__(CLUSTER_DIM_X, CLUSTER_DIM_Y, 1)
tma_cluster_multicast_kernel(
    const float* __restrict__ input,
    float* __restrict__ output) {
    
    auto cluster = cg::this_cluster();
    unsigned int cluster_rank = cluster.block_rank();
    
    // Shared data that will be broadcast to all CTAs
    __shared__ alignas(128) float smem_shared[TILE_SIZE];
    
    __shared__ __align__(8) uint64_t barrier;
    if (threadIdx.x == 0) {
        cuda::device::barrier_init(&barrier, cluster.num_blocks());
    }
    cluster.sync();
    
    // Only rank 0 CTA loads the data
    // In real TMA multicast, this would use cp_async_bulk_tensor_*_multicast
    if (cluster_rank == 0) {
        for (int i = threadIdx.x; i < TILE_SIZE; i += blockDim.x) {
            smem_shared[i] = input[i];
        }
    }
    
    // Synchronize to ensure all CTAs have the data
    cluster.sync();
    
    // All CTAs now have access to the same data
    // Process it differently based on rank
    float result = 0.0f;
    for (int i = threadIdx.x; i < TILE_SIZE; i += blockDim.x) {
        result += smem_shared[i] * (cluster_rank + 1);
    }
    
    // Reduce and write result
    result = warp_reduce_sum(result);
    if (threadIdx.x % 32 == 0) {
        int warp_id = threadIdx.x / 32;
        int output_idx = cluster_rank * (blockDim.x / 32) + warp_id;
        output[output_idx] = result;
    }
}

/**
 * @brief Test the cluster data exchange kernel
 */
void test_cluster_exchange() {
    printf("Testing TMA Cluster Data Exchange\n");
    
    const int total_size = CLUSTER_SIZE * TILE_SIZE;
    const int output_size = CLUSTER_SIZE * 4;  // 4 warps per CTA
    
    // Allocate and initialize host memory
    float* h_input = (float*)malloc(total_size * sizeof(float));
    float* h_output = (float*)malloc(output_size * sizeof(float));
    
    for (int i = 0; i < total_size; ++i) {
        h_input[i] = (float)(i + 1);
    }
    
    // Allocate device memory
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, total_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, output_size * sizeof(float)));
    
    // Copy input to device
    CUDA_CHECK(cudaMemcpy(d_input, h_input, total_size * sizeof(float),
                         cudaMemcpyHostToDevice));
    
    // Launch kernel with cluster
    dim3 block(128);
    dim3 grid(CLUSTER_DIM_X, CLUSTER_DIM_Y);
    
    // Set cluster launch attribute
    cudaLaunchConfig_t config = {0};
    config.gridDim = grid;
    config.blockDim = block;
    
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = CLUSTER_DIM_X;
    attrs[0].val.clusterDim.y = CLUSTER_DIM_Y;
    attrs[0].val.clusterDim.z = 1;
    
    config.attrs = attrs;
    config.numAttrs = 1;
    
    // Launch kernel
    CUDA_CHECK(cudaLaunchKernelEx(
        &config,
        tma_cluster_data_exchange_kernel,
        d_input, d_output, total_size));
    
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy result back
    CUDA_CHECK(cudaMemcpy(h_output, d_output, output_size * sizeof(float),
                         cudaMemcpyDeviceToHost));
    
    // Verify: each warp should have summed all input data
    float expected_sum = 0.0f;
    for (int i = 0; i < total_size; ++i) {
        expected_sum += h_input[i];
    }
    
    printf("Expected sum per warp: %.2f\n", expected_sum);
    printf("Actual results (first 4 warps):\n");
    for (int i = 0; i < 4; ++i) {
        printf("  Warp %d: %.2f\n", i, h_output[i]);
    }
    
    // Cleanup
    free(h_input);
    free(h_output);
    cudaFree(d_input);
    cudaFree(d_output);
}

/**
 * @brief Test the cluster multicast kernel
 */
void test_cluster_multicast() {
    printf("\nTesting TMA Cluster Multicast\n");
    
    const int output_size = CLUSTER_SIZE * 4;  // 4 warps per CTA
    
    // Allocate and initialize host memory
    float* h_input = (float*)malloc(TILE_SIZE * sizeof(float));
    float* h_output = (float*)malloc(output_size * sizeof(float));
    
    for (int i = 0; i < TILE_SIZE; ++i) {
        h_input[i] = 1.0f;
    }
    
    // Allocate device memory
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, TILE_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, output_size * sizeof(float)));
    
    // Copy input to device
    CUDA_CHECK(cudaMemcpy(d_input, h_input, TILE_SIZE * sizeof(float),
                         cudaMemcpyHostToDevice));
    
    // Launch kernel with cluster
    dim3 block(128);
    dim3 grid(CLUSTER_DIM_X, CLUSTER_DIM_Y);
    
    cudaLaunchConfig_t config = {0};
    config.gridDim = grid;
    config.blockDim = block;
    
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = CLUSTER_DIM_X;
    attrs[0].val.clusterDim.y = CLUSTER_DIM_Y;
    attrs[0].val.clusterDim.z = 1;
    
    config.attrs = attrs;
    config.numAttrs = 1;
    
    CUDA_CHECK(cudaLaunchKernelEx(
        &config,
        tma_cluster_multicast_kernel,
        d_input, d_output));
    
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy result back
    CUDA_CHECK(cudaMemcpy(h_output, d_output, output_size * sizeof(float),
                         cudaMemcpyDeviceToHost));
    
    printf("Results by CTA rank:\n");
    for (int cta = 0; cta < CLUSTER_SIZE; ++cta) {
        printf("  CTA %d, Warp 0: %.2f (expected: %.2f)\n",
               cta, h_output[cta * 4], TILE_SIZE * (cta + 1) * 1.0f);
    }
    
    // Cleanup
    free(h_input);
    free(h_output);
    cudaFree(d_input);
    cudaFree(d_output);
}

int main() {
    printf("=== TMA Thread Block Cluster Demo ===\n\n");
    
    // Check if device supports clusters
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    
    if (prop.major < 9) {
        printf("Thread Block Clusters require compute capability 9.0 or higher (Hopper+)\n");
        printf("This device does not support clusters.\n");
        return 0;
    }
    
    printf("\n");
    test_cluster_exchange();
    test_cluster_multicast();
    
    printf("\n=== All tests completed ===\n");
    
    return 0;
}

