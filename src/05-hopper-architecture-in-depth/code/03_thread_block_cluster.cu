/**
 * @file 03_thread_block_cluster.cu
 * @brief Demonstrate Thread Block Cluster and Distributed Shared Memory
 * 
 * This program shows how to use Hopper's Thread Block Cluster feature
 * and Distributed Shared Memory for cross-CTA communication.
 * 
 * Compile: nvcc -arch=sm_90 -std=c++17 -o cluster_demo 03_thread_block_cluster.cu
 * Run: ./cluster_demo
 * 
 * Reference: CUDA C++ Programming Guide - Thread Block Clusters
 */

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>

namespace cg = cooperative_groups;

// Problem size
#define ARRAY_SIZE 1024
#define BLOCK_SIZE 256
#define CLUSTER_SIZE 4  // Number of CTAs in a cluster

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
 * @brief Traditional kernel without cluster (baseline)
 */
__global__ void traditional_kernel(float *input, float *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // Simple computation
        output[idx] = input[idx] * 2.0f + 1.0f;
    }
}

/**
 * @brief Cluster-based kernel with Distributed Shared Memory
 * 
 * This kernel demonstrates:
 * 1. Thread Block Cluster configuration
 * 2. Distributed Shared Memory access
 * 3. Cross-CTA communication
 */
__global__ void __cluster_dims__(CLUSTER_SIZE, 1, 1) 
cluster_kernel(float *input, float *output, int n) {
    // Declare Distributed Shared Memory
    __shared__ __cluster__ float dsmem[BLOCK_SIZE];
    
    // Get cluster information
    cg::cluster_group cluster = cg::this_cluster();
    unsigned int cluster_rank = cluster.thread_rank();
    unsigned int cluster_size = cluster.size();
    unsigned int num_blocks = cluster.num_blocks();
    dim3 block_rank = cluster.block_rank();
    
    // Calculate global thread index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data into local shared memory
    if (idx < n) {
        dsmem[threadIdx.x] = input[idx];
    } else {
        dsmem[threadIdx.x] = 0.0f;
    }
    
    // Synchronize within cluster
    cluster.sync();
    
    // Access data from neighboring CTA's shared memory
    float neighbor_value = 0.0f;
    if (num_blocks > 1) {
        // Calculate neighbor CTA rank (circular)
        unsigned int neighbor_cta = (block_rank.x + 1) % num_blocks;
        
        // Access neighbor's distributed shared memory
        float *neighbor_smem = cluster.map_shared_rank(&dsmem[0], neighbor_cta);
        
        // Read from neighbor (same thread index)
        if (threadIdx.x < BLOCK_SIZE) {
            neighbor_value = neighbor_smem[threadIdx.x];
        }
    }
    
    // Synchronize again before writing output
    cluster.sync();
    
    // Compute output using both local and neighbor data
    if (idx < n) {
        output[idx] = dsmem[threadIdx.x] * 2.0f + neighbor_value * 0.5f;
    }
}

/**
 * @brief Cluster-based reduction kernel
 * 
 * Demonstrates cluster-wide reduction using distributed shared memory
 */
__global__ void __cluster_dims__(CLUSTER_SIZE, 1, 1)
cluster_reduction(float *input, float *output, int n) {
    __shared__ __cluster__ float dsmem[BLOCK_SIZE];
    __shared__ float local_sum;
    
    cg::cluster_group cluster = cg::this_cluster();
    unsigned int num_blocks = cluster.num_blocks();
    dim3 block_rank = cluster.block_rank();
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data
    float value = (idx < n) ? input[idx] : 0.0f;
    dsmem[threadIdx.x] = value;
    
    // Local block reduction
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            dsmem[threadIdx.x] += dsmem[threadIdx.x + stride];
        }
        __syncthreads();
    }
    
    // Store local block sum
    if (threadIdx.x == 0) {
        local_sum = dsmem[0];
    }
    __syncthreads();
    
    // Cluster-wide reduction
    cluster.sync();
    
    float cluster_sum = local_sum;
    if (threadIdx.x == 0) {
        // Accumulate from all CTAs in cluster
        for (unsigned int i = 0; i < num_blocks; i++) {
            if (i != block_rank.x) {
                float *neighbor_smem = cluster.map_shared_rank(&local_sum, i);
                cluster_sum += *neighbor_smem;
            }
        }
        
        // Write cluster sum (one per cluster)
        if (block_rank.x == 0) {
            output[blockIdx.x / num_blocks] = cluster_sum;
        }
    }
}

/**
 * @brief Print cluster information
 */
void print_cluster_info() {
    int device;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    printf("=================================================================\n");
    printf("           Thread Block Cluster Demo\n");
    printf("=================================================================\n");
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    
    if (prop.major >= 9) {
        printf("✓ Thread Block Cluster: Supported\n");
        printf("✓ Distributed Shared Memory: Supported\n");
        printf("  Cluster Size: %d CTAs\n", CLUSTER_SIZE);
        printf("  Block Size: %d threads\n", BLOCK_SIZE);
    } else {
        printf("✗ Thread Block Cluster: Not supported (requires sm_90+)\n");
        printf("  This demo will not run correctly on this GPU.\n");
    }
    printf("\n");
}

/**
 * @brief Main function
 */
int main(int argc, char **argv) {
    print_cluster_info();
    
    // Check if cluster is supported
    int device;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    if (prop.major < 9) {
        printf("Exiting: Hopper GPU (sm_90+) required for this demo.\n");
        return EXIT_SUCCESS;
    }
    
    // Allocate host memory
    float *h_input = (float*)malloc(ARRAY_SIZE * sizeof(float));
    float *h_output_traditional = (float*)malloc(ARRAY_SIZE * sizeof(float));
    float *h_output_cluster = (float*)malloc(ARRAY_SIZE * sizeof(float));
    
    // Initialize input
    printf("Initializing data...\n");
    for (int i = 0; i < ARRAY_SIZE; i++) {
        h_input[i] = (float)i;
    }
    
    // Allocate device memory
    float *d_input, *d_output_traditional, *d_output_cluster;
    CUDA_CHECK(cudaMalloc(&d_input, ARRAY_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output_traditional, ARRAY_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output_cluster, ARRAY_SIZE * sizeof(float)));
    
    // Copy input to device
    CUDA_CHECK(cudaMemcpy(d_input, h_input, ARRAY_SIZE * sizeof(float), 
                          cudaMemcpyHostToDevice));
    
    // Launch traditional kernel
    printf("Running traditional kernel...\n");
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim((ARRAY_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    traditional_kernel<<<gridDim, blockDim>>>(d_input, d_output_traditional, ARRAY_SIZE);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float traditional_time;
    CUDA_CHECK(cudaEventElapsedTime(&traditional_time, start, stop));
    printf("Traditional kernel time: %.3f ms\n\n", traditional_time);
    
    // Launch cluster kernel
    printf("Running cluster kernel...\n");
    
    // Configure cluster launch
    cudaLaunchConfig_t config = {0};
    config.gridDim = gridDim;
    config.blockDim = blockDim;
    
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = CLUSTER_SIZE;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    
    config.attrs = attrs;
    config.numAttrs = 1;
    
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaLaunchKernelEx(&config, cluster_kernel, d_input, d_output_cluster, ARRAY_SIZE));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float cluster_time;
    CUDA_CHECK(cudaEventElapsedTime(&cluster_time, start, stop));
    printf("Cluster kernel time: %.3f ms\n\n", cluster_time);
    
    // Copy results back
    CUDA_CHECK(cudaMemcpy(h_output_traditional, d_output_traditional, 
                          ARRAY_SIZE * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_output_cluster, d_output_cluster, 
                          ARRAY_SIZE * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Verify results (first few elements)
    printf("Sample results (first 10 elements):\n");
    printf("Index | Input    | Traditional | Cluster\n");
    printf("------|----------|-------------|----------\n");
    for (int i = 0; i < 10; i++) {
        printf("%5d | %8.2f | %11.2f | %8.2f\n", 
               i, h_input[i], h_output_traditional[i], h_output_cluster[i]);
    }
    printf("\n");
    
    // Cleanup
    free(h_input);
    free(h_output_traditional);
    free(h_output_cluster);
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output_traditional));
    CUDA_CHECK(cudaFree(d_output_cluster));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    printf("=================================================================\n");
    printf("Demo completed successfully!\n");
    printf("=================================================================\n");
    
    return EXIT_SUCCESS;
}

