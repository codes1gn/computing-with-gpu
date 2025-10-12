/**
 * @file 01_tma_multistage_pipeline.cu
 * @brief Multi-stage TMA pipeline demonstration
 * 
 * This example demonstrates a 3-stage pipeline using TMA for data loading.
 * The pipeline overlaps memory loading, computation, and storage to maximize
 * hardware utilization and hide memory latency.
 * 
 * Key concepts:
 * - Multi-stage buffering (3 stages)
 * - Asynchronous barrier synchronization
 * - Pipeline ramp-up and ramp-down
 * - Overlapping load, compute, and store operations
 */

#include <cuda_runtime.h>
#include <cuda/barrier>
#include <cuda/pipeline>
#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// Tile dimensions
constexpr int TILE_M = 128;
constexpr int TILE_N = 128;
constexpr int TILE_K = 64;
constexpr int NUM_STAGES = 3;

/**
 * @brief Simple computation kernel for demonstration
 * Performs element-wise operations on the loaded data
 */
__device__ void compute_tile(
    const half* __restrict__ smem_a,
    const half* __restrict__ smem_b,
    float* __restrict__ acc,
    int tile_size) {
    
    // Simple element-wise multiply-add for demonstration
    // In real applications, this would be matrix multiplication using Tensor Cores
    for (int i = threadIdx.x; i < tile_size; i += blockDim.x) {
        float a_val = __half2float(smem_a[i]);
        float b_val = __half2float(smem_b[i]);
        acc[i] += a_val * b_val;
    }
}

/**
 * @brief 3-stage TMA pipeline kernel
 * 
 * This kernel demonstrates the core concepts of multi-stage pipelining:
 * 1. Ramp-up: Pre-load the first (NUM_STAGES-1) tiles
 * 2. Steady state: For each iteration, wait for data, compute, and issue next load
 * 3. Ramp-down: Process remaining tiles in the pipeline
 * 
 * @param input_a Input tensor A
 * @param input_b Input tensor B
 * @param output Output tensor
 * @param num_tiles Number of tiles to process
 */
__global__ void tma_multistage_pipeline_kernel(
    const half* __restrict__ input_a,
    const half* __restrict__ input_b,
    float* __restrict__ output,
    int num_tiles) {
    
    // Allocate shared memory for NUM_STAGES buffers
    __shared__ alignas(128) half smem_a[NUM_STAGES][TILE_M * TILE_K];
    __shared__ alignas(128) half smem_b[NUM_STAGES][TILE_N * TILE_K];
    
    // Accumulator in shared memory
    __shared__ float smem_acc[TILE_M * TILE_N];
    
    // Barriers for each stage
    __shared__ __align__(8) uint64_t barriers[NUM_STAGES];
    
    // Initialize barriers
    if (threadIdx.x == 0) {
        for (int i = 0; i < NUM_STAGES; ++i) {
            // Initialize barrier with arrival count of 1
            cuda::device::barrier_init(&barriers[i], 1);
        }
    }
    __syncthreads();
    
    // Initialize accumulator
    for (int i = threadIdx.x; i < TILE_M * TILE_N; i += blockDim.x) {
        smem_acc[i] = 0.0f;
    }
    __syncthreads();
    
    // ========== PIPELINE RAMP-UP ==========
    // Pre-load the first (NUM_STAGES - 1) tiles
    if (threadIdx.x == 0) {
        for (int stage = 0; stage < NUM_STAGES - 1 && stage < num_tiles; ++stage) {
            int tile_idx = stage;
            int stage_idx = stage % NUM_STAGES;
            
            // Calculate expected bytes for this stage
            uint32_t expected_bytes = 
                TILE_M * TILE_K * sizeof(half) +
                TILE_N * TILE_K * sizeof(half);
            
            // Arrive at barrier with expected transaction bytes
            cuda::device::barrier_arrive_tx(&barriers[stage_idx], 1, expected_bytes);
            
            // Issue async memcpy (simulating TMA load)
            // In real TMA code, this would be cp_async_bulk_tensor_*
            const half* src_a = input_a + tile_idx * TILE_M * TILE_K;
            const half* src_b = input_b + tile_idx * TILE_N * TILE_K;
            
            cuda::memcpy_async(
                smem_a[stage_idx], src_a, 
                TILE_M * TILE_K * sizeof(half),
                barriers[stage_idx]);
            
            cuda::memcpy_async(
                smem_b[stage_idx], src_b,
                TILE_N * TILE_K * sizeof(half),
                barriers[stage_idx]);
        }
    }
    
    // ========== PIPELINE STEADY STATE ==========
    // Main loop: process all tiles with full pipeline
    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        int stage_idx = tile_idx % NUM_STAGES;
        int next_tile_idx = tile_idx + NUM_STAGES - 1;
        int next_stage_idx = next_tile_idx % NUM_STAGES;
        
        // Wait for current stage data to arrive
        cuda::device::barrier_wait(&barriers[stage_idx]);
        
        // If there are more tiles to load, issue the next load
        if (threadIdx.x == 0 && next_tile_idx < num_tiles) {
            // Reset barrier for next use
            uint32_t expected_bytes = 
                TILE_M * TILE_K * sizeof(half) +
                TILE_N * TILE_K * sizeof(half);
            
            cuda::device::barrier_arrive_tx(&barriers[next_stage_idx], 1, expected_bytes);
            
            // Issue async load for next tile
            const half* src_a = input_a + next_tile_idx * TILE_M * TILE_K;
            const half* src_b = input_b + next_tile_idx * TILE_N * TILE_K;
            
            cuda::memcpy_async(
                smem_a[next_stage_idx], src_a,
                TILE_M * TILE_K * sizeof(half),
                barriers[next_stage_idx]);
            
            cuda::memcpy_async(
                smem_b[next_stage_idx], src_b,
                TILE_N * TILE_K * sizeof(half),
                barriers[next_stage_idx]);
        }
        
        // Compute on current stage data
        compute_tile(
            smem_a[stage_idx],
            smem_b[stage_idx],
            smem_acc,
            TILE_M * TILE_K);
        
        // Synchronize before next iteration
        __syncthreads();
    }
    
    // ========== PIPELINE RAMP-DOWN ==========
    // All tiles processed, write results back to global memory
    for (int i = threadIdx.x; i < TILE_M * TILE_N; i += blockDim.x) {
        output[blockIdx.x * TILE_M * TILE_N + i] = smem_acc[i];
    }
}

/**
 * @brief Host function to run the pipeline kernel
 */
void run_multistage_pipeline(int num_tiles) {
    printf("Running %d-stage TMA pipeline with %d tiles\n", NUM_STAGES, num_tiles);
    
    // Allocate host memory
    size_t size_a = num_tiles * TILE_M * TILE_K * sizeof(half);
    size_t size_b = num_tiles * TILE_N * TILE_K * sizeof(half);
    size_t size_out = TILE_M * TILE_N * sizeof(float);
    
    half* h_a = (half*)malloc(size_a);
    half* h_b = (half*)malloc(size_b);
    float* h_out = (float*)malloc(size_out);
    
    // Initialize input data
    for (size_t i = 0; i < num_tiles * TILE_M * TILE_K; ++i) {
        h_a[i] = __float2half(1.0f);
    }
    for (size_t i = 0; i < num_tiles * TILE_N * TILE_K; ++i) {
        h_b[i] = __float2half(2.0f);
    }
    
    // Allocate device memory
    half *d_a, *d_b;
    float *d_out;
    CUDA_CHECK(cudaMalloc(&d_a, size_a));
    CUDA_CHECK(cudaMalloc(&d_b, size_b));
    CUDA_CHECK(cudaMalloc(&d_out, size_out));
    
    // Copy data to device
    CUDA_CHECK(cudaMemcpy(d_a, h_a, size_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, size_b, cudaMemcpyHostToDevice));
    
    // Launch kernel
    dim3 block(128);
    dim3 grid(1);
    
    // Warm-up
    tma_multistage_pipeline_kernel<<<grid, block>>>(d_a, d_b, d_out, num_tiles);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Timed run
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    tma_multistage_pipeline_kernel<<<grid, block>>>(d_a, d_b, d_out, num_tiles);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    // Copy result back
    CUDA_CHECK(cudaMemcpy(h_out, d_out, size_out, cudaMemcpyDeviceToHost));
    
    // Verify result
    float expected = num_tiles * 2.0f;  // Each tile contributes 1.0 * 2.0
    bool correct = true;
    for (int i = 0; i < 10; ++i) {  // Check first 10 elements
        if (fabs(h_out[i] - expected) > 0.01f) {
            printf("Verification failed at index %d: expected %f, got %f\n",
                   i, expected, h_out[i]);
            correct = false;
            break;
        }
    }
    
    if (correct) {
        printf("✓ Verification passed!\n");
    }
    
    printf("Execution time: %.3f ms\n", milliseconds);
    
    // Cleanup
    free(h_a);
    free(h_b);
    free(h_out);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int main() {
    printf("=== TMA Multi-Stage Pipeline Demo ===\n\n");
    
    // Test with different numbers of tiles
    run_multistage_pipeline(10);
    printf("\n");
    run_multistage_pipeline(100);
    
    return 0;
}

