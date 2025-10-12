/**
 * @file 01_baseline_tma.cu
 * @brief Baseline TMA implementation for matrix multiplication
 * 
 * This example demonstrates a basic TMA implementation without optimizations.
 * It serves as a starting point for understanding TMA performance characteristics.
 * 
 * Key features:
 * - Single buffer (no pipelining)
 * - Basic TMA usage with async barriers
 * - Simple compute pattern
 * 
 * Expected performance: ~16 TFLOPS on H100
 */

#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>

// Tile dimensions
constexpr int TILE_M = 128;
constexpr int TILE_N = 128;
constexpr int TILE_K = 32;
constexpr int THREADS_PER_BLOCK = 256;

/**
 * Baseline TMA matrix multiplication kernel
 * C = A * B where A is MxK, B is KxN, C is MxN
 */
__global__ void matmulTMABaseline(
    const CUtensorMap* tma_desc_A,
    const CUtensorMap* tma_desc_B,
    float* C,
    int M, int N, int K
) {
    // Single buffer shared memory
    __shared__ float smem_A[TILE_M][TILE_K];
    __shared__ float smem_B[TILE_K][TILE_N];
    
    // Async barrier for TMA synchronization
    __shared__ __align__(8) uint64_t barrier;
    
    // Accumulator for this thread's result
    float acc = 0.0f;
    
    // Thread and block indices
    int tid = threadIdx.x;
    int m = blockIdx.y * TILE_M + tid / TILE_N;
    int n = blockIdx.x * TILE_N + tid % TILE_N;
    
    // Initialize barrier (only thread 0)
    if (tid == 0) {
        asm volatile(
            "mbarrier.init.shared.b64 [%0], %1;"
            :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&barrier))),
               "r"(1)  // Expected arrival count
        );
    }
    __syncthreads();
    
    // Main loop: iterate over K dimension in tiles
    for (int k_tile = 0; k_tile < K; k_tile += TILE_K) {
        // Thread 0 initiates TMA load
        if (tid == 0) {
            // Set expected transaction bytes
            size_t tx_bytes = TILE_M * TILE_K * sizeof(float) + 
                             TILE_K * TILE_N * sizeof(float);
            
            asm volatile(
                "mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&barrier))),
                   "r"(tx_bytes)
            );
            
            // Load A tile [blockIdx.y * TILE_M : (blockIdx.y+1) * TILE_M, 
            //              k_tile : k_tile + TILE_K]
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                " [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem_A))),
                  "l"(tma_desc_A),
                  "r"(blockIdx.y * TILE_M),
                  "r"(k_tile),
                  "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&barrier)))
                : "memory"
            );
            
            // Load B tile [k_tile : k_tile + TILE_K,
            //              blockIdx.x * TILE_N : (blockIdx.x+1) * TILE_N]
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                " [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem_B))),
                  "l"(tma_desc_B),
                  "r"(k_tile),
                  "r"(blockIdx.x * TILE_N),
                  "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&barrier)))
                : "memory"
            );
        }
        
        // All threads wait for TMA to complete
        asm volatile(
            "{\n"
            "  .reg .pred p;\n"
            "  mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
            "}\n"
            :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&barrier))),
               "r"((k_tile / TILE_K) % 2)  // Parity for barrier reuse
        );
        
        // Compute: Each thread computes one element of C
        int local_m = tid / TILE_N;
        int local_n = tid % TILE_N;
        
        if (local_m < TILE_M && local_n < TILE_N) {
            for (int k = 0; k < TILE_K; k++) {
                acc += smem_A[local_m][k] * smem_B[k][local_n];
            }
        }
        
        // Synchronize before next iteration
        __syncthreads();
    }
    
    // Write result to global memory
    if (m < M && n < N) {
        C[m * N + n] = acc;
    }
}

/**
 * Create TMA descriptor for a 2D tensor
 */
CUtensorMap createTMADescriptor(
    void* global_address,
    uint64_t dim_x,
    uint64_t dim_y,
    uint32_t box_dim_x,
    uint32_t box_dim_y
) {
    CUtensorMap tensor_map;
    
    uint64_t global_dims[2] = {dim_x, dim_y};
    uint64_t global_strides[1] = {dim_x * sizeof(float)};
    uint32_t box_dims[2] = {box_dim_x, box_dim_y};
    uint32_t elem_strides[2] = {1, 1};
    
    CUresult result = cuTensorMapEncodeTiled(
        &tensor_map,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        2,  // rank
        global_address,
        global_dims,
        global_strides,
        box_dims,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,  // No swizzle in baseline
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    
    if (result != CUDA_SUCCESS) {
        fprintf(stderr, "Failed to create TMA descriptor\n");
        exit(1);
    }
    
    return tensor_map;
}

/**
 * Initialize matrix with random values
 */
void initMatrix(float* matrix, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) {
        matrix[i] = (float)(rand() % 100) / 100.0f;
    }
}

/**
 * Verify result against CPU computation
 */
bool verifyResult(const float* C, const float* C_ref, int M, int N, float epsilon = 1e-3) {
    for (int i = 0; i < M * N; i++) {
        if (fabs(C[i] - C_ref[i]) > epsilon) {
            printf("Mismatch at index %d: GPU = %f, CPU = %f\n", i, C[i], C_ref[i]);
            return false;
        }
    }
    return true;
}

/**
 * CPU reference implementation
 */
void matmulCPU(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

int main(int argc, char** argv) {
    // Matrix dimensions
    int M = 4096;
    int N = 4096;
    int K = 4096;
    
    printf("Matrix Multiplication: C(%dx%d) = A(%dx%d) * B(%dx%d)\n", M, N, M, K, K, N);
    printf("Baseline TMA Implementation (No Optimizations)\n\n");
    
    // Allocate host memory
    float *h_A = (float*)malloc(M * K * sizeof(float));
    float *h_B = (float*)malloc(K * N * sizeof(float));
    float *h_C = (float*)malloc(M * N * sizeof(float));
    float *h_C_ref = (float*)malloc(M * N * sizeof(float));
    
    // Initialize matrices
    initMatrix(h_A, M, K);
    initMatrix(h_B, K, N);
    
    // Allocate device memory
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * K * sizeof(float));
    cudaMalloc(&d_B, K * N * sizeof(float));
    cudaMalloc(&d_C, M * N * sizeof(float));
    
    // Copy data to device
    cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice);
    
    // Create TMA descriptors
    CUtensorMap tma_desc_A = createTMADescriptor(d_A, K, M, TILE_K, TILE_M);
    CUtensorMap tma_desc_B = createTMADescriptor(d_B, N, K, TILE_N, TILE_K);
    
    // Copy descriptors to device
    CUtensorMap *d_tma_desc_A, *d_tma_desc_B;
    cudaMalloc(&d_tma_desc_A, sizeof(CUtensorMap));
    cudaMalloc(&d_tma_desc_B, sizeof(CUtensorMap));
    cudaMemcpy(d_tma_desc_A, &tma_desc_A, sizeof(CUtensorMap), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tma_desc_B, &tma_desc_B, sizeof(CUtensorMap), cudaMemcpyHostToDevice);
    
    // Launch kernel
    dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
    dim3 block(THREADS_PER_BLOCK);
    
    // Warm-up
    matmulTMABaseline<<<grid, block>>>(d_tma_desc_A, d_tma_desc_B, d_C, M, N, K);
    cudaDeviceSynchronize();
    
    // Timed execution
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    const int num_runs = 10;
    cudaEventRecord(start);
    for (int i = 0; i < num_runs; i++) {
        matmulTMABaseline<<<grid, block>>>(d_tma_desc_A, d_tma_desc_B, d_C, M, N, K);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    float avg_time = milliseconds / num_runs;
    
    // Calculate performance metrics
    double flops = 2.0 * M * N * K;
    double gflops = (flops / 1e9) / (avg_time / 1000.0);
    
    printf("Performance Results:\n");
    printf("  Average time: %.3f ms\n", avg_time);
    printf("  Performance: %.2f GFLOPS\n", gflops);
    printf("  Expected: ~16 TFLOPS on H100\n\n");
    
    // Copy result back
    cudaMemcpy(h_C, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    
    // Verify (on a smaller subset for speed)
    printf("Verifying result...\n");
    int verify_size = 512;
    matmulCPU(h_A, h_B, h_C_ref, verify_size, verify_size, verify_size);
    bool correct = verifyResult(h_C, h_C_ref, verify_size, verify_size);
    printf("Verification: %s\n", correct ? "PASSED" : "FAILED");
    
    // Cleanup
    free(h_A);
    free(h_B);
    free(h_C);
    free(h_C_ref);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFree(d_tma_desc_A);
    cudaFree(d_tma_desc_B);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return 0;
}

