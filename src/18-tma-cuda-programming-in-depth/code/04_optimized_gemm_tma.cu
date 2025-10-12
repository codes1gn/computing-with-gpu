// File: 04_optimized_gemm_tma.cu
// Description: Optimized GEMM implementation using TMA with double buffering
// Chapter: 18 - TMA CUDA Programming In-Depth

#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda/barrier>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// Error checking macros
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define CU_CHECK(call) \
    do { \
        CUresult err = call; \
        if (err != CUDA_SUCCESS) { \
            const char* errStr; \
            cuGetErrorString(err, &errStr); \
            fprintf(stderr, "CUDA Driver error at %s:%d: %s\n", \
                    __FILE__, __LINE__, errStr); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// GEMM parameters
constexpr int TILE_M = 64;
constexpr int TILE_N = 64;
constexpr int TILE_K = 16;

// TMA 2D load helper
template<typename T>
__device__ __forceinline__ void tma_load_2d(
    T* smem_ptr,
    const CUtensorMap* tensorMap,
    int32_t coord_x,
    int32_t coord_y
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    
    asm volatile (
        "cp.async.bulk.tensor.2d.shared.global"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem_addr),
           "l"(tensorMap),
           "r"(coord_x),
           "r"(coord_y),
           "r"(tensorMap)
        : "memory"
    );
}

// Optimized GEMM kernel with double buffering
// C = A * B
// A: [M, K], B: [K, N], C: [M, N]
__global__ void tmaGemmKernel(
    CUtensorMap* tensorMapA,
    CUtensorMap* tensorMapB,
    float* C,
    int M, int N, int K
) {
    // Double-buffered shared memory
    __shared__ alignas(128) float smem_A[2][TILE_M][TILE_K];
    __shared__ alignas(128) float smem_B[2][TILE_K][TILE_N];
    
    // Register accumulators: each thread computes 4x4 sub-tile
    float acc[4][4] = {0.0f};
    
    // Asynchronous barriers for double buffering
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier[2];
    
    // Initialize barriers
    if (threadIdx.x == 0) {
        init(&barrier[0], blockDim.x);
        init(&barrier[1], blockDim.x);
    }
    __syncthreads();
    
    // Calculate block coordinates
    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x;
    
    // Calculate thread's position within the tile
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    
    // Each thread computes a 4x4 sub-tile
    // Map thread to sub-tile position
    int thread_m = (warp_id / 2) * 16 + (lane_id / 4) * 4;
    int thread_n = (warp_id % 2) * 32 + (lane_id % 4) * 4;
    
    // Calculate number of K tiles
    int num_k_tiles = (K + TILE_K - 1) / TILE_K;
    
    // Pre-load first tile
    if (threadIdx.x == 0) {
        barrier[0].arrive_and_expect_tx(2);  // Expect 2 transfers (A and B)
        tma_load_2d(smem_A[0], tensorMapA, tile_m, 0);
        tma_load_2d(smem_B[0], tensorMapB, 0, tile_n);
    }
    
    // Main loop: iterate over K dimension with double buffering
    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        int curr_buf = k_tile % 2;
        int next_buf = 1 - curr_buf;
        
        // Pre-load next tile (if not last iteration)
        if (k_tile + 1 < num_k_tiles && threadIdx.x == 0) {
            barrier[next_buf].arrive_and_expect_tx(2);
            tma_load_2d(smem_A[next_buf], tensorMapA, tile_m, k_tile + 1);
            tma_load_2d(smem_B[next_buf], tensorMapB, k_tile + 1, tile_n);
        }
        
        // Wait for current tile to be loaded
        barrier[curr_buf].wait();
        
        // Compute: matrix multiplication on current tile
        // Each thread computes a 4x4 sub-tile
        for (int k = 0; k < TILE_K; ++k) {
            // Load A and B values into registers
            float a_reg[4];
            float b_reg[4];
            
            for (int i = 0; i < 4; ++i) {
                a_reg[i] = smem_A[curr_buf][thread_m + i][k];
                b_reg[i] = smem_B[curr_buf][k][thread_n + i];
            }
            
            // Outer product: accumulate into acc
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] += a_reg[i] * b_reg[j];
                }
            }
        }
    }
    
    // Write results back to global memory
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            int global_m = tile_m * TILE_M + thread_m + i;
            int global_n = tile_n * TILE_N + thread_n + j;
            
            if (global_m < M && global_n < N) {
                C[global_m * N + global_n] = acc[i][j];
            }
        }
    }
}

// Create 2D Tensor Map
CUresult createTensorMap2D(
    CUtensorMap* tensorMap,
    void* globalAddress,
    uint64_t dim0, uint64_t dim1,
    uint64_t stride0, uint64_t stride1,
    uint32_t boxDim0, uint32_t boxDim1,
    CUtensorMapDataType dataType,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion
) {
    if (tensorMap == nullptr || globalAddress == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    
    uint64_t globalDim[2] = {dim0, dim1};
    uint64_t globalStrides[2] = {stride0, stride1};
    uint32_t boxDim[2] = {boxDim0, boxDim1};
    uint32_t elementStride[2] = {1, 1};
    
    CUtensorMapInterleave interleave = CU_TENSOR_MAP_INTERLEAVE_NONE;
    CUtensorMapFloatOOBfill oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;
    
    return cuTensorMapEncodeTiled(
        tensorMap,
        dataType,
        2,
        globalAddress,
        globalDim,
        globalStrides,
        boxDim,
        elementStride,
        interleave,
        swizzle,
        l2Promotion,
        oobFill
    );
}

// CPU reference GEMM for verification
void cpuGemm(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

int main(int argc, char** argv) {
    // Matrix dimensions (can be overridden by command line)
    int M = 512;
    int N = 512;
    int K = 512;
    
    if (argc >= 4) {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
        K = atoi(argv[3]);
    }
    
    printf("=== Optimized GEMM with TMA ===\n");
    printf("Matrix dimensions: C[%d,%d] = A[%d,%d] * B[%d,%d]\n", M, N, M, K, K, N);
    printf("Tile size: [%d, %d, %d]\n", TILE_M, TILE_N, TILE_K);
    printf("Using double buffering pipeline\n\n");
    
    // Initialize CUDA Driver API
    CU_CHECK(cuInit(0));
    
    // Allocate host memory
    float* h_A = new float[M * K];
    float* h_B = new float[K * N];
    float* h_C = new float[M * N];
    float* h_C_ref = new float[M * N];
    
    // Initialize matrices
    for (int i = 0; i < M * K; ++i) {
        h_A[i] = (float)(rand() % 100) / 100.0f;
    }
    for (int i = 0; i < K * N; ++i) {
        h_B[i] = (float)(rand() % 100) / 100.0f;
    }
    
    // Compute reference result on CPU
    printf("Computing reference result on CPU...\n");
    cpuGemm(h_A, h_B, h_C_ref, M, N, K);
    printf("✓ CPU reference computed\n");
    
    // Allocate device memory
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));
    
    // Copy input matrices to device
    CUDA_CHECK(cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice));
    
    // Create Tensor Maps
    CUtensorMap tensorMapA, tensorMapB;
    
    // Tensor Map for A: [M, K]
    CU_CHECK(createTensorMap2D(
        &tensorMapA,
        d_A,
        M, K,
        K * sizeof(float),
        sizeof(float),
        TILE_M, TILE_K,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B
    ));
    
    // Tensor Map for B: [K, N]
    CU_CHECK(createTensorMap2D(
        &tensorMapB,
        d_B,
        K, N,
        N * sizeof(float),
        sizeof(float),
        TILE_K, TILE_N,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B
    ));
    
    printf("✓ Tensor Maps created\n");
    
    // Copy Tensor Maps to device
    CUtensorMap *d_tensorMapA, *d_tensorMapB;
    CUDA_CHECK(cudaMalloc(&d_tensorMapA, sizeof(CUtensorMap)));
    CUDA_CHECK(cudaMalloc(&d_tensorMapB, sizeof(CUtensorMap)));
    CUDA_CHECK(cudaMemcpy(d_tensorMapA, &tensorMapA, sizeof(CUtensorMap), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tensorMapB, &tensorMapB, sizeof(CUtensorMap), cudaMemcpyHostToDevice));
    
    // Launch kernel
    dim3 block(256);
    dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
    
    printf("Launching kernel with grid (%d, %d) and block (%d)\n", grid.x, grid.y, block.x);
    
    // Create events for timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    // Warm-up
    tmaGemmKernel<<<grid, block>>>(d_tensorMapA, d_tensorMapB, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Timed runs
    const int num_runs = 10;
    CUDA_CHECK(cudaEventRecord(start));
    for (int run = 0; run < num_runs; ++run) {
        tmaGemmKernel<<<grid, block>>>(d_tensorMapA, d_tensorMapB, d_C, M, N, K);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    float avg_time = milliseconds / num_runs;
    
    printf("✓ Kernel executed successfully\n");
    printf("Average execution time: %.3f ms\n", avg_time);
    
    // Calculate performance
    float flops = 2.0f * M * N * K;
    float gflops = (flops / (avg_time / 1000.0f)) / 1e9f;
    float tflops = gflops / 1000.0f;
    
    printf("Performance: %.2f GFLOPS (%.3f TFLOPS)\n", gflops, tflops);
    printf("Efficiency: %.2f%% of H100 FP32 peak\n", (tflops / 67.0f) * 100.0f);
    
    // Copy result back
    CUDA_CHECK(cudaMemcpy(h_C, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Verify results
    printf("\nVerifying results...\n");
    bool correct = true;
    int num_errors = 0;
    float max_error = 0.0f;
    float avg_error = 0.0f;
    
    for (int i = 0; i < M * N; ++i) {
        float error = fabsf(h_C[i] - h_C_ref[i]);
        avg_error += error;
        if (error > 1e-2f) {  // Relaxed tolerance for FP32 accumulation
            if (num_errors < 5) {
                printf("Mismatch at %d: expected %f, got %f (error: %f)\n",
                       i, h_C_ref[i], h_C[i], error);
            }
            num_errors++;
            correct = false;
            max_error = fmaxf(max_error, error);
        }
    }
    
    avg_error /= (M * N);
    
    if (correct) {
        printf("✓ GEMM verification passed!\n");
        printf("Average error: %.6f\n", avg_error);
    } else {
        printf("✗ GEMM verification failed! %d mismatches\n", num_errors);
        printf("Maximum error: %f\n", max_error);
        printf("Average error: %f\n", avg_error);
    }
    
    // Cleanup
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    delete[] h_C_ref;
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_tensorMapA));
    CUDA_CHECK(cudaFree(d_tensorMapB));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return correct ? 0 : 1;
}

