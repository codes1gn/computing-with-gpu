/**
 * @file 02_tensor_core_wmma.cu
 * @brief Demonstrate Tensor Core usage with WMMA API for matrix multiplication
 * 
 * This program shows how to use Hopper's 4th generation Tensor Cores
 * for matrix multiplication using the WMMA (Warp Matrix Multiply-Accumulate) API.
 * It compares FP16 and FP32 implementations.
 * 
 * Compile: nvcc -arch=sm_90 -o tensor_core_wmma 02_tensor_core_wmma.cu
 * Run: ./tensor_core_wmma
 * 
 * Reference: CUDA C++ Programming Guide - WMMA API
 */

#include <cuda_runtime.h>
#include <mma.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_fp16.h>

using namespace nvcuda;

// Matrix dimensions
#define M 4096
#define N 4096
#define K 4096

// WMMA tile dimensions
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

// Block dimensions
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
 * @brief Initialize matrix with random values
 */
void init_matrix_fp16(half *matrix, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) {
        matrix[i] = __float2half((float)rand() / RAND_MAX);
    }
}

void init_matrix_fp32(float *matrix, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) {
        matrix[i] = (float)rand() / RAND_MAX;
    }
}

/**
 * @brief WMMA-based matrix multiplication kernel (FP16)
 * 
 * Computes C = A * B using Tensor Cores
 * A: M x K (row-major)
 * B: K x N (col-major for better performance)
 * C: M x N (row-major)
 */
__global__ void wmma_gemm_fp16(half *A, half *B, float *C, int M, int N, int K) {
    // Declare WMMA fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    
    // Calculate warp and lane IDs
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int warpN = (blockIdx.y * blockDim.y + threadIdx.y);
    
    // Initialize accumulator to zero
    wmma::fill_fragment(c_frag, 0.0f);
    
    // Compute matrix multiplication
    for (int i = 0; i < K; i += WMMA_K) {
        int aRow = warpM * WMMA_M;
        int aCol = i;
        int bRow = i;
        int bCol = warpN * WMMA_N;
        
        // Bounds checking
        if (aRow < M && aCol < K && bRow < K && bCol < N) {
            // Load matrices from global memory to fragments
            wmma::load_matrix_sync(a_frag, A + aRow * K + aCol, K);
            wmma::load_matrix_sync(b_frag, B + bRow + bCol * K, K);
            
            // Perform matrix multiply-accumulate
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
    }
    
    // Store result
    int cRow = warpM * WMMA_M;
    int cCol = warpN * WMMA_N;
    
    if (cRow < M && cCol < N) {
        wmma::store_matrix_sync(C + cRow * N + cCol, c_frag, N, wmma::mem_row_major);
    }
}

/**
 * @brief Naive matrix multiplication kernel (FP32) for comparison
 */
__global__ void naive_gemm_fp32(float *A, float *B, float *C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int i = 0; i < K; i++) {
            sum += A[row * K + i] * B[i * N + col];
        }
        C[row * N + col] = sum;
    }
}

/**
 * @brief Verify results
 */
bool verify_results(float *C_wmma, float *C_naive, int M, int N, float tolerance = 1e-2) {
    for (int i = 0; i < M * N; i++) {
        float diff = fabs(C_wmma[i] - C_naive[i]);
        if (diff > tolerance) {
            printf("Mismatch at index %d: WMMA=%.6f, Naive=%.6f, Diff=%.6f\n",
                   i, C_wmma[i], C_naive[i], diff);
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
    printf("           Tensor Core WMMA Matrix Multiplication Demo\n");
    printf("=================================================================\n");
    printf("Matrix dimensions: M=%d, N=%d, K=%d\n", M, N, K);
    printf("WMMA tile size: %dx%dx%d\n", WMMA_M, WMMA_N, WMMA_K);
    printf("\n");
    
    // Check device capability
    int device;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    
    if (prop.major < 9) {
        printf("Warning: This code is optimized for Hopper (sm_90) or newer.\n");
        printf("         Running on older architecture may have limited performance.\n");
    }
    printf("\n");
    
    // Allocate host memory
    half *h_A = (half*)malloc(M * K * sizeof(half));
    half *h_B = (half*)malloc(K * N * sizeof(half));
    float *h_C_wmma = (float*)malloc(M * N * sizeof(float));
    float *h_C_naive = (float*)malloc(M * N * sizeof(float));
    
    // Initialize matrices
    printf("Initializing matrices...\n");
    srand(42);
    init_matrix_fp16(h_A, M, K);
    init_matrix_fp16(h_B, K, N);
    
    // Allocate device memory
    half *d_A, *d_B;
    float *d_C_wmma, *d_C_naive;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C_wmma, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C_naive, M * N * sizeof(float)));
    
    // Copy data to device
    CUDA_CHECK(cudaMemcpy(d_A, h_A, M * K * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, K * N * sizeof(half), cudaMemcpyHostToDevice));
    
    // Configure kernel launch parameters
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim((M * N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    // Warm-up
    wmma_gemm_fp16<<<gridDim, blockDim>>>(d_A, d_B, d_C_wmma, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark WMMA kernel
    printf("Running WMMA kernel (FP16 Tensor Core)...\n");
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    wmma_gemm_fp16<<<gridDim, blockDim>>>(d_A, d_B, d_C_wmma, M, N, K);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float wmma_time;
    CUDA_CHECK(cudaEventElapsedTime(&wmma_time, start, stop));
    
    // Calculate performance
    double flops = 2.0 * M * N * K;
    double wmma_tflops = (flops / (wmma_time / 1000.0)) / 1e12;
    
    printf("WMMA Time: %.3f ms\n", wmma_time);
    printf("WMMA Performance: %.2f TFLOPS\n", wmma_tflops);
    printf("\n");
    
    // Copy result back
    CUDA_CHECK(cudaMemcpy(h_C_wmma, d_C_wmma, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    
    // For small matrices, verify correctness with naive implementation
    if (M <= 1024 && N <= 1024 && K <= 1024) {
        printf("Running naive kernel for verification...\n");
        dim3 naiveBlockDim(16, 16);
        dim3 naiveGridDim((N + 15) / 16, (M + 15) / 16);
        
        // Convert to FP32 for naive kernel
        float *h_A_fp32 = (float*)malloc(M * K * sizeof(float));
        float *h_B_fp32 = (float*)malloc(K * N * sizeof(float));
        for (int i = 0; i < M * K; i++) h_A_fp32[i] = __half2float(h_A[i]);
        for (int i = 0; i < K * N; i++) h_B_fp32[i] = __half2float(h_B[i]);
        
        float *d_A_fp32, *d_B_fp32;
        CUDA_CHECK(cudaMalloc(&d_A_fp32, M * K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_B_fp32, K * N * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_A_fp32, h_A_fp32, M * K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B_fp32, h_B_fp32, K * N * sizeof(float), cudaMemcpyHostToDevice));
        
        naive_gemm_fp32<<<naiveGridDim, naiveBlockDim>>>(d_A_fp32, d_B_fp32, d_C_naive, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_C_naive, d_C_naive, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        
        // Verify
        printf("Verifying results...\n");
        if (verify_results(h_C_wmma, h_C_naive, M, N)) {
            printf("✓ Results verified successfully!\n");
        } else {
            printf("✗ Results verification failed!\n");
        }
        
        free(h_A_fp32);
        free(h_B_fp32);
        CUDA_CHECK(cudaFree(d_A_fp32));
        CUDA_CHECK(cudaFree(d_B_fp32));
    }
    
    // Cleanup
    free(h_A);
    free(h_B);
    free(h_C_wmma);
    free(h_C_naive);
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C_wmma));
    CUDA_CHECK(cudaFree(d_C_naive));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    printf("\n");
    printf("=================================================================\n");
    printf("Demo completed successfully!\n");
    printf("=================================================================\n");
    
    return EXIT_SUCCESS;
}

