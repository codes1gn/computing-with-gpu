/**
 * @file 04_cluster_gemm.cu
 * @brief Matrix multiplication using Thread Block Cluster
 * 
 * This example demonstrates:
 * 1. Using Cluster to optimize GEMM (General Matrix Multiply)
 * 2. Cooperative data loading across blocks
 * 3. Distributed Shared Memory for data sharing
 * 4. Performance comparison with traditional GEMM
 * 
 * Requirements:
 * - CUDA 12.0+
 * - Compute Capability 9.0+ (Hopper architecture)
 */

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>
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

#define TILE_SIZE 16
#define CLUSTER_M 2
#define CLUSTER_N 2

/**
 * @brief Traditional tiled GEMM (baseline)
 */
__global__ void traditional_gemm(
    const float *A, const float *B, float *C,
    int M, int N, int K) {
    
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    
    float sum = 0.0f;
    
    for (int tile = 0; tile < (K + TILE_SIZE - 1) / TILE_SIZE; tile++) {
        // Load A tile
        if (row < M && tile * TILE_SIZE + threadIdx.x < K) {
            As[threadIdx.y][threadIdx.x] = 
                A[row * K + tile * TILE_SIZE + threadIdx.x];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }
        
        // Load B tile
        if (col < N && tile * TILE_SIZE + threadIdx.y < K) {
            Bs[threadIdx.y][threadIdx.x] = 
                B[(tile * TILE_SIZE + threadIdx.y) * N + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        
        __syncthreads();
        
        // Compute partial product
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

/**
 * @brief Cluster-optimized GEMM
 * 
 * Uses cooperative loading: blocks in the same row/column of the cluster
 * share A/B tiles through distributed shared memory.
 */
__global__ void __cluster_dims__(CLUSTER_M, CLUSTER_N, 1)
cluster_gemm(const float *A, const float *B, float *C,
             int M, int N, int K) {
    
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    auto cluster = cg::this_cluster();
    
    // Block position in cluster
    int cluster_block_x = cluster.block_index().x;
    int cluster_block_y = cluster.block_index().y;
    
    // Cluster position in grid
    int cluster_id_x = blockIdx.x / CLUSTER_N;
    int cluster_id_y = blockIdx.y / CLUSTER_M;
    
    // Output position
    int row = (cluster_id_y * CLUSTER_M + cluster_block_y) * TILE_SIZE + threadIdx.y;
    int col = (cluster_id_x * CLUSTER_N + cluster_block_x) * TILE_SIZE + threadIdx.x;
    
    float sum = 0.0f;
    
    for (int tile = 0; tile < (K + TILE_SIZE - 1) / TILE_SIZE; tile++) {
        // Cooperative loading: only first column loads A
        if (cluster_block_x == 0) {
            int a_row = (cluster_id_y * CLUSTER_M + cluster_block_y) * TILE_SIZE + threadIdx.y;
            int a_col = tile * TILE_SIZE + threadIdx.x;
            
            if (a_row < M && a_col < K) {
                As[threadIdx.y][threadIdx.x] = A[a_row * K + a_col];
            } else {
                As[threadIdx.y][threadIdx.x] = 0.0f;
            }
        }
        
        // Cooperative loading: only first row loads B
        if (cluster_block_y == 0) {
            int b_row = tile * TILE_SIZE + threadIdx.y;
            int b_col = (cluster_id_x * CLUSTER_N + cluster_block_x) * TILE_SIZE + threadIdx.x;
            
            if (b_row < K && b_col < N) {
                Bs[threadIdx.y][threadIdx.x] = B[b_row * N + b_col];
            } else {
                Bs[threadIdx.y][threadIdx.x] = 0.0f;
            }
        }
        
        // Cluster sync: ensure all data is loaded
        cluster.sync();
        
        // Get pointers to remote shared memory if needed
        float (*As_ptr)[TILE_SIZE] = As;
        float (*Bs_ptr)[TILE_SIZE] = Bs;
        
        if (cluster_block_x != 0) {
            // Get A from block (cluster_block_y, 0)
            int source_rank = cluster_block_y * CLUSTER_N;
            As_ptr = (float (*)[TILE_SIZE])cluster.map_shared_rank(As, source_rank);
        }
        
        if (cluster_block_y != 0) {
            // Get B from block (0, cluster_block_x)
            int source_rank = cluster_block_x;
            Bs_ptr = (float (*)[TILE_SIZE])cluster.map_shared_rank(Bs, source_rank);
        }
        
        // Compute partial product
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As_ptr[threadIdx.y][k] * Bs_ptr[k][threadIdx.x];
        }
        
        // Sync before next iteration
        cluster.sync();
    }
    
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

/**
 * @brief Initialize matrix with random values
 */
void init_matrix(float *mat, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) {
        mat[i] = (float)(rand() % 100) / 10.0f;
    }
}

/**
 * @brief Verify GEMM result
 */
bool verify_result(const float *C, const float *C_ref, int M, int N, float epsilon = 1e-3) {
    for (int i = 0; i < M * N; i++) {
        if (fabs(C[i] - C_ref[i]) > epsilon) {
            printf("Mismatch at index %d: %.6f vs %.6f\n", i, C[i], C_ref[i]);
            return false;
        }
    }
    return true;
}

/**
 * @brief CPU reference GEMM
 */
void cpu_gemm(const float *A, const float *B, float *C, int M, int N, int K) {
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

int main() {
    printf("Chapter 06: Cluster GEMM Example\n");
    printf("=================================\n\n");
    
    // Check device support
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    if (prop.major < 9) {
        printf("ERROR: Thread Block Clusters require Compute Capability 9.0+\n");
        return EXIT_FAILURE;
    }
    
    printf("Device: %s (CC %d.%d)\n\n", prop.name, prop.major, prop.minor);
    
    // Matrix dimensions
    const int M = 256;
    const int N = 256;
    const int K = 256;
    
    printf("Matrix dimensions: M=%d, N=%d, K=%d\n", M, N, K);
    printf("Tile size: %d\n", TILE_SIZE);
    printf("Cluster size: %dx%d\n\n", CLUSTER_M, CLUSTER_N);
    
    // Allocate host memory
    float *h_A = new float[M * K];
    float *h_B = new float[K * N];
    float *h_C = new float[M * N];
    float *h_C_ref = new float[M * N];
    
    // Initialize matrices
    srand(42);
    init_matrix(h_A, M, K);
    init_matrix(h_B, K, N);
    
    // Allocate device memory
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));
    
    // Copy to device
    CUDA_CHECK(cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice));
    
    // Traditional GEMM
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid_trad((N + TILE_SIZE - 1) / TILE_SIZE, 
                   (M + TILE_SIZE - 1) / TILE_SIZE);
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    traditional_gemm<<<grid_trad, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float ms_trad;
    CUDA_CHECK(cudaEventElapsedTime(&ms_trad, start, stop));
    
    CUDA_CHECK(cudaMemcpy(h_C_ref, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    
    printf("Traditional GEMM: %.3f ms\n", ms_trad);
    
    // Cluster GEMM
    dim3 grid_cluster((N + TILE_SIZE * CLUSTER_N - 1) / (TILE_SIZE * CLUSTER_N), 
                      (M + TILE_SIZE * CLUSTER_M - 1) / (TILE_SIZE * CLUSTER_M));
    grid_cluster.x *= CLUSTER_N;
    grid_cluster.y *= CLUSTER_M;
    
    CUDA_CHECK(cudaEventRecord(start));
    cluster_gemm<<<grid_cluster, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float ms_cluster;
    CUDA_CHECK(cudaEventElapsedTime(&ms_cluster, start, stop));
    
    CUDA_CHECK(cudaMemcpy(h_C, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    
    printf("Cluster GEMM:     %.3f ms\n", ms_cluster);
    printf("Speedup:          %.2fx\n\n", ms_trad / ms_cluster);
    
    // Verify
    if (verify_result(h_C, h_C_ref, M, N)) {
        printf("✓ Results match!\n");
    } else {
        printf("✗ Results do not match!\n");
    }
    
    // Cleanup
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    delete[] h_C_ref;
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return EXIT_SUCCESS;
}

