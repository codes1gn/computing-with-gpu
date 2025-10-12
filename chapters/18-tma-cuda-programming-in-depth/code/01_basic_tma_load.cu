// File: 01_basic_tma_load.cu
// Description: Basic TMA load operation example
// Chapter: 18 - TMA CUDA Programming In-Depth

#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda/barrier>
#include <stdio.h>
#include <stdlib.h>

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

// Matrix dimensions
constexpr int M = 128;
constexpr int N = 128;
constexpr int TILE_M = 16;
constexpr int TILE_N = 16;

// TMA load helper function
template<typename T>
__device__ __forceinline__ void tma_load_2d(
    T* smem_ptr,
    const CUtensorMap* tensorMap,
    int32_t coord_x,
    int32_t coord_y
) {
    // Convert shared memory pointer to address
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    
    // Call PTX instruction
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

// Basic TMA load kernel
__global__ void basicTmaLoadKernel(
    CUtensorMap* tensorMap,
    float* output,
    int M, int N
) {
    // Shared memory buffer (aligned to 128 bytes)
    __shared__ alignas(128) float smem[TILE_M][TILE_N];
    
    // Asynchronous barrier
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    
    // Initialize barrier
    if (threadIdx.x == 0) {
        init(&barrier, blockDim.x);
    }
    __syncthreads();
    
    // Calculate tile coordinates
    int tile_x = blockIdx.x;
    int tile_y = blockIdx.y;
    
    // === TMA Load Phase ===
    if (threadIdx.x == 0) {
        // Set barrier to expect 1 TMA transfer
        barrier.arrive_and_expect_tx(1);
        
        // Issue TMA load
        tma_load_2d(smem, tensorMap, tile_x, tile_y);
    }
    
    // Wait for load to complete
    barrier.wait();
    
    // === Data Processing Phase ===
    // Copy data from shared memory to global memory
    int tid = threadIdx.x;
    if (tid < TILE_M * TILE_N) {
        int local_row = tid / TILE_N;
        int local_col = tid % TILE_N;
        
        int global_row = tile_x * TILE_M + local_row;
        int global_col = tile_y * TILE_N + local_col;
        
        if (global_row < M && global_col < N) {
            output[global_row * N + global_col] = smem[local_row][local_col];
        }
    }
}

// Create 2D Tensor Map helper function
CUresult createTensorMap2D(
    CUtensorMap* tensorMap,
    void* globalAddress,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t stride0,
    uint64_t stride1,
    uint32_t boxDim0,
    uint32_t boxDim1,
    CUtensorMapDataType dataType,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion
) {
    // Validate parameters
    if (tensorMap == nullptr || globalAddress == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    
    if (dim0 == 0 || dim1 == 0 || boxDim0 == 0 || boxDim1 == 0) {
        fprintf(stderr, "Error: dimensions must be non-zero\n");
        return CUDA_ERROR_INVALID_VALUE;
    }
    
    // Configure parameters
    uint64_t globalDim[2] = {dim0, dim1};
    uint64_t globalStrides[2] = {stride0, stride1};
    uint32_t boxDim[2] = {boxDim0, boxDim1};
    uint32_t elementStride[2] = {1, 1};
    
    CUtensorMapInterleave interleave = CU_TENSOR_MAP_INTERLEAVE_NONE;
    CUtensorMapFloatOOBfill oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;
    
    // Create Tensor Map
    return cuTensorMapEncodeTiled(
        tensorMap,
        dataType,
        2,  // 2D tensor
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

int main() {
    printf("=== Basic TMA Load Example ===\n");
    printf("Matrix size: %d x %d\n", M, N);
    printf("Tile size: %d x %d\n\n", TILE_M, TILE_N);
    
    // Initialize CUDA Driver API
    CU_CHECK(cuInit(0));
    
    // Allocate host memory
    float* h_input = new float[M * N];
    float* h_output = new float[M * N];
    
    // Initialize input data
    for (int i = 0; i < M * N; ++i) {
        h_input[i] = static_cast<float>(i);
    }
    
    // Allocate device memory
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, M * N * sizeof(float)));
    
    // Copy input data to device
    CUDA_CHECK(cudaMemcpy(d_input, h_input, M * N * sizeof(float),
                          cudaMemcpyHostToDevice));
    
    // Create Tensor Map
    CUtensorMap tensorMap;
    CUresult result = createTensorMap2D(
        &tensorMap,
        d_input,
        M,                              // rows
        N,                              // columns
        N * sizeof(float),              // row stride
        sizeof(float),                  // column stride
        TILE_M,                         // box rows
        TILE_N,                         // box columns
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B
    );
    
    if (result != CUDA_SUCCESS) {
        fprintf(stderr, "Failed to create Tensor Map\n");
        return -1;
    }
    
    printf("✓ Tensor Map created successfully\n");
    
    // Copy Tensor Map to device
    CUtensorMap* d_tensorMap;
    CUDA_CHECK(cudaMalloc(&d_tensorMap, sizeof(CUtensorMap)));
    CUDA_CHECK(cudaMemcpy(d_tensorMap, &tensorMap, sizeof(CUtensorMap),
                          cudaMemcpyHostToDevice));
    
    // Launch kernel
    dim3 block(256);
    dim3 grid((M + TILE_M - 1) / TILE_M, (N + TILE_N - 1) / TILE_N);
    
    printf("Launching kernel with grid (%d, %d) and block (%d)\n",
           grid.x, grid.y, block.x);
    
    basicTmaLoadKernel<<<grid, block>>>(d_tensorMap, d_output, M, N);
    
    // Check for kernel launch errors
    CUDA_CHECK(cudaGetLastError());
    
    // Synchronize and check for execution errors
    CUDA_CHECK(cudaDeviceSynchronize());
    
    printf("✓ Kernel executed successfully\n");
    
    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(h_output, d_output, M * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    
    // Verify results
    bool correct = true;
    int num_errors = 0;
    for (int i = 0; i < M * N; ++i) {
        if (h_output[i] != h_input[i]) {
            if (num_errors < 10) {  // Print first 10 errors
                printf("Mismatch at %d: expected %f, got %f\n",
                       i, h_input[i], h_output[i]);
            }
            num_errors++;
            correct = false;
        }
    }
    
    if (correct) {
        printf("\n✓ TMA load successful! All values match.\n");
    } else {
        printf("\n✗ TMA load failed! %d mismatches found.\n", num_errors);
    }
    
    // Cleanup
    delete[] h_input;
    delete[] h_output;
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_tensorMap));
    
    return correct ? 0 : 1;
}

