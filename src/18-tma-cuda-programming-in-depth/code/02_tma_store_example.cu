// File: 02_tma_store_example.cu
// Description: TMA store operation with barriers example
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

// Matrix dimensions
constexpr int M = 256;
constexpr int N = 256;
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

// TMA store helper function
template<typename T>
__device__ __forceinline__ void tma_store_2d(
    const T* smem_ptr,
    const CUtensorMap* tensorMap,
    int32_t coord_x,
    int32_t coord_y
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    
    asm volatile (
        "cp.async.bulk.tensor.2d.global.shared"
        " [%0, {%1, %2}], [%3], [%4];"
        :: "l"(tensorMap),
           "r"(coord_x),
           "r"(coord_y),
           "r"(smem_addr),
           "r"(tensorMap)
        : "memory"
    );
}

// TMA load and store kernel with data processing
__global__ void tmaLoadStoreKernel(
    CUtensorMap* tensorMapLoad,
    CUtensorMap* tensorMapStore,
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
    
    // === Phase 1: TMA Load ===
    if (threadIdx.x == 0) {
        barrier.arrive_and_expect_tx(1);
        tma_load_2d(smem, tensorMapLoad, tile_x, tile_y);
    }
    
    // Wait for load to complete
    barrier.wait();
    
    // === Phase 2: Data Processing ===
    // Apply a simple transformation: multiply by 2 and add 1
    int tid = threadIdx.x;
    if (tid < TILE_M * TILE_N) {
        int row = tid / TILE_N;
        int col = tid % TILE_N;
        
        // Read, transform, and write back to shared memory
        float value = smem[row][col];
        value = value * 2.0f + 1.0f;
        smem[row][col] = value;
    }
    
    // Synchronize before storing
    __syncthreads();
    
    // === Phase 3: TMA Store ===
    if (threadIdx.x == 0) {
        tma_store_2d(smem, tensorMapStore, tile_x, tile_y);
    }
    
    // Note: TMA store completion is guaranteed at kernel end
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
    if (tensorMap == nullptr || globalAddress == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    
    if (dim0 == 0 || dim1 == 0 || boxDim0 == 0 || boxDim1 == 0) {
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

int main() {
    printf("=== TMA Store with Barriers Example ===\n");
    printf("Matrix size: %d x %d\n", M, N);
    printf("Tile size: %d x %d\n", TILE_M, TILE_N);
    printf("Transformation: output = input * 2 + 1\n\n");
    
    // Initialize CUDA Driver API
    CU_CHECK(cuInit(0));
    
    // Allocate host memory
    float* h_input = new float[M * N];
    float* h_output = new float[M * N];
    float* h_expected = new float[M * N];
    
    // Initialize input data and compute expected output
    for (int i = 0; i < M * N; ++i) {
        h_input[i] = static_cast<float>(i % 100);
        h_expected[i] = h_input[i] * 2.0f + 1.0f;
    }
    
    // Allocate device memory
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, M * N * sizeof(float)));
    
    // Copy input data to device
    CUDA_CHECK(cudaMemcpy(d_input, h_input, M * N * sizeof(float),
                          cudaMemcpyHostToDevice));
    
    // Create Tensor Maps
    CUtensorMap tensorMapLoad, tensorMapStore;
    
    // Load Tensor Map
    CU_CHECK(createTensorMap2D(
        &tensorMapLoad,
        d_input,
        M, N,
        N * sizeof(float),
        sizeof(float),
        TILE_M, TILE_N,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B
    ));
    
    // Store Tensor Map
    CU_CHECK(createTensorMap2D(
        &tensorMapStore,
        d_output,
        M, N,
        N * sizeof(float),
        sizeof(float),
        TILE_M, TILE_N,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE  // Output doesn't need L2 promotion
    ));
    
    printf("✓ Tensor Maps created successfully\n");
    
    // Copy Tensor Maps to device
    CUtensorMap *d_tensorMapLoad, *d_tensorMapStore;
    CUDA_CHECK(cudaMalloc(&d_tensorMapLoad, sizeof(CUtensorMap)));
    CUDA_CHECK(cudaMalloc(&d_tensorMapStore, sizeof(CUtensorMap)));
    CUDA_CHECK(cudaMemcpy(d_tensorMapLoad, &tensorMapLoad, sizeof(CUtensorMap),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tensorMapStore, &tensorMapStore, sizeof(CUtensorMap),
                          cudaMemcpyHostToDevice));
    
    // Launch kernel
    dim3 block(256);
    dim3 grid((M + TILE_M - 1) / TILE_M, (N + TILE_N - 1) / TILE_N);
    
    printf("Launching kernel with grid (%d, %d) and block (%d)\n",
           grid.x, grid.y, block.x);
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    // Warm-up run
    tmaLoadStoreKernel<<<grid, block>>>(d_tensorMapLoad, d_tensorMapStore, M, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Timed run
    CUDA_CHECK(cudaEventRecord(start));
    tmaLoadStoreKernel<<<grid, block>>>(d_tensorMapLoad, d_tensorMapStore, M, N);
    CUDA_CHECK(cudaEventRecord(stop));
    
    // Check for kernel launch errors
    CUDA_CHECK(cudaGetLastError());
    
    // Synchronize and get timing
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    printf("✓ Kernel executed successfully\n");
    printf("Execution time: %.3f ms\n", milliseconds);
    
    // Calculate bandwidth
    float data_size_GB = 2.0f * M * N * sizeof(float) / (1024.0f * 1024.0f * 1024.0f);
    float bandwidth = data_size_GB / (milliseconds / 1000.0f);
    printf("Bandwidth: %.2f GB/s\n", bandwidth);
    
    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(h_output, d_output, M * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    
    // Verify results
    bool correct = true;
    int num_errors = 0;
    float max_error = 0.0f;
    
    for (int i = 0; i < M * N; ++i) {
        float error = fabsf(h_output[i] - h_expected[i]);
        if (error > 1e-5f) {
            if (num_errors < 10) {
                printf("Mismatch at %d: expected %f, got %f (error: %f)\n",
                       i, h_expected[i], h_output[i], error);
            }
            num_errors++;
            correct = false;
            max_error = fmaxf(max_error, error);
        }
    }
    
    if (correct) {
        printf("\n✓ TMA load/store successful! All values match.\n");
    } else {
        printf("\n✗ TMA load/store failed! %d mismatches found.\n", num_errors);
        printf("Maximum error: %f\n", max_error);
    }
    
    // Cleanup
    delete[] h_input;
    delete[] h_output;
    delete[] h_expected;
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_tensorMapLoad));
    CUDA_CHECK(cudaFree(d_tensorMapStore));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return correct ? 0 : 1;
}

