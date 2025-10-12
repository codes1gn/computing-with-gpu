// File: 03_multidim_tma_transfer.cu
// Description: Multi-dimensional tensor transfer using TMA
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

// 3D Tensor dimensions
constexpr int B = 8;    // Batch
constexpr int H = 64;   // Height
constexpr int W = 64;   // Width

// Tile dimensions
constexpr int TILE_B = 1;
constexpr int TILE_H = 16;
constexpr int TILE_W = 16;

// TMA 3D load helper function
template<typename T>
__device__ __forceinline__ void tma_load_3d(
    T* smem_ptr,
    const CUtensorMap* tensorMap,
    int32_t coord_x,
    int32_t coord_y,
    int32_t coord_z
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    
    asm volatile (
        "cp.async.bulk.tensor.3d.shared.global"
        " [%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(smem_addr),
           "l"(tensorMap),
           "r"(coord_x),
           "r"(coord_y),
           "r"(coord_z),
           "r"(tensorMap)
        : "memory"
    );
}

// TMA 3D store helper function
template<typename T>
__device__ __forceinline__ void tma_store_3d(
    const T* smem_ptr,
    const CUtensorMap* tensorMap,
    int32_t coord_x,
    int32_t coord_y,
    int32_t coord_z
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    
    asm volatile (
        "cp.async.bulk.tensor.3d.global.shared"
        " [%0, {%1, %2, %3}], [%4], [%5];"
        :: "l"(tensorMap),
           "r"(coord_x),
           "r"(coord_y),
           "r"(coord_z),
           "r"(smem_addr),
           "r"(tensorMap)
        : "memory"
    );
}

// 3D TMA kernel with batch processing
__global__ void tma3DKernel(
    CUtensorMap* tensorMapLoad,
    CUtensorMap* tensorMapStore,
    int B, int H, int W
) {
    // Shared memory: [1, 16, 16]
    __shared__ alignas(128) float smem[TILE_B][TILE_H][TILE_W];
    
    // Asynchronous barrier
    __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
    
    // Initialize barrier
    if (threadIdx.x == 0) {
        init(&barrier, blockDim.x);
    }
    __syncthreads();
    
    // Calculate 3D tile coordinates
    int tile_b = blockIdx.z;
    int tile_h = blockIdx.y;
    int tile_w = blockIdx.x;
    
    // === Phase 1: TMA Load ===
    if (threadIdx.x == 0) {
        barrier.arrive_and_expect_tx(1);
        tma_load_3d(smem, tensorMapLoad, tile_b, tile_h, tile_w);
    }
    
    // Wait for load to complete
    barrier.wait();
    
    // === Phase 2: Data Processing ===
    // Apply element-wise operation: sqrt(x + 1)
    int tid = threadIdx.x;
    int total_elements = TILE_B * TILE_H * TILE_W;
    
    if (tid < total_elements) {
        int b = tid / (TILE_H * TILE_W);
        int h = (tid / TILE_W) % TILE_H;
        int w = tid % TILE_W;
        
        float value = smem[b][h][w];
        value = sqrtf(value + 1.0f);
        smem[b][h][w] = value;
    }
    
    // Synchronize before storing
    __syncthreads();
    
    // === Phase 3: TMA Store ===
    if (threadIdx.x == 0) {
        tma_store_3d(smem, tensorMapStore, tile_b, tile_h, tile_w);
    }
}

// Create 3D Tensor Map helper function
CUresult createTensorMap3D(
    CUtensorMap* tensorMap,
    void* globalAddress,
    uint64_t dim0, uint64_t dim1, uint64_t dim2,
    uint64_t stride0, uint64_t stride1, uint64_t stride2,
    uint32_t boxDim0, uint32_t boxDim1, uint32_t boxDim2,
    CUtensorMapDataType dataType,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion
) {
    if (tensorMap == nullptr || globalAddress == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    
    if (dim0 == 0 || dim1 == 0 || dim2 == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    
    uint64_t globalDim[3] = {dim0, dim1, dim2};
    uint64_t globalStrides[3] = {stride0, stride1, stride2};
    uint32_t boxDim[3] = {boxDim0, boxDim1, boxDim2};
    uint32_t elementStride[3] = {1, 1, 1};
    
    CUtensorMapInterleave interleave = CU_TENSOR_MAP_INTERLEAVE_NONE;
    CUtensorMapFloatOOBfill oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;
    
    return cuTensorMapEncodeTiled(
        tensorMap,
        dataType,
        3,  // 3D tensor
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
    printf("=== Multi-dimensional TMA Transfer Example ===\n");
    printf("3D Tensor size: [%d, %d, %d]\n", B, H, W);
    printf("Tile size: [%d, %d, %d]\n", TILE_B, TILE_H, TILE_W);
    printf("Transformation: output = sqrt(input + 1)\n\n");
    
    // Initialize CUDA Driver API
    CU_CHECK(cuInit(0));
    
    // Calculate total elements
    int total_elements = B * H * W;
    
    // Allocate host memory
    float* h_input = new float[total_elements];
    float* h_output = new float[total_elements];
    float* h_expected = new float[total_elements];
    
    // Initialize input data and compute expected output
    for (int i = 0; i < total_elements; ++i) {
        h_input[i] = static_cast<float>(i % 100);
        h_expected[i] = sqrtf(h_input[i] + 1.0f);
    }
    
    // Allocate device memory
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, total_elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, total_elements * sizeof(float)));
    
    // Copy input data to device
    CUDA_CHECK(cudaMemcpy(d_input, h_input, total_elements * sizeof(float),
                          cudaMemcpyHostToDevice));
    
    // Create Tensor Maps
    CUtensorMap tensorMapLoad, tensorMapStore;
    
    // Load Tensor Map
    CU_CHECK(createTensorMap3D(
        &tensorMapLoad,
        d_input,
        B, H, W,
        H * W * sizeof(float),      // Batch stride
        W * sizeof(float),          // Height stride
        sizeof(float),              // Width stride
        TILE_B, TILE_H, TILE_W,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B
    ));
    
    // Store Tensor Map
    CU_CHECK(createTensorMap3D(
        &tensorMapStore,
        d_output,
        B, H, W,
        H * W * sizeof(float),
        W * sizeof(float),
        sizeof(float),
        TILE_B, TILE_H, TILE_W,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE
    ));
    
    printf("✓ 3D Tensor Maps created successfully\n");
    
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
    dim3 grid(
        (W + TILE_W - 1) / TILE_W,  // X dimension: Width
        (H + TILE_H - 1) / TILE_H,  // Y dimension: Height
        B                            // Z dimension: Batch
    );
    
    printf("Launching kernel with grid (%d, %d, %d) and block (%d)\n",
           grid.x, grid.y, grid.z, block.x);
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    // Warm-up run
    tma3DKernel<<<grid, block>>>(d_tensorMapLoad, d_tensorMapStore, B, H, W);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Timed run
    CUDA_CHECK(cudaEventRecord(start));
    tma3DKernel<<<grid, block>>>(d_tensorMapLoad, d_tensorMapStore, B, H, W);
    CUDA_CHECK(cudaEventRecord(stop));
    
    // Check for errors
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    printf("✓ Kernel executed successfully\n");
    printf("Execution time: %.3f ms\n", milliseconds);
    
    // Calculate bandwidth
    float data_size_GB = 2.0f * total_elements * sizeof(float) / (1024.0f * 1024.0f * 1024.0f);
    float bandwidth = data_size_GB / (milliseconds / 1000.0f);
    printf("Bandwidth: %.2f GB/s\n", bandwidth);
    printf("Bandwidth utilization: %.2f%%\n", (bandwidth / 3350.0f) * 100.0f);
    
    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(h_output, d_output, total_elements * sizeof(float),
                          cudaMemcpyDeviceToHost));
    
    // Verify results
    bool correct = true;
    int num_errors = 0;
    float max_error = 0.0f;
    
    for (int i = 0; i < total_elements; ++i) {
        float error = fabsf(h_output[i] - h_expected[i]);
        if (error > 1e-4f) {  // Relaxed tolerance for sqrt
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
        printf("\n✓ 3D TMA transfer successful! All values match.\n");
    } else {
        printf("\n✗ 3D TMA transfer failed! %d mismatches found.\n", num_errors);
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

