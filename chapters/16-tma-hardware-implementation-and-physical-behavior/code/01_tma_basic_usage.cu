/**
 * @file 01_tma_basic_usage.cu
 * @brief Basic TMA usage demonstration
 * 
 * This example demonstrates:
 * - TMA descriptor creation
 * - TMA load operation
 * - TMA store operation
 * - Basic synchronization
 * 
 * Requirements:
 * - CUDA 12.0+
 * - Hopper GPU (H100/H800)
 * - CUTLASS 3.0+
 */

#include <cute/tensor.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <iostream>
#include <cassert>

using namespace cute;

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

/**
 * Kernel demonstrating basic TMA load
 * 
 * This kernel uses TMA to load a 2D tile from global memory to shared memory.
 * 
 * @param tma_desc TMA descriptor for the source tensor
 * @param dst Destination pointer in shared memory
 * @param coords Coordinates of the tile to load
 */
__global__ void tma_load_kernel(
    cute::TmaDescriptor const* tma_desc,
    float* dst,
    int tile_x,
    int tile_y
) {
    // Shared memory for the tile
    __shared__ float smem[16][16];
    
    // Only thread 0 initiates the TMA load
    if (threadIdx.x == 0) {
        // Create coordinates for the tile
        auto coords = make_coord(tile_x, tile_y);
        
        // Initiate TMA load
        // This is an asynchronous operation
        cute::copy(
            cute::TMA_LOAD{},
            *tma_desc,
            smem,
            coords
        );
    }
    
    // Wait for TMA load to complete
    // All threads must participate in the barrier
    cute::tma_load_wait<0>();
    __syncthreads();
    
    // Now all threads can access the loaded data
    int tid = threadIdx.x;
    if (tid < 256) {
        int row = tid / 16;
        int col = tid % 16;
        dst[tid] = smem[row][col];
    }
}

/**
 * Kernel demonstrating basic TMA store
 * 
 * This kernel uses TMA to store a 2D tile from shared memory to global memory.
 * 
 * @param tma_desc TMA descriptor for the destination tensor
 * @param src Source pointer in shared memory
 * @param coords Coordinates of the tile to store
 */
__global__ void tma_store_kernel(
    cute::TmaDescriptor const* tma_desc,
    float const* src,
    int tile_x,
    int tile_y
) {
    // Shared memory for the tile
    __shared__ float smem[16][16];
    
    // Load data into shared memory
    int tid = threadIdx.x;
    if (tid < 256) {
        int row = tid / 16;
        int col = tid % 16;
        smem[row][col] = src[tid];
    }
    __syncthreads();
    
    // Only thread 0 initiates the TMA store
    if (threadIdx.x == 0) {
        // Create coordinates for the tile
        auto coords = make_coord(tile_x, tile_y);
        
        // Initiate TMA store
        // This is an asynchronous operation
        cute::copy(
            cute::TMA_STORE{},
            *tma_desc,
            smem,
            coords
        );
    }
    
    // Wait for TMA store to complete
    cute::tma_store_wait<0>();
}

/**
 * Host function to create TMA descriptor
 * 
 * @param global_ptr Pointer to global memory tensor
 * @param shape Shape of the tensor
 * @param stride Stride of the tensor
 * @return TMA descriptor
 */
cute::TmaDescriptor create_tma_descriptor_2d(
    void* global_ptr,
    cute::Shape<int, int> shape,
    cute::Stride<int, int> stride
) {
    // TMA descriptor parameters
    cute::TmaDescriptor desc;
    
    // Create the descriptor
    // This is done on the host
    cute::fill_tma_descriptor(
        desc,
        global_ptr,
        cute::make_layout(shape, stride),
        cute::make_shape(16, 16),  // Tile shape
        cute::Int<1>{}             // Element size (float = 4 bytes)
    );
    
    return desc;
}

/**
 * Test function for TMA load
 */
void test_tma_load() {
    std::cout << "\n=== Test TMA Load ===" << std::endl;
    
    // Tensor dimensions
    const int M = 64;
    const int N = 64;
    const int tile_M = 16;
    const int tile_N = 16;
    
    // Allocate host memory
    std::vector<float> h_input(M * N);
    std::vector<float> h_output(tile_M * tile_N);
    
    // Initialize input
    for (int i = 0; i < M * N; ++i) {
        h_input[i] = static_cast<float>(i);
    }
    
    // Allocate device memory
    float* d_input;
    float* d_output;
    CUDA_CHECK(cudaMalloc(&d_input, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, tile_M * tile_N * sizeof(float)));
    
    // Copy input to device
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), M * N * sizeof(float),
                          cudaMemcpyHostToDevice));
    
    // Create TMA descriptor
    auto shape = cute::make_shape(M, N);
    auto stride = cute::make_stride(N, 1);  // Row-major
    auto tma_desc = create_tma_descriptor_2d(d_input, shape, stride);
    
    // Copy descriptor to device
    cute::TmaDescriptor* d_tma_desc;
    CUDA_CHECK(cudaMalloc(&d_tma_desc, sizeof(cute::TmaDescriptor)));
    CUDA_CHECK(cudaMemcpy(d_tma_desc, &tma_desc, sizeof(cute::TmaDescriptor),
                          cudaMemcpyHostToDevice));
    
    // Launch kernel
    // Load tile at (1, 1) - i.e., rows 16-31, cols 16-31
    tma_load_kernel<<<1, 256>>>(d_tma_desc, d_output, 1, 1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy output to host
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, tile_M * tile_N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    
    // Verify results
    bool correct = true;
    for (int i = 0; i < tile_M; ++i) {
        for (int j = 0; j < tile_N; ++j) {
            int global_row = 16 + i;  // Tile (1, 1) starts at row 16
            int global_col = 16 + j;
            float expected = h_input[global_row * N + global_col];
            float actual = h_output[i * tile_N + j];
            
            if (std::abs(expected - actual) > 1e-5) {
                std::cout << "Mismatch at (" << i << ", " << j << "): "
                          << "expected " << expected << ", got " << actual << std::endl;
                correct = false;
            }
        }
    }
    
    if (correct) {
        std::cout << "✓ TMA Load test passed!" << std::endl;
    } else {
        std::cout << "✗ TMA Load test failed!" << std::endl;
    }
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_tma_desc));
}

/**
 * Test function for TMA store
 */
void test_tma_store() {
    std::cout << "\n=== Test TMA Store ===" << std::endl;
    
    // Tensor dimensions
    const int M = 64;
    const int N = 64;
    const int tile_M = 16;
    const int tile_N = 16;
    
    // Allocate host memory
    std::vector<float> h_input(tile_M * tile_N);
    std::vector<float> h_output(M * N, 0.0f);
    
    // Initialize input tile
    for (int i = 0; i < tile_M * tile_N; ++i) {
        h_input[i] = static_cast<float>(i + 1000);
    }
    
    // Allocate device memory
    float* d_input;
    float* d_output;
    CUDA_CHECK(cudaMalloc(&d_input, tile_M * tile_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, M * N * sizeof(float)));
    
    // Copy input to device
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), tile_M * tile_N * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_output, 0, M * N * sizeof(float)));
    
    // Create TMA descriptor
    auto shape = cute::make_shape(M, N);
    auto stride = cute::make_stride(N, 1);  // Row-major
    auto tma_desc = create_tma_descriptor_2d(d_output, shape, stride);
    
    // Copy descriptor to device
    cute::TmaDescriptor* d_tma_desc;
    CUDA_CHECK(cudaMalloc(&d_tma_desc, sizeof(cute::TmaDescriptor)));
    CUDA_CHECK(cudaMemcpy(d_tma_desc, &tma_desc, sizeof(cute::TmaDescriptor),
                          cudaMemcpyHostToDevice));
    
    // Launch kernel
    // Store tile at (2, 2) - i.e., rows 32-47, cols 32-47
    tma_store_kernel<<<1, 256>>>(d_tma_desc, d_input, 2, 2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy output to host
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, M * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    
    // Verify results
    bool correct = true;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float actual = h_output[i * N + j];
            float expected = 0.0f;
            
            // Check if this position is in the stored tile
            if (i >= 32 && i < 48 && j >= 32 && j < 48) {
                int tile_row = i - 32;
                int tile_col = j - 32;
                expected = h_input[tile_row * tile_N + tile_col];
            }
            
            if (std::abs(expected - actual) > 1e-5) {
                std::cout << "Mismatch at (" << i << ", " << j << "): "
                          << "expected " << expected << ", got " << actual << std::endl;
                correct = false;
            }
        }
    }
    
    if (correct) {
        std::cout << "✓ TMA Store test passed!" << std::endl;
    } else {
        std::cout << "✗ TMA Store test failed!" << std::endl;
    }
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_tma_desc));
}

int main() {
    std::cout << "TMA Basic Usage Demo" << std::endl;
    std::cout << "====================" << std::endl;
    
    // Check GPU capability
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    std::cout << "Device: " << prop.name << std::endl;
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << std::endl;
    
    if (prop.major < 9) {
        std::cout << "Error: TMA requires Hopper architecture (compute capability 9.0+)" << std::endl;
        return 1;
    }
    
    // Run tests
    test_tma_load();
    test_tma_store();
    
    std::cout << "\n=== All Tests Completed ===" << std::endl;
    
    return 0;
}

