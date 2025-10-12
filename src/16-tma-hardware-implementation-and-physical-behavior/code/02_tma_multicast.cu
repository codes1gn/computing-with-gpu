/**
 * @file 02_tma_multicast.cu
 * @brief TMA Multicast demonstration
 * 
 * This example demonstrates:
 * - TMA multicast to multiple CTAs
 * - Bandwidth savings from multicast
 * - Performance comparison: multicast vs individual loads
 * 
 * Requirements:
 * - CUDA 12.0+
 * - Hopper GPU (H100/H800)
 * - CUTLASS 3.0+
 */

#include <cute/tensor.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <iostream>
#include <vector>
#include <cassert>

using namespace cute;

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
 * Kernel using TMA multicast
 * 
 * This kernel demonstrates how to use TMA multicast to load data
 * to multiple CTAs simultaneously.
 * 
 * @param tma_desc TMA descriptor
 * @param dst Output array (each CTA writes its result)
 * @param tile_idx Index of the tile to load
 * @param num_ctas Number of CTAs participating in multicast
 */
__global__ void tma_multicast_kernel(
    cute::TmaDescriptor const* tma_desc,
    float* dst,
    int tile_idx,
    int num_ctas
) {
    // Shared memory for the tile
    __shared__ float smem[16][16];
    
    // Only CTA 0, thread 0 initiates the multicast
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // Create multicast mask for all participating CTAs
        // Bit i = 1 means CTA i participates
        uint32_t multicast_mask = (1 << num_ctas) - 1;
        
        auto coords = make_coord(tile_idx, 0);
        
        // Initiate TMA multicast load
        // This single operation loads data to all CTAs
        cute::copy(
            cute::TMA_LOAD_MULTICAST{multicast_mask},
            *tma_desc,
            smem,
            coords
        );
    }
    
    // All CTAs wait for the multicast to complete
    cute::tma_load_wait<0>();
    __syncthreads();
    
    // Each CTA can now access the shared data
    int tid = threadIdx.x;
    if (tid < 256) {
        int row = tid / 16;
        int col = tid % 16;
        
        // Each CTA writes to its own section of output
        int cta_offset = blockIdx.x * 256;
        dst[cta_offset + tid] = smem[row][col];
    }
}

/**
 * Kernel using individual TMA loads (no multicast)
 * 
 * This kernel loads data individually for each CTA,
 * for comparison with multicast version.
 */
__global__ void tma_individual_kernel(
    cute::TmaDescriptor const* tma_desc,
    float* dst,
    int tile_idx
) {
    __shared__ float smem[16][16];
    
    // Each CTA loads independently
    if (threadIdx.x == 0) {
        auto coords = make_coord(tile_idx, 0);
        
        cute::copy(
            cute::TMA_LOAD{},
            *tma_desc,
            smem,
            coords
        );
    }
    
    cute::tma_load_wait<0>();
    __syncthreads();
    
    int tid = threadIdx.x;
    if (tid < 256) {
        int row = tid / 16;
        int col = tid % 16;
        
        int cta_offset = blockIdx.x * 256;
        dst[cta_offset + tid] = smem[row][col];
    }
}

/**
 * Kernel to measure bandwidth
 * 
 * This kernel performs multiple loads and measures the time,
 * allowing us to calculate effective bandwidth.
 */
__global__ void bandwidth_test_kernel(
    cute::TmaDescriptor const* tma_desc,
    float* dst,
    int num_iterations,
    bool use_multicast,
    int num_ctas,
    uint64_t* timing
) {
    __shared__ float smem[16][16];
    
    // Synchronize all CTAs before starting
    __syncthreads();
    
    uint64_t start = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        start = clock64();
    }
    
    // Perform multiple loads
    for (int i = 0; i < num_iterations; ++i) {
        if (use_multicast) {
            // Multicast version
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                uint32_t mask = (1 << num_ctas) - 1;
                cute::copy(
                    cute::TMA_LOAD_MULTICAST{mask},
                    *tma_desc,
                    smem,
                    make_coord(i % 4, 0)
                );
            }
        } else {
            // Individual load version
            if (threadIdx.x == 0) {
                cute::copy(
                    cute::TMA_LOAD{},
                    *tma_desc,
                    smem,
                    make_coord(i % 4, 0)
                );
            }
        }
        
        cute::tma_load_wait<0>();
        __syncthreads();
        
        // Dummy computation to prevent optimization
        if (threadIdx.x == 0) {
            dst[blockIdx.x] += smem[0][0];
        }
    }
    
    uint64_t end = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        end = clock64();
        timing[0] = end - start;
    }
}

/**
 * Test TMA multicast functionality
 */
void test_multicast_functionality() {
    std::cout << "\n=== Test Multicast Functionality ===" << std::endl;
    
    const int M = 64;
    const int N = 64;
    const int tile_M = 16;
    const int tile_N = 16;
    const int num_ctas = 4;
    
    // Allocate host memory
    std::vector<float> h_input(M * N);
    std::vector<float> h_output_multicast(num_ctas * tile_M * tile_N);
    std::vector<float> h_output_individual(num_ctas * tile_M * tile_N);
    
    // Initialize input
    for (int i = 0; i < M * N; ++i) {
        h_input[i] = static_cast<float>(i);
    }
    
    // Allocate device memory
    float* d_input;
    float* d_output_multicast;
    float* d_output_individual;
    CUDA_CHECK(cudaMalloc(&d_input, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output_multicast, num_ctas * tile_M * tile_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output_individual, num_ctas * tile_M * tile_N * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), M * N * sizeof(float),
                          cudaMemcpyHostToDevice));
    
    // Create TMA descriptor
    auto shape = cute::make_shape(M, N);
    auto stride = cute::make_stride(N, 1);
    auto tensor_layout = cute::make_layout(shape, stride);
    auto tile_shape = cute::make_shape(tile_M, tile_N);
    
    cute::TmaDescriptor tma_desc;
    cute::fill_tma_descriptor(
        tma_desc,
        d_input,
        tensor_layout,
        tile_shape,
        cute::Int<sizeof(float)>{}
    );
    
    cute::TmaDescriptor* d_tma_desc;
    CUDA_CHECK(cudaMalloc(&d_tma_desc, sizeof(cute::TmaDescriptor)));
    CUDA_CHECK(cudaMemcpy(d_tma_desc, &tma_desc, sizeof(cute::TmaDescriptor),
                          cudaMemcpyHostToDevice));
    
    // Test multicast
    tma_multicast_kernel<<<num_ctas, 256>>>(d_tma_desc, d_output_multicast, 0, num_ctas);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Test individual loads
    tma_individual_kernel<<<num_ctas, 256>>>(d_tma_desc, d_output_individual, 0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy results back
    CUDA_CHECK(cudaMemcpy(h_output_multicast.data(), d_output_multicast,
                          num_ctas * tile_M * tile_N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_output_individual.data(), d_output_individual,
                          num_ctas * tile_M * tile_N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    
    // Verify results
    bool correct = true;
    for (int cta = 0; cta < num_ctas; ++cta) {
        for (int i = 0; i < tile_M * tile_N; ++i) {
            int idx = cta * tile_M * tile_N + i;
            if (std::abs(h_output_multicast[idx] - h_output_individual[idx]) > 1e-5) {
                std::cout << "Mismatch at CTA " << cta << ", index " << i << ": "
                          << "multicast=" << h_output_multicast[idx]
                          << ", individual=" << h_output_individual[idx] << std::endl;
                correct = false;
                break;
            }
        }
        if (!correct) break;
    }
    
    if (correct) {
        std::cout << "✓ Multicast functionality test passed!" << std::endl;
    } else {
        std::cout << "✗ Multicast functionality test failed!" << std::endl;
    }
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output_multicast));
    CUDA_CHECK(cudaFree(d_output_individual));
    CUDA_CHECK(cudaFree(d_tma_desc));
}

/**
 * Test multicast bandwidth savings
 */
void test_multicast_bandwidth() {
    std::cout << "\n=== Test Multicast Bandwidth ===" << std::endl;
    
    const int M = 64;
    const int N = 64;
    const int tile_M = 16;
    const int tile_N = 16;
    const int num_iterations = 1000;
    
    // Test with different numbers of CTAs
    for (int num_ctas : {2, 4, 8}) {
        std::cout << "\nTesting with " << num_ctas << " CTAs:" << std::endl;
        
        // Allocate memory
        float* d_input;
        float* d_output;
        uint64_t* d_timing;
        CUDA_CHECK(cudaMalloc(&d_input, M * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output, num_ctas * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_timing, sizeof(uint64_t)));
        
        // Create TMA descriptor
        auto tensor_layout = cute::make_layout(
            cute::make_shape(M, N),
            cute::make_stride(N, 1)
        );
        auto tile_shape = cute::make_shape(tile_M, tile_N);
        
        cute::TmaDescriptor tma_desc;
        cute::fill_tma_descriptor(
            tma_desc,
            d_input,
            tensor_layout,
            tile_shape,
            cute::Int<sizeof(float)>{}
        );
        
        cute::TmaDescriptor* d_tma_desc;
        CUDA_CHECK(cudaMalloc(&d_tma_desc, sizeof(cute::TmaDescriptor)));
        CUDA_CHECK(cudaMemcpy(d_tma_desc, &tma_desc, sizeof(cute::TmaDescriptor),
                              cudaMemcpyHostToDevice));
        
        // Test multicast
        bandwidth_test_kernel<<<num_ctas, 256>>>(
            d_tma_desc, d_output, num_iterations, true, num_ctas, d_timing
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        uint64_t multicast_cycles;
        CUDA_CHECK(cudaMemcpy(&multicast_cycles, d_timing, sizeof(uint64_t),
                              cudaMemcpyDeviceToHost));
        
        // Test individual loads
        bandwidth_test_kernel<<<num_ctas, 256>>>(
            d_tma_desc, d_output, num_iterations, false, num_ctas, d_timing
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        uint64_t individual_cycles;
        CUDA_CHECK(cudaMemcpy(&individual_cycles, d_timing, sizeof(uint64_t),
                              cudaMemcpyDeviceToHost));
        
        // Calculate speedup
        double speedup = static_cast<double>(individual_cycles) / multicast_cycles;
        double bandwidth_savings = (1.0 - 1.0 / num_ctas) * 100.0;
        
        std::cout << "  Multicast cycles: " << multicast_cycles << std::endl;
        std::cout << "  Individual cycles: " << individual_cycles << std::endl;
        std::cout << "  Speedup: " << speedup << "x" << std::endl;
        std::cout << "  Theoretical bandwidth savings: " << bandwidth_savings << "%" << std::endl;
        
        // Cleanup
        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));
        CUDA_CHECK(cudaFree(d_timing));
        CUDA_CHECK(cudaFree(d_tma_desc));
    }
}

int main() {
    std::cout << "TMA Multicast Demo" << std::endl;
    std::cout << "==================" << std::endl;
    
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
    test_multicast_functionality();
    test_multicast_bandwidth();
    
    std::cout << "\n=== All Tests Completed ===" << std::endl;
    
    return 0;
}

