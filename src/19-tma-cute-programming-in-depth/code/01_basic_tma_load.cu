/**
 * @file 01_basic_tma_load.cu
 * @brief Basic TMA load example using CuTe
 * 
 * This example demonstrates the fundamental usage of TMA (Tensor Memory Accelerator)
 * with CuTe abstractions to load data from global memory to shared memory.
 */

#include <cute/tensor.hpp>
#include <cute/atom/copy_atom.hpp>
#include <iostream>
#include <vector>
#include <cassert>

using namespace cute;

// Kernel: Basic TMA load from global memory to shared memory
__global__ void basicTMALoadKernel(
    float const* gmem_data,
    float* gmem_output,
    int M, int N)
{
    // Allocate shared memory for the tile
    __shared__ float smem_tile[128 * 128];
    
    // Step 1: Define global memory layout (row-major)
    auto gmem_layout = make_layout(
        make_shape(M, N),           // Logical shape: M rows, N columns
        make_stride(N, Int<1>{})    // Physical stride: N for rows, 1 for columns
    );
    
    // Step 2: Create global memory tensor
    Tensor gmem_tensor = make_tensor(
        make_gmem_ptr(gmem_data),
        gmem_layout
    );
    
    // Step 3: Define shared memory layout
    auto smem_layout = make_layout(
        make_shape(Int<128>{}, Int<128>{}),  // 128x128 tile (compile-time constant)
        make_stride(Int<128>{}, Int<1>{})    // Row-major in shared memory
    );
    
    // Step 4: Create shared memory tensor
    Tensor smem_tensor = make_tensor(
        make_smem_ptr(smem_tile),
        smem_layout
    );
    
    // Step 5: Calculate which tile this block should load
    int block_m = blockIdx.x;
    int block_n = blockIdx.y;
    
    // Step 6: Extract the tile from global memory
    auto gmem_tile = local_tile(
        gmem_tensor,
        make_shape(Int<128>{}, Int<128>{}),  // Tile shape
        make_coord(block_m, block_n)         // Tile coordinates
    );
    
    // Step 7: Create TMA copy operation
    auto tma_load = make_tma_copy(
        Copy_Atom<SM90_TMA_LOAD, float>{},   // TMA load atom for Hopper
        gmem_tile,                            // Source: global memory tile
        smem_tensor                           // Destination: shared memory
    );
    
    // Step 8: Execute TMA load (only thread 0 issues the TMA)
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        copy(tma_load, gmem_tile, smem_tensor);
    }
    
    // Step 9: Wait for TMA to complete
    __syncthreads();
    
    // Step 10: Process the data (example: compute row sums)
    int tid = threadIdx.x;
    int num_threads = blockDim.x;
    
    for (int row = 0; row < 128; row++) {
        float row_sum = 0.0f;
        
        // Each thread processes multiple elements
        for (int col = tid; col < 128; col += num_threads) {
            row_sum += smem_tensor(row, col);
        }
        
        // Reduce within warp
        for (int offset = 16; offset > 0; offset /= 2) {
            row_sum += __shfl_down_sync(0xffffffff, row_sum, offset);
        }
        
        // Write result (first thread in each warp)
        if (tid % 32 == 0) {
            int global_row = block_m * 128 + row;
            if (global_row < M) {
                atomicAdd(&gmem_output[global_row], row_sum);
            }
        }
    }
}

// Host function to initialize data
void initializeData(std::vector<float>& data, int M, int N) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            data[i * N + j] = static_cast<float>((i + j) % 100) / 10.0f;
        }
    }
}

// Host function to verify results
bool verifyResults(const std::vector<float>& output, 
                   const std::vector<float>& input,
                   int M, int N) {
    const float epsilon = 1e-3f;
    
    for (int i = 0; i < M; i++) {
        float expected_sum = 0.0f;
        for (int j = 0; j < N; j++) {
            expected_sum += input[i * N + j];
        }
        
        float diff = fabsf(output[i] - expected_sum);
        if (diff > epsilon) {
            std::cerr << "Mismatch at row " << i << ": "
                      << "expected " << expected_sum << ", "
                      << "got " << output[i] << ", "
                      << "diff " << diff << std::endl;
            return false;
        }
    }
    
    return true;
}

int main(int argc, char** argv) {
    // Check for Hopper GPU
    int device;
    cudaGetDevice(&device);
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    
    std::cout << "Device: " << prop.name << std::endl;
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << std::endl;
    
    if (prop.major < 9) {
        std::cerr << "Error: This example requires Hopper (SM 9.0) or newer GPU" << std::endl;
        return 1;
    }
    
    // Matrix dimensions
    const int M = 1024;
    const int N = 1024;
    const size_t matrix_size = M * N * sizeof(float);
    const size_t output_size = M * sizeof(float);
    
    std::cout << "\nMatrix size: " << M << " x " << N << std::endl;
    std::cout << "Memory: " << matrix_size / (1024.0 * 1024.0) << " MB" << std::endl;
    
    // Allocate and initialize host memory
    std::vector<float> h_input(M * N);
    std::vector<float> h_output(M, 0.0f);
    
    initializeData(h_input, M, N);
    
    // Allocate device memory
    float *d_input, *d_output;
    cudaMalloc(&d_input, matrix_size);
    cudaMalloc(&d_output, output_size);
    
    // Copy input data to device
    cudaMemcpy(d_input, h_input.data(), matrix_size, cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, output_size);
    
    // Launch kernel
    dim3 grid((M + 127) / 128, (N + 127) / 128);
    dim3 block(256);
    
    std::cout << "\nLaunching kernel..." << std::endl;
    std::cout << "Grid: (" << grid.x << ", " << grid.y << ", " << grid.z << ")" << std::endl;
    std::cout << "Block: (" << block.x << ", " << block.y << ", " << block.z << ")" << std::endl;
    
    // Warm-up
    basicTMALoadKernel<<<grid, block>>>(d_input, d_output, M, N);
    cudaDeviceSynchronize();
    
    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    const int num_iterations = 100;
    
    cudaEventRecord(start);
    for (int i = 0; i < num_iterations; i++) {
        basicTMALoadKernel<<<grid, block>>>(d_input, d_output, M, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    float avg_time = milliseconds / num_iterations;
    
    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
        return 1;
    }
    
    // Copy results back
    cudaMemcpy(h_output.data(), d_output, output_size, cudaMemcpyDeviceToHost);
    
    // Verify results
    std::cout << "\nVerifying results..." << std::endl;
    bool correct = verifyResults(h_output, h_input, M, N);
    
    if (correct) {
        std::cout << "✓ Results are correct!" << std::endl;
    } else {
        std::cout << "✗ Results are incorrect!" << std::endl;
        return 1;
    }
    
    // Performance metrics
    float bytes_transferred = matrix_size * 2;  // Read + Write
    float bandwidth = (bytes_transferred / 1e9) / (avg_time / 1000.0);
    
    std::cout << "\nPerformance:" << std::endl;
    std::cout << "  Average time: " << avg_time << " ms" << std::endl;
    std::cout << "  Bandwidth: " << bandwidth << " GB/s" << std::endl;
    std::cout << "  Throughput: " << (M * N / 1e9) / (avg_time / 1000.0) << " GElements/s" << std::endl;
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    std::cout << "\n✓ Example completed successfully!" << std::endl;
    
    return 0;
}

