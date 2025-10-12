// File: 02_gpu_profiler_demo.cu
// Description: Demonstration of custom GPU profiling library
// Chapter: 24 - Comprehensive Performance Optimization and Tuning
//
// This program demonstrates the usage of the custom GPU profiler
// with hierarchical timing regions and automatic statistical analysis.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include "gpu_profiler.h"

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// Simple kernels for demonstration
__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

__global__ void vector_mul(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] * B[idx];
    }
}

__global__ void vector_scale(float* A, float scale, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        A[idx] *= scale;
    }
}

// Preprocessing function
void preprocess_data(float* d_data, int N, dim3 grid, dim3 block) {
    GPU_PROFILE_SCOPE("Preprocessing");
    
    {
        GPU_PROFILE_SCOPE("Initialize");
        vector_scale<<<grid, block>>>(d_data, 1.0f, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// Main computation function
void compute(const float* d_A, const float* d_B, float* d_C, float* d_temp, 
             int N, dim3 grid, dim3 block) {
    GPU_PROFILE_SCOPE("Computation");
    
    {
        GPU_PROFILE_SCOPE("Vector Add");
        vector_add<<<grid, block>>>(d_A, d_B, d_temp, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    
    {
        GPU_PROFILE_SCOPE("Vector Multiply");
        vector_mul<<<grid, block>>>(d_temp, d_B, d_C, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// Postprocessing function
void postprocess_data(float* d_data, int N, dim3 grid, dim3 block) {
    GPU_PROFILE_SCOPE("Postprocessing");
    
    {
        GPU_PROFILE_SCOPE("Normalize");
        vector_scale<<<grid, block>>>(d_data, 0.5f, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// Complete pipeline
void run_pipeline(const float* d_A, const float* d_B, float* d_C, float* d_temp,
                  int N, dim3 grid, dim3 block) {
    GPU_PROFILE_SCOPE("Complete Pipeline");
    
    preprocess_data(d_temp, N, grid, block);
    compute(d_A, d_B, d_C, d_temp, N, grid, block);
    postprocess_data(d_C, N, grid, block);
}

int main() {
    std::cout << "GPU Profiler Demonstration" << std::endl;
    std::cout << "Chapter 24: Comprehensive Performance Optimization\n" << std::endl;
    
    // Configuration
    const int N = 1024 * 1024;  // 1M elements
    const int num_iterations = 10;
    const int threadsPerBlock = 256;
    const int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    
    dim3 block(threadsPerBlock);
    dim3 grid(blocksPerGrid);
    
    std::cout << "Configuration:" << std::endl;
    std::cout << "  Elements: " << N << std::endl;
    std::cout << "  Iterations: " << num_iterations << std::endl;
    std::cout << "  Threads per block: " << threadsPerBlock << std::endl;
    std::cout << "  Blocks per grid: " << blocksPerGrid << std::endl;
    std::cout << std::endl;
    
    // Allocate device memory
    float *d_A, *d_B, *d_C, *d_temp;
    CUDA_CHECK(cudaMalloc(&d_A, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_temp, N * sizeof(float)));
    
    // Initialize data
    std::vector<float> h_A(N, 1.0f);
    std::vector<float> h_B(N, 2.0f);
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    
    std::cout << "Running " << num_iterations << " iterations..." << std::endl;
    std::cout << std::endl;
    
    // Run multiple iterations to collect statistics
    for (int iter = 0; iter < num_iterations; iter++) {
        GPU_PROFILE_SCOPE("Iteration");
        run_pipeline(d_A, d_B, d_C, d_temp, N, grid, block);
    }
    
    // Generate profiling report
    GPU_PROFILE_REPORT();
    
    // Verify results
    std::vector<float> h_C(N);
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, N * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Expected result: ((A + B) * B) * 0.5 = ((1 + 2) * 2) * 0.5 = 3.0
    float expected = 3.0f;
    bool correct = true;
    for (int i = 0; i < std::min(10, N); i++) {
        if (std::abs(h_C[i] - expected) > 1e-5) {
            std::cout << "Verification failed at index " << i 
                      << ": expected " << expected 
                      << ", got " << h_C[i] << std::endl;
            correct = false;
            break;
        }
    }
    
    if (correct) {
        std::cout << "✓ Results verified successfully!" << std::endl;
    }
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_temp));
    
    std::cout << "\nDemo complete!" << std::endl;
    
    return 0;
}

