// File: 02_simple_kernel.cu
// Description: Simple vector addition kernel for profiling
// Chapter: 01 - GPU Physical Architecture In-Depth
//
// This program implements a basic vector addition kernel that will be
// used to demonstrate hardware utilization using Nsight Compute.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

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

// Vector addition kernel
// Each thread computes one element of the output vector
__global__ void vectorAdd(const float* A, const float* B, float* C, int N) {
    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Boundary check
    if (idx < N) {
        // Perform vector addition
        C[idx] = A[idx] + B[idx];
    }
}

// Initialize vector with random values
void initializeVector(float* vec, int N) {
    for (int i = 0; i < N; i++) {
        vec[i] = (float)rand() / RAND_MAX;
    }
}

// Verify results on CPU
bool verifyResults(const float* A, const float* B, const float* C, int N) {
    const float epsilon = 1e-5f;
    for (int i = 0; i < N; i++) {
        float expected = A[i] + B[i];
        if (fabs(C[i] - expected) > epsilon) {
            fprintf(stderr, "Verification failed at index %d: "
                    "expected %.6f, got %.6f\n", i, expected, C[i]);
            return false;
        }
    }
    return true;
}

// Measure kernel execution time
float measureKernelTime(const float* d_A, const float* d_B, float* d_C, 
                        int N, int blockSize, int numIterations) {
    // Calculate grid dimensions
    int gridSize = (N + blockSize - 1) / blockSize;
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    // Warm-up run
    vectorAdd<<<gridSize, blockSize>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Timed runs
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < numIterations; i++) {
        vectorAdd<<<gridSize, blockSize>>>(d_A, d_B, d_C, N);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    // Calculate elapsed time
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    // Clean up events
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return milliseconds / numIterations;
}

int main(int argc, char** argv) {
    printf("Simple Vector Addition Kernel\n");
    printf("Chapter 01: GPU Physical Architecture In-Depth\n\n");
    
    // Parse command line arguments
    int N = 1 << 24;  // Default: 16M elements
    int blockSize = 256;  // Default block size
    int numIterations = 100;  // Number of iterations for timing
    
    if (argc > 1) N = atoi(argv[1]);
    if (argc > 2) blockSize = atoi(argv[2]);
    if (argc > 3) numIterations = atoi(argv[3]);
    
    printf("Configuration:\n");
    printf("  Vector size:       %d elements (%.2f MB per vector)\n", 
           N, N * sizeof(float) / (1024.0 * 1024.0));
    printf("  Block size:        %d threads\n", blockSize);
    printf("  Grid size:         %d blocks\n", (N + blockSize - 1) / blockSize);
    printf("  Iterations:        %d\n\n", numIterations);
    
    // Get GPU properties
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("  Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("  Number of SMs:      %d\n", prop.multiProcessorCount);
    printf("  Max Threads per SM: %d\n\n", prop.maxThreadsPerMultiProcessor);
    
    // Allocate host memory
    size_t bytes = N * sizeof(float);
    float* h_A = (float*)malloc(bytes);
    float* h_B = (float*)malloc(bytes);
    float* h_C = (float*)malloc(bytes);
    
    if (!h_A || !h_B || !h_C) {
        fprintf(stderr, "Failed to allocate host memory!\n");
        return 1;
    }
    
    // Initialize vectors
    srand(time(NULL));
    printf("Initializing vectors...\n");
    initializeVector(h_A, N);
    initializeVector(h_B, N);
    
    // Allocate device memory
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    
    // Copy data to device
    printf("Copying data to device...\n");
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));
    
    // Measure kernel execution time
    printf("Running kernel...\n");
    float avgTime = measureKernelTime(d_A, d_B, d_C, N, blockSize, numIterations);
    
    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    
    // Verify results
    printf("Verifying results...\n");
    if (verifyResults(h_A, h_B, h_C, N)) {
        printf("✓ Verification PASSED!\n\n");
    } else {
        printf("✗ Verification FAILED!\n\n");
        return 1;
    }
    
    // Display performance metrics
    printf("Performance Metrics:\n");
    printf("  Average kernel time:    %.4f ms\n", avgTime);
    printf("  Throughput:             %.2f GFLOPS\n", 
           (N / (avgTime * 1e-3)) / 1e9);
    printf("  Memory bandwidth:       %.2f GB/s\n",
           (3 * bytes / (avgTime * 1e-3)) / 1e9);
    
    // Calculate theoretical peak bandwidth
    float peakBandwidth = 2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1e6;
    float bandwidthUtilization = ((3 * bytes / (avgTime * 1e-3)) / 1e9) / peakBandwidth * 100;
    printf("  Peak bandwidth:         %.2f GB/s\n", peakBandwidth);
    printf("  Bandwidth utilization:  %.2f%%\n\n", bandwidthUtilization);
    
    // Calculate occupancy
    int maxThreadsPerSM = prop.maxThreadsPerMultiProcessor;
    int gridSize = (N + blockSize - 1) / blockSize;
    int blocksPerSM = maxThreadsPerSM / blockSize;
    int activeWarps = (blockSize / prop.warpSize) * blocksPerSM;
    int maxWarps = maxThreadsPerSM / prop.warpSize;
    float theoreticalOccupancy = (float)activeWarps / maxWarps * 100;
    
    printf("Occupancy Analysis:\n");
    printf("  Threads per block:      %d\n", blockSize);
    printf("  Warps per block:        %d\n", blockSize / prop.warpSize);
    printf("  Max blocks per SM:      %d\n", blocksPerSM);
    printf("  Active warps per SM:    %d\n", activeWarps);
    printf("  Max warps per SM:       %d\n", maxWarps);
    printf("  Theoretical occupancy:  %.2f%%\n\n", theoreticalOccupancy);
    
    printf("Note: Use Nsight Compute to get actual hardware metrics:\n");
    printf("  ncu --set full ./02_simple_kernel\n\n");
    
    // Clean up
    free(h_A);
    free(h_B);
    free(h_C);
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    
    printf("Execution completed successfully!\n");
    return 0;
}

