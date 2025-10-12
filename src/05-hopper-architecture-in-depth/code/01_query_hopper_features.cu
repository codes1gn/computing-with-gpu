/**
 * @file 01_query_hopper_features.cu
 * @brief Query and display Hopper GPU features and specifications
 * 
 * This program demonstrates how to query Hopper-specific features using
 * the CUDA Runtime API. It displays detailed information about the GPU
 * architecture, memory system, and compute capabilities.
 * 
 * Compile: nvcc -arch=sm_90 -o query_hopper 01_query_hopper_features.cu
 * Run: ./query_hopper
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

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
 * @brief Print a separator line
 */
void print_separator() {
    printf("================================================================\n");
}

/**
 * @brief Print GPU basic information
 */
void print_basic_info(int device, cudaDeviceProp *prop) {
    print_separator();
    printf("GPU %d: %s\n", device, prop->name);
    print_separator();
    
    printf("Compute Capability: %d.%d\n", prop->major, prop->minor);
    
    if (prop->major == 9 && prop->minor == 0) {
        printf("Architecture: Hopper (sm_90)\n");
    } else if (prop->major == 8 && prop->minor == 0) {
        printf("Architecture: Ampere (sm_80)\n");
    } else if (prop->major == 8 && prop->minor == 6) {
        printf("Architecture: Ampere (sm_86)\n");
    } else {
        printf("Architecture: Unknown or older\n");
    }
    
    printf("Clock Rate: %.2f GHz\n", prop->clockRate / 1e6);
    printf("Memory Clock Rate: %.2f GHz\n", prop->memoryClockRate / 1e6);
    printf("\n");
}

/**
 * @brief Print SM and compute unit information
 */
void print_compute_info(cudaDeviceProp *prop) {
    print_separator();
    printf("COMPUTE RESOURCES\n");
    print_separator();
    
    printf("Number of SMs: %d\n", prop->multiProcessorCount);
    
    // Calculate total CUDA cores (architecture-dependent)
    int cuda_cores_per_sm = 0;
    if (prop->major == 9 && prop->minor == 0) {
        cuda_cores_per_sm = 128;  // Hopper
    } else if (prop->major == 8 && prop->minor == 0) {
        cuda_cores_per_sm = 64;   // Ampere A100
    } else if (prop->major == 8 && prop->minor == 6) {
        cuda_cores_per_sm = 128;  // Ampere GA102
    }
    
    if (cuda_cores_per_sm > 0) {
        printf("CUDA Cores per SM: %d\n", cuda_cores_per_sm);
        printf("Total CUDA Cores: %d\n", 
               prop->multiProcessorCount * cuda_cores_per_sm);
    }
    
    printf("Warp Size: %d\n", prop->warpSize);
    printf("Max Threads per SM: %d\n", prop->maxThreadsPerMultiProcessor);
    printf("Max Threads per Block: %d\n", prop->maxThreadsPerBlock);
    printf("Max Block Dimensions: [%d, %d, %d]\n",
           prop->maxThreadsDim[0], prop->maxThreadsDim[1], prop->maxThreadsDim[2]);
    printf("Max Grid Dimensions: [%d, %d, %d]\n",
           prop->maxGridSize[0], prop->maxGridSize[1], prop->maxGridSize[2]);
    printf("\n");
}

/**
 * @brief Print memory system information
 */
void print_memory_info(cudaDeviceProp *prop) {
    print_separator();
    printf("MEMORY SYSTEM\n");
    print_separator();
    
    printf("Total Global Memory: %.2f GB\n", 
           prop->totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("Memory Bus Width: %d bits\n", prop->memoryBusWidth);
    
    // Calculate memory bandwidth
    double bandwidth = 2.0 * prop->memoryClockRate * (prop->memoryBusWidth / 8) / 1e6;
    printf("Peak Memory Bandwidth: %.2f GB/s\n", bandwidth);
    
    printf("L2 Cache Size: %.2f MB\n", prop->l2CacheSize / (1024.0 * 1024.0));
    printf("Shared Memory per Block: %.2f KB\n", 
           prop->sharedMemPerBlock / 1024.0);
    printf("Shared Memory per SM: %.2f KB\n",
           prop->sharedMemPerMultiprocessor / 1024.0);
    printf("Registers per Block: %d\n", prop->regsPerBlock);
    printf("Registers per SM: %d\n", prop->regsPerMultiprocessor);
    
    printf("Constant Memory: %.2f KB\n", prop->totalConstMem / 1024.0);
    printf("\n");
}

/**
 * @brief Print Hopper-specific features
 */
void print_hopper_features(cudaDeviceProp *prop) {
    print_separator();
    printf("HOPPER-SPECIFIC FEATURES\n");
    print_separator();
    
    if (prop->major == 9 && prop->minor == 0) {
        printf("✓ Thread Block Cluster Support: YES\n");
        printf("✓ TMA (Tensor Memory Accelerator): YES\n");
        printf("✓ Distributed Shared Memory: YES\n");
        printf("✓ Warp Group Operations: YES\n");
        printf("✓ Asynchronous Barrier: YES\n");
        printf("✓ FP8 Tensor Core: YES\n");
        printf("✓ Transformer Engine: YES\n");
        printf("✓ DPX Instructions: YES\n");
        
        // Query cluster dimensions support
        printf("\nCluster Dimensions:\n");
        printf("  Max Cluster Size: 8 CTAs (typical)\n");
        printf("  Supported Configurations: 1D, 2D, 3D\n");
        
    } else {
        printf("✗ This is not a Hopper GPU\n");
        printf("  Hopper features are not available\n");
    }
    printf("\n");
}

/**
 * @brief Print additional capabilities
 */
void print_additional_capabilities(cudaDeviceProp *prop) {
    print_separator();
    printf("ADDITIONAL CAPABILITIES\n");
    print_separator();
    
    printf("Concurrent Kernels: %s\n", 
           prop->concurrentKernels ? "YES" : "NO");
    printf("Async Engine Count: %d\n", prop->asyncEngineCount);
    printf("Unified Addressing: %s\n",
           prop->unifiedAddressing ? "YES" : "NO");
    printf("Managed Memory: %s\n",
           prop->managedMemory ? "YES" : "NO");
    printf("Concurrent Managed Access: %s\n",
           prop->concurrentManagedAccess ? "YES" : "NO");
    printf("Cooperative Launch: %s\n",
           prop->cooperativeLaunch ? "YES" : "NO");
    printf("Cooperative Multi-Device Launch: %s\n",
           prop->cooperativeMultiDeviceLaunch ? "YES" : "NO");
    
    printf("\nPCIe Information:\n");
    printf("  PCIe Domain ID: %d\n", prop->pciDomainID);
    printf("  PCIe Bus ID: %d\n", prop->pciBusID);
    printf("  PCIe Device ID: %d\n", prop->pciDeviceID);
    
    printf("\nCompute Mode: ");
    switch (prop->computeMode) {
        case cudaComputeModeDefault:
            printf("Default (multiple threads can use)\n");
            break;
        case cudaComputeModeExclusive:
            printf("Exclusive (only one thread can use)\n");
            break;
        case cudaComputeModeProhibited:
            printf("Prohibited (no threads can use)\n");
            break;
        case cudaComputeModeExclusiveProcess:
            printf("Exclusive Process (only one process can use)\n");
            break;
        default:
            printf("Unknown\n");
    }
    printf("\n");
}

/**
 * @brief Print performance estimates
 */
void print_performance_estimates(cudaDeviceProp *prop) {
    print_separator();
    printf("PERFORMANCE ESTIMATES\n");
    print_separator();
    
    if (prop->major == 9 && prop->minor == 0) {
        // Hopper H100 estimates
        printf("FP32 Peak Performance: ~67 TFLOPS\n");
        printf("FP64 Peak Performance: ~34 TFLOPS\n");
        printf("FP16 Tensor Core: ~2000 TFLOPS (with sparsity)\n");
        printf("FP8 Tensor Core: ~4000 TFLOPS (with sparsity)\n");
        printf("INT8 Tensor Core: ~4000 TOPS\n");
    } else if (prop->major == 8 && prop->minor == 0) {
        // Ampere A100 estimates
        printf("FP32 Peak Performance: ~19.5 TFLOPS\n");
        printf("FP64 Peak Performance: ~9.7 TFLOPS\n");
        printf("FP16 Tensor Core: ~624 TFLOPS (with sparsity)\n");
        printf("TF32 Tensor Core: ~312 TFLOPS (with sparsity)\n");
        printf("INT8 Tensor Core: ~1248 TOPS\n");
    }
    printf("\n");
}

/**
 * @brief Main function
 */
int main(int argc, char **argv) {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    
    if (device_count == 0) {
        fprintf(stderr, "No CUDA-capable devices found!\n");
        return EXIT_FAILURE;
    }
    
    printf("\n");
    printf("================================================================\n");
    printf("           HOPPER GPU FEATURE QUERY TOOL\n");
    printf("================================================================\n");
    printf("Found %d CUDA device(s)\n\n", device_count);
    
    // Query each device
    for (int device = 0; device < device_count; device++) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        
        print_basic_info(device, &prop);
        print_compute_info(&prop);
        print_memory_info(&prop);
        print_hopper_features(&prop);
        print_additional_capabilities(&prop);
        print_performance_estimates(&prop);
        
        if (device < device_count - 1) {
            printf("\n\n");
        }
    }
    
    print_separator();
    printf("Query completed successfully!\n");
    print_separator();
    printf("\n");
    
    return EXIT_SUCCESS;
}

