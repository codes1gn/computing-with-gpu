// File: 01_query_device_properties.cu
// Description: Query and display GPU hardware properties
// Chapter: 01 - GPU Physical Architecture In-Depth
//
// This program demonstrates how to query GPU hardware specifications
// using CUDA Runtime API, providing insights into the physical architecture.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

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

// Helper function to convert bytes to human-readable format
void printMemorySize(size_t bytes) {
    if (bytes >= (1ULL << 30)) {
        printf("%.2f GB", bytes / (double)(1ULL << 30));
    } else if (bytes >= (1ULL << 20)) {
        printf("%.2f MB", bytes / (double)(1ULL << 20));
    } else if (bytes >= (1ULL << 10)) {
        printf("%.2f KB", bytes / (double)(1ULL << 10));
    } else {
        printf("%zu bytes", bytes);
    }
}

// Display detailed GPU properties
void displayDeviceProperties(int deviceId) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));
    
    printf("\n");
    printf("========================================\n");
    printf("GPU Device %d: %s\n", deviceId, prop.name);
    printf("========================================\n\n");
    
    // Compute Capability
    printf("--- Compute Capability ---\n");
    printf("  Compute Capability:        %d.%d\n", prop.major, prop.minor);
    printf("\n");
    
    // Physical Architecture - SM Level
    printf("--- Streaming Multiprocessor (SM) Architecture ---\n");
    printf("  Number of SMs:             %d\n", prop.multiProcessorCount);
    printf("  CUDA Cores per SM:         %d\n", 
           prop.major >= 9 ? 128 : (prop.major >= 8 ? 64 : 64));
    printf("  Total CUDA Cores:          %d\n", 
           prop.multiProcessorCount * (prop.major >= 9 ? 128 : 64));
    printf("  Warp Size:                 %d threads\n", prop.warpSize);
    printf("  Max Warps per SM:          %d\n", prop.maxThreadsPerMultiProcessor / prop.warpSize);
    printf("  Max Threads per SM:        %d\n", prop.maxThreadsPerMultiProcessor);
    printf("  Max Thread Block Size:     %d\n", prop.maxThreadsPerBlock);
    printf("  Max Thread Dimensions:     (%d, %d, %d)\n", 
           prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    printf("  Max Grid Dimensions:       (%d, %d, %d)\n",
           prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
    printf("\n");
    
    // Memory Hierarchy
    printf("--- Memory Hierarchy ---\n");
    
    // Global Memory (HBM)
    printf("  Global Memory (HBM):\n");
    printf("    Total:                   ");
    printMemorySize(prop.totalGlobalMem);
    printf("\n");
    printf("    Memory Clock Rate:       %.2f GHz\n", prop.memoryClockRate / 1e6);
    printf("    Memory Bus Width:        %d-bit\n", prop.memoryBusWidth);
    printf("    Peak Memory Bandwidth:   %.2f GB/s\n", 
           2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1e6);
    printf("\n");
    
    // L2 Cache
    printf("  L2 Cache:\n");
    printf("    Size:                    ");
    printMemorySize(prop.l2CacheSize);
    printf("\n");
    printf("    Persist L2 Cache:        ");
    printMemorySize(prop.persistingL2CacheMaxSize);
    printf("\n\n");
    
    // Shared Memory
    printf("  Shared Memory per Block:\n");
    printf("    Max Size:                ");
    printMemorySize(prop.sharedMemPerBlock);
    printf("\n");
    printf("    Max Size per SM:         ");
    printMemorySize(prop.sharedMemPerMultiprocessor);
    printf("\n");
    if (prop.sharedMemPerBlockOptin > 0) {
        printf("    Max Size (opt-in):       ");
        printMemorySize(prop.sharedMemPerBlockOptin);
        printf("\n");
    }
    printf("\n");
    
    // Registers
    printf("  Registers:\n");
    printf("    Registers per Block:     %d\n", prop.regsPerBlock);
    printf("    Registers per SM:        %d\n", prop.regsPerMultiprocessor);
    printf("\n");
    
    // Constant Memory
    printf("  Constant Memory:           ");
    printMemorySize(prop.totalConstMem);
    printf("\n\n");
    
    // Advanced Features
    printf("--- Advanced Hardware Features ---\n");
    printf("  Concurrent Kernels:        %s\n", prop.concurrentKernels ? "Yes" : "No");
    printf("  Async Engine Count:        %d\n", prop.asyncEngineCount);
    printf("  Unified Addressing:        %s\n", prop.unifiedAddressing ? "Yes" : "No");
    printf("  Managed Memory:            %s\n", prop.managedMemory ? "Yes" : "No");
    printf("  Concurrent Managed Access: %s\n", prop.concurrentManagedAccess ? "Yes" : "No");
    printf("  Cooperative Launch:        %s\n", prop.cooperativeLaunch ? "Yes" : "No");
    printf("  Multi-Device Coop Launch:  %s\n", prop.cooperativeMultiDeviceLaunch ? "Yes" : "No");
    
    // Hopper-specific features (Compute Capability 9.0+)
    if (prop.major >= 9) {
        printf("\n--- Hopper Architecture Features (CC 9.0+) ---\n");
        printf("  Thread Block Cluster:      Supported\n");
        printf("  Distributed Shared Memory: Supported\n");
        printf("  TMA (Tensor Memory Accel): Supported\n");
        printf("  Max Cluster Dimensions:    (%d, %d, %d)\n",
               prop.maxClusterDims[0], prop.maxClusterDims[1], prop.maxClusterDims[2]);
    }
    
    printf("\n");
    
    // Clock Rates
    printf("--- Clock Rates ---\n");
    printf("  GPU Clock Rate:            %.2f GHz\n", prop.clockRate / 1e6);
    printf("  Memory Clock Rate:         %.2f GHz\n", prop.memoryClockRate / 1e6);
    printf("\n");
    
    // PCI Information
    printf("--- PCI Information ---\n");
    printf("  PCI Bus ID:                %d\n", prop.pciBusID);
    printf("  PCI Device ID:             %d\n", prop.pciDeviceID);
    printf("  PCI Domain ID:             %d\n", prop.pciDomainID);
    printf("\n");
}

// Display summary of all available GPUs
void displaySystemSummary() {
    int deviceCount;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    
    printf("\n");
    printf("========================================\n");
    printf("System GPU Summary\n");
    printf("========================================\n");
    printf("Total GPU Devices: %d\n", deviceCount);
    
    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
        printf("  [%d] %s (CC %d.%d, %d SMs, ", 
               i, prop.name, prop.major, prop.minor, prop.multiProcessorCount);
        printMemorySize(prop.totalGlobalMem);
        printf(")\n");
    }
    printf("\n");
}

int main(int argc, char** argv) {
    printf("GPU Hardware Properties Query Tool\n");
    printf("Chapter 01: GPU Physical Architecture In-Depth\n");
    
    // Display system summary
    displaySystemSummary();
    
    // Get device count
    int deviceCount;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    
    if (deviceCount == 0) {
        fprintf(stderr, "No CUDA-capable devices found!\n");
        return 1;
    }
    
    // Display properties for each device
    int deviceToQuery = 0;
    
    // Allow user to specify device via command line
    if (argc > 1) {
        deviceToQuery = atoi(argv[1]);
        if (deviceToQuery < 0 || deviceToQuery >= deviceCount) {
            fprintf(stderr, "Invalid device ID: %d (valid range: 0-%d)\n", 
                    deviceToQuery, deviceCount - 1);
            return 1;
        }
    }
    
    // Display detailed properties
    if (argc > 1) {
        displayDeviceProperties(deviceToQuery);
    } else {
        // Display all devices if no specific device specified
        for (int i = 0; i < deviceCount; i++) {
            displayDeviceProperties(i);
        }
    }
    
    printf("========================================\n");
    printf("Query completed successfully!\n");
    printf("========================================\n\n");
    
    return 0;
}

