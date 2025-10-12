/**
 * @file 03_tma_performance_analysis.cu
 * @brief TMA performance analysis and benchmarking
 * 
 * This example demonstrates:
 * - TMA bandwidth measurement
 * - TMA latency analysis
 * - Performance comparison with different configurations
 * - Bottleneck identification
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
#include <chrono>
#include <iomanip>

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
 * Kernel to measure TMA bandwidth
 * 
 * This kernel performs repeated TMA loads and measures the time,
 * allowing us to calculate effective bandwidth.
 */
__global__ void measure_tma_bandwidth(
    cute::TmaDescriptor const* desc,
    float* dummy_output,
    int num_iterations,
    int tile_size_elements,
    uint64_t* timing_results
) {
    __shared__ float smem[64][64];  // Large enough for different tile sizes
    
    // Warmup
    if (threadIdx.x == 0) {
        for (int i = 0; i < 10; ++i) {
            cute::copy(cute::TMA_LOAD{}, *desc, smem, make_coord(0, 0));
            cute::tma_load_wait<0>();
        }
    }
    __syncthreads();
    
    // Start measurement
    uint64_t start_time = clock64();
    
    for (int i = 0; i < num_iterations; ++i) {
        if (threadIdx.x == 0) {
            // Use different coordinates to avoid cache effects
            int tile_x = i % 4;
            int tile_y = (i / 4) % 4;
            cute::copy(cute::TMA_LOAD{}, *desc, smem, make_coord(tile_x, tile_y));
        }
        cute::tma_load_wait<0>();
        __syncthreads();
        
        // Prevent compiler optimization
        if (threadIdx.x == 0) {
            dummy_output[i] = smem[0][0];
        }
    }
    
    uint64_t end_time = clock64();
    
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        timing_results[0] = end_time - start_time;
    }
}

/**
 * Kernel to measure TMA latency breakdown
 */
__global__ void measure_tma_latency(
    cute::TmaDescriptor const* desc,
    uint64_t* latency_breakdown
) {
    __shared__ float smem[16][16];
    
    // Measure instruction dispatch latency
    uint64_t t0 = clock64();
    
    if (threadIdx.x == 0) {
        // Dispatch TMA instruction
        cute::copy(cute::TMA_LOAD{}, *desc, smem, make_coord(0, 0));
    }
    
    uint64_t t1 = clock64();
    
    // Wait for transfer completion
    cute::tma_load_wait<0>();
    __syncthreads();
    
    uint64_t t2 = clock64();
    
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        latency_breakdown[0] = t1 - t0;  // Dispatch latency
        latency_breakdown[1] = t2 - t1;  // Transfer completion latency
        latency_breakdown[2] = t2 - t0;  // Total latency
    }
}

/**
 * Kernel to test concurrent TMA transfers
 */
__global__ void test_concurrent_transfers(
    cute::TmaDescriptor const* desc,
    float* dummy_output,
    int num_concurrent,
    uint64_t* timing_results
) {
    __shared__ float smem[8][16][16];  // Multiple buffers
    
    uint64_t start_time = clock64();
    
    if (threadIdx.x == 0) {
        // Launch multiple concurrent transfers
        for (int i = 0; i < num_concurrent; ++i) {
            cute::copy(cute::TMA_LOAD{}, *desc, smem[i], 
                      make_coord(i % 4, i / 4));
        }
    }
    
    // Wait for all transfers to complete
    for (int i = 0; i < num_concurrent; ++i) {
        cute::tma_load_wait<0>();
    }
    __syncthreads();
    
    uint64_t end_time = clock64();
    
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        timing_results[0] = end_time - start_time;
        
        // Store some data to prevent optimization
        for (int i = 0; i < num_concurrent; ++i) {
            dummy_output[i] = smem[i][0][0];
        }
    }
}

/**
 * Kernel to analyze cache effects
 */
__global__ void analyze_cache_effects(
    cute::TmaDescriptor const* desc,
    float* dummy_output,
    bool sequential_access,
    int num_accesses,
    uint64_t* timing_results
) {
    __shared__ float smem[16][16];
    
    uint64_t start_time = clock64();
    
    for (int i = 0; i < num_accesses; ++i) {
        if (threadIdx.x == 0) {
            int tile_x, tile_y;
            
            if (sequential_access) {
                // Sequential access (cache friendly)
                tile_x = i % 8;
                tile_y = i / 8;
            } else {
                // Random access (cache unfriendly)
                tile_x = (i * 7) % 8;  // Pseudo-random
                tile_y = (i * 11) % 8;
            }
            
            cute::copy(cute::TMA_LOAD{}, *desc, smem, make_coord(tile_x, tile_y));
        }
        cute::tma_load_wait<0>();
        __syncthreads();
        
        if (threadIdx.x == 0) {
            dummy_output[i] = smem[0][0];
        }
    }
    
    uint64_t end_time = clock64();
    
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        timing_results[0] = end_time - start_time;
    }
}

/**
 * Host function to create TMA descriptor with specific tile size
 */
cute::TmaDescriptor create_descriptor_with_tile_size(
    float* global_ptr,
    int M, int N,
    int tile_M, int tile_N
) {
    cute::TmaDescriptor desc;
    
    auto tensor_layout = make_layout(
        make_shape(M, N),
        make_stride(N, 1)
    );
    
    auto tile_shape = make_shape(tile_M, tile_N);
    
    cute::fill_tma_descriptor(
        desc,
        global_ptr,
        tensor_layout,
        tile_shape,
        cute::Int<sizeof(float)>{}
    );
    
    return desc;
}

/**
 * Test TMA bandwidth with different tile sizes
 */
void test_bandwidth_vs_tile_size() {
    std::cout << "\n=== Bandwidth vs Tile Size Analysis ===" << std::endl;
    
    const int M = 256;
    const int N = 256;
    const int num_iterations = 1000;
    
    struct TileConfig {
        int tile_M, tile_N;
        const char* name;
    };
    
    TileConfig configs[] = {
        {8, 8, "8x8"},
        {16, 16, "16x16"},
        {32, 32, "32x32"},
        {64, 64, "64x64"}
    };
    
    // Allocate device memory
    float* d_input;
    float* d_output;
    uint64_t* d_timing;
    CUDA_CHECK(cudaMalloc(&d_input, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, num_iterations * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_timing, sizeof(uint64_t)));
    
    // Get GPU clock rate
    int clock_rate;
    CUDA_CHECK(cudaDeviceGetAttribute(&clock_rate, cudaDevAttrClockRate, 0));
    
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Tile Size | Bandwidth (GB/s) | Latency (μs) | Efficiency (%)" << std::endl;
    std::cout << "----------|------------------|--------------|---------------" << std::endl;
    
    for (const auto& config : configs) {
        // Create TMA descriptor
        auto desc = create_descriptor_with_tile_size(
            d_input, M, N, config.tile_M, config.tile_N
        );
        
        cute::TmaDescriptor* d_desc;
        CUDA_CHECK(cudaMalloc(&d_desc, sizeof(cute::TmaDescriptor)));
        CUDA_CHECK(cudaMemcpy(d_desc, &desc, sizeof(cute::TmaDescriptor),
                              cudaMemcpyHostToDevice));
        
        // Run benchmark
        int tile_size_elements = config.tile_M * config.tile_N;
        measure_tma_bandwidth<<<1, 256>>>(
            d_desc, d_output, num_iterations, tile_size_elements, d_timing
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Calculate results
        uint64_t total_cycles;
        CUDA_CHECK(cudaMemcpy(&total_cycles, d_timing, sizeof(uint64_t),
                              cudaMemcpyDeviceToHost));
        
        double time_seconds = total_cycles / (double(clock_rate) * 1000.0);
        double bytes_transferred = tile_size_elements * sizeof(float) * num_iterations;
        double bandwidth_gbps = (bytes_transferred / time_seconds) / (1024*1024*1024);
        double latency_us = (time_seconds / num_iterations) * 1e6;
        double efficiency = (bandwidth_gbps / 190.0) * 100.0;  // vs theoretical 190 GB/s
        
        std::cout << std::setw(9) << config.name << " | "
                  << std::setw(16) << bandwidth_gbps << " | "
                  << std::setw(12) << latency_us << " | "
                  << std::setw(13) << efficiency << std::endl;
        
        CUDA_CHECK(cudaFree(d_desc));
    }
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_timing));
}

/**
 * Test TMA latency breakdown
 */
void test_latency_breakdown() {
    std::cout << "\n=== TMA Latency Breakdown ===" << std::endl;
    
    const int M = 64;
    const int N = 64;
    
    // Allocate memory
    float* d_input;
    uint64_t* d_latency;
    CUDA_CHECK(cudaMalloc(&d_input, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_latency, 3 * sizeof(uint64_t)));
    
    // Create descriptor
    auto desc = create_descriptor_with_tile_size(d_input, M, N, 16, 16);
    cute::TmaDescriptor* d_desc;
    CUDA_CHECK(cudaMalloc(&d_desc, sizeof(cute::TmaDescriptor)));
    CUDA_CHECK(cudaMemcpy(d_desc, &desc, sizeof(cute::TmaDescriptor),
                          cudaMemcpyHostToDevice));
    
    // Run latency test
    measure_tma_latency<<<1, 256>>>(d_desc, d_latency);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Get results
    uint64_t latency_data[3];
    CUDA_CHECK(cudaMemcpy(latency_data, d_latency, 3 * sizeof(uint64_t),
                          cudaMemcpyDeviceToHost));
    
    std::cout << "Dispatch Latency:    " << latency_data[0] << " cycles" << std::endl;
    std::cout << "Transfer Latency:    " << latency_data[1] << " cycles" << std::endl;
    std::cout << "Total Latency:       " << latency_data[2] << " cycles" << std::endl;
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_latency));
    CUDA_CHECK(cudaFree(d_desc));
}

/**
 * Test concurrent transfer performance
 */
void test_concurrent_performance() {
    std::cout << "\n=== Concurrent Transfer Performance ===" << std::endl;
    
    const int M = 64;
    const int N = 64;
    
    // Allocate memory
    float* d_input;
    float* d_output;
    uint64_t* d_timing;
    CUDA_CHECK(cudaMalloc(&d_input, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, 8 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_timing, sizeof(uint64_t)));
    
    // Create descriptor
    auto desc = create_descriptor_with_tile_size(d_input, M, N, 16, 16);
    cute::TmaDescriptor* d_desc;
    CUDA_CHECK(cudaMalloc(&d_desc, sizeof(cute::TmaDescriptor)));
    CUDA_CHECK(cudaMemcpy(d_desc, &desc, sizeof(cute::TmaDescriptor),
                          cudaMemcpyHostToDevice));
    
    std::cout << "Concurrent Transfers | Time (cycles) | Speedup" << std::endl;
    std::cout << "--------------------|---------------|--------" << std::endl;
    
    uint64_t baseline_time = 0;
    
    for (int num_concurrent = 1; num_concurrent <= 8; ++num_concurrent) {
        test_concurrent_transfers<<<1, 256>>>(
            d_desc, d_output, num_concurrent, d_timing
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        uint64_t time_cycles;
        CUDA_CHECK(cudaMemcpy(&time_cycles, d_timing, sizeof(uint64_t),
                              cudaMemcpyDeviceToHost));
        
        if (num_concurrent == 1) {
            baseline_time = time_cycles;
        }
        
        double speedup = (double(baseline_time) * num_concurrent) / time_cycles;
        
        std::cout << std::setw(19) << num_concurrent << " | "
                  << std::setw(13) << time_cycles << " | "
                  << std::setw(6) << std::fixed << std::setprecision(2) << speedup << "x"
                  << std::endl;
    }
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_timing));
    CUDA_CHECK(cudaFree(d_desc));
}

/**
 * Test cache effects
 */
void test_cache_effects() {
    std::cout << "\n=== Cache Effects Analysis ===" << std::endl;
    
    const int M = 256;
    const int N = 256;
    const int num_accesses = 100;
    
    // Allocate memory
    float* d_input;
    float* d_output;
    uint64_t* d_timing;
    CUDA_CHECK(cudaMalloc(&d_input, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, num_accesses * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_timing, sizeof(uint64_t)));
    
    // Create descriptor
    auto desc = create_descriptor_with_tile_size(d_input, M, N, 16, 16);
    cute::TmaDescriptor* d_desc;
    CUDA_CHECK(cudaMalloc(&d_desc, sizeof(cute::TmaDescriptor)));
    CUDA_CHECK(cudaMemcpy(d_desc, &desc, sizeof(cute::TmaDescriptor),
                          cudaMemcpyHostToDevice));
    
    // Test sequential access
    analyze_cache_effects<<<1, 256>>>(
        d_desc, d_output, true, num_accesses, d_timing
    );
    CUDA_CHECK(cudaDeviceSynchronize());
    
    uint64_t sequential_time;
    CUDA_CHECK(cudaMemcpy(&sequential_time, d_timing, sizeof(uint64_t),
                          cudaMemcpyDeviceToHost));
    
    // Test random access
    analyze_cache_effects<<<1, 256>>>(
        d_desc, d_output, false, num_accesses, d_timing
    );
    CUDA_CHECK(cudaDeviceSynchronize());
    
    uint64_t random_time;
    CUDA_CHECK(cudaMemcpy(&random_time, d_timing, sizeof(uint64_t),
                          cudaMemcpyDeviceToHost));
    
    double cache_benefit = (double(random_time) / sequential_time) - 1.0;
    
    std::cout << "Sequential Access: " << sequential_time << " cycles" << std::endl;
    std::cout << "Random Access:     " << random_time << " cycles" << std::endl;
    std::cout << "Cache Benefit:     " << std::fixed << std::setprecision(1) 
              << cache_benefit * 100.0 << "%" << std::endl;
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_timing));
    CUDA_CHECK(cudaFree(d_desc));
}

int main() {
    std::cout << "TMA Performance Analysis" << std::endl;
    std::cout << "========================" << std::endl;
    
    // Check GPU capability
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    std::cout << "Device: " << prop.name << std::endl;
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "Memory Clock Rate: " << prop.memoryClockRate / 1000 << " MHz" << std::endl;
    std::cout << "Memory Bus Width: " << prop.memoryBusWidth << " bits" << std::endl;
    
    if (prop.major < 9) {
        std::cout << "Error: TMA requires Hopper architecture (compute capability 9.0+)" << std::endl;
        return 1;
    }
    
    // Run performance tests
    test_bandwidth_vs_tile_size();
    test_latency_breakdown();
    test_concurrent_performance();
    test_cache_effects();
    
    std::cout << "\n=== Performance Analysis Complete ===" << std::endl;
    
    return 0;
}
