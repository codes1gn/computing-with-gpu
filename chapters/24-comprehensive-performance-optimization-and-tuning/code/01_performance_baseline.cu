// File: 01_performance_baseline.cu
// Description: Performance baseline testing framework
// Chapter: 24 - Comprehensive Performance Optimization and Tuning
//
// This program demonstrates how to establish a reliable performance baseline
// for GPU kernels, including warmup, multiple runs, and statistical analysis.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>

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

// Simple vector addition kernel for demonstration
__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

// Performance baseline testing class
class PerformanceBaseline {
private:
    std::string test_name_;
    int num_warmup_runs_;
    int num_test_runs_;
    std::vector<float> execution_times_;
    
public:
    PerformanceBaseline(const std::string& name, 
                       int warmup = 5, 
                       int test_runs = 100)
        : test_name_(name)
        , num_warmup_runs_(warmup)
        , num_test_runs_(test_runs) {
        execution_times_.reserve(test_runs);
    }
    
    // Execute performance test
    template<typename Func>
    void run(Func kernel_func) {
        std::cout << "========================================" << std::endl;
        std::cout << "Performance Baseline: " << test_name_ << std::endl;
        std::cout << "========================================" << std::endl;
        
        // Step 1: Warmup runs
        std::cout << "Running " << num_warmup_runs_ 
                  << " warmup iterations..." << std::endl;
        for (int i = 0; i < num_warmup_runs_; i++) {
            kernel_func();
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        
        // Step 2: Timed runs
        std::cout << "Running " << num_test_runs_ 
                  << " timed iterations..." << std::endl;
        for (int i = 0; i < num_test_runs_; i++) {
            cudaEvent_t start, stop;
            CUDA_CHECK(cudaEventCreate(&start));
            CUDA_CHECK(cudaEventCreate(&stop));
            
            CUDA_CHECK(cudaEventRecord(start));
            kernel_func();
            CUDA_CHECK(cudaEventRecord(stop));
            
            CUDA_CHECK(cudaEventSynchronize(stop));
            
            float milliseconds = 0;
            CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
            execution_times_.push_back(milliseconds);
            
            CUDA_CHECK(cudaEventDestroy(start));
            CUDA_CHECK(cudaEventDestroy(stop));
        }
        
        std::cout << "Timing complete!" << std::endl;
    }
    
    // Statistical analysis
    void report() {
        if (execution_times_.empty()) {
            std::cout << "No timing data available!" << std::endl;
            return;
        }
        
        // Calculate statistics
        float sum = 0.0f;
        float min_time = execution_times_[0];
        float max_time = execution_times_[0];
        
        for (float t : execution_times_) {
            sum += t;
            min_time = std::min(min_time, t);
            max_time = std::max(max_time, t);
        }
        
        float mean = sum / execution_times_.size();
        
        // Calculate standard deviation
        float variance = 0.0f;
        for (float t : execution_times_) {
            variance += (t - mean) * (t - mean);
        }
        variance /= execution_times_.size();
        float stddev = std::sqrt(variance);
        
        // Calculate median
        std::vector<float> sorted_times = execution_times_;
        std::sort(sorted_times.begin(), sorted_times.end());
        float median = sorted_times[sorted_times.size() / 2];
        
        // Output report
        std::cout << "\n========================================" << std::endl;
        std::cout << "Performance Baseline Report" << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "Test Name:         " << test_name_ << std::endl;
        std::cout << "Number of runs:    " << execution_times_.size() << std::endl;
        std::cout << "Mean time:         " << mean << " ms" << std::endl;
        std::cout << "Median time:       " << median << " ms" << std::endl;
        std::cout << "Min time:          " << min_time << " ms" << std::endl;
        std::cout << "Max time:          " << max_time << " ms" << std::endl;
        std::cout << "Std deviation:     " << stddev << " ms" << std::endl;
        std::cout << "Coefficient of variation: " 
                  << (stddev / mean * 100.0f) << "%" << std::endl;
        std::cout << "========================================\n" << std::endl;
        
        // Warning if variation is too high
        if (stddev / mean > 0.05) {
            std::cout << "WARNING: High variation detected (>5%)!" << std::endl;
            std::cout << "Consider increasing warmup runs or checking system load." << std::endl;
        }
    }
    
    float get_mean_time() const {
        if (execution_times_.empty()) return 0.0f;
        float sum = 0.0f;
        for (float t : execution_times_) {
            sum += t;
        }
        return sum / execution_times_.size();
    }
};

// Verify results
bool verify_results(const float* baseline, const float* optimized, int size, float tolerance = 1e-5) {
    int errors = 0;
    float max_error = 0.0f;
    
    for (int i = 0; i < size; i++) {
        float error = std::abs(baseline[i] - optimized[i]);
        max_error = std::max(max_error, error);
        
        if (error > tolerance) {
            errors++;
            if (errors <= 10) {  // Only print first 10 errors
                std::cout << "Error at index " << i 
                          << ": baseline=" << baseline[i]
                          << ", optimized=" << optimized[i]
                          << ", error=" << error << std::endl;
            }
        }
    }
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "Verification Results" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Total elements:    " << size << std::endl;
    std::cout << "Errors found:      " << errors << std::endl;
    std::cout << "Max error:         " << max_error << std::endl;
    std::cout << "Status:            " << (errors == 0 ? "PASS" : "FAIL") << std::endl;
    std::cout << "========================================\n" << std::endl;
    
    return errors == 0;
}

// Compare performance
void compare_performance(const std::string& baseline_name,
                        const std::string& optimized_name,
                        float baseline_time,
                        float optimized_time) {
    float speedup = baseline_time / optimized_time;
    float improvement = (baseline_time - optimized_time) / baseline_time * 100.0f;
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "Performance Comparison" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << baseline_name << ":  " << baseline_time << " ms" << std::endl;
    std::cout << optimized_name << ": " << optimized_time << " ms" << std::endl;
    std::cout << "Speedup:           " << speedup << "x" << std::endl;
    std::cout << "Improvement:       " << improvement << "%" << std::endl;
    std::cout << "========================================\n" << std::endl;
}

int main() {
    std::cout << "Performance Baseline Testing Framework" << std::endl;
    std::cout << "Chapter 24: Comprehensive Performance Optimization\n" << std::endl;
    
    // Test parameters
    const int N = 1024 * 1024;  // 1M elements
    const int threadsPerBlock = 256;
    const int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    
    // Allocate device memory
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, N * sizeof(float)));
    
    // Initialize data
    std::vector<float> h_A(N, 1.0f);
    std::vector<float> h_B(N, 2.0f);
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    
    // Create baseline test
    PerformanceBaseline baseline("Vector Addition", 5, 100);
    
    // Run baseline test
    baseline.run([&]() {
        vector_add<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    });
    
    // Report results
    baseline.report();
    
    // Verify results
    std::vector<float> h_C(N);
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, N * sizeof(float), cudaMemcpyDeviceToHost));
    
    std::vector<float> h_expected(N, 3.0f);
    verify_results(h_expected.data(), h_C.data(), N);
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    
    std::cout << "Baseline testing complete!" << std::endl;
    
    return 0;
}

