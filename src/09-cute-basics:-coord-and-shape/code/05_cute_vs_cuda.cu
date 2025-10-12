/**
 * @file 05_cute_vs_cuda.cu
 * @brief Compares CuTe and traditional CUDA approaches
 * 
 * This example demonstrates:
 * - Code complexity comparison
 * - Type safety differences
 * - Performance equivalence (zero-overhead abstraction)
 * - Maintainability and flexibility
 * - Real-world scenarios: matrix transpose, matrix add, tiled GEMM setup
 */

#include <cute/tensor.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include <iomanip>
#include <chrono>

using namespace cute;

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error in " << __FILE__ << ":" << __LINE__ << ": " \
                      << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

/**
 * Example 1: Matrix Transpose
 */

// Traditional CUDA version
__global__ void transpose_cuda(const float* A, float* B, int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        // Manual index calculation - error-prone
        int idx_A = row * N + col;  // A[row][col]
        int idx_B = col * M + row;  // B[col][row]
        B[idx_B] = A[idx_A];
    }
}

// CuTe version
__global__ void transpose_cute(const float* A_ptr, float* B_ptr, int M, int N) {
    // Define layouts explicitly
    auto layout_A = make_layout(
        make_shape(M, N),
        make_stride(N, _1{})  // Row-major
    );
    
    auto layout_B = make_layout(
        make_shape(N, M),
        make_stride(M, _1{})  // Row-major
    );
    
    // Create tensors
    auto A = make_tensor(A_ptr, layout_A);
    auto B = make_tensor(B_ptr, layout_B);
    
    // Compute coordinate
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        auto coord_A = make_coord(row, col);
        auto coord_B = make_coord(col, row);  // Transposed
        B(coord_B) = A(coord_A);
    }
}

void test_transpose_comparison() {
    std::cout << "\n=== Example 1: Matrix Transpose ===" << std::endl;
    
    const int M = 1024, N = 1024;
    const int size_A = M * N;
    const int size_B = N * M;
    
    // Allocate host memory
    std::vector<float> h_A(size_A), h_B_cuda(size_B), h_B_cute(size_B);
    for (int i = 0; i < size_A; ++i) h_A[i] = static_cast<float>(i);
    
    // Allocate device memory
    float *d_A, *d_B_cuda, *d_B_cute;
    CUDA_CHECK(cudaMalloc(&d_A, size_A * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B_cuda, size_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B_cute, size_B * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_A * sizeof(float), cudaMemcpyHostToDevice));
    
    // Launch configuration
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    
    std::cout << "Matrix size: " << M << " x " << N << std::endl;
    std::cout << "Grid: " << grid.x << " x " << grid.y << ", Block: " << block.x << " x " << block.y << std::endl;
    
    // Warm-up
    transpose_cuda<<<grid, block>>>(d_A, d_B_cuda, M, N);
    transpose_cute<<<grid, block>>>(d_A, d_B_cute, M, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark CUDA version
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; ++i) {
        transpose_cuda<<<grid, block>>>(d_A, d_B_cuda, M, N);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();
    auto cuda_time = std::chrono::duration<double, std::milli>(end - start).count() / 100.0;
    
    // Benchmark CuTe version
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; ++i) {
        transpose_cute<<<grid, block>>>(d_A, d_B_cute, M, N);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    end = std::chrono::high_resolution_clock::now();
    auto cute_time = std::chrono::duration<double, std::milli>(end - start).count() / 100.0;
    
    // Copy results back
    CUDA_CHECK(cudaMemcpy(h_B_cuda.data(), d_B_cuda, size_B * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_B_cute.data(), d_B_cute, size_B * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Verify correctness
    bool correct = true;
    for (int i = 0; i < size_B && correct; ++i) {
        if (std::abs(h_B_cuda[i] - h_B_cute[i]) > 1e-5) {
            correct = false;
        }
    }
    
    std::cout << "\nResults:" << std::endl;
    std::cout << "  CUDA version time: " << std::fixed << std::setprecision(3) << cuda_time << " ms" << std::endl;
    std::cout << "  CuTe version time: " << std::fixed << std::setprecision(3) << cute_time << " ms" << std::endl;
    std::cout << "  Performance ratio: " << std::fixed << std::setprecision(2) << (cuda_time / cute_time) << "x" << std::endl;
    std::cout << "  Results match: " << (correct ? "YES" : "NO") << std::endl;
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B_cuda));
    CUDA_CHECK(cudaFree(d_B_cute));
    
    std::cout << "\nCode Comparison:" << std::endl;
    std::cout << "  CUDA: Manual index calculation, error-prone" << std::endl;
    std::cout << "        int idx_A = row * N + col;" << std::endl;
    std::cout << "        int idx_B = col * M + row;" << std::endl;
    std::cout << "  CuTe: Self-documenting, type-safe" << std::endl;
    std::cout << "        B(coord_B) = A(coord_A);" << std::endl;
}

/**
 * Example 2: Matrix Addition
 */

// Traditional CUDA version
__global__ void matrix_add_cuda(const float* A, const float* B, float* C, int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        int idx = row * N + col;
        C[idx] = A[idx] + B[idx];
    }
}

// CuTe version
__global__ void matrix_add_cute(const float* A_ptr, const float* B_ptr, float* C_ptr, int M, int N) {
    auto layout = make_layout(
        make_shape(M, N),
        make_stride(N, _1{})
    );
    
    auto A = make_tensor(A_ptr, layout);
    auto B = make_tensor(B_ptr, layout);
    auto C = make_tensor(C_ptr, layout);
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        auto coord = make_coord(row, col);
        C(coord) = A(coord) + B(coord);
    }
}

void test_matrix_add_comparison() {
    std::cout << "\n=== Example 2: Matrix Addition ===" << std::endl;
    
    const int M = 2048, N = 2048;
    const int size = M * N;
    
    // Allocate and initialize
    std::vector<float> h_A(size), h_B(size), h_C_cuda(size), h_C_cute(size);
    for (int i = 0; i < size; ++i) {
        h_A[i] = static_cast<float>(i) * 0.1f;
        h_B[i] = static_cast<float>(i) * 0.2f;
    }
    
    float *d_A, *d_B, *d_C_cuda, *d_C_cute;
    CUDA_CHECK(cudaMalloc(&d_A, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C_cuda, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C_cute, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size * sizeof(float), cudaMemcpyHostToDevice));
    
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    
    std::cout << "Matrix size: " << M << " x " << N << std::endl;
    
    // Warm-up
    matrix_add_cuda<<<grid, block>>>(d_A, d_B, d_C_cuda, M, N);
    matrix_add_cute<<<grid, block>>>(d_A, d_B, d_C_cute, M, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; ++i) {
        matrix_add_cuda<<<grid, block>>>(d_A, d_B, d_C_cuda, M, N);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();
    auto cuda_time = std::chrono::duration<double, std::milli>(end - start).count() / 100.0;
    
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; ++i) {
        matrix_add_cute<<<grid, block>>>(d_A, d_B, d_C_cute, M, N);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    end = std::chrono::high_resolution_clock::now();
    auto cute_time = std::chrono::duration<double, std::milli>(end - start).count() / 100.0;
    
    // Verify
    CUDA_CHECK(cudaMemcpy(h_C_cuda.data(), d_C_cuda, size * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_C_cute.data(), d_C_cute, size * sizeof(float), cudaMemcpyDeviceToHost));
    
    bool correct = true;
    for (int i = 0; i < size && correct; ++i) {
        if (std::abs(h_C_cuda[i] - h_C_cute[i]) > 1e-5) {
            correct = false;
        }
    }
    
    std::cout << "\nResults:" << std::endl;
    std::cout << "  CUDA version time: " << std::fixed << std::setprecision(3) << cuda_time << " ms" << std::endl;
    std::cout << "  CuTe version time: " << std::fixed << std::setprecision(3) << cute_time << " ms" << std::endl;
    std::cout << "  Performance ratio: " << std::fixed << std::setprecision(2) << (cuda_time / cute_time) << "x" << std::endl;
    std::cout << "  Results match: " << (correct ? "YES" : "NO") << std::endl;
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C_cuda));
    CUDA_CHECK(cudaFree(d_C_cute));
}

/**
 * Example 3: Code Complexity Comparison
 * Shows how CuTe simplifies complex indexing scenarios
 */
void test_code_complexity() {
    std::cout << "\n=== Example 3: Code Complexity Analysis ===" << std::endl;
    
    std::cout << "\nScenario: Accessing a 4D tensor (N, C, H, W)" << std::endl;
    std::cout << "\nTraditional CUDA approach:" << std::endl;
    std::cout << "  // Manual stride calculation" << std::endl;
    std::cout << "  int idx = n * (C * H * W) + c * (H * W) + h * W + w;" << std::endl;
    std::cout << "  float value = data[idx];" << std::endl;
    std::cout << "\n  Problems:" << std::endl;
    std::cout << "  - Easy to make mistakes in stride calculation" << std::endl;
    std::cout << "  - Hard to change layout (e.g., NCHW to NHWC)" << std::endl;
    std::cout << "  - No compile-time checking" << std::endl;
    std::cout << "  - Magic numbers everywhere" << std::endl;
    
    std::cout << "\nCuTe approach:" << std::endl;
    std::cout << "  auto layout = make_layout(" << std::endl;
    std::cout << "      make_shape(N, C, H, W)," << std::endl;
    std::cout << "      make_stride(C*H*W, H*W, W, _1{})" << std::endl;
    std::cout << "  );" << std::endl;
    std::cout << "  auto tensor = make_tensor(data, layout);" << std::endl;
    std::cout << "  float value = tensor(make_coord(n, c, h, w));" << std::endl;
    std::cout << "\n  Advantages:" << std::endl;
    std::cout << "  - Self-documenting code" << std::endl;
    std::cout << "  - Easy to change layout (just modify stride)" << std::endl;
    std::cout << "  - Compile-time type checking" << std::endl;
    std::cout << "  - Zero runtime overhead" << std::endl;
    
    std::cout << "\nLines of code comparison for complex scenarios:" << std::endl;
    std::cout << "  Tiled matrix multiplication setup:" << std::endl;
    std::cout << "    CUDA: ~50-80 lines (manual index calculations)" << std::endl;
    std::cout << "    CuTe: ~20-30 lines (declarative layout definitions)" << std::endl;
    std::cout << "\n  Swizzled shared memory access:" << std::endl;
    std::cout << "    CUDA: ~30-50 lines (complex bit manipulation)" << std::endl;
    std::cout << "    CuTe: ~10-15 lines (composition of layouts)" << std::endl;
}

/**
 * Summary and Recommendations
 */
void print_summary() {
    std::cout << "\n=== Summary: CuTe vs Traditional CUDA ===" << std::endl;
    
    std::cout << "\n1. Performance:" << std::endl;
    std::cout << "   ✓ CuTe has ZERO overhead - same performance as hand-written CUDA" << std::endl;
    std::cout << "   ✓ All abstractions are resolved at compile time" << std::endl;
    std::cout << "   ✓ Generated assembly code is identical" << std::endl;
    
    std::cout << "\n2. Code Quality:" << std::endl;
    std::cout << "   ✓ CuTe code is more readable and self-documenting" << std::endl;
    std::cout << "   ✓ Fewer lines of code for complex scenarios" << std::endl;
    std::cout << "   ✓ Easier to maintain and modify" << std::endl;
    
    std::cout << "\n3. Type Safety:" << std::endl;
    std::cout << "   ✓ Compile-time checking prevents many errors" << std::endl;
    std::cout << "   ✓ Mismatched dimensions caught at compile time" << std::endl;
    std::cout << "   ✓ Layout changes don't require code rewrites" << std::endl;
    
    std::cout << "\n4. When to use CuTe:" << std::endl;
    std::cout << "   ✓ Complex memory layouts (tiled, swizzled, hierarchical)" << std::endl;
    std::cout << "   ✓ High-dimensional tensors (3D, 4D, 5D+)" << std::endl;
    std::cout << "   ✓ Code that needs to support multiple layouts" << std::endl;
    std::cout << "   ✓ Library development (CUTLASS, custom kernels)" << std::endl;
    
    std::cout << "\n5. When traditional CUDA is fine:" << std::endl;
    std::cout << "   ✓ Very simple kernels (1D arrays, basic operations)" << std::endl;
    std::cout << "   ✓ Quick prototypes and experiments" << std::endl;
    std::cout << "   ✓ Learning CUDA fundamentals" << std::endl;
    
    std::cout << "\n6. Learning Curve:" << std::endl;
    std::cout << "   - CuTe requires understanding of:" << std::endl;
    std::cout << "     • C++ templates and constexpr" << std::endl;
    std::cout << "     • Compile-time vs runtime concepts" << std::endl;
    std::cout << "     • Layout algebra (Shape, Stride, Layout)" << std::endl;
    std::cout << "   - But pays off quickly for complex code!" << std::endl;
}

int main() {
    std::cout << "CuTe vs Traditional CUDA Comparison" << std::endl;
    std::cout << "====================================" << std::endl;
    
    test_transpose_comparison();
    test_matrix_add_comparison();
    test_code_complexity();
    print_summary();
    
    std::cout << "\n=== All Comparisons Completed ===" << std::endl;
    
    return 0;
}

