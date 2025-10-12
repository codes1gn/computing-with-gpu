/**
 * @file 04_multidim_indexing.cu
 * @brief Demonstrates multi-dimensional indexing with CuTe
 * 
 * This example shows:
 * - Matrix indexing (2D)
 * - Tensor indexing (3D, 4D, 5D)
 * - Tiled/blocked matrix access
 * - Different memory layouts (row-major, column-major, custom)
 * - Practical applications in deep learning and scientific computing
 */

#include <cute/tensor.hpp>
#include <iostream>
#include <iomanip>
#include <vector>

using namespace cute;

/**
 * Test 1: Basic Matrix Indexing
 * Demonstrates 2D indexing with different layouts
 */
void test_matrix_indexing() {
    std::cout << "\n=== Test 1: Matrix Indexing ===" << std::endl;
    
    constexpr int M = 4, N = 5;
    auto shape = make_shape(Int<M>{}, Int<N>{});
    
    // Row-major layout
    auto stride_row = make_stride(Int<N>{}, _1{});
    auto layout_row = make_layout(shape, stride_row);
    
    // Column-major layout
    auto stride_col = make_stride(_1{}, Int<M>{});
    auto layout_col = make_layout(shape, stride_col);
    
    std::cout << "Matrix shape: " << M << " x " << N << std::endl;
    std::cout << "\nRow-major layout (C/C++ style):" << std::endl;
    std::cout << "  Stride: (" << get<0>(stride_row) << ", " << get<1>(stride_row) << ")" << std::endl;
    
    // Create sample data
    std::vector<int> data_row(M * N);
    for (int i = 0; i < M * N; ++i) data_row[i] = i;
    
    auto tensor_row = make_tensor(data_row.data(), layout_row);
    
    std::cout << "  Matrix contents:" << std::endl;
    for (int i = 0; i < M; ++i) {
        std::cout << "    ";
        for (int j = 0; j < N; ++j) {
            auto coord = make_coord(i, j);
            std::cout << std::setw(3) << tensor_row(coord) << " ";
        }
        std::cout << std::endl;
    }
    
    std::cout << "\nColumn-major layout (Fortran/MATLAB style):" << std::endl;
    std::cout << "  Stride: (" << get<0>(stride_col) << ", " << get<1>(stride_col) << ")" << std::endl;
    
    std::vector<int> data_col(M * N);
    for (int i = 0; i < M * N; ++i) data_col[i] = i;
    
    auto tensor_col = make_tensor(data_col.data(), layout_col);
    
    std::cout << "  Matrix contents:" << std::endl;
    for (int i = 0; i < M; ++i) {
        std::cout << "    ";
        for (int j = 0; j < N; ++j) {
            auto coord = make_coord(i, j);
            std::cout << std::setw(3) << tensor_col(coord) << " ";
        }
        std::cout << std::endl;
    }
    
    // Show the difference
    std::cout << "\nSame coordinate, different linear indices:" << std::endl;
    auto test_coord = make_coord(2, 3);
    std::cout << "  Coord(" << get<0>(test_coord) << ", " << get<1>(test_coord) << "):" << std::endl;
    std::cout << "    Row-major index: " << layout_row(test_coord) << " (value: " << tensor_row(test_coord) << ")" << std::endl;
    std::cout << "    Col-major index: " << layout_col(test_coord) << " (value: " << tensor_col(test_coord) << ")" << std::endl;
}

/**
 * Test 2: 3D Tensor Indexing
 * Common in image processing and video
 */
void test_3d_tensor() {
    std::cout << "\n=== Test 2: 3D Tensor Indexing ===" << std::endl;
    
    // Image batch: (Batch, Height, Width)
    constexpr int B = 2, H = 3, W = 4;
    auto shape = make_shape(Int<B>{}, Int<H>{}, Int<W>{});
    auto stride = make_stride(Int<H * W>{}, Int<W>{}, _1{});
    auto layout = make_layout(shape, stride);
    
    std::cout << "3D Tensor shape (B, H, W): " << B << " x " << H << " x " << W << std::endl;
    std::cout << "Total elements: " << size(shape) << std::endl;
    std::cout << "Stride: (" << get<0>(stride) << ", " << get<1>(stride) << ", " << get<2>(stride) << ")" << std::endl;
    
    // Create sample data
    std::vector<float> data(B * H * W);
    for (int i = 0; i < B * H * W; ++i) {
        data[i] = static_cast<float>(i) * 0.1f;
    }
    
    auto tensor = make_tensor(data.data(), layout);
    
    std::cout << "\nTensor contents:" << std::endl;
    for (int b = 0; b < B; ++b) {
        std::cout << "  Batch " << b << ":" << std::endl;
        for (int h = 0; h < H; ++h) {
            std::cout << "    ";
            for (int w = 0; w < W; ++w) {
                auto coord = make_coord(b, h, w);
                std::cout << std::fixed << std::setprecision(1) << std::setw(4) << tensor(coord) << " ";
            }
            std::cout << std::endl;
        }
    }
    
    // Access specific elements
    std::cout << "\nAccessing specific elements:" << std::endl;
    auto coords = {
        make_coord(0, 0, 0),  // First element
        make_coord(0, 1, 2),  // Middle of first batch
        make_coord(1, 2, 3)   // Last element
    };
    
    for (const auto& coord : coords) {
        std::cout << "  tensor(" << get<0>(coord) << ", " << get<1>(coord) << ", " << get<2>(coord) << ") = "
                  << tensor(coord) << std::endl;
    }
}

/**
 * Test 3: 4D Tensor (Deep Learning Format)
 * NCHW format: (Batch, Channels, Height, Width)
 */
void test_4d_tensor_nchw() {
    std::cout << "\n=== Test 3: 4D Tensor (NCHW Format) ===" << std::endl;
    
    constexpr int N = 2, C = 3, H = 4, W = 4;
    auto shape = make_shape(Int<N>{}, Int<C>{}, Int<H>{}, Int<W>{});
    
    // NCHW stride (most common in PyTorch)
    auto stride = make_stride(Int<C * H * W>{}, Int<H * W>{}, Int<W>{}, _1{});
    auto layout = make_layout(shape, stride);
    
    std::cout << "4D Tensor shape (N, C, H, W): " << N << " x " << C << " x " << H << " x " << W << std::endl;
    std::cout << "Total elements: " << size(shape) << std::endl;
    std::cout << "Memory layout: NCHW (PyTorch style)" << std::endl;
    std::cout << "Stride: (" << get<0>(stride) << ", " << get<1>(stride) << ", " 
              << get<2>(stride) << ", " << get<3>(stride) << ")" << std::endl;
    
    // Create sample data
    std::vector<float> data(N * C * H * W);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(i);
    }
    
    auto tensor = make_tensor(data.data(), layout);
    
    // Show a slice: first batch, first channel
    std::cout << "\nSample slice [batch=0, channel=0]:" << std::endl;
    for (int h = 0; h < H; ++h) {
        std::cout << "  ";
        for (int w = 0; w < W; ++w) {
            auto coord = make_coord(0, 0, h, w);
            std::cout << std::setw(5) << std::fixed << std::setprecision(0) << tensor(coord) << " ";
        }
        std::cout << std::endl;
    }
    
    // Access pattern: iterate over channels for a specific spatial location
    std::cout << "\nChannel values at position (batch=0, h=1, w=2):" << std::endl;
    for (int c = 0; c < C; ++c) {
        auto coord = make_coord(0, c, 1, 2);
        std::cout << "  Channel " << c << ": " << tensor(coord) << std::endl;
    }
}

/**
 * Test 4: Alternative 4D Layout (NHWC)
 * NHWC format: (Batch, Height, Width, Channels)
 */
void test_4d_tensor_nhwc() {
    std::cout << "\n=== Test 4: 4D Tensor (NHWC Format) ===" << std::endl;
    
    constexpr int N = 2, H = 4, W = 4, C = 3;
    auto shape = make_shape(Int<N>{}, Int<H>{}, Int<W>{}, Int<C>{});
    
    // NHWC stride (common in TensorFlow)
    auto stride = make_stride(Int<H * W * C>{}, Int<W * C>{}, Int<C>{}, _1{});
    auto layout = make_layout(shape, stride);
    
    std::cout << "4D Tensor shape (N, H, W, C): " << N << " x " << H << " x " << W << " x " << C << std::endl;
    std::cout << "Total elements: " << size(shape) << std::endl;
    std::cout << "Memory layout: NHWC (TensorFlow style)" << std::endl;
    std::cout << "Stride: (" << get<0>(stride) << ", " << get<1>(stride) << ", " 
              << get<2>(stride) << ", " << get<3>(stride) << ")" << std::endl;
    
    std::vector<float> data(N * H * W * C);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(i);
    }
    
    auto tensor = make_tensor(data.data(), layout);
    
    // Show RGB values at a few pixels
    std::cout << "\nRGB values at different pixels (batch=0):" << std::endl;
    for (int h = 0; h < 2; ++h) {
        for (int w = 0; w < 2; ++w) {
            std::cout << "  Pixel(" << h << ", " << w << "): [";
            for (int c = 0; c < C; ++c) {
                auto coord = make_coord(0, h, w, c);
                std::cout << std::fixed << std::setprecision(0) << tensor(coord);
                if (c < C - 1) std::cout << ", ";
            }
            std::cout << "]" << std::endl;
        }
    }
}

/**
 * Test 5: Tiled Matrix Access
 * Demonstrates hierarchical indexing for blocked matrices
 */
void test_tiled_matrix() {
    std::cout << "\n=== Test 5: Tiled Matrix Access ===" << std::endl;
    
    // 8x8 matrix divided into 2x2 blocks of 4x4 tiles
    constexpr int TILE_M = 4, TILE_N = 4;
    constexpr int GRID_M = 2, GRID_N = 2;
    
    auto tile_shape = make_shape(Int<TILE_M>{}, Int<TILE_N>{});
    auto grid_shape = make_shape(Int<GRID_M>{}, Int<GRID_N>{});
    auto matrix_shape = make_shape(grid_shape, tile_shape);
    
    std::cout << "Matrix: " << GRID_M * TILE_M << " x " << GRID_N * TILE_N << std::endl;
    std::cout << "Tiling: " << GRID_M << " x " << GRID_N << " blocks of " 
              << TILE_M << " x " << TILE_N << " tiles" << std::endl;
    std::cout << "Total elements: " << size(matrix_shape) << std::endl;
    
    // Define hierarchical stride
    constexpr int MATRIX_N = GRID_N * TILE_N;
    auto tile_stride = make_stride(Int<MATRIX_N>{}, _1{});
    auto grid_stride = make_stride(Int<TILE_M * MATRIX_N>{}, Int<TILE_N>{});
    auto matrix_stride = make_stride(grid_stride, tile_stride);
    auto layout = make_layout(matrix_shape, matrix_stride);
    
    // Create sample data
    std::vector<int> data(GRID_M * TILE_M * GRID_N * TILE_N);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<int>(i);
    }
    
    auto tensor = make_tensor(data.data(), layout);
    
    // Access using hierarchical coordinates
    std::cout << "\nAccessing elements with hierarchical coordinates:" << std::endl;
    
    // Block (0, 0), element (0, 0) - top-left of top-left block
    auto coord1 = make_coord(make_coord(0, 0), make_coord(0, 0));
    std::cout << "  Block(0,0), Elem(0,0): " << tensor(coord1) << std::endl;
    
    // Block (0, 0), element (3, 3) - bottom-right of top-left block
    auto coord2 = make_coord(make_coord(0, 0), make_coord(3, 3));
    std::cout << "  Block(0,0), Elem(3,3): " << tensor(coord2) << std::endl;
    
    // Block (1, 1), element (0, 0) - top-left of bottom-right block
    auto coord3 = make_coord(make_coord(1, 1), make_coord(0, 0));
    std::cout << "  Block(1,1), Elem(0,0): " << tensor(coord3) << std::endl;
    
    // Block (1, 1), element (3, 3) - bottom-right of bottom-right block (last element)
    auto coord4 = make_coord(make_coord(1, 1), make_coord(3, 3));
    std::cout << "  Block(1,1), Elem(3,3): " << tensor(coord4) << std::endl;
    
    // Print one block
    std::cout << "\nContents of Block(0, 1):" << std::endl;
    for (int i = 0; i < TILE_M; ++i) {
        std::cout << "  ";
        for (int j = 0; j < TILE_N; ++j) {
            auto coord = make_coord(make_coord(0, 1), make_coord(i, j));
            std::cout << std::setw(3) << tensor(coord) << " ";
        }
        std::cout << std::endl;
    }
}

/**
 * Test 6: Practical Application - Convolution Window
 * Shows how to index a sliding window for convolution
 */
void test_convolution_window() {
    std::cout << "\n=== Test 6: Convolution Window Indexing ===" << std::endl;
    
    // Input: 6x6 image
    constexpr int H = 6, W = 6;
    auto input_shape = make_shape(Int<H>{}, Int<W>{});
    auto input_stride = make_stride(Int<W>{}, _1{});
    auto input_layout = make_layout(input_shape, input_stride);
    
    // Create sample input
    std::vector<float> input_data(H * W);
    for (int i = 0; i < H * W; ++i) {
        input_data[i] = static_cast<float>(i);
    }
    
    auto input = make_tensor(input_data.data(), input_layout);
    
    std::cout << "Input image (" << H << " x " << W << "):" << std::endl;
    for (int h = 0; h < H; ++h) {
        std::cout << "  ";
        for (int w = 0; w < W; ++w) {
            auto coord = make_coord(h, w);
            std::cout << std::setw(5) << std::fixed << std::setprecision(0) << input(coord) << " ";
        }
        std::cout << std::endl;
    }
    
    // 3x3 convolution kernel
    constexpr int KH = 3, KW = 3;
    std::cout << "\nConvolution kernel size: " << KH << " x " << KW << std::endl;
    
    // Extract a 3x3 window at position (1, 2)
    constexpr int start_h = 1, start_w = 2;
    std::cout << "\nExtracting " << KH << "x" << KW << " window at position (" 
              << start_h << ", " << start_w << "):" << std::endl;
    
    for (int kh = 0; kh < KH; ++kh) {
        std::cout << "  ";
        for (int kw = 0; kw < KW; ++kw) {
            auto coord = make_coord(start_h + kh, start_w + kw);
            std::cout << std::setw(5) << std::fixed << std::setprecision(0) << input(coord) << " ";
        }
        std::cout << std::endl;
    }
    
    // Show valid window positions (with padding=0)
    constexpr int out_h = H - KH + 1;
    constexpr int out_w = W - KW + 1;
    std::cout << "\nNumber of valid window positions: " << out_h << " x " << out_w << " = " << out_h * out_w << std::endl;
    std::cout << "Window top-left corners:" << std::endl;
    for (int h = 0; h < out_h; ++h) {
        std::cout << "  ";
        for (int w = 0; w < out_w; ++w) {
            std::cout << "(" << h << "," << w << ") ";
        }
        std::cout << std::endl;
    }
}

int main() {
    std::cout << "CuTe Multi-dimensional Indexing Demo" << std::endl;
    std::cout << "=====================================" << std::endl;
    
    test_matrix_indexing();
    test_3d_tensor();
    test_4d_tensor_nchw();
    test_4d_tensor_nhwc();
    test_tiled_matrix();
    test_convolution_window();
    
    std::cout << "\n=== All Tests Completed ===" << std::endl;
    
    return 0;
}

