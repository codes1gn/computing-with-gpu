/**
 * @file 03_coord_shape.cu
 * @brief Demonstrates Coord and Shape working together in CuTe
 * 
 * This example shows:
 * - Boundary checking (compile-time and runtime)
 * - Coordinate to linear index conversion
 * - Multi-dimensional iteration patterns
 * - Pattern matching between Coord and Shape
 * - Hierarchical coordinate systems
 */

#include <cute/tensor.hpp>
#include <iostream>
#include <cassert>

using namespace cute;

/**
 * Test 1: Boundary Checking
 * Demonstrates how to check if a Coord is within a Shape's bounds
 */
void test_boundary_checking() {
    std::cout << "\n=== Test 1: Boundary Checking ===" << std::endl;
    
    auto shape = make_shape(_16{}, _32{});
    std::cout << "Shape: (" << get<0>(shape) << ", " << get<1>(shape) << ")" << std::endl;
    
    // Valid coordinate
    auto coord1 = make_coord(_5{}, _10{});
    auto check1 = coord1 < shape;
    std::cout << "\nCoord (" << get<0>(coord1) << ", " << get<1>(coord1) << "):" << std::endl;
    std::cout << "  Element-wise check: (" << get<0>(check1) << ", " << get<1>(check1) << ")" << std::endl;
    
    // Check all dimensions
    bool all_valid1 = get<0>(check1) && get<1>(check1);
    std::cout << "  All dimensions valid: " << (all_valid1 ? "YES" : "NO") << std::endl;
    
    // Invalid coordinate (first dimension out of bounds)
    auto coord2 = make_coord(_20{}, _10{});
    auto check2 = coord2 < shape;
    std::cout << "\nCoord (" << get<0>(coord2) << ", " << get<1>(coord2) << "):" << std::endl;
    std::cout << "  Element-wise check: (" << get<0>(check2) << ", " << get<1>(check2) << ")" << std::endl;
    
    bool all_valid2 = get<0>(check2) && get<1>(check2);
    std::cout << "  All dimensions valid: " << (all_valid2 ? "YES" : "NO") << std::endl;
    
    // Compile-time boundary checking
    std::cout << "\n--- Compile-time Checking ---" << std::endl;
    auto static_coord = make_coord(_5{}, _10{});
    auto static_shape = make_shape(_16{}, _32{});
    
    // This check happens at compile time
    constexpr bool is_valid = get<0>(static_coord) < get<0>(static_shape) &&
                              get<1>(static_coord) < get<1>(static_shape);
    std::cout << "Static coord (" << get<0>(static_coord) << ", " << get<1>(static_coord) 
              << ") is valid: " << (is_valid ? "YES" : "NO") << std::endl;
    std::cout << "  (This check was performed at compile time!)" << std::endl;
}

/**
 * Test 2: Coordinate to Linear Index Conversion
 * Shows how Coord and Shape work with Stride to compute linear indices
 */
void test_coord_to_index() {
    std::cout << "\n=== Test 2: Coord to Linear Index ===" << std::endl;
    
    // Define a 16x32 matrix
    auto shape = make_shape(_16{}, _32{});
    std::cout << "Matrix shape: " << get<0>(shape) << " x " << get<1>(shape) << std::endl;
    
    // Row-major stride: (32, 1)
    auto stride_row = make_stride(_32{}, _1{});
    std::cout << "Row-major stride: (" << get<0>(stride_row) << ", " << get<1>(stride_row) << ")" << std::endl;
    
    // Column-major stride: (1, 16)
    auto stride_col = make_stride(_1{}, _16{});
    std::cout << "Column-major stride: (" << get<0>(stride_col) << ", " << get<1>(stride_col) << ")" << std::endl;
    
    // Test coordinate
    auto coord = make_coord(_3{}, _5{});
    std::cout << "\nCoordinate: (" << get<0>(coord) << ", " << get<1>(coord) << ")" << std::endl;
    
    // Compute linear index for row-major
    auto idx_row = get<0>(coord) * get<0>(stride_row) + get<1>(coord) * get<1>(stride_row);
    std::cout << "  Row-major index: " << idx_row << " (= 3*32 + 5*1 = " << 3*32 + 5 << ")" << std::endl;
    
    // Compute linear index for column-major
    auto idx_col = get<0>(coord) * get<0>(stride_col) + get<1>(coord) * get<1>(stride_col);
    std::cout << "  Column-major index: " << idx_col << " (= 3*1 + 5*16 = " << 3 + 5*16 << ")" << std::endl;
    
    // Using Layout for automatic conversion
    std::cout << "\n--- Using Layout ---" << std::endl;
    auto layout_row = make_layout(shape, stride_row);
    auto layout_col = make_layout(shape, stride_col);
    
    int idx_row_auto = layout_row(coord);
    int idx_col_auto = layout_col(coord);
    
    std::cout << "Layout(row-major)(coord): " << idx_row_auto << std::endl;
    std::cout << "Layout(col-major)(coord): " << idx_col_auto << std::endl;
    
    // Verify compile-time computation
    static_assert(idx_row == 101, "Row-major index should be 101");
    static_assert(idx_col == 83, "Column-major index should be 83");
    std::cout << "\n(All index computations were done at compile time!)" << std::endl;
}

/**
 * Test 3: Multi-dimensional Iteration
 * Demonstrates different ways to iterate over all coordinates in a Shape
 */
void test_multidim_iteration() {
    std::cout << "\n=== Test 3: Multi-dimensional Iteration ===" << std::endl;
    
    auto shape = make_shape(_4{}, _3{});
    std::cout << "Shape: " << get<0>(shape) << " x " << get<1>(shape) << std::endl;
    std::cout << "Total elements: " << size(shape) << std::endl;
    
    // Method 1: Linear iteration with index-to-coord conversion
    std::cout << "\n--- Method 1: Linear Iteration ---" << std::endl;
    std::cout << "Iterating through all " << size(shape) << " elements:" << std::endl;
    
    for (int i = 0; i < size(shape); ++i) {
        // Convert linear index to coordinate
        int row = i / get<1>(shape);
        int col = i % get<1>(shape);
        auto coord = make_coord(row, col);
        
        if (i < 6) {  // Print first few
            std::cout << "  i=" << i << " -> coord(" << get<0>(coord) << ", " << get<1>(coord) << ")" << std::endl;
        } else if (i == 6) {
            std::cout << "  ..." << std::endl;
        }
    }
    
    // Method 2: Nested loop iteration
    std::cout << "\n--- Method 2: Nested Loops ---" << std::endl;
    std::cout << "Row-major traversal:" << std::endl;
    
    int count = 0;
    for (int i = 0; i < get<0>(shape); ++i) {
        for (int j = 0; j < get<1>(shape); ++j) {
            auto coord = make_coord(i, j);
            if (count < 6) {
                std::cout << "  (" << get<0>(coord) << ", " << get<1>(coord) << ")";
                if ((count + 1) % 3 == 0) std::cout << std::endl;
            }
            count++;
        }
    }
    if (count >= 6) std::cout << "  ..." << std::endl;
    
    // Method 3: Column-major traversal
    std::cout << "\n--- Method 3: Column-major Traversal ---" << std::endl;
    count = 0;
    for (int j = 0; j < get<1>(shape); ++j) {
        for (int i = 0; i < get<0>(shape); ++i) {
            auto coord = make_coord(i, j);
            if (count < 6) {
                std::cout << "  (" << get<0>(coord) << ", " << get<1>(coord) << ")";
                if ((count + 1) % 3 == 0) std::cout << std::endl;
            }
            count++;
        }
    }
    if (count >= 6) std::cout << "  ..." << std::endl;
}

/**
 * Test 4: Pattern Matching
 * Shows how Coord and Shape structures must match
 */
void test_pattern_matching() {
    std::cout << "\n=== Test 4: Pattern Matching ===" << std::endl;
    
    // Flat shape and coord
    auto flat_shape = make_shape(_16{}, _32{});
    auto flat_coord = make_coord(_5{}, _10{});
    
    std::cout << "Flat structure:" << std::endl;
    std::cout << "  Shape: (" << get<0>(flat_shape) << ", " << get<1>(flat_shape) << ")" << std::endl;
    std::cout << "  Coord: (" << get<0>(flat_coord) << ", " << get<1>(flat_coord) << ")" << std::endl;
    std::cout << "  Ranks match: " << (rank(flat_shape) == rank(flat_coord) ? "YES" : "NO") << std::endl;
    
    // Nested shape and coord
    std::cout << "\nNested structure:" << std::endl;
    auto nested_shape = make_shape(
        make_shape(_4{}, _4{}),
        make_shape(_16{}, _16{})
    );
    auto nested_coord = make_coord(
        make_coord(_2{}, _3{}),
        make_coord(_5{}, _7{})
    );
    
    std::cout << "  Shape: ((" << get<0>(get<0>(nested_shape)) << ", " << get<1>(get<0>(nested_shape))
              << "), (" << get<0>(get<1>(nested_shape)) << ", " << get<1>(get<1>(nested_shape)) << "))" << std::endl;
    std::cout << "  Coord: ((" << get<0>(get<0>(nested_coord)) << ", " << get<1>(get<0>(nested_coord))
              << "), (" << get<0>(get<1>(nested_coord)) << ", " << get<1>(get<1>(nested_coord)) << "))" << std::endl;
    std::cout << "  Outer ranks match: " << (rank(nested_shape) == rank(nested_coord) ? "YES" : "NO") << std::endl;
    std::cout << "  Inner ranks match: " << (rank(get<0>(nested_shape)) == rank(get<0>(nested_coord)) ? "YES" : "NO") << std::endl;
    
    // Demonstrate structure mismatch (conceptually)
    std::cout << "\nStructure mismatch example:" << std::endl;
    std::cout << "  Nested shape with flat coord would cause issues" << std::endl;
    std::cout << "  CuTe's type system prevents such mismatches at compile time" << std::endl;
}

/**
 * Test 5: Hierarchical Coordinate Systems
 * Practical example: tiled matrix access
 */
void test_hierarchical_coords() {
    std::cout << "\n=== Test 5: Hierarchical Coordinate Systems ===" << std::endl;
    
    // Scenario: 64x64 matrix divided into 4x4 blocks of 16x16 tiles
    std::cout << "Scenario: 64x64 matrix = 4x4 blocks × 16x16 tiles" << std::endl;
    
    auto tile_shape = make_shape(_16{}, _16{});
    auto grid_shape = make_shape(_4{}, _4{});
    auto matrix_shape = make_shape(grid_shape, tile_shape);
    
    std::cout << "\nHierarchical shape:" << std::endl;
    std::cout << "  Grid: " << get<0>(grid_shape) << " x " << get<1>(grid_shape) << " blocks" << std::endl;
    std::cout << "  Tile: " << get<0>(tile_shape) << " x " << get<1>(tile_shape) << " elements/block" << std::endl;
    std::cout << "  Total: " << size(matrix_shape) << " elements" << std::endl;
    
    // Access element at block (2, 3), position (5, 7) within block
    auto block_coord = make_coord(_2{}, _3{});
    auto elem_coord = make_coord(_5{}, _7{});
    auto hier_coord = make_coord(block_coord, elem_coord);
    
    std::cout << "\nAccessing element:" << std::endl;
    std::cout << "  Block: (" << get<0>(block_coord) << ", " << get<1>(block_coord) << ")" << std::endl;
    std::cout << "  Position in block: (" << get<0>(elem_coord) << ", " << get<1>(elem_coord) << ")" << std::endl;
    
    // Compute global position
    int global_row = get<0>(block_coord) * get<0>(tile_shape) + get<0>(elem_coord);
    int global_col = get<1>(block_coord) * get<1>(tile_shape) + get<1>(elem_coord);
    
    std::cout << "  Global position: (" << global_row << ", " << global_col << ")" << std::endl;
    std::cout << "  Verification: (2*16+5, 3*16+7) = (" << 2*16+5 << ", " << 3*16+7 << ")" << std::endl;
    
    // Using Layout for automatic computation
    auto tile_stride = make_stride(_16{}, _1{});
    auto grid_stride = make_stride(_1024{}, _16{});  // 64*16=1024, 16
    auto matrix_stride = make_stride(grid_stride, tile_stride);
    auto layout = make_layout(matrix_shape, matrix_stride);
    
    int linear_idx = layout(hier_coord);
    std::cout << "\nLinear index (via Layout): " << linear_idx << std::endl;
    
    // Manual calculation for verification
    int manual_idx = (get<0>(block_coord) * get<0>(grid_stride) + get<1>(block_coord) * get<1>(grid_stride)) +
                     (get<0>(elem_coord) * get<0>(tile_stride) + get<1>(elem_coord) * get<1>(tile_stride));
    std::cout << "Manual calculation: " << manual_idx << std::endl;
    std::cout << "Match: " << (linear_idx == manual_idx ? "YES" : "NO") << std::endl;
}

/**
 * Test 6: Practical Application - Matrix Traversal
 * Shows a realistic use case of Coord and Shape
 */
void test_matrix_traversal() {
    std::cout << "\n=== Test 6: Matrix Traversal Application ===" << std::endl;
    
    // Small matrix for demonstration
    constexpr int M = 4, N = 6;
    auto shape = make_shape(Int<M>{}, Int<N>{});
    auto stride = make_stride(Int<N>{}, _1{});
    auto layout = make_layout(shape, stride);
    
    std::cout << "Matrix: " << M << " x " << N << " (row-major)" << std::endl;
    std::cout << "Total elements: " << size(shape) << std::endl;
    
    // Simulate matrix data
    int matrix[M * N];
    for (int i = 0; i < M * N; ++i) {
        matrix[i] = i;
    }
    
    std::cout << "\nMatrix contents (using Coord and Layout):" << std::endl;
    for (int i = 0; i < M; ++i) {
        std::cout << "  Row " << i << ": ";
        for (int j = 0; j < N; ++j) {
            auto coord = make_coord(i, j);
            int idx = layout(coord);
            std::cout << matrix[idx] << " ";
        }
        std::cout << std::endl;
    }
    
    // Demonstrate boundary-safe access
    std::cout << "\nBoundary-safe access:" << std::endl;
    auto test_coords = {
        make_coord(2, 3),   // Valid
        make_coord(0, 5),   // Valid (edge)
        make_coord(3, 5),   // Valid (corner)
        make_coord(4, 0),   // Invalid (row out of bounds)
        make_coord(0, 6)    // Invalid (col out of bounds)
    };
    
    for (const auto& coord : test_coords) {
        bool valid = (get<0>(coord) < M) && (get<1>(coord) < N);
        std::cout << "  Coord(" << get<0>(coord) << ", " << get<1>(coord) << "): ";
        if (valid) {
            int idx = layout(coord);
            std::cout << "Valid, value = " << matrix[idx] << std::endl;
        } else {
            std::cout << "OUT OF BOUNDS" << std::endl;
        }
    }
}

int main() {
    std::cout << "CuTe Coord and Shape Synergy Demo" << std::endl;
    std::cout << "===================================" << std::endl;
    
    test_boundary_checking();
    test_coord_to_index();
    test_multidim_iteration();
    test_pattern_matching();
    test_hierarchical_coords();
    test_matrix_traversal();
    
    std::cout << "\n=== All Tests Completed ===" << std::endl;
    
    return 0;
}

