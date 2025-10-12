/**
 * @file 02_shape_basic.cu
 * @brief Demonstrates basic Shape operations in CuTe
 * 
 * This example shows:
 * - Creating Shapes (1D, 2D, 3D, nested)
 * - Static vs dynamic Shapes
 * - Shape operations: size(), rank(), get<>()
 * - Nested Shapes for hierarchical data structures
 * - Shape comparisons and transformations
 */

#include <cute/tensor.hpp>
#include <iostream>
#include <cassert>

using namespace cute;

// Helper function to print Shape
template <class Shape>
void print_shape(const char* name, Shape shape) {
    std::cout << name << ": ";
    if constexpr (rank_v<Shape> == 1) {
        std::cout << "(" << get<0>(shape) << ")";
    } else if constexpr (rank_v<Shape> == 2) {
        std::cout << "(" << get<0>(shape) << ", " << get<1>(shape) << ")";
    } else if constexpr (rank_v<Shape> == 3) {
        std::cout << "(" << get<0>(shape) << ", " << get<1>(shape) 
                  << ", " << get<2>(shape) << ")";
    }
    std::cout << ", size=" << size(shape) << ", rank=" << rank(shape) << std::endl;
}

/**
 * Test 1: Creating Shapes
 */
void test_shape_creation() {
    std::cout << "\n=== Test 1: Shape Creation ===" << std::endl;
    
    // 1D Shapes
    auto s1d_static = _32{};                   // Compile-time constant
    auto s1d_runtime = make_shape(32);         // Runtime variable
    
    std::cout << "1D Shapes:" << std::endl;
    std::cout << "  Static: " << s1d_static << ", size=" << size(s1d_static) << std::endl;
    std::cout << "  Runtime: " << s1d_runtime << ", size=" << size(s1d_runtime) << std::endl;
    
    // 2D Shapes
    auto s2d_static = make_shape(_16{}, _32{});  // Both compile-time
    auto s2d_runtime = make_shape(16, 32);       // Both runtime
    auto s2d_mixed = make_shape(_16{}, 32);      // Mixed
    
    print_shape("2D Static", s2d_static);
    print_shape("2D Runtime", s2d_runtime);
    print_shape("2D Mixed", s2d_mixed);
    
    // 3D Shapes
    auto s3d = make_shape(_2{}, _3{}, _4{});
    print_shape("3D Shape", s3d);
    
    // Verify sizes
    static_assert(size(s2d_static) == 512, "Size should be 16*32=512");
    static_assert(size(s3d) == 24, "Size should be 2*3*4=24");
}

/**
 * Test 2: Shape Operations
 */
void test_shape_operations() {
    std::cout << "\n=== Test 2: Shape Operations ===" << std::endl;
    
    auto shape = make_shape(_16{}, _32{}, _64{});
    print_shape("Shape", shape);
    
    // size() - total number of elements
    constexpr int total = size(shape);
    std::cout << "Total elements: " << total << std::endl;
    static_assert(total == 32768, "Size should be 16*32*64=32768");
    
    // rank() - number of dimensions
    constexpr int r = rank(shape);
    std::cout << "Rank (dimensions): " << r << std::endl;
    static_assert(r == 3, "Rank should be 3");
    
    // get<N>() - access specific dimension
    auto dim0 = get<0>(shape);
    auto dim1 = get<1>(shape);
    auto dim2 = get<2>(shape);
    std::cout << "Dimensions: " << dim0 << " x " << dim1 << " x " << dim2 << std::endl;
    
    static_assert(get<0>(shape) == 16, "Dim 0 should be 16");
    static_assert(get<1>(shape) == 32, "Dim 1 should be 32");
    static_assert(get<2>(shape) == 64, "Dim 2 should be 64");
}

/**
 * Test 3: Nested Shapes
 */
void test_nested_shapes() {
    std::cout << "\n=== Test 3: Nested Shapes ===" << std::endl;
    
    // Create nested shape: ((_4, _4), (_16, _16))
    // Represents a 64x64 matrix divided into 4x4 blocks of 16x16 tiles
    auto tile_shape = make_shape(_16{}, _16{});
    auto grid_shape = make_shape(_4{}, _4{});
    auto matrix_shape = make_shape(grid_shape, tile_shape);
    
    std::cout << "Nested Shape Structure:" << std::endl;
    std::cout << "  Grid: " << get<0>(grid_shape) << "x" << get<1>(grid_shape) << " blocks" << std::endl;
    std::cout << "  Tile: " << get<0>(tile_shape) << "x" << get<1>(tile_shape) << " elements per block" << std::endl;
    
    // Total size
    constexpr int total = size(matrix_shape);
    std::cout << "  Total elements: " << total << std::endl;
    static_assert(total == 4096, "Size should be (4*4)*(16*16)=4096");
    
    // Rank of nested shape
    constexpr int r = rank(matrix_shape);
    std::cout << "  Outer rank: " << r << std::endl;
    static_assert(r == 2, "Outer rank should be 2");
    
    // Access nested components
    auto outer_0 = get<0>(matrix_shape);  // grid_shape
    auto outer_1 = get<1>(matrix_shape);  // tile_shape
    
    std::cout << "  Outer[0] size: " << size(outer_0) << std::endl;
    std::cout << "  Outer[1] size: " << size(outer_1) << std::endl;
    
    // Flatten nested shape
    auto flattened = flatten(matrix_shape);
    std::cout << "  Flattened: (" << get<0>(flattened) << ", " << get<1>(flattened)
              << ", " << get<2>(flattened) << ", " << get<3>(flattened) << ")" << std::endl;
    std::cout << "  Flattened size: " << size(flattened) << std::endl;
    
    static_assert(size(matrix_shape) == size(flattened), "Sizes should match");
}

/**
 * Test 4: Static vs Dynamic Shapes
 */
void test_static_vs_dynamic() {
    std::cout << "\n=== Test 4: Static vs Dynamic Shapes ===" << std::endl;
    
    // Static shape - all dimensions known at compile time
    auto static_shape = make_shape(_16{}, _32{});
    constexpr int static_size = size(static_shape);
    std::cout << "Static shape: (" << get<0>(static_shape) << ", " 
              << get<1>(static_shape) << "), size=" << static_size << std::endl;
    std::cout << "  Size computed at compile time" << std::endl;
    
    // Dynamic shape - dimensions known at runtime
    int m = 16, n = 32;
    auto dynamic_shape = make_shape(m, n);
    int dynamic_size = size(dynamic_shape);
    std::cout << "Dynamic shape: (" << get<0>(dynamic_shape) << ", " 
              << get<1>(dynamic_shape) << "), size=" << dynamic_size << std::endl;
    std::cout << "  Size computed at runtime" << std::endl;
    
    // Mixed shape - some dimensions static, some dynamic
    auto mixed_shape = make_shape(_16{}, n);
    int mixed_size = size(mixed_shape);
    std::cout << "Mixed shape: (" << get<0>(mixed_shape) << ", " 
              << get<1>(mixed_shape) << "), size=" << mixed_size << std::endl;
    std::cout << "  Partially computed at compile time" << std::endl;
}

/**
 * Test 5: Shape Comparisons
 */
void test_shape_comparisons() {
    std::cout << "\n=== Test 5: Shape Comparisons ===" << std::endl;
    
    auto s1 = make_shape(_16{}, _32{});
    auto s2 = make_shape(_16{}, _32{});
    auto s3 = make_shape(_32{}, _16{});
    
    print_shape("s1", s1);
    print_shape("s2", s2);
    print_shape("s3", s3);
    
    // Equality
    std::cout << "s1 == s2: " << (s1 == s2) << std::endl;
    std::cout << "s1 == s3: " << (s1 == s3) << std::endl;
    
    // Element-wise comparison
    auto cmp = s1 < s3;
    std::cout << "s1 < s3: (" << get<0>(cmp) << ", " << get<1>(cmp) << ")" << std::endl;
}

/**
 * Test 6: Shape Transformations
 */
void test_shape_transformations() {
    std::cout << "\n=== Test 6: Shape Transformations ===" << std::endl;
    
    auto shape = make_shape(_2{}, _3{}, _4{});
    print_shape("Original", shape);
    
    // Append dimension
    auto appended = append(shape, _5{});
    std::cout << "Appended: (" << get<0>(appended) << ", " << get<1>(appended)
              << ", " << get<2>(appended) << ", " << get<3>(appended) 
              << "), size=" << size(appended) << std::endl;
    
    // Take first N dimensions
    auto prefix = take<2>(shape);
    print_shape("Take<2>", prefix);
    
    // Drop first N dimensions
    auto suffix = drop<1>(shape);
    print_shape("Drop<1>", suffix);
}

/**
 * Test 7: Common Shape Patterns
 */
void test_common_patterns() {
    std::cout << "\n=== Test 7: Common Shape Patterns ===" << std::endl;
    
    // Square matrix
    auto square = make_shape(_32{}, _32{});
    print_shape("Square matrix", square);
    
    // Rectangular matrix
    auto rect = make_shape(_16{}, _32{});
    print_shape("Rectangular matrix", rect);
    
    // 3D tensor (batch, height, width)
    auto tensor_3d = make_shape(_4{}, _224{}, _224{});
    print_shape("3D tensor (B,H,W)", tensor_3d);
    
    // 4D tensor (batch, channels, height, width)
    auto tensor_4d = make_shape(_4{}, _3{}, _224{}, _224{});
    std::cout << "4D tensor (B,C,H,W): (" << get<0>(tensor_4d) << ", " 
              << get<1>(tensor_4d) << ", " << get<2>(tensor_4d) << ", " 
              << get<3>(tensor_4d) << "), size=" << size(tensor_4d) << std::endl;
    
    // Tiled matrix (blocks x tile_size)
    auto tiled = make_shape(
        make_shape(_8{}, _8{}),   // 8x8 blocks
        make_shape(_16{}, _16{})  // 16x16 per block
    );
    std::cout << "Tiled matrix: ((" << get<0>(get<0>(tiled)) << ", " 
              << get<1>(get<0>(tiled)) << "), (" << get<0>(get<1>(tiled)) 
              << ", " << get<1>(get<1>(tiled)) << ")), size=" << size(tiled) << std::endl;
}

/**
 * Test 8: Shape and Coord Compatibility
 */
void test_shape_coord_compatibility() {
    std::cout << "\n=== Test 8: Shape and Coord Compatibility ===" << std::endl;
    
    auto shape = make_shape(_16{}, _32{});
    print_shape("Shape", shape);
    
    // Valid coord
    auto coord1 = make_coord(_5{}, _10{});
    auto check1 = coord1 < shape;
    std::cout << "Coord (" << get<0>(coord1) << ", " << get<1>(coord1) << ") < Shape: ("
              << get<0>(check1) << ", " << get<1>(check1) << ")" << std::endl;
    
    // Invalid coord (out of bounds)
    auto coord2 = make_coord(_20{}, _10{});
    auto check2 = coord2 < shape;
    std::cout << "Coord (" << get<0>(coord2) << ", " << get<1>(coord2) << ") < Shape: ("
              << get<0>(check2) << ", " << get<1>(check2) << ")" << std::endl;
    
    // Nested shape and coord
    auto nested_shape = make_shape(
        make_shape(_4{}, _4{}),
        make_shape(_16{}, _16{})
    );
    auto nested_coord = make_coord(
        make_coord(_2{}, _3{}),
        make_coord(_5{}, _7{})
    );
    
    std::cout << "Nested coord ((" << get<0>(get<0>(nested_coord)) << ", " 
              << get<1>(get<0>(nested_coord)) << "), (" << get<0>(get<1>(nested_coord)) 
              << ", " << get<1>(get<1>(nested_coord)) << "))" << std::endl;
    std::cout << "  is compatible with nested shape" << std::endl;
}

int main() {
    std::cout << "CuTe Shape Basic Operations Demo" << std::endl;
    std::cout << "=================================" << std::endl;
    
    test_shape_creation();
    test_shape_operations();
    test_nested_shapes();
    test_static_vs_dynamic();
    test_shape_comparisons();
    test_shape_transformations();
    test_common_patterns();
    test_shape_coord_compatibility();
    
    std::cout << "\n=== All Tests Passed ===" << std::endl;
    
    return 0;
}

