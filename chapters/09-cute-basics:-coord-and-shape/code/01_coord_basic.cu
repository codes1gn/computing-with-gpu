/**
 * @file 01_coord_basic.cu
 * @brief Demonstrates basic Coord operations in CuTe
 * 
 * This example shows:
 * - Creating Coords (1D, 2D, 3D, nested)
 * - Compile-time vs runtime Coords
 * - Arithmetic operations on Coords
 * - Accessing Coord elements
 * - Coord comparisons
 */

#include <cute/tensor.hpp>
#include <iostream>
#include <cassert>

using namespace cute;

// Helper function to print Coord
template <class Coord>
void print_coord(const char* name, Coord coord) {
    std::cout << name << ": ";
    if constexpr (rank_v<Coord> == 1) {
        std::cout << "(" << get<0>(coord) << ")";
    } else if constexpr (rank_v<Coord> == 2) {
        std::cout << "(" << get<0>(coord) << ", " << get<1>(coord) << ")";
    } else if constexpr (rank_v<Coord> == 3) {
        std::cout << "(" << get<0>(coord) << ", " << get<1>(coord) 
                  << ", " << get<2>(coord) << ")";
    }
    std::cout << std::endl;
}

/**
 * Test 1: Creating Coords
 */
void test_coord_creation() {
    std::cout << "\n=== Test 1: Coord Creation ===" << std::endl;
    
    // 1D Coords
    auto c1d_static = _5{};                    // Compile-time constant
    auto c1d_runtime = make_coord(5);          // Runtime variable
    auto c1d_mixed = make_coord(_5{});         // Explicit compile-time
    
    std::cout << "1D Coords:" << std::endl;
    std::cout << "  Static: " << c1d_static << std::endl;
    std::cout << "  Runtime: " << c1d_runtime << std::endl;
    
    // 2D Coords
    auto c2d_static = make_coord(_3{}, _7{});  // Both compile-time
    auto c2d_runtime = make_coord(3, 7);       // Both runtime
    auto c2d_mixed = make_coord(_3{}, 7);      // Mixed
    
    print_coord("2D Static", c2d_static);
    print_coord("2D Runtime", c2d_runtime);
    print_coord("2D Mixed", c2d_mixed);
    
    // 3D Coords
    auto c3d = make_coord(_2{}, _3{}, _4{});
    print_coord("3D Coord", c3d);
    
    // Nested Coords
    auto inner = make_coord(_1{}, _2{});
    auto nested = make_coord(inner, _3{});
    std::cout << "Nested Coord: ((" << get<0>(get<0>(nested)) << ", " 
              << get<1>(get<0>(nested)) << "), " << get<1>(nested) << ")" 
              << std::endl;
}

/**
 * Test 2: Coord Arithmetic
 */
void test_coord_arithmetic() {
    std::cout << "\n=== Test 2: Coord Arithmetic ===" << std::endl;
    
    auto c1 = make_coord(_2{}, _3{});
    auto c2 = make_coord(_4{}, _5{});
    
    print_coord("c1", c1);
    print_coord("c2", c2);
    
    // Addition
    auto c_add = c1 + c2;
    print_coord("c1 + c2", c_add);
    static_assert(get<0>(c_add) == 6, "Addition failed");
    static_assert(get<1>(c_add) == 8, "Addition failed");
    
    // Subtraction
    auto c_sub = c2 - c1;
    print_coord("c2 - c1", c_sub);
    
    // Multiplication (element-wise)
    auto c_mul = c1 * c2;
    print_coord("c1 * c2", c_mul);
    static_assert(get<0>(c_mul) == 8, "Multiplication failed");
    static_assert(get<1>(c_mul) == 15, "Multiplication failed");
    
    // Scalar multiplication
    auto c_scale = c1 * _2{};
    print_coord("c1 * 2", c_scale);
    static_assert(get<0>(c_scale) == 4, "Scalar multiplication failed");
    static_assert(get<1>(c_scale) == 6, "Scalar multiplication failed");
}

/**
 * Test 3: Accessing Coord Elements
 */
void test_coord_access() {
    std::cout << "\n=== Test 3: Coord Access ===" << std::endl;
    
    auto coord = make_coord(_10{}, _20{}, _30{});
    
    // Access using get<N>
    auto x = get<0>(coord);
    auto y = get<1>(coord);
    auto z = get<2>(coord);
    
    std::cout << "coord = (" << x << ", " << y << ", " << z << ")" << std::endl;
    
    static_assert(get<0>(coord) == 10, "Access failed");
    static_assert(get<1>(coord) == 20, "Access failed");
    static_assert(get<2>(coord) == 30, "Access failed");
    
    // Get rank (number of dimensions)
    constexpr int r = rank_v<decltype(coord)>;
    std::cout << "Rank: " << r << std::endl;
    static_assert(r == 3, "Rank should be 3");
}

/**
 * Test 4: Coord Comparisons
 */
void test_coord_comparisons() {
    std::cout << "\n=== Test 4: Coord Comparisons ===" << std::endl;
    
    auto c1 = make_coord(_5{}, _10{});
    auto c2 = make_coord(_8{}, _12{});
    auto c3 = make_coord(_5{}, _10{});
    
    print_coord("c1", c1);
    print_coord("c2", c2);
    print_coord("c3", c3);
    
    // Element-wise less than
    auto cmp_lt = c1 < c2;
    std::cout << "c1 < c2: (" << get<0>(cmp_lt) << ", " << get<1>(cmp_lt) << ")" << std::endl;
    
    // Element-wise equality
    auto cmp_eq1 = c1 == c3;
    auto cmp_eq2 = c1 == c2;
    std::cout << "c1 == c3: (" << get<0>(cmp_eq1) << ", " << get<1>(cmp_eq1) << ")" << std::endl;
    std::cout << "c1 == c2: (" << get<0>(cmp_eq2) << ", " << get<1>(cmp_eq2) << ")" << std::endl;
}

/**
 * Test 5: Nested Coords
 */
void test_nested_coords() {
    std::cout << "\n=== Test 5: Nested Coords ===" << std::endl;
    
    // Create nested coord: ((2, 3), (5, 7))
    auto block_coord = make_coord(_2{}, _3{});
    auto elem_coord = make_coord(_5{}, _7{});
    auto nested = make_coord(block_coord, elem_coord);
    
    std::cout << "Nested structure: ((block_row, block_col), (elem_row, elem_col))" << std::endl;
    std::cout << "Block coord: (" << get<0>(block_coord) << ", " << get<1>(block_coord) << ")" << std::endl;
    std::cout << "Elem coord: (" << get<0>(elem_coord) << ", " << get<1>(elem_coord) << ")" << std::endl;
    
    // Access nested elements
    auto outer_0 = get<0>(nested);  // block_coord
    auto outer_1 = get<1>(nested);  // elem_coord
    
    std::cout << "Outer[0]: (" << get<0>(outer_0) << ", " << get<1>(outer_0) << ")" << std::endl;
    std::cout << "Outer[1]: (" << get<0>(outer_1) << ", " << get<1>(outer_1) << ")" << std::endl;
    
    // Deep access
    auto block_row = get<0>(get<0>(nested));
    auto block_col = get<1>(get<0>(nested));
    auto elem_row = get<0>(get<1>(nested));
    auto elem_col = get<1>(get<1>(nested));
    
    std::cout << "Deep access: ((" << block_row << ", " << block_col 
              << "), (" << elem_row << ", " << elem_col << "))" << std::endl;
    
    // Flatten nested coord
    auto flattened = flatten(nested);
    std::cout << "Flattened: (" << get<0>(flattened) << ", " << get<1>(flattened)
              << ", " << get<2>(flattened) << ", " << get<3>(flattened) << ")" << std::endl;
}

/**
 * Test 6: Compile-time vs Runtime
 */
void test_compile_vs_runtime() {
    std::cout << "\n=== Test 6: Compile-time vs Runtime ===" << std::endl;
    
    // Compile-time coord
    auto c_static = make_coord(_16{}, _32{});
    constexpr auto x_static = get<0>(c_static);  // OK: compile-time
    constexpr auto y_static = get<1>(c_static);  // OK: compile-time
    
    std::cout << "Static coord: (" << x_static << ", " << y_static << ")" << std::endl;
    std::cout << "  Can be used in constexpr context" << std::endl;
    
    // Runtime coord
    int x = 16, y = 32;
    auto c_runtime = make_coord(x, y);
    auto x_runtime = get<0>(c_runtime);  // Runtime value
    auto y_runtime = get<1>(c_runtime);  // Runtime value
    
    std::cout << "Runtime coord: (" << x_runtime << ", " << y_runtime << ")" << std::endl;
    std::cout << "  Cannot be used in constexpr context" << std::endl;
    
    // Mixed coord
    auto c_mixed = make_coord(_16{}, y);
    constexpr auto x_mixed = get<0>(c_mixed);  // OK: compile-time
    auto y_mixed = get<1>(c_mixed);            // Runtime value
    
    std::cout << "Mixed coord: (" << x_mixed << ", " << y_mixed << ")" << std::endl;
    std::cout << "  First element is compile-time, second is runtime" << std::endl;
}

/**
 * Test 7: Coord Transformations
 */
void test_coord_transformations() {
    std::cout << "\n=== Test 7: Coord Transformations ===" << std::endl;
    
    auto coord = make_coord(_1{}, _2{}, _3{});
    print_coord("Original", coord);
    
    // Append element
    auto appended = append(coord, _4{});
    std::cout << "Appended: (" << get<0>(appended) << ", " << get<1>(appended)
              << ", " << get<2>(appended) << ", " << get<3>(appended) << ")" << std::endl;
    
    // Take first N elements
    auto prefix = take<2>(coord);
    print_coord("Take<2>", prefix);
    
    // Drop first N elements
    auto suffix = drop<1>(coord);
    print_coord("Drop<1>", suffix);
}

int main() {
    std::cout << "CuTe Coord Basic Operations Demo" << std::endl;
    std::cout << "=================================" << std::endl;
    
    test_coord_creation();
    test_coord_arithmetic();
    test_coord_access();
    test_coord_comparisons();
    test_nested_coords();
    test_compile_vs_runtime();
    test_coord_transformations();
    
    std::cout << "\n=== All Tests Passed ===" << std::endl;
    
    return 0;
}

