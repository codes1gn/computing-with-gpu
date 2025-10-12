/**
 * @file 07_layout_algebra_preview.cu
 * @brief Preview of CuTe Layout Algebra concepts
 * 
 * This example demonstrates:
 * - compatible() function
 * - coalesce() function
 * - flatten() function
 * - by-mode operations
 * - Preview of composition, complement, divide, product
 */

#include <cute/tensor.hpp>
#include <iostream>
#include <iomanip>

using namespace cute;

/**
 * Test 1: compatible() Function
 * Demonstrates Shape compatibility
 */
void test_compatible() {
    std::cout << "\n=== Test 1: compatible() Function ===" << std::endl;
    
    // Same size, same structure
    auto s1 = make_shape(_24{});
    auto s2 = make_shape(_24{});
    std::cout << "compatible(_24, _24): " 
              << (compatible(s1, s2) ? "true" : "false") << std::endl;
    
    // Same size, different structure
    auto s3 = make_shape(_24{});
    auto s4 = make_shape(_4{}, _6{});
    std::cout << "compatible(_24, (4,6)): " 
              << (compatible(s3, s4) ? "true" : "false") << std::endl;
    
    // Different size
    auto s5 = make_shape(_24{});
    auto s6 = make_shape(_32{});
    std::cout << "compatible(_24, _32): " 
              << (compatible(s5, s6) ? "true" : "false") << std::endl;
    
    // Nested structures
    auto s7 = make_shape(_24{});
    auto s8 = make_shape(
        make_shape(_2{}, _3{}),
        make_shape(_2{}, _2{})
    );
    std::cout << "compatible(_24, ((2,3),(2,2))): " 
              << (compatible(s7, s8) ? "true" : "false") << std::endl;
    
    // Asymmetry of compatible
    auto s9 = make_shape(_24{});
    auto s10 = make_shape(make_shape(_24{}));
    std::cout << "\nAsymmetry demonstration:" << std::endl;
    std::cout << "  compatible(_24, (_24)): " 
              << (compatible(s9, s10) ? "true" : "false") << std::endl;
    std::cout << "  compatible((_24), _24): " 
              << (compatible(s10, s9) ? "true" : "false") << std::endl;
}

/**
 * Test 2: coalesce() Function
 * Demonstrates Shape simplification
 */
void test_coalesce() {
    std::cout << "\n=== Test 2: coalesce() Function ===" << std::endl;
    
    // Simple coalesce
    auto s1 = make_shape(_2{}, _4{});
    auto r1 = coalesce(s1);
    std::cout << "coalesce((_2,_4)): "; print(r1); std::cout << std::endl;
    
    // Coalesce with size-1 modes
    auto s2 = make_shape(_5{}, _1{}, _3{});
    auto r2 = coalesce(s2);
    std::cout << "coalesce((_5,_1,_3)): "; print(r2); std::cout << std::endl;
    
    // Nested coalesce
    auto s3 = make_shape(
        make_shape(_2{}, _1{}),
        make_shape(_1{}, _6{})
    );
    auto r3 = coalesce(s3);
    std::cout << "coalesce(((_2,_1),(_1,_6))): "; print(r3); std::cout << std::endl;
    
    // By-mode coalesce
    auto s4 = make_shape(
        make_shape(_2{}, _1{}, _6{}),
        make_shape(_3{}, _4{})
    );
    auto r4 = coalesce(s4, make_shape(_1{}, _1{}));
    std::cout << "coalesce(((_2,_1,_6),(_3,_4)), (_1,_1)): "; 
    print(r4); std::cout << std::endl;
    
    // Verify size preservation
    std::cout << "\nSize preservation:" << std::endl;
    std::cout << "  size(s4) = " << size(s4) << std::endl;
    std::cout << "  size(r4) = " << size(r4) << std::endl;
}

/**
 * Test 3: flatten() Function
 * Demonstrates flattening nested Shapes
 */
void test_flatten() {
    std::cout << "\n=== Test 3: flatten() Function ===" << std::endl;
    
    // Basic flatten
    auto s1 = make_shape(
        make_shape(_2{}, _3{}),
        make_shape(_4{}, _5{})
    );
    auto f1 = flatten(s1);
    std::cout << "flatten(((_2,_3),(_4,_5))): "; print(f1); std::cout << std::endl;
    
    // Deep nested flatten
    auto s2 = make_shape(
        make_shape(
            make_shape(_2{}, _3{}),
            _4{}
        ),
        _5{}
    );
    auto f2 = flatten(s2);
    std::cout << "flatten((((_2,_3),_4),_5)): "; print(f2); std::cout << std::endl;
    
    // flatten vs coalesce
    auto s3 = make_shape(
        make_shape(_2{}, _3{}),
        make_shape(_4{}, _5{})
    );
    auto flat = flatten(s3);
    auto coal = coalesce(s3);
    
    std::cout << "\nflatten vs coalesce:" << std::endl;
    std::cout << "  Original: "; print(s3); std::cout << std::endl;
    std::cout << "  flatten:  "; print(flat); std::cout << std::endl;
    std::cout << "  coalesce: "; print(coal); std::cout << std::endl;
    std::cout << "  rank(flatten) = " << rank(flat) << std::endl;
    std::cout << "  rank(coalesce) = " << rank(coal) << std::endl;
}

/**
 * Test 4: By-Mode Operations
 * Demonstrates the by-mode operation pattern
 */
void test_by_mode_operations() {
    std::cout << "\n=== Test 4: By-Mode Operations ===" << std::endl;
    
    auto shape = make_shape(
        make_shape(_2{}, _1{}, _6{}),
        make_shape(_3{}, _4{})
    );
    
    std::cout << "Original shape: "; print(shape); std::cout << std::endl;
    std::cout << "  rank = " << rank(shape) << std::endl;
    std::cout << "  size = " << size(shape) << std::endl;
    
    // Global coalesce (treat as 1-D)
    auto global = coalesce(shape);
    std::cout << "\nGlobal coalesce: "; print(global); std::cout << std::endl;
    std::cout << "  rank = " << rank(global) << std::endl;
    
    // By-mode coalesce (preserve outer structure)
    auto by_mode = coalesce(shape, make_shape(_1{}, _1{}));
    std::cout << "\nBy-mode coalesce: "; print(by_mode); std::cout << std::endl;
    std::cout << "  rank = " << rank(by_mode) << std::endl;
    
    // Demonstrate equivalence
    std::cout << "\nEquivalence check:" << std::endl;
    auto manual = make_shape(
        coalesce(get<0>(shape)),
        coalesce(get<1>(shape))
    );
    std::cout << "  Manual by-mode: "; print(manual); std::cout << std::endl;
    std::cout << "  Same as by_mode? " 
              << (size(manual) == size(by_mode) ? "yes" : "no") << std::endl;
}

/**
 * Test 5: Layout Algebra Preview - Composition
 * Demonstrates basic composition concept
 */
void test_composition_preview() {
    std::cout << "\n=== Test 5: Composition Preview ===" << std::endl;
    
    // Create a simple layout
    auto layout = make_layout(
        make_shape(_6{}, _2{}),
        make_stride(_8{}, _2{})
    );
    
    std::cout << "Layout A: "; print_layout(layout); std::cout << std::endl;
    
    // Create a tiler
    auto tiler = make_layout(
        make_shape(_4{}, _3{}),
        make_stride(_3{}, _1{})
    );
    
    std::cout << "Layout B (tiler): "; print_layout(tiler); std::cout << std::endl;
    
    // Composition: R = A ∘ B
    auto composed = composition(layout, tiler);
    std::cout << "Composition (A ∘ B): "; print_layout(composed); std::cout << std::endl;
    
    // Verify: R(c) = A(B(c))
    std::cout << "\nVerification:" << std::endl;
    for (int i = 0; i < 5; ++i) {
        auto coord = idx2crd(i, shape(tiler));
        int b_result = tiler(coord);
        int a_result = layout(b_result);
        int r_result = composed(coord);
        
        std::cout << "  i=" << i << ": B(" << i << ")=" << b_result 
                  << ", A(B(" << i << "))=" << a_result 
                  << ", R(" << i << ")=" << r_result 
                  << (a_result == r_result ? " ✓" : " ✗") << std::endl;
    }
}

/**
 * Test 6: Layout Algebra Preview - Complement
 * Demonstrates basic complement concept
 */
void test_complement_preview() {
    std::cout << "\n=== Test 6: Complement Preview ===" << std::endl;
    
    // Simple complement
    auto layout1 = make_layout(make_shape(_4{}), make_stride(_1{}));
    auto comp1 = complement(layout1, 24);
    
    std::cout << "Layout: "; print_layout(layout1); std::cout << std::endl;
    std::cout << "Complement (cotarget=24): "; print_layout(comp1); std::cout << std::endl;
    
    // Combined layout
    auto combined = make_layout(layout1, comp1);
    std::cout << "Combined: "; print_layout(combined); std::cout << std::endl;
    std::cout << "  cosize = " << cosize(combined) << std::endl;
    
    // Another example
    auto layout2 = make_layout(make_shape(_6{}), make_stride(_4{}));
    auto comp2 = complement(layout2, 24);
    
    std::cout << "\nLayout: "; print_layout(layout2); std::cout << std::endl;
    std::cout << "Complement (cotarget=24): "; print_layout(comp2); std::cout << std::endl;
    
    auto combined2 = make_layout(layout2, comp2);
    std::cout << "Combined: "; print_layout(combined2); std::cout << std::endl;
    std::cout << "  cosize = " << cosize(combined2) << std::endl;
}

/**
 * Test 7: Practical Example - Matrix Tiling
 * Demonstrates how these concepts work together
 */
void test_matrix_tiling() {
    std::cout << "\n=== Test 7: Matrix Tiling Example ===" << std::endl;
    
    // 16×32 matrix
    auto matrix_shape = make_shape(_16{}, _32{});
    std::cout << "Matrix shape: "; print(matrix_shape); std::cout << std::endl;
    
    // Tile into 4×8 blocks
    auto tile_shape = make_shape(_4{}, _8{});
    std::cout << "Tile shape: "; print(tile_shape); std::cout << std::endl;
    
    // How many tiles?
    auto num_tiles = make_shape(
        get<0>(matrix_shape) / get<0>(tile_shape),
        get<1>(matrix_shape) / get<1>(tile_shape)
    );
    std::cout << "Number of tiles: "; print(num_tiles); std::cout << std::endl;
    
    // Total elements
    std::cout << "Total elements: " << size(matrix_shape) << std::endl;
    std::cout << "Elements per tile: " << size(tile_shape) << std::endl;
    std::cout << "Total tiles: " << size(num_tiles) << std::endl;
    std::cout << "Verification: " << size(tile_shape) * size(num_tiles) 
              << " == " << size(matrix_shape) 
              << (size(tile_shape) * size(num_tiles) == size(matrix_shape) ? " ✓" : " ✗") 
              << std::endl;
}

int main() {
    std::cout << "CuTe Layout Algebra Preview Demo" << std::endl;
    std::cout << "=================================" << std::endl;
    
    test_compatible();
    test_coalesce();
    test_flatten();
    test_by_mode_operations();
    test_composition_preview();
    test_complement_preview();
    test_matrix_tiling();
    
    std::cout << "\n=== All Tests Completed ===" << std::endl;
    std::cout << "\nNext steps:" << std::endl;
    std::cout << "  1. Learn about Stride and Layout" << std::endl;
    std::cout << "  2. Study Layout Algebra in depth" << std::endl;
    std::cout << "  3. Explore Tensor and algorithms" << std::endl;
    std::cout << "  4. Master TiledCopy and TiledMMA" << std::endl;
    
    return 0;
}

