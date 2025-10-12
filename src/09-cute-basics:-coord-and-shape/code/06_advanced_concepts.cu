/**
 * @file 06_advanced_concepts.cu
 * @brief Demonstrates advanced CuTe concepts
 * 
 * This example shows:
 * - IntTuple operations (rank, depth, size)
 * - idx2crd and crd2idx functions
 * - Colexicographical order
 * - cosize function
 * - print functions for debugging
 */

#include <cute/tensor.hpp>
#include <iostream>
#include <iomanip>

using namespace cute;

/**
 * Test 1: IntTuple Operations
 * Demonstrates rank, depth, and size
 */
void test_inttuple_operations() {
    std::cout << "\n=== Test 1: IntTuple Operations ===" << std::endl;
    
    // Single integer
    auto t1 = _5{};
    std::cout << "Single integer: " << t1 << std::endl;
    std::cout << "  rank: " << rank(t1) << std::endl;
    std::cout << "  depth: " << depth(t1) << std::endl;
    std::cout << "  size: " << size(t1) << std::endl;
    
    // Flat tuple
    auto t2 = make_tuple(_2{}, _3{}, _4{});
    std::cout << "\nFlat tuple: "; print(t2); std::cout << std::endl;
    std::cout << "  rank: " << rank(t2) << std::endl;
    std::cout << "  depth: " << depth(t2) << std::endl;
    std::cout << "  size: " << size(t2) << std::endl;
    
    // Nested tuple
    auto t3 = make_tuple(
        make_tuple(_2{}, _3{}),
        make_tuple(_4{}, _5{})
    );
    std::cout << "\nNested tuple: "; print(t3); std::cout << std::endl;
    std::cout << "  rank: " << rank(t3) << std::endl;
    std::cout << "  depth: " << depth(t3) << std::endl;
    std::cout << "  size: " << size(t3) << std::endl;
    
    // Deep nested tuple
    auto t4 = make_tuple(
        make_tuple(
            make_tuple(_2{}, _3{}),
            _4{}
        ),
        _5{}
    );
    std::cout << "\nDeep nested tuple: "; print(t4); std::cout << std::endl;
    std::cout << "  rank: " << rank(t4) << std::endl;
    std::cout << "  depth: " << depth(t4) << std::endl;
    std::cout << "  size: " << size(t4) << std::endl;
    
    // Comparison
    std::cout << "\n--- Comparison ---" << std::endl;
    std::cout << "All have same size (120), but different rank and depth:" << std::endl;
    
    auto s1 = make_tuple(_2{}, _3{}, _4{}, _5{});
    auto s2 = make_tuple(make_tuple(_2{}, _3{}), make_tuple(_4{}, _5{}));
    auto s3 = make_tuple(make_tuple(make_tuple(_2{}, _3{}), _4{}), _5{});
    
    std::cout << "  Flat (2,3,4,5): rank=" << rank(s1) << ", depth=" << depth(s1) << ", size=" << size(s1) << std::endl;
    std::cout << "  Nested ((2,3),(4,5)): rank=" << rank(s2) << ", depth=" << depth(s2) << ", size=" << size(s2) << std::endl;
    std::cout << "  Deep (((2,3),4),5): rank=" << rank(s3) << ", depth=" << depth(s3) << ", size=" << size(s3) << std::endl;
}

/**
 * Test 2: idx2crd Function
 * Demonstrates linear index to coordinate conversion
 */
void test_idx2crd() {
    std::cout << "\n=== Test 2: idx2crd Function ===" << std::endl;
    
    auto shape = make_shape(_3{}, _4{});
    std::cout << "Shape: "; print(shape); std::cout << std::endl;
    std::cout << "Total elements: " << size(shape) << std::endl;
    
    std::cout << "\nColexicographical order (right-to-left):" << std::endl;
    std::cout << "Index -> Coordinate" << std::endl;
    
    for (int i = 0; i < size(shape); ++i) {
        auto coord = idx2crd(i, shape);
        std::cout << "  " << std::setw(2) << i << " -> ";
        print(coord);
        std::cout << std::endl;
    }
    
    // 3D example
    std::cout << "\n3D Shape example:" << std::endl;
    auto shape3d = make_shape(_2{}, _3{}, _4{});
    std::cout << "Shape: "; print(shape3d); std::cout << std::endl;
    
    std::cout << "Selected indices:" << std::endl;
    for (int i : {0, 1, 4, 5, 12, 13, 23}) {
        auto coord = idx2crd(i, shape3d);
        std::cout << "  " << std::setw(2) << i << " -> ";
        print(coord);
        std::cout << std::endl;
    }
}

/**
 * Test 3: crd2idx Function
 * Demonstrates coordinate to linear index conversion
 */
void test_crd2idx() {
    std::cout << "\n=== Test 3: crd2idx Function ===" << std::endl;
    
    auto shape = make_shape(_3{}, _4{});
    
    // Row-major stride
    auto stride_row = make_stride(_4{}, _1{});
    std::cout << "Row-major layout:" << std::endl;
    std::cout << "  Shape: "; print(shape); std::cout << std::endl;
    std::cout << "  Stride: "; print(stride_row); std::cout << std::endl;
    
    std::cout << "\nCoordinate -> Index (row-major):" << std::endl;
    for (int i = 0; i < get<0>(shape); ++i) {
        for (int j = 0; j < get<1>(shape); ++j) {
            auto coord = make_coord(i, j);
            int idx = crd2idx(coord, shape, stride_row);
            std::cout << "  "; print(coord); 
            std::cout << " -> " << std::setw(2) << idx << std::endl;
        }
    }
    
    // Column-major stride
    auto stride_col = make_stride(_1{}, _3{});
    std::cout << "\nColumn-major layout:" << std::endl;
    std::cout << "  Shape: "; print(shape); std::cout << std::endl;
    std::cout << "  Stride: "; print(stride_col); std::cout << std::endl;
    
    std::cout << "\nCoordinate -> Index (column-major):" << std::endl;
    for (int i = 0; i < get<0>(shape); ++i) {
        for (int j = 0; j < get<1>(shape); ++j) {
            auto coord = make_coord(i, j);
            int idx = crd2idx(coord, shape, stride_col);
            std::cout << "  "; print(coord); 
            std::cout << " -> " << std::setw(2) << idx << std::endl;
        }
    }
}

/**
 * Test 4: Inverse Property
 * Verifies that idx2crd and crd2idx are inverses
 */
void test_inverse_property() {
    std::cout << "\n=== Test 4: Inverse Property ===" << std::endl;
    
    auto shape = make_shape(_4{}, _5{});
    auto stride = compact_col_major(shape);
    
    std::cout << "Shape: "; print(shape); std::cout << std::endl;
    std::cout << "Stride: "; print(stride); std::cout << std::endl;
    
    std::cout << "\nVerifying idx -> coord -> idx:" << std::endl;
    bool all_match = true;
    for (int i = 0; i < size(shape); ++i) {
        auto coord = idx2crd(i, shape);
        int idx2 = crd2idx(coord, shape, stride);
        if (i != idx2) {
            std::cout << "  MISMATCH: " << i << " != " << idx2 << std::endl;
            all_match = false;
        }
    }
    if (all_match) {
        std::cout << "  All " << size(shape) << " indices match! ✓" << std::endl;
    }
    
    std::cout << "\nVerifying coord -> idx -> coord:" << std::endl;
    all_match = true;
    for (int i = 0; i < get<0>(shape); ++i) {
        for (int j = 0; j < get<1>(shape); ++j) {
            auto coord1 = make_coord(i, j);
            int idx = crd2idx(coord1, shape, stride);
            auto coord2 = idx2crd(idx, shape);
            if (!(get<0>(coord1) == get<0>(coord2) && get<1>(coord1) == get<1>(coord2))) {
                std::cout << "  MISMATCH: "; print(coord1); 
                std::cout << " != "; print(coord2); std::cout << std::endl;
                all_match = false;
            }
        }
    }
    if (all_match) {
        std::cout << "  All " << size(shape) << " coordinates match! ✓" << std::endl;
    }
}

/**
 * Test 5: cosize Function
 * Demonstrates the cosize operation
 */
void test_cosize() {
    std::cout << "\n=== Test 5: cosize Function ===" << std::endl;
    
    auto shape = make_shape(_2{}, _3{}, _4{});
    std::cout << "Shape: "; print(shape); std::cout << std::endl;
    std::cout << "Total size: " << size(shape) << std::endl;
    
    std::cout << "\ncosize for each dimension:" << std::endl;
    std::cout << "  cosize<0> = " << cosize<0>(shape) << " (3*4 = 12)" << std::endl;
    std::cout << "  cosize<1> = " << cosize<1>(shape) << " (2*4 = 8)" << std::endl;
    std::cout << "  cosize<2> = " << cosize<2>(shape) << " (2*3 = 6)" << std::endl;
    
    std::cout << "\nVerifying cosize<i> * shape[i] = size:" << std::endl;
    std::cout << "  cosize<0> * shape[0] = " << cosize<0>(shape) * get<0>(shape) 
              << " (should be " << size(shape) << ")" << std::endl;
    std::cout << "  cosize<1> * shape[1] = " << cosize<1>(shape) * get<1>(shape) 
              << " (should be " << size(shape) << ")" << std::endl;
    std::cout << "  cosize<2> * shape[2] = " << cosize<2>(shape) * get<2>(shape) 
              << " (should be " << size(shape) << ")" << std::endl;
    
    // Using cosize to compute compact stride
    std::cout << "\nUsing cosize to compute compact stride:" << std::endl;
    auto stride = make_stride(
        cosize<0>(shape),
        cosize<1>(shape),
        _1{}
    );
    std::cout << "  Stride: "; print(stride); std::cout << std::endl;
    std::cout << "  This is row-major (colexicographical) stride" << std::endl;
}

/**
 * Test 6: Print Functions
 * Demonstrates various print functions
 */
void test_print_functions() {
    std::cout << "\n=== Test 6: Print Functions ===" << std::endl;
    
    // print() for basic types
    std::cout << "\nprint() for Coord and Shape:" << std::endl;
    auto coord = make_coord(_3{}, _5{});
    std::cout << "  Coord: "; print(coord); std::cout << std::endl;
    
    auto shape = make_shape(_16{}, _32{});
    std::cout << "  Shape: "; print(shape); std::cout << std::endl;
    
    auto nested = make_shape(
        make_shape(_4{}, _4{}),
        make_shape(_16{}, _16{})
    );
    std::cout << "  Nested Shape: "; print(nested); std::cout << std::endl;
    
    // print_layout()
    std::cout << "\nprint_layout() for Layout:" << std::endl;
    auto layout = make_layout(
        make_shape(_16{}, _32{}),
        make_stride(_32{}, _1{})
    );
    std::cout << "  Layout: "; print_layout(layout); std::cout << std::endl;
    
    // print_tensor() would require actual data
    std::cout << "\nprint_tensor() example (with data):" << std::endl;
    float data[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    auto tensor_layout = make_layout(
        make_shape(_3{}, _4{}),
        make_stride(_4{}, _1{})
    );
    auto tensor = make_tensor(data, tensor_layout);
    std::cout << "  Tensor:" << std::endl;
    print_tensor(tensor);
}

int main() {
    std::cout << "CuTe Advanced Concepts Demo" << std::endl;
    std::cout << "============================" << std::endl;
    
    test_inttuple_operations();
    test_idx2crd();
    test_crd2idx();
    test_inverse_property();
    test_cosize();
    test_print_functions();
    
    std::cout << "\n=== All Tests Completed ===" << std::endl;
    
    return 0;
}

