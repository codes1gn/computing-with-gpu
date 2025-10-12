# 3. Coalesce 操作

## 3.1 Coalesce 的核心概念

Coalesce（合并）是一种 Layout 简化操作，它将多个可以合并的模式合并成一个模式，从而减少 Layout 的复杂度和索引计算开销。

### 为什么需要 Coalesce？

在 Layout 操作过程中，经常会产生冗余的模式：

```cpp
// 经过多次操作后的 Layout
auto layout = make_layout(make_shape(2, 2, 3, 4),
                         make_stride(1, 2, 4, 12));
// (2,2,3,4):(1,2,4,12)

// 这个 Layout 可以简化
auto simplified = coalesce(layout);
// 48:1（单一模式）
```

**好处**：
1. **减少索引计算**：更少的模式意味着更少的乘法和加法
2. **提高可读性**：简化的 Layout 更容易理解
3. **优化编译**：编译器更容易优化简单的 Layout

## 3.2 Coalesce 的数学定义

### 合并条件

两个相邻的模式可以合并，当且仅当：

```
stride[i] * shape[i] == stride[i+1]
```

这意味着第 i 个模式的"结束"正好是第 i+1 个模式的"开始"。

### 示例

```cpp
// 可以合并的情况
auto layout1 = make_layout(make_shape(2, 3),
                          make_stride(1, 2));
// stride[0] * shape[0] = 1 * 2 = 2 = stride[1] ✓
// 可以合并成 6:1

// 不能合并的情况
auto layout2 = make_layout(make_shape(2, 3),
                          make_stride(1, 3));
// stride[0] * shape[0] = 1 * 2 = 2 ≠ 3 = stride[1] ✗
// 不能合并，保持 (2,3):(1,3)
```

## 3.3 一维 Coalesce 示例

### 示例 1：完全合并

```cpp
// 原始 Layout：4 个模式
auto layout = make_layout(make_shape(2, 2, 2, 2),
                         make_stride(1, 2, 4, 8));
// (2,2,2,2):(1,2,4,8)

// Coalesce
auto simplified = coalesce(layout);
// 16:1

// 验证
// stride[0] * shape[0] = 1 * 2 = 2 = stride[1] ✓
// stride[1] * shape[1] = 2 * 2 = 4 = stride[2] ✓
// stride[2] * shape[2] = 4 * 2 = 8 = stride[3] ✓
// 所有模式都可以合并
```

### 示例 2：部分合并

```cpp
// 原始 Layout
auto layout = make_layout(make_shape(2, 2, 3),
                         make_stride(1, 2, 5));
// (2,2,3):(1,2,5)

// Coalesce
auto simplified = coalesce(layout);
// (4,3):(1,5)

// 验证
// stride[0] * shape[0] = 1 * 2 = 2 = stride[1] ✓ 可以合并
// stride[1] * shape[1] = 2 * 2 = 4 ≠ 5 = stride[2] ✗ 不能合并
// 前两个模式合并，第三个保持独立
```

### 示例 3：无法合并

```cpp
// 原始 Layout
auto layout = make_layout(make_shape(2, 3, 4),
                         make_stride(1, 3, 10));
// (2,3,4):(1,3,10)

// Coalesce
auto simplified = coalesce(layout);
// (2,3,4):(1,3,10)（保持不变）

// 验证
// stride[0] * shape[0] = 1 * 2 = 2 ≠ 3 = stride[1] ✗
// stride[1] * shape[1] = 3 * 3 = 9 ≠ 10 = stride[2] ✗
// 没有模式可以合并
```

## 3.4 多维 Coalesce 示例

### 示例 1：矩阵 Layout

```cpp
// 行主序矩阵：8×16
auto layout = make_layout(make_shape(8, 16),
                         make_stride(16, 1));
// (8,16):(16,1)

// Coalesce
auto simplified = coalesce(layout);
// 128:1（完全展平）

// 验证
// 第二维：stride[1] * shape[1] = 1 * 16 = 16 = stride[0] ✓
// 可以合并（注意：coalesce 从最内层开始）
```

### 示例 2：分块矩阵

```cpp
// 分块的矩阵 Layout
auto layout = make_layout(make_shape(make_shape(4, 2), make_shape(8, 3)),
                         make_stride(make_stride(1, 4), make_stride(8, 64)));
// ((4,2),(8,3)):((1,4),(8,64))

// Coalesce
auto simplified = coalesce(layout);
// ((8),(24)):(1,8)

// 验证
// 第一个模式：stride[0,0] * shape[0,0] = 1 * 4 = 4 = stride[0,1] ✓
// 第二个模式：stride[1,0] * shape[1,0] = 8 * 8 = 64 = stride[1,1] ✓
```

## 3.5 By-Mode Coalesce

By-mode coalesce 对每个顶层模式分别执行 coalesce。

### 定义

```cpp
template <class Layout>
auto coalesce(Layout const& layout) {
    // 对每个顶层模式分别 coalesce
    return make_layout(
        coalesce(layout<0>(layout)),
        coalesce(layout<1>(layout)),
        ...
    );
}
```

### 示例

```cpp
// 层次化 Layout
auto layout = make_layout(
    make_shape(make_shape(2, 2), make_shape(3, 4)),
    make_stride(make_stride(1, 2), make_stride(4, 12))
);
// ((2,2),(3,4)):((1,2),(4,12))

// By-mode coalesce
auto simplified = coalesce(layout);
// (4,12):(1,4)

// 第一个模式：(2,2):(1,2) -> 4:1
// 第二个模式：(3,4):(4,12) -> 12:4
```

## 3.6 Coalesce 的实现算法

### 基本算法

```cpp
template <class Shape, class Stride>
auto coalesce_impl(Shape const& shape, Stride const& stride) {
    if (rank(shape) <= 1) {
        return make_layout(shape, stride);
    }
    
    vector<int> new_shape;
    vector<int> new_stride;
    
    new_shape.push_back(shape[0]);
    new_stride.push_back(stride[0]);
    
    for (int i = 1; i < rank(shape); ++i) {
        // 检查是否可以合并
        if (new_stride.back() * new_shape.back() == stride[i]) {
            // 可以合并：扩展当前模式
            new_shape.back() *= shape[i];
        } else {
            // 不能合并：添加新模式
            new_shape.push_back(shape[i]);
            new_stride.push_back(stride[i]);
        }
    }
    
    return make_layout(new_shape, new_stride);
}
```

### 递归算法（处理层次化 Layout）

```cpp
template <class Layout>
auto coalesce_recursive(Layout const& layout) {
    // 1. 对每个子模式递归 coalesce
    auto coalesced_modes = transform(layout, [](auto const& mode) {
        return coalesce_recursive(mode);
    });
    
    // 2. 尝试合并相邻的模式
    return merge_adjacent_modes(coalesced_modes);
}
```

## 3.7 Coalesce 的实际应用

### 应用 1：简化复杂 Layout

```cpp
// 经过多次操作后的复杂 Layout
auto layout = composition(
    composition(A, B),
    composition(C, D)
);

// 简化
auto simplified = coalesce(layout);

// 使用简化后的 Layout
auto tensor = make_tensor(ptr, simplified);
```

### 应用 2：优化索引计算

```cpp
// 未优化：多次乘法和加法
auto complex_layout = make_layout(make_shape(2, 2, 2, 2, 2),
                                 make_stride(1, 2, 4, 8, 16));
int index = complex_layout(i0, i1, i2, i3, i4);
// index = i0*1 + i1*2 + i2*4 + i3*8 + i4*16

// 优化：单次乘法
auto simple_layout = coalesce(complex_layout);  // 32:1
int index = simple_layout(i);
// index = i * 1
```

### 应用 3：检测连续性

```cpp
// 检查 Layout 是否表示连续内存
template <class Layout>
bool is_contiguous(Layout const& layout) {
    auto coalesced = coalesce(layout);
    // 如果 coalesce 后只有一个模式，且 stride 为 1，则是连续的
    return rank(coalesced) == 1 && stride<0>(coalesced) == 1;
}

// 使用
auto layout1 = make_layout(make_shape(8, 16), make_stride(16, 1));
assert(is_contiguous(layout1));  // true（行主序，连续）

auto layout2 = make_layout(make_shape(8, 16), make_stride(1, 8));
assert(is_contiguous(layout2));  // true（列主序，连续）

auto layout3 = make_layout(make_shape(8, 16), make_stride(2, 16));
assert(!is_contiguous(layout3)); // false（有间隙）
```

### 应用 4：向量化优化

```cpp
// 检查是否可以向量化访问
template <class Layout, int VecSize>
bool can_vectorize(Layout const& layout) {
    auto coalesced = coalesce(layout);
    
    // 检查最内层模式是否对齐
    if (rank(coalesced) == 0) return false;
    
    auto inner_stride = stride<0>(coalesced);
    auto inner_size = size<0>(coalesced);
    
    return inner_stride == 1 && inner_size % VecSize == 0;
}

// 使用
auto layout = make_layout(make_shape(8, 16), LayoutLeft{});
if (can_vectorize<decltype(layout), 4>(layout)) {
    // 可以使用 float4 向量化加载
}
```

## 3.8 Coalesce 的性能影响

### 性能提升示例

```cpp
// 测试：复杂 Layout vs 简化 Layout

// 复杂 Layout
auto complex = make_layout(make_shape(2, 2, 2, 2, 2, 2),
                          make_stride(1, 2, 4, 8, 16, 32));

// 简化 Layout
auto simple = coalesce(complex);  // 64:1

// 索引计算性能
// complex(i0, i1, i2, i3, i4, i5): 6 次乘法 + 5 次加法
// simple(i): 1 次乘法

// 性能提升：约 5-10x（取决于编译器优化）
```

### 编译期优化

```cpp
// 静态 Layout：编译期 coalesce
auto static_layout = make_layout(Shape<_2, _2, _2>{}, 
                                Stride<_1, _2, _4>{});
auto coalesced = coalesce(static_layout);
// 编译器可以在编译期完成所有计算

// 动态 Layout：运行时 coalesce
int s0 = 2, s1 = 2, s2 = 2;
auto dynamic_layout = make_layout(make_shape(s0, s1, s2),
                                 make_stride(1, 2, 4));
auto coalesced = coalesce(dynamic_layout);
// 需要运行时计算
```

## 3.9 Coalesce 的限制和注意事项

### 限制 1：不改变语义

Coalesce 只是简化表示，不改变 Layout 的语义：

```cpp
auto layout = make_layout(make_shape(2, 3), make_stride(1, 2));
auto coalesced = coalesce(layout);  // 6:1

// 这两个 Layout 映射相同
for (int i = 0; i < 6; ++i) {
    assert(layout(i) == coalesced(i));
}
```

### 限制 2：可能丢失结构信息

```cpp
// 原始：2D 结构
auto layout_2d = make_layout(make_shape(8, 16), LayoutLeft{});

// Coalesce：1D 结构
auto layout_1d = coalesce(layout_2d);  // 128:1

// 丢失了 2D 结构信息
// 如果需要保持 2D 访问，不应该 coalesce
```

### 限制 3：层次化 Layout 的处理

```cpp
// 层次化 Layout
auto layout = make_layout(
    make_shape(make_shape(2, 2), make_shape(3, 4)),
    make_stride(make_stride(1, 2), make_stride(4, 12))
);

// Coalesce 可能改变层次结构
auto coalesced = coalesce(layout);
// 可能从 ((2,2),(3,4)) 变成 (4,12) 或其他形式
```

## 3.10 Coalesce 的调试

### 可视化 Coalesce 的效果

```cpp
auto layout = make_layout(make_shape(2, 2, 3),
                         make_stride(1, 2, 4));

printf("Before coalesce:\n");
print_layout(layout);

auto coalesced = coalesce(layout);

printf("After coalesce:\n");
print_layout(coalesced);
```

### 验证 Coalesce 的正确性

```cpp
template <class Layout>
void verify_coalesce(Layout const& layout) {
    auto coalesced = coalesce(layout);
    
    // 验证：映射相同
    for (int i = 0; i < size(layout); ++i) {
        assert(layout(i) == coalesced(i));
    }
    
    // 验证：大小相同
    assert(size(layout) == size(coalesced));
    assert(cosize(layout) == cosize(coalesced));
    
    printf("Coalesce verification passed!\n");
}
```

## 3.11 Coalesce 的高级用法

### 条件 Coalesce

```cpp
// 只在满足特定条件时 coalesce
template <class Layout>
auto conditional_coalesce(Layout const& layout, bool should_coalesce) {
    if (should_coalesce) {
        return coalesce(layout);
    } else {
        return layout;
    }
}
```

### 部分 Coalesce

```cpp
// 只 coalesce 特定的模式
template <class Layout, int... Modes>
auto partial_coalesce(Layout const& layout) {
    // 只对指定的模式执行 coalesce
    // 实现略
}
```

### Coalesce 与其他操作的组合

```cpp
// Composition + Coalesce
auto composed = composition(layout_a, layout_b);
auto simplified = coalesce(composed);

// Division + Coalesce
auto divided = zipped_divide(layout, tiler);
auto tile_simplified = coalesce(layout<0>(divided));
auto rest_simplified = coalesce(layout<1>(divided));
```

## 3.12 小结

本节深入讲解了 Coalesce 操作：

1. **核心概念**：合并可以合并的模式，简化 Layout
2. **合并条件**：`stride[i] * shape[i] == stride[i+1]`
3. **一维示例**：完全合并、部分合并、无法合并
4. **多维示例**：矩阵、分块矩阵
5. **By-mode coalesce**：对每个模式分别处理
6. **实现算法**：基本算法和递归算法
7. **实际应用**：简化 Layout、优化索引、检测连续性、向量化
8. **性能影响**：减少索引计算开销
9. **限制和注意事项**：不改变语义、可能丢失结构信息
10. **调试技巧**：可视化、验证正确性

在下一节中，我们将学习 Slicing 操作的详细内容。

