# 3. Tensor Engine 详解

## 3.1 Engine 的概念

Engine 是 Tensor 的数据存储层，它封装了对底层数据的访问。从概念上讲，Engine 是一个随机访问迭代器的包装器，提供了类似 `std::array` 的简化接口。

### Engine 的核心接口

```cpp
template <class T>
concept Engine = requires(T engine) {
    typename T::iterator;      // 迭代器类型
    typename T::value_type;    // 值类型
    typename T::reference;     // 引用类型
    { engine.begin() } -> std::same_as<typename T::iterator>;
};
```

Engine 必须提供：
- **iterator**：迭代器类型（通常是指针或包装的指针）
- **value_type**：元素的值类型（如 `float`, `int` 等）
- **reference**：引用类型（如 `float&`, `const float&`）
- **begin()**：返回指向数据起始位置的迭代器

### Engine 的作用

Engine 在 Tensor 中扮演三个关键角色：

1. **数据存储**：持有或引用实际的数据
2. **内存空间标识**：标记数据所在的内存空间（全局、共享、寄存器）
3. **访问语义**：定义数据的所有权（拥有 vs 引用）

## 3.2 CuTe 的 Engine 类型

CuTe 提供了几种内置的 Engine 类型，每种都有特定的用途。

### ArrayEngine - 拥有型 Engine

`ArrayEngine<T, N>` 是一个拥有数据的 Engine，类似于 `std::array<T, N>`。

```cpp
template <class T, size_t N>
struct ArrayEngine {
    using iterator = T*;
    using value_type = T;
    using reference = T&;
    
    T data_[N];
    
    iterator begin() { return data_; }
    iterator begin() const { return data_; }
};
```

**特点**：
- 拥有数据：销毁时释放内存
- 深拷贝：复制 Engine 会复制所有元素
- 静态大小：大小必须在编译期已知
- 典型用途：寄存器存储

**使用示例**：

```cpp
// 创建拥有型 Tensor 时，内部使用 ArrayEngine
auto reg_tensor = make_tensor<float>(Shape<_8, _16>{});

// 等价于
// ArrayEngine<float, 128> engine;
// Tensor<ArrayEngine<float, 128>, Layout<...>> tensor;
```

### ViewEngine - 非拥有型 Engine

`ViewEngine<Iter>` 是一个非拥有型 Engine，它只持有一个迭代器的副本。

```cpp
template <class Iter>
struct ViewEngine {
    using iterator = Iter;
    using value_type = typename std::iterator_traits<Iter>::value_type;
    using reference = typename std::iterator_traits<Iter>::reference;
    
    Iter iter_;
    
    iterator begin() { return iter_; }
    iterator begin() const { return iter_; }
};
```

**特点**：
- 不拥有数据：销毁时不释放内存
- 浅拷贝：复制 Engine 只复制迭代器
- 动态或静态大小：大小可以在运行时确定
- 典型用途：全局内存、共享内存的视图

**使用示例**：

```cpp
float* ptr = ...;

// 创建非拥有型 Tensor 时，内部使用 ViewEngine
auto tensor = make_tensor(ptr, make_shape(8, 16));

// 等价于
// ViewEngine<float*> engine(ptr);
// Tensor<ViewEngine<float*>, Layout<...>> tensor;
```

### ConstViewEngine - 常量视图 Engine

`ConstViewEngine<Iter>` 类似于 `ViewEngine`，但提供只读访问。

```cpp
template <class Iter>
struct ConstViewEngine {
    using iterator = Iter;
    using value_type = typename std::iterator_traits<Iter>::value_type;
    using reference = typename std::iterator_traits<Iter>::reference;
    
    Iter iter_;
    
    iterator begin() const { return iter_; }
};
```

**使用示例**：

```cpp
const float* const_ptr = ...;

// 创建常量 Tensor
auto const_tensor = make_tensor(const_ptr, make_shape(8, 16));

// 只能读取，不能修改
float value = const_tensor(3, 5);  // OK
// const_tensor(3, 5) = 1.0f;      // 编译错误
```

## 3.3 内存空间标记的实现

内存空间标记是通过特殊的迭代器包装器实现的。

### gmem_ptr - 全局内存指针

```cpp
template <class T>
struct gmem_ptr {
    T* ptr_;
    
    // 标记为全局内存
    using memory_space = GlobalMemory;
    
    // 迭代器接口
    T& operator*() const { return *ptr_; }
    T& operator[](size_t i) const { return ptr_[i]; }
    gmem_ptr operator+(size_t i) const { return {ptr_ + i}; }
    // ...
};

// 创建全局内存指针
template <class T>
gmem_ptr<T> make_gmem_ptr(T* ptr) {
    return gmem_ptr<T>{ptr};
}
```

**作用**：
1. **类型标记**：编译器可以识别这是全局内存
2. **算法分发**：CuTe 算法可以根据内存类型选择最优实现
3. **类型安全**：某些操作可以验证内存类型是否正确

### smem_ptr - 共享内存指针

```cpp
template <class T>
struct smem_ptr {
    T* ptr_;
    
    // 标记为共享内存
    using memory_space = SharedMemory;
    
    // 迭代器接口
    T& operator*() const { return *ptr_; }
    T& operator[](size_t i) const { return ptr_[i]; }
    smem_ptr operator+(size_t i) const { return {ptr_ + i}; }
    // ...
};

// 创建共享内存指针
template <class T>
smem_ptr<T> make_smem_ptr(T* ptr) {
    return smem_ptr<T>{ptr};
}
```

### 内存空间标记的应用

```cpp
// 示例：copy 算法根据内存类型分发

// 情况 1：全局内存 -> 共享内存（可能使用 cp.async）
template <class T>
void copy_impl(gmem_ptr<T> src, smem_ptr<T> dst, size_t n) {
    // 使用 cp.async 指令
    for (size_t i = 0; i < n; ++i) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" 
                    :: "r"(&dst[i]), "l"(&src[i]));
    }
}

// 情况 2：共享内存 -> 寄存器（使用 ld.shared）
template <class T>
void copy_impl(smem_ptr<T> src, T* dst, size_t n) {
    // 使用 ld.shared 指令
    for (size_t i = 0; i < n; ++i) {
        dst[i] = src[i];  // 编译器生成 ld.shared
    }
}

// 情况 3：通用复制（使用普通 load/store）
template <class T>
void copy_impl(T* src, T* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}
```

## 3.4 Engine 的选择和创建

CuTe 会根据 `make_tensor` 的参数自动选择合适的 Engine。

### 自动 Engine 选择规则

```cpp
// 规则 1：如果提供指针，使用 ViewEngine
float* ptr = ...;
auto t1 = make_tensor(ptr, shape);
// 类型：Tensor<ViewEngine<float*>, Layout<...>>

// 规则 2：如果提供 gmem_ptr，使用 ViewEngine<gmem_ptr<T>>
auto t2 = make_tensor(make_gmem_ptr(ptr), shape);
// 类型：Tensor<ViewEngine<gmem_ptr<float>>, Layout<...>>

// 规则 3：如果提供 smem_ptr，使用 ViewEngine<smem_ptr<T>>
__shared__ float smem[256];
auto t3 = make_tensor(make_smem_ptr(smem), shape);
// 类型：Tensor<ViewEngine<smem_ptr<float>>, Layout<...>>

// 规则 4：如果使用 make_tensor<T>，使用 ArrayEngine
auto t4 = make_tensor<float>(Shape<_8, _16>{});
// 类型：Tensor<ArrayEngine<float, 128>, Layout<...>>
```

### Engine 类型的影响

不同的 Engine 类型会影响 Tensor 的行为：

```cpp
// ArrayEngine：拥有数据
auto owned = make_tensor<float>(Shape<_8>{});
auto copy1 = owned;  // 深拷贝，复制所有 8 个元素
owned(0) = 1.0f;
// copy1(0) 仍然是原来的值

// ViewEngine：不拥有数据
float data[8];
auto view = make_tensor(data, Int<8>{});
auto copy2 = view;   // 浅拷贝，只复制指针
view(0) = 1.0f;
// copy2(0) 也变成了 1.0f（指向同一块内存）
```

## 3.5 自定义 Engine

虽然 CuTe 提供的内置 Engine 已经足够大多数场景使用，但在某些特殊情况下，你可能需要自定义 Engine。

### 自定义 Engine 的要求

自定义 Engine 必须满足以下要求：

```cpp
struct CustomEngine {
    // 必需的类型定义
    using iterator = /* 迭代器类型 */;
    using value_type = /* 值类型 */;
    using reference = /* 引用类型 */;
    
    // 必需的成员函数
    iterator begin();
    iterator begin() const;
};
```

### 示例：生成器 Engine

一个不存储数据，而是动态生成数据的 Engine：

```cpp
// 生成序列 0, 1, 2, 3, ...
struct SequenceEngine {
    struct Iterator {
        size_t index_;
        
        size_t operator*() const { return index_; }
        size_t operator[](size_t i) const { return index_ + i; }
        Iterator operator+(size_t i) const { return {index_ + i}; }
    };
    
    using iterator = Iterator;
    using value_type = size_t;
    using reference = size_t;
    
    iterator begin() const { return {0}; }
};

// 使用
Tensor<SequenceEngine, Layout<Shape<_8>>> seq_tensor;
// seq_tensor(0) == 0
// seq_tensor(1) == 1
// seq_tensor(7) == 7
```

### 示例：转换 Engine

一个对底层数据进行转换的 Engine：

```cpp
// 将 float 数据转换为 int
template <class BaseEngine>
struct CastEngine {
    BaseEngine base_;
    
    struct Iterator {
        typename BaseEngine::iterator base_iter_;
        
        int operator*() const { 
            return static_cast<int>(*base_iter_); 
        }
        int operator[](size_t i) const { 
            return static_cast<int>(base_iter_[i]); 
        }
        Iterator operator+(size_t i) const { 
            return {base_iter_ + i}; 
        }
    };
    
    using iterator = Iterator;
    using value_type = int;
    using reference = int;
    
    iterator begin() const { return {base_.begin()}; }
};

// 使用
float data[8] = {1.5f, 2.7f, 3.2f, ...};
ViewEngine<float*> base_engine{data};
CastEngine<ViewEngine<float*>> cast_engine{base_engine};
Tensor<CastEngine<ViewEngine<float*>>, Layout<...>> tensor{cast_engine, layout};
// tensor(0) == 1 (int)
// tensor(1) == 2 (int)
```

## 3.6 Engine 与性能

### 零开销抽象

Engine 的设计确保了零运行时开销：

```cpp
// 源代码
auto tensor = make_tensor(ptr, make_shape(_8{}, _16{}));
float value = tensor(3, 5);

// 编译后的等价代码
float value = ptr[3 * 16 + 5];
```

由于：
1. Engine 的 `begin()` 通常被内联
2. 迭代器的 `operator[]` 通常被内联
3. Layout 的索引计算在编译期完成（如果是静态的）

最终生成的代码与直接使用指针完全相同。

### 内存访问优化

标记的指针类型可以帮助编译器生成更优的代码：

```cpp
// 使用 gmem_ptr
auto gmem_tensor = make_tensor(make_gmem_ptr(ptr), shape);
float value = gmem_tensor(i, j);
// 编译器知道这是全局内存访问，可能生成：
// ld.global.ca.f32 %f0, [%rd0];

// 使用 smem_ptr
auto smem_tensor = make_tensor(make_smem_ptr(smem), shape);
float value = smem_tensor(i, j);
// 编译器知道这是共享内存访问，生成：
// ld.shared.f32 %f0, [%rd0];
```

## 3.7 Engine 的最佳实践

### 1. 函数参数传递

```cpp
// 推荐：按引用传递 Tensor（无论 Engine 类型）
template <class TensorA, class TensorB>
__device__ void process(TensorA const& a, TensorB& b) {
    // ...
}

// 不推荐：按值传递（可能导致意外的深拷贝）
template <class TensorA, class TensorB>
__device__ void process(TensorA a, TensorB b) {  // 不好
    // 如果是 ArrayEngine，会深拷贝所有数据
}
```

### 2. 局部变量

```cpp
__device__ void kernel() {
    // 推荐：使用 ArrayEngine 存储局部数据
    auto local = make_tensor<float>(Shape<_8, _8>{});
    
    // 不推荐：使用 ViewEngine 指向局部数组
    // float data[64];
    // auto local = make_tensor(data, Shape<_8, _8>{});
    // 虽然可以工作，但 make_tensor<T> 更清晰
}
```

### 3. 内存空间标记

```cpp
// 推荐：始终标记内存空间
auto gmem = make_tensor(make_gmem_ptr(ptr), shape);
__shared__ float smem[256];
auto smem_tensor = make_tensor(make_smem_ptr(smem), shape);

// 可以工作但不推荐：不标记内存空间
auto unmarked = make_tensor(ptr, shape);
// 失去了类型信息，算法无法优化
```

### 4. 常量数据

```cpp
// 推荐：使用 const 指针创建只读 Tensor
const float* const_data = ...;
auto readonly = make_tensor(const_data, shape);

// 或者显式使用 const Tensor
float* data = ...;
const auto tensor = make_tensor(data, shape);
```

## 3.8 小结

本节深入讲解了 Tensor Engine：

1. **Engine 概念**：迭代器的包装器，提供数据访问
2. **内置 Engine 类型**：
   - ArrayEngine：拥有数据
   - ViewEngine：引用数据
   - ConstViewEngine：只读引用
3. **内存空间标记**：gmem_ptr, smem_ptr
4. **自动选择**：CuTe 根据参数自动选择合适的 Engine
5. **性能保证**：零开销抽象
6. **最佳实践**：正确使用 Engine 以获得最佳性能

在下一节中，我们将学习 Tensor 的高级操作：tiling（分块）、slicing（切片）和 partitioning（分区）。

