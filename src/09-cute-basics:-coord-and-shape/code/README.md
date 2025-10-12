# Chapter 09 Code Examples

本目录包含第9章"CuTe 基础：Coord 和 Shape"的所有代码示例。

## 📋 代码列表

1. **01_coord_basic.cu** - Coord 基础操作
   - Coord 的创建（1D、2D、3D、嵌套）
   - 编译期 vs 运行时 Coord
   - Coord 的算术运算
   - Coord 元素访问
   - Coord 比较操作

2. **02_shape_basic.cu** - Shape 基础操作
   - Shape 的创建（1D、2D、3D、嵌套）
   - 静态 vs 动态 Shape
   - Shape 操作：size()、rank()、get<>()
   - 嵌套 Shape 用于层次化数据结构
   - Shape 比较和变换

3. **03_coord_shape.cu** - Coord 和 Shape 协同（待实现）
   - 边界检查
   - 坐标到线性索引的转换
   - 多维迭代
   - 模式匹配

4. **04_multidim_indexing.cu** - 多维索引（待实现）
   - 矩阵访问
   - 分块矩阵
   - 3D 张量索引

5. **05_cute_vs_cuda.cu** - CuTe vs 传统 CUDA 对比（待实现）
   - 矩阵转置对比
   - 矩阵加法对比
   - 性能测试

## 🔧 编译要求

### 必需软件

- **CUDA Toolkit**: 12.0 或更高版本
- **CMake**: 3.18 或更高版本
- **C++ 编译器**: 支持 C++17 的编译器
- **GPU**: NVIDIA Hopper 架构 (sm_90) 或更高

### CUTLASS 库

代码示例依赖 CUTLASS 库中的 CuTe 组件。请先安装 CUTLASS：

```bash
# 克隆 CUTLASS 仓库
git clone https://github.com/NVIDIA/cutlass.git
cd cutlass
git checkout v3.4.0  # 或最新稳定版本
```

## 🚀 编译步骤

### 方法 1：使用 CMake（推荐）

```bash
# 进入代码目录
cd chapters/09-cute-basics:-coord-and-shape/code

# 创建构建目录
mkdir build
cd build

# 配置 CMake（指定 CUTLASS 路径）
cmake .. -DCUTLASS_DIR=/path/to/cutlass

# 编译所有示例
make -j

# 或编译单个示例
make 01_coord_basic
make 02_shape_basic
```

### 方法 2：直接使用 nvcc

```bash
# 编译示例 1
nvcc -std=c++17 -arch=sm_90 \
     -I/path/to/cutlass/include \
     --expt-relaxed-constexpr \
     01_coord_basic.cu -o 01_coord_basic

# 编译示例 2
nvcc -std=c++17 -arch=sm_90 \
     -I/path/to/cutlass/include \
     --expt-relaxed-constexpr \
     02_shape_basic.cu -o 02_shape_basic
```

## ▶️ 运行示例

```bash
# 运行示例 1
./01_coord_basic

# 运行示例 2
./02_shape_basic
```

## 📊 预期输出

### 示例 1: Coord 基础操作

```
CuTe Coord Basic Operations Demo
=================================

=== Test 1: Coord Creation ===
1D Coords:
  Static: 5
  Runtime: 5
2D Static: (3, 7)
2D Runtime: (3, 7)
2D Mixed: (3, 7)
3D Coord: (2, 3, 4)
Nested Coord: ((1, 2), 3)

=== Test 2: Coord Arithmetic ===
c1: (2, 3)
c2: (4, 5)
c1 + c2: (6, 8)
c2 - c1: (2, 2)
c1 * c2: (8, 15)
c1 * 2: (4, 6)

...
```

### 示例 2: Shape 基础操作

```
CuTe Shape Basic Operations Demo
=================================

=== Test 1: Shape Creation ===
1D Shapes:
  Static: 32, size=32
  Runtime: 32, size=32
2D Static: (16, 32), size=512, rank=2
2D Runtime: (16, 32), size=512, rank=2
2D Mixed: (16, 32), size=512, rank=2
3D Shape: (2, 3, 4), size=24, rank=3

...
```

## 🐛 常见问题

### 问题 1: 找不到 CuTe 头文件

**错误信息**:
```
fatal error: cute/tensor.hpp: No such file or directory
```

**解决方法**:
确保正确设置了 CUTLASS_DIR 路径，并且 CUTLASS 已正确安装。

### 问题 2: CUDA 架构不匹配

**错误信息**:
```
nvcc fatal : Unsupported gpu architecture 'compute_90'
```

**解决方法**:
- 确保 CUDA Toolkit 版本 >= 12.0
- 如果没有 Hopper GPU，可以修改 CMakeLists.txt 中的架构设置为 sm_80 (Ampere) 或 sm_86

### 问题 3: constexpr 相关错误

**错误信息**:
```
error: expression must have a constant value
```

**解决方法**:
确保使用了 `--expt-relaxed-constexpr` 编译选项。

## 📝 代码说明

### 编译期 vs 运行时

CuTe 的一个重要特性是区分编译期常量和运行时变量：

```cpp
// 编译期常量 - 使用 _N{} 语法
auto coord_static = make_coord(_3{}, _5{});
constexpr int x = get<0>(coord_static);  // OK

// 运行时变量
int a = 3, b = 5;
auto coord_runtime = make_coord(a, b);
// constexpr int y = get<0>(coord_runtime);  // 错误！
```

### 嵌套结构

嵌套 Coord 和 Shape 用于表达层次化的数据结构：

```cpp
// 表示一个分块矩阵：4x4 个 16x16 的块
auto shape = make_shape(
    make_shape(_4{}, _4{}),    // 块网格
    make_shape(_16{}, _16{})   // 每个块的大小
);

// 访问第 (2, 3) 块中的第 (5, 7) 元素
auto coord = make_coord(
    make_coord(2, 3),  // 块坐标
    make_coord(5, 7)   // 块内坐标
);
```

## 🔗 相关资源

- [CUTLASS 官方文档](https://github.com/NVIDIA/cutlass)
- [CuTe 文档](https://github.com/NVIDIA/cutlass/tree/main/media/docs/cute)
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

## 📧 反馈

如果您在编译或运行代码时遇到问题，请检查：
1. CUDA Toolkit 版本是否 >= 12.0
2. CUTLASS 路径是否正确
3. GPU 架构是否支持
4. 编译选项是否完整

