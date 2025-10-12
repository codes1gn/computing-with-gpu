# Chapter 22: 内容索引

本文档提供 Chapter 22 所有内容文件的索引和导航。

---

## 📁 目录结构

```
chapters/22-cutlass-architecture-and-cute-integration/
├── README.md                          # 章节主文档
├── TASKS.md                           # 任务清单
├── CHAPTER_SUMMARY.md                 # 章节总结
├── CONTENT_INDEX.md                   # 本文件
├── metadata.yaml                      # 元数据
│
├── content/                           # 内容目录
│   ├── README.md                      # 内容概览
│   ├── section_1.md                   # 第 1 节
│   ├── section_2.md                   # 第 2 节
│   ├── section_3.md                   # 第 3 节
│   ├── section_4.md                   # 第 4 节
│   ├── section_5.md                   # 第 5 节
│   ├── section_6.md                   # 第 6 节
│   ├── section_7.md                   # 第 7 节
│   └── section_8.md                   # 第 8 节
│
├── code/                              # 代码目录
│   ├── CMakeLists.txt                 # CMake 配置
│   ├── 01_cutlass_gemm_minimal.cu     # 示例 1
│   ├── 02_device_layer.cu             # 示例 2
│   ├── 03_kernel_layer.cu             # 示例 3
│   ├── 04_mainloop_collective.cu      # 示例 4
│   ├── 05_cute_layout_gemm.cu         # 示例 5
│   ├── 06_cute_tensor_ops.cu          # 示例 6
│   ├── 09_custom_tile_shape.cu        # 示例 9
│   ├── 10_custom_epilogue.cu          # 示例 10
│   ├── 11_profile_cutlass.sh          # 示例 11
│   ├── 12_optimization_comparison.cu  # 示例 12
│   ├── 13_production_gemm.h           # 示例 13 (头文件)
│   ├── 13_production_gemm.cu          # 示例 13 (实现)
│   └── exercises/                     # 练习目录
│       ├── ex1_tile_shape_starter.cu
│       ├── ex1_tile_shape_solution.cu
│       ├── ex2_epilogue_starter.cu
│       ├── ex2_epilogue_solution.cu
│       ├── ex3_tma_wgmma_starter.cu
│       └── ex3_tma_wgmma_solution.cu
│
└── assets/                            # 资源目录
    └── (图表和其他资源)
```

---

## 📖 内容文件详情

### 主要章节

#### [Section 1: CUTLASS 快速入门](content/section_1.md)
- **字数**: ~3,000 字
- **代码示例**: 1 个（250 行）
- **主要内容**:
  - CUTLASS 的设计理念
  - CUTLASS 2.x vs 3.x
  - 第一个 CUTLASS GEMM Kernel
  - 代码走查和性能分析

#### [Section 2: CUTLASS 分层架构深入解析](content/section_2.md)
- **字数**: ~3,500 字
- **代码示例**: 3 个（300-400 行）
- **主要内容**:
  - 五层架构概览
  - Device Layer 实现
  - Kernel Layer 实现
  - Collective Layer 实现
  - Producer-Consumer 模式

#### [Section 3: CuTe 在 CUTLASS 中的集成](content/section_3.md)
- **字数**: ~3,000 字
- **代码示例**: 2 个（250-300 行）
- **主要内容**:
  - CuTe Layout 应用
  - Swizzle 技术
  - CuTe Tensor 操作
  - 性能影响分析

#### [Section 4: CUTLASS 模板系统与定制化](content/section_4.md)
- **字数**: ~2,500 字
- **代码示例**: 2 个（250-300 行）
- **主要内容**:
  - 模板参数详解
  - Tile Shape 选择原则
  - 定制 Tile 配置
  - 自定义 Epilogue

#### [Section 5: CUTLASS 代码阅读指南](content/section_5.md)
- **字数**: ~2,000 字
- **代码示例**: 0 个（代码片段）
- **主要内容**:
  - 源码阅读方法
  - 关键文件索引
  - 设计模式
  - 调试技巧

#### [Section 6: 性能分析与调优实战](content/section_6.md)
- **字数**: ~2,500 字
- **代码示例**: 2 个（150-350 行）
- **主要内容**:
  - Nsight Compute 使用
  - 性能指标解读
  - 常见性能问题
  - 优化案例（50% → 95%）

#### [Section 7: 完整代码示例与练习](content/section_7.md)
- **字数**: ~2,000 字
- **代码示例**: 1 个（600 行）+ 3 个练习
- **主要内容**:
  - Production-Ready GEMM
  - Hands-On 练习
  - 解决方案

#### [Section 8: 常见陷阱与调试技巧](content/section_8.md)
- **字数**: ~1,500 字
- **代码示例**: 0 个（代码片段）
- **主要内容**:
  - 编译错误
  - 运行时错误
  - 调试流程
  - 最佳实践

---

## 💻 代码文件详情

### 核心示例

| 文件 | 行数 | 难度 | 说明 |
|------|------|------|------|
| `01_cutlass_gemm_minimal.cu` | 250 | ⭐⭐ | 最简单的 CUTLASS GEMM |
| `02_device_layer.cu` | 300 | ⭐⭐⭐ | Device Layer 实现 |
| `03_kernel_layer.cu` | 350 | ⭐⭐⭐ | Kernel Layer 实现 |
| `04_mainloop_collective.cu` | 400 | ⭐⭐⭐⭐ | Mainloop Collective |
| `05_cute_layout_gemm.cu` | 250 | ⭐⭐⭐ | CuTe Layout 应用 |
| `06_cute_tensor_ops.cu` | 300 | ⭐⭐⭐ | CuTe Tensor 操作 |
| `09_custom_tile_shape.cu` | 250 | ⭐⭐⭐ | 定制 Tile Shape |
| `10_custom_epilogue.cu` | 300 | ⭐⭐⭐⭐ | 自定义 Epilogue |
| `11_profile_cutlass.sh` | 150 | ⭐⭐ | Profiling 脚本 |
| `12_optimization_comparison.cu` | 350 | ⭐⭐⭐⭐ | 优化对比 |
| `13_production_gemm.h/.cu` | 600 | ⭐⭐⭐⭐⭐ | Production GEMM |

### 练习文件

| 文件 | 类型 | 难度 | 说明 |
|------|------|------|------|
| `ex1_tile_shape_starter.cu` | Starter | ⭐⭐⭐ | Tile Shape 练习 |
| `ex1_tile_shape_solution.cu` | Solution | ⭐⭐⭐ | Tile Shape 解答 |
| `ex2_epilogue_starter.cu` | Starter | ⭐⭐⭐⭐ | Epilogue 练习 |
| `ex2_epilogue_solution.cu` | Solution | ⭐⭐⭐⭐ | Epilogue 解答 |
| `ex3_tma_wgmma_starter.cu` | Starter | ⭐⭐⭐⭐⭐ | TMA/WGMMA 练习 |
| `ex3_tma_wgmma_solution.cu` | Solution | ⭐⭐⭐⭐⭐ | TMA/WGMMA 解答 |

---

## 📊 内容统计

### 总体统计
- **总字数**: ~15,000 字
- **章节数**: 8 个
- **代码示例**: 13 个
- **练习**: 3 个
- **总代码行数**: ~4,500 行
- **图表数量**: 14 个

### 按章节统计

| 章节 | 字数 | 代码示例 | 代码行数 |
|------|------|---------|---------|
| Section 1 | 3,000 | 1 | 250 |
| Section 2 | 3,500 | 3 | 1,050 |
| Section 3 | 3,000 | 2 | 550 |
| Section 4 | 2,500 | 2 | 550 |
| Section 5 | 2,000 | 0 | 0 |
| Section 6 | 2,500 | 2 | 500 |
| Section 7 | 2,000 | 1 | 600 |
| Section 8 | 1,500 | 0 | 0 |
| **总计** | **20,000** | **11** | **3,500** |

---

## 🎯 学习路径

### 推荐阅读顺序

1. **第 1 周**: Section 1-2（理解架构）
   - 阅读 Section 1，运行示例 1
   - 阅读 Section 2，理解五层架构
   - 运行示例 2-4

2. **第 2 周**: Section 3-4（学习 CuTe 和定制）
   - 阅读 Section 3，理解 CuTe 集成
   - 运行示例 5-6
   - 阅读 Section 4，学习定制化
   - 运行示例 9-10

3. **第 3 周**: Section 5-6（代码阅读和优化）
   - 阅读 Section 5，学习源码阅读
   - 阅读 Section 6，学习性能优化
   - 运行示例 11-12

4. **第 4 周**: Section 7-8（实践和总结）
   - 阅读 Section 7，完成练习
   - 阅读 Section 8，学习调试
   - 运行示例 13

### 快速入门路径

如果时间有限，可以按以下顺序快速入门：

1. Section 1 + 示例 1（2 小时）
2. Section 2.1-2.2 + 示例 2（2 小时）
3. Section 3.1-3.2 + 示例 5（2 小时）
4. Section 6.3 + 示例 12（2 小时）

**总计**: 8 小时快速入门

---

## 🔗 相关资源

### 内部链接
- [Chapter README](README.md)
- [Chapter Summary](CHAPTER_SUMMARY.md)
- [Tasks](TASKS.md)
- [Content README](content/README.md)

### 外部资源
- [CUTLASS GitHub](https://github.com/NVIDIA/cutlass)
- [CUTLASS Documentation](https://github.com/NVIDIA/cutlass/tree/main/media/docs)
- [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)

### 相关章节
- Chapter 9-15: CuTe 编程模型
- Chapter 16-21: TMA 完全指南
- Chapter 23: CUTLASS GEMM 深入实现
- Chapter 24: 综合性能优化与调优

---

## 📝 更新日志

- **2025-01-15**: 初始版本，完成所有 8 个章节和 13 个代码示例
- **待更新**: 添加更多练习和案例研究

---

**最后更新**: 2025-01-15  
**版本**: v1.0.0  
**状态**: ✅ 完成

