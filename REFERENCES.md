# GPU 高性能编程 - 参考资料汇总

> 本文档汇总了电子书中使用的所有参考资料，按类别组织。

---

## 📚 官方文档（Official Documentation）

### CUDA 核心文档

#### 1. CUDA C++ Programming Guide
- **URL**: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- **类型**: 官方编程指南
- **语言**: 英文
- **用途**: CUDA 编程的权威参考
- **重点章节**:
  - Chapter 2: Programming Model
  - Chapter 3: Programming Interface
  - Chapter 5: Performance Guidelines
  - Chapter 10: C++ Language Extensions
  - Chapter 11: Cooperative Groups
- **适用章节**: 全书，特别是 Ch02-Ch07

#### 2. CUDA C++ Best Practices Guide
- **URL**: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- **类型**: 最佳实践指南
- **语言**: 英文
- **用途**: 性能优化和最佳实践
- **重点章节**:
  - Chapter 9: Performance Metrics
  - Chapter 10: Memory Optimizations
  - Chapter 11: Execution Configuration Optimizations
- **适用章节**: Ch06, Ch22-Ch24

#### 3. CUDA Runtime API Documentation
- **URL**: https://docs.nvidia.com/cuda/cuda-runtime-api/
- **类型**: API 参考
- **语言**: 英文
- **用途**: CUDA Runtime API 详细说明
- **适用章节**: Ch02, Ch05-Ch07

#### 4. CUDA Driver API Documentation
- **URL**: https://docs.nvidia.com/cuda/cuda-driver-api/
- **类型**: API 参考
- **语言**: 英文
- **用途**: CUDA Driver API 详细说明
- **适用章节**: 高级主题

---

### 架构文档

#### 5. Hopper Tuning Guide
- **URL**: https://docs.nvidia.com/cuda/pdf/Hopper_Tuning_Guide.pdf
- **类型**: 架构优化指南
- **语言**: 英文
- **用途**: Hopper 架构特定的优化技术
- **重点内容**:
  - TMA 使用指南
  - Thread Block Cluster 优化
  - Warp Group 编程
  - 性能调优建议
- **适用章节**: Ch09, Ch11-Ch16, Ch23

#### 6. NVIDIA Hopper Architecture In-Depth
- **URL**: https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
- **类型**: 技术博客
- **语言**: 英文
- **用途**: Hopper 架构深度解析
- **重点内容**:
  - 架构概览
  - 新特性介绍（TMA, Thread Block Cluster 等）
  - 性能提升分析
- **适用章节**: Ch09, Ch11-Ch16

#### 7. Hopper H100 Whitepaper
- **URL**: https://resources.nvidia.com/en-us-tensor-core
- **类型**: 白皮书
- **语言**: 英文
- **用途**: H100 GPU 完整技术规格
- **适用章节**: Ch09

#### 8. Blackwell Architecture Overview
- **URL**: https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/
- **类型**: 产品页面
- **语言**: 英文
- **用途**: Blackwell 架构概览
- **适用章节**: Ch10

---

### CuTe 和 CUTLASS 文档

#### 9. CUTLASS Documentation
- **URL**: https://docs.nvidia.com/cutlass/
- **类型**: 官方文档
- **语言**: 英文
- **用途**: CUTLASS 库完整文档
- **重点章节**:
  - Overview
  - Programming Guide
  - API Reference
- **适用章节**: Ch20-Ch21

#### 10. CuTe Documentation
- **URL**: https://docs.nvidia.com/cutlass/media/docs/cpp/cute/index.html
- **类型**: 官方文档
- **语言**: 英文
- **用途**: CuTe DSL 编程指南
- **重点内容**:
  - Core Concepts
  - Layout System
  - Tensor Abstraction
- **适用章节**: Ch17-Ch19

#### 11. CuTe TMA Tensors
- **URL**: https://docs.nvidia.com/cutlass/media/docs/cpp/cute/0z_tma_tensors.html
- **类型**: 专题文档
- **语言**: 英文
- **用途**: CuTe 中的 TMA 使用
- **重点内容**:
  - TMA Tensor Map
  - TMA Load/Store
  - 使用示例
- **适用章节**: Ch15, Ch19

---

## 🎓 教程和示例（Tutorials and Examples）

#### 12. Hopper TMA Tutorial (Colfax Research)
- **URL**: https://research.colfax-intl.com/tutorial-hopper-tma/
- **类型**: 实战教程
- **语言**: 英文
- **用途**: TMA 实际使用示例
- **重点内容**:
  - TMA 基础
  - 实际代码示例
  - 性能分析
- **适用章节**: Ch14-Ch15

#### 13. CUTLASS Examples - CuTe
- **URL**: https://github.com/NVIDIA/cutlass/tree/main/examples/cute
- **类型**: 代码示例
- **语言**: C++/CUDA
- **用途**: CuTe 官方示例代码
- **重点内容**:
  - Layout 使用示例
  - Tensor 操作示例
  - TMA 集成示例
- **适用章节**: Ch17-Ch19

#### 14. CUTLASS Examples - General
- **URL**: https://github.com/NVIDIA/cutlass/tree/main/examples
- **类型**: 代码示例
- **语言**: C++/CUDA
- **用途**: CUTLASS 库示例
- **重点内容**:
  - GEMM 实现
  - Convolution 实现
  - 各种优化技术
- **适用章节**: Ch20-Ch21

#### 15. CUDA Samples
- **URL**: https://github.com/NVIDIA/cuda-samples
- **类型**: 代码示例
- **语言**: C++/CUDA
- **用途**: CUDA 官方示例代码
- **适用章节**: Ch02-Ch07

---

## 📖 技术博客和文章（Technical Blogs and Articles）

#### 16. NVIDIA Developer Blog
- **URL**: https://developer.nvidia.com/blog/
- **类型**: 技术博客
- **语言**: 英文
- **用途**: 最新技术文章和案例研究
- **推荐文章**:
  - "CUDA Refresher" 系列
  - "Optimizing CUDA Applications" 系列
  - Hopper 和 Blackwell 相关文章
- **适用章节**: 全书

#### 17. NVIDIA Technical Blog - GPU Architecture
- **URL**: https://developer.nvidia.com/blog/tag/gpu-architecture/
- **类型**: 技术博客
- **语言**: 英文
- **用途**: GPU 架构深度文章
- **适用章节**: Ch03, Ch08-Ch10

---

## 🔧 工具文档（Tools Documentation）

#### 18. Nsight Compute Documentation
- **URL**: https://docs.nvidia.com/nsight-compute/
- **类型**: 工具文档
- **语言**: 英文
- **用途**: Kernel 性能分析工具
- **适用章节**: Ch22

#### 19. Nsight Systems Documentation
- **URL**: https://docs.nvidia.com/nsight-systems/
- **类型**: 工具文档
- **语言**: 英文
- **用途**: 系统级性能分析工具
- **适用章节**: Ch22

#### 20. CUDA-GDB Documentation
- **URL**: https://docs.nvidia.com/cuda/cuda-gdb/
- **类型**: 工具文档
- **语言**: 英文
- **用途**: CUDA 调试器
- **适用章节**: Ch02, Ch22

#### 21. Compute Sanitizer Documentation
- **URL**: https://docs.nvidia.com/compute-sanitizer/
- **类型**: 工具文档
- **语言**: 英文
- **用途**: 内存错误和竞态条件检测
- **适用章节**: Ch22

---

## 📊 性能和基准测试（Performance and Benchmarks）

#### 22. MLPerf Results
- **URL**: https://mlcommons.org/en/inference-datacenter/
- **类型**: 基准测试结果
- **语言**: 英文
- **用途**: GPU 性能基准
- **适用章节**: Ch24

#### 23. NVIDIA GPU Specifications
- **URL**: https://www.nvidia.com/en-us/data-center/
- **类型**: 产品规格
- **语言**: 英文
- **用途**: GPU 硬件规格
- **适用章节**: Ch03, Ch08-Ch10

---

## 📚 学术论文（Academic Papers）

#### 24. "Dissecting the NVIDIA Volta GPU Architecture"
- **作者**: NVIDIA
- **年份**: 2017
- **用途**: Volta 架构详解
- **适用章节**: Ch08

#### 25. "NVIDIA A100 Tensor Core GPU: Performance and Innovation"
- **作者**: NVIDIA
- **年份**: 2020
- **用途**: Ampere 架构详解
- **适用章节**: Ch08

---

## 🌐 社区资源（Community Resources）

#### 26. NVIDIA Developer Forums
- **URL**: https://forums.developer.nvidia.com/
- **类型**: 论坛
- **语言**: 英文
- **用途**: 技术问题讨论
- **适用章节**: 全书

#### 27. Stack Overflow - CUDA Tag
- **URL**: https://stackoverflow.com/questions/tagged/cuda
- **类型**: 问答社区
- **语言**: 英文
- **用途**: 常见问题解答
- **适用章节**: 全书

#### 28. Reddit - r/CUDA
- **URL**: https://www.reddit.com/r/CUDA/
- **类型**: 社区讨论
- **语言**: 英文
- **用途**: 技术讨论和资源分享
- **适用章节**: 全书

---

## 📖 书籍（Books）

#### 29. "Programming Massively Parallel Processors"
- **作者**: David B. Kirk, Wen-mei W. Hwu
- **出版社**: Morgan Kaufmann
- **版本**: 第 4 版（2022）
- **语言**: 英文
- **用途**: GPU 编程经典教材
- **适用章节**: Ch02-Ch07

#### 30. "CUDA by Example"
- **作者**: Jason Sanders, Edward Kandrot
- **出版社**: Addison-Wesley
- **语言**: 英文
- **用途**: CUDA 入门教材
- **适用章节**: Ch02-Ch04

---

## 🔗 相关标准和规范（Standards and Specifications）

#### 31. PTX ISA Documentation
- **URL**: https://docs.nvidia.com/cuda/parallel-thread-execution/
- **类型**: 指令集架构文档
- **语言**: 英文
- **用途**: PTX 汇编语言参考
- **适用章节**: 高级主题

#### 32. CUDA Binary Utilities
- **URL**: https://docs.nvidia.com/cuda/cuda-binary-utilities/
- **类型**: 工具文档
- **语言**: 英文
- **用途**: CUDA 二进制工具
- **适用章节**: 高级主题

---

## 📝 引用格式

在章节中引用参考资料时，请使用以下格式：

### 文中引用

```markdown
根据 CUDA C++ Programming Guide [1]，线程块的最大大小为 1024 个线程。
```

### 章节末尾参考资料列表

```markdown
## 参考资料

1. NVIDIA. "CUDA C++ Programming Guide". 
   https://docs.nvidia.com/cuda/cuda-c-programming-guide/
2. NVIDIA. "Hopper Tuning Guide". 
   https://docs.nvidia.com/cuda/pdf/Hopper_Tuning_Guide.pdf
```

---

## 🔄 更新日志

| 日期 | 更新内容 | 更新人 |
|------|---------|--------|
| 2025-01-15 | 初始版本 | 项目团队 |

---

**维护者**: 项目团队
**最后更新**: 2025-01-15
**版本**: v1.0.0
