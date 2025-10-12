# Chapter 24: Getting Started Guide

欢迎来到第 24 章：综合性能优化与调优！本章是全书的综合应用章节，将前面 23 章学到的所有知识整合到实际的性能优化工作中。

## 🎯 本章目标

通过本章学习，你将能够：

1. **建立系统化的性能优化流程**
   - 从建立基线到验证效果的完整流程
   - 科学的方法论和原则

2. **熟练使用性能分析工具**
   - Nsight Compute 进行 Kernel 级别分析
   - Nsight Systems 进行系统级别分析
   - 自定义 Profiling 工具

3. **应用各种优化技术**
   - 内存优化（Coalescing、Tiling、Prefetch）
   - 计算优化（Tensor Core、Warp Specialization）
   - 同步优化（Async Barrier、减少同步点）

4. **解决实际性能问题**
   - 识别性能瓶颈
   - 选择合适的优化技术
   - 验证优化效果

## 📚 学习路径

### 第一步：理解方法论（Section 1）

**阅读内容**：`content/section_1.md`

**关键概念**：
- 性能优化的六步流程
- Amdahl's Law
- Roofline Model
- 80/20 原则

**实践练习**：
```bash
cd code/build
./bin/01_performance_baseline
```

**预期收获**：
- 理解如何建立可靠的性能基线
- 学会使用统计方法验证性能测量
- 掌握性能对比的正确方法

### 第二步：掌握 Profiling 工具（Section 2）

**阅读内容**：`content/section_2.md`

**关键概念**：
- Nsight Compute 的使用方法
- Nsight Systems 的使用方法
- 自定义 Profiling 工具的实现

**实践练习**：
```bash
# 运行 GPU Profiler 演示
./bin/02_gpu_profiler_demo

# 使用 Nsight Compute 分析
../scripts/profile_with_ncu.sh ./bin/02_gpu_profiler_demo

# 使用 Nsight Systems 分析
../scripts/profile_with_nsys.sh ./bin/02_gpu_profiler_demo
```

**预期收获**：
- 能够使用 NCU 进行深度性能分析
- 能够使用 NSys 进行系统级分析
- 能够构建自定义的 Profiling 工具

### 第三步：学习优化案例（Sections 3-9）

**注意**：这些章节目前以概要形式呈现在 `content/CHAPTER_SUMMARY.md` 中。

**学习顺序**：
1. Section 3: Transformer Attention 优化
2. Section 4: ResNet Convolution 优化
3. Section 5: BERT Inference 端到端优化
4. Section 6: Sparse GEMM 优化
5. Section 7: Multi-GPU GEMM 优化
6. Section 8: 常见性能问题与解决方案
7. Section 9: 性能优化的工程实践

## 🛠️ 环境准备

### 硬件要求

**最低要求**：
- NVIDIA GPU with Compute Capability 7.0+
- 8GB GPU 内存

**推荐配置**：
- NVIDIA H100 或 A100
- 40GB+ GPU 内存

### 软件要求

**必需软件**：
```bash
# CUDA Toolkit 12.0+
nvcc --version

# CMake 3.18+
cmake --version

# Nsight Compute
ncu --version

# Nsight Systems
nsys --version
```

**安装指南**：

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    nvidia-cuda-toolkit

# 验证安装
nvidia-smi
nvcc --version
```

## 🚀 快速开始

### 1. 构建代码示例

```bash
# 进入代码目录
cd chapters/24-comprehensive-performance-optimization-and-tuning/code

# 创建构建目录
mkdir build && cd build

# 配置
cmake ..

# 编译
make -j$(nproc)

# 验证
ls bin/
```

### 2. 运行第一个示例

```bash
# 运行性能基线测试
./bin/01_performance_baseline
```

**预期输出**：
```
Performance Baseline Testing Framework
Chapter 24: Comprehensive Performance Optimization

========================================
Performance Baseline: Vector Addition
========================================
Running 5 warmup iterations...
Running 100 timed iterations...
Timing complete!

========================================
Performance Baseline Report
========================================
Test Name:         Vector Addition
Number of runs:    100
Mean time:         0.123 ms
Median time:       0.122 ms
Min time:          0.120 ms
Max time:          0.128 ms
Std deviation:     0.002 ms
Coefficient of variation: 1.63%
========================================
```

### 3. 运行 Profiler 演示

```bash
# 运行 GPU Profiler 演示
./bin/02_gpu_profiler_demo
```

**预期输出**：
```
GPU Profiler Demonstration
Chapter 24: Comprehensive Performance Optimization

Configuration:
  Elements: 1048576
  Iterations: 10
  Threads per block: 256
  Blocks per grid: 4096

Running 10 iterations...

========================================
GPU Profiling Report
========================================
Complete Pipeline:
  Count:  10
  Mean:   2.345 ms
  Min:    2.312 ms
  Max:    2.389 ms
  Stddev: 0.023 ms
  Total:  23.450 ms

  Preprocessing:
    Count:  10
    Mean:   0.234 ms
    ...
```

### 4. 使用 Profiling 工具

```bash
# Nsight Compute 分析
../scripts/profile_with_ncu.sh ./bin/02_gpu_profiler_demo

# Nsight Systems 分析
../scripts/profile_with_nsys.sh ./bin/02_gpu_profiler_demo

# 查看结果
ncu-ui profiling_results/detailed_*.ncu-rep
nsys-ui profiling_results/timeline_*.nsys-rep
```

## 📖 阅读建议

### 第一遍：快速浏览

**目标**：了解整体框架和方法论

**重点**：
- Section 1 的六步流程
- Section 2 的工具使用
- 代码示例的结构

**时间**：2-3 小时

### 第二遍：深入学习

**目标**：理解每个概念和技术细节

**重点**：
- Amdahl's Law 的数学推导
- Roofline Model 的应用
- Profiling 工具的高级用法
- 代码实现的细节

**时间**：1-2 天

### 第三遍：实践练习

**目标**：动手实践，加深理解

**重点**：
- 运行所有代码示例
- 修改参数观察效果
- 使用 Profiling 工具分析
- 尝试自己的优化

**时间**：3-5 天

## 🎓 学习检查清单

### 理论知识
- [ ] 理解性能优化的六步流程
- [ ] 掌握 Amdahl's Law 的应用
- [ ] 理解 Roofline Model
- [ ] 了解常见的优化技术

### 工具使用
- [ ] 能够使用 CUDA Events 计时
- [ ] 能够使用 Nsight Compute 分析 Kernel
- [ ] 能够使用 Nsight Systems 分析系统
- [ ] 能够使用自定义 Profiler

### 实践能力
- [ ] 能够建立性能基线
- [ ] 能够识别性能瓶颈
- [ ] 能够选择合适的优化技术
- [ ] 能够验证优化效果

## 💡 学习技巧

### 1. 动手实践

**不要只看代码，要运行代码！**

```bash
# 运行示例
./bin/01_performance_baseline

# 修改参数
# 编辑 01_performance_baseline.cu
# 重新编译
make

# 观察变化
./bin/01_performance_baseline
```

### 2. 使用 Profiling 工具

**每个示例都用 Profiler 分析一遍！**

```bash
# 分析每个示例
for prog in bin/*; do
    echo "Profiling $prog..."
    ../scripts/profile_with_ncu.sh $prog
done
```

### 3. 记录笔记

**记录你的发现和疑问！**

创建一个学习笔记文件：
```bash
# 创建笔记
touch my_learning_notes.md

# 记录内容
# - 关键概念
# - 性能数据
# - 遇到的问题
# - 解决方案
```

### 4. 对比实验

**通过对比加深理解！**

```bash
# 对比不同的实现
./bin/03_matmul_baseline
./bin/04_matmul_optimized

# 对比 Profiling 结果
ncu-ui profiling_results/baseline_*.ncu-rep
ncu-ui profiling_results/optimized_*.ncu-rep
```

## 🐛 常见问题

### Q1: 编译失败

**问题**：CMake 找不到 CUDA

**解决**：
```bash
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
cmake ..
```

### Q2: 运行时错误

**问题**：No CUDA-capable device

**解决**：
```bash
# 检查 GPU
nvidia-smi

# 检查 CUDA 运行时
./bin/01_performance_baseline
```

### Q3: Profiling 工具不可用

**问题**：ncu 或 nsys 命令找不到

**解决**：
```bash
# 添加到 PATH
export PATH=/usr/local/cuda/bin:$PATH

# 验证
which ncu
which nsys
```

## 📚 参考资料

### 官方文档
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)
- [Nsight Systems Documentation](https://docs.nvidia.com/nsight-systems/)

### 推荐阅读
- Flash Attention 论文
- Roofline Model 论文
- CUTLASS 文档

## 🎯 下一步

完成本章学习后，你应该：

1. **掌握系统化的性能优化方法**
2. **熟练使用 Profiling 工具**
3. **能够独立进行性能优化工作**
4. **将学到的技术应用到实际项目**

**继续学习**：
- 深入研究 CUTLASS 库
- 学习更多优化技术
- 参与开源项目
- 分享你的经验

祝学习愉快！🚀

