# 6. 使用 Nsight Compute 验证硬件理解

在前面的章节中，我们详细学习了 GPU 的物理架构，包括芯片布局、SM 结构、内存层次等。但理论知识需要通过实践来验证和深化。Nsight Compute 是 NVIDIA 提供的 Kernel 级性能分析工具，可以帮助我们观察程序在实际硬件上的运行情况，验证我们对硬件的理解。

## 6.1 Nsight Compute 简介

### 什么是 Nsight Compute

Nsight Compute（简称 NCU）是 NVIDIA 的下一代 Kernel 性能分析工具，用于替代旧的 nvprof 和 nvvp。NCU 提供了详细的 Kernel 性能指标，包括计算吞吐量、内存带宽、缓存命中率、Occupancy 等，帮助开发者识别性能瓶颈并优化代码。

NCU 的主要特点包括：
- **详细的性能指标**：提供数百个性能计数器，涵盖计算、内存、缓存、调度等各个方面
- **自动化分析**：通过规则引擎自动识别常见的性能问题，如低 Occupancy、Bank 冲突、未合并访问等
- **可视化界面**：提供图形化界面，直观展示性能数据和瓶颈分析
- **命令行模式**：支持命令行模式，方便集成到自动化测试流程中

### 安装和基本使用

NCU 随 CUDA Toolkit 一起安装，无需额外下载。安装 CUDA Toolkit 后，可以通过以下命令验证 NCU 是否可用：

```bash
ncu --version
```

NCU 的基本使用方式是：

```bash
ncu [options] <application> [application arguments]
```

例如，要分析一个名为 `my_program` 的程序，可以使用：

```bash
ncu ./my_program
```

这会运行程序并收集默认的性能指标。NCU 会在程序运行结束后输出分析结果。

## 6.2 验证 SM 利用率

### Occupancy 分析

Occupancy（占用率）是衡量 SM 资源利用率的重要指标。它表示 SM 上活跃的 Warp 数量与最大可能的 Warp 数量的比值。高 Occupancy 通常意味着更好的延迟隐藏能力，但并不总是意味着更高的性能。

使用 NCU 查看 Occupancy：

```bash
ncu --metrics sm__warps_active.avg.pct_of_peak ./my_program
```

这个指标显示了平均活跃 Warp 数量占峰值的百分比。例如，如果输出是 50%，说明平均有一半的 Warp 槽位被使用。

NCU 还提供了 Occupancy 限制因素的分析。使用以下命令可以查看是什么资源限制了 Occupancy：

```bash
ncu --set full ./my_program
```

在输出的报告中，查找"Occupancy"部分，NCU 会指出是寄存器、共享内存还是线程块数量限制了 Occupancy。

### 计算吞吐量分析

计算吞吐量反映了 CUDA Core 和 Tensor Core 的利用率。NCU 提供了多个相关指标：

```bash
ncu --metrics sm__pipe_fma_cycles_active.avg.pct_of_peak ./my_program
```

这个指标显示了 FMA（融合乘加）流水线的活跃时间占总时间的百分比。如果这个值很低（如 10%），说明大部分时间 CUDA Core 是空闲的，可能是因为内存访问或其他因素导致的停顿。

对于使用 Tensor Core 的程序，可以查看：

```bash
ncu --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak ./my_program
```

这个指标显示了 Tensor Core 流水线的活跃时间。

## 6.3 验证内存访问效率

### 全局内存访问分析

全局内存访问的效率对 GPU 性能至关重要。NCU 提供了多个指标来分析全局内存访问：

**内存带宽利用率**：

```bash
ncu --metrics dram__throughput.avg.pct_of_peak ./my_program
```

这个指标显示了实际使用的 HBM 带宽占峰值带宽的百分比。如果这个值接近 100%，说明程序是内存带宽受限的。

**访问合并效率**：

```bash
ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum ./my_program
```

这两个指标分别显示了全局内存加载操作的扇区（Sector）数量和请求（Request）数量。理想情况下，每个请求应该对应一个扇区（128 字节）。如果扇区数量远大于请求数量，说明访问没有很好地合并，存在带宽浪费。

### L2 Cache 分析

L2 Cache 的命中率直接影响全局内存访问的延迟。NCU 提供了 L2 Cache 命中率指标：

```bash
ncu --metrics lts__t_sectors_op_read.sum,lts__t_sectors_op_atom.sum,lts__t_sectors_op_red.sum ./my_program
```

这些指标显示了 L2 Cache 的读取、原子操作和归约操作的扇区数量。结合 HBM 访问量，可以计算出 L2 Cache 的命中率。

### 共享内存 Bank 冲突

共享内存的 Bank 冲突会导致访问被串行化，降低性能。NCU 可以检测 Bank 冲突：

```bash
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum ./my_program
```

这两个指标分别显示了共享内存加载和存储操作的 Bank 冲突数量。如果这个值很高，说明存在严重的 Bank 冲突，需要优化共享内存访问模式。

## 6.4 使用 NCU 的最佳实践

### 从高层次开始

NCU 提供了数百个性能指标，初学者容易被淹没在数据中。建议从高层次的指标开始，逐步深入：

1. 首先使用 `--set full` 获取完整的分析报告，查看 NCU 自动识别的性能问题
2. 根据报告中的建议，关注特定的性能瓶颈（如内存带宽、计算吞吐量等）
3. 使用特定的指标深入分析瓶颈的根本原因
4. 优化代码后，重新运行 NCU 验证改进效果

### 对比基准

单独的性能数字往往难以解释。建议建立基准（Baseline）进行对比：

- 与理论峰值性能对比：例如，如果 FP32 吞吐量只有理论峰值的 10%，说明有很大的优化空间
- 与优化前的版本对比：每次优化后，对比优化前后的性能指标，量化改进效果
- 与参考实现对比：如果有高性能的参考实现（如 cuBLAS），对比自己的实现与参考实现的性能差距

### 关注瓶颈

性能优化应该关注瓶颈，而不是平均分配精力。NCU 的"Roofline"分析可以帮助识别瓶颈：

- 如果程序是计算受限的（Compute-Bound），应该优化计算效率，如使用 Tensor Core、减少分支发散等
- 如果程序是内存受限的（Memory-Bound），应该优化内存访问，如提高访问合并度、使用共享内存等

## 6.5 本节小结

本节介绍了 Nsight Compute 工具的基础使用，以及如何使用它来验证我们对 GPU 硬件的理解。我们了解到：

**NCU 的作用**：NCU 是 NVIDIA 的 Kernel 级性能分析工具，提供详细的性能指标和自动化分析，帮助识别性能瓶颈。

**关键指标**：Occupancy、计算吞吐量、内存带宽利用率、访问合并效率、L2 Cache 命中率、Bank 冲突等都是重要的性能指标。

**分析方法**：从高层次开始，逐步深入；建立基准进行对比；关注瓶颈而不是平均分配精力。

**实践验证**：通过 NCU，我们可以将理论知识与实际硬件行为联系起来，验证和深化对 GPU 架构的理解。

在后续章节中，我们将使用 NCU 来分析具体的优化案例，展示如何将硬件知识应用到实际编程中。

**本章总结**：第1章全面介绍了 GPU 的物理架构，从芯片布局到 SM 内部结构，从内存层次到硬件规格，从物理实现到编程抽象，最后介绍了性能分析工具。这些知识是后续章节的基础，也是编写高性能 GPU 代码的必备知识。

