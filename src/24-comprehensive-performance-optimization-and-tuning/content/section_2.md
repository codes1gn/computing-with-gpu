# 2. Profiling 工具完全指南

在性能优化的过程中，Profiling（性能分析）是最关键的一步。正如医生需要通过各种检查来诊断病情——血液检查、X光、CT扫描、MRI——性能优化工程师也需要通过 Profiling 工具来诊断性能问题。没有准确的诊断，任何优化都可能是盲目的，甚至可能适得其反。

让我先和你分享一个真实的故事。几年前，我遇到一个工程师，他的矩阵乘法 Kernel 性能很差，只有理论峰值的 10%。他凭直觉认为问题出在计算部分，于是花了两周时间优化计算：使用循环展开、提高指令级并行、尝试各种编译器优化选项……结果性能只提升了 5%。

后来，我建议他用 Nsight Compute 分析一下。Profiling 结果显示：
- DRAM 带宽利用率：92%（接近饱和）
- SM 计算吞吐量：18%（大量空闲）
- Warp Stall 原因：85% 是 Memory Dependency（等待内存）

这些数据清楚地告诉我们：**瓶颈在内存，不在计算**。他应该优化的是内存访问模式（使用 Shared Memory、改善 Coalescing），而不是计算部分。在我的指导下，他用了两天时间实现了 Shared Memory Tiling，性能立即提升了 3 倍。

这个故事告诉我们：**Profiling 不是可选的，而是必需的**。它可以帮助我们：
1. 找出真正的性能瓶颈（而不是凭直觉猜测）
2. 量化优化的效果（而不是主观感觉）
3. 发现隐藏的问题（例如 Bank Conflict、Warp Divergence）
4. 验证优化假设（例如：这个优化真的有效吗？）

NVIDIA 为 GPU 性能分析提供了两个强大的工具：**Nsight Compute** 和 **Nsight Systems**。这两个工具各有侧重，互为补充：

**Nsight Compute（NCU）**：
- **聚焦**：单个 Kernel 的深度分析
- **粒度**：指令级、Warp 级
- **用途**：找出 Kernel 内部的性能瓶颈
- **典型问题**：为什么这个 Kernel 慢？瓶颈在计算还是内存？如何优化？

**Nsight Systems（NSys）**：
- **聚焦**：整个系统的宏观分析
- **粒度**：Kernel 级、API 级
- **用途**：找出系统级的性能问题
- **典型问题**：CPU 和 GPU 如何交互？Kernel 启动开销有多大？是否有并行化的机会？

这两个工具就像医生的不同检查手段：
- **Nsight Systems** 像 X 光，给你一个整体的视图，告诉你哪里有问题
- **Nsight Compute** 像 CT 扫描，深入到问题区域，告诉你具体是什么问题

掌握这两个工具，是成为 GPU 性能优化专家的必经之路。在本节中，我将带你深入学习这两个工具的使用方法：

**第一部分：Nsight Compute 深度使用**
- 基本命令行操作
- Metric Sets 的选择和使用
- 如何解读 Profiling 结果
- 常见性能问题的诊断
- 实战案例：从 Profiling 数据到优化方案

**第二部分：Nsight Systems 深度使用**
- 基本命令行操作
- Timeline 分析技巧
- NVTX 标记的使用
- CPU-GPU 交互分析
- 实战案例：端到端性能优化

**第三部分：自定义 Profiling 工具**
- 为什么需要自定义工具
- 如何构建轻量级的 Profiling 库
- 与 NCU/NSys 的配合使用
- 实战案例：生产环境的性能监控

让我们开始这段 Profiling 之旅。

## 2.1 Nsight Compute 深度使用

### Nsight Compute 简介

Nsight Compute（简称 NCU）是 NVIDIA 提供的 Kernel 级别性能分析工具。它是 GPU 性能优化工程师最重要的工具之一，就像外科医生的手术刀一样不可或缺。

NCU 的强大之处在于它能够收集**极其详细**的性能指标。让我给你一个直观的感受：一个简单的矩阵乘法 Kernel，NCU 可以收集超过 **1000 个**不同的性能指标！这些指标涵盖了 GPU 执行的方方面面：

**计算相关指标**：
- **CUDA Core 利用率**：FP32/FP64/INT32 等不同类型的计算单元的利用率
- **Tensor Core 利用率**：FP16/BF16/TF32/FP8 等 Tensor Core 的利用率
- **指令吞吐量**：每个时钟周期执行的指令数（IPC）
- **指令混合**：不同类型指令（算术、内存、控制流）的比例
- **流水线效率**：流水线的利用率和停顿情况

**内存相关指标**：
- **Global Memory 带宽**：DRAM 的读写带宽和利用率
- **L2 Cache 性能**：L2 的命中率、带宽、延迟
- **L1 Cache 性能**：L1 的命中率、带宽、延迟
- **Shared Memory 性能**：Shared Memory 的带宽、Bank Conflict
- **内存访问模式**：Coalescing 效率、Sector 利用率
- **内存事务**：每次访问产生的事务数

**Warp 调度相关指标**：
- **Warp 执行效率**：Warp 的活跃度和利用率
- **Warp Stall 原因**：Warp 停顿的详细原因分类
  - Memory Dependency（等待内存）
  - Execution Dependency（等待指令执行）
  - Synchronization（等待同步）
  - Texture（等待纹理）
  - Not Selected（未被调度）
- **Warp Divergence**：分支发散的程度

**Occupancy 相关指标**：
- **理论 Occupancy**：基于资源限制计算的理论最大 Occupancy
- **实际 Occupancy**：实际达到的 Occupancy
- **限制因素**：是什么限制了 Occupancy（寄存器、Shared Memory、Block 大小）

**其他高级指标**：
- **Roofline 分析**：算术强度、性能上限
- **Source-Level 分析**：源代码级别的性能热点
- **PTX/SASS 分析**：汇编级别的指令分析

NCU 的强大之处在于，它不仅能告诉你"慢"，还能告诉你"为什么慢"，甚至能给出优化建议。

让我用一个实际的例子来说明 NCU 的威力。这是一个矩阵乘法 Kernel 的 NCU 分析结果（简化版）：

```
Kernel: matmul_naive
Duration: 14.5 ms
Grid Size: 128 x 128 x 1
Block Size: 32 x 32 x 1

Performance Metrics:
  Compute (SM) Throughput:        18.2% of peak
  Memory (DRAM) Throughput:       85.3% of peak
  L2 Cache Hit Rate:              12.5%
  Achieved Occupancy:             62.3%
  Theoretical Occupancy:          100%

Warp Stall Reasons:
  Memory Dependency:              78.5%
  Execution Dependency:           12.3%
  Synchronization:                 5.2%
  Not Selected:                    4.0%

Memory Access Pattern:
  Global Load Transactions:       2,147,483,648
  Global Store Transactions:      16,777,216
  Coalescing Efficiency:          45.2%
  Sector Utilization:             38.7%

Recommendations:
  1. Memory is the primary bottleneck (85% DRAM utilization)
  2. Poor coalescing efficiency (45%) suggests non-optimal access pattern
  3. Low L2 hit rate (12.5%) indicates poor data reuse
  4. Consider using Shared Memory to improve data reuse
  5. Improve memory access pattern to increase coalescing
```

从这个报告，我们可以立即得出结论：
1. **瓶颈在内存**：DRAM 带宽利用率 85%，而 SM 吞吐量只有 18%
2. **内存访问效率低**：Coalescing 效率只有 45%，Sector 利用率只有 39%
3. **数据重用不足**：L2 命中率只有 12.5%
4. **优化方向明确**：使用 Shared Memory，改善内存访问模式

这就是 NCU 的价值：它用数据告诉你问题在哪里，应该如何优化。

### 命令行基本使用

NCU 的基本使用看起来很简单，但要真正掌握它，需要理解各种选项的含义和使用场景。让我从最简单的用法开始，逐步深入。

**入门级用法：快速分析**

```bash
# 最简单的用法：分析整个程序
# 这会分析程序中所有的 Kernel，使用默认的 metric set
ncu ./my_program

# 输出示例：
# ==PROF== Connected to process 12345
# ==PROF== Profiling "matmul_kernel" - 1: 0%....50%....100%
# ==PROF== Profiling "softmax_kernel" - 2: 0%....50%....100%
#
# matmul_kernel (128, 128, 1)x(32, 32, 1), Duration: 14.5 ms
#   Section: GPU Speed Of Light Throughput
#   ----------------------- ----------- ------------
#   Metric Name               Metric Unit Metric Value
#   ----------------------- ----------- ------------
#   DRAM Frequency          cycle/nsecond         1.21
#   SM Frequency            cycle/nsecond         1.98
#   Elapsed Cycles                  cycle  28,710,400
#   Memory Throughput                   %        85.32
#   DRAM Throughput                     %        85.32
#   Duration                      msecond        14.50
#   L1/TEX Cache Throughput             %        23.45
#   L2 Cache Throughput                 %        78.92
#   SM Active Cycles                cycle  27,234,567
#   Compute (SM) Throughput             %        18.23
#   ----------------------- ----------- ------------
```

从这个输出可以看到：
- Memory Throughput 85%，接近饱和
- Compute Throughput 18%，大量空闲
- 结论：内存瓶颈

**进阶用法：选择性分析**

在实际工作中，一个程序可能有几十甚至上百个 Kernel。我们不需要分析所有 Kernel，只需要分析我们关心的那些。

```bash
# 只分析特定名称的 Kernel
# 这在你知道哪个 Kernel 是瓶颈时非常有用
ncu --kernel-name matmul_kernel ./my_program

# 使用正则表达式匹配 Kernel 名称
# 例如：分析所有以 "matmul" 开头的 Kernel
ncu --kernel-regex "matmul.*" ./my_program

# 例如：分析所有包含 "gemm" 的 Kernel
ncu --kernel-regex ".*gemm.*" ./my_program

# 只分析第 N 次调用的 Kernel（从 0 开始计数）
# 这在 Kernel 被多次调用，但只想分析特定调用时有用
# 例如：跳过前 10 次调用，只分析第 11 次
ncu --launch-skip 10 --launch-count 1 ./my_program

# 分析多次调用
# 例如：跳过前 10 次，分析接下来的 5 次
ncu --launch-skip 10 --launch-count 5 ./my_program
```

**为什么需要选择性分析？**

1. **节省时间**：Profiling 是有开销的，分析一个 Kernel 可能需要几秒到几分钟
2. **聚焦问题**：只分析瓶颈 Kernel，避免被大量无关信息淹没
3. **避免干扰**：某些 Kernel（例如初始化 Kernel）可能会干扰分析

**实际案例：如何找到要分析的 Kernel**

假设你有一个深度学习训练程序，包含 50+ 个 Kernel。如何找到瓶颈 Kernel？

步骤 1：先用 Nsight Systems 做宏观分析
```bash
nsys profile -o timeline ./my_program
nsys stats timeline.nsys-rep
```

输出示例：
```
CUDA Kernel Statistics:

 Time(%)  Total Time (ns)  Instances  Avg (ns)   Med (ns)   Min (ns)  Max (ns)   StdDev (ns)           Name
 -------  ---------------  ---------  ---------  ---------  --------  ---------  -----------  -------------------------
    45.2   4,520,000,000        100  45,200,000  45,100,000  44,800,000  46,500,000    450,000  volta_sgemm_128x128_nn
    23.5   2,350,000,000        100  23,500,000  23,400,000  23,200,000  24,100,000    230,000  maxwell_scudnn_128x128_relu
    12.3   1,230,000,000        100  12,300,000  12,250,000  12,100,000  12,600,000    120,000  softmax_kernel
     8.7     870,000,000        100   8,700,000   8,680,000   8,600,000   8,900,000     87,000  layernorm_kernel
     ...
```

从这个输出可以看到：
- `volta_sgemm_128x128_nn` 占用了 45% 的时间，是最大的瓶颈
- `maxwell_scudnn_128x128_relu` 占用了 23.5% 的时间，是第二大瓶颈

步骤 2：用 NCU 深度分析这两个 Kernel
```bash
# 分析 GEMM Kernel
ncu --kernel-name "volta_sgemm_128x128_nn" --set full --export gemm_profile ./my_program

# 分析 ReLU Kernel
ncu --kernel-name "maxwell_scudnn_128x128_relu" --set full --export relu_profile ./my_program
```

**高级用法：控制 Profiling 行为**

```bash
# 设置 Profiling 的详细程度
# --print-summary: 只打印摘要（默认）
# --print-details: 打印详细信息
# --print-source: 打印源代码级别的分析
ncu --print-details ./my_program

# 控制输出格式
# --csv: 输出 CSV 格式（方便后续处理）
# --page raw: 输出原始数据
ncu --csv ./my_program > profile.csv

# 设置采样频率
# 对于长时间运行的 Kernel，可以使用采样模式
ncu --sampling-interval 1000 ./my_program

# 设置超时时间
# 防止 Profiling 时间过长
ncu --timeout 60 ./my_program  # 60 秒超时
```

**常见问题和解决方案**

**问题 1：Profiling 时间太长**

```bash
# 解决方案 1：只分析部分 Kernel
ncu --kernel-name my_kernel ./my_program

# 解决方案 2：使用更轻量的 metric set
ncu --set speed_of_light ./my_program  # 而不是 --set full

# 解决方案 3：减少分析的调用次数
ncu --launch-count 1 ./my_program  # 只分析第一次调用
```

**问题 2：找不到 Kernel**

```bash
# 解决方案：先列出所有 Kernel
ncu --list-kernels ./my_program

# 输出示例：
# Kernel 0: matmul_kernel(float*, float*, float*, int, int, int)
# Kernel 1: softmax_kernel(float*, float*, int)
# Kernel 2: layernorm_kernel(float*, float*, float*, int, int)

# 然后使用正确的名称
ncu --kernel-name "matmul_kernel(float*, float*, float*, int, int, int)" ./my_program
```

**问题 3：权限不足**

```bash
# 某些系统需要 root 权限才能 Profile
# 解决方案 1：使用 sudo
sudo ncu ./my_program

# 解决方案 2：设置环境变量（推荐）
# 添加到 ~/.bashrc
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee -a /etc/modprobe.d/nvidia-profiling.conf
sudo update-initramfs -u
# 重启系统
```

但是，简单的用法只能给出有限的信息。要进行深度分析，我们需要使用更高级的选项，特别是 **Metric Sets**。

### 使用 Metric Sets 进行深度分析

Metric Sets 是 NCU 最强大的功能之一。它们是预定义的性能指标集合，针对不同的分析目的进行了优化。理解和正确使用 Metric Sets，是高效 Profiling 的关键。

**什么是 Metric Set？**

想象你去医院体检，医生会根据你的需求提供不同的体检套餐：
- **基础套餐**：快速检查，了解大致情况
- **全面套餐**：详细检查，深入了解每个器官
- **专项套餐**：针对特定问题（例如心脏、肝脏）的深度检查

Metric Sets 就是 NCU 的"体检套餐"。每个 Set 包含一组相关的性能指标，针对不同的分析场景进行了优化。

**查看可用的 Metric Sets**

```bash
# 列出所有可用的 sets
ncu --list-sets

# 输出示例：
# Available sets:
#   full          - All available metrics (slowest, most comprehensive)
#   detailed      - Detailed metrics for in-depth analysis (recommended)
#   roofline      - Metrics for roofline analysis
#   speed_of_light - Quick performance ceiling estimation (fastest)
#   default       - Default metrics for general analysis
#   ...
```

**主要 Metric Sets 详解**

让我详细介绍几个最常用的 Metric Sets：

**1. speed_of_light（快速评估）**

这是最快的 Metric Set，用于快速评估 Kernel 的性能上限。

```bash
ncu --set speed_of_light ./my_program
```

收集的指标：
- SM Throughput（计算吞吐量）
- Memory Throughput（内存吞吐量）
- L1/L2 Cache Throughput
- Duration（执行时间）

输出示例：
```
Section: GPU Speed Of Light Throughput
----------------------- ----------- ------------
Metric Name               Metric Unit Metric Value
----------------------- ----------- ------------
DRAM Frequency          cycle/nsecond         1.21
SM Frequency            cycle/nsecond         1.98
Elapsed Cycles                  cycle  28,710,400
Memory Throughput                   %        85.32
DRAM Throughput                     %        85.32
Duration                      msecond        14.50
L1/TEX Cache Throughput             %        23.45
L2 Cache Throughput                 %        78.92
SM Active Cycles                cycle  27,234,567
Compute (SM) Throughput             %        18.23
----------------------- ----------- ------------
```

**何时使用**：
- 快速判断瓶颈在计算还是内存
- 初步评估优化空间
- 对比不同实现的性能上限

**优点**：
- 速度快（通常 < 5 秒）
- 信息足够做初步判断
- 适合频繁运行

**缺点**：
- 信息不够详细
- 无法深入分析具体问题

**2. roofline（Roofline 分析）**

专门用于 Roofline Model 分析，判断 Kernel 是计算受限还是内存受限。

```bash
ncu --set roofline ./my_program
```

收集的指标：
- Arithmetic Intensity（算术强度）
- Achieved Performance（实际性能）
- Peak Performance（峰值性能）
- Memory Bandwidth（内存带宽）

输出示例：
```
Section: Roofline Analysis
----------------------- ----------- ------------
Metric Name               Metric Unit Metric Value
----------------------- ----------- ------------
Arithmetic Intensity      FLOP/byte         10.7
Achieved Performance          TFLOPS         28.5
Peak FP32 Performance         TFLOPS         67.0
Peak Memory Bandwidth          TB/s          3.35
Memory Bound Performance      TFLOPS         35.8
Compute Bound Performance     TFLOPS         67.0
Performance Ceiling           TFLOPS         35.8
Bottleneck                                  Memory
----------------------- ----------- ------------
```

**何时使用**：
- 需要进行 Roofline 分析
- 判断优化方向（内存 vs 计算）
- 评估理论性能上限

**优点**：
- 直接给出瓶颈类型
- 提供理论性能上限
- 适合指导优化方向

**缺点**：
- 不提供具体的优化建议
- 需要理解 Roofline Model

**3. detailed（详细分析）**

这是日常分析最常用的 Metric Set，平衡了详细程度和收集时间。

```bash
ncu --set detailed ./my_program
```

收集的指标（部分）：
- 所有 speed_of_light 的指标
- Warp Stall 原因详细分类
- Memory Access Pattern 分析
- Occupancy 详细信息
- Instruction Mix（指令混合）
- Branch Efficiency（分支效率）

输出示例（简化）：
```
Section: Compute Workload Analysis
  Executed Ipc Active                                   inst/cycle        1.23
  Executed Ipc Elapsed                                  inst/cycle        0.87
  Issue Slots Busy                                               %       45.67
  Issued Ipc Active                                     inst/cycle        1.45

Section: Memory Workload Analysis
  Memory Throughput                                              %       85.32
  L1/TEX Hit Rate                                                %       12.45
  L2 Hit Rate                                                    %       34.56
  Global Load Efficiency                                         %       78.90
  Global Store Efficiency                                        %       92.34
  Shared Memory Efficiency                                       %       98.76

Section: Scheduler Statistics
  Warp Cycles Per Issued Instruction                       cycle        8.45
  Warp Cycles Per Executed Instruction                     cycle        7.23
  Avg. Active Threads Per Warp                                          28.34
  Avg. Not Predicated Off Threads Per Warp                             30.12

Section: Warp State Statistics
  Warp Cycles Per Issued Instruction                       cycle        8.45
  Stall Sampling                                                 %      100.00
  Stall Memory Dependency                                        %       78.45
  Stall Execution Dependency                                     %       12.34
  Stall Synchronization                                          %        5.23
  Stall Other                                                    %        3.98
```

**何时使用**：
- 日常性能分析
- 需要了解 Kernel 的详细行为
- 寻找具体的优化点

**优点**：
- 信息详细但不过载
- 收集时间可接受（通常 10-30 秒）
- 适合大多数分析场景

**缺点**：
- 不如 full set 全面
- 某些高级指标可能缺失

**4. full（全面分析）**

这是最全面的 Metric Set，收集所有可用的性能指标。

```bash
ncu --set full ./my_program
```

收集的指标：
- 所有 detailed 的指标
- Source-Level 分析
- PTX/SASS 指令级分析
- Memory Transaction 详细信息
- Warp Divergence 详细信息
- 所有可用的硬件计数器

**何时使用**：
- 深度优化，需要所有可能的信息
- 调试复杂的性能问题
- 研究 GPU 架构行为

**优点**：
- 最全面的信息
- 可以发现隐藏的问题
- 适合深度分析

**缺点**：
- 收集时间很长（可能几分钟）
- 信息量巨大，可能难以消化
- 不适合频繁运行

**Metric Sets 的选择策略**

根据我的经验，我建议采用"三步走"策略：

**第一步：快速评估（speed_of_light）**
```bash
ncu --set speed_of_light --kernel-name my_kernel ./my_program
```
目的：快速判断瓶颈类型，决定优化方向

**第二步：详细分析（detailed 或 roofline）**
```bash
# 如果需要 Roofline 分析
ncu --set roofline --kernel-name my_kernel ./my_program

# 如果需要详细的性能指标
ncu --set detailed --kernel-name my_kernel ./my_program
```
目的：深入了解性能特征，找出具体问题

**第三步：深度优化（full，可选）**
```bash
ncu --set full --kernel-name my_kernel --export full_profile ./my_program
```
目的：收集所有信息，用于深度优化或调试复杂问题

**实际案例：使用 Metric Sets 优化矩阵乘法**

让我展示一个完整的优化流程：

```bash
#!/bin/bash
# 矩阵乘法性能分析脚本

PROGRAM="./matmul_benchmark"
KERNEL="matmul_kernel"

echo "Step 1: Quick assessment with speed_of_light"
ncu --set speed_of_light --kernel-name $KERNEL $PROGRAM

# 输出显示：Memory Throughput 85%, Compute Throughput 18%
# 结论：内存瓶颈

echo "Step 2: Roofline analysis"
ncu --set roofline --kernel-name $KERNEL $PROGRAM

# 输出显示：Arithmetic Intensity 10.7 FLOP/Byte
# 平衡点：20 FLOP/Byte
# 结论：确实是内存受限

echo "Step 3: Detailed memory analysis"
ncu --set detailed --kernel-name $KERNEL --section MemoryWorkloadAnalysis $PROGRAM

# 输出显示：
# - Coalescing Efficiency: 45%（很低！）
# - L2 Hit Rate: 12%（很低！）
# - Global Load Transactions: 2,147,483,648（太多！）
# 结论：内存访问效率低，需要使用 Shared Memory

echo "Step 4: After optimization - verify improvement"
ncu --set speed_of_light --kernel-name matmul_tiled $PROGRAM

# 输出显示：Memory Throughput 35%, Compute Throughput 55%
# 结论：优化成功，瓶颈从内存转移到计算
```

这个案例展示了如何使用不同的 Metric Sets 来指导优化：
1. 用 speed_of_light 快速判断瓶颈
2. 用 roofline 确认瓶颈类型
3. 用 detailed 找出具体问题
4. 优化后再次验证

**Metric Sets 的组合使用**

有时候，我们需要同时使用多个 Metric Sets：

```bash
# 同时使用多个 sets
ncu --set speed_of_light,roofline --kernel-name my_kernel ./my_program

# 或者分别运行，然后合并结果
ncu --set speed_of_light --export sol ./my_program
ncu --set roofline --export roofline ./my_program
ncu --set detailed --export detailed ./my_program

# 在 GUI 中同时打开多个报告进行对比
ncu-ui sol.ncu-rep roofline.ncu-rep detailed.ncu-rep
```

通过合理使用 Metric Sets，我们可以高效地进行性能分析，既不浪费时间收集无用信息，也不遗漏关键数据。

### 收集特定的 Metrics

虽然 Metric Sets 很方便，但有时候我们只关心某些特定的性能指标。这时，我们可以精确指定要收集的 Metrics，既节省时间，又得到我们需要的信息。

**为什么需要收集特定 Metrics？**

1. **节省时间**：只收集需要的指标，Profiling 时间大大缩短
2. **聚焦问题**：避免被大量无关信息淹没
3. **自动化分析**：方便编写脚本进行自动化分析
4. **持续监控**：在 CI/CD 中集成性能监控

**查看可用的 Metrics**

NCU 提供了数千个 Metrics，如何找到我们需要的？

```bash
# 列出所有可用的 metrics
ncu --query-metrics

# 输出示例（部分）：
# dram__bytes.sum                                    byte
# dram__bytes_read.sum                               byte
# dram__bytes_write.sum                              byte
# dram__cycles_active.avg                            cycle
# dram__cycles_active.max                            cycle
# dram__cycles_active.min                            cycle
# dram__cycles_active.sum                            cycle
# dram__cycles_elapsed.avg                           cycle
# dram__throughput.avg.pct_of_peak_sustained_elapsed %
# ...（数千行）

# 搜索特定的 metrics（使用 grep）
ncu --query-metrics | grep "throughput"

# 输出示例：
# dram__throughput.avg.pct_of_peak_sustained_elapsed
# l1tex__throughput.avg.pct_of_peak_sustained_elapsed
# lts__throughput.avg.pct_of_peak_sustained_elapsed
# sm__throughput.avg.pct_of_peak_sustained_elapsed
# ...

# 搜索与 Tensor Core 相关的 metrics
ncu --query-metrics | grep "tensor"

# 搜索与 Occupancy 相关的 metrics
ncu --query-metrics | grep "occupancy"
```

**收集特定 Metrics 的语法**

```bash
# 基本语法
ncu --metrics <metric1>,<metric2>,<metric3> ./my_program

# 示例：收集三个最重要的指标
ncu --metrics \
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__throughput.avg.pct_of_peak_sustained_elapsed \
./my_program

# 注意：
# 1. Metrics 之间用逗号分隔
# 2. 不要有空格
# 3. 可以使用反斜杠换行（提高可读性）
```

**常用 Metrics 详解**

让我详细介绍一些最常用的 Metrics：

**1. 计算相关 Metrics**

```bash
# SM 吞吐量（最重要的计算指标）
# 表示 SM 的计算吞吐量占峰值的百分比
sm__throughput.avg.pct_of_peak_sustained_elapsed

# 指令执行吞吐量
# 表示每个时钟周期执行的指令数
sm__inst_executed.avg.pct_of_peak_sustained_elapsed

# Tensor Core 利用率（如果使用 Tensor Core）
# 表示 Tensor Core 的活跃时间占总时间的百分比
sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed

# IPC (Instructions Per Cycle)
# 表示每个时钟周期执行的指令数
smsp__inst_executed_per_cycle_active.avg

# 示例：收集计算相关指标
ncu --metrics \
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__inst_executed.avg.pct_of_peak_sustained_elapsed,\
sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,\
smsp__inst_executed_per_cycle_active.avg \
--kernel-name my_kernel ./my_program
```

**2. 内存相关 Metrics**

```bash
# DRAM 带宽利用率（最重要的内存指标）
# 表示 DRAM 带宽占峰值的百分比
dram__throughput.avg.pct_of_peak_sustained_elapsed

# DRAM 读写字节数
dram__bytes_read.sum
dram__bytes_write.sum

# L1 Cache 吞吐量
l1tex__throughput.avg.pct_of_peak_sustained_elapsed

# L1 Cache 命中率
l1tex__t_sector_hit_rate.pct

# L2 Cache 吞吐量
lts__throughput.avg.pct_of_peak_sustained_elapsed

# L2 Cache 命中率
lts__t_sector_hit_rate.pct

# Global Memory Load/Store 效率
# 表示实际传输的数据占请求数据的百分比
smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct
smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct

# 示例：收集内存相关指标
ncu --metrics \
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__bytes_read.sum,\
dram__bytes_write.sum,\
l1tex__t_sector_hit_rate.pct,\
lts__t_sector_hit_rate.pct \
--kernel-name my_kernel ./my_program
```

**3. Warp 调度相关 Metrics**

```bash
# Warp 执行效率
# 表示活跃 Warp 占总 Warp 的百分比
sm__warps_active.avg.pct_of_peak_sustained_elapsed

# Warp Stall 原因（最重要的调试指标）
# 表示 Warp 因各种原因停顿的时间百分比
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct  # 等待内存
smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct  # 等待计算
smsp__warp_issue_stalled_barrier_per_warp_active.pct  # 等待同步

# Warp Divergence
# 表示分支发散的程度
smsp__thread_inst_executed_per_inst_executed.ratio

# 示例：收集 Warp 调度相关指标
ncu --metrics \
sm__warps_active.avg.pct_of_peak_sustained_elapsed,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,\
smsp__warp_issue_stalled_barrier_per_warp_active.pct \
--kernel-name my_kernel ./my_program
```

**4. Occupancy 相关 Metrics**

```bash
# 实际 Occupancy
# 表示实际活跃的 Warp 占理论最大 Warp 的百分比
sm__warps_active.avg.pct_of_peak_sustained_elapsed

# 理论 Occupancy
# 基于资源限制计算的理论最大 Occupancy
sm__maximum_warps_per_active_cycle_pct

# 每个 SM 的活跃 Warp 数
sm__warps_active.avg.per_cycle_active

# 示例：收集 Occupancy 相关指标
ncu --metrics \
sm__warps_active.avg.pct_of_peak_sustained_elapsed,\
sm__maximum_warps_per_active_cycle_pct,\
sm__warps_active.avg.per_cycle_active \
--kernel-name my_kernel ./my_program
```

**实战案例：构建自定义性能监控脚本**

让我展示如何使用特定 Metrics 构建一个自动化的性能监控脚本：

```bash
#!/bin/bash
# File: monitor_performance.sh
# 自动化性能监控脚本

PROGRAM="./my_program"
KERNEL="my_kernel"
OUTPUT_DIR="./performance_logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

mkdir -p $OUTPUT_DIR

echo "Collecting performance metrics for $KERNEL..."

# 定义要收集的 metrics
METRICS="sm__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__t_sector_hit_rate.pct,\
lts__t_sector_hit_rate.pct,\
sm__warps_active.avg.pct_of_peak_sustained_elapsed,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"

# 收集数据
ncu --metrics $METRICS \
    --kernel-name $KERNEL \
    --csv \
    $PROGRAM > $OUTPUT_DIR/metrics_$TIMESTAMP.csv

# 解析结果
echo "Parsing results..."
python3 << EOF
import csv
import sys

# 读取 CSV
with open('$OUTPUT_DIR/metrics_$TIMESTAMP.csv', 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        sm_throughput = float(row.get('sm__throughput.avg.pct_of_peak_sustained_elapsed', 0))
        dram_throughput = float(row.get('dram__throughput.avg.pct_of_peak_sustained_elapsed', 0))
        l1_hit_rate = float(row.get('l1tex__t_sector_hit_rate.pct', 0))
        l2_hit_rate = float(row.get('lts__t_sector_hit_rate.pct', 0))
        occupancy = float(row.get('sm__warps_active.avg.pct_of_peak_sustained_elapsed', 0))
        memory_stall = float(row.get('smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct', 0))

        print(f"Performance Summary:")
        print(f"  SM Throughput:     {sm_throughput:.2f}%")
        print(f"  DRAM Throughput:   {dram_throughput:.2f}%")
        print(f"  L1 Hit Rate:       {l1_hit_rate:.2f}%")
        print(f"  L2 Hit Rate:       {l2_hit_rate:.2f}%")
        print(f"  Occupancy:         {occupancy:.2f}%")
        print(f"  Memory Stall:      {memory_stall:.2f}%")
        print()

        # 判断瓶颈
        if dram_throughput > 70:
            print("Bottleneck: Memory (DRAM bandwidth saturated)")
            print("Recommendation: Use Shared Memory, improve coalescing")
        elif sm_throughput > 70:
            print("Bottleneck: Compute (SM throughput saturated)")
            print("Recommendation: Use Tensor Core, improve ILP")
        elif memory_stall > 50:
            print("Bottleneck: Memory latency")
            print("Recommendation: Improve cache hit rate, use prefetching")
        else:
            print("No clear bottleneck, consider improving occupancy")
EOF

echo "Results saved to $OUTPUT_DIR/metrics_$TIMESTAMP.csv"
```

这个脚本展示了如何：
1. 收集特定的性能指标
2. 将结果保存为 CSV 格式
3. 自动解析和分析结果
4. 给出优化建议

**Metrics 命名规则**

NCU 的 Metrics 命名遵循一定的规则，理解这些规则可以帮助我们快速找到需要的 Metrics：

```
<unit>__<metric>.<aggregation>.<modifier>

例如：
dram__throughput.avg.pct_of_peak_sustained_elapsed
│    │           │   │
│    │           │   └─ modifier: 占峰值的百分比
│    │           └───── aggregation: 平均值
│    └───────────────── metric: 吞吐量
└────────────────────── unit: DRAM

常见的 unit:
- dram: DRAM
- l1tex: L1/Texture Cache
- lts: L2 Cache (Last-Level Cache)
- sm: Streaming Multiprocessor
- smsp: SM Sub-Partition

常见的 aggregation:
- avg: 平均值
- sum: 总和
- max: 最大值
- min: 最小值

常见的 modifier:
- pct_of_peak_sustained_elapsed: 占峰值的百分比
- per_cycle_active: 每个活跃周期
- per_second: 每秒
```

通过理解这些规则，我们可以更容易地找到需要的 Metrics。

### 导出和分析报告

NCU 的一个强大功能是可以将分析结果导出为文件，这样我们可以：
1. 在 GUI 中进行可视化分析
2. 对比不同版本的性能
3. 与团队成员分享分析结果
4. 进行自动化的性能回归测试

**导出报告的基本用法**

```bash
# 导出为 .ncu-rep 文件（推荐格式）
ncu --set full --export my_profile ./my_program

# 这会生成 my_profile.ncu-rep 文件

# 指定导出路径
ncu --set full --export /path/to/profiles/my_profile ./my_program

# 强制覆盖已存在的文件
ncu --set full --export my_profile --force-overwrite ./my_program

# 导出多个 Kernel 的报告
ncu --set full --export my_profile --kernel-regex ".*" ./my_program
# 这会生成 my_profile.ncu-rep，包含所有 Kernel 的数据
```

**在 GUI 中打开和分析报告**

```bash
# 打开单个报告
ncu-ui my_profile.ncu-rep

# 同时打开多个报告进行对比
ncu-ui baseline.ncu-rep optimized.ncu-rep

# 在后台打开 GUI（不阻塞终端）
ncu-ui my_profile.ncu-rep &
```

**GUI 的主要视图**

NCU 的 GUI 提供了多个视图，每个视图针对不同的分析需求：

**1. Details 页面（详细信息）**

这是最常用的页面，显示所有收集的 Metrics。

主要功能：
- 查看所有性能指标
- 按类别筛选指标
- 搜索特定指标
- 导出为 CSV

使用技巧：
```
1. 使用搜索框快速找到指标
   例如：搜索 "throughput" 找到所有吞吐量相关指标

2. 使用过滤器只显示重要指标
   点击 "Filter" -> "Show only metrics with issues"

3. 查看指标的详细说明
   鼠标悬停在指标名称上，会显示详细说明

4. 对比多个报告
   在 "Baseline" 下拉菜单中选择基线报告
   GUI 会自动计算差异和加速比
```

**2. Source 页面（源代码分析）**

这个页面显示源代码级别的性能分析，可以看到每一行代码的执行时间。

主要功能：
- 查看源代码
- 查看每行代码的执行时间
- 查看热点代码行
- 查看 PTX/SASS 汇编代码

使用技巧：
```
1. 找出热点代码行
   按 "Duration" 列排序，找出执行时间最长的代码行

2. 查看汇编代码
   右键点击代码行 -> "Show SASS"
   可以看到对应的汇编指令

3. 理解为什么某行代码慢
   查看该行的 Metrics，例如：
   - Memory Transactions: 内存访问次数
   - Warp Stalls: Warp 停顿时间
   - Branch Divergence: 分支发散程度
```

**3. Memory Workload Analysis（内存负载分析）**

这个页面专门分析内存访问模式，是优化内存瓶颈的关键工具。

主要功能：
- 分析内存访问模式
- 查看 Coalescing 效率
- 查看 Cache 命中率
- 查看内存事务数

关键指标：
```
1. Memory Throughput
   - 显示内存带宽利用率
   - 如果 > 70%，说明内存是瓶颈

2. L1/L2 Cache Hit Rate
   - 显示缓存命中率
   - 低命中率说明数据重用不足

3. Global Memory Access Pattern
   - Coalescing Efficiency: 合并访问效率
   - Sector Utilization: 扇区利用率
   - 低效率说明访问模式不理想

4. Shared Memory Bank Conflicts
   - 显示 Bank Conflict 的次数
   - 高冲突会降低 Shared Memory 性能
```

**4. Compute Workload Analysis（计算负载分析）**

这个页面分析计算负载，是优化计算瓶颈的关键工具。

主要功能：
- 分析指令混合
- 查看 IPC（Instructions Per Cycle）
- 查看流水线利用率
- 查看 Tensor Core 利用率

关键指标：
```
1. SM Throughput
   - 显示 SM 计算吞吐量
   - 如果 > 70%，说明计算是瓶颈

2. IPC (Instructions Per Cycle)
   - 显示每个周期执行的指令数
   - 低 IPC 说明指令级并行不足

3. Instruction Mix
   - 显示不同类型指令的比例
   - 例如：算术指令、内存指令、控制流指令

4. Tensor Core Utilization
   - 显示 Tensor Core 的利用率
   - 如果使用 Tensor Core，这个指标很重要
```

**5. Scheduler Statistics（调度统计）**

这个页面分析 Warp 调度，帮助理解为什么 Warp 会停顿。

主要功能：
- 分析 Warp Stall 原因
- 查看 Warp 执行效率
- 查看 Occupancy

关键指标：
```
1. Warp Stall Reasons
   - Memory Dependency: 等待内存（最常见）
   - Execution Dependency: 等待指令执行
   - Synchronization: 等待同步
   - Not Selected: 未被调度

2. Warp Execution Efficiency
   - 显示 Warp 的活跃度
   - 低效率说明 Warp Divergence 或 Occupancy 问题

3. Occupancy
   - Theoretical Occupancy: 理论最大值
   - Achieved Occupancy: 实际达到的值
   - 差距大说明有优化空间
```

**从报告中提取数据（命令行）**

有时候，我们需要在命令行中提取报告数据，用于自动化分析：

```bash
# 从报告中提取所有 metrics（CSV 格式）
ncu --import my_profile.ncu-rep --csv > metrics.csv

# 提取特定页面的数据
ncu --import my_profile.ncu-rep --page details --csv > details.csv
ncu --import my_profile.ncu-rep --page raw --csv > raw.csv

# 提取特定 section 的数据
ncu --import my_profile.ncu-rep --section MemoryWorkloadAnalysis --csv > memory.csv
ncu --import my_profile.ncu-rep --section ComputeWorkloadAnalysis --csv > compute.csv

# 提取特定 metrics
ncu --import my_profile.ncu-rep \
    --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
             dram__throughput.avg.pct_of_peak_sustained_elapsed \
    --csv > key_metrics.csv
```

**对比多个报告**

对比不同版本的性能是优化过程中的重要环节：

```bash
# 方法 1：在 GUI 中对比
ncu-ui baseline.ncu-rep optimized.ncu-rep

# 在 GUI 中：
# 1. 选择 "Baseline" 下拉菜单
# 2. 选择 baseline.ncu-rep 作为基线
# 3. GUI 会自动显示差异和加速比

# 方法 2：在命令行中对比
ncu --import baseline.ncu-rep optimized.ncu-rep --csv > comparison.csv

# 方法 3：使用脚本对比
python3 << 'EOF'
import csv
import sys

def read_metrics(filename):
    metrics = {}
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            metric_name = row['Metric Name']
            metric_value = float(row['Metric Value'])
            metrics[metric_name] = metric_value
    return metrics

baseline = read_metrics('baseline_metrics.csv')
optimized = read_metrics('optimized_metrics.csv')

print("Performance Comparison:")
print("-" * 80)
print(f"{'Metric':<50} {'Baseline':>12} {'Optimized':>12} {'Change':>12}")
print("-" * 80)

for metric in baseline:
    if metric in optimized:
        b_val = baseline[metric]
        o_val = optimized[metric]
        change = ((o_val - b_val) / b_val * 100) if b_val != 0 else 0
        print(f"{metric:<50} {b_val:>12.2f} {o_val:>12.2f} {change:>11.2f}%")
EOF
```

**实战案例：完整的 Profiling 和分析流程**

让我展示一个完整的 Profiling 和分析流程：

```bash
#!/bin/bash
# File: complete_profiling.sh
# 完整的 Profiling 和分析流程

PROGRAM="./matmul_benchmark"
KERNEL="matmul_kernel"
OUTPUT_DIR="./profiling_results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

mkdir -p $OUTPUT_DIR

echo "========================================="
echo "Complete Profiling Workflow"
echo "========================================="
echo "Program: $PROGRAM"
echo "Kernel: $KERNEL"
echo "Output: $OUTPUT_DIR"
echo ""

# Step 1: Quick assessment
echo "Step 1: Quick Assessment (speed_of_light)"
echo "-----------------------------------------"
ncu --set speed_of_light \
    --kernel-name $KERNEL \
    --export $OUTPUT_DIR/sol_$TIMESTAMP \
    --force-overwrite \
    $PROGRAM

# Step 2: Roofline analysis
echo ""
echo "Step 2: Roofline Analysis"
echo "-----------------------------------------"
ncu --set roofline \
    --kernel-name $KERNEL \
    --export $OUTPUT_DIR/roofline_$TIMESTAMP \
    --force-overwrite \
    $PROGRAM

# Step 3: Detailed analysis
echo ""
echo "Step 3: Detailed Analysis"
echo "-----------------------------------------"
ncu --set detailed \
    --kernel-name $KERNEL \
    --export $OUTPUT_DIR/detailed_$TIMESTAMP \
    --force-overwrite \
    $PROGRAM

# Step 4: Memory analysis
echo ""
echo "Step 4: Memory Workload Analysis"
echo "-----------------------------------------"
ncu --set full \
    --section MemoryWorkloadAnalysis \
    --kernel-name $KERNEL \
    --export $OUTPUT_DIR/memory_$TIMESTAMP \
    --force-overwrite \
    $PROGRAM

# Step 5: Compute analysis
echo ""
echo "Step 5: Compute Workload Analysis"
echo "-----------------------------------------"
ncu --set full \
    --section ComputeWorkloadAnalysis \
    --kernel-name $KERNEL \
    --export $OUTPUT_DIR/compute_$TIMESTAMP \
    --force-overwrite \
    $PROGRAM

# Step 6: Extract key metrics
echo ""
echo "Step 6: Extracting Key Metrics"
echo "-----------------------------------------"
ncu --import $OUTPUT_DIR/detailed_$TIMESTAMP.ncu-rep \
    --csv > $OUTPUT_DIR/metrics_$TIMESTAMP.csv

# Step 7: Generate summary report
echo ""
echo "Step 7: Generating Summary Report"
echo "-----------------------------------------"
python3 << EOF
import csv

print("\n" + "="*80)
print("PROFILING SUMMARY REPORT")
print("="*80)

with open('$OUTPUT_DIR/metrics_$TIMESTAMP.csv', 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        # Extract key metrics
        sm_throughput = row.get('sm__throughput.avg.pct_of_peak_sustained_elapsed', 'N/A')
        dram_throughput = row.get('dram__throughput.avg.pct_of_peak_sustained_elapsed', 'N/A')
        l1_hit_rate = row.get('l1tex__t_sector_hit_rate.pct', 'N/A')
        l2_hit_rate = row.get('lts__t_sector_hit_rate.pct', 'N/A')
        occupancy = row.get('sm__warps_active.avg.pct_of_peak_sustained_elapsed', 'N/A')

        print(f"\nKey Performance Metrics:")
        print(f"  SM Throughput:        {sm_throughput}%")
        print(f"  DRAM Throughput:      {dram_throughput}%")
        print(f"  L1 Cache Hit Rate:    {l1_hit_rate}%")
        print(f"  L2 Cache Hit Rate:    {l2_hit_rate}%")
        print(f"  Occupancy:            {occupancy}%")

        # Bottleneck analysis
        print(f"\nBottleneck Analysis:")
        if float(dram_throughput) > 70:
            print("  ⚠ Memory bottleneck detected (DRAM > 70%)")
            print("  → Recommendation: Use Shared Memory, improve coalescing")
        elif float(sm_throughput) > 70:
            print("  ⚠ Compute bottleneck detected (SM > 70%)")
            print("  → Recommendation: Use Tensor Core, improve ILP")
        else:
            print("  ✓ No clear bottleneck")
            print("  → Recommendation: Improve occupancy or reduce overhead")

print("\n" + "="*80)
print("Reports saved to: $OUTPUT_DIR")
print("="*80)
EOF

echo ""
echo "========================================="
echo "Profiling Complete!"
echo "========================================="
echo ""
echo "Generated files:"
echo "  - sol_$TIMESTAMP.ncu-rep (Speed of Light)"
echo "  - roofline_$TIMESTAMP.ncu-rep (Roofline)"
echo "  - detailed_$TIMESTAMP.ncu-rep (Detailed)"
echo "  - memory_$TIMESTAMP.ncu-rep (Memory Analysis)"
echo "  - compute_$TIMESTAMP.ncu-rep (Compute Analysis)"
echo "  - metrics_$TIMESTAMP.csv (CSV Export)"
echo ""
echo "To view in GUI:"
echo "  ncu-ui $OUTPUT_DIR/detailed_$TIMESTAMP.ncu-rep"
echo ""
echo "========================================="
```

这个脚本展示了一个完整的 Profiling 工作流：
1. 快速评估（Speed of Light）
2. Roofline 分析
3. 详细分析
4. 内存分析
5. 计算分析
6. 提取关键指标
7. 生成摘要报告

通过这样系统化的流程，我们可以全面了解 Kernel 的性能特征，找出瓶颈，并制定优化策略。

### 实战示例：分析矩阵乘法 Kernel

让我们通过一个完整的示例，展示如何使用 NCU 分析一个矩阵乘法 Kernel：

```bash
#!/bin/bash
# File: profile_matmul.sh
# 分析矩阵乘法 Kernel 的性能

PROGRAM="./matmul_benchmark"
KERNEL_NAME="matmul_kernel"

echo "========================================="
echo "Profiling Matrix Multiplication Kernel"
echo "========================================="

# Step 1: 快速评估性能上限
echo ""
echo "Step 1: Speed of Light Analysis"
echo "---------------------------------"
ncu --set speed_of_light \
    --kernel-name $KERNEL_NAME \
    --export matmul_sol \
    $PROGRAM

# Step 2: Roofline 分析
echo ""
echo "Step 2: Roofline Analysis"
echo "---------------------------------"
ncu --set roofline \
    --kernel-name $KERNEL_NAME \
    --export matmul_roofline \
    $PROGRAM

# Step 3: 详细分析
echo ""
echo "Step 3: Detailed Analysis"
echo "---------------------------------"
ncu --set detailed \
    --kernel-name $KERNEL_NAME \
    --export matmul_detailed \
    $PROGRAM

# Step 4: 内存访问分析
echo ""
echo "Step 4: Memory Workload Analysis"
echo "---------------------------------"
ncu --set full \
    --section MemoryWorkloadAnalysis \
    --kernel-name $KERNEL_NAME \
    --export matmul_memory \
    $PROGRAM

# Step 5: 生成 CSV 报告
echo ""
echo "Step 5: Generating CSV Reports"
echo "---------------------------------"
ncu --import matmul_detailed.ncu-rep --csv > matmul_metrics.csv

echo ""
echo "========================================="
echo "Profiling Complete!"
echo "========================================="
echo "Reports generated:"
echo "  - matmul_sol.ncu-rep (Speed of Light)"
echo "  - matmul_roofline.ncu-rep (Roofline)"
echo "  - matmul_detailed.ncu-rep (Detailed)"
echo "  - matmul_memory.ncu-rep (Memory)"
echo "  - matmul_metrics.csv (CSV)"
echo ""
echo "Open in GUI: ncu-ui matmul_detailed.ncu-rep"
echo "========================================="
```

这个脚本展示了一个完整的 Profiling 流程：
1. 先用 Speed of Light 快速评估性能上限
2. 用 Roofline 分析判断是计算瓶颈还是内存瓶颈
3. 用 Detailed 分析收集详细的性能数据
4. 用 Memory Workload Analysis 深入分析内存访问
5. 导出 CSV 报告方便后续处理

### 解读 NCU 报告：从数据到洞察

NCU 报告中包含大量的性能指标，初学者常常被这些数据淹没，不知道从何看起。让我教你一套系统化的报告解读方法，帮助你快速找到关键信息，做出正确的优化决策。

**报告解读的三步法**

**第一步：看大局（Top-Level Metrics）**

首先看最重要的几个指标，快速判断瓶颈类型：

1. SM Throughput（计算吞吐量）
2. DRAM Throughput（内存带宽）
3. Occupancy（占用率）

这三个指标可以告诉你 80% 的信息。

**第二步：看细节（Detailed Metrics）**

根据第一步的判断，深入分析相关的细节指标：

- 如果是内存瓶颈 → 看内存访问模式、Cache 命中率
- 如果是计算瓶颈 → 看 IPC、指令混合、Tensor Core 利用率
- 如果是 Occupancy 问题 → 看资源限制、Warp Stall 原因

**第三步：找原因（Root Cause Analysis）**

找出导致问题的根本原因，制定优化策略。

现在让我详细解释每个关键指标：

**1. SM Throughput（SM 吞吐量）**

```
Metric: sm__throughput.avg.pct_of_peak_sustained_elapsed
Value: 45.2%
```

**含义**：SM 的计算吞吐量达到了理论峰值的 45.2%。

**如何解读**：

| 值范围    | 解读                           | 可能原因                                    | 优化方向                          |
|----------|--------------------------------|---------------------------------------------|-----------------------------------|
| > 80%    | 计算吞吐量很高，接近峰值       | 计算密集型 Kernel，优化得很好              | 继续优化，或考虑使用 Tensor Core  |
| 60-80%   | 计算吞吐量良好                 | 有一定的优化空间                            | 提高 ILP，减少分支                |
| 40-60%   | 计算吞吐量中等                 | 可能存在内存瓶颈或 Warp Stall              | 检查内存和 Warp Stall 原因        |
| 20-40%   | 计算吞吐量较低                 | 明显的内存瓶颈或大量 Warp Stall            | 优化内存访问，提高 Occupancy      |
| < 20%    | 计算吞吐量很低                 | 严重的内存瓶颈或 Occupancy 问题            | 重点优化内存，检查 Occupancy      |

**实际案例**：

```
案例 1：SM Throughput = 18.2%
分析：计算单元大量空闲，说明不是计算瓶颈
行动：检查 DRAM Throughput 和 Warp Stall 原因

案例 2：SM Throughput = 85.3%
分析：计算单元接近饱和，说明是计算瓶颈
行动：考虑使用 Tensor Core 或提高 ILP
```

**2. DRAM Throughput（DRAM 带宽利用率）**

```
Metric: dram__throughput.avg.pct_of_peak_sustained_elapsed
Value: 78.5%
```

**含义**：DRAM 带宽利用率达到了理论峰值的 78.5%。

**如何解读**：

| 值范围    | 解读                           | 可能原因                                    | 优化方向                          |
|----------|--------------------------------|---------------------------------------------|-----------------------------------|
| > 80%    | 内存带宽接近饱和               | 内存密集型 Kernel，内存是瓶颈              | 使用 Shared Memory，减少访问      |
| 60-80%   | 内存带宽利用率较高             | 内存访问较多，可能是瓶颈                    | 改善 Coalescing，提高 Cache 命中  |
| 40-60%   | 内存带宽利用率中等             | 内存访问和计算比较平衡                      | 根据 SM Throughput 判断瓶颈       |
| 20-40%   | 内存带宽利用率较低             | 计算密集型，或内存访问效率低                | 如果 SM 也低，检查 Occupancy      |
| < 20%    | 内存带宽利用率很低             | 计算密集型，或严重的 Occupancy 问题        | 检查 Occupancy 和 Warp Stall      |

**实际案例**：

```
案例 1：DRAM Throughput = 85.3%, SM Throughput = 18.2%
分析：内存带宽饱和，计算单元空闲 → 内存瓶颈
行动：使用 Shared Memory Tiling，减少 Global Memory 访问

案例 2：DRAM Throughput = 15.2%, SM Throughput = 82.3%
分析：计算单元饱和，内存带宽空闲 → 计算瓶颈
行动：使用 Tensor Core，提高计算吞吐量

案例 3：DRAM Throughput = 25.3%, SM Throughput = 22.1%
分析：两者都很低 → Occupancy 问题或大量 Warp Stall
行动：检查 Occupancy 和 Warp Stall 原因
```

**3. Occupancy（占用率）**

```
Metric: sm__warps_active.avg.pct_of_peak_sustained_elapsed
Value: 62.3%
```

**含义**：平均有 62.3% 的 Warp Slots 被活跃的 Warp 占用。

**如何解读**：

| 值范围    | 解读                           | 可能原因                                    | 优化方向                          |
|----------|--------------------------------|---------------------------------------------|-----------------------------------|
| > 75%    | Occupancy 很高                 | 资源利用充分                                | 很好，继续保持                    |
| 60-75%   | Occupancy 良好                 | 有一定的优化空间                            | 检查是否可以提高                  |
| 40-60%   | Occupancy 中等                 | 可能受资源限制                              | 检查寄存器和 Shared Memory 使用   |
| 20-40%   | Occupancy 较低                 | 明显的资源限制                              | 减少寄存器或 Shared Memory 使用   |
| < 20%    | Occupancy 很低                 | 严重的资源限制或 Block 大小不合适           | 重新设计 Kernel 配置              |

**重要提示**：高 Occupancy 不一定意味着高性能！如果 Kernel 是计算密集型的，即使 Occupancy 只有 50%，性能也可能很好。Occupancy 的作用是隐藏延迟，如果没有延迟需要隐藏（例如纯计算），高 Occupancy 就不重要。

**实际案例**：

```
案例 1：Occupancy = 25%, SM Throughput = 15%, DRAM Throughput = 20%
分析：Occupancy 低导致无法隐藏延迟，SM 和 DRAM 都空闲
行动：提高 Occupancy（减少寄存器使用，增加 Block 大小）

案例 2：Occupancy = 50%, SM Throughput = 85%, DRAM Throughput = 15%
分析：虽然 Occupancy 中等，但 SM 吞吐量很高 → 计算密集型
行动：Occupancy 已经足够，不需要提高

案例 3：Occupancy = 90%, SM Throughput = 20%, DRAM Throughput = 85%
分析：Occupancy 很高，但内存是瓶颈
行动：优化内存访问，Occupancy 不是问题
```

**4. Warp Stall Reasons（Warp 停顿原因）**

这是最有价值的诊断信息之一，它告诉你 Warp 为什么会停顿。

```
Warp Stall Reasons:
  Memory Dependency:      45.2%
  Execution Dependency:   23.1%
  Synchronization:        15.3%
  Not Selected:           10.2%
  Other:                   6.2%
```

**各种 Stall 原因的含义和优化方向**：

**Memory Dependency（内存依赖）**

**含义**：Warp 在等待内存访问完成。

**如果占比 > 40%**：
- 说明内存延迟是主要问题
- 优化方向：
  1. 使用 Shared Memory 减少 Global Memory 访问
  2. 改善内存访问的 Coalescing
  3. 提高 Cache 命中率
  4. 使用异步拷贝（Async Copy、TMA）
  5. 提高 Occupancy 以隐藏内存延迟

**实际案例**：
```
Memory Dependency = 78.5%
分析：大部分时间在等待内存
行动：
1. 检查 L1/L2 Cache 命中率（如果很低，说明数据重用不足）
2. 检查 Coalescing 效率（如果很低，说明访问模式不理想）
3. 实施 Shared Memory Tiling
```

**Execution Dependency（执行依赖）**

**含义**：Warp 在等待指令执行完成（数据依赖）。

**如果占比 > 30%**：
- 说明指令级并行（ILP）不足
- 优化方向：
  1. 增加独立的计算（提高 ILP）
  2. 循环展开
  3. 使用多个累加器
  4. 减少数据依赖链

**实际案例**：
```
Execution Dependency = 45.2%
分析：指令之间存在大量依赖
行动：
1. 循环展开，增加独立计算
2. 使用多个累加器并行计算
3. 重新排列指令，减少依赖
```

**Synchronization（同步）**

**含义**：Warp 在等待同步操作（`__syncthreads()`、Barrier 等）。

**如果占比 > 20%**：
- 说明同步开销过大
- 优化方向：
  1. 减少同步次数
  2. 使用异步 Barrier（Hopper）
  3. 使用 Warp-Level Primitives 代替 Block-Level 同步
  4. 重新设计算法，减少依赖

**实际案例**：
```
Synchronization = 35.2%
分析：同步开销很大
行动：
1. 检查是否有不必要的 __syncthreads()
2. 考虑使用 Warp Shuffle 代替 Shared Memory + Sync
3. 使用 Double Buffering 减少同步次数
```

**Not Selected（未被调度）**

**含义**：Warp 准备好了，但没有被调度器选中执行。

**如果占比 > 20%**：
- 说明 Warp 调度效率低
- 可能原因：
  1. Occupancy 太低，没有足够的 Warp 可调度
  2. 资源竞争（例如 Shared Memory Bank Conflict）
  3. 指令发射瓶颈

**实际案例**：
```
Not Selected = 30.2%, Occupancy = 35%
分析：Occupancy 低导致调度效率低
行动：提高 Occupancy
```

**5. Cache 命中率**

```
L1 Cache Hit Rate: 12.5%
L2 Cache Hit Rate: 34.6%
```

**如何解读**：

**L1 Cache Hit Rate**：

| 值范围    | 解读                           | 优化方向                          |
|----------|--------------------------------|-----------------------------------|
| > 80%    | 数据重用很好                   | 很好，继续保持                    |
| 60-80%   | 数据重用良好                   | 有一定优化空间                    |
| 40-60%   | 数据重用中等                   | 考虑使用 Shared Memory            |
| 20-40%   | 数据重用较少                   | 需要使用 Shared Memory            |
| < 20%    | 几乎没有数据重用               | 必须使用 Shared Memory            |

**L2 Cache Hit Rate**：

| 值范围    | 解读                           | 优化方向                          |
|----------|--------------------------------|-----------------------------------|
| > 70%    | 跨 Block 数据重用很好          | 很好，继续保持                    |
| 50-70%   | 跨 Block 数据重用良好          | 有一定优化空间                    |
| 30-50%   | 跨 Block 数据重用中等          | 考虑调整 Block 大小或访问模式     |
| < 30%    | 跨 Block 数据重用很少          | 可能需要重新设计算法              |

**实际案例**：
```
L1 Hit Rate = 12.5%, L2 Hit Rate = 34.6%
分析：数据重用很少，大量访问 Global Memory
行动：使用 Shared Memory Tiling，提高数据重用
```

**6. Coalescing 效率**

```
Global Load Coalescing Efficiency: 45.2%
Global Store Coalescing Efficiency: 92.3%
```

**含义**：实际传输的数据占请求数据的百分比。

**如何解读**：

| 值范围    | 解读                           | 优化方向                          |
|----------|--------------------------------|-----------------------------------|
| > 90%    | 访问模式很好                   | 很好，继续保持                    |
| 75-90%   | 访问模式良好                   | 有一定优化空间                    |
| 50-75%   | 访问模式中等                   | 需要改善访问模式                  |
| 25-50%   | 访问模式较差                   | 必须改善访问模式                  |
| < 25%    | 访问模式很差                   | 严重的性能问题，必须修复          |

**实际案例**：
```
Load Coalescing = 45.2%, Store Coalescing = 92.3%
分析：读取访问模式不理想，写入访问模式很好
行动：
1. 检查读取的访问模式（可能是访问列而不是行）
2. 考虑转置数据或使用 Shared Memory
```

**综合案例：完整的报告解读**

让我展示一个完整的报告解读过程：

```
Kernel: matmul_naive

Top-Level Metrics:
  SM Throughput:        18.2%
  DRAM Throughput:      85.3%
  Occupancy:            62.3%

Warp Stall Reasons:
  Memory Dependency:    78.5%
  Execution Dependency: 12.3%
  Synchronization:       5.2%
  Not Selected:          4.0%

Cache Hit Rates:
  L1 Hit Rate:          12.5%
  L2 Hit Rate:          34.6%

Memory Access:
  Load Coalescing:      45.2%
  Store Coalescing:     92.3%

分析过程：

第一步：看大局
- SM Throughput 18.2% → 计算单元大量空闲
- DRAM Throughput 85.3% → 内存带宽接近饱和
- Occupancy 62.3% → 中等，不是主要问题
→ 结论：内存瓶颈

第二步：看细节
- Memory Dependency 78.5% → 大部分时间在等待内存
- L1 Hit Rate 12.5% → 数据重用很少
- L2 Hit Rate 34.6% → 跨 Block 数据重用也少
- Load Coalescing 45.2% → 读取访问模式不理想
→ 结论：内存访问效率低，数据重用不足

第三步：找原因
- 为什么 L1 命中率低？→ 没有使用 Shared Memory
- 为什么 Coalescing 低？→ 可能在访问矩阵的列
- 为什么数据重用少？→ 每个数据只被读取一次

优化策略：
1. 使用 Shared Memory Tiling
   - 将频繁访问的数据缓存到 Shared Memory
   - 提高数据重用，减少 Global Memory 访问
   - 预期效果：L1 命中率提升到 80%+，DRAM 吞吐量降低到 30%

2. 改善内存访问模式
   - 确保访问是合并的
   - 预期效果：Coalescing 效率提升到 90%+

3. 验证优化效果
   - 重新 Profile，检查指标是否改善
   - 预期：SM Throughput 提升到 50%+，DRAM Throughput 降低到 30%
```

通过这样系统化的报告解读，我们可以快速找到问题的根源，制定有针对性的优化策略。

## 2.2 Nsight Systems 深度使用

### Nsight Systems 简介

Nsight Systems（简称 NSys）是 NVIDIA 提供的系统级性能分析工具。如果说 Nsight Compute 是显微镜，让你看清 Kernel 内部的每个细节，那么 Nsight Systems 就是望远镜，让你看清整个系统的全貌。

让我先用一个真实的故事来说明 NSys 的价值。几年前，我遇到一个工程师，他的深度学习训练程序性能很差。他用 NCU 分析了所有的 Kernel，发现每个 Kernel 的性能都很好，SM 吞吐量都在 80% 以上。但整个程序的 GPU 利用率只有 30%。这是怎么回事？

我建议他用 NSys 做一个 Timeline 分析。结果发现：
- GPU 执行 Kernel 的时间：30%
- GPU 空闲等待 CPU 的时间：70%

原来，他的程序在每个 Kernel 之间都有大量的 CPU 计算和数据准备工作，导致 GPU 大部分时间都在等待。这个问题用 NCU 是看不出来的，因为 NCU 只看 Kernel 本身，看不到 Kernel 之间的空闲时间。

这就是 NSys 的价值：**它让你看到整个系统的执行流程，发现那些隐藏在 Kernel 之外的性能问题**。

**NSys 关注的核心问题**

与 NCU 专注于单个 Kernel 不同，NSys 关注整个系统的行为：

**1. CPU 和 GPU 的交互**
- Kernel 启动开销有多大？
- CPU 和 GPU 是否有效地并行工作？
- 是否有不必要的同步导致 GPU 空闲？

**2. Timeline 可视化**
- 程序的执行流程是什么样的？
- 哪些部分是串行的，哪些是并行的？
- 是否有并行化的机会？

**3. API 调用追踪**
- CUDA API 调用的频率和开销
- cuDNN、cuBLAS 等库的使用情况
- 是否有不必要的 API 调用？

**4. 数据传输分析**
- Host-Device 数据传输的时间和大小
- 是否可以与计算重叠？
- 是否可以减少数据传输？

**5. 多 GPU 和多进程**
- 多 GPU 之间的通信
- 负载是否均衡？
- 是否有同步瓶颈？

**NSys 能发现的典型问题**

让我列举一些 NSys 能发现的典型性能问题：

**问题 1：GPU 空闲等待 CPU**

```
Timeline:
CPU: ████████░░░░░░░░████████░░░░░░░░████████
GPU: ░░░░░░░░████████░░░░░░░░████████░░░░░░░░

分析：GPU 在等待 CPU 准备数据
解决：使用 CUDA Streams 实现 CPU-GPU 并行
```

**问题 2：Kernel 启动开销过大**

```
Timeline:
Kernel 1: ██ (2ms)
Gap:      ░░ (1ms)  <- 启动开销
Kernel 2: ██ (2ms)
Gap:      ░░ (1ms)  <- 启动开销
...

分析：启动开销占总时间的 33%
解决：Kernel Fusion，减少 Kernel 数量
```

**问题 3：数据传输瓶颈**

```
Timeline:
H2D Copy: ████████████ (12ms)
Kernel:   ████ (4ms)
D2H Copy: ████████████ (12ms)

分析：数据传输时间是计算时间的 6 倍
解决：使用 Pinned Memory，或减少数据传输
```

**问题 4：同步导致的空闲**

```
Timeline:
Stream 1: ████░░░░░░░░████
Stream 2: ░░░░████░░░░░░░░

分析：Stream 之间有不必要的同步
解决：使用 Events 代替 cudaDeviceSynchronize()
```

**NSys vs NCU：何时使用哪个工具？**

| 场景                           | 使用工具 | 原因                                      |
|--------------------------------|----------|-------------------------------------------|
| 整个程序性能很差               | NSys     | 先看系统级问题                            |
| GPU 利用率低                   | NSys     | 可能是 CPU-GPU 交互问题                   |
| 某个 Kernel 很慢               | NCU      | 深入分析 Kernel 内部                      |
| 多个 Kernel 之间有空闲         | NSys     | 分析 Kernel 启动和调度                    |
| 数据传输时间长                 | NSys     | 分析传输模式和重叠机会                    |
| Kernel 内部性能不理想          | NCU      | 分析内存访问、计算效率等                  |
| 多 GPU 程序性能问题            | NSys     | 分析 GPU 间通信和负载均衡                 |
| 需要优化单个 Kernel            | NCU      | 获取详细的性能指标                        |

**推荐的分析流程**

我的建议是：**先用 NSys 看大局，再用 NCU 看细节**。

```
第一步：NSys 宏观分析
  ↓
发现系统级问题（例如：GPU 空闲、数据传输瓶颈）
  ↓
优化系统级问题
  ↓
第二步：NSys 再次分析
  ↓
确认系统级问题已解决
  ↓
第三步：NCU 微观分析
  ↓
找出最慢的 Kernel
  ↓
深入分析 Kernel 内部
  ↓
优化 Kernel
  ↓
第四步：验证
  ↓
用 NSys 和 NCU 验证优化效果
```

这样的流程可以确保我们不会在错误的地方浪费时间。例如，如果 GPU 大部分时间都在空闲等待 CPU，那么优化 Kernel 内部是没有意义的，应该先解决 CPU-GPU 交互问题。

现在让我们深入学习 NSys 的使用方法。

### 命令行基本使用

NSys 的命令行使用比 NCU 简单一些，但要充分发挥它的威力，仍然需要理解各种选项的含义。

**入门级用法：快速分析**

```bash
# 最简单的用法：分析整个程序
# 这会生成一个 .nsys-rep 文件，包含所有的 Profiling 数据
nsys profile ./my_program

# 输出示例：
# Generating '/tmp/nsys-report-1234.nsys-rep'
# Processing events...
# Capturing symbol files...
# Saving temporary "/tmp/nsys-report-1234.nsys-rep" file to disk...
#
# Processing [==============================================================100%]
# Saved report file to "/tmp/nsys-report-1234.nsys-rep"

# 指定输出文件名
# 推荐使用有意义的名称，方便后续查找
nsys profile -o my_profile ./my_program
# 这会生成 my_profile.nsys-rep

# 指定输出路径
nsys profile -o /path/to/profiles/my_profile ./my_program
```

**进阶用法：选择性收集**

NSys 可以收集多种类型的数据，但不是所有数据都总是需要的。通过选择性收集，可以减少开销和文件大小。

```bash
# 只收集 CUDA 相关的信息（最常用）
# 包括：Kernel 执行、内存传输、CUDA API 调用
nsys profile --trace=cuda ./my_program

# 收集 CUDA 和 NVTX 信息
# NVTX 是用户自定义的标记，用于标识代码区域
nsys profile --trace=cuda,nvtx ./my_program

# 收集 CUDA、NVTX 和 cuDNN/cuBLAS 信息
# 如果使用了深度学习库，这个选项很有用
nsys profile --trace=cuda,nvtx,cudnn,cublas ./my_program

# 收集所有可用的信息（最全面，但开销最大）
nsys profile --trace=cuda,nvtx,cudnn,cublas,osrt,opengl ./my_program

# 设置采样频率（用于 CPU 采样）
# 采样频率越高，CPU 性能分析越详细，但开销也越大
nsys profile --sample=cpu --sampling-frequency=1000 ./my_program
# 1000 Hz 是一个合理的默认值

# 不进行 CPU 采样（减少开销）
nsys profile --sample=none ./my_program
```

**高级用法：控制 Profiling 行为**

```bash
# 设置 Profiling 的持续时间
# 对于长时间运行的程序，可以只 Profile 一部分
nsys profile --duration=30 ./my_program  # Profile 30 秒

# 延迟开始 Profiling
# 跳过初始化阶段，只 Profile 稳定状态
nsys profile --delay=5 ./my_program  # 5 秒后开始

# 组合使用：延迟 5 秒，然后 Profile 30 秒
nsys profile --delay=5 --duration=30 ./my_program

# 设置 CUDA 内存使用追踪
# 可以看到每次内存分配和释放
nsys profile --cuda-memory-usage=true ./my_program

# 生成统计报告
# 除了 Timeline，还会生成文本格式的统计报告
nsys profile --stats=true ./my_program

# 输出示例：
# CUDA Kernel Statistics:
#  Time(%)  Total Time (ns)  Instances  Avg (ns)   Med (ns)   Min (ns)  Max (ns)   StdDev (ns)           Name
#  -------  ---------------  ---------  ---------  ---------  --------  ---------  -----------  -------------------------
#     45.2   4,520,000,000        100  45,200,000  45,100,000  44,800,000  46,500,000    450,000  matmul_kernel
#     23.5   2,350,000,000        100  23,500,000  23,400,000  23,200,000  24,100,000    230,000  softmax_kernel
#     ...

# 设置输出格式
# 除了 .nsys-rep，还可以导出其他格式
nsys profile --export=sqlite ./my_program  # 导出为 SQLite 数据库
nsys profile --export=json ./my_program    # 导出为 JSON（实验性）

# 强制覆盖已存在的文件
nsys profile -o my_profile --force-overwrite=true ./my_program
```

**实用技巧：组合选项**

在实际工作中，我通常使用以下几种组合：

**组合 1：快速分析（最常用）**
```bash
nsys profile \
    --trace=cuda,nvtx \
    --stats=true \
    -o quick_profile \
    ./my_program
```
- 收集 CUDA 和 NVTX 信息
- 生成统计报告
- 快速了解程序的执行情况

**组合 2：深度分析**
```bash
nsys profile \
    --trace=cuda,nvtx,cudnn,cublas \
    --cuda-memory-usage=true \
    --sample=cpu \
    --sampling-frequency=1000 \
    --stats=true \
    -o deep_profile \
    ./my_program
```
- 收集所有相关信息
- 追踪内存使用
- 进行 CPU 采样
- 适合深度分析和调试

**组合 3：生产环境监控**
```bash
nsys profile \
    --trace=cuda \
    --sample=none \
    --duration=60 \
    --delay=10 \
    -o production_profile \
    ./my_program
```
- 只收集 CUDA 信息（减少开销）
- 不进行 CPU 采样（减少开销）
- 延迟 10 秒后开始（跳过初始化）
- Profile 60 秒（稳定状态）
- 适合生产环境的性能监控

**常见问题和解决方案**

**问题 1：Profiling 开销太大**

```bash
# 解决方案 1：减少收集的信息
nsys profile --trace=cuda --sample=none ./my_program

# 解决方案 2：只 Profile 一部分
nsys profile --duration=10 ./my_program

# 解决方案 3：降低采样频率
nsys profile --sample=cpu --sampling-frequency=100 ./my_program
```

**问题 2：生成的文件太大**

```bash
# 解决方案 1：只收集必要的信息
nsys profile --trace=cuda ./my_program

# 解决方案 2：限制 Profiling 时间
nsys profile --duration=30 ./my_program

# 解决方案 3：导出为 SQLite（通常更小）
nsys profile --export=sqlite ./my_program
```

**问题 3：找不到感兴趣的部分**

```bash
# 解决方案：使用 NVTX 标记代码区域（见下一节）
# 或者使用 --delay 跳过不感兴趣的部分
nsys profile --delay=10 --duration=30 ./my_program
```

**查看和分析报告**

```bash
# 在 GUI 中打开报告
nsys-ui my_profile.nsys-rep

# 在后台打开 GUI（不阻塞终端）
nsys-ui my_profile.nsys-rep &

# 生成统计报告（命令行）
nsys stats my_profile.nsys-rep

# 输出示例：
# ** CUDA Kernel Statistics **
#
#  Time(%)  Total Time (ns)  Instances  Avg (ns)   Med (ns)   Min (ns)  Max (ns)   StdDev (ns)           Name
#  -------  ---------------  ---------  ---------  ---------  --------  ---------  -----------  -------------------------
#     45.2   4,520,000,000        100  45,200,000  45,100,000  44,800,000  46,500,000    450,000  matmul_kernel
#     23.5   2,350,000,000        100  23,500,000  23,400,000  23,200,000  24,100,000    230,000  softmax_kernel
#     12.3   1,230,000,000        100  12,300,000  12,250,000  12,100,000  12,600,000    120,000  layernorm_kernel
#      8.7     870,000,000        100   8,700,000   8,680,000   8,600,000   8,900,000     87,000  gelu_kernel
#     ...
#
# ** CUDA Memory Operation Statistics (by time) **
#
#  Time(%)  Total Time (ns)  Count  Avg (ns)  Med (ns)  Min (ns)  Max (ns)  StdDev (ns)      Operation
#  -------  ---------------  -----  --------  --------  --------  --------  -----------  ------------------
#     65.2     652,000,000     10  65,200,000  65,100,000  64,800,000  66,500,000    450,000  [CUDA memcpy HtoD]
#     34.8     348,000,000     10  34,800,000  34,700,000  34,500,000  35,200,000    230,000  [CUDA memcpy DtoH]

# 导出特定的统计信息
nsys stats my_profile.nsys-rep --report cuda_api_sum
nsys stats my_profile.nsys-rep --report cuda_gpu_kern_sum
nsys stats my_profile.nsys-rep --report cuda_gpu_mem_time_sum

# 导出为 CSV 格式
nsys stats my_profile.nsys-rep --report cuda_gpu_kern_sum --format csv > kernels.csv
```

通过这些命令行选项，我们可以灵活地控制 NSys 的行为，收集我们需要的信息，并以合适的方式分析结果。

### 使用 NVTX 标记代码区域

NVTX（NVIDIA Tools Extension）是一个强大的工具，它允许我们在代码中标记特定的区域，这些标记会在 NSys 的 Timeline 中显示。这就像在代码中插入"书签"，让我们可以快速定位和分析特定的代码段。

**为什么需要 NVTX？**

想象你在分析一个复杂的深度学习训练程序，Timeline 中有数百个 Kernel。如果没有 NVTX 标记，你很难知道：
- 哪些 Kernel 属于前向传播？
- 哪些 Kernel 属于反向传播？
- 哪些 Kernel 属于优化器更新？
- 数据加载花了多少时间？

有了 NVTX 标记，Timeline 会变得清晰明了：

```
Timeline (without NVTX):
GPU: ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██
     (一堆 Kernel，不知道是什么)

Timeline (with NVTX):
GPU: ┌─ Forward ──┐ ┌─ Backward ─┐ ┌─ Optimizer ─┐
     ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██
     (清楚地知道每个阶段)
```

**NVTX 的基本使用**

NVTX 提供了两种主要的标记方式：

**方式 1：Push/Pop 标记（C 风格）**

```cpp
#include <nvtx3/nvToolsExt.h>

void my_application() {
    // 标记数据预处理阶段
    nvtxRangePush("Data Preprocessing");
    preprocess_data();
    nvtxRangePop();

    // 标记前向传播阶段
    nvtxRangePush("Forward Pass");
    forward_pass();
    nvtxRangePop();

    // 标记反向传播阶段
    nvtxRangePush("Backward Pass");
    backward_pass();
    nvtxRangePop();
}
```

**方式 2：RAII 风格标记（C++ 风格，推荐）**

```cpp
#include <nvtx3/nvToolsExt.h>

// 定义一个 RAII 包装类
class NVTXRange {
public:
    NVTXRange(const char* name) {
        nvtxRangePush(name);
    }
    ~NVTXRange() {
        nvtxRangePop();
    }
};

// 使用宏简化
#define NVTX_RANGE(name) NVTXRange nvtx_range(name)

void my_application() {
    {
        NVTX_RANGE("Data Preprocessing");
        preprocess_data();
    }  // 自动 Pop

    {
        NVTX_RANGE("Forward Pass");
        forward_pass();
    }  // 自动 Pop

    {
        NVTX_RANGE("Backward Pass");
        backward_pass();
    }  // 自动 Pop
}
```

RAII 风格的优点：
- 自动管理 Push/Pop，不会忘记 Pop
- 异常安全（即使抛出异常，也会自动 Pop）
- 代码更简洁

**添加颜色和详细信息**

NVTX 支持为标记添加颜色和详细信息，让 Timeline 更加直观：

```cpp
#include <nvtx3/nvToolsExt.h>

void my_application() {
    // 定义颜色
    const uint32_t colors[] = {
        0xFF0000FF,  // 红色
        0xFF00FF00,  // 绿色
        0xFFFF0000,  // 蓝色
        0xFFFFFF00,  // 黄色
        0xFFFF00FF,  // 紫色
    };

    // 使用颜色标记
    nvtxEventAttributes_t eventAttrib = {0};
    eventAttrib.version = NVTX_VERSION;
    eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    eventAttrib.colorType = NVTX_COLOR_ARGB;
    eventAttrib.color = colors[0];  // 红色
    eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII;
    eventAttrib.message.ascii = "Forward Pass";

    nvtxRangePushEx(&eventAttrib);
    forward_pass();
    nvtxRangePop();
}
```

**更简洁的方式（使用辅助函数）**：

```cpp
#include <nvtx3/nvToolsExt.h>

// 辅助函数：创建带颜色的 NVTX 标记
void nvtx_push_color(const char* name, uint32_t color) {
    nvtxEventAttributes_t eventAttrib = {0};
    eventAttrib.version = NVTX_VERSION;
    eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    eventAttrib.colorType = NVTX_COLOR_ARGB;
    eventAttrib.color = color;
    eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII;
    eventAttrib.message.ascii = name;
    nvtxRangePushEx(&eventAttrib);
}

// 定义颜色常量
#define NVTX_COLOR_RED    0xFFFF0000
#define NVTX_COLOR_GREEN  0xFF00FF00
#define NVTX_COLOR_BLUE   0xFF0000FF
#define NVTX_COLOR_YELLOW 0xFFFFFF00
#define NVTX_COLOR_PURPLE 0xFFFF00FF

void my_application() {
    nvtx_push_color("Forward Pass", NVTX_COLOR_GREEN);
    forward_pass();
    nvtxRangePop();

    nvtx_push_color("Backward Pass", NVTX_COLOR_RED);
    backward_pass();
    nvtxRangePop();

    nvtx_push_color("Optimizer", NVTX_COLOR_BLUE);
    optimizer_step();
    nvtxRangePop();
}
```

**实战案例：深度学习训练循环**

让我展示一个完整的深度学习训练循环的 NVTX 标记：

```cpp
#include <nvtx3/nvToolsExt.h>

// NVTX 辅助宏
#define NVTX_PUSH(name, color) \
    do { \
        nvtxEventAttributes_t eventAttrib = {0}; \
        eventAttrib.version = NVTX_VERSION; \
        eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE; \
        eventAttrib.colorType = NVTX_COLOR_ARGB; \
        eventAttrib.color = color; \
        eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII; \
        eventAttrib.message.ascii = name; \
        nvtxRangePushEx(&eventAttrib); \
    } while(0)

#define NVTX_POP() nvtxRangePop()

// 颜色定义
#define COLOR_DATA_LOADING  0xFF808080  // 灰色
#define COLOR_FORWARD       0xFF00FF00  // 绿色
#define COLOR_LOSS          0xFFFFFF00  // 黄色
#define COLOR_BACKWARD      0xFFFF0000  // 红色
#define COLOR_OPTIMIZER     0xFF0000FF  // 蓝色
#define COLOR_METRICS       0xFFFF00FF  // 紫色

void training_loop(int num_epochs, int num_batches) {
    NVTX_PUSH("Training Loop", 0xFFFFFFFF);

    for (int epoch = 0; epoch < num_epochs; epoch++) {
        char epoch_name[64];
        snprintf(epoch_name, sizeof(epoch_name), "Epoch %d", epoch);
        NVTX_PUSH(epoch_name, 0xFFCCCCCC);

        for (int batch = 0; batch < num_batches; batch++) {
            // 数据加载
            {
                NVTX_PUSH("Data Loading", COLOR_DATA_LOADING);
                load_batch(batch);
                NVTX_POP();
            }

            // 前向传播
            {
                NVTX_PUSH("Forward Pass", COLOR_FORWARD);

                {
                    NVTX_PUSH("Embedding", COLOR_FORWARD);
                    embedding_layer();
                    NVTX_POP();
                }

                {
                    NVTX_PUSH("Attention", COLOR_FORWARD);
                    attention_layer();
                    NVTX_POP();
                }

                {
                    NVTX_PUSH("FFN", COLOR_FORWARD);
                    ffn_layer();
                    NVTX_POP();
                }

                NVTX_POP();
            }

            // 损失计算
            {
                NVTX_PUSH("Loss Computation", COLOR_LOSS);
                compute_loss();
                NVTX_POP();
            }

            // 反向传播
            {
                NVTX_PUSH("Backward Pass", COLOR_BACKWARD);

                {
                    NVTX_PUSH("Loss Backward", COLOR_BACKWARD);
                    loss_backward();
                    NVTX_POP();
                }

                {
                    NVTX_PUSH("FFN Backward", COLOR_BACKWARD);
                    ffn_backward();
                    NVTX_POP();
                }

                {
                    NVTX_PUSH("Attention Backward", COLOR_BACKWARD);
                    attention_backward();
                    NVTX_POP();
                }

                {
                    NVTX_PUSH("Embedding Backward", COLOR_BACKWARD);
                    embedding_backward();
                    NVTX_POP();
                }

                NVTX_POP();
            }

            // 优化器更新
            {
                NVTX_PUSH("Optimizer Step", COLOR_OPTIMIZER);
                optimizer_step();
                NVTX_POP();
            }

            // 指标计算（每 10 个 batch）
            if (batch % 10 == 0) {
                NVTX_PUSH("Metrics Computation", COLOR_METRICS);
                compute_metrics();
                NVTX_POP();
            }
        }

        NVTX_POP();  // Epoch
    }

    NVTX_POP();  // Training Loop
}
```

**在 Timeline 中的效果**：

```
Timeline:
┌─ Training Loop ────────────────────────────────────────────────────────┐
│ ┌─ Epoch 0 ──────────────────────────────────────────────────────────┐│
│ │ ┌─ Data Loading ─┐ ┌─ Forward ──┐ ┌─ Loss ─┐ ┌─ Backward ─┐ ┌─ Opt ─┐││
│ │ │                 │ │ ┌─ Emb ─┐  │ │        │ │            │ │       │││
│ │ │                 │ │ ├─ Att ─┤  │ │        │ │            │ │       │││
│ │ │                 │ │ └─ FFN ─┘  │ │        │ │            │ │       │││
│ │ └─────────────────┘ └───────────┘ └────────┘ └────────────┘ └───────┘││
│ └────────────────────────────────────────────────────────────────────────┘│
└────────────────────────────────────────────────────────────────────────────┘
```

**NVTX 的高级用法**

**1. 动态标记名称**

```cpp
// 使用动态生成的标记名称
for (int layer = 0; layer < num_layers; layer++) {
    char layer_name[64];
    snprintf(layer_name, sizeof(layer_name), "Layer %d", layer);
    NVTX_PUSH(layer_name, COLOR_FORWARD);
    process_layer(layer);
    NVTX_POP();
}
```

**2. 嵌套标记**

```cpp
// NVTX 支持任意深度的嵌套
NVTX_PUSH("Level 1", 0xFFFFFFFF);
{
    NVTX_PUSH("Level 2", 0xFFCCCCCC);
    {
        NVTX_PUSH("Level 3", 0xFF999999);
        {
            NVTX_PUSH("Level 4", 0xFF666666);
            do_work();
            NVTX_POP();
        }
        NVTX_POP();
    }
    NVTX_POP();
}
NVTX_POP();
```

**3. 标记单个事件（不是范围）**

```cpp
// 标记一个瞬时事件（例如：检查点保存）
nvtxMark("Checkpoint Saved");

// 带颜色的瞬时事件
nvtxEventAttributes_t eventAttrib = {0};
eventAttrib.version = NVTX_VERSION;
eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
eventAttrib.colorType = NVTX_COLOR_ARGB;
eventAttrib.color = 0xFFFF0000;
eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII;
eventAttrib.message.ascii = "Checkpoint Saved";
nvtxMarkEx(&eventAttrib);
```

**编译和链接**

使用 NVTX 需要链接 NVTX 库：

```bash
# 编译时添加 NVTX 头文件路径
nvcc -I/usr/local/cuda/include my_program.cu -o my_program -lnvToolsExt

# 或者使用 CMake
# CMakeLists.txt:
find_package(CUDAToolkit REQUIRED)
target_link_libraries(my_program CUDA::nvToolsExt)
```

**Profiling 时启用 NVTX**

```bash
# 使用 NSys 时，需要启用 NVTX 追踪
nsys profile --trace=cuda,nvtx -o my_profile ./my_program

# 在 Timeline 中，NVTX 标记会显示为彩色的区域
# 可以点击查看详细信息
```

**最佳实践**

1. **使用有意义的名称**：标记名称应该清楚地描述代码的功能
2. **使用颜色区分**：不同类型的操作使用不同的颜色
3. **适度使用**：不要标记太细粒度的操作（例如单个函数调用）
4. **保持层次**：使用嵌套标记反映代码的层次结构
5. **条件编译**：在 Release 版本中可以禁用 NVTX（减少开销）

```cpp
// 条件编译示例
#ifdef ENABLE_NVTX
    #define NVTX_PUSH(name, color) nvtx_push_color(name, color)
    #define NVTX_POP() nvtxRangePop()
#else
    #define NVTX_PUSH(name, color) do {} while(0)
    #define NVTX_POP() do {} while(0)
#endif
```

通过合理使用 NVTX，我们可以让 NSys 的 Timeline 变得清晰易懂，快速定位性能问题。


### 解读 NSys Timeline

NSys 的 Timeline 视图是最直观的性能分析工具。在 Timeline 中，我们可以看到：

**1. GPU 利用率**

Timeline 顶部显示 GPU 的利用率曲线。如果看到大量的空白区域，说明：
- CPU 和 GPU 之间存在同步开销
- Kernel 启动开销过大
- 数据传输和计算没有重叠

**2. Kernel 执行**

每个 Kernel 在 Timeline 中显示为一个矩形块。通过观察 Kernel 的执行模式，可以发现：
- Kernel 之间是否有 Gap（说明存在同步或启动开销）
- Kernel 的执行时间是否一致（说明负载是否均衡）
- 是否有多个 Kernel 并发执行（说明是否利用了 Concurrent Kernel Execution）

**3. 内存传输**

内存传输（HtoD、DtoH）在 Timeline 中单独显示。理想情况下，内存传输应该与 Kernel 执行重叠。如果看到：
- 内存传输和 Kernel 执行串行 → 需要使用 CUDA Streams 实现重叠
- 内存传输时间过长 → 可能需要减少数据传输量或使用 Pinned Memory

**4. NVTX 标记**

NVTX 标记在 Timeline 中显示为彩色的区域，帮助我们理解程序的逻辑结构。

## 2.3 自定义 Profiling 工具

虽然 NCU 和 NSys 非常强大，但有时候我们需要更灵活的 Profiling 工具。让我们构建一个自定义的 Profiling 库。

### 设计目标

我们的自定义 Profiling 库应该具备以下功能：
1. **精确计时**：使用 CUDA Events 进行精确计时
2. **层次化标记**：支持嵌套的代码区域标记
3. **统计分析**：自动计算平均值、标准差等统计量
4. **报告生成**：生成易读的性能报告
5. **低开销**：Profiling 本身的开销要尽可能小

### 实现代码

```cpp
// File: gpu_profiler.h
// Custom GPU Profiling Library

#pragma once

#include <cuda_runtime.h>
#include <string>
#include <vector>
#include <map>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>

class GPUProfiler {
private:
    struct TimingRecord {
        std::string name;
        float time_ms;
        int depth;  // 嵌套深度
    };

    struct TimingStats {
        std::vector<float> times;
        float min_time;
        float max_time;
        float mean_time;
        float stddev;
        int count;
        int depth;
    };

    std::vector<TimingRecord> records_;
    std::map<std::string, TimingStats> stats_;
    std::vector<std::string> region_stack_;  // 用于跟踪嵌套
    bool enabled_;

public:
    GPUProfiler() : enabled_(true) {}

    void enable() { enabled_ = true; }
    void disable() { enabled_ = false; }

    // 开始一个计时区域
    class ScopedTimer {
    private:
        GPUProfiler* profiler_;
        std::string name_;
        cudaEvent_t start_, stop_;
        bool valid_;

    public:
        ScopedTimer(GPUProfiler* profiler, const std::string& name)
            : profiler_(profiler), name_(name), valid_(false) {
            if (!profiler_->enabled_) return;

            cudaEventCreate(&start_);
            cudaEventCreate(&stop_);
            cudaEventRecord(start_);
            profiler_->region_stack_.push_back(name);
            valid_ = true;
        }

        ~ScopedTimer() {
            if (!valid_) return;

            cudaEventRecord(stop_);
            cudaEventSynchronize(stop_);

            float milliseconds = 0;
            cudaEventElapsedTime(&milliseconds, start_, stop_);

            int depth = profiler_->region_stack_.size() - 1;
            profiler_->records_.push_back({name_, milliseconds, depth});
            profiler_->region_stack_.pop_back();

            cudaEventDestroy(start_);
            cudaEventDestroy(stop_);
        }
    };

    // 计算统计量
    void compute_statistics() {
        stats_.clear();

        for (const auto& record : records_) {
            auto& stat = stats_[record.name];
            stat.times.push_back(record.time_ms);
            stat.depth = record.depth;
        }

        for (auto& pair : stats_) {
            auto& stat = pair.second;
            stat.count = stat.times.size();

            if (stat.count == 0) continue;

            // 计算 min, max, mean
            stat.min_time = *std::min_element(stat.times.begin(), stat.times.end());
            stat.max_time = *std::max_element(stat.times.begin(), stat.times.end());

            float sum = 0.0f;
            for (float t : stat.times) {
                sum += t;
            }
            stat.mean_time = sum / stat.count;

            // 计算标准差
            float variance = 0.0f;
            for (float t : stat.times) {
                variance += (t - stat.mean_time) * (t - stat.mean_time);
            }
            variance /= stat.count;
            stat.stddev = std::sqrt(variance);
        }
    }

    // 生成报告
    void report(std::ostream& os = std::cout) {
        compute_statistics();

        os << "\n";
        os << "========================================\n";
        os << "GPU Profiling Report\n";
        os << "========================================\n";
        os << std::fixed << std::setprecision(3);

        // 按深度和名称排序
        std::vector<std::pair<std::string, TimingStats>> sorted_stats(
            stats_.begin(), stats_.end());
        std::sort(sorted_stats.begin(), sorted_stats.end(),
            [](const auto& a, const auto& b) {
                if (a.second.depth != b.second.depth) {
                    return a.second.depth < b.second.depth;
                }
                return a.first < b.first;
            });

        for (const auto& pair : sorted_stats) {
            const std::string& name = pair.first;
            const TimingStats& stat = pair.second;

            // 根据深度添加缩进
            std::string indent(stat.depth * 2, ' ');

            os << indent << name << ":\n";
            os << indent << "  Count:  " << stat.count << "\n";
            os << indent << "  Mean:   " << stat.mean_time << " ms\n";
            os << indent << "  Min:    " << stat.min_time << " ms\n";
            os << indent << "  Max:    " << stat.max_time << " ms\n";
            os << indent << "  Stddev: " << stat.stddev << " ms\n";
            os << indent << "  Total:  " << (stat.mean_time * stat.count) << " ms\n";
            os << "\n";
        }

        os << "========================================\n";
    }

    // 清空记录
    void reset() {
        records_.clear();
        stats_.clear();
        region_stack_.clear();
    }
};

// 全局 Profiler 实例
static GPUProfiler g_profiler;

// 便捷宏
#define GPU_PROFILE_SCOPE(name) \
    GPUProfiler::ScopedTimer _gpu_timer_##__LINE__(&g_profiler, name)

#define GPU_PROFILE_REPORT() g_profiler.report()
#define GPU_PROFILE_RESET() g_profiler.reset()
#define GPU_PROFILE_ENABLE() g_profiler.enable()
#define GPU_PROFILE_DISABLE() g_profiler.disable()
```

### 使用示例

```cpp
#include "gpu_profiler.h"

void my_application() {
    GPU_PROFILE_SCOPE("Total Application");

    {
        GPU_PROFILE_SCOPE("Data Preprocessing");
        preprocess_data();
    }

    {
        GPU_PROFILE_SCOPE("Training Loop");
        for (int epoch = 0; epoch < num_epochs; epoch++) {
            GPU_PROFILE_SCOPE("Epoch");

            {
                GPU_PROFILE_SCOPE("Forward Pass");
                forward_kernel<<<grid, block>>>();
            }

            {
                GPU_PROFILE_SCOPE("Backward Pass");
                backward_kernel<<<grid, block>>>();
            }

            {
                GPU_PROFILE_SCOPE("Optimizer Step");
                optimizer_kernel<<<grid, block>>>();
            }
        }
    }

    {
        GPU_PROFILE_SCOPE("Result Verification");
        verify_results();
    }

    // 生成报告
    GPU_PROFILE_REPORT();
}
```

输出示例：

```
========================================
GPU Profiling Report
========================================
Total Application:
  Count:  1
  Mean:   1234.567 ms
  Min:    1234.567 ms
  Max:    1234.567 ms
  Stddev: 0.000 ms
  Total:  1234.567 ms

  Data Preprocessing:
    Count:  1
    Mean:   45.123 ms
    Min:    45.123 ms
    Max:    45.123 ms
    Stddev: 0.000 ms
    Total:  45.123 ms

  Training Loop:
    Count:  1
    Mean:   1150.234 ms
    Min:    1150.234 ms
    Max:    1150.234 ms
    Stddev: 0.000 ms
    Total:  1150.234 ms

    Epoch:
      Count:  10
      Mean:   115.023 ms
      Min:    114.567 ms
      Max:    115.678 ms
      Stddev: 0.345 ms
      Total:  1150.234 ms

      Forward Pass:
        Count:  10
        Mean:   45.678 ms
        Min:    45.234 ms
        Max:    46.123 ms
        Stddev: 0.234 ms
        Total:  456.780 ms

      Backward Pass:
        Count:  10
        Mean:   56.789 ms
        Min:    56.345 ms
        Max:    57.234 ms
        Stddev: 0.289 ms
        Total:  567.890 ms

      Optimizer Step:
        Count:  10
        Mean:   12.556 ms
        Min:    12.234 ms
        Max:    12.890 ms
        Stddev: 0.178 ms
        Total:  125.560 ms

  Result Verification:
    Count:  1
    Mean:   39.210 ms
    Min:    39.210 ms
    Max:    39.210 ms
    Stddev: 0.000 ms
    Total:  39.210 ms

========================================
```

这个自定义 Profiler 的优点：
1. **易用**：使用 RAII 模式，自动管理计时
2. **层次化**：支持嵌套的代码区域，报告中自动缩进
3. **统计分析**：自动计算各种统计量
4. **低开销**：只在需要时启用，可以随时禁用

通过 NCU、NSys 和自定义 Profiler 的组合使用，我们可以全方位地分析 GPU 程序的性能，从宏观到微观，从系统级到 Kernel 级，从定性到定量。这为后续的性能优化提供了坚实的数据基础。

在接下来的章节中，我们将通过具体的优化案例，展示如何使用这些 Profiling 工具来指导优化工作。

    nvtxRangePush("Data Preprocessing");
    preprocess_data();
    nvtxRangePop();

    // 标记 Kernel 执行阶段
    nvtxRangePush("Kernel Execution");
    for (int i = 0; i < num_iterations; i++) {
        // 标记每次迭代
        nvtxRangePush("Iteration");

        nvtxRangePush("Forward Pass");
        forward_kernel<<<grid, block>>>();
        nvtxRangePop();

        nvtxRangePush("Backward Pass");
        backward_kernel<<<grid, block>>>();
        nvtxRangePop();

        nvtxRangePop();  // Iteration
    }
    nvtxRangePop();  // Kernel Execution

    // 标记结果验证阶段
    nvtxRangePush("Result Verification");
    verify_results();
    nvtxRangePop();
}
```

使用 NVTX 标记后，在 NSys 的 Timeline 中可以清楚地看到每个阶段的执行时间，非常方便分析。

### 实战示例：分析端到端性能

让我们看一个完整的 NSys Profiling 脚本：

```bash
#!/bin/bash
# File: profile_e2e.sh
# 端到端性能分析

PROGRAM="./bert_inference"

echo "========================================="
echo "End-to-End Performance Profiling"
echo "========================================="

# Step 1: 基本 Timeline 分析
echo ""
echo "Step 1: Basic Timeline Analysis"
echo "---------------------------------"
nsys profile \
    --trace=cuda,nvtx \
    --output=bert_timeline \
    --force-overwrite=true \
    $PROGRAM

# Step 2: 详细的 CUDA API 分析
echo ""
echo "Step 2: CUDA API Analysis"
echo "---------------------------------"
nsys profile \
    --trace=cuda,nvtx,cudnn,cublas \
    --cuda-memory-usage=true \
    --output=bert_cuda_api \
    --force-overwrite=true \
    $PROGRAM

# Step 3: CPU 采样分析
echo ""
echo "Step 3: CPU Sampling Analysis"
echo "---------------------------------"
nsys profile \
    --trace=cuda,nvtx \
    --sample=cpu \
    --sampling-frequency=1000 \
    --backtrace=dwarf \
    --output=bert_cpu_sample \
    --force-overwrite=true \
    $PROGRAM

# Step 4: 生成统计报告
echo ""
echo "Step 4: Generating Statistics"
echo "---------------------------------"
nsys stats bert_timeline.nsys-rep

echo ""
echo "========================================="
echo "Profiling Complete!"
echo "========================================="
echo "Reports generated:"
echo "  - bert_timeline.nsys-rep"
echo "  - bert_cuda_api.nsys-rep"
echo "  - bert_cpu_sample.nsys-rep"
echo ""
echo "Open in GUI: nsys-ui bert_timeline.nsys-rep"
echo "========================================="
```

## 2.4 本节总结

在本节中，我们深入学习了 GPU 性能分析的两大利器：Nsight Compute 和 Nsight Systems，以及如何构建自定义的 Profiling 工具。让我回顾一下核心要点：

**Nsight Compute（NCU）：Kernel 级别的显微镜**

NCU 是分析单个 Kernel 性能的最强大工具，它可以：

1. **收集详细的性能指标**
   - 计算吞吐量（SM Throughput）
   - 内存带宽（DRAM Throughput）
   - Cache 命中率（L1/L2 Hit Rate）
   - Warp Stall 原因（Memory/Execution/Synchronization Dependency）
   - Occupancy 和资源利用率

2. **使用 Metric Sets 进行分层分析**
   - speed_of_light：快速评估，判断瓶颈类型
   - roofline：Roofline 分析，确定性能上限
   - detailed：详细分析，找出具体问题
   - full：全面分析，深度优化

3. **系统化的报告解读方法**
   - 第一步：看大局（SM/DRAM Throughput、Occupancy）
   - 第二步：看细节（Warp Stall、Cache Hit Rate、Coalescing）
   - 第三步：找原因（根因分析，制定优化策略）

**关键教训**：
- 先用 speed_of_light 快速判断瓶颈
- 根据瓶颈类型选择优化方向（内存 vs 计算）
- 使用 Warp Stall 原因找出具体问题
- 不要被大量指标淹没，聚焦关键指标

**Nsight Systems（NSys）：系统级别的望远镜**

NSys 是分析整个系统性能的最佳工具，它可以：

1. **可视化执行流程**
   - Timeline 视图：直观看到程序的执行流程
   - CPU-GPU 交互：发现同步开销和空闲时间
   - Kernel 启动：分析启动开销和调度效率
   - 数据传输：分析传输时间和重叠机会

2. **使用 NVTX 标记代码区域**
   - 清晰地标识不同的代码阶段
   - 使用颜色区分不同类型的操作
   - 支持嵌套标记，反映代码层次
   - RAII 风格，自动管理 Push/Pop

3. **发现系统级性能问题**
   - GPU 空闲等待 CPU
   - Kernel 启动开销过大
   - 数据传输瓶颈
   - 同步导致的空闲
   - 多 GPU 负载不均衡

**关键教训**：
- 先用 NSys 看大局，再用 NCU 看细节
- 使用 NVTX 让 Timeline 清晰易懂
- 关注 GPU 利用率，发现空闲时间
- 分析 CPU-GPU 交互，优化并行性

**自定义 Profiling 工具：轻量级的监控**

自定义 Profiling 工具适用于特定场景：

1. **生产环境监控**
   - 低开销（< 1%）
   - 持续监控关键指标
   - 与现有监控系统集成

2. **性能回归测试**
   - 在 CI/CD 中自动运行
   - 对比不同版本的性能
   - 防止性能退化

3. **细粒度分析**
   - 分析特定代码段
   - 收集自定义指标
   - 与业务逻辑结合

**关键教训**：
- 使用 CUDA Events 进行精确计时
- 使用 RAII 风格自动管理资源
- 支持层次化的性能分析
- 提供统计分析（平均值、标准差等）

**工具选择指南**

| 场景                           | 推荐工具 | 原因                                      |
|--------------------------------|----------|-------------------------------------------|
| 整个程序性能差                 | NSys     | 先看系统级问题                            |
| GPU 利用率低                   | NSys     | 可能是 CPU-GPU 交互问题                   |
| 某个 Kernel 慢                 | NCU      | 深入分析 Kernel 内部                      |
| Kernel 之间有空闲              | NSys     | 分析启动和调度                            |
| 数据传输时间长                 | NSys     | 分析传输模式和重叠                        |
| Kernel 内部性能不理想          | NCU      | 分析内存访问、计算效率                    |
| 生产环境监控                   | 自定义   | 低开销，持续监控                          |
| 性能回归测试                   | 自定义   | 自动化，集成到 CI/CD                      |

**推荐的 Profiling 工作流**

基于本节的学习，我推荐以下工作流：

```
第一步：NSys 宏观分析
  ↓
  发现系统级问题（GPU 空闲、数据传输瓶颈等）
  ↓
  优化系统级问题（使用 Streams、减少同步、Kernel Fusion 等）
  ↓
第二步：NSys 再次分析
  ↓
  确认系统级问题已解决
  ↓
第三步：NCU 微观分析
  ↓
  找出最慢的 Kernel（使用 speed_of_light）
  ↓
  深入分析 Kernel 内部（使用 detailed 或 full）
  ↓
  优化 Kernel（内存访问、计算效率等）
  ↓
第四步：验证优化效果
  ↓
  用 NSys 和 NCU 验证优化效果
  ↓
第五步：持续监控
  ↓
  使用自定义 Profiling 工具在生产环境中监控
```

**实践建议**

1. **建立 Profiling 习惯**
   - 每次优化前先 Profile
   - 每次优化后验证效果
   - 不要凭直觉猜测瓶颈

2. **保存 Profiling 结果**
   - 使用有意义的文件名
   - 记录测试环境和配置
   - 方便后续对比和分析

3. **自动化 Profiling**
   - 编写 Profiling 脚本
   - 集成到 CI/CD 流程
   - 自动生成性能报告

4. **团队协作**
   - 分享 Profiling 结果
   - 讨论优化策略
   - 建立性能优化的知识库

**常见陷阱和避免方法**

1. **陷阱 1：只看单个指标**
   - 避免方法：综合分析多个指标
   - 例如：SM Throughput 低可能是内存瓶颈，不是计算问题

2. **陷阱 2：过度优化不重要的部分**
   - 避免方法：先用 NSys 找出热点
   - 遵循 80/20 原则，优先优化占时间最多的部分

3. **陷阱 3：忽视系统级问题**
   - 避免方法：先用 NSys 看大局
   - 例如：GPU 空闲时，优化 Kernel 内部是无效的

4. **陷阱 4：测量不准确**
   - 避免方法：使用 Warmup，多次测量，计算统计量
   - 确保测量环境一致

5. **陷阱 5：优化后不验证**
   - 避免方法：每次优化后都重新 Profile
   - 确保优化真的有效，没有引入新问题

**展望**

Profiling 是性能优化的基础，但它只是第一步。在接下来的章节中，我们将：
- 第 3-7 节：通过五个完整的优化案例，展示如何将 Profiling 数据转化为优化策略
- 第 8 节：总结常见的性能问题和解决方案
- 第 9 节：讨论性能优化的工程实践

通过本节的学习，你应该已经掌握了 GPU 性能分析的核心工具和方法。记住：**好的 Profiling 是成功优化的一半**。只有准确地诊断问题，才能有效地解决问题。

在下一节中，我们将通过一个完整的 Transformer Attention 优化案例，展示如何将 Profiling 数据转化为实际的优化策略，从 Naive 实现一步步优化到 Flash Attention，实现 5 倍的性能提升。

