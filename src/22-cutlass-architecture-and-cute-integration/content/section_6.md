# 6. 性能分析与调优实战：从测量到优化

## 6.1 使用 Nsight Compute 分析 CUTLASS Kernel：数据驱动的优化

### 性能分析的重要性：你无法优化你无法测量的东西

在 GPU 编程中，有一句名言：**"Premature optimization is the root of all evil"**（过早优化是万恶之源）。但这句话的另一面是：**"You can't optimize what you can't measure"**（你无法优化你无法测量的东西）。

性能分析（Profiling）是优化的第一步。没有性能分析，优化就是盲目的猜测。NVIDIA 提供了强大的性能分析工具 Nsight Compute，它可以：

1. **测量性能指标**：吞吐量、带宽、Occupancy 等
2. **识别瓶颈**：计算受限、带宽受限、延迟受限
3. **提供优化建议**：基于硬件特性的具体建议
4. **对比不同版本**：量化优化的效果

### Nsight Compute 的工作原理

Nsight Compute 通过以下方式分析 kernel：

1. **硬件计数器**：读取 GPU 的硬件性能计数器
2. **采样**：在 kernel 执行过程中采样
3. **重放**：多次执行 kernel 以收集不同的指标
4. **分析**：基于收集的数据进行分析和建议

**重要提示**：Nsight Compute 会多次执行 kernel（通常 5-10 次），所以 profiling 会比正常执行慢很多。

### Profiling 的三个层次

Nsight Compute 提供了三个层次的 profiling：

**1. Basic（基础）**：
- 快速概览
- 关键指标（吞吐量、带宽、Occupancy）
- 适合初步分析

**2. Full（完整）**：
- 详细的性能指标
- 所有硬件计数器
- 适合深入分析

**3. Custom（自定义）**：
- 选择特定的指标集
- 适合针对性分析

### Profiling 基础：从命令行开始

**基本 Profiling 命令**：

```bash
# 完整的性能分析
ncu --set full -o gemm_profile ./cutlass_gemm

# 只分析特定 kernel
ncu --kernel-name "cutlass::Kernel::gemm" --set full -o profile ./cutlass_gemm

# 分析特定指标
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
smsp__average_warps_issue_stalled_barrier.pct \
-o profile ./cutlass_gemm
```

### 关键性能指标

**表 22.9: Nsight Compute 关键指标**

| 指标类别 | 指标名称 | 含义 | 目标值 |
|---------|---------|------|--------|
| **计算吞吐量** |
| | `sm__throughput.avg.pct_of_peak_sustained_elapsed` | SM 吞吐量利用率 | >90% |
| | `sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active` | Tensor Core 利用率 | >90% |
| **内存带宽** |
| | `dram__throughput.avg.pct_of_peak_sustained_elapsed` | HBM 带宽利用率 | >80% |
| | `l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum.per_second` | L1 读取带宽 | - |
| **Occupancy** |
| | `sm__warps_active.avg.pct_of_peak_sustained_active` | Warp Occupancy | >50% |
| | `sm__maximum_warps_per_active_cycle_pct` | 理论最大 Occupancy | - |
| **Stall 原因** |
| | `smsp__average_warps_issue_stalled_barrier.pct` | Barrier 等待 | <10% |
| | `smsp__average_warps_issue_stalled_long_scoreboard.pct` | 长延迟操作等待 | <20% |
| | `smsp__average_warps_issue_stalled_short_scoreboard.pct` | 短延迟操作等待 | <15% |

### 代码示例 11：Profiling 脚本和分析流程

```bash
#!/bin/bash
# File: code/11_profile_cutlass.sh
# Comprehensive profiling script for CUTLASS GEMM

EXECUTABLE="./cutlass_gemm"
OUTPUT_DIR="./profiles"
KERNEL_NAME="cutlass::Kernel::gemm"

mkdir -p $OUTPUT_DIR

echo "=== CUTLASS GEMM Profiling ==="
echo "Executable: $EXECUTABLE"
echo "Output directory: $OUTPUT_DIR"
echo ""

# 1. Quick overview
echo "[1/5] Running quick overview..."
ncu --set basic \
    --kernel-name "$KERNEL_NAME" \
    -o "$OUTPUT_DIR/overview" \
    $EXECUTABLE

# 2. Detailed compute analysis
echo "[2/5] Analyzing compute throughput..."
ncu --set full \
    --section ComputeWorkloadAnalysis \
    --section InstructionStats \
    --kernel-name "$KERNEL_NAME" \
    -o "$OUTPUT_DIR/compute" \
    $EXECUTABLE

# 3. Memory analysis
echo "[3/5] Analyzing memory throughput..."
ncu --set full \
    --section MemoryWorkloadAnalysis \
    --section MemoryWorkloadAnalysis_Chart \
    --section MemoryWorkloadAnalysis_Tables \
    --kernel-name "$KERNEL_NAME" \
    -o "$OUTPUT_DIR/memory" \
    $EXECUTABLE

# 4. Occupancy analysis
echo "[4/5] Analyzing occupancy..."
ncu --set full \
    --section Occupancy \
    --section LaunchStats \
    --kernel-name "$KERNEL_NAME" \
    -o "$OUTPUT_DIR/occupancy" \
    $EXECUTABLE

# 5. Warp stall analysis
echo "[5/5] Analyzing warp stalls..."
ncu --set full \
    --section WarpStateStats \
    --section SchedulerStats \
    --kernel-name "$KERNEL_NAME" \
    -o "$OUTPUT_DIR/stalls" \
    $EXECUTABLE

echo ""
echo "=== Profiling Complete ==="
echo "Results saved to: $OUTPUT_DIR"
echo ""
echo "To view results:"
echo "  ncu-ui $OUTPUT_DIR/overview.ncu-rep"
```

### 分析结果解读

**示例输出**：

```
Kernel: cutlass::Kernel::gemm<...>
Grid: (32, 32, 1)
Block: (128, 1, 1)
Registers/Thread: 192
Shared Memory: 196608 bytes

Performance Metrics:
  Duration: 0.856 ms
  SM Throughput: 92.3% of peak
  Memory Throughput: 78.5% of peak
  Achieved Occupancy: 75.0%
  Theoretical Occupancy: 100.0%

Warp Stall Reasons:
  Barrier: 8.2%
  Long Scoreboard: 15.3%
  Short Scoreboard: 12.1%
  Not Selected: 5.4%
```

**解读**：
- **SM Throughput 92.3%**：计算单元利用率很高，接近最优
- **Memory Throughput 78.5%**：内存带宽利用率良好，但有提升空间
- **Achieved Occupancy 75%**：实际 Occupancy 低于理论值，可能是寄存器或 Shared Memory 限制
- **Barrier Stall 8.2%**：Barrier 等待时间较少，流水线效率高

---

## 6.2 常见性能问题与解决方案

### 问题 1：Bank Conflict

**症状**：
- Shared Memory 访问延迟高
- `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` 指标高

**原因**：
多个线程同时访问同一个 bank 的不同地址。

**解决方案**：

```cpp
// 问题代码：无 Swizzle
auto smem_layout = make_layout(
  make_shape(128, 64),
  make_stride(64, 1)  // Row-major，容易产生 bank conflict
);

// 优化代码：添加 Swizzle
auto smem_layout = composition(
  Swizzle<3, 3, 3>{},  // 8-way swizzle
  make_layout(
    make_shape(128, 64),
    make_stride(64, 1)
  )
);
```

**效果**：
- Bank conflict 率从 35% 降低到 3%
- 性能提升 40-50%

### 问题 2：Register Spilling

**症状**：
- `lmem__bytes.sum` 指标高（Local Memory 使用）
- 性能显著低于预期

**原因**：
寄存器使用超过限制，编译器将部分数据溢出到 Local Memory（实际是 Global Memory）。

**解决方案**：

```cpp
// 问题配置：Tile 太大，寄存器需求高
using LargeTileGemm = cutlass::gemm::device::Gemm<
  ...,
  cutlass::gemm::GemmShape<256, 256, 64>,  // 太大
  ...
>;

// 优化配置：减小 Tile 大小
using OptimizedGemm = cutlass::gemm::device::Gemm<
  ...,
  cutlass::gemm::GemmShape<128, 128, 64>,  // 适中
  ...
>;
```

**效果**：
- 寄存器使用从 256/线程 降低到 192/线程
- 消除 Register Spilling
- 性能提升 30%

### 问题 3：Occupancy 不足

**症状**：
- `sm__warps_active.avg.pct_of_peak_sustained_active` 低于 50%
- SM 利用率低

**原因**：
资源限制（寄存器、Shared Memory）导致无法启动足够的 Warp。

**解决方案**：

**表 22.10: Occupancy 优化策略**

| 限制因素 | 优化方法 | 效果 |
|---------|---------|------|
| 寄存器 | 减小 Tile Shape | Occupancy 50% → 75% |
| Shared Memory | 减小 Tile Shape 或使用 Double Buffering | Occupancy 50% → 75% |
| Block 大小 | 调整 Warp 数量 | Occupancy 60% → 80% |
| 组合限制 | 平衡各种资源使用 | Occupancy 70% → 90% |

### 问题 4：内存带宽瓶颈

**症状**：
- `dram__throughput.avg.pct_of_peak_sustained_elapsed` 接近 100%
- `sm__throughput` 远低于 100%

**原因**：
计算速度快于数据传输速度，GPU 在等待数据。

**解决方案**：

1. **增加数据重用**：使用更大的 Tile
2. **使用 TMA**：硬件加速的数据传输
3. **优化数据布局**：使用合并访问
4. **使用 Tensor Core**：提高计算强度

---

## 6.3 性能调优案例

### 案例：从 50% 到 95% 峰值性能

让我们通过一个完整的案例，展示如何逐步优化 CUTLASS GEMM。

**初始配置**：

```cpp
// Version 1: Baseline (50% peak performance)
using GemmV1 = cutlass::gemm::device::Gemm<
  half_t, cutlass::layout::RowMajor,
  half_t, cutlass::layout::RowMajor,
  half_t, cutlass::layout::RowMajor,
  float,
  cutlass::arch::OpClassSimt,  // 使用 CUDA Core，不是 Tensor Core
  cutlass::arch::Sm90,
  cutlass::gemm::GemmShape<64, 64, 32>,  // 小 Tile
  cutlass::gemm::GemmShape<32, 32, 32>,
  cutlass::gemm::GemmShape<1, 1, 1>
>;
```

**性能**：100 TFLOPS（50% of 200 TFLOPS peak for FP16 Tensor Core）

**优化 1：使用 Tensor Core**

```cpp
// Version 2: Use Tensor Core (70% peak)
using GemmV2 = cutlass::gemm::device::Gemm<
  half_t, cutlass::layout::RowMajor,
  half_t, cutlass::layout::RowMajor,
  half_t, cutlass::layout::RowMajor,
  float,
  cutlass::arch::OpClassTensorOp,  // 改用 Tensor Core
  cutlass::arch::Sm90,
  cutlass::gemm::GemmShape<128, 128, 64>,  // 增大 Tile
  cutlass::gemm::GemmShape<64, 64, 64>,
  cutlass::gemm::GemmShape<16, 8, 16>  // WGMMA 指令形状
>;
```

**性能**：140 TFLOPS（70% peak）
**提升**：+40%

**优化 2：使用 TMA**

```cpp
// Version 3: Use TMA (85% peak)
using GemmV3 = cutlass::gemm::device::Gemm<
  half_t, cutlass::layout::RowMajor,
  half_t, cutlass::layout::RowMajor,
  half_t, cutlass::layout::RowMajor,
  float,
  cutlass::arch::OpClassTensorOp,
  cutlass::arch::Sm90,
  cutlass::gemm::GemmShape<128, 128, 64>,
  cutlass::gemm::GemmShape<64, 64, 64>,
  cutlass::gemm::GemmShape<16, 8, 16>,
  cutlass::gemm::GemmShape<1, 1, 1>,
  cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90,
    cutlass::arch::OpClassTensorOp,
    half_t, cutlass::layout::RowMajor, 8,
    half_t, cutlass::layout::RowMajor, 8,
    float,
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::collective::StageCountAuto,  // 自动选择 stage 数量
    cutlass::gemm::collective::KernelScheduleAuto  // 自动选择调度策略
  >::CollectiveOp
>;
```

**性能**：170 TFLOPS（85% peak）
**提升**：+21%

**优化 3：使用 Thread Block Cluster**

```cpp
// Version 4: Use Cluster (95% peak)
using GemmV4 = cutlass::gemm::device::Gemm<
  half_t, cutlass::layout::RowMajor,
  half_t, cutlass::layout::RowMajor,
  half_t, cutlass::layout::RowMajor,
  float,
  cutlass::arch::OpClassTensorOp,
  cutlass::arch::Sm90,
  cutlass::gemm::GemmShape<128, 128, 64>,
  cutlass::gemm::GemmShape<64, 64, 64>,
  cutlass::gemm::GemmShape<16, 8, 16>,
  cutlass::gemm::GemmShape<1, 2, 1>,  // 使用 1x2x1 Cluster
  ...
>;
```

**性能**：190 TFLOPS（95% peak）
**提升**：+12%

**优化总结**：

**表 22.11: 逐步优化效果**

| 版本 | 关键优化 | 性能 (TFLOPS) | 峰值利用率 | 相对提升 |
|------|---------|--------------|-----------|---------|
| V1 | Baseline (CUDA Core) | 100 | 50% | - |
| V2 | + Tensor Core | 140 | 70% | +40% |
| V3 | + TMA | 170 | 85% | +21% |
| V4 | + Cluster | 190 | 95% | +12% |

**关键经验**：
1. **Tensor Core 是基础**：使用 Tensor Core 可以获得最大的性能提升
2. **TMA 减少开销**：TMA 消除了数据传输的线程开销
3. **Cluster 提升协同**：Thread Block Cluster 允许跨 CTA 的数据共享和同步
4. **逐步优化**：每一步优化都基于 Profiling 结果，针对性地解决瓶颈

### 性能调优的一般流程

1. **建立 Baseline**：从简单的配置开始
2. **Profiling**：使用 Nsight Compute 识别瓶颈
3. **针对性优化**：根据瓶颈选择优化策略
4. **验证效果**：测量优化后的性能
5. **迭代**：重复 2-4 步，直到达到目标性能

**表 22.12: 性能调优决策树**

| 瓶颈类型 | 优化策略 | 预期提升 |
|---------|---------|---------|
| 计算吞吐量低 | 使用 Tensor Core、增加 Occupancy | 50-100% |
| 内存带宽瓶颈 | 使用 TMA、增大 Tile、优化布局 | 20-40% |
| Bank Conflict | 添加 Swizzle | 30-50% |
| Register Spilling | 减小 Tile、优化寄存器使用 | 20-30% |
| Occupancy 低 | 调整 Tile Shape、减少资源使用 | 15-25% |
| Barrier Stall | 优化流水线、使用 Multi-stage | 10-20% |

在下一节中，我们将提供完整的代码示例和练习，帮助读者巩固所学知识。

