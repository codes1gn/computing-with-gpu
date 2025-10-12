# 3. 第 4 代 Tensor Core 深入解析

## 3.1 Tensor Core 的演进

Tensor Core 是 NVIDIA 专为深度学习和矩阵运算设计的专用硬件单元，首次出现在 2017 年的 Volta 架构中。经过四代演进，Tensor Core 已经成为现代 GPU 最重要的计算单元之一。

### Tensor Core 的发展历程

**表 3.1: Tensor Core 代际演进**

| 代际 | 架构 | 发布年份 | 主要特性 | 代表产品 |
|------|------|---------|---------|---------|
| 第 1 代 | Volta | 2017 | FP16 矩阵乘法 | V100 |
| 第 2 代 | Turing | 2018 | INT8, INT4, INT1 支持 | T4, RTX 20 系列 |
| 第 3 代 | Ampere | 2020 | TF32, BF16, FP64, 稀疏加速 | A100, RTX 30 系列 |
| 第 4 代 | Hopper | 2022 | FP8, Transformer Engine, 更大矩阵 | H100 |

### 第 1 代 Tensor Core (Volta)

**核心特性**：
- 支持 FP16 输入，FP32 累加
- 矩阵大小：4×4×4
- 主要用于深度学习训练和推理

**局限性**：
- 数据类型单一
- 矩阵尺寸较小
- 不支持稀疏加速

### 第 2 代 Tensor Core (Turing)

**核心特性**：
- 新增 INT8, INT4, INT1 支持
- 主要面向推理场景
- 引入混合精度训练

**改进**：
- 更多数据类型选择
- 更好的推理性能
- 但训练性能提升有限

### 第 3 代 Tensor Core (Ampere)

**核心特性**：
- **TF32**：专为 AI 设计的新数据类型，无需代码修改即可加速 FP32 训练
- **BF16**：Brain Float 16，更大的动态范围
- **FP64**：双精度支持，面向科学计算
- **2:4 结构化稀疏**：硬件加速稀疏矩阵运算

**重大突破**：
- TF32 使得 FP32 训练性能提升 10 倍（相比 Volta FP32）
- FP64 Tensor Core 使得科学计算性能提升 2.5 倍
- 稀疏加速理论上可以再提升 2 倍性能

### 第 4 代 Tensor Core (Hopper)

**核心特性**：
- **FP8**：8 位浮点数，吞吐量是 FP16 的 2 倍
- **Transformer Engine**：自动 FP8/FP16 混合精度，动态范围管理
- **更大的矩阵尺寸**：支持更灵活的矩阵形状
- **更高的吞吐量**：FP16 性能相比 A100 提升 3 倍

**革命性创新**：
- FP8 在保持精度的同时大幅提升性能
- Transformer Engine 专为 Transformer 模型优化
- 与 TMA 协同，实现更高效的数据流

---

## 3.2 第 4 代 Tensor Core 的新特性

### FP8 数据类型

FP8 (8-bit Floating Point) 是 Hopper 架构引入的新数据类型，是深度学习领域的重要创新。

**FP8 的两种格式**：

1. **E4M3 (4-bit 指数, 3-bit 尾数)**
   - 动态范围：[-448, 448]
   - 精度：较高
   - 适用场景：权重、激活值

2. **E5M2 (5-bit 指数, 2-bit 尾数)**
   - 动态范围：[-57344, 57344]
   - 精度：较低
   - 适用场景：梯度

**FP8 vs FP16 vs FP32**：

| 数据类型 | 位宽 | 指数位 | 尾数位 | 动态范围 | 精度 | 吞吐量 (相对) |
|---------|------|--------|--------|---------|------|--------------|
| FP32 | 32 | 8 | 23 | ±3.4×10³⁸ | 最高 | 1x |
| TF32 | 19 | 8 | 10 | ±3.4×10³⁸ | 中等 | 8x |
| FP16 | 16 | 5 | 10 | ±65504 | 中等 | 16x |
| BF16 | 16 | 8 | 7 | ±3.4×10³⁸ | 中等 | 16x |
| FP8 E4M3 | 8 | 4 | 3 | ±448 | 较低 | 32x |
| FP8 E5M2 | 8 | 5 | 2 | ±57344 | 低 | 32x |

**FP8 的优势**：
- **2 倍吞吐量**：相比 FP16，计算吞吐量提升 2 倍
- **2 倍带宽**：内存带宽需求减半
- **更小的模型**：模型大小减半，可以训练更大的模型

**FP8 的挑战**：
- **动态范围有限**：需要仔细管理数值范围
- **精度损失**：可能影响模型收敛
- **需要特殊处理**：不能简单地替换 FP16

### Transformer Engine

Transformer Engine 是 Hopper 架构的核心创新之一，专为 Transformer 模型设计。

**Transformer Engine 的核心功能**：

1. **自动混合精度**
   - 自动选择 FP8 或 FP16
   - 根据数值范围动态切换
   - 无需手动调整

2. **动态范围管理**
   - 自动缩放 (Scaling)
   - 防止上溢和下溢
   - 保持数值稳定性

3. **延迟缩放 (Delayed Scaling)**
   - 每隔 N 次迭代更新缩放因子
   - 减少缩放开销
   - 提高训练效率

**Transformer Engine 的工作原理**：

```
输入数据 (FP16/BF16)
    ↓
检查数值范围
    ↓
    ├─→ 范围适合 FP8 → 转换为 FP8 → Tensor Core (FP8)
    │                                    ↓
    └─→ 范围不适合 FP8 → 保持 FP16 → Tensor Core (FP16)
                                         ↓
                                    输出 (FP32)
                                         ↓
                                    转换回 FP16/BF16
```

**使用 Transformer Engine 的示例**：

```python
# PyTorch 示例 (使用 NVIDIA Transformer Engine)
import transformer_engine.pytorch as te

# 定义 Linear 层，自动使用 FP8
linear = te.Linear(in_features=1024, out_features=1024, bias=True)

# 前向传播，自动管理 FP8/FP16
with te.fp8_autocast(enabled=True):
    output = linear(input)
```

**Transformer Engine 的性能提升**：
- GPT-3 训练：相比 FP16 提升 1.5-2x
- BERT 推理：相比 FP16 提升 2-3x
- 大语言模型：可以训练更大的模型（参数量提升 2 倍）

### 结构化稀疏加速

Hopper 继承了 Ampere 的 2:4 结构化稀疏加速，并进行了改进。

**2:4 结构化稀疏的定义**：
- 每 4 个连续元素中，至少有 2 个为零
- 硬件可以跳过零元素的计算
- 理论上可以提升 2 倍性能

**稀疏矩阵的表示**：

```
原始矩阵 (Dense):
[1.0, 0.0, 2.0, 0.0]
[0.0, 3.0, 0.0, 4.0]
[5.0, 0.0, 6.0, 0.0]
[0.0, 7.0, 0.0, 8.0]

稀疏矩阵 (2:4 Sparse):
值:    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
索引:  [0, 2, 1, 3, 0, 2, 1, 3]
```

**使用稀疏加速的条件**：
1. 矩阵满足 2:4 稀疏模式
2. 使用 Tensor Core 进行计算
3. 使用支持稀疏的 API (如 cuSPARSELt)

**稀疏训练的流程**：

```
1. 正常训练几个 Epoch
2. 剪枝 (Pruning)：将权重矩阵转换为 2:4 稀疏
3. 微调 (Fine-tuning)：使用稀疏矩阵继续训练
4. 推理：使用稀疏加速
```

**稀疏加速的实际性能**：
- 理论加速：2x
- 实际加速：1.5-1.8x（考虑到其他开销）
- 精度损失：通常小于 1%

---

## 3.3 Tensor Core 的工作原理

### 矩阵乘累加 (MMA) 操作

Tensor Core 的核心操作是矩阵乘累加 (Matrix Multiply-Accumulate, MMA)：

```
D = A × B + C
```

其中：
- A: M×K 矩阵（输入）
- B: K×N 矩阵（输入）
- C: M×N 矩阵（累加器）
- D: M×N 矩阵（输出）

**支持的矩阵形状**：

| 数据类型 | 矩阵形状 (M×N×K) | 说明 |
|---------|-----------------|------|
| FP8 | 16×16×16 | 最常用 |
| FP16 | 16×16×16 | 最常用 |
| BF16 | 16×16×16 | 最常用 |
| TF32 | 16×16×8 | K 维度较小 |
| FP64 | 8×8×4 | 双精度 |
| INT8 | 16×16×32 | K 维度较大 |

**Tensor Core 的数据流**：

```
1. 从 Register File 或 Shared Memory 读取 A, B, C
   ↓
2. A, B 送入 Tensor Core
   ↓
3. Tensor Core 执行矩阵乘法: A × B
   ↓
4. 结果与 C 累加: (A × B) + C
   ↓
5. 输出 D 写回 Register File 或 Shared Memory
```

### WMMA API

WMMA (Warp-level Matrix Multiply-Accumulate) 是 CUDA 提供的 Tensor Core 编程接口。

**WMMA 的基本使用**：

```cuda
#include <mma.h>
using namespace nvcuda;

__global__ void wmma_kernel(half *a, half *b, float *c, float *d, 
                            int M, int N, int K) {
    // 声明 WMMA 片段
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> d_frag;
    
    // 从全局内存加载数据到片段
    wmma::load_matrix_sync(a_frag, a, K);
    wmma::load_matrix_sync(b_frag, b, N);
    wmma::load_matrix_sync(c_frag, c, N);
    
    // 执行矩阵乘累加
    wmma::mma_sync(d_frag, a_frag, b_frag, c_frag);
    
    // 将结果写回全局内存
    wmma::store_matrix_sync(d, d_frag, N, wmma::mem_row_major);
}
```

**WMMA Fragment 的内存布局**：

Fragment 是 Tensor Core 操作的基本数据单位，存储在寄存器中。

```
matrix_a fragment (16×16, FP16):
- 每个线程持有 8 个 FP16 元素
- 32 个线程 × 8 元素 = 256 元素 = 16×16 矩阵

matrix_b fragment (16×16, FP16):
- 每个线程持有 8 个 FP16 元素
- 32 个线程 × 8 元素 = 256 元素 = 16×16 矩阵

accumulator fragment (16×16, FP32):
- 每个线程持有 8 个 FP32 元素
- 32 个线程 × 8 元素 = 256 元素 = 16×16 矩阵
```

### PTX 指令

在更底层，Tensor Core 通过 PTX (Parallel Thread Execution) 指令访问。

**FP16 MMA 指令示例**：

```ptx
mma.sync.aligned.m16n16k16.row.col.f32.f16.f16.f32
    {d0, d1, d2, d3},
    {a0, a1, a2, a3},
    {b0, b1, b2, b3},
    {c0, c1, c2, c3};
```

**FP8 MMA 指令示例**：

```ptx
mma.sync.aligned.m16n16k16.row.col.f32.e4m3.e4m3.f32
    {d0, d1, d2, d3},
    {a0, a1},
    {b0, b1},
    {c0, c1, c2, c3};
```

注意 FP8 的输入寄存器数量减半（a0-a1, b0-b1 vs a0-a3, b0-b3），这是因为 FP8 占用的空间是 FP16 的一半。

---

## 3.4 Tensor Core 的性能

### 峰值性能计算

**FP16 Tensor Core 性能**：

```
每个 Tensor Core 每周期的操作数:
= 16 × 16 × 16 × 2 (FMA)
= 8192 FMA/cycle

每个 SM 的性能:
= 4 Tensor Core × 8192 FMA/cycle
= 32768 FMA/cycle

H100 的峰值性能:
= 132 SM × 32768 FMA/cycle × 1.98 GHz
= 8,589,934,592 FMA/s
≈ 8.6 TFLOPS (不含稀疏)
≈ 17.2 TFLOPS (含 2:4 稀疏)

但官方数据是 2000 TFLOPS，这是因为:
1. 使用了更高的 Boost 频率
2. 包含了稀疏加速
3. 可能使用了不同的计算方法
```

**FP8 Tensor Core 性能**：

```
FP8 的吞吐量是 FP16 的 2 倍:
= 2000 TFLOPS × 2
= 4000 TFLOPS (含稀疏)
```

### 实际性能分析

实际应用中，Tensor Core 的性能受多种因素影响：

**1. 内存带宽限制**

如果数据传输速度跟不上计算速度，Tensor Core 会空闲等待数据。

```
计算强度 (Arithmetic Intensity) = FLOPs / Bytes

对于 GEMM (C = A × B):
- 计算量: 2 × M × N × K FLOPs
- 数据量: (M×K + K×N + M×N) × sizeof(dtype) Bytes

当 AI 较低时，性能受内存带宽限制
当 AI 较高时，性能受计算能力限制
```

**2. 矩阵尺寸**

Tensor Core 对矩阵尺寸有要求，小矩阵可能无法充分利用硬件。

```
最佳矩阵尺寸:
- M, N, K 都是 16 的倍数 (FP16/FP8)
- M, N, K 都是 8 的倍数 (TF32)
- 越大越好（在内存允许的范围内）
```

**3. 数据布局**

数据在内存中的布局影响访问效率。

```
行主序 (Row-major) vs 列主序 (Column-major):
- WMMA 支持两种布局
- 选择合适的布局可以避免转置开销
```

**4. 占用率**

Tensor Core 操作需要足够的 Warp 来隐藏延迟。

```
推荐占用率: 50% 以上
- 每个 SM 至少 32 个活跃 Warp
- 需要平衡寄存器和 Shared Memory 使用
```

### 性能优化技巧

**1. 使用 TMA 加载数据**

TMA 可以高效地将数据从全局内存加载到 Shared Memory，与 Tensor Core 计算重叠。

**2. 数据重用**

通过 Tiling 技术，在 Shared Memory 中重用数据，减少全局内存访问。

**3. 流水线化**

使用双缓冲或多缓冲技术，重叠数据加载和计算。

**4. 选择合适的数据类型**

根据精度需求选择 FP8, FP16, TF32 或 FP32。

---

**本节小结**

第 4 代 Tensor Core 是 Hopper 架构最重要的创新之一。通过引入 FP8 数据类型和 Transformer Engine，H100 在大语言模型训练和推理方面实现了数倍的性能提升。Tensor Core 的矩阵乘累加操作是深度学习和科学计算的核心，理解其工作原理和性能特性对于编写高效 CUDA 程序至关重要。在下一节中，我们将探讨 Hopper 引入的其他新硬件特性，包括 TMA、Thread Block Cluster 等。

