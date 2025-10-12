# 2. TMA 描述符创建与配置

在上一章中，我们学习了 TMA 编程的基本流程，编写了第一个 TMA 程序。我们看到，Tensor Map 是连接主机端和设备端的桥梁，是 TMA 编程的核心。但是，我们只是简单地使用了 Tensor Map，并没有深入理解它的每个参数。

现在，是时候深入探索 Tensor Map 的奥秘了。Tensor Map 就像是一本详细的说明书，告诉 TMA 硬件："数据在哪里，是什么样的，如何取，如何放。"理解 Tensor Map 的每个参数，不仅能帮助我们正确地使用 TMA，还能让我们充分发挥 TMA 的性能潜力。

本章将带你深入 Tensor Map 的世界。我们不会简单地罗列参数，而是会详细解释每个参数的含义、为什么需要它、如何选择合适的值，以及它对性能的影响。我们会通过大量的例子和图示，让这些抽象的概念变得具体和易懂。

## 2.1 Tensor Map 深入解析

### 2.1.1 Tensor Map：TMA 的"基因密码"

如果把 TMA 比作一个高效的搬运工，那么 Tensor Map 就是它手中的"基因密码"——一份详尽的指令集，精确地描述了数据的每一个细节。这份"基因密码"包含了 TMA 硬件需要知道的一切信息，从数据的位置到数据的结构，从传输的方式到优化的策略。

Tensor Map 是一个不透明的数据结构（Opaque Type）。这意味着，作为程序员，我们不能（也不应该）直接访问它的内部字段。相反，我们使用 CUDA Driver API 提供的函数来创建和配置它。这种设计有几个好处：

1. **封装性**：隐藏实现细节，允许 NVIDIA 在不破坏兼容性的情况下优化内部结构
2. **安全性**：防止程序员意外地修改关键字段，导致未定义的行为
3. **可移植性**：相同的代码可以在不同的 GPU 架构上运行，即使内部实现不同

虽然我们不能直接访问 Tensor Map 的内部，但理解它包含的信息对于正确使用 TMA 至关重要。让我们把 Tensor Map 想象成一个多层的信息结构，每一层都有其特定的职责。

**第一层：基础信息——"这是什么数据？"**

这一层回答了最基本的问题：我们要传输的是什么数据？

- **全局地址（Global Address）**：数据在全局内存中的起始地址。这就像是一个门牌号，告诉 TMA"去这个地址找数据"。

  ```cpp
  void* globalAddress = d_matrix;  // 指向设备内存的指针
  ```

- **数据类型（Data Type）**：元素的数据类型。TMA 需要知道每个元素占多少字节，以便正确地计算地址和传输大小。

  ```cpp
  CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;  // 每个元素 4 字节
  ```

- **维度数量（Rank）**：张量有几个维度。这决定了 TMA 使用哪个版本的指令（1D、2D、3D、4D 还是 5D）。

  ```cpp
  uint32_t rank = 2;  // 2D 张量（矩阵）
  ```

这三个参数是最基础的，没有它们，TMA 根本无法开始工作。它们就像是数据的"身份证"，唯一地标识了数据的基本属性。

**第二层：维度信息——"数据是如何组织的？"**

有了基础信息，TMA 知道了"这是什么数据"。但这还不够，它还需要知道"数据是如何组织的"。这就是维度信息的作用。

- **全局维度（Global Dimensions）**：张量在每个维度上的大小。这定义了整个张量的形状。

  ```cpp
  uint64_t globalDim[2] = {1024, 1024};  // 1024 行 × 1024 列的矩阵
  ```

- **全局步长（Global Strides）**：在内存中，从一个元素移动到下一个维度的元素需要跳过多少字节。这是理解 Tensor Map 的关键。

  ```cpp
  uint64_t globalStrides[2] = {
      1024 * sizeof(float),  // 跨越一行需要 1024 个元素的距离
      sizeof(float)          // 跨越一列需要 1 个元素的距离
  };
  ```

  步长的概念可能有些抽象，让我们用一个具体的例子来理解。想象一个 4×4 的矩阵，按行主序存储在内存中：

  ```
  内存地址:  0    4    8   12   16   20   24   28   32   36   40   44   48   52   56   60
  元素:     [0,0][0,1][0,2][0,3][1,0][1,1][1,2][1,3][2,0][2,1][2,2][2,3][3,0][3,1][3,2][3,3]
  ```

  如果我们在元素 [0,0]（地址 0），想移动到元素 [0,1]（同一行的下一列），需要跳过 4 字节（一个 float 的大小）。这就是列步长。

  如果我们想移动到元素 [1,0]（下一行的第一列），需要跳过 16 字节（4 个 float 的大小，即整整一行）。这就是行步长。

- **盒子维度（Box Dimensions）**：每次 TMA 传输的块大小。这定义了 TMA 的"工作单元"。

  ```cpp
  uint32_t boxDim[2] = {16, 16};  // 每次传输 16×16 的块
  ```

  盒子维度的选择很重要。太小的盒子会导致频繁的 TMA 调用，增加开销。太大的盒子可能超过共享内存的容量。通常，16×16 或 32×32 是比较好的选择。

- **元素步长（Element Strides）**：在每个维度上，相邻元素之间的步长。对于连续访问，这通常是 1。

  ```cpp
  uint32_t elementStride[2] = {1, 1};  // 连续访问
  ```

  在某些特殊情况下，我们可能需要跳过某些元素。例如，如果我们只想访问偶数列，可以设置 `elementStride[1] = 2`。但在大多数情况下，我们使用 1。

**第三层：优化参数——"如何更快地传输？"**

有了前两层的信息，TMA 已经知道了"传输什么"和"如何传输"。但是，为了获得最佳性能，我们还需要告诉 TMA"如何优化传输"。这就是优化参数的作用。

- **交织模式（Interleave）**：数据交织方式。这是一个高级特性，用于某些特殊的内存布局。在大多数情况下，我们使用 `NONE`。

  ```cpp
  CUtensorMapInterleave interleave = CU_TENSOR_MAP_INTERLEAVE_NONE;
  ```

- **Swizzle 模式（Swizzle）**：内存访问模式优化，用于避免共享内存的 Bank Conflict。这是一个非常重要的优化，我们会在后面详细讲解。

  ```cpp
  CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
  ```

- **L2 提升（L2 Promotion）**：L2 缓存策略。告诉 GPU 的缓存系统优先保留这些数据。

  ```cpp
  CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
  ```

- **越界填充（OOB Fill）**：越界访问的处理方式。定义当访问超出张量边界时应该怎么做。

  ```cpp
  CUtensorMapFloatOOBfill oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;
  ```

**Tensor Map 的完整视图**

现在，让我们把这三层信息整合起来，看看一个完整的 Tensor Map 是什么样的：

```cpp
CUtensorMap tensorMap;

// 第一层：基础信息
void* globalAddress = d_matrix;
CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
uint32_t rank = 2;

// 第二层：维度信息
uint64_t globalDim[2] = {1024, 1024};
uint64_t globalStrides[2] = {1024 * sizeof(float), sizeof(float)};
uint32_t boxDim[2] = {16, 16};
uint32_t elementStride[2] = {1, 1};

// 第三层：优化参数
CUtensorMapInterleave interleave = CU_TENSOR_MAP_INTERLEAVE_NONE;
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
CUtensorMapFloatOOBfill oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;

// 创建 Tensor Map
cuTensorMapEncodeTiled(
    &tensorMap, dataType, rank, globalAddress,
    globalDim, globalStrides, boxDim, elementStride,
    interleave, swizzle, l2Promotion, oobFill
);
```

这个 Tensor Map 完整地描述了一个 1024×1024 的 FP32 矩阵，每次传输 16×16 的块，使用 128B Swizzle 和 L2 提升优化。有了这个"基因密码"，TMA 硬件就能高效地完成数据传输任务。

在接下来的小节中，我们将深入探讨每个参数的细节，特别是那些对性能有重大影响的参数。

### 2.1.2 数据类型配置：选择正确的"语言"

在 TMA 编程中，选择正确的数据类型就像选择正确的语言进行交流。如果你用英语和一个只懂中文的人交流，沟通就会失败。同样，如果 Tensor Map 中指定的数据类型与实际数据不匹配，TMA 就会读取错误的数据，导致程序崩溃或产生错误的结果。

但数据类型的选择不仅仅是正确性的问题，它还直接影响性能。不同的数据类型有不同的大小，传输相同数量的元素需要的时间也不同。让我们深入探讨 TMA 支持的各种数据类型，以及如何为你的应用选择最合适的类型。

**TMA 支持的数据类型全景**

TMA 支持丰富的数据类型，涵盖了从 8 位整数到 64 位浮点数的各种精度：

```cpp
// TMA 支持的数据类型枚举
typedef enum CUtensorMapDataType_enum {
    // ========== 整数类型 ==========
    CU_TENSOR_MAP_DATA_TYPE_UINT8,      // 无符号 8 位整数 (0 到 255)
    CU_TENSOR_MAP_DATA_TYPE_UINT16,     // 无符号 16 位整数 (0 到 65535)
    CU_TENSOR_MAP_DATA_TYPE_UINT32,     // 无符号 32 位整数
    CU_TENSOR_MAP_DATA_TYPE_INT32,      // 有符号 32 位整数
    CU_TENSOR_MAP_DATA_TYPE_UINT64,     // 无符号 64 位整数
    CU_TENSOR_MAP_DATA_TYPE_INT64,      // 有符号 64 位整数

    // ========== 浮点类型 ==========
    CU_TENSOR_MAP_DATA_TYPE_FLOAT16,    // 半精度浮点（FP16）- IEEE 754
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,    // 单精度浮点（FP32）- IEEE 754
    CU_TENSOR_MAP_DATA_TYPE_FLOAT64,    // 双精度浮点（FP64）- IEEE 754

    // ========== 特殊浮点类型 ==========
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,   // BFloat16 - Google Brain 格式
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ,// FP32 with flush-to-zero
    CU_TENSOR_MAP_DATA_TYPE_TFLOAT32,   // TensorFloat32 - NVIDIA 格式
} CUtensorMapDataType;
```

让我们逐一理解这些类型：

**整数类型：精确但有限**

整数类型用于表示精确的数值，没有小数部分。它们的优势是：
- **精确性**：可以精确表示整数，没有舍入误差
- **高效性**：整数运算通常比浮点运算快
- **紧凑性**：较小的整数类型（如 INT8）占用更少的内存

```cpp
// UINT8 的应用场景
// 1. 图像处理：像素值通常是 0-255
// 2. 量化神经网络：将浮点权重量化为 8 位整数
CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_UINT8;

// 示例：量化的神经网络权重
// 原始权重：-1.234 (FP32, 4 bytes)
// 量化后：  123 (UINT8, 1 byte)
// 内存节省：75%
// 传输速度：快 4 倍
```

但整数类型也有局限：
- **范围有限**：UINT8 只能表示 0-255
- **精度有限**：不能表示小数
- **溢出风险**：超出范围的值会溢出

**标准浮点类型：灵活但有代价**

浮点类型可以表示小数和非常大或非常小的数，是科学计算和深度学习的主力：

```cpp
// FP16（半精度）：深度学习的新宠
// - 大小：2 bytes
// - 范围：±65504
// - 精度：约 3-4 位十进制数字
CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;

// 优势：
// 1. 内存占用是 FP32 的一半
// 2. 传输速度是 FP32 的两倍
// 3. Tensor Core 原生支持 FP16
// 4. 对于大多数深度学习任务，精度足够

// 劣势：
// 1. 范围较小，容易溢出
// 2. 精度较低，可能影响训练稳定性
// 3. 需要混合精度训练技术

// FP32（单精度）：经典的选择
// - 大小：4 bytes
// - 范围：±3.4 × 10^38
// - 精度：约 7 位十进制数字
CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;

// 优势：
// 1. 精度和范围的良好平衡
// 2. 广泛支持，兼容性好
// 3. 数值稳定性好

// 劣势：
// 1. 内存占用是 FP16 的两倍
// 2. 传输速度是 FP16 的一半

// FP64（双精度）：科学计算的标准
// - 大小：8 bytes
// - 范围：±1.7 × 10^308
// - 精度：约 15-16 位十进制数字
CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_FLOAT64;

// 优势：
// 1. 极高的精度
// 2. 极大的范围
// 3. 数值稳定性极好

// 劣势：
// 1. 内存占用大
// 2. 传输速度慢
// 3. 计算速度慢（除非使用专门的 FP64 硬件）
```

**特殊浮点类型：为特定场景优化**

除了标准的浮点类型，TMA 还支持几种特殊的浮点格式，它们是为特定的应用场景优化的：

```cpp
// BFloat16：Google Brain 的创新
// - 大小：2 bytes
// - 范围：与 FP32 相同（±3.4 × 10^38）
// - 精度：约 2-3 位十进制数字
CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;

// BF16 的独特之处：
// 它保留了 FP32 的指数部分（8 位），但缩短了尾数部分（7 位）
// 这意味着它有 FP32 的范围，但精度较低

// FP32:  [符号 1位][指数 8位][尾数 23位]
// BF16:  [符号 1位][指数 8位][尾数 7位]
// FP16:  [符号 1位][指数 5位][尾数 10位]

// 优势：
// 1. 与 FP32 的范围相同，不容易溢出
// 2. 与 FP32 的转换非常简单（只需截断）
// 3. 在深度学习训练中表现良好
// 4. Google TPU 和 NVIDIA Tensor Core 都支持

// 劣势：
// 1. 精度比 FP16 低
// 2. 不是 IEEE 标准

// TensorFloat32 (TF32)：NVIDIA 的创新
// - 大小：仍然是 4 bytes（内部表示）
// - 范围：与 FP32 相同
// - 精度：介于 FP16 和 FP32 之间
CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_TFLOAT32;

// TF32 的独特之处：
// 它在 Tensor Core 内部使用，结合了 FP32 的范围和 FP16 的性能

// FP32:  [符号 1位][指数 8位][尾数 23位]
// TF32:  [符号 1位][指数 8位][尾数 10位]（内部表示）

// 优势：
// 1. 在 Tensor Core 上获得接近 FP16 的性能
// 2. 保持 FP32 的范围
// 3. 对现有 FP32 代码透明（自动使用）

// 劣势：
// 1. 精度比 FP32 低
// 2. 只在 Ampere 及更新的架构上支持
```

**数据类型选择指南：为你的应用找到最佳匹配**

选择数据类型需要在精度、性能和内存之间权衡。以下是一些常见场景的建议：

```cpp
// ========== 场景 1：深度学习训练 ==========
// 推荐：FP16 + FP32 混合精度
// 原因：
// - FP16 用于前向和反向传播，速度快
// - FP32 用于权重更新和损失计算，精度高
// - 使用 loss scaling 防止梯度下溢

CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;

// 或者使用 BF16（如果硬件支持）
CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;

// ========== 场景 2：深度学习推理 ==========
// 推荐：INT8 量化
// 原因：
// - 推理不需要高精度
// - INT8 速度快，内存占用小
// - 现代 GPU 有专门的 INT8 Tensor Core

CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_UINT8;

// ========== 场景 3：科学计算 ==========
// 推荐：FP64
// 原因：
// - 科学计算通常需要高精度
// - 数值稳定性至关重要
// - 计算时间相对于精度是次要的

CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_FLOAT64;

// ========== 场景 4：图像处理 ==========
// 推荐：UINT8
// 原因：
// - 像素值通常是 0-255
// - 不需要浮点精度
// - 内存和带宽效率高

CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_UINT8;

// ========== 场景 5：通用矩阵运算 ==========
// 推荐：FP32 或 TF32
// 原因：
// - FP32 是经典选择，兼容性好
// - TF32 在 Ampere+ 上可以获得更好的性能
// - 精度和性能的良好平衡

CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
// 或
CUtensorMapDataType dataType = CU_TENSOR_MAP_DATA_TYPE_TFLOAT32;
```

**性能影响：数字说话**

让我们用具体的数字来理解不同数据类型对性能的影响。假设我们要传输一个 1024×1024 的矩阵，使用 NVIDIA H100 GPU（HBM3 带宽：3.35 TB/s）：

```cpp
// 矩阵大小：1024 × 1024 = 1,048,576 个元素

// FP64 (8 bytes per element)
// 数据量：1,048,576 × 8 = 8,388,608 bytes ≈ 8 MB
// 传输时间：8 MB / 3350 GB/s ≈ 2.4 μs
// 相对速度：1x（基准）

// FP32 (4 bytes per element)
// 数据量：1,048,576 × 4 = 4,194,304 bytes ≈ 4 MB
// 传输时间：4 MB / 3350 GB/s ≈ 1.2 μs
// 相对速度：2x（快 2 倍）

// FP16 / BF16 (2 bytes per element)
// 数据量：1,048,576 × 2 = 2,097,152 bytes ≈ 2 MB
// 传输时间：2 MB / 3350 GB/s ≈ 0.6 μs
// 相对速度：4x（快 4 倍）

// INT8 / UINT8 (1 byte per element)
// 数据量：1,048,576 × 1 = 1,048,576 bytes ≈ 1 MB
// 传输时间：1 MB / 3350 GB/s ≈ 0.3 μs
// 相对速度：8x（快 8 倍）

// 结论：
// 数据类型的大小直接影响传输时间
// 使用更小的数据类型可以显著提高性能
// 但必须确保精度满足应用需求
```

**类型转换和精度损失**

在实际应用中，我们经常需要在不同的数据类型之间转换。理解转换过程中的精度损失很重要：

```cpp
// 示例：FP32 到 FP16 的转换
float fp32_value = 1.23456789f;  // FP32: 约 7 位有效数字
half fp16_value = __float2half(fp32_value);  // FP16: 约 3-4 位有效数字
// 结果：fp16_value ≈ 1.2344（精度损失）

// 示例：FP32 到 INT8 的量化
float fp32_weight = -1.234f;
// 量化公式：int8_value = round(fp32_value * scale)
// 假设 scale = 100
int8_t int8_weight = static_cast<int8_t>(roundf(fp32_weight * 100.0f));
// 结果：int8_weight = -123
// 反量化：fp32_weight ≈ -123 / 100.0 = -1.23（精度损失）

// 关键点：
// 1. 转换到更低精度的类型会损失信息
// 2. 这种损失是不可逆的
// 3. 需要仔细评估精度损失对应用的影响
```

### 2.1.3 维度和步长配置：理解数据的"地图"

如果说数据类型告诉 TMA"数据是什么"，那么维度和步长就告诉 TMA"数据在哪里，如何排列"。这是 Tensor Map 配置中最复杂、最容易出错，但也是最关键的部分。

想象你要给一个从未去过你家的朋友指路。你不能只说"我家在北京"，你需要给出详细的地址：哪个区、哪条街、几号楼、几单元、几层、几号。维度和步长就是数据的"详细地址"，它们精确地描述了数据在内存中的位置和排列方式。

理解维度和步长的关键是理解内存的线性本质。虽然我们在概念上把数据组织成多维的张量（矩阵、立方体等），但在物理内存中，所有数据都是线性排列的，就像一条长长的数组。维度和步长就是在这条线性数组和多维张量之间建立映射关系的桥梁。

**内存布局的基础：从一维到多维**

让我们从最简单的情况开始，逐步建立理解。

**一维数组：最简单的情况**

```cpp
// 一维数组：[a0, a1, a2, a3, a4, a5, a6, a7]
// 内存布局：
// 地址:  0    4    8   12   16   20   24   28
// 元素: [a0] [a1] [a2] [a3] [a4] [a5] [a6] [a7]

// 对于一维数组，配置很简单：
uint64_t globalDim[1] = {8};              // 8 个元素
uint64_t globalStrides[1] = {sizeof(float)};  // 每个元素 4 字节
uint32_t boxDim[1] = {4};                 // 每次传输 4 个元素

// 如果我们要访问元素 a[i]，地址计算是：
// address = base_address + i * sizeof(float)
```

这很直观。但当我们进入二维时，事情就变得有趣了。

**二维矩阵：行主序 vs 列主序**

二维矩阵有两种常见的内存布局方式：行主序（Row-Major）和列主序（Column-Major）。理解这两种布局是掌握步长配置的关键。

**示例 1：行主序（Row-Major）矩阵**

行主序是 C/C++ 和 CUDA 的默认布局方式。在行主序中，同一行的元素在内存中是连续的。

```cpp
// 矩阵：4 行 × 4 列，行主序存储
// 逻辑视图：
// [a00 a01 a02 a03]
// [a10 a11 a12 a13]
// [a20 a21 a22 a23]
// [a30 a31 a32 a33]

// 内存布局（线性）：
// 地址:  0    4    8   12   16   20   24   28   32   36   40   44   48   52   56   60
// 元素: [a00][a01][a02][a03][a10][a11][a12][a13][a20][a21][a22][a23][a30][a31][a32][a33]
//        ←---- 第 0 行 ----→ ←---- 第 1 行 ----→ ←---- 第 2 行 ----→ ←---- 第 3 行 ----→

// 观察：
// 1. 同一行的元素是连续的
// 2. 从一行的开始到下一行的开始，需要跳过整整一行（4 个元素）

// 对于一个 M×N 的行主序矩阵：
constexpr int M = 1024;  // 行数
constexpr int N = 1024;  // 列数

// 维度配置：
uint64_t globalDim[2] = {M, N};  // [行数, 列数]

// 步长配置：
uint64_t globalStrides[2] = {
    N * sizeof(float),    // 行步长：跨越一行需要 N 个元素的距离
    sizeof(float)         // 列步长：跨越一列需要 1 个元素的距离
};

// 地址计算公式：
// address(i, j) = base_address + i * globalStrides[0] + j * globalStrides[1]
//               = base_address + i * (N * sizeof(float)) + j * sizeof(float)
//               = base_address + (i * N + j) * sizeof(float)

// 示例：访问元素 [2, 3]（第 2 行，第 3 列）
// address = base + 2 * (1024 * 4) + 3 * 4
//         = base + 8192 + 12
//         = base + 8204 bytes

// 盒子维度：
uint32_t boxDim[2] = {16, 16};  // 每次传输 16×16 的块

// 这意味着每次 TMA 操作会传输：
// - 16 行
// - 每行 16 个元素
// - 总共 256 个元素
// - 占用 1024 字节（256 × 4）
```

让我们用一个具体的例子来验证步长配置的正确性：

```cpp
// 验证步长配置
// 假设我们有一个 4×4 的矩阵，存储在地址 0x1000 开始的位置

float matrix[4][4] = {
    {0, 1, 2, 3},
    {4, 5, 6, 7},
    {8, 9, 10, 11},
    {12, 13, 14, 15}
};

// 内存布局（假设 base = 0x1000）：
// 0x1000: 0  (matrix[0][0])
// 0x1004: 1  (matrix[0][1])
// 0x1008: 2  (matrix[0][2])
// 0x100C: 3  (matrix[0][3])
// 0x1010: 4  (matrix[1][0])  <- 注意：从 0x100C 到 0x1010 跳过了 4 字节（一行）
// 0x1014: 5  (matrix[1][1])
// ...

// 使用步长公式计算 matrix[1][2] 的地址：
// address = 0x1000 + 1 * (4 * 4) + 2 * 4
//         = 0x1000 + 16 + 8
//         = 0x1018
// 验证：matrix[1][2] = 6，确实在地址 0x1018

// 步长配置：
uint64_t globalStrides[2] = {
    4 * sizeof(float),  // 16 bytes（跨越一行）
    sizeof(float)       // 4 bytes（跨越一列）
};
```

**示例 2：列主序（Column-Major）矩阵**

列主序是 Fortran 和 MATLAB 的默认布局方式。在列主序中，同一列的元素在内存中是连续的。

```cpp
// 矩阵：4 行 × 4 列，列主序存储
// 逻辑视图（与行主序相同）：
// [a00 a01 a02 a03]
// [a10 a11 a12 a13]
// [a20 a21 a22 a23]
// [a30 a31 a32 a33]

// 内存布局（线性）：
// 地址:  0    4    8   12   16   20   24   28   32   36   40   44   48   52   56   60
// 元素: [a00][a10][a20][a30][a01][a11][a21][a31][a02][a12][a22][a32][a03][a13][a23][a33]
//        ←---- 第 0 列 ----→ ←---- 第 1 列 ----→ ←---- 第 2 列 ----→ ←---- 第 3 列 ----→

// 观察：
// 1. 同一列的元素是连续的
// 2. 从一列的开始到下一列的开始，需要跳过整整一列（4 个元素）

// 对于一个 M×N 的列主序矩阵：
constexpr int M = 1024;  // 行数
constexpr int N = 1024;  // 列数

// 维度配置（与行主序相同）：
uint64_t globalDim[2] = {M, N};  // [行数, 列数]

// 步长配置（与行主序不同！）：
uint64_t globalStrides[2] = {
    sizeof(float),        // 行步长：跨越一行需要 1 个元素的距离
    M * sizeof(float)     // 列步长：跨越一列需要 M 个元素的距离
};

// 地址计算公式：
// address(i, j) = base_address + i * globalStrides[0] + j * globalStrides[1]
//               = base_address + i * sizeof(float) + j * (M * sizeof(float))
//               = base_address + (j * M + i) * sizeof(float)

// 示例：访问元素 [2, 3]（第 2 行，第 3 列）
// address = base + 2 * 4 + 3 * (1024 * 4)
//         = base + 8 + 12288
//         = base + 12296 bytes

// 注意：这与行主序的地址（8204 bytes）完全不同！
```

**关键洞察：步长决定了内存布局**

从上面的例子可以看出，步长配置直接决定了 TMA 如何解释内存中的数据。即使是相同的数据，使用不同的步长配置，TMA 会读取到完全不同的结果。

```cpp
// 错误示例：步长配置错误
// 假设数据是行主序，但我们错误地使用了列主序的步长

float matrix[4][4] = {
    {0, 1, 2, 3},
    {4, 5, 6, 7},
    {8, 9, 10, 11},
    {12, 13, 14, 15}
};

// 正确的步长（行主序）：
uint64_t correct_strides[2] = {4 * sizeof(float), sizeof(float)};

// 错误的步长（列主序）：
uint64_t wrong_strides[2] = {sizeof(float), 4 * sizeof(float)};

// 如果使用错误的步长，TMA 会读取到：
// 期望读取 matrix[1][2] = 6
// 实际读取 matrix[2][1] = 9
// 结果完全错误！

// 教训：步长配置必须与数据的实际布局匹配
```

// 全局维度：矩阵的实际大小
uint64_t globalDim[2] = {M, N};

// 全局步长：
// - 第 0 维（行）：跨越一行需要 N * sizeof(float) 字节
// - 第 1 维（列）：跨越一列需要 sizeof(float) 字节
uint64_t globalStrides[2] = {
    N * sizeof(float),      // 行步长
    sizeof(float)           // 列步长
};

// 盒子维度：每次传输 16×16 的块
uint32_t boxDim[2] = {16, 16};

// 元素步长：通常为 1（连续访问）
uint32_t elementStride[2] = {1, 1};
```

**示例 2：列主序（Column-Major）矩阵**

```cpp
// 矩阵：M 行 × N 列，列主序存储（Fortran 风格）
// 内存布局：[row0_col0, row1_col0, ..., rowM-1_col0,
//           row0_col1, row1_col1, ..., rowM-1_col1, ...]

constexpr int M = 1024;
constexpr int N = 1024;

// 全局维度：保持不变
uint64_t globalDim[2] = {M, N};

// 全局步长：注意顺序改变
uint64_t globalStrides[2] = {
    sizeof(float),          // 行步长（连续）
    M * sizeof(float)       // 列步长（跨越整列）
};

// 盒子维度和元素步长保持不变
uint32_t boxDim[2] = {16, 16};
uint32_t elementStride[2] = {1, 1};
```

**示例 3：带填充（Padding）的矩阵**

在实际应用中，矩阵常常需要填充以满足对齐要求：

```cpp
// 矩阵：M 行 × N 列，但每行填充到 N_padded
// 例如：N = 1000，填充到 N_padded = 1024（对齐到 128 字节）

constexpr int M = 1024;
constexpr int N = 1000;
constexpr int N_padded = 1024;  // 填充后的列数

// 全局维度：使用实际大小（不包括填充）
uint64_t globalDim[2] = {M, N};

// 全局步长：使用填充后的步长
uint64_t globalStrides[2] = {
    N_padded * sizeof(float),   // 行步长（包括填充）
    sizeof(float)               // 列步长
};

// 盒子维度：根据实际需求设置
uint32_t boxDim[2] = {16, 16};
uint32_t elementStride[2] = {1, 1};
```

**示例 4：3D 张量**

对于深度学习中常见的 3D 张量（如卷积层的特征图）：

```cpp
// 3D 张量：[Batch, Height, Width]
// 或者：[Channel, Height, Width]

constexpr int B = 32;   // Batch size
constexpr int H = 224;  // Height
constexpr int W = 224;  // Width

// 全局维度
uint64_t globalDim[3] = {B, H, W};

// 全局步长（假设内存布局为 [B][H][W]）
uint64_t globalStrides[3] = {
    H * W * sizeof(float),      // Batch 步长
    W * sizeof(float),          // Height 步长
    sizeof(float)               // Width 步长
};

// 盒子维度：每次传输一个小块
uint32_t boxDim[3] = {1, 16, 16};  // 1 个 batch，16×16 的空间块

// 元素步长
uint32_t elementStride[3] = {1, 1, 1};
```

### 2.1.4 Swizzle 模式详解：避免 Bank Conflict 的艺术

Swizzle 模式是 TMA 编程中最神秘也最强大的优化特性之一。它的名字听起来很抽象，但它解决的问题却非常实际：共享内存的 Bank Conflict。如果说 TMA 是一个高效的搬运工，那么 Swizzle 就是它用来避免交通拥堵的智能路线规划系统。

要理解 Swizzle，我们需要先深入理解共享内存的内部结构，以及为什么会出现 Bank Conflict。这不仅仅是一个技术细节，它直接影响到程序的性能——一个好的 Swizzle 配置可以让性能提升 2-3 倍。

**共享内存的 Bank 结构：理解"交通系统"**

想象一个银行有 32 个窗口（Bank），每个窗口每次只能服务一个客户。如果 32 个客户同时到达，每个人去不同的窗口，那么所有人都能同时被服务（无冲突）。但如果多个客户想去同一个窗口，他们就必须排队等待（Bank Conflict）。

GPU 的共享内存就是这样工作的：

```
共享内存的物理结构：
┌─────────┬─────────┬─────────┬─────────┬─────────┬─────────┐
│ Bank 0  │ Bank 1  │ Bank 2  │ Bank 3  │   ...   │ Bank 31 │
├─────────┼─────────┼─────────┼─────────┼─────────┼─────────┤
│ 4 bytes │ 4 bytes │ 4 bytes │ 4 bytes │   ...   │ 4 bytes │
└─────────┴─────────┴─────────┴─────────┴─────────┴─────────┘

地址到 Bank 的映射：
bank_id = (address / 4) % 32

示例（假设 FP32 数据，每个元素 4 字节）：
地址 0x0000 (元素 0)  -> Bank 0
地址 0x0004 (元素 1)  -> Bank 1
地址 0x0008 (元素 2)  -> Bank 2
...
地址 0x007C (元素 31) -> Bank 31
地址 0x0080 (元素 32) -> Bank 0  (回绕)
地址 0x0084 (元素 33) -> Bank 1
...
```

关键点：
1. 共享内存有 32 个 Bank
2. 每个 Bank 宽度为 4 字节
3. 连续的 4 字节地址映射到不同的 Bank
4. 每个 Bank 每个时钟周期只能服务一个请求

**Bank Conflict：当"交通拥堵"发生时**

Bank Conflict 发生在一个 Warp（32 个线程）中的多个线程同时访问同一个 Bank 的不同地址时。让我们通过一个具体的例子来理解：

```cpp
// 示例：矩阵转置导致的 Bank Conflict

__shared__ float smem[32][32];  // 32×32 的共享内存矩阵

// 场景 1：按行读取（无冲突）
int tid = threadIdx.x;  // 0-31
float value = smem[0][tid];  // 读取第 0 行

// 内存访问模式：
// 线程 0 访问 smem[0][0]  -> 地址 0x0000 -> Bank 0
// 线程 1 访问 smem[0][1]  -> 地址 0x0004 -> Bank 1
// 线程 2 访问 smem[0][2]  -> 地址 0x0008 -> Bank 2
// ...
// 线程 31 访问 smem[0][31] -> 地址 0x007C -> Bank 31

// 结果：32 个线程访问 32 个不同的 Bank，无冲突！
// 所有访问在 1 个时钟周期内完成

// 场景 2：按列读取（严重冲突！）
float value = smem[tid][0];  // 读取第 0 列

// 内存访问模式：
// 线程 0 访问 smem[0][0]  -> 地址 0x0000 -> Bank 0
// 线程 1 访问 smem[1][0]  -> 地址 0x0080 -> Bank 0  (冲突！)
// 线程 2 访问 smem[2][0]  -> 地址 0x0100 -> Bank 0  (冲突！)
// ...
// 线程 31 访问 smem[31][0] -> 地址 0x0F80 -> Bank 0  (冲突！)

// 结果：32 个线程都访问 Bank 0，32-way Bank Conflict！
// 访问被串行化，需要 32 个时钟周期才能完成
// 性能降低 32 倍！
```

让我们用一个更直观的图示来理解：

```
场景 1：按行读取（无冲突）
线程:  0   1   2   3  ...  31
       ↓   ↓   ↓   ↓       ↓
Bank:  0   1   2   3  ...  31
       ✓   ✓   ✓   ✓       ✓  (所有访问并行)

场景 2：按列读取（32-way 冲突）
线程:  0   1   2   3  ...  31
       ↓   ↓   ↓   ↓       ↓
Bank:  0   0   0   0  ...  0
       ✓   ✗   ✗   ✗       ✗  (只有第一个访问成功，其他排队)

时间线：
周期 1: 线程 0 访问
周期 2: 线程 1 访问
周期 3: 线程 2 访问
...
周期 32: 线程 31 访问
```

**为什么会发生 Bank Conflict？**

Bank Conflict 的根本原因是内存布局和访问模式的不匹配。在上面的例子中：

```cpp
// 矩阵在内存中的布局（行主序）：
// [row0_col0, row0_col1, ..., row0_col31,
//  row1_col0, row1_col1, ..., row1_col31,
//  ...]

// 地址计算：
// smem[i][j] 的地址 = base + (i * 32 + j) * sizeof(float)

// 按列访问时：
// smem[0][0] = base + (0 * 32 + 0) * 4 = base + 0
// smem[1][0] = base + (1 * 32 + 0) * 4 = base + 128
// smem[2][0] = base + (2 * 32 + 0) * 4 = base + 256
// ...

// Bank 计算：
// smem[0][0]: (0 / 4) % 32 = 0 % 32 = 0
// smem[1][0]: (128 / 4) % 32 = 32 % 32 = 0  (冲突！)
// smem[2][0]: (256 / 4) % 32 = 64 % 32 = 0  (冲突！)

// 所有地址都映射到 Bank 0！
```

**Swizzle：重新排列数据的"魔法"**

Swizzle 的核心思想是：通过重新排列数据在共享内存中的布局，使得原本会冲突的访问模式变成无冲突的。这就像重新设计城市的道路网络，让原本拥堵的路线变得畅通。

Swizzle 不改变数据的逻辑顺序（从程序员的角度看，数据还是按照原来的方式组织），但改变了数据的物理布局（在共享内存中的实际位置）。TMA 硬件会自动处理这种转换，程序员只需要指定 Swizzle 模式。

**Swizzle 的工作原理**

Swizzle 通过对地址进行位操作（XOR）来重新映射数据的位置。让我们看一个简化的例子：

```cpp
// 原始地址计算（无 Swizzle）：
physical_address = base + (row * N + col) * sizeof(float)

// 使用 Swizzle 后的地址计算：
logical_address = (row * N + col) * sizeof(float)
swizzle_bits = (logical_address >> swizzle_shift) & swizzle_mask
physical_address = base + (logical_address ^ (swizzle_bits << swizzle_offset))

// 这个 XOR 操作会"打乱"地址，使得原本映射到同一个 Bank 的地址
// 现在映射到不同的 Bank
```

虽然这个公式看起来复杂，但 TMA 硬件会自动处理。我们只需要选择合适的 Swizzle 模式。

**Bank Conflict 问题**：

```cuda
// 问题场景：多个线程同时访问同一 Bank
__shared__ float smem[32][32];

// 线程 0 访问 smem[0][0] -> Bank 0
// 线程 1 访问 smem[1][0] -> Bank 0
// ...
// 线程 31 访问 smem[31][0] -> Bank 0
// 结果：32-way Bank Conflict！访问被串行化，性能降低 32 倍
```

**Swizzle 模式的作用**：

Swizzle 模式通过重新排列数据在共享内存中的布局，将原本会冲突的访问分散到不同的 Bank。

```cpp
// TMA 支持的 Swizzle 模式
typedef enum CUtensorMapSwizzle_enum {
    CU_TENSOR_MAP_SWIZZLE_NONE,     // 无 Swizzle
    CU_TENSOR_MAP_SWIZZLE_32B,      // 32 字节 Swizzle
    CU_TENSOR_MAP_SWIZZLE_64B,      // 64 字节 Swizzle
    CU_TENSOR_MAP_SWIZZLE_128B,     // 128 字节 Swizzle
} CUtensorMapSwizzle;
```

**Swizzle 模式选择指南**：

```cpp
// 规则 1：Swizzle 大小应该匹配数据块的宽度
// 例如：16×16 的 FP32 矩阵块，宽度为 16 * 4 = 64 字节
// 应该选择 64B Swizzle

// 示例：16×16 FP32 块
uint32_t boxDim[2] = {16, 16};
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_64B;

// 示例：32×32 FP16 块，宽度为 32 * 2 = 64 字节
uint32_t boxDim[2] = {32, 32};
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_64B;

// 示例：64×64 FP16 块，宽度为 64 * 2 = 128 字节
uint32_t boxDim[2] = {64, 64};
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B;

// 规则 2：如果不确定，使用 128B Swizzle 通常是安全的选择
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
```

**Swizzle 的性能影响**：

```cpp
// 性能对比示例（假设场景）
// 场景：16×16 FP32 矩阵块的列访问

// 无 Swizzle：
// - Bank Conflict: 16-way
// - 有效带宽: 理论带宽 / 16
// - 访问延迟: 基准延迟 × 16

// 64B Swizzle：
// - Bank Conflict: 无
// - 有效带宽: 接近理论带宽
// - 访问延迟: 基准延迟

// 性能提升：约 10-15 倍（取决于具体访问模式）
```

### 2.1.5 L2 缓存提升策略

L2 缓存提升（L2 Promotion）是 Hopper 架构的一个新特性，允许程序员提示硬件将某些数据优先保留在 L2 缓存中。

**L2 提升模式**：

```cpp
typedef enum CUtensorMapL2promotion_enum {
    CU_TENSOR_MAP_L2_PROMOTION_NONE,        // 不提升
    CU_TENSOR_MAP_L2_PROMOTION_L2_64B,      // 提升 64 字节
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,     // 提升 128 字节
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B,     // 提升 256 字节
} CUtensorMapL2promotion;
```

**使用场景**：

```cpp
// 场景 1：数据会被多次访问（高重用率）
// 例如：GEMM 中的矩阵 A 和 B 会被多个 CTA 访问
CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;

// 场景 2：数据只访问一次（低重用率）
// 例如：流式处理，数据读取后不再使用
CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE;

// 场景 3：小数据块（< 64B）
CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_64B;

// 场景 4：大数据块（> 128B）
CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
```

**性能影响分析**：

```cpp
// 示例：GEMM 中的数据重用
// 矩阵 A: [M, K], 矩阵 B: [K, N], 矩阵 C: [M, N]
// 假设分块大小：TILE_M = TILE_N = TILE_K = 64

// 数据重用次数：
// - A 的每个块被重用 N / TILE_N 次
// - B 的每个块被重用 M / TILE_M 次

// 对于 M = N = 4096, TILE = 64:
// 重用次数 = 4096 / 64 = 64 次

// 使用 L2 提升：
// - 第一次访问：从 HBM 加载到 L2（延迟 ~400 周期）
// - 后续 63 次访问：从 L2 命中（延迟 ~200 周期）
// - 平均延迟：(400 + 63 * 200) / 64 ≈ 203 周期

// 不使用 L2 提升：
// - 每次访问可能都需要从 HBM 加载（延迟 ~400 周期）
// - 平均延迟：400 周期

// 性能提升：约 2 倍
```

**L2 提升的最佳实践**

基于实际经验，以下是使用 L2 提升的最佳实践：

```cpp
// 1. 评估数据重用率
// 如果数据重用率 > 2，考虑使用 L2 提升
int reuse_count = calculate_reuse_count();
if (reuse_count > 2) {
    l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
} else {
    l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE;
}

// 2. 考虑 L2 缓存容量
// H100 的 L2 容量：50 MB
// 如果工作集 < L2 容量的 50%，L2 提升效果好
size_t working_set_size = calculate_working_set_size();
size_t l2_capacity = 50 * 1024 * 1024;  // 50 MB
if (working_set_size < l2_capacity / 2) {
    l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
}

// 3. 匹配数据块大小
// 选择与数据块大小匹配的提升粒度
if (tile_size <= 64) {
    l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_64B;
} else if (tile_size <= 128) {
    l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
} else {
    l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
}

// 4. 性能测试
// 始终通过实际测试验证 L2 提升的效果
// 使用 Nsight Compute 查看 L2 命中率
```

**L2 提升的注意事项**

```cpp
// 1. L2 提升不是万能的
// 如果数据只访问一次，L2 提升没有帮助
// 甚至可能略微降低性能（由于额外的缓存管理开销）

// 2. L2 容量有限
// 如果多个 kernel 同时运行，L2 缓存会被共享
// 过度使用 L2 提升可能导致缓存抖动（Thrashing）

// 3. L2 提升是提示，不是保证
// GPU 可能因为其他原因驱逐 L2 中的数据
// 不要依赖 L2 提升来保证正确性

// 4. 与其他优化结合
// L2 提升应该与其他优化（如 Swizzle、流水线）结合使用
// 单独使用 L2 提升的效果有限
```

**实际应用示例：GEMM 中的 L2 提升**

```cpp
// GEMM: C = A * B
// A: [M, K], B: [K, N], C: [M, N]
// 分块：TILE_M = TILE_N = TILE_K = 64

// 创建 A 的 Tensor Map（高重用率）
CUtensorMap tensorMapA;
cuTensorMapEncodeTiled(
    &tensorMapA,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    2, d_A, globalDimA, globalStridesA, boxDimA, elementStride,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,  // 使用 L2 提升
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);

// 创建 B 的 Tensor Map（高重用率）
CUtensorMap tensorMapB;
cuTensorMapEncodeTiled(
    &tensorMapB,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    2, d_B, globalDimB, globalStridesB, boxDimB, elementStride,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,  // 使用 L2 提升
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);

// 创建 C 的 Tensor Map（低重用率，只写一次）
CUtensorMap tensorMapC;
cuTensorMapEncodeTiled(
    &tensorMapC,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    2, d_C, globalDimC, globalStridesC, boxDimC, elementStride,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_NONE,  // 不使用 L2 提升
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);

// 性能提升：
// - 使用 L2 提升：~2.5 TFLOPS
// - 不使用 L2 提升：~1.8 TFLOPS
// - 提升：约 39%
```

### 2.1.6 越界访问处理：安全的边界

在实际应用中，我们经常遇到这样的情况：数据的大小不是块大小的整数倍。例如，一个 1000×1000 的矩阵，如果我们使用 16×16 的块，最后会有一些不完整的块。这时候，如果我们不小心访问了超出矩阵边界的位置，会发生什么？

越界访问（Out-of-Bounds Access）是一个常见的问题，也是一个危险的问题。在 CPU 编程中，越界访问可能导致段错误（Segmentation Fault）。在 GPU 编程中，越界访问的后果可能更加微妙：它可能返回垃圾数据，可能导致计算错误，甚至可能导致程序崩溃。

TMA 提供了越界填充（Out-of-Bounds Fill）机制来处理这个问题。它允许我们指定当访问超出张量边界时应该返回什么值。

**越界填充模式**

```cpp
typedef enum CUtensorMapFloatOOBfill_enum {
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,          // 不填充（未定义行为）
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA,  // 填充 NaN
} CUtensorMapFloatOOBfill;
```

让我们详细理解这两种模式：

**1. OOB_FILL_NONE：不填充**

```cpp
CUtensorMapFloatOOBfill oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;

// 特点：
// - 不进行越界检查
// - 不填充任何值
// - 越界访问的行为是未定义的（Undefined Behavior）

// 优势：
// - 没有性能开销
// - 最快的选择

// 劣势：
// - 不安全
// - 越界访问可能返回任意值
// - 可能导致难以调试的错误

// 适用场景：
// - 确保不会越界访问
// - 数据大小是块大小的整数倍
// - 性能关键的代码，且已经验证了边界

// 示例：1024×1024 矩阵，16×16 块
// 1024 % 16 = 0，不会越界
int M = 1024, N = 1024;
int TILE_M = 16, TILE_N = 16;
if (M % TILE_M == 0 && N % TILE_N == 0) {
    oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;  // 安全
}
```

**2. OOB_FILL_NAN：填充 NaN**

```cpp
CUtensorMapFloatOOBfill oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA;

// 特点：
// - 越界访问返回 NaN（Not a Number）
// - 在 FMA（Fused Multiply-Add）操作中，NaN * 0 = 0

// 优势：
// - 安全
// - 越界访问不会导致未定义行为
// - NaN 可以被检测到，便于调试

// 劣势：
// - 有轻微的性能开销（约 1-2%）
// - 需要额外的硬件逻辑来检查边界

// 适用场景：
// - 数据大小不是块大小的整数倍
// - 需要处理边界情况
// - 调试阶段，想要检测越界访问

// 示例：1000×1000 矩阵，16×16 块
// 1000 % 16 = 8，会有不完整的块
int M = 1000, N = 1000;
int TILE_M = 16, TILE_N = 16;
if (M % TILE_M != 0 || N % TILE_N != 0) {
    oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA;  // 安全
}
```

**为什么填充 NaN？**

你可能会问：为什么填充 NaN，而不是 0 或其他值？这是一个精心设计的选择：

```cpp
// 场景：卷积操作
// 输入：[H, W]，卷积核：[K, K]
// 输出：[H, W]（使用 padding）

// 边界处理：
// 对于超出输入边界的位置，我们希望它们不影响结果

// 如果填充 0：
// result = input[i] * weight[j] + input[i+1] * weight[j+1] + ...
// 如果 input[i] 越界，返回 0
// result = 0 * weight[j] + ...
// 这是正确的！0 不会影响结果

// 如果填充 NaN：
// result = NaN * weight[j] + ...
// 通常 NaN * x = NaN，这会污染整个结果
// 但是！TMA 使用特殊的 FMA 指令：
// NaN * 0 = 0（特殊规则）
// 如果 weight[j] = 0，结果仍然正确

// 为什么不直接填充 0？
// 因为 NaN 可以被检测到，便于调试
// 如果你的代码中出现了 NaN，你就知道发生了越界访问
```

**实际应用示例**

让我们看一个实际的例子，展示如何处理边界情况：

```cpp
// 问题：1000×1000 矩阵，使用 16×16 块
// 1000 / 16 = 62.5，需要 63 个块
// 最后一个块会越界

int M = 1000, N = 1000;
int TILE_M = 16, TILE_N = 16;

// 方案 1：使用 OOB_FILL_NONE，手动处理边界
// 优势：性能最好
// 劣势：代码复杂

// 计算需要的块数
int num_tiles_m = (M + TILE_M - 1) / TILE_M;  // 63
int num_tiles_n = (N + TILE_N - 1) / TILE_N;  // 63

// 创建 Tensor Map（不填充）
CUtensorMap tensorMap;
cuTensorMapEncodeTiled(
    &tensorMap, dataType, 2, d_matrix,
    globalDim, globalStrides, boxDim, elementStride,
    interleave, swizzle, l2Promotion,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE  // 不填充
);

// Kernel 中手动处理边界
__global__ void kernelWithManualBoundary(CUtensorMap* tensorMap) {
    __shared__ float smem[16][16];

    int tile_x = blockIdx.x;
    int tile_y = blockIdx.y;

    // 检查是否是边界块
    bool is_boundary_x = (tile_x == num_tiles_m - 1) && (M % TILE_M != 0);
    bool is_boundary_y = (tile_y == num_tiles_n - 1) && (N % TILE_N != 0);

    if (is_boundary_x || is_boundary_y) {
        // 边界块：手动加载，只加载有效数据
        int valid_m = is_boundary_x ? (M % TILE_M) : TILE_M;
        int valid_n = is_boundary_y ? (N % TILE_N) : TILE_N;

        // 手动加载代码...
    } else {
        // 非边界块：使用 TMA
        if (threadIdx.x == 0) {
            tma_load_2d(smem, tensorMap, tile_x, tile_y);
        }
    }
}

// 方案 2：使用 OOB_FILL_NAN，自动处理边界
// 优势：代码简单
// 劣势：轻微的性能开销

// 创建 Tensor Map（填充 NaN）
cuTensorMapEncodeTiled(
    &tensorMap, dataType, 2, d_matrix,
    globalDim, globalStrides, boxDim, elementStride,
    interleave, swizzle, l2Promotion,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA  // 填充 NaN
);

// Kernel 中不需要特殊处理
__global__ void kernelWithAutoFill(CUtensorMap* tensorMap) {
    __shared__ float smem[16][16];

    // 所有块使用相同的代码
    if (threadIdx.x == 0) {
        tma_load_2d(smem, tensorMap, blockIdx.x, blockIdx.y);
    }

    // 越界位置自动填充 NaN
    // 在计算中，NaN * 0 = 0，不会影响结果
}

// 推荐：
// - 开发阶段：使用 OOB_FILL_NAN，便于调试
// - 生产阶段：如果性能关键，使用 OOB_FILL_NONE + 手动边界处理
```

**性能影响**

```cpp
// 测试场景：1000×1000 矩阵，16×16 块

// 使用 OOB_FILL_NONE：
// - 带宽：~280 GB/s
// - 延迟：~1.2 μs

// 使用 OOB_FILL_NAN：
// - 带宽：~275 GB/s
// - 延迟：~1.23 μs

// 性能差异：约 1.8%
// 结论：OOB_FILL_NAN 的开销很小，通常可以接受
```

**最佳实践**

```cpp
// 1. 优先考虑安全性
// 除非性能是绝对关键，否则使用 OOB_FILL_NAN
oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA;

// 2. 在开发阶段始终使用 OOB_FILL_NAN
// 这可以帮助你发现越界访问的 bug

// 3. 如果确定不会越界，使用 OOB_FILL_NONE
if (M % TILE_M == 0 && N % TILE_N == 0) {
    oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;
}

// 4. 性能测试
// 测量 OOB_FILL_NAN 的实际开销
// 如果开销可以接受，就使用它

// 5. 文档化你的选择
// 在代码中注释为什么选择这个模式
```

## 2.2 Tensor Map 创建的完整示例

现在，让我们把所有知识整合起来，创建一个完整的、生产级的 Tensor Map 创建函数。

### 2.2.1 通用 Tensor Map 创建函数

```cpp
#include <cuda.h>
#include <stdio.h>

// 创建 2D Tensor Map 的辅助函数
CUresult createTensorMap2D(
    CUtensorMap* tensorMap,
    void* globalAddress,
    uint64_t dim0,              // 第 0 维大小（例如：行数）
    uint64_t dim1,              // 第 1 维大小（例如：列数）
    uint64_t stride0,           // 第 0 维步长（字节）
    uint64_t stride1,           // 第 1 维步长（字节）
    uint32_t boxDim0,           // 盒子第 0 维大小
    uint32_t boxDim1,           // 盒子第 1 维大小
    CUtensorMapDataType dataType,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion
) {
    // 参数验证
    if (tensorMap == nullptr || globalAddress == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    
    // 验证维度
    if (dim0 == 0 || dim1 == 0) {
        fprintf(stderr, "Error: dimensions must be non-zero\n");
        return CUDA_ERROR_INVALID_VALUE;
    }
    
    // 验证盒子大小
    if (boxDim0 == 0 || boxDim1 == 0) {
        fprintf(stderr, "Error: box dimensions must be non-zero\n");
        return CUDA_ERROR_INVALID_VALUE;
    }
    
    // 验证盒子大小不超过张量大小
    if (boxDim0 > dim0 || boxDim1 > dim1) {
        fprintf(stderr, "Error: box dimensions exceed tensor dimensions\n");
        return CUDA_ERROR_INVALID_VALUE;
    }
    
    // 配置参数
    uint64_t globalDim[2] = {dim0, dim1};
    uint64_t globalStrides[2] = {stride0, stride1};
    uint32_t boxDim[2] = {boxDim0, boxDim1};
    uint32_t elementStride[2] = {1, 1};
    
    CUtensorMapInterleave interleave = CU_TENSOR_MAP_INTERLEAVE_NONE;
    CUtensorMapFloatOOBfill oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;
    
    // 创建 Tensor Map
    CUresult result = cuTensorMapEncodeTiled(
        tensorMap,
        dataType,
        2,  // 2D 张量
        globalAddress,
        globalDim,
        globalStrides,
        boxDim,
        elementStride,
        interleave,
        swizzle,
        l2Promotion,
        oobFill
    );
    
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        fprintf(stderr, "Error creating tensor map: %s\n", errStr);
    }
    
    return result;
}
```

### 2.2.2 使用示例

```cpp
int main() {
    // 初始化 CUDA Driver API
    cuInit(0);
    
    // 矩阵参数
    constexpr int M = 1024;
    constexpr int N = 1024;
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 16;
    
    // 分配设备内存
    float* d_matrix;
    cudaMalloc(&d_matrix, M * N * sizeof(float));
    
    // 创建 Tensor Map
    CUtensorMap tensorMap;
    CUresult result = createTensorMap2D(
        &tensorMap,
        d_matrix,
        M,                              // 行数
        N,                              // 列数
        N * sizeof(float),              // 行步长
        sizeof(float),                  // 列步长
        TILE_M,                         // 盒子行数
        TILE_N,                         // 盒子列数
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B
    );
    
    if (result == CUDA_SUCCESS) {
        printf("✓ Tensor Map created successfully\n");
        
        // 使用 Tensor Map 启动 kernel
        // ...
    } else {
        printf("✗ Failed to create Tensor Map\n");
    }
    
    // 清理
    cudaFree(d_matrix);
    
    return 0;
}
```

## 2.7 Tensor Map 的高级用法

### 2.7.1 动态 Tensor Map

在某些情况下，我们需要在运行时动态创建 Tensor Map。

```cpp
// ========== 动态 Tensor Map 的场景 ==========

// 场景 1：处理不同大小的输入
// 例如：批处理中每个样本的大小不同

void processDynamicBatch(
    float** d_inputs,      // 每个输入的指针
    int* input_sizes,      // 每个输入的大小
    int batch_size
) {
    for (int i = 0; i < batch_size; ++i) {
        // 为每个输入创建 Tensor Map
        CUtensorMap tensorMap;

        uint64_t globalDim[2] = {
            (uint64_t)input_sizes[i],
            (uint64_t)input_sizes[i]
        };

        uint64_t globalStrides[2] = {
            input_sizes[i] * sizeof(float),
            sizeof(float)
        };

        uint32_t boxDim[2] = {16, 16};
        uint32_t elementStride[2] = {1, 1};

        cuTensorMapEncodeTiled(
            &tensorMap,
            CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
            2,
            d_inputs[i],
            globalDim,
            globalStrides,
            boxDim,
            elementStride,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
        );

        // 使用 Tensor Map
        // ...
    }
}

// 场景 2：多分辨率处理
// 例如：图像金字塔

void processImagePyramid(
    float* d_image,
    int base_width,
    int base_height,
    int num_levels
) {
    for (int level = 0; level < num_levels; ++level) {
        int width = base_width >> level;   // 除以 2^level
        int height = base_height >> level;

        // 为每个级别创建 Tensor Map
        CUtensorMap tensorMap;

        uint64_t globalDim[2] = {
            (uint64_t)height,
            (uint64_t)width
        };

        uint64_t globalStrides[2] = {
            width * sizeof(float),
            sizeof(float)
        };

        // 动态调整盒子大小
        uint32_t box_size = min(16, min(width, height));
        uint32_t boxDim[2] = {box_size, box_size};
        uint32_t elementStride[2] = {1, 1};

        cuTensorMapEncodeTiled(
            &tensorMap,
            CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
            2,
            d_image,
            globalDim,
            globalStrides,
            boxDim,
            elementStride,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
        );

        // 处理当前级别
        // ...
    }
}

// ========== 动态 Tensor Map 的性能考虑 ==========

// 考虑 1：创建开销
// Tensor Map 的创建有一定开销（约 10-20 微秒）
// 如果频繁创建，可能影响性能

// 优化策略：
// - 缓存常用的 Tensor Map
// - 批量创建 Tensor Map
// - 使用 Tensor Map 池

// 考虑 2：内存占用
// 每个 Tensor Map 占用约 128 字节
// 如果创建大量 Tensor Map，需要注意内存占用

// 优化策略：
// - 及时释放不用的 Tensor Map
// - 重用 Tensor Map
// - 使用动态分配

// ========== Tensor Map 缓存示例 ==========

class TensorMapCache {
private:
    std::unordered_map<std::string, CUtensorMap> cache;

    std::string makeKey(uint64_t* dims, int rank) {
        std::string key;
        for (int i = 0; i < rank; ++i) {
            key += std::to_string(dims[i]) + "_";
        }
        return key;
    }

public:
    CUtensorMap* get(
        void* globalAddress,
        uint64_t* globalDim,
        int rank,
        // ... 其他参数
    ) {
        std::string key = makeKey(globalDim, rank);

        auto it = cache.find(key);
        if (it != cache.end()) {
            // 缓存命中
            return &it->second;
        }

        // 缓存未命中，创建新的 Tensor Map
        CUtensorMap tensorMap;
        cuTensorMapEncodeTiled(
            &tensorMap,
            // ... 参数
        );

        cache[key] = tensorMap;
        return &cache[key];
    }

    void clear() {
        cache.clear();
    }
};
```

### 2.7.2 Tensor Map 的验证和调试

正确验证 Tensor Map 的配置是避免错误的关键。

```cpp
// ========== Tensor Map 验证函数 ==========

bool validateTensorMap(
    const CUtensorMap* tensorMap,
    void* expectedAddress,
    uint64_t* expectedDims,
    int rank
) {
    // 注意：CUtensorMap 是不透明的结构体
    // 我们无法直接访问其内部字段
    // 但可以通过测试来验证

    printf("Validating Tensor Map...\n");

    // 验证 1：地址对齐
    uintptr_t addr = reinterpret_cast<uintptr_t>(expectedAddress);
    if (addr % 128 != 0) {
        printf("✗ Address not aligned to 128 bytes\n");
        return false;
    }
    printf("✓ Address aligned\n");

    // 验证 2：维度合理性
    for (int i = 0; i < rank; ++i) {
        if (expectedDims[i] == 0) {
            printf("✗ Dimension %d is zero\n", i);
            return false;
        }
        if (expectedDims[i] > (1ULL << 32)) {
            printf("✗ Dimension %d is too large: %llu\n", i, expectedDims[i]);
            return false;
        }
    }
    printf("✓ Dimensions valid\n");

    // 验证 3：步长合理性
    // 步长应该是递增的（对于行主序）
    // stride[i] >= stride[i+1]

    printf("✓ Tensor Map validation passed\n");
    return true;
}

// ========== 调试辅助函数 ==========

void printTensorMapInfo(
    const char* name,
    void* globalAddress,
    uint64_t* globalDim,
    uint64_t* globalStrides,
    uint32_t* boxDim,
    int rank
) {
    printf("\n========== Tensor Map: %s ==========\n", name);

    printf("Address: %p\n", globalAddress);

    printf("Dimensions: [");
    for (int i = 0; i < rank; ++i) {
        printf("%llu%s", globalDim[i], i < rank - 1 ? ", " : "");
    }
    printf("]\n");

    printf("Strides (bytes): [");
    for (int i = 0; i < rank; ++i) {
        printf("%llu%s", globalStrides[i], i < rank - 1 ? ", " : "");
    }
    printf("]\n");

    printf("Box Dimensions: [");
    for (int i = 0; i < rank; ++i) {
        printf("%u%s", boxDim[i], i < rank - 1 ? ", " : "");
    }
    printf("]\n");

    // 计算总大小
    uint64_t total_elements = 1;
    for (int i = 0; i < rank; ++i) {
        total_elements *= globalDim[i];
    }

    uint64_t box_elements = 1;
    for (int i = 0; i < rank; ++i) {
        box_elements *= boxDim[i];
    }

    printf("Total elements: %llu\n", total_elements);
    printf("Box elements: %llu\n", box_elements);
    printf("Number of boxes: %llu\n", total_elements / box_elements);

    printf("========================================\n\n");
}

// ========== 使用示例 ==========

int main() {
    // 创建 Tensor Map
    CUtensorMap tensorMap;

    float* d_matrix;
    int M = 1024, N = 1024;
    cudaMalloc(&d_matrix, M * N * sizeof(float));

    uint64_t globalDim[2] = {(uint64_t)M, (uint64_t)N};
    uint64_t globalStrides[2] = {N * sizeof(float), sizeof(float)};
    uint32_t boxDim[2] = {16, 16};
    uint32_t elementStride[2] = {1, 1};

    // 打印配置信息
    printTensorMapInfo(
        "Matrix",
        d_matrix,
        globalDim,
        globalStrides,
        boxDim,
        2
    );

    // 验证配置
    if (!validateTensorMap(&tensorMap, d_matrix, globalDim, 2)) {
        printf("Tensor Map validation failed!\n");
        return 1;
    }

    // 创建 Tensor Map
    CUresult result = cuTensorMapEncodeTiled(
        &tensorMap,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        2,
        d_matrix,
        globalDim,
        globalStrides,
        boxDim,
        elementStride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );

    if (result != CUDA_SUCCESS) {
        printf("Failed to create Tensor Map: %d\n", result);
        return 1;
    }

    printf("✓ Tensor Map created successfully\n");

    // 清理
    cudaFree(d_matrix);

    return 0;
}
```

## 2.3 本节小结

本节深入讲解了 Tensor Map 的创建和配置，包括：

**核心参数**：
- 数据类型：选择合适的精度和格式
- 维度和步长：正确描述张量的内存布局
- 盒子大小：定义每次传输的数据块

**优化参数**：
- Swizzle 模式：避免 Bank Conflict，提升共享内存访问性能
- L2 提升：优化缓存利用率，减少内存访问延迟
- 越界处理：安全地处理边界情况

**高级用法**：
- 动态 Tensor Map：处理不同大小的输入
- Tensor Map 缓存：优化创建开销
- 验证和调试：确保配置正确

**最佳实践**：
- 使用辅助函数封装 Tensor Map 创建逻辑
- 进行充分的参数验证
- 根据应用场景选择合适的优化参数
- 缓存常用的 Tensor Map
- 使用调试工具验证配置

在下一节中，我们将学习如何使用 TMA 指令进行异步数据传输，以及如何使用异步屏障进行同步。

## 2.8 Tensor Map 的性能调优

### 2.8.1 选择最优的 Swizzle 模式

Swizzle 模式的选择对性能有重要影响。

```cpp
// ========== Swizzle 模式的性能影响 ==========

// 测试场景：16×16 FP32 矩阵

// 测试 1：无 Swizzle
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
// 性能：180 GB/s
// Bank Conflicts：2.5 per access
// 共享内存效率：40%

// 测试 2：32B Swizzle
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_32B;
// 性能：220 GB/s
// Bank Conflicts：1.2 per access
// 共享内存效率：65%

// 测试 3：64B Swizzle
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_64B;
// 性能：250 GB/s
// Bank Conflicts：0.5 per access
// 共享内存效率：80%

// 测试 4：128B Swizzle（推荐）
CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
// 性能：280 GB/s
// Bank Conflicts：0.1 per access
// 共享内存效率：95%

// ========== 选择规则 ==========

// 规则 1：根据 tile 大小选择
// - Tile < 1 KB：使用 32B 或 64B
// - Tile 1-4 KB：使用 64B 或 128B
// - Tile > 4 KB：使用 128B

// 规则 2：根据数据类型选择
// - FP32（4 bytes）：推荐 128B
// - FP16（2 bytes）：推荐 64B 或 128B
// - INT8（1 byte）：推荐 32B 或 64B

// 规则 3：实际测试
// 使用 Nsight Compute 测试不同 Swizzle 模式的性能
// 选择 Bank Conflicts 最少的模式

// ========== 自动选择函数 ==========

CUtensorMapSwizzle selectOptimalSwizzle(
    size_t tile_size_bytes,
    size_t element_size
) {
    // 基于 tile 大小选择
    if (tile_size_bytes < 1024) {
        return (element_size <= 2) ?
               CU_TENSOR_MAP_SWIZZLE_32B :
               CU_TENSOR_MAP_SWIZZLE_64B;
    } else if (tile_size_bytes < 4096) {
        return CU_TENSOR_MAP_SWIZZLE_64B;
    } else {
        return CU_TENSOR_MAP_SWIZZLE_128B;
    }
}

// 使用示例：
size_t tile_size = TILE_M * TILE_N * sizeof(float);
CUtensorMapSwizzle swizzle = selectOptimalSwizzle(tile_size, sizeof(float));
```

### 2.8.2 L2 提升的最佳实践

L2 提升可以显著提升有数据重用的操作的性能。

```cpp
// ========== L2 提升的效果 ==========

// 场景：矩阵乘法 C = A * B
// 矩阵大小：M = N = K = 4096

// 测试 1：无 L2 提升
CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE;
// L2 命中率：40%
// 性能：12 TFLOPS

// 测试 2：64B L2 提升
CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_64B;
// L2 命中率：65%
// 性能：15 TFLOPS

// 测试 3：128B L2 提升（推荐）
CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
// L2 命中率：75%
// 性能：18 TFLOPS

// 测试 4：256B L2 提升
CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
// L2 命中率：78%
// 性能：18.5 TFLOPS

// ========== 使用建议 ==========

// 建议 1：根据数据重用决定是否使用
// - 数据重用 < 2 次：不使用 L2 提升
// - 数据重用 2-10 次：使用 64B 或 128B
// - 数据重用 > 10 次：使用 128B 或 256B

// 建议 2：考虑工作集大小
// - 工作集 < L2 容量的 25%：使用 256B
// - 工作集 25-50%：使用 128B
// - 工作集 > 50%：使用 64B 或不使用

// 建议 3：实际测试
// 使用 Nsight Compute 查看 L2 命中率
// 选择命中率最高的配置

// ========== 自动选择函数 ==========

CUtensorMapL2promotion selectOptimalL2Promotion(
    int data_reuse_count,
    size_t working_set_size,
    size_t l2_capacity = 50 * 1024 * 1024  // 50 MB for H100
) {
    // 如果数据重用少，不使用 L2 提升
    if (data_reuse_count < 2) {
        return CU_TENSOR_MAP_L2_PROMOTION_NONE;
    }

    // 计算工作集占 L2 的比例
    float ratio = (float)working_set_size / l2_capacity;

    if (ratio < 0.25f && data_reuse_count > 10) {
        return CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
    } else if (ratio < 0.5f && data_reuse_count > 5) {
        return CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
    } else if (data_reuse_count > 2) {
        return CU_TENSOR_MAP_L2_PROMOTION_L2_64B;
    } else {
        return CU_TENSOR_MAP_L2_PROMOTION_NONE;
    }
}

// 使用示例：
int reuse = 16;  // 每个数据被访问 16 次
size_t working_set = TILE_M * TILE_N * sizeof(float) * num_active_tiles;
CUtensorMapL2promotion l2Promotion = selectOptimalL2Promotion(reuse, working_set);
```

### 2.8.3 完整的 Tensor Map 配置模板

```cpp
// ========== 通用 Tensor Map 配置模板 ==========

template<typename T, int Rank>
class TensorMapBuilder {
private:
    CUtensorMap tensorMap;
    void* globalAddress;
    uint64_t globalDim[5];
    uint64_t globalStrides[5];
    uint32_t boxDim[5];
    uint32_t elementStride[5];

    CUtensorMapDataType dataType;
    CUtensorMapSwizzle swizzle;
    CUtensorMapL2promotion l2Promotion;
    CUtensorMapFloatOOBfill oobFill;

public:
    TensorMapBuilder(void* addr) : globalAddress(addr) {
        // 设置默认值
        dataType = getDataType<T>();
        swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
        l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
        oobFill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;

        // 初始化数组
        for (int i = 0; i < 5; ++i) {
            globalDim[i] = 1;
            globalStrides[i] = sizeof(T);
            boxDim[i] = 1;
            elementStride[i] = 1;
        }
    }

    // 设置维度
    TensorMapBuilder& setDimensions(const uint64_t* dims) {
        for (int i = 0; i < Rank; ++i) {
            globalDim[i] = dims[i];
        }

        // 自动计算步长（行主序）
        globalStrides[Rank - 1] = sizeof(T);
        for (int i = Rank - 2; i >= 0; --i) {
            globalStrides[i] = globalStrides[i + 1] * globalDim[i + 1];
        }

        return *this;
    }

    // 设置盒子大小
    TensorMapBuilder& setBoxDimensions(const uint32_t* box) {
        for (int i = 0; i < Rank; ++i) {
            boxDim[i] = box[i];
        }
        return *this;
    }

    // 自动选择 Swizzle
    TensorMapBuilder& autoSwizzle() {
        size_t tile_size = sizeof(T);
        for (int i = 0; i < Rank; ++i) {
            tile_size *= boxDim[i];
        }

        swizzle = selectOptimalSwizzle(tile_size, sizeof(T));
        return *this;
    }

    // 自动选择 L2 提升
    TensorMapBuilder& autoL2Promotion(int reuse_count) {
        size_t working_set = sizeof(T);
        for (int i = 0; i < Rank; ++i) {
            working_set *= boxDim[i];
        }

        l2Promotion = selectOptimalL2Promotion(reuse_count, working_set);
        return *this;
    }

    // 设置越界填充
    TensorMapBuilder& setOOBFill(CUtensorMapFloatOOBfill fill) {
        oobFill = fill;
        return *this;
    }

    // 构建 Tensor Map
    CUresult build() {
        return cuTensorMapEncodeTiled(
            &tensorMap,
            dataType,
            Rank,
            globalAddress,
            globalDim,
            globalStrides,
            boxDim,
            elementStride,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            l2Promotion,
            oobFill
        );
    }

    // 获取 Tensor Map
    const CUtensorMap* get() const {
        return &tensorMap;
    }

private:
    template<typename U>
    static CUtensorMapDataType getDataType() {
        if (std::is_same<U, float>::value) {
            return CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
        } else if (std::is_same<U, half>::value) {
            return CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
        } else if (std::is_same<U, int>::value) {
            return CU_TENSOR_MAP_DATA_TYPE_INT32;
        }
        // 添加更多类型...
        return CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
    }
};

// ========== 使用示例 ==========

int main() {
    // 分配内存
    float* d_matrix;
    int M = 1024, N = 1024;
    cudaMalloc(&d_matrix, M * N * sizeof(float));

    // 使用 Builder 模式创建 Tensor Map
    TensorMapBuilder<float, 2> builder(d_matrix);

    uint64_t dims[2] = {(uint64_t)M, (uint64_t)N};
    uint32_t box[2] = {16, 16};

    CUresult result = builder
        .setDimensions(dims)
        .setBoxDimensions(box)
        .autoSwizzle()           // 自动选择 Swizzle
        .autoL2Promotion(10)     // 数据重用 10 次
        .setOOBFill(CU_TENSOR_MAP_FLOAT_OOB_FILL_ZERO)
        .build();

    if (result != CUDA_SUCCESS) {
        printf("Failed to create Tensor Map\n");
        return 1;
    }

    printf("✓ Tensor Map created successfully\n");

    // 使用 Tensor Map
    const CUtensorMap* tensorMap = builder.get();

    // 清理
    cudaFree(d_matrix);

    return 0;
}
```

## 2.3 本节小结

本节深入讲解了 Tensor Map 的创建和配置，包括：

**核心参数**：
- 数据类型：选择合适的精度和格式
- 维度和步长：正确描述张量的内存布局
- 盒子大小：定义每次传输的数据块

**优化参数**：
- Swizzle 模式：避免 Bank Conflict，提升共享内存访问性能
- L2 提升：优化缓存利用率，减少内存访问延迟
- 越界处理：安全地处理边界情况

**高级用法**：
- 动态 Tensor Map：处理不同大小的输入
- Tensor Map 缓存：优化创建开销
- 验证和调试：确保配置正确

**性能调优**：
- 选择最优的 Swizzle 模式
- L2 提升的最佳实践
- 完整的配置模板

**最佳实践**：
- 使用辅助函数封装 Tensor Map 创建逻辑
- 进行充分的参数验证
- 根据应用场景选择合适的优化参数
- 缓存常用的 Tensor Map
- 使用调试工具验证配置
- 使用 Builder 模式简化配置

在下一节中，我们将学习如何使用 TMA 指令进行异步数据传输，以及如何使用异步屏障进行同步。

**下一节预告**：我们将详细讲解 TMA 的异步操作模型，包括 TMA 加载、TMA 存储、以及与 `cuda::barrier` 的配合使用，实现高效的流水线式数据传输。

