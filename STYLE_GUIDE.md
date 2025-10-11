# GPU 高性能编程电子书 - 写作风格指南

> 本文档定义了电子书的写作风格、格式规范和最佳实践。所有作者（包括 remote agents）必须严格遵循本指南。

---

## 目录

1. [语言与风格](#语言与风格)
2. [文档结构](#文档结构)
3. [代码规范](#代码规范)
4. [图表规范](#图表规范)
5. [引用与参考](#引用与参考)
6. [格式规范](#格式规范)
7. [常见错误](#常见错误)

---

## 语言与风格

### 基本原则

1. **清晰简洁**
   - 使用简单直接的语言
   - 避免冗长复杂的句子
   - 一个句子表达一个主要观点

2. **技术准确**
   - 所有技术术语必须准确
   - 引用权威来源
   - 避免模糊或不确定的表述

3. **教学导向**
   - 面向学习者，不是专家论文
   - 从已知到未知，循序渐进
   - 提供充分的解释和示例

### 语言使用

#### 主要语言：简体中文

```markdown
✅ 正确：
GPU 使用 SIMT（Single Instruction, Multiple Threads）执行模型，
这意味着一个线程束（Warp）中的 32 个线程同时执行相同的指令。

❌ 错误：
GPU uses SIMT execution model...（不要使用英文）
```

#### 术语处理

**首次出现**：中英文对照
```markdown
✅ 正确：
线程块簇（Thread Block Cluster）是 Hopper 架构引入的新特性。

❌ 错误：
Thread Block Cluster 是 Hopper 架构引入的新特性。
```

**后续使用**：使用中文
```markdown
✅ 正确：
每个线程块簇最多可以包含 8 个 CTA。

❌ 错误：
每个 Thread Block Cluster 最多可以包含 8 个 CTA。
```

**专有名词**：保持英文
```markdown
✅ 正确：
NVIDIA Hopper H100 GPU
CUDA Toolkit 12.3
CuTe DSL

❌ 错误：
英伟达霍珀 H100 GPU
```

#### 代码注释：英文

```cuda
✅ 正确：
// Calculate global thread ID
int idx = blockIdx.x * blockDim.x + threadIdx.x;

❌ 错误：
// 计算全局线程 ID
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

### 写作风格

#### 使用主动语态

```markdown
✅ 正确：
TMA 将数据从全局内存传输到共享内存。

❌ 错误：
数据被 TMA 从全局内存传输到共享内存。
```

#### 使用现在时

```markdown
✅ 正确：
Hopper 架构引入了 TMA 单元。

❌ 错误：
Hopper 架构引入了 TMA 单元。（这个例子实际上是对的）
```

#### 避免第一人称

```markdown
✅ 正确：
本章将介绍 GPU 的内存层次结构。

❌ 错误：
我们将介绍 GPU 的内存层次结构。
```

**例外**：在示例说明中可以使用 "我们"
```markdown
✅ 可接受：
让我们看一个简单的例子...
```

---

## 文档结构

### 章节结构

每章必须包含以下部分：

```markdown
# Chapter XX: 章节标题

## 本章概述

[200-300 字的概述]

### 学习目标

- 目标 1
- 目标 2
- 目标 3

### 前置知识

- 需要了解的概念
- 依赖的章节

---

## 核心内容

### Section 1: 第一个主题

#### 1.1 子主题

内容...

#### 1.2 子主题

内容...

### Section 2: 第二个主题

...

---

## 实践练习（可选）

### 练习 1: 标题

**难度**：⭐⭐☆☆☆

**目标**：...

**任务**：...

**提示**：...

---

## 本章小结

[200-300 字的总结]

### 关键要点

- 要点 1
- 要点 2
- 要点 3

### 下一步

下一章将介绍...

---

## 参考资料

1. [文档名称](URL)
2. [文档名称](URL)

---

## 延伸阅读

- [可选资源 1](URL)
- [可选资源 2](URL)
```

### 标题层级

- **H1 (`#`)**：章节标题（每章只有一个）
- **H2 (`##`)**：主要部分（概述、核心内容、小结等）
- **H3 (`###`)**：Section 级别
- **H4 (`####`)**：Subsection 级别
- **H5 (`#####`)**：更细的划分（谨慎使用）

**不要跳级**：
```markdown
❌ 错误：
## Section
##### Subsection（跳过了 H3 和 H4）

✅ 正确：
## Section
### Subsection
#### Sub-subsection
```

---

## 代码规范

### 代码块格式

#### 完整示例（带文件名和说明）

````markdown
```cuda
// File: vector_add.cu
// Description: Simple vector addition kernel
// Chapter: 02 - CUDA Quick Start

#include <cuda_runtime.h>
#include <stdio.h>

__global__ void vectorAdd(float* A, float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

int main() {
    // Implementation...
    return 0;
}
```
````

#### 代码片段（展示特定概念）

````markdown
```cuda
// Calculate 2D thread index
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;
int idx = y * width + x;
```
````

### 代码注释规范

1. **关键行必须注释**
```cuda
✅ 正确：
// Calculate global thread ID
int idx = blockIdx.x * blockDim.x + threadIdx.x;

// Boundary check
if (idx < N) {
    // Perform computation
    output[idx] = input[idx] * 2.0f;
}
```

2. **复杂逻辑需要解释**
```cuda
✅ 正确：
// Use double buffering to overlap computation and memory transfer
// Buffer 0: compute while loading buffer 1
// Buffer 1: compute while loading buffer 0
for (int i = 0; i < iterations; i++) {
    int read_buf = i % 2;
    int write_buf = 1 - read_buf;
    // ...
}
```

3. **避免无意义的注释**
```cuda
❌ 错误：
int x = 5;  // Set x to 5
```

### 代码风格

遵循 **Google C++ Style Guide** 的主要原则：

1. **缩进**：4 个空格（不使用 Tab）
2. **命名**：
   - 变量：`snake_case`（如 `thread_id`）
   - 函数：`camelCase` 或 `snake_case`（保持一致）
   - 常量：`UPPER_CASE`（如 `MAX_THREADS`）
   - 类型：`PascalCase`（如 `TensorMap`）

3. **行宽**：不超过 100 字符

### 错误处理

所有 CUDA 代码必须包含错误检查：

```cuda
✅ 正确：
cudaError_t err = cudaMalloc(&d_data, size);
if (err != cudaSuccess) {
    fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(err));
    return -1;
}

// Or use a macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

CUDA_CHECK(cudaMalloc(&d_data, size));
```

---

## 图表规范

### 架构图

**工具**：Mermaid、draw.io、或专业绘图工具

**要求**：
- 清晰标注各个组件
- 使用统一的配色方案
- 包含图例（如需要）
- 提供高分辨率版本

**示例**：

```mermaid
graph TB
    subgraph GPU
        SM1[SM 0]
        SM2[SM 1]
        SM3[SM ...]
        L2[L2 Cache]
        HBM[HBM Memory]
    end
    
    SM1 --> L2
    SM2 --> L2
    SM3 --> L2
    L2 --> HBM
```

### 流程图

**工具**：Mermaid

**方向**：从上到下或从左到右

```mermaid
flowchart TD
    A[开始] --> B{条件判断}
    B -->|是| C[操作 1]
    B -->|否| D[操作 2]
    C --> E[结束]
    D --> E
```

### 内存布局图

使用 ASCII art 或图片：

```
Global Memory (HBM)
┌─────────────────────────────────────┐
│  Thread 0  Thread 1  ...  Thread 31 │  <- Warp 0
│  [  0  ]   [  1  ]        [ 31  ]   │
│  [  4B ]   [  4B ]        [  4B ]   │
└─────────────────────────────────────┘
     ↓          ↓              ↓
  Coalesced into 1 transaction (128B)
```

### 性能图表

**工具**：matplotlib、gnuplot

**要求**：
- 清晰的坐标轴标签
- 图例
- 数据来源说明

---

## 引用与参考

### 文献引用

**格式**：
```markdown
根据 CUDA C++ Programming Guide [1]，线程块的最大大小为 1024 个线程。

---

## 参考资料

1. NVIDIA. "CUDA C++ Programming Guide". 
   https://docs.nvidia.com/cuda/cuda-c-programming-guide/
```

### 交叉引用

**章节引用**：
```markdown
关于内存层次结构的详细信息，请参见 **Chapter 05: 内存层次结构**。
```

**小节引用**：
```markdown
如 **Chapter 04, Section 4.2** 所述，Warp 是 GPU 调度的基本单位。
```

**代码引用**：
```markdown
参考 **代码清单 5-1** 中的共享内存使用示例。
```

---

## 格式规范

### 强调

- **粗体**：重要概念、术语
- *斜体*：轻微强调、引入新概念
- `代码格式`：代码、命令、文件名

```markdown
✅ 正确：
**线程束（Warp）** 是 GPU 调度的基本单位，包含 *32 个线程*。
使用 `nvcc` 编译 CUDA 程序。

❌ 错误：
线程束（Warp）是 GPU 调度的基本单位，包含 32 个线程。
使用 nvcc 编译 CUDA 程序。
```

### 列表

**无序列表**：使用 `-`
```markdown
- 项目 1
- 项目 2
  - 子项目 2.1
  - 子项目 2.2
```

**有序列表**：使用数字
```markdown
1. 第一步
2. 第二步
3. 第三步
```

### 表格

使用 Markdown 表格，保持对齐：

```markdown
| 架构 | 计算能力 | Tensor Core | 发布年份 |
|------|---------|------------|---------|
| Volta | 7.0 | 第 1 代 | 2017 |
| Ampere | 8.0 | 第 3 代 | 2020 |
| Hopper | 9.0 | 第 4 代 | 2022 |
```

### 提示框

使用 Markdown 引用块：

```markdown
> **💡 提示**：使用 `cudaDeviceSynchronize()` 确保 kernel 执行完成。

> **⚠️ 注意**：未检查 CUDA 错误可能导致难以调试的问题。

> **📌 重要**：Hopper 架构需要 CUDA 12.0 或更高版本。
```

---

## 常见错误

### 1. 术语不一致

```markdown
❌ 错误：
第一段使用 "线程块"，第二段使用 "Thread Block"，第三段使用 "CTA"

✅ 正确：
统一使用 "线程块（Thread Block）" 或 "CTA"，并在 GLOSSARY.md 中定义
```

### 2. 代码不完整

```markdown
❌ 错误：
__global__ void kernel() {
    // ... some code
}

✅ 正确：
提供完整的、可编译的代码示例
```

### 3. 缺少上下文

```markdown
❌ 错误：
TMA 提高了性能。

✅ 正确：
TMA（Tensor Memory Accelerator）通过硬件加速多维数据传输，
相比传统的 `memcpy_async`，可以减少指令开销并提高带宽利用率。
```

### 4. 过度使用专业术语

```markdown
❌ 错误：
利用 TMA 的 swizzle mode 进行 bank conflict mitigation。

✅ 正确：
TMA 支持交织模式（Swizzle Mode），可以优化内存访问模式，
避免共享内存的存储体冲突（Bank Conflict），从而提高性能。
```

### 5. 缺少图表

```markdown
❌ 错误：
纯文字描述复杂的内存布局或数据流

✅ 正确：
使用图表辅助说明
```

---

## 检查清单

在提交章节前，请确认：

- [ ] 所有术语符合 GLOSSARY.md
- [ ] 代码可以编译和运行
- [ ] 代码包含充分的注释
- [ ] 图表清晰易懂
- [ ] 引用格式正确
- [ ] 无语法和拼写错误
- [ ] 标题层级正确
- [ ] 文档结构完整
- [ ] 交叉引用有效
- [ ] 符合字数要求

---

## 工具推荐

### 写作工具
- **Markdown 编辑器**：VS Code + Markdown Preview Enhanced
- **拼写检查**：LanguageTool、Grammarly（英文部分）
- **术语检查**：自定义脚本（`scripts/validate.py`）

### 代码工具
- **编译器**：NVCC (CUDA Toolkit 12.x)
- **格式化**：clang-format
- **静态分析**：CUDA-MEMCHECK、Compute Sanitizer

### 图表工具
- **流程图**：Mermaid、draw.io
- **架构图**：draw.io、Visio、Figma
- **性能图**：matplotlib、gnuplot

---

**维护者**：项目团队
**最后更新**：2025-01-15
**版本**：v1.0.0
