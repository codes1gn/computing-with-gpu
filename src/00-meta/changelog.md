# 项目变更日志

## 2025-01-15 - 重大重新设计

### 🔄 重大变更

根据用户反馈，项目进行了重大调整，聚焦于三大核心重点，删除"没营养"的内容。

### 主要调整

#### 1. 目标读者调整
- **之前**：面向 GPU 编程初学者
- **现在**：面向已有 GPU 编程基础的开发者和研究人员
- **影响**：删除了历史介绍、基础概念等入门内容

#### 2. 编程语言调整
- **之前**：主要使用 CUDA
- **现在**：**CUDA + CuTe 双轨并行**，两者并重
- **影响**：每个主题都包含 CUDA 和 CuTe 两种实现方式

#### 3. 章节结构调整

**删除的章节**：
- ❌ Chapter 01: GPU 计算概述（历史介绍）
- ❌ Chapter 08: GPU 架构演进史（历史内容）

**新增/重组的章节**：
- ✅ Chapter 01: GPU 物理结构深入解析（第一章就是物理结构）
- ✅ Chapter 02: CUDA 与 CuTe 编程模型对比（双轨思维）
- ✅ Chapter 14: CuTe 类型推导规则完全指南（工具书级别）
- ✅ TMA 相关章节从 2 章扩展到 6 章（Ch16-21）

**章节数量**：
- 之前：24 章，分为 6 个部分
- 现在：24 章，分为 5 个部分

#### 4. 字数调整
- **之前**：每章 3000-7000 字，总计 110,000-133,500 字
- **现在**：每章 7000-13000 字，总计 **208,000-258,000 字**
- **原因**：需要足够 cover 所有知识点，形成"一条路到对岸"的完整内容

#### 5. 重点分布调整

**三大核心重点**：

1. **重点一：架构与物理 + 抽象概念**（8 章）
   - Part 1: GPU 物理架构与编程基础（4 章）
   - Part 2: Hopper/Blackwell 架构新特性（4 章）

2. **重点二：CuTe 完全指南**（7 章，工具书级别）
   - Part 3: CuTe 完全指南（7 章）
   - 特别强调：Coord、Shape、Stride、Layout
   - 特别强调：CuTe Operations 的类型推导规则（operand → result）

3. **重点三：TMA 深度掌握**（6 章，重点中的重点）
   - Part 4: TMA 完全指南（6 章）
   - 覆盖：物理行为、概念模型、CUDA 编程、CuTe 编程、性能优化、高级用法

#### 6. 性能分析工具引入时机调整
- **之前**：Chapter 22 才引入性能分析工具
- **现在**：从 Chapter 01 开始引入，逐步深入，贯穿全书
- **方式**：
  - Ch01: Nsight Compute 基础使用（查看硬件指标）
  - Ch03: Nsight Compute 分析 Warp 执行
  - Ch04: Nsight Compute 分析内存访问模式
  - Ch20: Nsight Compute 深度分析 TMA
  - Ch24: Nsight Compute + Nsight Systems 综合分析

### 新的章节结构

```
Part 1: GPU 物理架构与编程基础（4 章，32,000-40,000 字）
├── Ch01: GPU 物理结构深入解析
├── Ch02: CUDA 与 CuTe 编程模型对比
├── Ch03: 线程模型与执行模型
└── Ch04: 内存模型与访问模式

Part 2: Hopper/Blackwell 架构新特性（4 章，32,000-40,000 字）
├── Ch05: Hopper 架构深度解析
├── Ch06: Thread Block Cluster 与 Distributed Shared Memory
├── Ch07: Warp Group 编程
└── Ch08: 异步执行与 Asynchronous Barrier

Part 3: CuTe 完全指南（7 章，59,000-73,000 字）⭐ 工具书级别
├── Ch09: CuTe 基础：Coord 与 Shape
├── Ch10: CuTe Stride 与 Layout 系统
├── Ch11: CuTe Tensor 抽象
├── Ch12: CuTe Operations - Partition 与 Tile
├── Ch13: CuTe Operations - Composition 与 Slice
├── Ch14: CuTe 类型推导规则完全指南 ⭐⭐⭐
└── Ch15: CuTe vs CUDA 编程模式对比

Part 4: TMA 完全指南（6 章，56,000-70,000 字）⭐⭐⭐ 重点中的重点
├── Ch16: TMA 硬件实现与物理行为
├── Ch17: TMA 概念模型与抽象
├── Ch18: TMA CUDA 编程详解
├── Ch19: TMA CuTe 编程详解
├── Ch20: TMA 性能优化最佳实践
└── Ch21: TMA 高级用法与实战案例

Part 5: CUTLASS 与综合实战（3 章，29,000-35,000 字）
├── Ch22: CUTLASS 架构与 CuTe 集成
├── Ch23: CUTLASS GEMM 深入实现
└── Ch24: 综合性能优化与调优实战
```

### 文件更新

#### 已更新的文件
- ✅ `README.md` - 完全重写章节结构和重点
- ✅ `PROJECT_SUMMARY.md` - 更新项目统计和章节概览
- ✅ `CHANGELOG.md` - 新增变更日志（本文件）

#### 需要更新的文件
- ⚠️ `chapters/*/README.md` - 需要根据新的章节定义重新生成
- ⚠️ `chapters/*/metadata.yaml` - 需要更新章节信息
- ⚠️ `scripts/bootstrap.py` - 需要更新章节定义

### 下一步行动

1. **更新 bootstrap.py**
   - 更新章节定义（24 章的新结构）
   - 重新运行 bootstrap 脚本

2. **重新生成章节目录**
   - 删除旧的章节目录
   - 使用新的章节定义生成

3. **更新章节 README**
   - 根据新的重点更新每章的 README
   - 特别是 CuTe 和 TMA 相关章节

4. **开始编写内容**
   - 优先编写 Part 1（基础）
   - 然后是 Part 4（TMA，重点中的重点）
   - 最后是 Part 3（CuTe，工具书级别）

### 用户反馈要点

1. ✅ 主语言是 CUDA + CuTe C++ API，要一起，不要只用 CUDA
2. ✅ 目标读者有 GPU 编程基础，删除历史介绍等"没营养"的内容
3. ✅ 第一大章就专门介绍 GPU 的物理结构
4. ✅ 每章字数大幅增加，足够 cover 所有知识点
5. ✅ 性能分析工具早点引入，一点一点 repeat
6. ✅ TMA 是重点中的重点中的重点（6 章）
7. ✅ CuTe 类型推导规则做成工具书质量

---

## 2025-01-15 - 初始版本

### 初始创建

- 创建项目基础结构
- 生成 README.md、GLOSSARY.md、STYLE_GUIDE.md、REFERENCES.md
- 创建 bootstrap.py 和 validate.py 脚本
- 生成 24 个章节目录

---

**维护者**: 项目团队
**最后更新**: 2025-01-15
**版本**: v2.0.0（重大重新设计）
