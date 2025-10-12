# 书籍结构规范

> **本文档定义全书的章节结构、依赖关系和组织原则。**

---

## 📚 全书结构

本书共 24 章，分为 5 个部分：

### Part 1: Physical Architecture and Basics（物理架构与基础）

**章节**：Chapter 01-04

**目标**：建立 GPU 硬件和编程的基础知识。

- **Chapter 01: GPU 物理结构深入解析**
  - 定位：全书的硬件基础
  - 依赖：无（起点章节）
  - 被依赖：几乎所有后续章节
  
- **Chapter 02: CUDA 与 CuTe 编程模型对比**
  - 定位：编程模型的对比和选择
  - 依赖：无（起点章节）
  - 被依赖：所有 CuTe 章节（Ch 09-15）
  
- **Chapter 03: 线程模型与执行模型**
  - 定位：GPU 执行模型的基础
  - 依赖：Chapter 01（理解物理硬件）
  - 被依赖：所有涉及线程执行的章节
  
- **Chapter 04: 内存模型与访问模式**
  - 定位：GPU 内存系统的基础
  - 依赖：Chapter 01（理解内存层次）、Chapter 03（理解线程执行）
  - 被依赖：所有涉及内存优化的章节

---

### Part 2: Hopper/Blackwell Features（Hopper/Blackwell 架构新特性）

**章节**：Chapter 05-08

**目标**：深入讲解 Hopper 架构的新特性。

- **Chapter 05: Hopper 架构深度解析**
  - 定位：Hopper 架构的全面介绍
  - 依赖：Chapter 01（理解 GPU 架构基础）
  - 被依赖：所有 Hopper 特性章节（Ch 06-08, 16-21）
  
- **Chapter 06: Thread Block Cluster 与 Distributed Shared Memory**
  - 定位：Hopper 新线程层次
  - 依赖：Chapter 05（Hopper 架构）、Chapter 03（线程模型）
  - 被依赖：Chapter 16-21（TMA 与 Cluster 结合）
  
- **Chapter 07: Warp Group 编程**
  - 定位：Hopper 新执行单位
  - 依赖：Chapter 05（Hopper 架构）、Chapter 03（Warp 执行）
  - 被依赖：Chapter 16-21（TMA 与 Warp Group 结合）
  
- **Chapter 08: 异步执行与 Asynchronous Barrier**
  - 定位：Hopper 异步编程模型
  - 依赖：Chapter 05（Hopper 架构）、Chapter 03（同步机制）
  - 被依赖：Chapter 16-21（TMA 使用异步 Barrier）

---

### Part 3: CuTe Programming Model（CuTe 编程模型）

**章节**：Chapter 09-15

**目标**：系统讲解 CuTe 编程模型。

- **Chapter 09: CuTe 基础：Coord 和 Shape**
  - 定位：CuTe 的入门章节
  - 依赖：Chapter 02（理解 CuTe 的定位）
  - 被依赖：所有后续 CuTe 章节（Ch 10-15）
  
- **Chapter 10: CuTe Stride 和 Layout 系统**
  - 定位：CuTe 的核心抽象
  - 依赖：Chapter 09（Coord 和 Shape）
  - 被依赖：Chapter 11-15, 19, 22-23
  
- **Chapter 11: CuTe Tensor 抽象**
  - 定位：CuTe 的数据抽象
  - 依赖：Chapter 10（Layout）
  - 被依赖：Chapter 12-15, 19, 22-23
  
- **Chapter 12: CuTe 操作 - Partition 和 Tile**
  - 定位：CuTe 的数据分区操作
  - 依赖：Chapter 11（Tensor）
  - 被依赖：Chapter 19, 22-23
  
- **Chapter 13: CuTe 操作 - Composition 和 Slice**
  - 定位：CuTe 的数据组合操作
  - 依赖：Chapter 11（Tensor）
  - 被依赖：Chapter 19, 22-23
  
- **Chapter 14: CuTe 类型推导规则完全指南**
  - 定位：CuTe 的高级主题
  - 依赖：Chapter 09-13（所有 CuTe 基础）
  - 被依赖：Chapter 19, 22-23（理解复杂的 CuTe 代码）
  
- **Chapter 15: CuTe vs CUDA 编程模式**
  - 定位：CuTe 的实战对比
  - 依赖：Chapter 09-14（所有 CuTe 知识）
  - 被依赖：Chapter 19, 22-23（选择编程模式）

---

### Part 4: TMA Complete Guide（TMA 完全指南）

**章节**：Chapter 16-21

**目标**：全面讲解 TMA（Tensor Memory Accelerator）。

- **Chapter 16: TMA 硬件实现与物理行为**
  - 定位：TMA 的硬件基础
  - 依赖：Chapter 05（Hopper 架构）、Chapter 04（内存系统）
  - 被依赖：Chapter 17-21（所有 TMA 章节）
  
- **Chapter 17: TMA 概念模型与抽象**
  - 定位：TMA 的概念理解
  - 依赖：Chapter 16（TMA 硬件）
  - 被依赖：Chapter 18-21
  
- **Chapter 18: TMA CUDA 编程深入**
  - 定位：TMA 的 CUDA API 使用
  - 依赖：Chapter 17（TMA 概念）
  - 被依赖：Chapter 20-21（TMA 优化）
  
- **Chapter 19: TMA CuTe 编程深入**
  - 定位：TMA 的 CuTe API 使用
  - 依赖：Chapter 17（TMA 概念）、Chapter 09-15（CuTe）
  - 被依赖：Chapter 20-21, 22-23（CUTLASS 使用 CuTe TMA）
  
- **Chapter 20: TMA 性能优化最佳实践**
  - 定位：TMA 的性能优化
  - 依赖：Chapter 18-19（TMA 编程）
  - 被依赖：Chapter 21, 22-24（实战应用）
  
- **Chapter 21: TMA 高级用法与案例研究**
  - 定位：TMA 的高级应用
  - 依赖：Chapter 18-20（TMA 基础和优化）
  - 被依赖：Chapter 22-24（CUTLASS 和综合实战）

---

### Part 5: CUTLASS and Comprehensive Practice（CUTLASS 与综合实战）

**章节**：Chapter 22-24

**目标**：综合应用所有知识，实现高性能 GEMM。

**特点**：代码密集型，每章 6000-10000 行代码。

- **Chapter 22: CUTLASS 架构与 CuTe 集成**
  - 定位：CUTLASS 的架构和 CuTe 集成
  - 依赖：Chapter 09-15（CuTe）、Chapter 16-21（TMA）、Chapter 05-08（Hopper）
  - 被依赖：Chapter 23-24
  
- **Chapter 23: CUTLASS GEMM 深入实现**
  - 定位：从零实现高性能 GEMM
  - 依赖：Chapter 22（CUTLASS 架构）
  - 被依赖：Chapter 24（综合优化）
  
- **Chapter 24: 综合性能优化与调优**
  - 定位：端到端的性能优化案例
  - 依赖：Chapter 22-23（CUTLASS）、所有前序章节
  - 被依赖：无（终点章节）

---

## 🔗 依赖关系说明

### 依赖类型

本书的章节依赖关系分为以下几种类型：

1. **硬依赖（Hard Dependency）**：
   - 必须先完成前置章节才能理解当前章节
   - 例如：Chapter 10 依赖 Chapter 09（必须先理解 Coord 和 Shape 才能理解 Layout）

2. **软依赖（Soft Dependency）**：
   - 建议先阅读前置章节，但不是必需
   - 例如：Chapter 05 依赖 Chapter 01（建议先理解 GPU 架构基础，但也可以直接学习 Hopper）

3. **交叉引用（Cross-Reference）**：
   - 章节之间相互引用，但不是严格的依赖关系
   - 例如：Chapter 01 引用 Chapter 02-05 作为应用示例

### 依赖关系图

```
Part 1: Physical Architecture and Basics
  Ch01 (GPU 物理结构) ─────────┐
    │                          │
    ├─→ Ch03 (线程模型) ───────┤
    │     │                    │
    └─→ Ch04 (内存模型) ───────┤
          │                    │
  Ch02 (CUDA vs CuTe) ─────────┤
                               │
Part 2: Hopper Features        │
  Ch05 (Hopper 架构) ←─────────┘
    │
    ├─→ Ch06 (Thread Block Cluster)
    ├─→ Ch07 (Warp Group)
    └─→ Ch08 (Asynchronous Barrier)
    
Part 3: CuTe Programming
  Ch02 ─→ Ch09 (CuTe 基础)
            │
            ├─→ Ch10 (Layout)
            │     │
            │     └─→ Ch11 (Tensor)
            │           │
            │           ├─→ Ch12 (Partition & Tile)
            │           ├─→ Ch13 (Composition & Slice)
            │           └─→ Ch14 (类型推导)
            │
            └─→ Ch15 (CuTe vs CUDA)
            
Part 4: TMA Complete Guide
  Ch05 + Ch04 ─→ Ch16 (TMA 硬件)
                   │
                   └─→ Ch17 (TMA 概念)
                         │
                         ├─→ Ch18 (TMA CUDA)
                         │     │
                         │     └─→ Ch20 (TMA 优化)
                         │           │
                         └─→ Ch19 (TMA CuTe) ←─ Ch09-15
                               │
                               └─→ Ch21 (TMA 高级)
                               
Part 5: CUTLASS and Practice
  Ch09-15 + Ch16-21 + Ch05-08 ─→ Ch22 (CUTLASS 架构)
                                   │
                                   └─→ Ch23 (CUTLASS GEMM)
                                         │
                                         └─→ Ch24 (综合优化)
```

---

## 📖 章节标准结构

每个章节的 README.md 必须包含以下部分：

1. **章节信息**：编号、标题、所属部分、字数、难度
2. **学习目标**：5-6 个具体的学习目标
3. **前置知识**：必需知识和推荐知识
4. **依赖关系**：依赖的章节和被依赖的章节
5. **内容大纲**：详细的章节结构和字数分配
6. **参考资料**：主要参考和次要参考
7. **代码要求**：代码示例数量和规格
8. **图表要求**：图表数量和类型
9. **质量检查清单**：内容、术语、代码、图表质量检查

---

## 🎯 写作顺序建议

### 推荐的写作顺序

**阶段 1：基础章节（必须先完成）**
1. Chapter 01: GPU 物理结构深入解析
2. Chapter 02: CUDA 与 CuTe 编程模型对比
3. Chapter 03: 线程模型与执行模型
4. Chapter 04: 内存模型与访问模式

**阶段 2：Hopper 特性（基于阶段 1）**
5. Chapter 05: Hopper 架构深度解析
6. Chapter 06: Thread Block Cluster
7. Chapter 07: Warp Group 编程
8. Chapter 08: 异步执行与 Barrier

**阶段 3：CuTe 编程（基于阶段 1-2）**
9. Chapter 09: CuTe 基础
10. Chapter 10: CuTe Layout
11. Chapter 11: CuTe Tensor
12. Chapter 12: CuTe Partition & Tile
13. Chapter 13: CuTe Composition & Slice
14. Chapter 14: CuTe 类型推导
15. Chapter 15: CuTe vs CUDA

**阶段 4：TMA 完全指南（基于阶段 1-3）**
16. Chapter 16: TMA 硬件实现
17. Chapter 17: TMA 概念模型
18. Chapter 18: TMA CUDA 编程
19. Chapter 19: TMA CuTe 编程
20. Chapter 20: TMA 性能优化
21. Chapter 21: TMA 高级用法

**阶段 5：CUTLASS 与综合实战（基于所有前序章节）**
22. Chapter 22: CUTLASS 架构
23. Chapter 23: CUTLASS GEMM 实现
24. Chapter 24: 综合性能优化

---

## ⚠️ 注意事项

### 交叉引用的处理

某些章节之间存在交叉引用（例如 Chapter 01 引用 Chapter 02-05 作为应用示例），这不是真正的循环依赖，而是：

- **前向引用（Forward Reference）**：在讲解基础概念时，提及后续章节的应用场景
- **处理方式**：使用"将在 Chapter XX 详细讲解"等表述，不要求读者必须先阅读后续章节

### 依赖关系的验证

在编写每个章节时，必须确保：

1. **前置知识已覆盖**：所有依赖的章节都已完成或同步进行
2. **术语一致性**：使用的术语与前序章节一致
3. **概念连贯性**：概念的讲解顺序符合逻辑
4. **代码兼容性**：代码示例与前序章节的代码兼容

---

---

## 📁 Chapter File Organization Standards

### Standard Directory Structure

Each chapter must follow this exact directory structure:

```
chapters/XX-chapter-name/
├── README.md                    # Chapter overview and learning objectives
├── metadata.yaml               # Chapter metadata (difficulty, word count, etc.)
├── content/                    # Main chapter content
│   ├── section_1.md           # Section 1 content
│   ├── section_2.md           # Section 2 content
│   ├── section_3.md           # Section 3 content
│   └── ...                    # Additional sections as needed
├── code/                      # Code examples and implementations
│   ├── README.md              # Code overview and build instructions
│   ├── CMakeLists.txt         # Standard build configuration
│   ├── 01_example_name.cu     # Numbered code examples
│   ├── 02_another_example.cu  # Follow sequential numbering
│   └── ...                   # Additional code files
├── assets/                    # Images, diagrams, and other media
│   ├── images/               # Image files (.png, .jpg, .svg)
│   └── diagrams/             # Diagram source files (.md, .mermaid)
└── exercises/                 # Practice exercises and solutions
    ├── README.md             # Exercise instructions
    ├── exercise_1.md         # Individual exercises
    └── solutions/            # Exercise solutions
```

### File Naming Conventions

#### Directory Names
- Use lowercase with hyphens: `01-gpu-physical-architecture-in-depth`
- Format: `XX-descriptive-name` where XX is zero-padded chapter number

#### File Names
- **Content files**: `section_N.md` where N is the section number
- **Code files**: `NN_descriptive_name.cu` where NN is zero-padded sequence number
- **Image files**: `descriptive_name.png/jpg/svg` (lowercase, underscores for spaces)
- **Diagram files**: `descriptive_name.md` or `descriptive_name.mermaid`

#### Required Files
Every chapter must have:
- `README.md` - Chapter overview following the standard template
- `metadata.yaml` - Chapter metadata in YAML format
- `content/` directory with at least one section file

#### Optional Directories
- `code/` - Include if chapter has code examples
- `assets/` - Include if chapter has images or diagrams
- `exercises/` - Include if chapter has practice exercises

### Files to Remove/Avoid

#### Redundant Files
- Remove duplicate content files (e.g., both `content.md` AND `content/` directory)
- Remove multiple summary files with similar purposes
- Remove backup files (`.backup`, `.old`, etc.)

#### Temporary/Development Files
- Remove progress reports and status files (e.g., `PROGRESS_REPORT.md`, `COMPLETION_REPORT.md`)
- Remove optimization reports and work summaries
- Remove temporary notes and planning files (unless they contain valuable reference material)

#### Inconsistent Build Files
- Standardize on `CMakeLists.txt` for all chapters with code
- Remove `Makefile` if `CMakeLists.txt` exists

### Content Organization Guidelines

#### README.md Structure
Each chapter's README.md must include:
1. Chapter title and number
2. Learning objectives (5-6 specific goals)
3. Prerequisites and dependencies
4. Content outline with estimated reading time
5. Code examples overview (if applicable)
6. References and further reading

#### Content Directory
- Split content into logical sections (typically 4-6 sections per chapter)
- Each section should be 1000-2000 words
- Use consistent heading levels across sections
- Include cross-references to code examples and diagrams

#### Code Directory
- Include a README.md with build instructions
- Number code examples sequentially
- Provide clear, commented examples
- Include build configuration (CMakeLists.txt)
- Test all code examples before inclusion

#### Assets Directory
- Organize images by type or section
- Use descriptive filenames
- Include source files for diagrams when possible
- Optimize image sizes for web viewing

### Quality Standards

#### File Organization
- No orphaned or unused files
- Clear, descriptive filenames
- Consistent directory structure across all chapters
- Proper file extensions for all files

#### Content Standards
- All content in English
- Consistent terminology across chapters
- Proper markdown formatting
- Working internal and external links

#### Code Standards
- All code must compile and run
- Include proper error handling
- Follow CUDA best practices
- Provide clear documentation

---

**文档版本**: v2.0.0
**最后更新**: 2025-01-15

