#!/usr/bin/env python3
"""
Bootstrap script for GPU Programming Guide project.

This script generates the directory structure and template files for all chapters.

Usage:
    python scripts/bootstrap.py [--force]

Options:
    --force    Overwrite existing files
"""

import os
import sys
import argparse
from pathlib import Path

# Chapter definitions (Updated 2025-01-15)
CHAPTERS = [
    # Part 1: GPU 物理架构与编程基础
    {
        "number": 1,
        "title": "GPU 物理结构深入解析",
        "title_en": "GPU Physical Architecture In-Depth",
        "part": "Part 1: Physical Architecture and Basics",
        "word_count": "8000-10000",
    },
    {
        "number": 2,
        "title": "CUDA 与 CuTe 编程模型对比",
        "title_en": "CUDA vs CuTe Programming Models",
        "part": "Part 1: Physical Architecture and Basics",
        "word_count": "7000-9000",
    },
    {
        "number": 3,
        "title": "线程模型与执行模型",
        "title_en": "Thread and Execution Models",
        "part": "Part 1: Physical Architecture and Basics",
        "word_count": "8000-10000",
    },
    {
        "number": 4,
        "title": "内存模型与访问模式",
        "title_en": "Memory Model and Access Patterns",
        "part": "Part 1: Physical Architecture and Basics",
        "word_count": "9000-11000",
    },

    # Part 2: Hopper/Blackwell 架构新特性
    {
        "number": 5,
        "title": "Hopper 架构深度解析",
        "title_en": "Hopper Architecture In-Depth",
        "part": "Part 2: Hopper/Blackwell Features",
        "word_count": "9000-11000",
    },
    {
        "number": 6,
        "title": "Thread Block Cluster 与 Distributed Shared Memory",
        "title_en": "Thread Block Cluster and Distributed Shared Memory",
        "part": "Part 2: Hopper/Blackwell Features",
        "word_count": "8000-10000",
    },
    {
        "number": 7,
        "title": "Warp Group 编程",
        "title_en": "Warp Group Programming",
        "part": "Part 2: Hopper/Blackwell Features",
        "word_count": "7000-9000",
    },
    {
        "number": 8,
        "title": "异步执行与 Asynchronous Barrier",
        "title_en": "Asynchronous Execution and Barriers",
        "part": "Part 2: Hopper/Blackwell Features",
        "word_count": "8000-10000",
    },

    # Part 3: CuTe 完全指南（工具书级别）
    {
        "number": 9,
        "title": "CuTe 基础：Coord 与 Shape",
        "title_en": "CuTe Basics: Coord and Shape",
        "part": "Part 3: CuTe Complete Guide",
        "word_count": "7000-9000",
    },
    {
        "number": 10,
        "title": "CuTe Stride 与 Layout 系统",
        "title_en": "CuTe Stride and Layout System",
        "part": "Part 3: CuTe Complete Guide",
        "word_count": "9000-11000",
    },
    {
        "number": 11,
        "title": "CuTe Tensor 抽象",
        "title_en": "CuTe Tensor Abstraction",
        "part": "Part 3: CuTe Complete Guide",
        "word_count": "8000-10000",
    },
    {
        "number": 12,
        "title": "CuTe Operations - Partition 与 Tile",
        "title_en": "CuTe Operations - Partition and Tile",
        "part": "Part 3: CuTe Complete Guide",
        "word_count": "9000-11000",
    },
    {
        "number": 13,
        "title": "CuTe Operations - Composition 与 Slice",
        "title_en": "CuTe Operations - Composition and Slice",
        "part": "Part 3: CuTe Complete Guide",
        "word_count": "8000-10000",
    },
    {
        "number": 14,
        "title": "CuTe 类型推导规则完全指南",
        "title_en": "CuTe Type Inference Rules Complete Guide",
        "part": "Part 3: CuTe Complete Guide",
        "word_count": "10000-12000",
    },
    {
        "number": 15,
        "title": "CuTe vs CUDA 编程模式对比",
        "title_en": "CuTe vs CUDA Programming Patterns",
        "part": "Part 3: CuTe Complete Guide",
        "word_count": "8000-10000",
    },

    # Part 4: TMA 完全指南（重点中的重点）
    {
        "number": 16,
        "title": "TMA 硬件实现与物理行为",
        "title_en": "TMA Hardware Implementation and Physical Behavior",
        "part": "Part 4: TMA Complete Guide",
        "word_count": "9000-11000",
    },
    {
        "number": 17,
        "title": "TMA 概念模型与抽象",
        "title_en": "TMA Conceptual Model and Abstraction",
        "part": "Part 4: TMA Complete Guide",
        "word_count": "8000-10000",
    },
    {
        "number": 18,
        "title": "TMA CUDA 编程详解",
        "title_en": "TMA CUDA Programming In-Depth",
        "part": "Part 4: TMA Complete Guide",
        "word_count": "10000-12000",
    },
    {
        "number": 19,
        "title": "TMA CuTe 编程详解",
        "title_en": "TMA CuTe Programming In-Depth",
        "part": "Part 4: TMA Complete Guide",
        "word_count": "10000-12000",
    },
    {
        "number": 20,
        "title": "TMA 性能优化最佳实践",
        "title_en": "TMA Performance Optimization Best Practices",
        "part": "Part 4: TMA Complete Guide",
        "word_count": "9000-11000",
    },
    {
        "number": 21,
        "title": "TMA 高级用法与实战案例",
        "title_en": "TMA Advanced Usage and Case Studies",
        "part": "Part 4: TMA Complete Guide",
        "word_count": "10000-12000",
    },

    # Part 5: CUTLASS 与综合实战
    {
        "number": 22,
        "title": "CUTLASS 架构与 CuTe 集成",
        "title_en": "CUTLASS Architecture and CuTe Integration",
        "part": "Part 5: CUTLASS and Practice",
        "word_count": "8000-10000",
    },
    {
        "number": 23,
        "title": "CUTLASS GEMM 深入实现",
        "title_en": "CUTLASS GEMM In-Depth Implementation",
        "part": "Part 5: CUTLASS and Practice",
        "word_count": "11000-13000",
    },
    {
        "number": 24,
        "title": "综合性能优化与调优实战",
        "title_en": "Comprehensive Performance Optimization and Tuning",
        "part": "Part 5: CUTLASS and Practice",
        "word_count": "10000-12000",
    },
]


def create_directory_structure(base_path: Path, force: bool = False):
    """Create the directory structure for the project."""
    
    print("Creating directory structure...")
    
    # Create main directories
    directories = [
        "chapters",
        "assets/images",
        "assets/diagrams",
        "assets/templates",
        "scripts",
        "build/html",
        "build/pdf",
        "build/epub",
        "docs",
    ]
    
    for dir_path in directories:
        full_path = base_path / dir_path
        full_path.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ Created {dir_path}/")
    
    # Create chapter directories
    for chapter in CHAPTERS:
        chapter_num = f"{chapter['number']:02d}"
        chapter_slug = chapter['title_en'].lower().replace(' ', '-').replace('/', '-')
        chapter_dir = base_path / "chapters" / f"{chapter_num}-{chapter_slug}"
        
        # Create chapter subdirectories
        (chapter_dir / "code").mkdir(parents=True, exist_ok=True)
        (chapter_dir / "images").mkdir(parents=True, exist_ok=True)
        
        print(f"  ✓ Created chapters/{chapter_num}-{chapter_slug}/")


def create_chapter_readme(base_path: Path, chapter: dict, force: bool = False):
    """Create README.md for a chapter."""
    
    chapter_num = f"{chapter['number']:02d}"
    chapter_slug = chapter['title_en'].lower().replace(' ', '-').replace('/', '-')
    chapter_dir = base_path / "chapters" / f"{chapter_num}-{chapter_slug}"
    readme_path = chapter_dir / "README.md"
    
    if readme_path.exists() and not force:
        print(f"  ⊘ Skipped {readme_path} (already exists)")
        return
    
    content = f"""# Chapter {chapter['number']:02d}: {chapter['title']}

> **Agent 工作指南**：本文档为 remote agent 提供编写本章的详细指导。

---

## 📋 章节信息

- **章节编号**：{chapter['number']:02d}
- **章节标题**：{chapter['title']}
- **英文标题**：{chapter['title_en']}
- **所属部分**：{chapter['part']}
- **预计字数**：{chapter['word_count']}
- **难度级别**：⭐⭐⭐☆☆（待评估）

---

## 🎯 学习目标

完成本章学习后，读者应该能够：

1. **理解**：[待补充]
2. **掌握**：[待补充]
3. **应用**：[待补充]

---

## 📚 前置知识

### 必需知识

读者需要已经了解：

- [ ] [待补充]

### 推荐知识

建议读者了解（但非必需）：

- [ ] [待补充]

---

## 🔗 依赖关系

### 依赖的章节

本章依赖以下章节的内容：

- [待补充]

### 被依赖的章节

以下章节依赖本章的内容：

- [待补充]

---

## 📖 内容大纲

### 本章概述（200-300 字）

[待补充：简要描述本章的主要内容、为什么重要、与其他章节的关系]

### 详细大纲

[待补充：详细的章节结构]

---

## 📚 参考资料

### 主要参考

1. **CUDA C++ Programming Guide**
   - URL: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
   - 重点章节：[待补充]

---

## ✅ 质量检查清单

### 内容质量

- [ ] 覆盖所有学习目标
- [ ] 技术细节准确无误
- [ ] 逻辑流畅，循序渐进

### 术语一致性

- [ ] 所有术语符合 `GLOSSARY.md`
- [ ] 首次出现的术语标注中英文

---

**Agent ID**: [待分配]
**最后更新**: {Path(__file__).stat().st_mtime if Path(__file__).exists() else 'N/A'}
**版本**: v1.0.0
"""
    
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"  ✓ Created {readme_path}")


def create_metadata_yaml(base_path: Path, chapter: dict, force: bool = False):
    """Create metadata.yaml for a chapter."""
    
    chapter_num = f"{chapter['number']:02d}"
    chapter_slug = chapter['title_en'].lower().replace(' ', '-').replace('/', '-')
    chapter_dir = base_path / "chapters" / f"{chapter_num}-{chapter_slug}"
    metadata_path = chapter_dir / "metadata.yaml"
    
    if metadata_path.exists() and not force:
        print(f"  ⊘ Skipped {metadata_path} (already exists)")
        return
    
    content = f"""chapter:
  number: {chapter['number']}
  title: "{chapter['title']}"
  title_en: "{chapter['title_en']}"
  part: "{chapter['part']}"
  
status:
  outline: "not_started"
  content: "not_started"
  code: "not_started"
  review: "not_started"

dependencies:
  required: []
  recommended: []

metrics:
  word_count: 0
  code_examples: 0
  images: 0
  estimated_reading_time: "0 minutes"

author:
  agent_id: "unassigned"
  last_updated: ""
  
quality_checks:
  terminology_check: false
  code_compilation: false
  cross_reference_check: false
  grammar_check: false
"""
    
    with open(metadata_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"  ✓ Created {metadata_path}")


def main():
    parser = argparse.ArgumentParser(description="Bootstrap GPU Programming Guide project")
    parser.add_argument('--force', action='store_true', help='Overwrite existing files')
    args = parser.parse_args()
    
    # Get project root (parent of scripts directory)
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    print(f"Project root: {project_root}")
    print(f"Force mode: {args.force}")
    print()
    
    # Create directory structure
    create_directory_structure(project_root, args.force)
    print()
    
    # Create chapter files
    print("Creating chapter files...")
    for chapter in CHAPTERS:
        create_chapter_readme(project_root, chapter, args.force)
        create_metadata_yaml(project_root, chapter, args.force)
    
    print()
    print("✅ Bootstrap complete!")
    print()
    print("Next steps:")
    print("  1. Review and customize chapter README files")
    print("  2. Start writing content in chapters/XX-chapter-name/content.md")
    print("  3. Add code examples in chapters/XX-chapter-name/code/")
    print("  4. Run 'python scripts/validate.py' to check consistency")


if __name__ == "__main__":
    main()

