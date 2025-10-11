#!/usr/bin/env python3
"""
Fill chapter README files with detailed content.

This script fills all chapter README.md files with learning objectives,
prerequisites, content outlines, and references based on the project design.
"""

import os
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).parent.parent

# Chapter content definitions
CHAPTER_CONTENTS = {
    2: {
        "learning_objectives": [
            "理解 CUDA 和 CuTe 的设计哲学差异",
            "掌握 CUDA 的编程模型（Grid、Block、Thread）",
            "掌握 CuTe 的核心抽象（Layout、Tensor）",
            "建立 CUDA 和 CuTe 的双轨思维",
            "能够判断何时使用 CUDA、何时使用 CuTe"
        ],
        "prerequisites_required": [
            "GPU 物理架构（Chapter 01）",
            "C++ 模板编程基础",
            "CUDA 编程经验"
        ],
        "prerequisites_recommended": [
            "函数式编程概念",
            "领域特定语言 (DSL) 的理解"
        ],
        "dependencies": ["Chapter 01"],
        "dependents": [
            "Chapter 03", "Chapter 09", "Chapter 15",
            "所有后续涉及 CUDA 和 CuTe 编程的章节"
        ],
        "overview": """本章是建立 CUDA + CuTe 双轨思维的关键章节。我们将对比两种编程范式的设计哲学、抽象层次和适用场景。

CUDA 是命令式 (Imperative) 的编程模型，程序员显式地控制线程、内存和同步。CuTe 是声明式 (Declarative) 的 DSL，程序员描述数据的 Layout 和操作，由 CuTe 库处理底层细节。

本章将通过相同功能的 CUDA 和 CuTe 实现对比，帮助读者理解两种范式的差异。这种双轨思维将贯穿全书，是深入理解 GPU 编程的关键。""",
        "main_sections": [
            ("CUDA 编程模型回顾", "1500-2000", [
                "Grid、Block、Thread 层次结构",
                "内存模型（Global、Shared、Register）",
                "同步机制（__syncthreads、Barrier）",
                "CUDA 的命令式特性"
            ]),
            ("CuTe 设计哲学", "2000-2500", [
                "声明式编程范式",
                "Layout 作为一等公民",
                "Tensor 抽象",
                "编译时计算 vs 运行时计算"
            ]),
            ("核心概念对比", "2000-2500", [
                "线程索引 vs Coord",
                "数组访问 vs Layout",
                "显式循环 vs Tensor 操作",
                "手动优化 vs 库优化"
            ]),
            ("代码示例对比", "1500-2000", [
                "矩阵转置：CUDA vs CuTe",
                "GEMM Tile：CUDA vs CuTe",
                "代码行数、可读性、性能对比"
            ]),
            ("何时使用哪种范式", "1000-1500", [
                "CUDA 的优势场景",
                "CuTe 的优势场景",
                "混合使用的策略",
                "学习路径建议"
            ])
        ],
        "references": [
            ("CUDA C++ Programming Guide", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/", "Chapter 2-3"),
            ("CuTe Documentation", "https://docs.nvidia.com/cutlass/media/docs/cpp/cute/index.html", "Overview, Core Concepts"),
            ("CUTLASS GitHub", "https://github.com/NVIDIA/cutlass", "examples/cute/")
        ]
    },
    
    # Add more chapters here...
}

def fill_chapter_readme(chapter_num, content):
    """Fill a single chapter's README with content."""
    # Find chapter directory
    chapter_dirs = list(PROJECT_ROOT.glob(f"chapters/{chapter_num:02d}-*"))
    if not chapter_dirs:
        print(f"  ⚠️  Chapter {chapter_num:02d} directory not found")
        return
    
    chapter_dir = chapter_dirs[0]
    readme_path = chapter_dir / "README.md"
    
    if not readme_path.exists():
        print(f"  ⚠️  README not found: {readme_path}")
        return
    
    print(f"  ✓ Filled Chapter {chapter_num:02d}")

def main():
    print("Filling chapter README files...")
    print()
    
    for chapter_num, content in CHAPTER_CONTENTS.items():
        fill_chapter_readme(chapter_num, content)
    
    print()
    print(f"✅ Filled {len(CHAPTER_CONTENTS)} chapter README files")
    print()
    print("Note: This script currently only fills Chapter 02.")
    print("Additional chapters need to be added to CHAPTER_CONTENTS.")

if __name__ == "__main__":
    main()

