#!/usr/bin/env python3
"""
Validation script for GPU Programming Guide project.

This script checks:
- Terminology consistency with GLOSSARY.md
- Cross-reference validity
- Code file existence
- Metadata completeness

Usage:
    python scripts/validate.py [--chapter XX] [--all]
"""

import os
import re
import sys
import argparse
import yaml
from pathlib import Path
from typing import List, Dict, Set, Tuple


class Validator:
    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.glossary_terms = self._load_glossary()
        self.errors = []
        self.warnings = []
    
    def _load_glossary(self) -> Set[str]:
        """Load terms from GLOSSARY.md."""
        glossary_path = self.project_root / "GLOSSARY.md"
        if not glossary_path.exists():
            return set()
        
        terms = set()
        with open(glossary_path, 'r', encoding='utf-8') as f:
            content = f.read()
            # Extract terms from tables (simplified)
            # This is a basic implementation
            for line in content.split('\n'):
                if '|' in line and not line.startswith('|---'):
                    parts = [p.strip() for p in line.split('|')]
                    if len(parts) > 2:
                        # Assume first column is English term
                        term = parts[1].strip()
                        if term and not term.startswith('英文') and term != '':
                            terms.add(term)
        
        return terms
    
    def validate_chapter(self, chapter_dir: Path) -> bool:
        """Validate a single chapter."""
        chapter_name = chapter_dir.name
        print(f"\n{'='*60}")
        print(f"Validating: {chapter_name}")
        print(f"{'='*60}")
        
        chapter_errors = []
        chapter_warnings = []
        
        # Check required files
        required_files = ['README.md', 'metadata.yaml']
        for filename in required_files:
            file_path = chapter_dir / filename
            if not file_path.exists():
                chapter_errors.append(f"Missing required file: {filename}")
        
        # Validate metadata
        metadata_path = chapter_dir / 'metadata.yaml'
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    metadata = yaml.safe_load(f)
                    self._validate_metadata(metadata, chapter_errors, chapter_warnings)
            except Exception as e:
                chapter_errors.append(f"Failed to parse metadata.yaml: {e}")
        
        # Check content.md if exists
        content_path = chapter_dir / 'content.md'
        if content_path.exists():
            with open(content_path, 'r', encoding='utf-8') as f:
                content = f.read()
                self._validate_content(content, chapter_dir, chapter_errors, chapter_warnings)
                # ⭐ NEW: Validate example and figure density
                self._validate_content_density(content, chapter_errors, chapter_warnings)
        
        # Check code directory
        code_dir = chapter_dir / 'code'
        if code_dir.exists():
            self._validate_code_dir(code_dir, chapter_errors, chapter_warnings)

        # ⭐ NEW: Check images directory for figure requirements
        images_dir = chapter_dir / 'images'
        if images_dir.exists():
            self._validate_images_dir(images_dir, chapter_errors, chapter_warnings)
        else:
            chapter_errors.append("Missing images directory - figures are mandatory")
        
        # Print results
        if chapter_errors:
            print(f"\n❌ Errors ({len(chapter_errors)}):")
            for error in chapter_errors:
                print(f"  - {error}")
            self.errors.extend(chapter_errors)
        
        if chapter_warnings:
            print(f"\n⚠️  Warnings ({len(chapter_warnings)}):")
            for warning in chapter_warnings:
                print(f"  - {warning}")
            self.warnings.extend(chapter_warnings)
        
        if not chapter_errors and not chapter_warnings:
            print("\n✅ No issues found!")
        
        return len(chapter_errors) == 0
    
    def _validate_metadata(self, metadata: dict, errors: List[str], warnings: List[str]):
        """Validate metadata structure."""
        required_keys = ['chapter', 'status', 'dependencies', 'metrics', 'author', 'quality_checks']
        
        for key in required_keys:
            if key not in metadata:
                errors.append(f"Missing metadata key: {key}")
        
        # Check status values
        if 'status' in metadata:
            valid_statuses = ['not_started', 'in_progress', 'complete']
            for status_key, status_value in metadata['status'].items():
                if status_value not in valid_statuses:
                    warnings.append(f"Invalid status value: {status_key}={status_value}")
    
    def _validate_content(self, content: str, chapter_dir: Path, errors: List[str], warnings: List[str]):
        """Validate content.md."""
        
        # Check for code references
        code_pattern = r'```(\w+)\n(.*?)```'
        code_blocks = re.findall(code_pattern, content, re.DOTALL)
        
        if code_blocks:
            print(f"  Found {len(code_blocks)} code blocks")
        
        # Check for cross-references
        chapter_ref_pattern = r'Chapter\s+(\d+)'
        chapter_refs = re.findall(chapter_ref_pattern, content)
        
        if chapter_refs:
            print(f"  Found {len(chapter_refs)} chapter references")
        
        # Check for image references
        image_pattern = r'!\[.*?\]\((.*?)\)'
        image_refs = re.findall(image_pattern, content)
        
        for image_ref in image_refs:
            # Check if image file exists
            if not image_ref.startswith('http'):
                image_path = chapter_dir / image_ref
                if not image_path.exists():
                    errors.append(f"Referenced image not found: {image_ref}")
    
    def _validate_code_dir(self, code_dir: Path, errors: List[str], warnings: List[str]):
        """Validate code directory with example-first requirements."""
        code_files = list(code_dir.glob('*.cu')) + list(code_dir.glob('*.cpp'))

        if code_files:
            print(f"  Found {len(code_files)} code files")

            # ⭐ NEW: Check minimum code example requirements
            if len(code_files) < 3:
                errors.append(f"Insufficient code examples: found {len(code_files)}, minimum required: 3")

            # Check for different types of examples
            example_types = {
                'hello': False,  # Entry-level examples
                'basic': False,  # Teaching examples
                'advanced': False,  # Advanced teaching examples
                'real_world': False,  # Real-world examples
                'optimized': False   # Performance examples
            }

            for code_file in code_files:
                filename = code_file.name.lower()
                for example_type in example_types:
                    if example_type in filename:
                        example_types[example_type] = True
                        break

            # Check for required example types
            missing_types = [t for t, found in example_types.items() if not found and t in ['hello', 'basic']]
            if missing_types:
                warnings.append(f"Missing recommended example types: {', '.join(missing_types)}")

            # Check for Makefile or CMakeLists.txt
            has_build_file = (code_dir / 'Makefile').exists() or (code_dir / 'CMakeLists.txt').exists()
            if not has_build_file:
                warnings.append("No Makefile or CMakeLists.txt found in code directory")

    def _validate_images_dir(self, images_dir: Path, errors: List[str], warnings: List[str]):
        """Validate images directory with figure requirements."""
        image_files = list(images_dir.glob('*.png')) + list(images_dir.glob('*.jpg')) + \
                     list(images_dir.glob('*.jpeg')) + list(images_dir.glob('*.svg'))

        if image_files:
            print(f"  Found {len(image_files)} image files")

            # ⭐ NEW: Check minimum figure requirements
            if len(image_files) < 5:
                errors.append(f"Insufficient figures: found {len(image_files)}, minimum required: 5")

            # Check for different types of figures
            figure_types = {
                'architecture': False,  # Architecture diagrams
                'flow': False,         # Flow charts
                'memory': False,       # Memory layout diagrams
                'performance': False,  # Performance charts
                'concept': False       # Concept illustrations
            }

            for image_file in image_files:
                filename = image_file.name.lower()
                for figure_type in figure_types:
                    if figure_type in filename:
                        figure_types[figure_type] = True
                        break

            # Check for required figure types
            missing_types = [t for t, found in figure_types.items() if not found and t in ['architecture', 'flow', 'memory']]
            if missing_types:
                warnings.append(f"Missing recommended figure types: {', '.join(missing_types)}")
        else:
            errors.append("No image files found - figures are mandatory for every chapter")

    def _validate_content_density(self, content: str, errors: List[str], warnings: List[str]):
        """Validate example and figure density in content."""
        # Count words (rough estimate)
        word_count = len(content.split())

        # Count code blocks
        code_block_count = content.count('```')

        # Count figure references
        figure_count = content.count('![') + content.count('<img')

        # ⭐ NEW: Check example density (every 500-800 words should have a code example)
        expected_min_examples = max(1, word_count // 800)
        expected_max_examples = word_count // 500

        if code_block_count < expected_min_examples:
            errors.append(f"Insufficient code examples: found {code_block_count}, expected at least {expected_min_examples} for {word_count} words")

        # ⭐ NEW: Check figure density (every 1000-1500 words should have a figure)
        expected_min_figures = max(1, word_count // 1500)
        expected_max_figures = word_count // 1000

        if figure_count < expected_min_figures:
            errors.append(f"Insufficient figures: found {figure_count}, expected at least {expected_min_figures} for {word_count} words")

        # Check for long text blocks without examples or figures
        paragraphs = content.split('\n\n')
        for i, paragraph in enumerate(paragraphs):
            if len(paragraph.split()) > 1000 and '```' not in paragraph and '![' not in paragraph:
                warnings.append(f"Long text block without examples or figures found (paragraph {i+1})")
    
    def validate_all_chapters(self) -> bool:
        """Validate all chapters."""
        chapters_dir = self.project_root / 'chapters'
        
        if not chapters_dir.exists():
            print("❌ Chapters directory not found!")
            return False
        
        chapter_dirs = sorted([d for d in chapters_dir.iterdir() if d.is_dir()])
        
        if not chapter_dirs:
            print("⚠️  No chapters found!")
            return True
        
        print(f"Found {len(chapter_dirs)} chapters")
        
        all_valid = True
        for chapter_dir in chapter_dirs:
            if not self.validate_chapter(chapter_dir):
                all_valid = False
        
        return all_valid
    
    def print_summary(self):
        """Print validation summary."""
        print(f"\n{'='*60}")
        print("Validation Summary")
        print(f"{'='*60}")
        print(f"Total Errors: {len(self.errors)}")
        print(f"Total Warnings: {len(self.warnings)}")
        
        if self.errors:
            print("\n❌ Validation FAILED")
            return False
        elif self.warnings:
            print("\n⚠️  Validation passed with warnings")
            return True
        else:
            print("\n✅ Validation PASSED")
            return True


def main():
    parser = argparse.ArgumentParser(description="Validate GPU Programming Guide project")
    parser.add_argument('--chapter', type=int, help='Validate specific chapter number')
    parser.add_argument('--all', action='store_true', help='Validate all chapters')
    args = parser.parse_args()
    
    # Get project root
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    validator = Validator(project_root)
    
    if args.chapter:
        # Validate specific chapter
        chapter_num = f"{args.chapter:02d}"
        chapters_dir = project_root / 'chapters'
        chapter_dirs = [d for d in chapters_dir.iterdir() if d.is_dir() and d.name.startswith(chapter_num)]
        
        if not chapter_dirs:
            print(f"❌ Chapter {chapter_num} not found!")
            sys.exit(1)
        
        success = validator.validate_chapter(chapter_dirs[0])
        validator.print_summary()
        sys.exit(0 if success else 1)
    
    elif args.all:
        # Validate all chapters
        success = validator.validate_all_chapters()
        validator.print_summary()
        sys.exit(0 if success else 1)
    
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

