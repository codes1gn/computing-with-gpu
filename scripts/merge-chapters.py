#!/usr/bin/env python3
"""
Merge chapter sections into a single content file for mdBook.

This script:
1. Finds all chapters in src/
2. For each chapter, merges all section_*.md files into a single chapter.md
3. Preserves the order of sections
"""

import os
import re
import glob
from pathlib import Path

def get_chapter_title(readme_path):
    """Extract chapter title from README.md"""
    try:
        with open(readme_path, 'r', encoding='utf-8') as f:
            for line in f:
                # Look for "# Chapter XX: Title"
                match = re.match(r'^#\s+Chapter\s+\d+:\s+(.+)$', line.strip())
                if match:
                    return match.group(1)
                # Also try "章节标题" field
                match = re.match(r'^-\s+\*\*章节标题\*\*[：:]\s*(.+)$', line.strip())
                if match:
                    return match.group(1)
    except Exception as e:
        print(f"Warning: Could not read title from {readme_path}: {e}")
    return None

def merge_chapter_sections(chapter_dir):
    """Merge all section_*.md files in a chapter into chapter.md"""
    chapter_path = Path(chapter_dir)
    content_dir = chapter_path / 'content'
    
    if not content_dir.exists():
        print(f"No content directory in {chapter_dir}")
        return False
    
    # Find all section files
    section_files = sorted(content_dir.glob('section_*.md'))
    
    if not section_files:
        print(f"No section files in {chapter_dir}/content")
        return False
    
    # Get chapter title from README
    readme_path = chapter_path / 'README.md'
    chapter_title = get_chapter_title(readme_path)
    
    # Extract chapter number from directory name
    chapter_num = re.search(r'^(\d+)-', chapter_path.name)
    if chapter_num:
        chapter_num = chapter_num.group(1)
    else:
        chapter_num = "??"
    
    # Create merged content
    output_path = chapter_path / 'chapter.md'
    
    with open(output_path, 'w', encoding='utf-8') as outfile:
        # Write chapter header
        if chapter_title:
            outfile.write(f"# Chapter {chapter_num}: {chapter_title}\n\n")
        else:
            outfile.write(f"# Chapter {chapter_num}\n\n")
        
        # Merge all sections
        for i, section_file in enumerate(section_files):
            print(f"  Merging {section_file.name}...")
            
            with open(section_file, 'r', encoding='utf-8') as infile:
                content = infile.read()
                
                # Remove the top-level heading from sections (they start with #)
                # We'll keep everything else
                lines = content.split('\n')
                
                # Skip the first heading if it exists
                if lines and lines[0].startswith('#'):
                    # Find where the actual content starts
                    content_start = 1
                    while content_start < len(lines) and not lines[content_start].strip():
                        content_start += 1
                    content = '\n'.join(lines[content_start:])
                
                outfile.write(content)
                
                # Add spacing between sections
                if i < len(section_files) - 1:
                    outfile.write('\n\n---\n\n')
    
    print(f"✓ Created {output_path}")
    return True

def main():
    """Main function"""
    print("=" * 60)
    print("Merging chapter sections for mdBook")
    print("=" * 60)
    print()
    
    src_dir = Path('src')
    
    if not src_dir.exists():
        print("Error: src/ directory not found")
        return 1
    
    # Find all chapter directories (numbered directories)
    chapter_dirs = sorted([d for d in src_dir.iterdir() 
                          if d.is_dir() and re.match(r'^\d{2}-', d.name)])
    
    if not chapter_dirs:
        print("No chapter directories found")
        return 1
    
    print(f"Found {len(chapter_dirs)} chapters\n")
    
    success_count = 0
    for chapter_dir in chapter_dirs:
        print(f"Processing {chapter_dir.name}...")
        if merge_chapter_sections(chapter_dir):
            success_count += 1
        print()
    
    print("=" * 60)
    print(f"Completed: {success_count}/{len(chapter_dirs)} chapters merged")
    print("=" * 60)
    
    return 0 if success_count == len(chapter_dirs) else 1

if __name__ == '__main__':
    exit(main())

