#!/usr/bin/env python3
"""
Pandoc filter to convert relative image paths to absolute GitHub URLs
for PDF/EPUB generation.
"""

import sys
import json
import re
from urllib.parse import quote

# GitHub repository configuration
GITHUB_USER = "codes1gn"
GITHUB_REPO = "computing-with-gpu"
GITHUB_BRANCH = "main"

def process_image(image_path):
    """
    Convert relative image path to absolute GitHub raw URL.
    
    Example:
        images/architecture.png -> 
        https://raw.githubusercontent.com/codes1gn/computing-with-gpu/main/src/XX-chapter/images/architecture.png
    """
    if image_path.startswith(('http://', 'https://', '/')):
        # Already absolute URL or root path
        return image_path
    
    # Convert relative path to GitHub raw URL
    # Assume the path is relative to the chapter directory
    base_url = f"https://raw.githubusercontent.com/{GITHUB_USER}/{GITHUB_REPO}/{GITHUB_BRANCH}"
    
    # If path starts with 'images/', prepend 'src/'
    if image_path.startswith('images/'):
        # This will be handled by the context of where the markdown file is
        return f"{base_url}/src/{image_path}"
    
    return f"{base_url}/{image_path}"

def walk(obj):
    """
    Recursively walk through Pandoc AST and process images.
    """
    if isinstance(obj, dict):
        if obj.get('t') == 'Image':
            # Image format: {'t': 'Image', 'c': [attrs, caption, [url, title]]}
            if 'c' in obj and len(obj['c']) >= 3:
                url_info = obj['c'][2]
                if isinstance(url_info, list) and len(url_info) >= 1:
                    original_url = url_info[0]
                    new_url = process_image(original_url)
                    url_info[0] = new_url
        
        # Recursively process all values
        for key, value in obj.items():
            obj[key] = walk(value)
    
    elif isinstance(obj, list):
        return [walk(item) for item in obj]
    
    return obj

def main():
    """
    Main filter function.
    Reads Pandoc JSON from stdin and writes modified JSON to stdout.
    """
    # Read Pandoc JSON from stdin
    doc = json.load(sys.stdin)
    
    # Process the document
    doc = walk(doc)
    
    # Write modified JSON to stdout
    json.dump(doc, sys.stdout, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    main()

