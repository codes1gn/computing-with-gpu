#!/bin/bash

# Script to check if the ebook setup is complete and ready

set -e

echo "=========================================="
echo "GitHub 电子书设置检查"
echo "=========================================="
echo ""

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}ℹ $1${NC}"
}

ALL_OK=true

# Check directory structure
echo "1. 检查目录结构..."
if [ -d "src" ]; then
    print_success "src/ 目录存在"
else
    print_error "src/ 目录不存在"
    ALL_OK=false
fi

if [ -d "src/00-meta" ]; then
    print_success "src/00-meta/ 目录存在"
else
    print_error "src/00-meta/ 目录不存在"
    ALL_OK=false
fi

if [ -d "src/90-appendix" ]; then
    print_success "src/90-appendix/ 目录存在"
else
    print_error "src/90-appendix/ 目录不存在"
    ALL_OK=false
fi

if [ -d ".github/workflows" ]; then
    print_success ".github/workflows/ 目录存在"
else
    print_error ".github/workflows/ 目录不存在"
    ALL_OK=false
fi

if [ -d "tools" ]; then
    print_success "tools/ 目录存在"
else
    print_error "tools/ 目录不存在"
    ALL_OK=false
fi

if [ -d "theme" ]; then
    print_success "theme/ 目录存在"
else
    print_error "theme/ 目录不存在"
    ALL_OK=false
fi
echo ""

# Check required files
echo "2. 检查必需文件..."
REQUIRED_FILES=(
    "SUMMARY.md"
    "book.toml"
    "Makefile"
    "LICENSE"
    ".github/workflows/deploy-pages.yml"
    ".github/workflows/build-pdf.yml"
    ".github/workflows/build-epub.yml"
    "tools/pandoc-filter.py"
    "tools/metadata.yml"
    "theme/github.css"
    "theme/epub.css"
    "src/00-meta/foreword.md"
    "src/00-meta/preface.md"
)

for file in "${REQUIRED_FILES[@]}"; do
    if [ -f "$file" ]; then
        print_success "$file"
    else
        print_error "$file 不存在"
        ALL_OK=false
    fi
done
echo ""

# Check documentation files
echo "3. 检查文档文件..."
DOC_FILES=(
    "README.md"
    "USAGE.md"
    "INSTALL.md"
    "QUICKSTART.md"
    "EBOOK_SETUP_COMPLETE.md"
    "GITHUB_EBOOK_MIGRATION_SUMMARY.md"
)

for file in "${DOC_FILES[@]}"; do
    if [ -f "$file" ]; then
        print_success "$file"
    else
        print_info "$file 不存在（可选）"
    fi
done
echo ""

# Check SUMMARY.md content
echo "4. 检查 SUMMARY.md 内容..."
if [ -f "SUMMARY.md" ]; then
    if grep -q "src/00-meta/foreword.md" SUMMARY.md; then
        print_success "SUMMARY.md 包含前言链接"
    else
        print_error "SUMMARY.md 缺少前言链接"
        ALL_OK=false
    fi
    
    if grep -q "src/01-" SUMMARY.md; then
        print_success "SUMMARY.md 包含章节链接"
    else
        print_error "SUMMARY.md 缺少章节链接"
        ALL_OK=false
    fi
fi
echo ""

# Check tools installation
echo "5. 检查工具安装..."
if command -v mdbook &> /dev/null; then
    print_success "mdBook 已安装: $(mdbook --version)"
else
    print_info "mdBook 未安装（本地预览需要）"
fi

if command -v pandoc &> /dev/null; then
    print_success "Pandoc 已安装: $(pandoc --version | head -n 1)"
else
    print_info "Pandoc 未安装（生成 PDF/EPUB 需要）"
fi

if command -v xelatex &> /dev/null; then
    print_success "XeLaTeX 已安装"
else
    print_info "XeLaTeX 未安装（生成 PDF 需要）"
fi
echo ""

# Check Git status
echo "6. 检查 Git 状态..."
if [ -d ".git" ]; then
    print_success "Git 仓库已初始化"
    
    # Check if there are uncommitted changes
    if [ -n "$(git status --porcelain)" ]; then
        print_info "有未提交的更改"
        echo ""
        echo "   运行以下命令提交更改："
        echo "   git add ."
        echo "   git commit -m 'feat: 改造为 GitHub 电子书结构'"
        echo "   git push origin main"
    else
        print_success "没有未提交的更改"
    fi
else
    print_error "不是 Git 仓库"
    ALL_OK=false
fi
echo ""

# Summary
echo "=========================================="
if [ "$ALL_OK" = true ]; then
    print_success "所有检查通过！"
    echo "=========================================="
    echo ""
    echo "下一步："
    echo "  1. 如果有未提交的更改，运行："
    echo "     git add . && git commit -m 'feat: 改造为 GitHub 电子书结构' && git push"
    echo ""
    echo "  2. 启用 GitHub Pages："
    echo "     - 进入仓库 Settings → Pages"
    echo "     - Source 选择 'GitHub Actions'"
    echo ""
    echo "  3. 访问在线版本："
    echo "     https://codes1gn.github.io/computing-with-gpu"
    echo ""
    echo "详细说明请查看 QUICKSTART.md"
else
    print_error "部分检查失败，请修复上述问题"
    echo "=========================================="
    exit 1
fi

