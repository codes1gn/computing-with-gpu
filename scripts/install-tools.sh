#!/bin/bash

# Installation script for book building tools
# This script installs mdBook, Pandoc, and optionally LaTeX

set -e

echo "=========================================="
echo "GPU 高性能编程深度指南 - 工具安装脚本"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored messages
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}ℹ $1${NC}"
}

# Detect OS
OS="unknown"
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    OS="linux"
elif [[ "$OSTYPE" == "darwin"* ]]; then
    OS="macos"
fi

print_info "检测到操作系统: $OS"
echo ""

# Check if Rust is installed
echo "1. 检查 Rust 环境..."
if command -v cargo &> /dev/null; then
    CARGO_VERSION=$(cargo --version)
    print_success "Rust 已安装: $CARGO_VERSION"
else
    print_info "Rust 未安装，正在安装..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source $HOME/.cargo/env
    print_success "Rust 安装完成"
fi
echo ""

# Install mdBook
echo "2. 安装 mdBook..."
if command -v mdbook &> /dev/null; then
    MDBOOK_VERSION=$(mdbook --version)
    print_success "mdBook 已安装: $MDBOOK_VERSION"
else
    print_info "正在安装 mdBook..."
    cargo install mdbook
    print_success "mdBook 安装完成"
fi
echo ""

# Install Pandoc
echo "3. 安装 Pandoc..."
if command -v pandoc &> /dev/null; then
    PANDOC_VERSION=$(pandoc --version | head -n 1)
    print_success "Pandoc 已安装: $PANDOC_VERSION"
else
    print_info "正在安装 Pandoc..."
    if [[ "$OS" == "macos" ]]; then
        if command -v brew &> /dev/null; then
            brew install pandoc
            print_success "Pandoc 安装完成"
        else
            print_error "未找到 Homebrew，请手动安装 Pandoc: https://pandoc.org/installing.html"
        fi
    elif [[ "$OS" == "linux" ]]; then
        sudo apt-get update
        sudo apt-get install -y pandoc
        print_success "Pandoc 安装完成"
    else
        print_error "不支持的操作系统，请手动安装 Pandoc: https://pandoc.org/installing.html"
    fi
fi
echo ""

# Ask about LaTeX installation
echo "4. LaTeX 安装（可选，用于生成 PDF）"
read -p "是否安装 LaTeX？这将需要较大的磁盘空间（约 5GB）。(y/N): " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    if command -v xelatex &> /dev/null; then
        print_success "LaTeX 已安装"
    else
        print_info "正在安装 LaTeX..."
        if [[ "$OS" == "macos" ]]; then
            if command -v brew &> /dev/null; then
                brew install --cask mactex
                print_success "LaTeX 安装完成"
            else
                print_error "未找到 Homebrew，请手动安装 MacTeX: https://www.tug.org/mactex/"
            fi
        elif [[ "$OS" == "linux" ]]; then
            sudo apt-get install -y \
                texlive-xetex \
                texlive-fonts-recommended \
                texlive-fonts-extra \
                texlive-lang-chinese
            print_success "LaTeX 安装完成"
        else
            print_error "不支持的操作系统，请手动安装 LaTeX"
        fi
    fi
else
    print_info "跳过 LaTeX 安装。注意：没有 LaTeX 将无法生成 PDF。"
fi
echo ""

# Verify installations
echo "=========================================="
echo "验证安装"
echo "=========================================="
echo ""

ALL_OK=true

if command -v mdbook &> /dev/null; then
    print_success "mdBook: $(mdbook --version)"
else
    print_error "mdBook 未正确安装"
    ALL_OK=false
fi

if command -v pandoc &> /dev/null; then
    print_success "Pandoc: $(pandoc --version | head -n 1)"
else
    print_error "Pandoc 未正确安装"
    ALL_OK=false
fi

if command -v xelatex &> /dev/null; then
    print_success "XeLaTeX: $(xelatex --version | head -n 1)"
else
    print_info "XeLaTeX 未安装（可选）"
fi

echo ""

if [ "$ALL_OK" = true ]; then
    echo "=========================================="
    print_success "所有必需工具已安装完成！"
    echo "=========================================="
    echo ""
    echo "下一步："
    echo "  1. 运行 'make serve' 启动本地预览"
    echo "  2. 运行 'make build' 构建 HTML 版本"
    echo "  3. 运行 'make pdf' 生成 PDF（需要 LaTeX）"
    echo "  4. 运行 'make epub' 生成 EPUB"
    echo ""
    echo "详细使用说明请参考 USAGE.md"
else
    echo "=========================================="
    print_error "部分工具安装失败，请检查错误信息"
    echo "=========================================="
    exit 1
fi

