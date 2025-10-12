# 安装指南

本文档介绍如何安装构建电子书所需的工具。

## 方法一：使用安装脚本（推荐）

我们提供了自动安装脚本，可以一键安装所有必需工具：

```bash
chmod +x scripts/install-tools.sh
./scripts/install-tools.sh
```

## 方法二：手动安装

### 1. 安装 Rust 和 Cargo

mdBook 需要 Rust 环境。

```bash
# 安装 Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# 重新加载环境变量
source $HOME/.cargo/env
```

### 2. 安装 mdBook

```bash
cargo install mdbook
```

### 3. 安装 Pandoc

#### macOS

```bash
brew install pandoc
```

#### Ubuntu/Debian

```bash
sudo apt-get update
sudo apt-get install -y pandoc
```

#### 其他系统

访问 [Pandoc 官网](https://pandoc.org/installing.html) 下载对应版本。

### 4. 安装 LaTeX（可选，仅生成 PDF 需要）

#### macOS

```bash
brew install --cask mactex
```

#### Ubuntu/Debian

```bash
sudo apt-get install -y \
    texlive-xetex \
    texlive-fonts-recommended \
    texlive-fonts-extra \
    texlive-lang-chinese
```

## 验证安装

运行以下命令验证工具是否正确安装：

```bash
# 检查 mdBook
mdbook --version

# 检查 Pandoc
pandoc --version

# 检查 XeLaTeX（可选）
xelatex --version
```

## 快速测试

安装完成后，可以运行以下命令测试：

```bash
# 构建 HTML 版本
make build

# 启动本地预览
make serve
```

## 故障排除

### mdBook 命令找不到

确保 Cargo 的 bin 目录在 PATH 中：

```bash
export PATH="$HOME/.cargo/bin:$PATH"
```

建议将此行添加到 `~/.bashrc` 或 `~/.zshrc`。

### Pandoc 版本过低

确保 Pandoc 版本 >= 2.0：

```bash
pandoc --version
```

如果版本过低，请从官网下载最新版本。

### PDF 生成失败

1. 确保安装了 XeLaTeX
2. 确保安装了中文字体支持
3. 检查 `tools/metadata.yml` 中的字体设置

### 权限问题

如果遇到权限问题，可能需要使用 `sudo`：

```bash
sudo apt-get install pandoc
```

## 下一步

安装完成后，请参考 [USAGE.md](USAGE.md) 了解如何使用这些工具。

