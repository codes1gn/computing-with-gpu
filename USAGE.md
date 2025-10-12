# 使用指南

本文档介绍如何在本地构建和预览电子书。

## 前置要求

### 必需工具

1. **mdBook** - 用于构建 HTML 版本和本地预览
   ```bash
   # 需要先安装 Rust
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   
   # 安装 mdBook
   cargo install mdbook
   ```

2. **Pandoc** - 用于生成 PDF 和 EPUB
   ```bash
   # macOS
   brew install pandoc
   
   # Ubuntu/Debian
   sudo apt-get install pandoc
   
   # 或从官网下载: https://pandoc.org/installing.html
   ```

3. **LaTeX** - 用于 PDF 生成（可选，仅生成 PDF 时需要）
   ```bash
   # macOS
   brew install --cask mactex
   
   # Ubuntu/Debian
   sudo apt-get install texlive-xetex texlive-fonts-recommended texlive-fonts-extra texlive-lang-chinese
   ```

### 可选工具

- **Git** - 用于版本控制
- **Make** - 用于使用 Makefile 命令

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/codes1gn/computing-with-gpu.git
cd computing-with-gpu
```

### 2. 本地预览

启动本地预览服务器（支持实时热重载）：

```bash
make serve
```

或直接使用 mdBook：

```bash
mdbook serve --open
```

浏览器会自动打开 `http://localhost:3000`。

### 3. 构建 HTML 版本

```bash
make build
```

或：

```bash
mdbook build
```

输出目录：`./book`

### 4. 生成 PDF

```bash
make pdf
```

输出文件：`./book.pdf`

### 5. 生成 EPUB

```bash
make epub
```

输出文件：`./book.epub`

### 6. 清理构建产物

```bash
make clean
```

## 目录结构

```
computing-with-gpu/
├── .github/
│   └── workflows/          # GitHub Actions 工作流
│       ├── deploy-pages.yml    # 部署 GitHub Pages
│       ├── build-pdf.yml       # 构建 PDF
│       └── build-epub.yml      # 构建 EPUB
├── src/                    # 书稿源文件
│   ├── 00-meta/           # 前言、序言等
│   ├── 01-*/              # 第 1 章
│   ├── 02-*/              # 第 2 章
│   ├── ...
│   └── 90-appendix/       # 附录
├── tools/                  # 构建工具
│   ├── pandoc-filter.py   # Pandoc 过滤器
│   └── metadata.yml       # PDF/EPUB 元数据
├── theme/                  # 主题文件
│   ├── github.css         # GitHub Pages 样式
│   └── epub.css           # EPUB 样式
├── SUMMARY.md             # 目录索引
├── book.toml              # mdBook 配置
├── Makefile               # 构建命令
└── README.md              # 项目说明
```

## 常见问题

### Q: mdBook 构建失败

**A:** 检查 `SUMMARY.md` 中的所有链接是否正确，确保所有引用的文件都存在。

### Q: PDF 生成失败

**A:** 
1. 确保安装了 Pandoc 和 LaTeX
2. 检查是否安装了中文字体支持
3. 如果没有中文字体，可以修改 `Makefile` 中的 `-V CJKmainfont` 参数

### Q: 图片在 PDF 中不显示

**A:** 
1. 确保图片路径正确
2. 图片应该使用相对路径
3. Pandoc 过滤器会自动转换为 GitHub raw URL

### Q: 如何添加新章节

**A:**
1. 在 `src/` 目录下创建新的章节目录
2. 在 `SUMMARY.md` 中添加章节链接
3. 运行 `make serve` 预览

## GitHub Pages 部署

### 启用 GitHub Pages

1. 进入仓库的 Settings
2. 找到 Pages 选项
3. Source 选择 "GitHub Actions"
4. 推送代码到 main 分支会自动触发部署

### 访问在线版本

部署成功后，访问：
```
https://codes1gn.github.io/computing-with-gpu
```

## 自动化构建

### GitHub Actions

每次推送到 `main` 分支时，会自动：

1. **部署 GitHub Pages** - 在线阅读版本
2. **构建 PDF** - 上传为 Artifact
3. **构建 EPUB** - 上传为 Artifact

### 发布 Release

创建 Git tag 时会自动发布 Release：

```bash
git tag -a v1.0.0 -m "Release version 1.0.0"
git push origin v1.0.0
```

PDF 和 EPUB 会自动附加到 Release 中。

## 贡献指南

欢迎贡献！请：

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'Add some amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 创建 Pull Request

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。

## 联系方式

- **项目主页**: https://github.com/codes1gn/computing-with-gpu
- **问题反馈**: https://github.com/codes1gn/computing-with-gpu/issues
- **在线阅读**: https://codes1gn.github.io/computing-with-gpu

