# 快速开始指南

本指南帮助你快速启用 GitHub Pages 并开始使用电子书功能。

## 🚀 三步启用 GitHub Pages

### 步骤 1: 推送代码到 GitHub

```bash
# 查看改动
git status

# 添加所有文件
git add .

# 提交
git commit -m "feat: 改造为 GitHub 电子书结构"

# 推送到 main 分支
git push origin main
```

### 步骤 2: 启用 GitHub Pages

1. 打开你的 GitHub 仓库页面
2. 点击 **Settings**（设置）
3. 在左侧菜单找到 **Pages**
4. 在 **Source** 下拉菜单中选择 **GitHub Actions**
5. 点击 **Save**（保存）

### 步骤 3: 等待部署完成

1. 进入 **Actions** 标签页
2. 查看 "Deploy to GitHub Pages" 工作流
3. 等待绿色勾号（约 2-3 分钟）
4. 访问：https://codes1gn.github.io/computing-with-gpu

🎉 完成！你的电子书现在已经在线了！

---

## 📖 本地预览（可选）

如果你想在本地预览电子书：

### 1. 安装工具

```bash
# 运行自动安装脚本
chmod +x scripts/install-tools.sh
./scripts/install-tools.sh
```

或手动安装：

```bash
# 安装 Rust（如果没有）
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source $HOME/.cargo/env

# 安装 mdBook
cargo install mdbook
```

### 2. 启动预览

```bash
# 启动本地服务器（支持热重载）
make serve

# 或直接使用 mdBook
mdbook serve --open
```

浏览器会自动打开 http://localhost:3000

---

## 📄 生成 PDF/EPUB（可选）

### 生成 PDF

```bash
# 需要先安装 Pandoc 和 LaTeX
make pdf
```

输出：`./book.pdf`

### 生成 EPUB

```bash
# 需要先安装 Pandoc
make epub
```

输出：`./book.epub`

---

## 🔄 自动化构建

每次推送到 `main` 分支时，GitHub Actions 会自动：

1. ✅ 构建并部署 GitHub Pages
2. ✅ 生成 PDF（可在 Actions 页面下载）
3. ✅生成 EPUB（可在 Actions 页面下载）

### 发布 Release

创建 Git tag 时会自动发布 Release：

```bash
# 创建 tag
git tag -a v1.0.0 -m "Release version 1.0.0"

# 推送 tag
git push origin v1.0.0
```

PDF 和 EPUB 会自动附加到 Release 中。

---

## 📚 更多信息

- **完整安装指南**：[INSTALL.md](INSTALL.md)
- **详细使用说明**：[USAGE.md](USAGE.md)
- **改造完成报告**：[EBOOK_SETUP_COMPLETE.md](EBOOK_SETUP_COMPLETE.md)

---

## ❓ 常见问题

### Q: GitHub Pages 显示 404

**A:** 
1. 确保在 Settings → Pages 中启用了 GitHub Actions
2. 检查 Actions 是否成功运行
3. 等待几分钟后刷新页面

### Q: 如何更新内容

**A:**
1. 编辑 `src/` 目录下的 Markdown 文件
2. 提交并推送到 GitHub
3. GitHub Actions 会自动重新部署

### Q: 如何添加新章节

**A:**
1. 在 `src/` 目录下创建新的章节目录
2. 在 `SUMMARY.md` 中添加章节链接
3. 推送到 GitHub

### Q: 本地预览不工作

**A:**
1. 确保安装了 mdBook：`mdbook --version`
2. 检查 `SUMMARY.md` 中的所有链接是否正确
3. 运行 `mdbook build` 查看详细错误

---

## 🎯 下一步

1. ✅ 推送代码到 GitHub
2. ✅ 启用 GitHub Pages
3. ✅ 访问在线版本
4. 📝 开始编写内容
5. 🚀 享受自动化构建！

---

**需要帮助？** 查看 [USAGE.md](USAGE.md) 或提交 [Issue](https://github.com/codes1gn/computing-with-gpu/issues)

