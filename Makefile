.PHONY: help serve build pdf epub clean install

# Default target
help:
	@echo "GPU 高性能编程深度指南 - 构建命令"
	@echo ""
	@echo "可用命令："
	@echo "  make install    - 安装必要的工具（mdBook, Pandoc）"
	@echo "  make serve      - 启动本地预览服务器（实时热重载）"
	@echo "  make build      - 构建 HTML 版本"
	@echo "  make pdf        - 生成 PDF 版本"
	@echo "  make epub       - 生成 EPUB 版本"
	@echo "  make clean      - 清理构建产物"
	@echo ""

# Install required tools
install:
	@echo "检查并安装必要工具..."
	@command -v mdbook >/dev/null 2>&1 || { \
		echo "安装 mdBook..."; \
		cargo install mdbook || { \
			echo "错误: 需要先安装 Rust/Cargo"; \
			echo "访问 https://rustup.rs/ 安装 Rust"; \
			exit 1; \
		}; \
	}
	@command -v pandoc >/dev/null 2>&1 || { \
		echo "安装 Pandoc..."; \
		echo "请手动安装 Pandoc: https://pandoc.org/installing.html"; \
		exit 1; \
	}
	@echo "所有工具已就绪！"

# Serve the book locally with live reload
serve:
	@echo "合并章节内容..."
	@python3 scripts/merge-chapters.py
	@echo "启动本地预览服务器..."
	@echo "访问 http://localhost:3000"
	mdbook serve --open

# Build HTML version
build:
	@echo "合并章节内容..."
	@python3 scripts/merge-chapters.py
	@echo "构建 HTML 版本..."
	mdbook build
	@echo "构建完成！输出目录: ./book"

# Build PDF version
pdf:
	@echo "构建 PDF 版本..."
	@mkdir -p /tmp/book-content
	@echo "收集 Markdown 文件..."
	@cp src/00-meta/foreword.md /tmp/book-content/00-foreword.md
	@cp src/00-meta/preface.md /tmp/book-content/01-preface.md
	@for i in 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24; do \
		chapter_dir=$$(ls -d src/$$i-* 2>/dev/null | head -1); \
		if [ -d "$$chapter_dir" ]; then \
			cp "$$chapter_dir/README.md" "/tmp/book-content/$$i-chapter.md"; \
		fi; \
	done
	@cp src/90-appendix/A-glossary.md /tmp/book-content/90-glossary.md
	@cp src/90-appendix/B-references.md /tmp/book-content/91-references.md
	@echo "生成 PDF..."
	@cd /tmp/book-content && \
		pandoc *.md -o book.pdf \
			--metadata-file=$(PWD)/tools/metadata.yml \
			--pdf-engine=xelatex \
			--toc \
			--highlight-style tango \
			--number-sections \
			-V CJKmainfont="Noto Sans CJK SC" \
			-V geometry:margin=2.5cm 2>/dev/null || \
		pandoc *.md -o book.pdf \
			--metadata-file=$(PWD)/tools/metadata.yml \
			--pdf-engine=xelatex \
			--toc \
			--highlight-style tango \
			--number-sections \
			-V geometry:margin=2.5cm
	@mv /tmp/book-content/book.pdf ./book.pdf
	@rm -rf /tmp/book-content
	@echo "PDF 生成完成: ./book.pdf"

# Build EPUB version
epub:
	@echo "构建 EPUB 版本..."
	@mkdir -p /tmp/book-content
	@echo "收集 Markdown 文件..."
	@cp src/00-meta/foreword.md /tmp/book-content/00-foreword.md
	@cp src/00-meta/preface.md /tmp/book-content/01-preface.md
	@for i in 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24; do \
		chapter_dir=$$(ls -d src/$$i-* 2>/dev/null | head -1); \
		if [ -d "$$chapter_dir" ]; then \
			cp "$$chapter_dir/README.md" "/tmp/book-content/$$i-chapter.md"; \
		fi; \
	done
	@cp src/90-appendix/A-glossary.md /tmp/book-content/90-glossary.md
	@cp src/90-appendix/B-references.md /tmp/book-content/91-references.md
	@echo "生成 EPUB..."
	@cd /tmp/book-content && \
		pandoc *.md -o book.epub \
			--metadata-file=$(PWD)/tools/metadata.yml \
			--toc \
			--toc-depth=3 \
			--css=$(PWD)/theme/epub.css
	@mv /tmp/book-content/book.epub ./book.epub
	@rm -rf /tmp/book-content
	@echo "EPUB 生成完成: ./book.epub"

# Clean build artifacts
clean:
	@echo "清理构建产物..."
	@rm -rf book/
	@rm -f book.pdf book.epub
	@rm -rf /tmp/book-content
	@echo "清理完成！"

