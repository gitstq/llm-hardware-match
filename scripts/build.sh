#!/bin/bash
set -e

echo "🚀 LLM Hardware Match - 构建脚本"
echo "================================"

# 检查Python版本
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "📦 Python版本: $python_version"

# 创建虚拟环境
echo "🔧 创建虚拟环境..."
python3 -m venv .venv
source .venv/bin/activate

# 安装依赖
echo "📥 安装依赖..."
pip install --upgrade pip
pip install -e ".[dev]"

# 运行测试
echo "🧪 运行测试..."
pytest tests/ -v --cov=llm_hardware_match --cov-report=term-missing

# 代码检查
echo "🔍 代码检查..."
ruff check src/
mypy src/llm_hardware_match/

# 构建Wheel
echo "📦 构建Wheel..."
python -m build

# 打包可执行文件 (可选)
if command -v pyinstaller &> /dev/null; then
    echo "🎁 打包可执行文件..."
    pyinstaller \
        --name llm-match \
        --onefile \
        --hidden-import llm_hardware_match \
        --add-data "frontend:frontend" \
        src/llm_hardware_match/cli/main.py
fi

echo ""
echo "✅ 构建完成!"
echo "📁 输出目录: dist/"
