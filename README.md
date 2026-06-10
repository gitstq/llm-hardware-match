# 🧠 LLM Hardware Match (智模配)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg" alt="Platform">
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20%7C%20AMD%20%7C%20Apple%20Silicon-orange.svg" alt="GPU">
</p>

<p align="center">
  <b>智能匹配本地LLM与硬件配置的一站式工具</b><br>
  <i>Smart match local LLMs with your hardware - One-stop tool</i>
</p>

---

## 🎉 项目介绍

**智模配 (LLM Hardware Match)** 是一款智能的本地大语言模型硬件匹配工具。它能够：

- 🔍 **自动检测**您的GPU/CPU/内存硬件配置
- 🎯 **智能推荐**最适合您硬件的本地LLM模型
- 🌐 提供**Web可视化仪表盘**直观查看匹配结果
- 🇨🇳 **中文模型优先**支持，针对国内用户优化
- 💰 在购买硬件前**模拟不同GPU**的运行表现

灵感来源于 [whichllm](https://github.com/Andyyyy64/whichllm)，我们在其基础上进行了深度差异化开发，增加了Web UI、中文模型优先、Docker支持等特性。

---

## ✨ 核心特性

| 特性 | 说明 |
|------|------|
| 🖥️ **硬件自动检测** | 支持NVIDIA/AMD/Apple Silicon GPU、CPU、内存自动识别 |
| 🧮 **智能匹配引擎** | 基于VRAM需求、推理速度、质量评分的多维度推荐 |
| 🌐 **Web仪表盘** | 浏览器可视化界面，直观展示匹配结果 |
| 🇨🇳 **中文模型优先** | 内置Qwen、DeepSeek、ChatGLM等中文优化模型 |
| 🔮 **GPU模拟** | 购买前模拟RTX 4090/5090/H100等硬件表现 |
| 📋 **硬件规划** | 反向查询运行指定模型所需的GPU配置 |
| 🐳 **Docker支持** | 一键部署，无需配置Python环境 |
| 📊 **JSON输出** | 支持管道化集成，方便脚本调用 |

---

## 🚀 快速开始

### 安装

```bash
# 使用pip安装
pip install llm-hardware-match

# 或使用uv
uv tool install llm-hardware-match
```

### CLI使用

```bash
# 获取硬件推荐（自动检测）
llm-match recommend

# 模拟指定GPU
llm-match recommend --gpu "RTX 4090"

# 优先中文模型
llm-match recommend --chinese

# 代码专用模型
llm-match recommend --code

# JSON格式输出
llm-match recommend --json

# 查看硬件信息
llm-match hardware-info

# 规划指定模型所需硬件
llm-match plan "Llama-3.1-70B"

# 列出所有支持模型
llm-match list-models
```

### Web界面

```bash
# 启动Web服务
llm-match web

# 指定端口
llm-match web --port 8080
```

然后打开浏览器访问 `http://localhost:8080`

### Docker部署

```bash
# 使用Docker Compose
cd docker
docker-compose up -d

# 或直接运行
docker run -p 8080:8080 gitstq/llm-hardware-match
```

---

## 📖 详细使用指南

### 硬件检测

工具会自动检测以下硬件信息：

- **GPU**: NVIDIA (CUDA)、AMD (ROCm)、Apple Silicon (Metal)
- **CPU**: 型号、核心数、频率、AVX支持
- **内存**: 总容量、可用容量、使用率

### 模型匹配算法

匹配引擎综合考虑以下因素：

1. **VRAM需求** = 权重 + KV缓存 + 激活层 + 框架开销
2. **推理速度** = 基于GPU内存带宽的保守估算
3. **质量评分** = 基准分数 × 量化惩罚 × 适配度
4. **综合评分** = 质量分 + 速度加成 + 中文优化加成

### 支持的模型

内置20+热门模型，包括：

**中文优化**: Qwen2.5系列、DeepSeek-V3/R1、ChatGLM-4、Yi-1.5
**通用英文**: Llama 3.1/3.3、Mistral、Mixtral
**代码专用**: StarCoder2、DeepSeek-Coder
**视觉模型**: Qwen2-VL、LLaVA

---

## 💡 设计思路与迭代规划

### 架构设计

```
llm-hardware-match/
├── src/llm_hardware_match/
│   ├── core/          # 硬件检测 + 匹配引擎
│   ├── cli/           # Typer命令行
│   ├── web/           # FastAPI Web服务
│   ├── models/        # 模型数据库
│   └── utils/         # 工具函数
├── tests/             # pytest测试
├── docker/            # Docker配置
└── scripts/           # 构建脚本
```

### 迭代规划

- [x] v1.0.0 - 基础硬件检测 + CLI + Web UI
- [ ] v1.1.0 - HuggingFace API实时同步模型数据
- [ ] v1.2.0 - 模型一键下载 + 启动聊天
- [ ] v1.3.0 - 支持更多量化格式 (AWQ/GPTQ)
- [ ] v2.0.0 - 多GPU并行推理规划

---

## 📦 打包与部署指南

### 从源码安装

```bash
git clone https://github.com/gitstq/llm-hardware-match.git
cd llm-hardware-match
pip install -e ".[dev]"
pytest
```

### 构建Wheel

```bash
python -m build
```

### 打包可执行文件

```bash
pyinstaller --name llm-match --onefile src/llm_hardware_match/cli/main.py
```

---

## 🤝 贡献指南

欢迎提交Issue和PR！

1. Fork本仓库
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'feat: add amazing feature'`)
4. 推送分支 (`git push origin feature/amazing-feature`)
5. 创建Pull Request

---

## 📄 开源协议

本项目采用 [MIT License](LICENSE) 开源协议。

---

<p align="center">
  Made with ❤️ by AI Developer<br>
  <a href="https://github.com/gitstq/llm-hardware-match">GitHub</a> |
  <a href="https://github.com/gitstq/llm-hardware-match/releases">Releases</a> |
  <a href="https://github.com/gitstq/llm-hardware-match/issues">Issues</a>
</p>
