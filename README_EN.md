# 🧠 LLM Hardware Match

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg" alt="Platform">
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20%7C%20AMD%20%7C%20Apple%20Silicon-orange.svg" alt="GPU">
</p>

<p align="center">
  <b>Smart match local LLMs with your hardware - One-stop tool</b>
</p>

---

## 🎉 Introduction

**LLM Hardware Match** is an intelligent local large language model hardware matching tool that can:

- 🔍 **Auto-detect** your GPU/CPU/RAM hardware configuration
- 🎯 **Smart recommend** the best local LLM models for your hardware
- 🌐 Provide **Web visualization dashboard** for intuitive results
- 🇨🇳 **Chinese model priority** support, optimized for Chinese users
- 💰 **Simulate different GPUs** before purchase

Inspired by [whichllm](https://github.com/Andyyyy64/whichllm), we developed deep differentiation with Web UI, Chinese model priority, Docker support, and more.

---

## ✨ Core Features

| Feature | Description |
|---------|-------------|
| 🖥️ **Hardware Auto-detect** | Support NVIDIA/AMD/Apple Silicon GPU, CPU, Memory |
| 🧮 **Smart Matching Engine** | Multi-dimensional recommendation based on VRAM, speed, quality |
| 🌐 **Web Dashboard** | Browser visualization interface |
| 🇨🇳 **Chinese Models Priority** | Built-in Qwen, DeepSeek, ChatGLM support |
| 🔮 **GPU Simulation** | Simulate RTX 4090/5090/H100 performance before buying |
| 📋 **Hardware Planning** | Query required GPU for specific models |
| 🐳 **Docker Support** | One-click deployment |
| 📊 **JSON Output** | Pipeline integration support |

---

## 🚀 Quick Start

### Installation

```bash
pip install llm-hardware-match
```

### CLI Usage

```bash
# Get hardware recommendations (auto-detect)
llm-match recommend

# Simulate specific GPU
llm-match recommend --gpu "RTX 4090"

# Chinese models priority
llm-match recommend --chinese

# Code-specific models
llm-match recommend --code

# JSON output
llm-match recommend --json

# View hardware info
llm-match hardware-info

# Plan hardware for model
llm-match plan "Llama-3.1-70B"
```

### Web Interface

```bash
llm-match web --port 8080
```

Open browser at `http://localhost:8080`

---

## 📦 Deployment

### Docker

```bash
cd docker
docker-compose up -d
```

### From Source

```bash
git clone https://github.com/gitstq/llm-hardware-match.git
cd llm-hardware-match
pip install -e ".[dev]"
pytest
```

---

## 📄 License

[MIT License](LICENSE)

---

<p align="center">
  Made with ❤️ by AI Developer
</p>
