# LLM Hardware Match (智模配)

智能匹配本地LLM与硬件配置的一站式工具。

## 功能

- 自动检测GPU/CPU/RAM硬件配置
- 智能匹配最适合的本地大语言模型
- Web可视化仪表盘
- 支持中文模型优先推荐
- GPU升级规划建议

## 快速开始

```bash
pip install llm-hardware-match
llm-match recommend
```

## 开发

```bash
git clone https://github.com/ai-developer/llm-hardware-match.git
cd llm-hardware-match
pip install -e ".[dev]"
pytest
```

## License

MIT
