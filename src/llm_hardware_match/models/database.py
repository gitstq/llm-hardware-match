"""模型数据库 - 内置热门模型 + HuggingFace API同步."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from ..core.matcher import ModelSpec

# 内置热门模型数据库
BUILTIN_MODELS = [
    # Qwen系列 (中文优化)
    ModelSpec("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B", 7.6, is_chinese_optimized=True,
              benchmark_score=72.5, tags=["chat", "chinese"]),
    ModelSpec("Qwen/Qwen2.5-14B-Instruct", "Qwen2.5-14B", 14.8, is_chinese_optimized=True,
              benchmark_score=79.2, tags=["chat", "chinese"]),
    ModelSpec("Qwen/Qwen2.5-32B-Instruct", "Qwen2.5-32B", 32.2, is_chinese_optimized=True,
              benchmark_score=83.5, tags=["chat", "chinese"]),
    ModelSpec("Qwen/Qwen2.5-72B-Instruct", "Qwen2.5-72B", 72.7, is_chinese_optimized=True,
              benchmark_score=86.1, tags=["chat", "chinese"]),
    ModelSpec("Qwen/Qwen3-30B-A3B", "Qwen3-30B-A3B", 30.0, is_moe=True,
              active_params_b=3.0, is_chinese_optimized=True,
              benchmark_score=84.3, tags=["chat", "chinese", "moe"]),

    # DeepSeek系列 (中文优化)
    ModelSpec("deepseek-ai/DeepSeek-V3", "DeepSeek-V3", 671.0, is_moe=True,
              active_params_b=37.0, is_chinese_optimized=True,
              benchmark_score=88.5, tags=["chat", "chinese", "moe"]),
    ModelSpec("deepseek-ai/DeepSeek-R1", "DeepSeek-R1", 671.0, is_moe=True,
              active_params_b=37.0, is_chinese_optimized=True,
              benchmark_score=89.2, tags=["chat", "chinese", "moe", "reasoning"]),
    ModelSpec("deepseek-ai/DeepSeek-Coder-V2", "DeepSeek-Coder-V2", 236.0, is_moe=True,
              active_params_b=21.0, is_chinese_optimized=True,
              benchmark_score=85.1, tags=["code", "chinese", "moe"]),

    # ChatGLM系列 (中文优化)
    ModelSpec("THUDM/glm-4-9b-chat", "GLM-4-9B", 9.0, is_chinese_optimized=True,
              benchmark_score=74.8, tags=["chat", "chinese"]),
    ModelSpec("THUDM/glm-4-32b-chat", "GLM-4-32B", 32.0, is_chinese_optimized=True,
              benchmark_score=82.1, tags=["chat", "chinese"]),

    # Llama系列
    ModelSpec("meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1-8B", 8.0,
              benchmark_score=73.2, tags=["chat", "english"]),
    ModelSpec("meta-llama/Llama-3.1-70B-Instruct", "Llama-3.1-70B", 70.6,
              benchmark_score=85.8, tags=["chat", "english"]),
    ModelSpec("meta-llama/Llama-3.3-70B-Instruct", "Llama-3.3-70B", 70.6,
              benchmark_score=86.5, tags=["chat", "english"]),

    # Mistral系列
    ModelSpec("mistralai/Mistral-7B-Instruct-v0.3", "Mistral-7B", 7.3,
              benchmark_score=71.5, tags=["chat", "english"]),
    ModelSpec("mistralai/Mixtral-8x7B-Instruct-v0.1", "Mixtral-8x7B", 47.0,
              is_moe=True, active_params_b=13.0,
              benchmark_score=78.9, tags=["chat", "english", "moe"]),
    ModelSpec("mistralai/Mixtral-8x22B-Instruct-v0.1", "Mixtral-8x22B", 141.0,
              is_moe=True, active_params_b=39.0,
              benchmark_score=84.2, tags=["chat", "english", "moe"]),

    # Yi系列 (中文优化)
    ModelSpec("01-ai/Yi-1.5-9B-Chat", "Yi-1.5-9B", 9.0, is_chinese_optimized=True,
              benchmark_score=73.8, tags=["chat", "chinese"]),
    ModelSpec("01-ai/Yi-1.5-34B-Chat", "Yi-1.5-34B", 34.0, is_chinese_optimized=True,
              benchmark_score=81.5, tags=["chat", "chinese"]),

    # Code专用模型
    ModelSpec("bigcode/starcoder2-15b", "StarCoder2-15B", 15.5,
              benchmark_score=76.2, tags=["code", "english"]),
    ModelSpec("Qwen/Qwen2.5-Coder-14B-Instruct", "Qwen2.5-Coder-14B", 14.2,
              is_chinese_optimized=True, benchmark_score=80.1,
              tags=["code", "chinese"]),

    # 视觉模型
    ModelSpec("Qwen/Qwen2-VL-7B-Instruct", "Qwen2-VL-7B", 7.6,
              is_vision=True, is_chinese_optimized=True,
              benchmark_score=75.3, tags=["vision", "chinese"]),
    ModelSpec("llava-hf/llava-1.5-7b-hf", "LLaVA-1.5-7B", 7.0,
              is_vision=True, benchmark_score=68.5, tags=["vision", "english"]),
]


class ModelDatabase:
    """模型数据库管理器."""

    CACHE_DIR = Path.home() / ".cache" / "llm-hardware-match"
    CACHE_FILE = CACHE_DIR / "models_cache.json"
    CACHE_TTL_HOURS = 6

    def __init__(self):
        self.models: list[ModelSpec] = []
        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._load_models()

    def _load_models(self) -> None:
        """加载模型数据."""
        # 先加载内置模型
        self.models = list(BUILTIN_MODELS)

        # 尝试加载缓存
        if self.CACHE_FILE.exists():
            try:
                import time
                mtime = self.CACHE_FILE.stat().st_mtime
                age_hours = (time.time() - mtime) / 3600

                if age_hours < self.CACHE_TTL_HOURS:
                    with open(self.CACHE_FILE, "r", encoding="utf-8") as f:
                        cache_data = json.load(f)
                        for item in cache_data.get("models", []):
                            self.models.append(ModelSpec(**item))
            except (json.JSONDecodeError, TypeError):
                pass

    def save_cache(self) -> None:
        """保存模型缓存."""
        cache_data = {
            "models": [
                {
                    "id": m.id,
                    "name": m.name,
                    "params_b": m.params_b,
                    "is_moe": m.is_moe,
                    "active_params_b": m.active_params_b,
                    "context_length": m.context_length,
                    "is_vision": m.is_vision,
                    "is_chinese_optimized": m.is_chinese_optimized,
                    "benchmark_score": m.benchmark_score,
                    "source": m.source,
                    "tags": m.tags,
                }
                for m in self.models
            ]
        }
        with open(self.CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)

    def get_models_by_tag(self, tag: str) -> list[ModelSpec]:
        """按标签筛选模型."""
        return [m for m in self.models if tag in m.tags]

    def get_chinese_models(self) -> list[ModelSpec]:
        """获取中文优化模型."""
        return [m for m in self.models if m.is_chinese_optimized]

    def get_code_models(self) -> list[ModelSpec]:
        """获取代码专用模型."""
        return self.get_models_by_tag("code")

    def get_vision_models(self) -> list[ModelSpec]:
        """获取视觉模型."""
        return [m for m in self.models if m.is_vision]

    def search_models(self, query: str) -> list[ModelSpec]:
        """搜索模型."""
        query = query.lower()
        return [
            m for m in self.models
            if query in m.name.lower() or query in m.id.lower()
            or any(query in t.lower() for t in m.tags)
        ]

    def add_model(self, model: ModelSpec) -> None:
        """添加自定义模型."""
        # 避免重复
        if not any(m.id == model.id for m in self.models):
            self.models.append(model)
            self.save_cache()
