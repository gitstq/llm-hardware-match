"""模型匹配引擎 - 计算VRAM需求、预估速度、质量评分."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .hardware import GPUInfo, HardwareProfile


class QuantizationType(str, Enum):
    """量化类型."""

    Q2_K = "Q2_K"
    Q3_K_S = "Q3_K_S"
    Q3_K_M = "Q3_K_M"
    Q4_K_S = "Q4_K_S"
    Q4_K_M = "Q4_K_M"
    Q5_K_S = "Q5_K_S"
    Q5_K_M = "Q5_K_M"
    Q6_K = "Q6_K"
    Q8_0 = "Q8_0"
    FP16 = "FP16"
    BF16 = "BF16"
    FP32 = "FP32"
    AWQ = "AWQ"
    GPTQ = "GPTQ"


# 量化类型对应的每参数字节数
QUANT_BYTES = {
    QuantizationType.Q2_K: 0.25,
    QuantizationType.Q3_K_S: 0.3125,
    QuantizationType.Q3_K_M: 0.375,
    QuantizationType.Q4_K_S: 0.4375,
    QuantizationType.Q4_K_M: 0.5,
    QuantizationType.Q5_K_S: 0.5625,
    QuantizationType.Q5_K_M: 0.625,
    QuantizationType.Q6_K: 0.75,
    QuantizationType.Q8_0: 1.0,
    QuantizationType.FP16: 2.0,
    QuantizationType.BF16: 2.0,
    QuantizationType.FP32: 4.0,
    QuantizationType.AWQ: 0.5,
    QuantizationType.GPTQ: 0.5,
}

# 量化质量惩罚系数
QUANT_QUALITY_PENALTY = {
    QuantizationType.Q2_K: 0.55,
    QuantizationType.Q3_K_S: 0.62,
    QuantizationType.Q3_K_M: 0.68,
    QuantizationType.Q4_K_S: 0.75,
    QuantizationType.Q4_K_M: 0.82,
    QuantizationType.Q5_K_S: 0.88,
    QuantizationType.Q5_K_M: 0.92,
    QuantizationType.Q6_K: 0.96,
    QuantizationType.Q8_0: 0.99,
    QuantizationType.FP16: 1.0,
    QuantizationType.BF16: 1.0,
    QuantizationType.FP32: 1.0,
    QuantizationType.AWQ: 0.85,
    QuantizationType.GPTQ: 0.85,
}

# GPU内存带宽 (GB/s) - 用于速度预估
GPU_BANDWIDTH = {
    "RTX 4090": 1008,
    "RTX 4080": 716,
    "RTX 4070": 504,
    "RTX 4060": 272,
    "RTX 3090": 936,
    "RTX 3080": 760,
    "RTX 3060": 360,
    "RTX 5090": 1792,
    "RTX 5080": 960,
    "H100": 3350,
    "A100": 2039,
    "APPLE M1": 68,
    "APPLE M2": 100,
    "APPLE M3": 150,
    "APPLE M4": 200,
}


@dataclass
class ModelSpec:
    """模型规格数据类."""

    id: str
    name: str
    params_b: float
    is_moe: bool = False
    active_params_b: Optional[float] = None
    context_length: int = 4096
    is_vision: bool = False
    is_chinese_optimized: bool = False
    benchmark_score: Optional[float] = None
    source: str = "huggingface"
    tags: list[str] = None

    def __post_init__(self):
        if self.tags is None:
            self.tags = []
        if self.is_moe and self.active_params_b is None:
            self.active_params_b = self.params_b * 0.3


@dataclass
class MatchResult:
    """匹配结果数据类."""

    model: ModelSpec
    quant: QuantizationType
    vram_required_mb: int
    vram_fit_type: str  # "full", "partial", "cpu"
    estimated_tok_per_sec: float
    speed_confidence: str  # "high", "medium", "low"
    quality_score: float
    overall_score: float
    can_run: bool
    notes: str = ""


class LLMMatcher:
    """LLM模型匹配器."""

    # 框架开销 (MB)
    FRAMEWORK_OVERHEAD_MB = 512
    # KV缓存每token每参数字节数
    KV_CACHE_BYTES_PER_TOKEN = 0.001
    # 激活层开销系数
    ACTIVATION_OVERHEAD_FACTOR = 0.15

    def __init__(self, hardware: HardwareProfile):
        self.hardware = hardware

    def estimate_vram_required(
        self,
        model: ModelSpec,
        quant: QuantizationType,
        context_length: int = 4096
    ) -> int:
        """估算运行模型所需VRAM (MB)."""
        bytes_per_param = QUANT_BYTES[quant]

        # 权重显存
        effective_params = model.active_params_b if model.is_moe else model.params_b
        weights_mb = int(effective_params * 1e9 * bytes_per_param / (1024 * 1024))

        # KV缓存显存 (使用更合理的估算)
        # KV缓存 = 2 * num_layers * hidden_size * seq_len * bytes_per_element / num_kv_heads_ratio
        # 简化估算: 约占总权重的 10-20%
        kv_cache_mb = int(weights_mb * 0.15)

        # 激活层显存
        activation_mb = int(weights_mb * self.ACTIVATION_OVERHEAD_FACTOR)

        # 总显存需求
        total_mb = weights_mb + kv_cache_mb + activation_mb + self.FRAMEWORK_OVERHEAD_MB

        return total_mb

    def estimate_speed(
        self,
        model: ModelSpec,
        quant: QuantizationType,
        gpu: Optional[GPUInfo] = None
    ) -> tuple[float, str]:
        """预估推理速度 (tokens/sec) 和置信度."""
        if gpu is None:
            if not self.hardware.gpus:
                # CPU模式
                return (2.0, "low")
            gpu = self.hardware.primary_gpu

        # 获取GPU带宽
        bandwidth = GPU_BANDWIDTH.get(gpu.name.upper(), 500)

        # 计算有效参数
        effective_params = model.active_params_b if model.is_moe else model.params_b

        # 量化效率系数
        quant_efficiency = {
            QuantizationType.Q2_K: 0.7,
            QuantizationType.Q3_K_S: 0.75,
            QuantizationType.Q3_K_M: 0.8,
            QuantizationType.Q4_K_S: 0.85,
            QuantizationType.Q4_K_M: 0.9,
            QuantizationType.Q5_K_S: 0.92,
            QuantizationType.Q5_K_M: 0.95,
            QuantizationType.Q6_K: 0.97,
            QuantizationType.Q8_0: 0.99,
            QuantizationType.FP16: 1.0,
            QuantizationType.BF16: 1.0,
            QuantizationType.FP32: 0.8,
            QuantizationType.AWQ: 0.88,
            QuantizationType.GPTQ: 0.88,
        }.get(quant, 0.9)

        # 速度估算公式: tokens/s ≈ bandwidth(GB/s) / model_size_GB * efficiency
        # 实际推理中，每生成1个token需要把所有权重从显存读一遍
        bytes_per_param = QUANT_BYTES[quant]
        # 模型大小(GB) = params_B * bytes_per_param / 1024
        model_size_gb = effective_params * bytes_per_param / 1024
        # 带宽利用率约20-40%，取保守值
        base_speed = bandwidth * 0.25 / model_size_gb
        estimated_speed = base_speed * quant_efficiency
        # 限制最大速度为合理范围 (实际消费级GPU推理上限约100-150 t/s)
        estimated_speed = min(estimated_speed, 120)

        # 置信度判断
        if gpu.name.upper() in GPU_BANDWIDTH:
            confidence = "high"
        elif gpu.is_metal:
            confidence = "medium"
        else:
            confidence = "low"

        # Apple Silicon特殊处理
        if gpu.is_metal:
            estimated_speed *= 0.3  # 统一内存带宽共享

        return (round(estimated_speed, 1), confidence)

    def calculate_quality_score(
        self,
        model: ModelSpec,
        quant: QuantizationType,
        fit_type: str
    ) -> float:
        """计算模型质量评分 (0-100)."""
        score = 0.0

        # 基准分数 (40分)
        if model.benchmark_score:
            score += min(model.benchmark_score * 0.4, 40)
        else:
            # 无基准分数时按参数估算
            score += min(math.log2(model.params_b + 1) * 5, 35)

        # 量化质量 (30分)
        quant_penalty = QUANT_QUALITY_PENALTY[quant]
        score += 30 * quant_penalty

        # 模型新鲜度/优化 (15分)
        if model.is_chinese_optimized:
            score += 8
        if model.is_moe:
            score += 5
        if model.is_vision:
            score += 2

        # 运行适配度 (15分)
        fit_scores = {
            "full": 15,
            "partial": 8,
            "cpu": 3
        }
        score += fit_scores.get(fit_type, 5)

        return round(min(score, 100), 1)

    def determine_fit_type(
        self,
        vram_required: int,
        gpu: Optional[GPUInfo] = None
    ) -> str:
        """确定显存适配类型."""
        if gpu is None:
            if not self.hardware.gpus:
                return "cpu"
            gpu = self.hardware.primary_gpu

        if vram_required <= gpu.vram_free_mb * 0.85:
            return "full"
        elif vram_required <= gpu.vram_total_mb * 1.2:
            return "partial"
        else:
            return "cpu"

    def match_model(
        self,
        model: ModelSpec,
        quant: Optional[QuantizationType] = None,
        prefer_chinese: bool = False
    ) -> MatchResult:
        """匹配单个模型."""
        # 自动选择最佳量化
        if quant is None:
            quant = self._suggest_quantization(model)

        vram_required = self.estimate_vram_required(model, quant)

        gpu = self.hardware.primary_gpu
        fit_type = self.determine_fit_type(vram_required, gpu)

        speed, confidence = self.estimate_speed(model, quant, gpu)

        # CPU模式下速度大幅降低
        if fit_type == "cpu":
            speed *= 0.1
            confidence = "low"

        quality = self.calculate_quality_score(model, quant, fit_type)

        # 综合评分
        speed_factor = min(speed / 10, 2.0)  # 速度加分
        can_run = fit_type in ["full", "partial"] or self.hardware.memory.total_mb > 16000

        overall = quality * (0.7 + 0.15 * speed_factor)
        if fit_type == "cpu":
            overall *= 0.5

        # 中文优化加分
        if prefer_chinese and model.is_chinese_optimized:
            overall *= 1.15

        notes = []
        if fit_type == "partial":
            notes.append("部分卸载到CPU")
        elif fit_type == "cpu":
            notes.append("纯CPU运行，速度较慢")
        if model.is_moe:
            notes.append(f"MoE模型，活跃参数{model.active_params_b}B")

        return MatchResult(
            model=model,
            quant=quant,
            vram_required_mb=vram_required,
            vram_fit_type=fit_type,
            estimated_tok_per_sec=round(speed, 1),
            speed_confidence=confidence,
            quality_score=quality,
            overall_score=round(min(overall, 100), 1),
            can_run=can_run,
            notes="; ".join(notes) if notes else ""
        )

    def _suggest_quantization(self, model: ModelSpec) -> QuantizationType:
        """根据硬件自动推荐量化类型."""
        if not self.hardware.gpus:
            # CPU模式推荐Q4_K_M平衡质量速度
            return QuantizationType.Q4_K_M

        gpu = self.hardware.primary_gpu
        vram = gpu.vram_total_mb

        # 根据显存大小推荐
        if vram >= 24000:
            return QuantizationType.Q5_K_M
        elif vram >= 16000:
            return QuantizationType.Q4_K_M
        elif vram >= 8000:
            return QuantizationType.Q4_K_S
        else:
            return QuantizationType.Q3_K_M

    def find_best_models(
        self,
        models: list[ModelSpec],
        top_n: int = 5,
        prefer_chinese: bool = False,
        min_speed: Optional[float] = None
    ) -> list[MatchResult]:
        """找出最佳匹配的模型列表."""
        results = []

        for model in models:
            # 尝试多种量化
            quants_to_try = [
                QuantizationType.Q5_K_M,
                QuantizationType.Q4_K_M,
                QuantizationType.Q4_K_S,
                QuantizationType.Q3_K_M,
                QuantizationType.Q2_K,
            ]

            best_result = None
            for quant in quants_to_try:
                result = self.match_model(model, quant, prefer_chinese)
                if result.can_run:
                    if best_result is None or result.overall_score > best_result.overall_score:
                        best_result = result

            if best_result:
                if min_speed is None or best_result.estimated_tok_per_sec >= min_speed:
                    results.append(best_result)

        # 按综合评分排序
        results.sort(key=lambda x: x.overall_score, reverse=True)
        return results[:top_n]
