"""模型匹配引擎测试."""

import pytest

from llm_hardware_match.core.hardware import CPUInfo, GPUInfo, HardwareProfile, MemoryInfo, simulate_gpu
from llm_hardware_match.core.matcher import LLMMatcher, ModelSpec, QuantizationType


def create_test_hardware(gpu_name: str = "RTX 4090") -> HardwareProfile:
    """创建测试硬件配置."""
    return HardwareProfile(
        cpu=CPUInfo(name="Test CPU", cores_physical=8, cores_logical=16, frequency_mhz=5000),
        memory=MemoryInfo(total_mb=32768, available_mb=16384, percent_used=50),
        gpus=[simulate_gpu(gpu_name)],
        os_name="Linux",
        os_version="5.15",
        python_version="3.10.0"
    )


def test_estimate_vram():
    """测试VRAM估算."""
    hw = create_test_hardware()
    matcher = LLMMatcher(hw)

    model = ModelSpec("test/7b", "Test-7B", 7.6)
    vram = matcher.estimate_vram_required(model, QuantizationType.Q4_K_M)

    # Q4_K_M ≈ 0.5 bytes/param, 7.6B params
    # 权重 ≈ 3.8GB, 加上KV缓存和激活层，应该 > 4GB
    assert vram > 4000
    assert vram < 50000


def test_estimate_speed():
    """测试速度预估."""
    hw = create_test_hardware("RTX 4090")
    matcher = LLMMatcher(hw)

    model = ModelSpec("test/7b", "Test-7B", 7.6)
    speed, confidence = matcher.estimate_speed(model, QuantizationType.Q4_K_M)

    assert speed > 0
    assert confidence in ["high", "medium", "low"]


def test_quality_score():
    """测试质量评分."""
    hw = create_test_hardware()
    matcher = LLMMatcher(hw)

    model = ModelSpec("test/7b", "Test-7B", 7.6, benchmark_score=75.0)
    score = matcher.calculate_quality_score(model, QuantizationType.Q4_K_M, "full")

    assert 0 <= score <= 100
    assert score > 50  # 有基准分数应该分数较高


def test_match_model():
    """测试完整匹配流程."""
    hw = create_test_hardware("RTX 4090")
    matcher = LLMMatcher(hw)

    model = ModelSpec("Qwen/Qwen2.5-7B", "Qwen2.5-7B", 7.6,
                      is_chinese_optimized=True, benchmark_score=72.5)
    result = matcher.match_model(model, prefer_chinese=True)

    assert result.can_run is True
    assert result.overall_score > 0
    assert result.vram_fit_type in ["full", "partial", "cpu"]


def test_find_best_models():
    """测试最佳模型查找."""
    hw = create_test_hardware("RTX 4060")  # 8GB显存
    matcher = LLMMatcher(hw)

    models = [
        ModelSpec("test/3b", "Test-3B", 3.0, benchmark_score=60.0),
        ModelSpec("test/7b", "Test-7B", 7.6, benchmark_score=72.5),
        ModelSpec("test/14b", "Test-14B", 14.0, benchmark_score=80.0),
        ModelSpec("test/70b", "Test-70B", 70.0, benchmark_score=88.0),
    ]

    results = matcher.find_best_models(models, top_n=3)

    # RTX 4060 8GB应该能运行3B和7B，但70B可能不行
    assert len(results) > 0
    assert len(results) <= 3
