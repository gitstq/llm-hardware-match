"""硬件检测模块测试."""

import pytest

from llm_hardware_match.core.hardware import (
    CPUInfo,
    GPUInfo,
    HardwareProfile,
    MemoryInfo,
    detect_hardware,
    simulate_gpu,
)


def test_simulate_gpu():
    """测试GPU模拟."""
    gpu = simulate_gpu("RTX 4090")
    assert gpu.name == "RTX 4090"
    assert gpu.vram_total_mb == 24576
    assert gpu.is_cuda is True
    assert gpu.compute_capability == "8.9"

    gpu2 = simulate_gpu("Apple M3")
    assert gpu2.is_metal is True
    assert gpu2.vram_total_mb == 24576


def test_hardware_profile():
    """测试硬件配置类."""
    gpu = simulate_gpu("RTX 4090")
    cpu = CPUInfo(name="Intel i9", cores_physical=8, cores_logical=16, frequency_mhz=5000)
    mem = MemoryInfo(total_mb=32768, available_mb=16384, percent_used=50)

    profile = HardwareProfile(
        cpu=cpu,
        memory=mem,
        gpus=[gpu],
        os_name="Linux",
        os_version="5.15",
        python_version="3.10.0"
    )

    assert profile.has_gpu is True
    assert profile.total_vram_mb == 24576
    assert profile.primary_gpu.name == "RTX 4090"


def test_detect_hardware():
    """测试硬件检测（基础检查）."""
    hw = detect_hardware()
    assert hw.cpu.cores_logical > 0
    assert hw.memory.total_mb > 0
    assert hw.os_name != ""
    assert hw.python_version != ""
