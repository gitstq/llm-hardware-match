"""硬件检测模块 - 自动检测GPU/CPU/RAM/显存."""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass
from typing import Optional

import psutil


@dataclass
class GPUInfo:
    """GPU信息数据类."""

    name: str
    vram_total_mb: int
    vram_free_mb: int
    driver_version: str
    compute_capability: Optional[str] = None
    is_cuda: bool = False
    is_rocm: bool = False
    is_metal: bool = False


@dataclass
class CPUInfo:
    """CPU信息数据类."""

    name: str
    cores_physical: int
    cores_logical: int
    frequency_mhz: float
    supports_avx2: bool = False
    supports_avx512: bool = False


@dataclass
class MemoryInfo:
    """内存信息数据类."""

    total_mb: int
    available_mb: int
    percent_used: float


@dataclass
class HardwareProfile:
    """完整硬件配置数据类."""

    cpu: CPUInfo
    memory: MemoryInfo
    gpus: list[GPUInfo]
    os_name: str
    os_version: str
    python_version: str

    @property
    def has_gpu(self) -> bool:
        """检查是否有可用GPU."""
        return len(self.gpus) > 0

    @property
    def total_vram_mb(self) -> int:
        """获取总显存(MB)."""
        return sum(gpu.vram_total_mb for gpu in self.gpus)

    @property
    def primary_gpu(self) -> Optional[GPUInfo]:
        """获取主GPU."""
        return self.gpus[0] if self.gpus else None


def detect_nvidia_gpus() -> list[GPUInfo]:
    """检测NVIDIA GPU."""
    gpus = []
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split("\n"):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    gpus.append(GPUInfo(
                        name=parts[0],
                        vram_total_mb=int(float(parts[1])),
                        vram_free_mb=int(float(parts[2])),
                        driver_version=parts[3],
                        compute_capability=parts[4] if len(parts) > 4 else None,
                        is_cuda=True
                    ))
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
        pass
    return gpus


def detect_amd_gpus() -> list[GPUInfo]:
    """检测AMD GPU."""
    gpus = []
    # ROCm检测
    try:
        result = subprocess.run(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            # 简化处理，实际需解析rocm-smi输出
            pass
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return gpus


def detect_apple_silicon() -> list[GPUInfo]:
    """检测Apple Silicon GPU."""
    gpus = []
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            result = subprocess.run(
                ["system_profiler", "SPDisplaysDataType"],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0:
                # 解析Metal GPU信息
                import re
                chip_match = re.search(r"Chipset Model: (.+)", result.stdout)
                vram_match = re.search(r"Metal Support: .+\n.*VRAM .+: (\d+) MB",
                                       result.stdout, re.MULTILINE)
                if chip_match:
                    gpus.append(GPUInfo(
                        name=chip_match.group(1).strip(),
                        vram_total_mb=int(vram_match.group(1)) if vram_match else 16384,
                        vram_free_mb=int(vram_match.group(1)) if vram_match else 8192,
                        driver_version="Metal",
                        is_metal=True
                    ))
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass
    return gpus


def detect_cpu() -> CPUInfo:
    """检测CPU信息."""
    cpu_freq = psutil.cpu_freq()
    cpu_info = CPUInfo(
        name=platform.processor() or "Unknown",
        cores_physical=psutil.cpu_count(logical=False) or 1,
        cores_logical=psutil.cpu_count(logical=True) or 1,
        frequency_mhz=cpu_freq.max if cpu_freq else 0.0,
    )

    # 检测AVX支持
    try:
        import cpuinfo
        info = cpuinfo.get_cpu_info()
        flags = info.get("flags", [])
        cpu_info.supports_avx2 = "avx2" in flags
        cpu_info.supports_avx512 = "avx512f" in flags
        if info.get("brand_raw"):
            cpu_info.name = info["brand_raw"]
    except ImportError:
        # 简化检测
        pass

    return cpu_info


def detect_memory() -> MemoryInfo:
    """检测内存信息."""
    mem = psutil.virtual_memory()
    return MemoryInfo(
        total_mb=mem.total // (1024 * 1024),
        available_mb=mem.available // (1024 * 1024),
        percent_used=mem.percent
    )


def detect_hardware() -> HardwareProfile:
    """检测完整硬件配置."""
    # 检测GPU
    gpus = detect_nvidia_gpus()
    if not gpus:
        gpus = detect_amd_gpus()
    if not gpus:
        gpus = detect_apple_silicon()

    return HardwareProfile(
        cpu=detect_cpu(),
        memory=detect_memory(),
        gpus=gpus,
        os_name=platform.system(),
        os_version=platform.release(),
        python_version=platform.python_version()
    )


def simulate_gpu(gpu_name: str, vram_gb: Optional[int] = None) -> GPUInfo:
    """模拟指定GPU配置."""
    gpu_database = {
        "rtx 4090": {"vram": 24576, "cc": "8.9"},
        "rtx 4080": {"vram": 16384, "cc": "8.9"},
        "rtx 4070": {"vram": 12288, "cc": "8.9"},
        "rtx 4060": {"vram": 8192, "cc": "8.9"},
        "rtx 3090": {"vram": 24576, "cc": "8.6"},
        "rtx 3080": {"vram": 10240, "cc": "8.6"},
        "rtx 3060": {"vram": 12288, "cc": "8.6"},
        "rtx 5090": {"vram": 32768, "cc": "9.0"},
        "rtx 5080": {"vram": 16384, "cc": "9.0"},
        "apple m1": {"vram": 8192, "metal": True},
        "apple m2": {"vram": 16384, "metal": True},
        "apple m3": {"vram": 24576, "metal": True},
        "apple m4": {"vram": 32768, "metal": True},
        "h100": {"vram": 81920, "cc": "9.0"},
        "a100": {"vram": 40960, "cc": "8.0"},
    }

    key = gpu_name.lower().strip()
    specs = gpu_database.get(key, {"vram": vram_gb * 1024 if vram_gb else 8192})

    return GPUInfo(
        name=gpu_name.upper(),
        vram_total_mb=specs.get("vram", 8192),
        vram_free_mb=specs.get("vram", 8192),
        driver_version="simulated",
        compute_capability=specs.get("cc"),
        is_cuda="cc" in specs,
        is_metal=specs.get("metal", False)
    )
