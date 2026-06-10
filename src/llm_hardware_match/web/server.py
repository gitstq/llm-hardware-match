"""Web服务 - FastAPI + 静态前端."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..core.hardware import HardwareProfile, detect_hardware, simulate_gpu
from ..core.matcher import LLMMatcher
from ..models.database import ModelDatabase

app = FastAPI(title="LLM Hardware Match", version="1.0.0")

# 前端静态文件
FRONTEND_DIR = Path(__file__).parent.parent.parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    """主页面."""
    return HTMLResponse(content=INDEX_HTML)


@app.get("/api/hardware")
async def get_hardware():
    """获取硬件信息."""
    hw = detect_hardware()
    return {
        "cpu": {
            "name": hw.cpu.name,
            "cores_physical": hw.cpu.cores_physical,
            "cores_logical": hw.cpu.cores_logical,
            "frequency_mhz": hw.cpu.frequency_mhz,
            "supports_avx2": hw.cpu.supports_avx2,
        },
        "memory": {
            "total_gb": hw.memory.total_mb // 1024,
            "available_gb": hw.memory.available_mb // 1024,
            "percent_used": hw.memory.percent_used,
        },
        "gpus": [
            {
                "name": gpu.name,
                "vram_total_gb": gpu.vram_total_mb // 1024,
                "vram_free_gb": gpu.vram_free_mb // 1024,
                "driver_version": gpu.driver_version,
                "compute_capability": gpu.compute_capability,
                "is_cuda": gpu.is_cuda,
                "is_metal": gpu.is_metal,
            }
            for gpu in hw.gpus
        ],
        "os": {"name": hw.os_name, "version": hw.os_version},
    }


@app.get("/api/recommend")
async def recommend(
    top: int = Query(5, ge=1, le=20),
    chinese: bool = Query(False),
    code: bool = Query(False),
    vision: bool = Query(False),
    gpu: str = Query(None),
):
    """获取推荐模型."""
    if gpu:
        hardware = HardwareProfile(
            cpu=detect_hardware().cpu,
            memory=detect_hardware().memory,
            gpus=[simulate_gpu(gpu)],
            os_name=detect_hardware().os_name,
            os_version=detect_hardware().os_version,
            python_version=detect_hardware().python_version,
        )
    else:
        hardware = detect_hardware()

    db = ModelDatabase()

    if code:
        models = db.get_code_models()
    elif vision:
        models = db.get_vision_models()
    elif chinese:
        models = db.get_chinese_models()
    else:
        models = db.models

    matcher = LLMMatcher(hardware)
    results = matcher.find_best_models(models, top_n=top, prefer_chinese=chinese)

    return {
        "hardware": {
            "gpu": hardware.primary_gpu.name if hardware.primary_gpu else "CPU Only",
            "vram_gb": hardware.total_vram_mb // 1024 if hardware.gpus else 0,
        },
        "recommendations": [
            {
                "rank": i + 1,
                "model_id": r.model.id,
                "model_name": r.model.name,
                "params_b": r.model.params_b,
                "is_moe": r.model.is_moe,
                "active_params_b": r.model.active_params_b,
                "quantization": r.quant.value,
                "vram_required_gb": r.vram_required_mb // 1024,
                "vram_fit_type": r.vram_fit_type,
                "estimated_tok_per_sec": r.estimated_tok_per_sec,
                "speed_confidence": r.speed_confidence,
                "quality_score": r.quality_score,
                "overall_score": r.overall_score,
                "can_run": r.can_run,
                "is_chinese_optimized": r.model.is_chinese_optimized,
                "tags": r.model.tags,
            }
            for i, r in enumerate(results)
        ],
    }


@app.get("/api/models")
async def list_models(tag: str = Query(None)):
    """列出所有模型."""
    db = ModelDatabase()

    if tag:
        models = db.get_models_by_tag(tag)
    else:
        models = db.models

    return {
        "models": [
            {
                "id": m.id,
                "name": m.name,
                "params_b": m.params_b,
                "is_moe": m.is_moe,
                "active_params_b": m.active_params_b,
                "is_chinese_optimized": m.is_chinese_optimized,
                "is_vision": m.is_vision,
                "benchmark_score": m.benchmark_score,
                "tags": m.tags,
            }
            for m in models
        ]
    }


def start_server(host: str = "127.0.0.1", port: int = 8080):
    """启动服务器."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


# 内联HTML前端
INDEX_HTML = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LLM Hardware Match - 智模配</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Inter', sans-serif; }
        .gradient-bg { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
        .card { transition: all 0.3s ease; }
        .card:hover { transform: translateY(-2px); box-shadow: 0 10px 40px rgba(0,0,0,0.1); }
        .score-ring { position: relative; }
        .score-ring svg { transform: rotate(-90deg); }
        .progress-ring-circle { transition: stroke-dashoffset 0.5s ease; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
        .animate-fade-in { animation: fadeIn 0.5s ease forwards; }
    </style>
</head>
<body class="bg-gray-50 min-h-screen">
    <!-- Header -->
    <header class="gradient-bg text-white">
        <div class="container mx-auto px-4 py-8">
            <div class="flex items-center justify-between">
                <div>
                    <h1 class="text-3xl font-bold">🧠 智模配</h1>
                    <p class="text-blue-100 mt-1">LLM Hardware Match - 智能匹配最佳本地大模型</p>
                </div>
                <div class="text-right">
                    <div id="hardware-badge" class="bg-white/20 backdrop-blur rounded-lg px-4 py-2 text-sm">
                        检测硬件中...
                    </div>
                </div>
            </div>
        </div>
    </header>

    <!-- Main Content -->
    <main class="container mx-auto px-4 py-8">
        <!-- Controls -->
        <div class="bg-white rounded-xl shadow-sm p-6 mb-6">
            <div class="flex flex-wrap gap-4 items-end">
                <div>
                    <label class="block text-sm font-medium text-gray-700 mb-1">GPU模拟</label>
                    <select id="gpu-select" class="border rounded-lg px-3 py-2 w-48 focus:ring-2 focus:ring-blue-500">
                        <option value="">当前硬件</option>
                        <option value="RTX 4060">RTX 4060 (8GB)</option>
                        <option value="RTX 4070">RTX 4070 (12GB)</option>
                        <option value="RTX 4080">RTX 4080 (16GB)</option>
                        <option value="RTX 4090">RTX 4090 (24GB)</option>
                        <option value="RTX 5090">RTX 5090 (32GB)</option>
                        <option value="Apple M3">Apple M3</option>
                        <option value="Apple M4">Apple M4</option>
                        <option value="H100">H100 (80GB)</option>
                    </select>
                </div>
                <div>
                    <label class="block text-sm font-medium text-gray-700 mb-1">筛选</label>
                    <div class="flex gap-2">
                        <button id="btn-all" class="filter-btn px-4 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium">全部</button>
                        <button id="btn-chinese" class="filter-btn px-4 py-2 rounded-lg bg-gray-200 text-gray-700 text-sm font-medium hover:bg-gray-300">中文优先</button>
                        <button id="btn-code" class="filter-btn px-4 py-2 rounded-lg bg-gray-200 text-gray-700 text-sm font-medium hover:bg-gray-300">代码</button>
                        <button id="btn-vision" class="filter-btn px-4 py-2 rounded-lg bg-gray-200 text-gray-700 text-sm font-medium hover:bg-gray-300">视觉</button>
                    </div>
                </div>
                <div class="flex-1"></div>
                <button id="refresh-btn" class="px-6 py-2 bg-gradient-to-r from-blue-600 to-purple-600 text-white rounded-lg font-medium hover:shadow-lg transition">
                    🔄 重新匹配
                </button>
            </div>
        </div>

        <!-- Results -->
        <div id="results-container" class="space-y-4">
            <div class="text-center py-12 text-gray-500">
                <div class="animate-spin inline-block w-8 h-8 border-4 border-blue-600 border-t-transparent rounded-full mb-4"></div>
                <p>正在分析硬件并匹配最佳模型...</p>
            </div>
        </div>
    </main>

    <!-- Footer -->
    <footer class="bg-gray-800 text-gray-400 py-6 mt-12">
        <div class="container mx-auto px-4 text-center text-sm">
            <p>LLM Hardware Match v1.0.0 | 开源项目 | MIT License</p>
        </div>
    </footer>

    <script>
        let currentFilter = 'all';
        let currentGpu = '';

        // 获取硬件信息
        async function loadHardware() {
            try {
                const res = await fetch('/api/hardware');
                const data = await res.json();
                const gpu = data.gpus[0];
                const badge = document.getElementById('hardware-badge');
                if (gpu) {
                    badge.innerHTML = `🖥️ ${gpu.name} · ${gpu.vram_total_gb}GB VRAM · ${data.memory.total_gb}GB RAM`;
                } else {
                    badge.innerHTML = `💻 ${data.cpu.name} · ${data.memory.total_gb}GB RAM · 无GPU`;
                }
            } catch (e) {
                console.error('硬件检测失败:', e);
            }
        }

        // 获取推荐
        async function loadRecommendations() {
            const container = document.getElementById('results-container');
            container.innerHTML = `
                <div class="text-center py-12 text-gray-500">
                    <div class="animate-spin inline-block w-8 h-8 border-4 border-blue-600 border-t-transparent rounded-full mb-4"></div>
                    <p>正在分析硬件并匹配最佳模型...</p>
                </div>
            `;

            try {
                let url = `/api/recommend?top=10&chinese=${currentFilter === 'chinese'}`;
                if (currentFilter === 'code') url += '&code=true';
                if (currentFilter === 'vision') url += '&vision=true';
                if (currentGpu) url += `&gpu=${encodeURIComponent(currentGpu)}`;

                const res = await fetch(url);
                const data = await res.json();
                renderResults(data);
            } catch (e) {
                container.innerHTML = `<div class="text-center py-12 text-red-500">加载失败: ${e.message}</div>`;
            }
        }

        // 渲染结果
        function renderResults(data) {
            const container = document.getElementById('results-container');
            const hw = data.hardware;

            if (!data.recommendations || data.recommendations.length === 0) {
                container.innerHTML = `
                    <div class="bg-yellow-50 border border-yellow-200 rounded-xl p-8 text-center">
                        <p class="text-yellow-700 text-lg">⚠️ 未找到可运行的模型</p>
                        <p class="text-yellow-600 mt-2">当前硬件 (${hw.gpu}, ${hw.vram_gb}GB) 可能无法满足模型运行需求</p>
                    </div>
                `;
                return;
            }

            let html = '';
            data.recommendations.forEach((r, i) => {
                const isBest = i === 0;
                const fitColor = r.vram_fit_type === 'full' ? 'green' : r.vram_fit_type === 'partial' ? 'yellow' : 'red';
                const fitText = r.vram_fit_type === 'full' ? '完全适配' : r.vram_fit_type === 'partial' ? '部分卸载' : 'CPU运行';
                const fitIcon = r.vram_fit_type === 'full' ? '✅' : r.vram_fit_type === 'partial' ? '⚠️' : '❌';

                html += `
                    <div class="card bg-white rounded-xl shadow-sm p-6 animate-fade-in" style="animation-delay: ${i * 0.1}s">
                        <div class="flex items-start gap-4">
                            <div class="flex-shrink-0">
                                <div class="w-12 h-12 rounded-full ${isBest ? 'bg-gradient-to-br from-yellow-400 to-orange-500' : 'bg-gray-100'} flex items-center justify-center text-lg font-bold ${isBest ? 'text-white' : 'text-gray-600'}">
                                    ${isBest ? '👑' : (i + 1)}
                                </div>
                            </div>
                            <div class="flex-1 min-w-0">
                                <div class="flex items-center gap-2 flex-wrap">
                                    <h3 class="text-lg font-bold text-gray-900">${r.model_name}</h3>
                                    ${r.is_chinese_optimized ? '<span class="px-2 py-0.5 bg-red-100 text-red-700 text-xs rounded-full">中文优化</span>' : ''}
                                    ${r.is_moe ? '<span class="px-2 py-0.5 bg-purple-100 text-purple-700 text-xs rounded-full">MoE</span>' : ''}
                                    ${isBest ? '<span class="px-2 py-0.5 bg-yellow-100 text-yellow-700 text-xs rounded-full">最佳推荐</span>' : ''}
                                </div>
                                <p class="text-sm text-gray-500 mt-1">${r.model_id}</p>

                                <div class="grid grid-cols-2 md:grid-cols-4 gap-4 mt-4">
                                    <div class="bg-gray-50 rounded-lg p-3">
                                        <p class="text-xs text-gray-500">参数量</p>
                                        <p class="font-semibold text-gray-900">${r.params_b}B${r.is_moe ? ` <span class="text-xs text-gray-400">(活跃 ${r.active_params_b}B)</span>` : ''}</p>
                                    </div>
                                    <div class="bg-gray-50 rounded-lg p-3">
                                        <p class="text-xs text-gray-500">量化</p>
                                        <p class="font-semibold text-gray-900">${r.quantization}</p>
                                    </div>
                                    <div class="bg-gray-50 rounded-lg p-3">
                                        <p class="text-xs text-gray-500">显存需求</p>
                                        <p class="font-semibold text-gray-900">${r.vram_required_gb}GB</p>
                                    </div>
                                    <div class="bg-gray-50 rounded-lg p-3">
                                        <p class="text-xs text-gray-500">预估速度</p>
                                        <p class="font-semibold ${r.estimated_tok_per_sec > 10 ? 'text-green-600' : r.estimated_tok_per_sec > 5 ? 'text-yellow-600' : 'text-red-600'}">${r.estimated_tok_per_sec} t/s</p>
                                    </div>
                                </div>

                                <div class="flex items-center gap-4 mt-4">
                                    <div class="flex items-center gap-2">
                                        <span class="text-${fitColor}-600 text-sm">${fitIcon} ${fitText}</span>
                                    </div>
                                    <div class="flex items-center gap-2">
                                        <span class="text-sm text-gray-500">质量分:</span>
                                        <span class="font-semibold text-blue-600">${r.quality_score}</span>
                                    </div>
                                    <div class="flex items-center gap-2">
                                        <span class="text-sm text-gray-500">综合分:</span>
                                        <span class="font-bold text-lg ${r.overall_score >= 80 ? 'text-green-600' : r.overall_score >= 60 ? 'text-yellow-600' : 'text-red-600'}">${r.overall_score}</span>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                `;
            });

            container.innerHTML = html;
        }

        // 事件绑定
        document.getElementById('gpu-select').addEventListener('change', (e) => {
            currentGpu = e.target.value;
            loadRecommendations();
        });

        document.getElementById('refresh-btn').addEventListener('click', loadRecommendations);

        const filterBtns = {
            'btn-all': 'all',
            'btn-chinese': 'chinese',
            'btn-code': 'code',
            'btn-vision': 'vision'
        };

        Object.entries(filterBtns).forEach(([id, filter]) => {
            document.getElementById(id).addEventListener('click', (e) => {
                currentFilter = filter;
                // 更新按钮样式
                Object.keys(filterBtns).forEach(btnId => {
                    const btn = document.getElementById(btnId);
                    if (btnId === id) {
                        btn.className = 'filter-btn px-4 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium';
                    } else {
                        btn.className = 'filter-btn px-4 py-2 rounded-lg bg-gray-200 text-gray-700 text-sm font-medium hover:bg-gray-300';
                    }
                });
                loadRecommendations();
            });
        });

        // 初始化
        loadHardware();
        loadRecommendations();
    </script>
</body>
</html>
"""
