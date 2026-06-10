"""CLI入口 - Typer命令行界面."""

from __future__ import annotations

import json
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from ..core.hardware import HardwareProfile, detect_hardware, simulate_gpu
from ..core.matcher import LLMMatcher, QuantizationType
from ..models.database import ModelDatabase

app = typer.Typer(
    name="llm-match",
    help="智能匹配本地LLM与硬件配置的一站式工具",
    no_args_is_help=True,
)
console = Console()


def _create_results_table(results: list, title: str = "推荐模型") -> Table:
    """创建结果表格."""
    table = Table(
        title=title,
        box=box.ROUNDED,
        header_style="bold cyan",
        title_style="bold green"
    )

    table.add_column("排名", style="bold", width=4)
    table.add_column("模型", style="bright_white")
    table.add_column("参数量", justify="right")
    table.add_column("量化", justify="center")
    table.add_column("需显存", justify="right")
    table.add_column("预估速度", justify="right")
    table.add_column("质量分", justify="right")
    table.add_column("综合分", justify="right", style="bold green")
    table.add_column("状态", style="dim")

    for i, r in enumerate(results, 1):
        model = r.model
        status = "✅ 可运行" if r.vram_fit_type == "full" else \
                 "⚠️ 部分卸载" if r.vram_fit_type == "partial" else "❌ 需CPU"

        table.add_row(
            str(i),
            model.name,
            f"{model.params_b}B" + (f" (MoE {model.active_params_b}B)" if model.is_moe else ""),
            r.quant.value,
            f"{r.vram_required_mb // 1024}GB",
            f"{r.estimated_tok_per_sec} t/s",
            str(r.quality_score),
            str(r.overall_score),
            status
        )

    return table


@app.command()
def recommend(
    top: int = typer.Option(5, "--top", "-n", help="显示前N个推荐"),
    gpu: Optional[str] = typer.Option(None, "--gpu", "-g", help="模拟指定GPU"),
    quant: Optional[str] = typer.Option(None, "--quant", "-q", help="指定量化类型"),
    chinese: bool = typer.Option(False, "--chinese", "-c", help="优先中文模型"),
    code: bool = typer.Option(False, "--code", help="代码专用模型"),
    vision: bool = typer.Option(False, "--vision", "-v", help="视觉模型"),
    min_speed: Optional[float] = typer.Option(None, "--min-speed", help="最小速度要求(t/s)"),
    json_output: bool = typer.Option(False, "--json", "-j", help="JSON格式输出"),
):
    """获取最适合当前硬件的LLM推荐."""
    # 检测硬件
    if gpu:
        hardware = HardwareProfile(
            cpu=detect_hardware().cpu,
            memory=detect_hardware().memory,
            gpus=[simulate_gpu(gpu)],
            os_name=detect_hardware().os_name,
            os_version=detect_hardware().os_version,
            python_version=detect_hardware().python_version
        )
        console.print(f"[yellow]模拟GPU: {gpu}[/yellow]")
    else:
        hardware = detect_hardware()

    # 显示硬件信息
    gpu_info = hardware.primary_gpu
    if gpu_info:
        console.print(Panel(
            f"[bold]GPU:[/bold] {gpu_info.name}\n"
            f"[bold]显存:[/bold] {gpu_info.vram_total_mb // 1024}GB\n"
            f"[bold]CPU:[/bold] {hardware.cpu.name} ({hardware.cpu.cores_logical}核)\n"
            f"[bold]内存:[/bold] {hardware.memory.total_mb // 1024}GB",
            title="硬件配置",
            border_style="blue"
        ))
    else:
        console.print(Panel(
            f"[bold]CPU:[/bold] {hardware.cpu.name} ({hardware.cpu.cores_logical}核)\n"
            f"[bold]内存:[/bold] {hardware.memory.total_mb // 1024}GB\n"
            f"[yellow]未检测到GPU，将使用CPU模式[/yellow]",
            title="硬件配置",
            border_style="yellow"
        ))

    # 加载模型
    db = ModelDatabase()

    if code:
        models = db.get_code_models()
    elif vision:
        models = db.get_vision_models()
    elif chinese:
        models = db.get_chinese_models()
    else:
        models = db.models

    # 匹配
    matcher = LLMMatcher(hardware)
    quant_type = QuantizationType(quant) if quant else None

    results = matcher.find_best_models(
        models, top_n=top, prefer_chinese=chinese, min_speed=min_speed
    )

    if not results:
        console.print("[red]未找到可运行的模型，请检查硬件配置或降低要求[/red]")
        raise typer.Exit(1)

    if json_output:
        output = []
        for r in results:
            output.append({
                "rank": len(output) + 1,
                "model_id": r.model.id,
                "model_name": r.model.name,
                "params_b": r.model.params_b,
                "is_moe": r.model.is_moe,
                "active_params_b": r.model.active_params_b,
                "quantization": r.quant.value,
                "vram_required_mb": r.vram_required_mb,
                "vram_fit_type": r.vram_fit_type,
                "estimated_tok_per_sec": r.estimated_tok_per_sec,
                "speed_confidence": r.speed_confidence,
                "quality_score": r.quality_score,
                "overall_score": r.overall_score,
                "can_run": r.can_run,
                "notes": r.notes,
            })
        console.print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        table = _create_results_table(results)
        console.print(table)

        # 显示最佳推荐详情
        best = results[0]
        console.print(Panel(
            f"[bold green]最佳推荐: {best.model.name}[/bold green]\n"
            f"使用量化: {best.quant.value}\n"
            f"预估速度: {best.estimated_tok_per_sec} tokens/sec\n"
            f"显存需求: {best.vram_required_mb // 1024}GB\n"
            f"{best.notes}",
            title="🏆 首选方案",
            border_style="green"
        ))


@app.command()
def hardware_info():
    """显示当前硬件信息."""
    hw = detect_hardware()

    table = Table(title="硬件详细信息", box=box.ROUNDED)
    table.add_column("组件", style="bold cyan")
    table.add_column("信息")

    table.add_row("操作系统", f"{hw.os_name} {hw.os_version}")
    table.add_row("Python版本", hw.python_version)
    table.add_row("CPU", hw.cpu.name)
    table.add_row("CPU核心", f"物理{hw.cpu.cores_physical}核 / 逻辑{hw.cpu.cores_logical}核")
    table.add_row("CPU频率", f"{hw.cpu.frequency_mhz:.0f} MHz")
    table.add_row("AVX2支持", "✅" if hw.cpu.supports_avx2 else "❌")
    table.add_row("内存总量", f"{hw.memory.total_mb // 1024} GB")
    table.add_row("内存可用", f"{hw.memory.available_mb // 1024} GB")
    table.add_row("内存使用率", f"{hw.memory.percent_used}%")

    if hw.gpus:
        for i, gpu in enumerate(hw.gpus):
            table.add_row(f"GPU {i+1}", gpu.name)
            table.add_row(f"  显存", f"{gpu.vram_total_mb // 1024} GB")
            table.add_row(f"  驱动", gpu.driver_version)
            if gpu.compute_capability:
                table.add_row(f"  计算能力", gpu.compute_capability)
    else:
        table.add_row("GPU", "未检测到")

    console.print(table)


@app.command()
def plan(
    model_name: str = typer.Argument(..., help="目标模型名称"),
    quant: Optional[str] = typer.Option(None, "--quant", help="量化类型"),
):
    """规划运行指定模型所需的硬件."""
    db = ModelDatabase()
    models = db.search_models(model_name)

    if not models:
        console.print(f"[red]未找到模型: {model_name}[/red]")
        raise typer.Exit(1)

    target = models[0]
    quant_type = QuantizationType(quant) if quant else QuantizationType.Q4_K_M

    # 计算不同GPU下的表现
    test_gpus = ["RTX 4060", "RTX 4070", "RTX 4080", "RTX 4090", "RTX 5090",
                 "Apple M3", "Apple M4", "H100"]

    table = Table(
        title=f"'{target.name}' 硬件规划 ({quant_type.value})",
        box=box.ROUNDED
    )
    table.add_column("GPU", style="bold")
    table.add_column("显存", justify="right")
    table.add_column("模型需显存", justify="right")
    table.add_column("是否可运行", justify="center")
    table.add_column("预估速度", justify="right")

    for gpu_name in test_gpus:
        gpu = simulate_gpu(gpu_name)
        matcher = LLMMatcher(HardwareProfile(
            cpu=detect_hardware().cpu,
            memory=detect_hardware().memory,
            gpus=[gpu],
            os_name="", os_version="", python_version=""
        ))

        result = matcher.match_model(target, quant_type)
        can_run = "✅" if result.vram_fit_type == "full" else \
                  "⚠️" if result.vram_fit_type == "partial" else "❌"

        table.add_row(
            gpu_name,
            f"{gpu.vram_total_mb // 1024}GB",
            f"{result.vram_required_mb // 1024}GB",
            can_run,
            f"{result.estimated_tok_per_sec} t/s"
        )

    console.print(table)


@app.command()
def list_models(
    tag: Optional[str] = typer.Option(None, "--tag", "-t", help="按标签筛选"),
    chinese_only: bool = typer.Option(False, "--chinese", "-c", help="仅中文模型"),
):
    """列出所有支持的模型."""
    db = ModelDatabase()

    if tag:
        models = db.get_models_by_tag(tag)
    elif chinese_only:
        models = db.get_chinese_models()
    else:
        models = db.models

    table = Table(title="可用模型列表", box=box.ROUNDED)
    table.add_column("模型名称", style="bold")
    table.add_column("参数量", justify="right")
    table.add_column("类型", justify="center")
    table.add_column("中文优化", justify="center")
    table.add_column("基准分", justify="right")
    table.add_column("标签")

    for m in models:
        table.add_row(
            m.name,
            f"{m.params_b}B" + (f"\n(MoE {m.active_params_b}B)" if m.is_moe else ""),
            "MoE" if m.is_moe else "Dense",
            "✅" if m.is_chinese_optimized else "",
            str(m.benchmark_score) if m.benchmark_score else "N/A",
            ", ".join(m.tags[:3])
        )

    console.print(table)
    console.print(f"\n共 {len(models)} 个模型")


@app.command()
def web(
    host: str = typer.Option("127.0.0.1", "--host", help="绑定地址"),
    port: int = typer.Option(8080, "--port", "-p", help="端口"),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="自动打开浏览器"),
):
    """启动Web可视化界面."""
    from ..web.server import start_server

    console.print(f"[green]启动Web服务: http://{host}:{port}[/green]")
    if open_browser:
        import webbrowser
        webbrowser.open(f"http://{host}:{port}")

    start_server(host=host, port=port)


if __name__ == "__main__":
    app()
