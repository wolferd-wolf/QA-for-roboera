"""Typer + Rich CLI entrypoint for Stage 1 PII & Privacy Screening."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from pii_redactor.blurrer import BlurMode
from pii_redactor.pipeline import PipelineConfig, RedactionPipeline

app = typer.Typer(
    name="pii-redactor",
    help="Stage 1: Local CPU-only PII & Privacy Screening Pipeline.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def main() -> None:
    """RoboEra Stage 1 PII Redactor CLI."""


@app.command("redact")
def redact(
    input_path: Path = typer.Option(
        ...,
        "--input",
        "-i",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Path to the input video file (e.g., MP4).",
    ),
    output_dir: Path = typer.Option(
        ...,
        "--output-dir",
        "-o",
        file_okay=False,
        dir_okay=True,
        help="Directory where redacted MP4 and qa_review.json will be written.",
    ),
    blur_mode: BlurMode = typer.Option(
        "gaussian",
        "--blur-mode",
        help="Redaction blur mode: 'gaussian' or 'pixelate'.",
    ),
    conf_high: float = typer.Option(
        0.65,
        "--conf-high",
        min=0.0,
        max=1.0,
        help="Confidence >= conf_high is auto-redacted.",
    ),
    conf_low: float = typer.Option(
        0.30,
        "--conf-low",
        min=0.0,
        max=1.0,
        help="conf_low <= confidence < conf_high is redacted and flagged for QA.",
    ),
    frame_skip: int = typer.Option(
        1,
        "--frame-skip",
        min=1,
        help="Run detection every N frames (1 = every frame).",
    ),
    motion_blur_threshold: float = typer.Option(
        45.0,
        "--motion-blur-threshold",
        min=0.0,
        help="Laplacian variance below this threshold flags a frame with motion_blur.",
    ),
    models_dir: Optional[Path] = typer.Option(
        None,
        "--models-dir",
        help="Directory containing downloaded ONNX models (default: ./models).",
    ),
) -> None:
    """Redact faces, license plates, and screens from a video and emit qa_review.json."""
    resolved_models_dir = models_dir if models_dir is not None else Path("models")
    config = PipelineConfig(
        blur_mode=blur_mode,
        conf_high=conf_high,
        conf_low=conf_low,
        frame_skip=frame_skip,
        motion_blur_threshold=motion_blur_threshold,
        models_dir=resolved_models_dir,
    )
    pipeline = RedactionPipeline(config=config)

    console.print(
        f"[bold cyan]Stage 1 PII Redactor[/bold cyan] | "
        f"Face: [green]{pipeline.detectors.face_detector.backend_name}[/green], "
        f"Screen: [green]{pipeline.detectors.screen_vehicle_detector.backend_name}[/green], "
        f"Plate: [green]{pipeline.detectors.plate_detector.backend_name}[/green]"
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Redacting {input_path.name}", total=None)

        def on_progress(done: int, total: int) -> None:
            if total > 0 and progress.tasks[task_id].total is None:
                progress.update(task_id, total=total)
            progress.update(task_id, completed=done)

        report = pipeline.run(input_path, output_dir, progress_callback=on_progress)

    meta = report.video_metadata
    summary = report.summary
    cls_counts = summary.detections_by_class

    table = Table(title="Stage 1 Redaction Summary", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold white")

    table.add_row("Total Frames", str(meta.total_frames))
    table.add_row("Processed FPS", f"{meta.processing_fps:.2f}")
    table.add_row("Detections — face", str(cls_counts.get("face", 0)))
    table.add_row("Detections — license_plate", str(cls_counts.get("license_plate", 0)))
    table.add_row("Detections — screen", str(cls_counts.get("screen", 0)))
    table.add_row("Auto-Redacted Count", str(summary.auto_redacted_boxes))
    table.add_row("Flagged-for-QA Count", str(summary.needs_qa_frames))

    console.print()
    console.print(table)
    console.print(
        f"\n[green]Outputs written to:[/green] {output_dir / meta.redacted_file} "
        f"and {output_dir / 'qa_review.json'}"
    )


if __name__ == "__main__":
    app()
