# RoboEra PII Redactor — Stage 1: Local PII & Privacy Screening Pipeline

Lightweight, CPU-only CLI and Python package for redacting **faces**, **screens/monitors**, and **vehicle license plates** from robotics training videos. Outputs both a privacy-safe MP4 (`<name>_redacted.mp4`) and a structured Stage 2 QA review log (`qa_review.json`).

## Architecture & Models

- **Faces**: OpenCV Zoo **YuNet** ONNX (`face_detection_yunet_2023mar.onnx`, ~233 KB) with Haar cascade fallback.
- **Screens / Monitors & Vehicle ROIs**: **YOLOv10n** ONNX (`yolov10n.onnx`, ~9.4 MB) via `onnxruntime` CPUExecutionProvider (maps COCO `tv`, `laptop`, `cell phone` to `screen`, and uses `car`/`truck`/`bus`/`motorcycle` ROIs).
- **License Plates**: **YOLO11n** global license plate ONNX (`license_plate_yolo11n.onnx`, ~10.5 MB) with OpenCV Haar fallback.
- **Three-Tier Confidence Routing**:
  - `confidence >= conf_high` (default `0.65`): Redacted in output MP4 and logged as `"auto_redacted"`.
  - `conf_low <= confidence < conf_high` (default `0.30–0.65`): Protectively blurred in output MP4 **and** flagged in `qa_review.json` as `"needs_qa"` (`"low_confidence_detection"`).
  - `confidence < conf_low`: Ignored as noise.
- **Linear Velocity Interpolation (`--frame-skip > 1`)**: Matches same-class boxes between keyframes by centroid and linearly interpolates `(dx, dy)` across skipped frames.
- **Motion Blur Detection**: Frames with Laplacian variance below `--motion-blur-threshold` (default `45.0`) are flagged with `"motion_blur"` in `qa_review.json`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_models.py
```

## CLI Usage

```bash
python scripts/generate_sample.py --output sample.mp4
python -m pii_redactor.cli redact \
  --input sample.mp4 \
  --output-dir output \
  --blur-mode gaussian \
  --conf-high 0.65 \
  --conf-low 0.30 \
  --frame-skip 1
```

## Testing

```bash
pytest -v
```
