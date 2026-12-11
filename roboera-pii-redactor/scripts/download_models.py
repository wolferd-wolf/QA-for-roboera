#!/usr/bin/env python3
"""Download lightweight ONNX models for CPU-only PII detection into ./models/."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

MODELS: dict[str, dict[str, str | int]] = {
    "face_detection_yunet_2023mar.onnx": {
        "url": "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        "min_bytes": 100_000,
        "description": "OpenCV Zoo YuNet lightweight face detector (~233 KB)",
    },
    "yolov10n.onnx": {
        "url": "https://huggingface.co/onnx-community/yolov10n/resolve/main/onnx/model.onnx",
        "min_bytes": 5_000_000,
        "description": "YOLOv10n COCO ONNX detector for screens/monitors & vehicles (~9.4 MB)",
    },
    "license_plate_yolo11n.onnx": {
        "url": "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1n.onnx",
        "min_bytes": 5_000_000,
        "description": "YOLO11n global license plate ONNX detector (~10.5 MB)",
    },
}


def download_file(url: str, dest: Path, min_bytes: int = 1024) -> None:
    """Stream-download a file with a standard User-Agent and atomic rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 65536
        with tmp_path.open("wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = (downloaded / total) * 100
                    print(
                        f"\r  Downloading {dest.name}: {downloaded / 1e6:.2f} / {total / 1e6:.2f} MB ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
        print()

    if tmp_path.stat().st_size < min_bytes:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {dest.name} is smaller than expected ({min_bytes} bytes).")

    tmp_path.replace(dest)


def download_models(models_dir: Path, force: bool = False) -> dict[str, Path]:
    """Download all required ONNX models into ``models_dir``."""
    models_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for filename, meta in MODELS.items():
        dest = models_dir / filename
        min_bytes = int(meta["min_bytes"])
        if dest.exists() and dest.stat().st_size >= min_bytes and not force:
            print(f"[cached] {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
            paths[filename] = dest
            continue

        print(f"[fetch]  {filename} — {meta['description']}")
        download_file(str(meta["url"]), dest, min_bytes=min_bytes)
        print(f"[saved]  {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        paths[filename] = dest
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Download lightweight ONNX weights into ./models/")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models",
        help="Target directory for cached ONNX weights (default: ./models)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download models even if already cached.",
    )
    args = parser.parse_args()
    try:
        download_models(args.models_dir, force=args.force)
    except Exception as exc:
        print(f"Error downloading models: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
