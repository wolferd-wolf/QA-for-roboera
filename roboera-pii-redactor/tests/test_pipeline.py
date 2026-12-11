"""End-to-end tests for Stage 1 PII & Privacy Screening Pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pii_redactor.detectors import RawDetection
from pii_redactor.pipeline import PipelineConfig, RedactionPipeline


class _StubDetectorSuite:
    """Deterministic stub detector for testing 3-tier confidence routing and blur."""

    def detect(self, frame: np.ndarray, conf_low: float = 0.30) -> list[RawDetection]:
        return [
            RawDetection("face", 0.88, [100, 100, 220, 220]),
            RawDetection("screen", 0.52, [350, 120, 520, 260]),
            RawDetection("license_plate", 0.18, [600, 300, 720, 340]),
        ]


def _write_test_video(path: Path, num_frames: int = 10, blur_frame_idx: int = 5) -> None:
    width, height, fps = 800, 480, 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to create test input video"

    rng = np.random.default_rng(7)
    base = rng.integers(40, 220, size=(height, width, 3), dtype=np.uint8)
    for y in range(120, 260, 10):
        for x in range(350, 520, 10):
            color = (255, 255, 255) if ((x + y) // 10) % 2 == 0 else (10, 10, 10)
            cv2.rectangle(base, (x, y), (x + 10, y + 10), color, -1)

    try:
        for i in range(num_frames):
            frame = base.copy()
            if i == blur_frame_idx:
                frame = cv2.GaussianBlur(frame, (31, 31), 12.0)
            writer.write(frame)
    finally:
        writer.release()


@pytest.mark.parametrize("blur_mode", ["gaussian", "pixelate"])
def test_end_to_end_pipeline_schema_and_routing(tmp_path: Path, blur_mode: str) -> None:
    input_mp4 = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"
    _write_test_video(input_mp4, num_frames=8, blur_frame_idx=4)

    config = PipelineConfig(
        blur_mode=blur_mode,  # type: ignore[arg-type]
        conf_high=0.65,
        conf_low=0.30,
        frame_skip=1,
        motion_blur_threshold=45.0,
    )
    pipeline = RedactionPipeline(config=config, detector_suite=_StubDetectorSuite())  # type: ignore[arg-type]
    report = pipeline.run(input_mp4, output_dir)

    redacted_mp4 = output_dir / "sample_redacted.mp4"
    qa_json = output_dir / "qa_review.json"
    assert redacted_mp4.exists() and redacted_mp4.stat().st_size > 0
    assert qa_json.exists()

    orig_cap = cv2.VideoCapture(str(input_mp4))
    ok_orig, first_orig = orig_cap.read()
    orig_cap.release()
    assert ok_orig and first_orig is not None

    cap = cv2.VideoCapture(str(redacted_mp4))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 800
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 480
    ok, first_redacted = cap.read()
    cap.release()
    assert ok and first_redacted is not None

    orig_roi = first_orig[130:250, 360:510].astype(np.float32)
    red_roi = first_redacted[130:250, 360:510].astype(np.float32)
    assert float(np.mean(np.abs(orig_roi - red_roi))) > 25.0
    if blur_mode == "gaussian":
        roi_gray = cv2.cvtColor(first_redacted[130:250, 360:510], cv2.COLOR_BGR2GRAY)
        assert float(cv2.Laplacian(roi_gray, cv2.CV_64F).var()) < 1500.0

    data = json.loads(qa_json.read_text(encoding="utf-8"))
    assert set(data.keys()) == {"video_metadata", "summary", "frames"}
    meta = data["video_metadata"]
    assert meta["source_file"] == "sample.mp4"
    assert meta["redacted_file"] == "sample_redacted.mp4"
    assert meta["width"] == 800
    assert meta["height"] == 480
    assert meta["total_frames"] == 8
    assert meta["processing_fps"] > 0

    summary = data["summary"]
    assert summary["auto_redacted_boxes"] == 8
    assert summary["needs_qa_frames"] == 8
    assert summary["detections_by_class"] == {
        "face": 8,
        "license_plate": 0,
        "screen": 8,
    }

    assert len(data["frames"]) == 8
    f0 = data["frames"][0]
    assert f0["frame_idx"] == 0
    assert f0["needs_qa"] is True
    assert "low_confidence_detection" in f0["flag_reasons"]
    assert len(f0["detections"]) == 2
    assert f0["detections"][0]["class"] == "face"
    assert f0["detections"][0]["status"] == "auto_redacted"
    assert f0["detections"][1]["class"] == "screen"
    assert f0["detections"][1]["status"] == "needs_qa"

    f4 = data["frames"][4]
    assert "motion_blur" in f4["flag_reasons"]
    assert "low_confidence_detection" in f4["flag_reasons"]
    assert report.video_metadata.total_frames == 8


def test_frame_skip_linear_velocity_interpolation() -> None:
    from pii_redactor.pipeline import interpolate_boxes

    prev_items = [("face", [100, 100, 160, 160])]
    curr_items = [("face", [160, 100, 220, 160])]

    b1 = interpolate_boxes(prev_items, curr_items, alpha=1 / 3, frame_width=1280, frame_height=720)
    b2 = interpolate_boxes(prev_items, curr_items, alpha=2 / 3, frame_width=1280, frame_height=720)
    assert b1 == [[120, 100, 180, 160]]
    assert b2 == [[140, 100, 200, 160]]
