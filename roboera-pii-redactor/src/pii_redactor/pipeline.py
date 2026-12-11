"""Frame-streaming PII redaction pipeline with 3-tier confidence routing, velocity interpolation, and QA logging."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from pii_redactor.blurrer import BlurMode, RegionBlurrer
from pii_redactor.detectors import PIIDetectorSuite, RawDetection
from pii_redactor.schema import (
    DetectionRecord,
    DetectionStatus,
    FrameRecord,
    QAReviewReport,
    SummaryStats,
    VideoMetadata,
)


@dataclass(slots=True)
class PipelineConfig:
    """Runtime configuration for :class:`RedactionPipeline`."""

    blur_mode: BlurMode = "gaussian"
    conf_high: float = 0.65
    conf_low: float = 0.30
    frame_skip: int = 1
    motion_blur_threshold: float = 45.0
    padding_ratio: float = 0.12
    models_dir: Path | None = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.conf_low < self.conf_high <= 1.0):
            raise ValueError(
                f"Expected 0 <= conf_low < conf_high <= 1, got {self.conf_low}, {self.conf_high}."
            )
        if self.frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {self.frame_skip}.")


def compute_laplacian_variance(frame: np.ndarray, target_width: int = 320) -> float:
    """Compute Laplacian variance on a downscaled grayscale frame as a motion-blur metric."""
    h, w = frame.shape[:2]
    if w > target_width:
        scale = target_width / float(w)
        small = cv2.resize(
            frame,
            (target_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = frame
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def interpolate_boxes(
    prev_items: Sequence[tuple[str, list[int]]],
    curr_items: Sequence[tuple[str, list[int]]],
    alpha: float,
    frame_width: int,
    frame_height: int,
) -> list[list[int]]:
    """Linearly interpolate ``[x1, y1, x2, y2]`` boxes between keyframes using centroid matching."""
    if not prev_items and not curr_items:
        return []
    if not prev_items:
        return [list(box) for _, box in curr_items] if alpha >= 0.5 else []
    if not curr_items:
        return [list(box) for _, box in prev_items] if alpha < 0.5 else []

    max_dist = 0.25 * float(max(frame_width, frame_height))
    used_prev: set[int] = set()
    interpolated: list[list[int]] = []

    for cls_label, cbox in curr_items:
        cx = 0.5 * (cbox[0] + cbox[2])
        cy = 0.5 * (cbox[1] + cbox[3])
        best_idx = -1
        best_dist = max_dist

        for pidx, (pcls, pbox) in enumerate(prev_items):
            if pidx in used_prev or pcls != cls_label:
                continue
            px = 0.5 * (pbox[0] + pbox[2])
            py = 0.5 * (pbox[1] + pbox[3])
            dist = float(np.hypot(cx - px, cy - py))
            if dist <= best_dist:
                best_dist = dist
                best_idx = pidx

        if best_idx >= 0:
            used_prev.add(best_idx)
            p_arr = np.array(prev_items[best_idx][1], dtype=np.float32)
            c_arr = np.array(cbox, dtype=np.float32)
            lerp = (1.0 - alpha) * p_arr + alpha * c_arr
            interpolated.append([int(round(float(v))) for v in lerp])
        elif alpha >= 0.5:
            interpolated.append(list(cbox))

    if alpha < 0.5:
        for pidx, (_, pbox) in enumerate(prev_items):
            if pidx not in used_prev:
                interpolated.append(list(pbox))

    return interpolated


class RedactionPipeline:
    """Streams an input video, detects & redacts PII, and writes MP4 + qa_review.json."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        detector_suite: PIIDetectorSuite | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.detectors = detector_suite or PIIDetectorSuite(
            models_dir=self.config.models_dir,
            conf_low=self.config.conf_low,
        )
        self.blurrer = RegionBlurrer(
            mode=self.config.blur_mode,
            padding_ratio=self.config.padding_ratio,
        )

    def _route_detections(
        self,
        frame_idx: int,
        raw_detections: list[RawDetection],
    ) -> tuple[list[DetectionRecord], bool, int]:
        """Classify detections into ``auto_redacted`` vs ``needs_qa`` tiers."""
        records: list[DetectionRecord] = []
        has_low_conf = False
        auto_count = 0

        for det_idx, det in enumerate(raw_detections):
            if det.confidence < self.config.conf_low:
                continue

            status: DetectionStatus
            if det.confidence >= self.config.conf_high:
                status = "auto_redacted"
                auto_count += 1
            else:
                status = "needs_qa"
                has_low_conf = True

            records.append(
                DetectionRecord(
                    id=f"det_{frame_idx}_{det_idx}",
                    label=det.label,
                    confidence=det.confidence,
                    status=status,
                    bbox_xyxy=det.bbox_xyxy,
                )
            )
        return records, has_low_conf, auto_count

    def run(
        self,
        input_path: Path,
        output_dir: Path,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> QAReviewReport:
        """Process ``input_path`` and write ``<stem>_redacted.mp4`` and ``qa_review.json``."""
        if not input_path.exists():
            raise FileNotFoundError(f"Input video not found: {input_path}")

        output_dir.mkdir(parents=True, exist_ok=True)
        redacted_filename = f"{input_path.stem}_redacted.mp4"
        redacted_path = output_dir / redacted_filename
        qa_json_path = output_dir / "qa_review.json"

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {input_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total_frames_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(redacted_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to initialize VideoWriter for: {redacted_path}")

        summary = SummaryStats()
        frame_records: list[FrameRecord] = []
        prev_keyframe_idx: int | None = None
        prev_items: list[tuple[str, list[int]]] = []
        pending_frames: list[tuple[int, np.ndarray]] = []
        frame_idx = 0
        written_idx = 0
        start_time = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_idx % self.config.frame_skip == 0:
                    raw_dets = self.detectors.detect(frame, conf_low=self.config.conf_low)
                    det_records, has_low_conf, auto_count = self._route_detections(
                        frame_idx, raw_dets
                    )
                    curr_items = [(d.label, d.bbox_xyxy) for d in det_records]

                    summary.auto_redacted_boxes += auto_count
                    for rec in det_records:
                        summary.detections_by_class[rec.label] = (
                            summary.detections_by_class.get(rec.label, 0) + 1
                        )

                    flag_reasons: list[str] = []
                    if has_low_conf:
                        flag_reasons.append("low_confidence_detection")

                    lap_var = compute_laplacian_variance(frame)
                    if lap_var < self.config.motion_blur_threshold:
                        flag_reasons.append("motion_blur")

                    needs_qa = len(flag_reasons) > 0
                    if needs_qa:
                        summary.needs_qa_frames += 1

                    if det_records or needs_qa:
                        frame_records.append(
                            FrameRecord(
                                frame_idx=frame_idx,
                                timestamp_sec=frame_idx / fps,
                                needs_qa=needs_qa,
                                flag_reasons=flag_reasons,
                                detections=det_records,
                            )
                        )

                    if pending_frames and prev_keyframe_idx is not None:
                        span = max(1, frame_idx - prev_keyframe_idx)
                        for p_idx, p_frame in pending_frames:
                            alpha = (p_idx - prev_keyframe_idx) / float(span)
                            interp_boxes = interpolate_boxes(
                                prev_items, curr_items, alpha, width, height
                            )
                            if interp_boxes:
                                self.blurrer.redact_frame(p_frame, interp_boxes)
                            writer.write(p_frame)
                            written_idx += 1
                            if progress_callback is not None:
                                progress_callback(written_idx, total_frames_est)
                        pending_frames.clear()

                    curr_boxes = [box for _, box in curr_items]
                    if curr_boxes:
                        self.blurrer.redact_frame(frame, curr_boxes)
                    writer.write(frame)
                    written_idx += 1
                    if progress_callback is not None:
                        progress_callback(written_idx, total_frames_est)

                    prev_keyframe_idx = frame_idx
                    prev_items = curr_items
                else:
                    pending_frames.append((frame_idx, frame))

                frame_idx += 1

            if pending_frames:
                tail_boxes = [box for _, box in prev_items]
                for _, p_frame in pending_frames:
                    if tail_boxes:
                        self.blurrer.redact_frame(p_frame, tail_boxes)
                    writer.write(p_frame)
                    written_idx += 1
                    if progress_callback is not None:
                        progress_callback(written_idx, total_frames_est)
                pending_frames.clear()
        finally:
            cap.release()
            writer.release()

        elapsed = max(1e-6, time.perf_counter() - start_time)
        processing_fps = frame_idx / elapsed

        report = QAReviewReport(
            video_metadata=VideoMetadata(
                source_file=input_path.name,
                redacted_file=redacted_filename,
                width=width,
                height=height,
                fps=fps,
                total_frames=frame_idx,
                processing_fps=processing_fps,
            ),
            summary=summary,
            frames=frame_records,
        )
        report.save_json(qa_json_path)
        return report
