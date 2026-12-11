"""Shared QA review JSON schema (dataclasses and TypedDicts) for Stage 1 -> Stage 2."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, TypedDict

PIIClass = Literal["face", "license_plate", "screen"]
DetectionStatus = Literal["auto_redacted", "needs_qa"]

DetectionDict = TypedDict(
    "DetectionDict",
    {
        "id": str,
        "class": str,
        "confidence": float,
        "status": str,
        "bbox_xyxy": list[int],
    },
)


class FrameDict(TypedDict):
    frame_idx: int
    timestamp_sec: float
    needs_qa: bool
    flag_reasons: list[str]
    detections: list[DetectionDict]


class SummaryDict(TypedDict):
    auto_redacted_boxes: int
    needs_qa_frames: int
    detections_by_class: dict[str, int]


class VideoMetadataDict(TypedDict):
    source_file: str
    redacted_file: str
    width: int
    height: int
    fps: float
    total_frames: int
    processing_fps: float


class QAReviewDict(TypedDict):
    video_metadata: VideoMetadataDict
    summary: SummaryDict
    frames: list[FrameDict]


@dataclass(slots=True)
class DetectionRecord:
    """A single redacted or QA-flagged PII detection in a video frame."""

    id: str
    label: PIIClass
    confidence: float
    status: DetectionStatus
    bbox_xyxy: list[int]

    def to_dict(self) -> DetectionDict:
        return {
            "id": self.id,
            "class": self.label,
            "confidence": round(float(self.confidence), 4),
            "status": self.status,
            "bbox_xyxy": [int(v) for v in self.bbox_xyxy],
        }


@dataclass(slots=True)
class FrameRecord:
    """Per-frame QA record containing detections and frame-level QA flags."""

    frame_idx: int
    timestamp_sec: float
    needs_qa: bool
    flag_reasons: list[str] = field(default_factory=list)
    detections: list[DetectionRecord] = field(default_factory=list)

    def to_dict(self) -> FrameDict:
        return {
            "frame_idx": int(self.frame_idx),
            "timestamp_sec": round(float(self.timestamp_sec), 3),
            "needs_qa": bool(self.needs_qa),
            "flag_reasons": list(self.flag_reasons),
            "detections": [d.to_dict() for d in self.detections],
        }


@dataclass(slots=True)
class VideoMetadata:
    """Metadata describing the source and redacted MP4 files."""

    source_file: str
    redacted_file: str
    width: int
    height: int
    fps: float
    total_frames: int
    processing_fps: float

    def to_dict(self) -> VideoMetadataDict:
        return {
            "source_file": self.source_file,
            "redacted_file": self.redacted_file,
            "width": int(self.width),
            "height": int(self.height),
            "fps": round(float(self.fps), 3),
            "total_frames": int(self.total_frames),
            "processing_fps": round(float(self.processing_fps), 2),
        }


@dataclass(slots=True)
class SummaryStats:
    """Aggregate redaction and QA counts across the video."""

    auto_redacted_boxes: int = 0
    needs_qa_frames: int = 0
    detections_by_class: dict[str, int] = field(
        default_factory=lambda: {"face": 0, "license_plate": 0, "screen": 0}
    )

    def to_dict(self) -> SummaryDict:
        return asdict(self)


@dataclass(slots=True)
class QAReviewReport:
    """Top-level ``qa_review.json`` contract."""

    video_metadata: VideoMetadata
    summary: SummaryStats
    frames: list[FrameRecord] = field(default_factory=list)

    def to_dict(self) -> QAReviewDict:
        return {
            "video_metadata": self.video_metadata.to_dict(),
            "summary": self.summary.to_dict(),
            "frames": [f.to_dict() for f in self.frames],
        }

    def save_json(self, path: Path) -> None:
        """Write the QA review report as formatted UTF-8 JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
