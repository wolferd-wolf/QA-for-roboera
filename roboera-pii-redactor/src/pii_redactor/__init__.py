"""Stage 1: Local PII & Privacy Screening Pipeline for robotics training videos."""

from pii_redactor.schema import (
    DetectionRecord,
    FrameRecord,
    QAReviewReport,
    SummaryStats,
    VideoMetadata,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DetectionRecord",
    "FrameRecord",
    "QAReviewReport",
    "SummaryStats",
    "VideoMetadata",
]
