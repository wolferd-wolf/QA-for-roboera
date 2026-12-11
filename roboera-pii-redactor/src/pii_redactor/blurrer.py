"""Selective Gaussian and pixelation redaction with bounding-box padding expansion."""

from __future__ import annotations

from typing import Literal, Sequence

import cv2
import numpy as np

BlurMode = Literal["gaussian", "pixelate"]


def expand_bbox(
    bbox_xyxy: Sequence[int | float],
    frame_width: int,
    frame_height: int,
    padding_ratio: float = 0.12,
) -> tuple[int, int, int, int]:
    """Expand an ``[x1, y1, x2, y2]`` box by ``padding_ratio`` and clamp to frame bounds."""
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    pad_x = w * padding_ratio
    pad_y = h * padding_ratio

    nx1 = max(0, int(round(x1 - pad_x)))
    ny1 = max(0, int(round(y1 - pad_y)))
    nx2 = min(frame_width, int(round(x2 + pad_x)))
    ny2 = min(frame_height, int(round(y2 + pad_y)))
    return nx1, ny1, nx2, ny2


class RegionBlurrer:
    """Applies privacy-preserving Gaussian blur or pixelation to detected ROIs."""

    def __init__(
        self,
        mode: BlurMode = "gaussian",
        padding_ratio: float = 0.12,
        pixel_block_size: int = 12,
    ) -> None:
        if mode not in ("gaussian", "pixelate"):
            raise ValueError(f"Unsupported blur mode: {mode!r}. Expected 'gaussian' or 'pixelate'.")
        self.mode: BlurMode = mode
        self.padding_ratio = padding_ratio
        self.pixel_block_size = max(4, pixel_block_size)

    def redact_box(
        self,
        frame: np.ndarray,
        bbox_xyxy: Sequence[int | float],
    ) -> tuple[int, int, int, int]:
        """Redact a single bounding box in-place on ``frame`` and return the clamped box."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = expand_bbox(bbox_xyxy, w, h, self.padding_ratio)
        rw = x2 - x1
        rh = y2 - y1
        if rw <= 1 or rh <= 1:
            return x1, y1, x2, y2

        roi = frame[y1:y2, x1:x2]
        if self.mode == "gaussian":
            k = max(15, (min(rw, rh) // 2) | 1)
            k = min(k, 99)
            if k % 2 == 0:
                k += 1
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
        else:
            blocks_w = max(2, rw // self.pixel_block_size)
            blocks_h = max(2, rh // self.pixel_block_size)
            small = cv2.resize(roi, (blocks_w, blocks_h), interpolation=cv2.INTER_LINEAR)
            frame[y1:y2, x1:x2] = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)

        return x1, y1, x2, y2

    def redact_frame(
        self,
        frame: np.ndarray,
        boxes_xyxy: Sequence[Sequence[int | float]],
    ) -> np.ndarray:
        """Redact all ``boxes_xyxy`` on a copy or in-place view and return ``frame``."""
        for box in boxes_xyxy:
            self.redact_box(frame, box)
        return frame
