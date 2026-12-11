#!/usr/bin/env python3
"""Generate a synthetic 10-second 720p test video with moving face, plate, and screen regions."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def draw_synthetic_face(frame: np.ndarray, cx: int, cy: int, radius: int = 55) -> None:
    """Draw a stylized front-facing face for synthetic testing."""
    cv2.ellipse(frame, (cx, cy), (int(radius * 0.78), radius), 0, 0, 360, (195, 210, 230), -1)
    cv2.ellipse(frame, (cx, cy), (int(radius * 0.78), radius), 0, 0, 360, (120, 140, 160), 2)
    eye_y = cy - int(radius * 0.2)
    eye_dx = int(radius * 0.3)
    cv2.circle(frame, (cx - eye_dx, eye_y), 7, (255, 255, 255), -1)
    cv2.circle(frame, (cx + eye_dx, eye_y), 7, (255, 255, 255), -1)
    cv2.circle(frame, (cx - eye_dx, eye_y), 4, (35, 35, 35), -1)
    cv2.circle(frame, (cx + eye_dx, eye_y), 4, (35, 35, 35), -1)
    cv2.line(frame, (cx - eye_dx - 8, eye_y - 12), (cx - eye_dx + 8, eye_y - 12), (50, 40, 35), 3)
    cv2.line(frame, (cx + eye_dx - 8, eye_y - 12), (cx + eye_dx + 8, eye_y - 12), (50, 40, 35), 3)
    cv2.line(frame, (cx, cy - 5), (cx, cy + 12), (140, 150, 170), 2)
    cv2.ellipse(frame, (cx, cy + int(radius * 0.4)), (16, 7), 0, 0, 180, (90, 90, 150), 3)


def draw_synthetic_screen(frame: np.ndarray, x: int, y: int, w: int = 240, h: int = 150) -> None:
    """Draw a monitor/screen with bezel and simulated UI lines."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), (25, 25, 28), -1)
    cv2.rectangle(frame, (x + 10, y + 10), (x + w - 10, y + h - 14), (210, 235, 245), -1)
    cv2.rectangle(frame, (x + 10, y + 10), (x + w - 10, y + 32), (60, 90, 130), -1)
    for row in range(4):
        ly = y + 48 + row * 22
        cv2.line(frame, (x + 22, ly), (x + w - 36 - row * 18, ly), (70, 90, 100), 4)
    cv2.rectangle(frame, (x + w // 2 - 14, y + h), (x + w // 2 + 14, y + h + 22), (45, 45, 50), -1)
    cv2.rectangle(frame, (x + w // 2 - 42, y + h + 22), (x + w // 2 + 42, y + h + 30), (45, 45, 50), -1)


def draw_synthetic_vehicle_and_plate(frame: np.ndarray, x: int, y: int) -> None:
    """Draw a simplified vehicle rear with a high-contrast license plate."""
    vw, vh = 300, 170
    cv2.rectangle(frame, (x, y), (x + vw, y + vh), (85, 95, 115), -1)
    cv2.rectangle(frame, (x + 25, y + 14), (x + vw - 25, y + 72), (165, 185, 200), -1)
    px, py, pw, ph = x + 90, y + 105, 120, 34
    cv2.rectangle(frame, (px, py), (px + pw, py + ph), (245, 245, 245), -1)
    cv2.rectangle(frame, (px, py), (px + pw, py + ph), (30, 30, 30), 2)
    cv2.putText(
        frame,
        "ABC 1234",
        (px + 10, py + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )


def generate_sample_video(
    output_path: Path,
    duration_sec: float = 10.0,
    fps: float = 30.0,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Generate a synthetic 720p MP4 test video."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_frames = int(round(duration_sec * fps))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter at {output_path}")

    rng = np.random.default_rng(42)
    bg = np.full((height, width, 3), (225, 228, 232), dtype=np.uint8)
    for gx in range(0, width, 80):
        cv2.line(bg, (gx, 0), (gx, height), (205, 210, 215), 1)
    for gy in range(0, height, 80):
        cv2.line(bg, (0, gy), (width, gy), (205, 210, 215), 1)
    noise = rng.integers(-8, 9, size=(height, width, 3), dtype=np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    try:
        for idx in range(total_frames):
            frame = bg.copy()
            t = idx / max(1, total_frames - 1)

            face_cx = int(200 + 820 * t)
            face_cy = int(210 + 45 * np.sin(t * 2 * np.pi))
            draw_synthetic_face(frame, face_cx, face_cy)

            screen_x = int(900 - 650 * t)
            screen_y = 110
            draw_synthetic_screen(frame, screen_x, screen_y)

            veh_x = int(140 + 700 * abs(np.sin(t * np.pi)))
            veh_y = 460
            draw_synthetic_vehicle_and_plate(frame, veh_x, veh_y)

            cv2.putText(
                frame,
                f"RoboEra Synthetic Test | Frame {idx:03d}",
                (30, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (50, 55, 65),
                2,
                cv2.LINE_AA,
            )

            if 240 <= idx < 255:
                kernel = np.zeros((25, 25), dtype=np.float32)
                kernel[12, :] = 1.0 / 25.0
                frame = cv2.filter2D(frame, -1, kernel)

            writer.write(frame)
    finally:
        writer.release()

    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a 10s 720p synthetic PII test video.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("sample.mp4"),
        help="Output MP4 path (default: ./sample.mp4)",
    )
    args = parser.parse_args()
    out = generate_sample_video(args.output)
    print(f"Generated synthetic test video: {out} (1280x720, 30 fps, 10s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
