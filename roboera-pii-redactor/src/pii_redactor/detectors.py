"""Modular CPU-friendly ONNX and OpenCV PII detectors (face, license_plate, screen) with NMS."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort

from pii_redactor.schema import PIIClass

# COCO class IDs in YOLOv10n
COCO_SCREEN_IDS: frozenset[int] = frozenset({62, 63, 67})  # tv, laptop, cell phone
COCO_VEHICLE_IDS: frozenset[int] = frozenset({2, 3, 5, 7})  # car, motorcycle, bus, truck


@dataclass(slots=True)
class RawDetection:
    """Unrouted detection output prior to confidence tiering."""

    label: PIIClass
    confidence: float
    bbox_xyxy: list[int]


def _compute_iou(box: Sequence[int], boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between one ``[x1, y1, x2, y2]`` box and an ``(N, 4)`` array."""
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter = inter_w * inter_h

    area_a = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area_b = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def non_max_suppression(
    detections: Sequence[RawDetection],
    iou_threshold: float = 0.45,
) -> list[RawDetection]:
    """Apply class-aware Non-Maximum Suppression to ``detections``."""
    if not detections:
        return []

    kept: list[RawDetection] = []
    by_class: dict[PIIClass, list[RawDetection]] = {}
    for det in detections:
        by_class.setdefault(det.label, []).append(det)

    for cls_dets in by_class.values():
        cls_dets.sort(key=lambda d: d.confidence, reverse=True)
        boxes = np.array([d.bbox_xyxy for d in cls_dets], dtype=np.float32)
        indices = list(range(len(cls_dets)))
        while indices:
            curr = indices.pop(0)
            kept.append(cls_dets[curr])
            if not indices:
                break
            rem_boxes = boxes[indices]
            ious = _compute_iou(cls_dets[curr].bbox_xyxy, rem_boxes)
            indices = [idx for idx, iou in zip(indices, ious) if iou <= iou_threshold]

    kept.sort(key=lambda d: d.confidence, reverse=True)
    return kept


def _letterbox(
    image: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image to ``new_shape`` while preserving aspect ratio."""
    h, w = image.shape[:2]
    target_h, target_w = new_shape
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    dw = (target_w - new_w) / 2.0
    dh = (target_h - new_h) / 2.0

    if (w, h) != (new_w, new_h):
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, (dw, dh)


def _create_cpu_session(model_path: Path, num_threads: int | None = None) -> ort.InferenceSession:
    """Create an optimized CPU-only ONNX Runtime InferenceSession."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    threads = num_threads or min(4, max(1, os.cpu_count() or 2))
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


class FaceDetector:
    """CPU-friendly face detector using YuNet ONNX with OpenCV Haar fallback."""

    def __init__(
        self,
        model_path: Path | None = None,
        conf_threshold: float = 0.30,
        max_infer_width: int = 640,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.max_infer_width = max_infer_width
        self._yunet: cv2.FaceDetectorYN | None = None
        self._yunet_size: tuple[int, int] | None = None
        self._haar: cv2.CascadeClassifier | None = None

        if model_path is not None and model_path.exists():
            self._yunet = cv2.FaceDetectorYN.create(
                str(model_path),
                "",
                (320, 320),
                score_threshold=conf_threshold,
                nms_threshold=0.3,
                top_k=500,
            )
        else:
            haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if haar_path.exists():
                self._haar = cv2.CascadeClassifier(str(haar_path))

    @property
    def backend_name(self) -> str:
        return "yunet_onnx" if self._yunet is not None else "haar_fallback"

    def detect(self, frame: np.ndarray, conf_low: float | None = None) -> list[RawDetection]:
        """Detect faces in a BGR frame and return ``[x1, y1, x2, y2]`` boxes."""
        thresh = self.conf_threshold if conf_low is None else conf_low
        h, w = frame.shape[:2]

        scale = 1.0
        infer_img = frame
        max_dim = max(w, h)
        if max_dim > self.max_infer_width:
            scale = self.max_infer_width / float(max_dim)
            infer_img = cv2.resize(
                frame,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_LINEAR,
            )
        ih, iw = infer_img.shape[:2]

        results: list[RawDetection] = []
        if self._yunet is not None:
            if self._yunet_size != (iw, ih):
                self._yunet.setInputSize((iw, ih))
                self._yunet_size = (iw, ih)
            _, faces = self._yunet.detect(infer_img)
            if faces is not None:
                inv_scale = 1.0 / scale
                for row in faces:
                    score = float(row[14])
                    if score < thresh:
                        continue
                    x, y, bw, bh = row[:4]
                    x1 = max(0, int(round(x * inv_scale)))
                    y1 = max(0, int(round(y * inv_scale)))
                    x2 = min(w, int(round((x + bw) * inv_scale)))
                    y2 = min(h, int(round((y + bh) * inv_scale)))
                    if x2 > x1 and y2 > y1:
                        results.append(RawDetection("face", min(1.0, score), [x1, y1, x2, y2]))
            return results

        if self._haar is not None:
            gray = cv2.cvtColor(infer_img, cv2.COLOR_BGR2GRAY)
            rects, _, weights = self._haar.detectMultiScale3(
                gray,
                scaleFactor=1.15,
                minNeighbors=4,
                minSize=(24, 24),
                outputRejectLevels=True,
            )
            inv_scale = 1.0 / scale
            for (x, y, bw, bh), weight in zip(rects, weights):
                conf = 1.0 / (1.0 + math.exp(-0.45 * (float(weight) - 1.5)))
                if conf < thresh:
                    continue
                x1 = max(0, int(round(x * inv_scale)))
                y1 = max(0, int(round(y * inv_scale)))
                x2 = min(w, int(round((x + bw) * inv_scale)))
                y2 = min(h, int(round((y + bh) * inv_scale)))
                if x2 > x1 and y2 > y1:
                    results.append(RawDetection("face", conf, [x1, y1, x2, y2]))
        return results


class YOLOv10ScreenAndVehicleDetector:
    """ONNX Runtime YOLOv10n detector for screens/monitors and vehicle ROIs."""

    def __init__(
        self,
        model_path: Path | None = None,
        conf_threshold: float = 0.30,
        num_threads: int | None = None,
    ) -> None:
        self.conf_threshold = conf_threshold
        self._session: ort.InferenceSession | None = None
        self._input_name: str = "images"
        self._input_size: tuple[int, int] = (640, 640)

        if model_path is not None and model_path.exists():
            self._session = _create_cpu_session(model_path, num_threads=num_threads)
            inp = self._session.get_inputs()[0]
            self._input_name = inp.name
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
                self._input_size = (int(inp.shape[2]), int(inp.shape[3]))

    @property
    def backend_name(self) -> str:
        return "yolov10n_onnx" if self._session is not None else "contour_fallback"

    def detect(
        self,
        frame: np.ndarray,
        conf_low: float | None = None,
    ) -> tuple[list[RawDetection], list[list[int]]]:
        """Return ``(screen_detections, vehicle_boxes_xyxy)``."""
        thresh = self.conf_threshold if conf_low is None else conf_low
        h, w = frame.shape[:2]

        if self._session is None:
            return self._detect_contour_fallback(frame, thresh), []

        padded, scale, (dw, dh) = _letterbox(frame, self._input_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        outputs = self._session.run(None, {self._input_name: blob})[0]
        preds = outputs[0] if outputs.ndim == 3 else outputs

        screens: list[RawDetection] = []
        vehicles: list[list[int]] = []

        for row in preds:
            score = float(row[4])
            if score < thresh:
                continue
            cls_id = int(round(float(row[5])))
            if cls_id not in COCO_SCREEN_IDS and cls_id not in COCO_VEHICLE_IDS:
                continue

            x1 = max(0, min(w, int(round((float(row[0]) - dw) / scale))))
            y1 = max(0, min(h, int(round((float(row[1]) - dh) / scale))))
            x2 = max(0, min(w, int(round((float(row[2]) - dw) / scale))))
            y2 = max(0, min(h, int(round((float(row[3]) - dh) / scale))))
            if x2 <= x1 or y2 <= y1:
                continue

            if cls_id in COCO_SCREEN_IDS:
                screens.append(RawDetection("screen", min(1.0, score), [x1, y1, x2, y2]))
            elif cls_id in COCO_VEHICLE_IDS:
                vehicles.append([x1, y1, x2, y2])

        return screens, vehicles

    @staticmethod
    def _detect_contour_fallback(frame: np.ndarray, thresh: float) -> list[RawDetection]:
        """Lightweight rectangular contour fallback when YOLOv10n ONNX is absent."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = (w * h) * 0.01
        max_area = (w * h) * 0.45
        detections: list[RawDetection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            if len(approx) != 4:
                continue
            x, y, bw, bh = cv2.boundingRect(approx)
            aspect = bw / max(1.0, float(bh))
            if 1.1 <= aspect <= 2.4:
                conf = min(0.75, 0.40 + 0.35 * (area / max_area))
                if conf >= thresh:
                    detections.append(RawDetection("screen", conf, [x, y, x + bw, y + bh]))
        return detections


class LicensePlateDetector:
    """Dedicated YOLO11n ONNX global license plate detector with OpenCV Haar fallback."""

    def __init__(
        self,
        model_path: Path | None = None,
        conf_threshold: float = 0.30,
        input_size: tuple[int, int] = (640, 640),
        num_threads: int | None = None,
    ) -> None:
        self.conf_threshold = conf_threshold
        self._input_size = input_size
        self._session: ort.InferenceSession | None = None
        self._input_name: str = "images"
        self._cascade: cv2.CascadeClassifier | None = None

        if model_path is not None and model_path.exists():
            self._session = _create_cpu_session(model_path, num_threads=num_threads)
            self._input_name = self._session.get_inputs()[0].name
        else:
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_russian_plate_number.xml"
            if not cascade_path.exists():
                cascade_path = Path(cv2.data.haarcascades) / "haarcascade_license_plate_rus_16stages.xml"
            if cascade_path.exists():
                self._cascade = cv2.CascadeClassifier(str(cascade_path))

    @property
    def backend_name(self) -> str:
        if self._session is not None:
            return "yolo11n_plate_onnx"
        return "haar_plate_fallback" if self._cascade is not None else "unavailable"

    def detect(
        self,
        frame: np.ndarray,
        vehicle_boxes: Sequence[Sequence[int]] | None = None,
        conf_low: float | None = None,
        allow_full_frame: bool = True,
    ) -> list[RawDetection]:
        """Detect license plates using YOLO11n ONNX (or Haar fallback)."""
        thresh = self.conf_threshold if conf_low is None else conf_low
        if self._session is not None:
            return self._detect_onnx(frame, thresh)
        return self._detect_haar(frame, vehicle_boxes, thresh, allow_full_frame)

    def _detect_onnx(self, frame: np.ndarray, thresh: float) -> list[RawDetection]:
        """Run single-class YOLO11n ONNX inference on the full frame."""
        assert self._session is not None
        h, w = frame.shape[:2]
        padded, scale, (dw, dh) = _letterbox(frame, self._input_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        out = self._session.run(None, {self._input_name: blob})[0]
        preds = out[0].T if out.ndim == 3 else out.T
        mask = preds[:, 4] >= thresh
        filtered = preds[mask]
        if filtered.size == 0:
            return []

        detections: list[RawDetection] = []
        for cx, cy, bw, bh, conf in filtered:
            x1 = max(0, min(w, int(round((float(cx) - float(bw) / 2.0 - dw) / scale))))
            y1 = max(0, min(h, int(round((float(cy) - float(bh) / 2.0 - dh) / scale))))
            x2 = max(0, min(w, int(round((float(cx) + float(bw) / 2.0 - dw) / scale))))
            y2 = max(0, min(h, int(round((float(cy) + float(bh) / 2.0 - dh) / scale))))
            if x2 > x1 and y2 > y1:
                detections.append(RawDetection("license_plate", min(1.0, float(conf)), [x1, y1, x2, y2]))
        return detections

    def _detect_haar(
        self,
        frame: np.ndarray,
        vehicle_boxes: Sequence[Sequence[int]] | None,
        thresh: float,
        allow_full_frame: bool,
    ) -> list[RawDetection]:
        """Haar cascade fallback when YOLO11n plate ONNX is unavailable."""
        if self._cascade is None:
            return []
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        rois: list[tuple[int, int, int, int]] = []
        if vehicle_boxes:
            for vx1, vy1, vx2, vy2 in vehicle_boxes:
                vh = vy2 - vy1
                ry1 = max(0, vy1 + int(vh * 0.35))
                ry2 = min(h, vy2)
                rx1 = max(0, vx1)
                rx2 = min(w, vx2)
                if rx2 - rx1 > 30 and ry2 - ry1 > 15:
                    rois.append((rx1, ry1, rx2, ry2))
        elif allow_full_frame:
            rois.append((0, 0, w, h))
        else:
            return []

        detections: list[RawDetection] = []
        for rx1, ry1, rx2, ry2 in rois:
            crop = gray[ry1:ry2, rx1:rx2]
            rects, _, weights = self._cascade.detectMultiScale3(
                crop,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(28, 12),
                outputRejectLevels=True,
            )
            for (px, py, pw, ph), weight in zip(rects, weights):
                aspect = pw / max(1.0, float(ph))
                if not (1.5 <= aspect <= 6.0):
                    continue
                conf = 1.0 / (1.0 + math.exp(-0.5 * (float(weight) - 1.2)))
                if conf < thresh:
                    continue
                x1 = max(0, rx1 + int(px))
                y1 = max(0, ry1 + int(py))
                x2 = min(w, x1 + int(pw))
                y2 = min(h, y1 + int(ph))
                if x2 > x1 and y2 > y1:
                    detections.append(RawDetection("license_plate", conf, [x1, y1, x2, y2]))
        return detections


class PIIDetectorSuite:
    """Unified detector suite combining face, screen, and license plate models with NMS."""

    def __init__(
        self,
        models_dir: Path | None = None,
        conf_low: float = 0.30,
        iou_threshold: float = 0.45,
    ) -> None:
        base_dir = models_dir or Path("models")
        yunet_path = base_dir / "face_detection_yunet_2023mar.onnx"
        yolo_path = base_dir / "yolov10n.onnx"
        plate_path = base_dir / "license_plate_yolo11n.onnx"

        self.iou_threshold = iou_threshold
        self.face_detector = FaceDetector(yunet_path, conf_threshold=conf_low)
        self.screen_vehicle_detector = YOLOv10ScreenAndVehicleDetector(
            yolo_path, conf_threshold=conf_low
        )
        self.plate_detector = LicensePlateDetector(plate_path, conf_threshold=conf_low)

    def detect(self, frame: np.ndarray, conf_low: float = 0.30) -> list[RawDetection]:
        """Run all detectors on ``frame`` and return NMS-filtered PII detections."""
        face_thresh = max(conf_low, 0.42) if self.face_detector.backend_name == "yunet_onnx" else conf_low
        faces = self.face_detector.detect(frame, conf_low=face_thresh)
        screens, vehicles = self.screen_vehicle_detector.detect(frame, conf_low=conf_low)
        allow_full_frame = self.screen_vehicle_detector.backend_name != "yolov10n_onnx"
        plates = self.plate_detector.detect(
            frame,
            vehicle_boxes=vehicles,
            conf_low=conf_low,
            allow_full_frame=allow_full_frame,
        )
        return non_max_suppression(faces + screens + plates, iou_threshold=self.iou_threshold)
