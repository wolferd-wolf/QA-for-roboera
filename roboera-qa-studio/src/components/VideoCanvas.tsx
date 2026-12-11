import React, { useCallback, useEffect, useRef, useState } from "react";
import { Eye, EyeOff, MousePointer2, PlusSquare } from "lucide-react";
import { DetectionRecord, PIIClass } from "../types/schema";

export type CanvasToolMode = "select" | "draw";

interface VideoCanvasProps {
  videoRef: React.RefObject<HTMLVideoElement>;
  videoUrl: string | null;
  videoWidth: number;
  videoHeight: number;
  currentFrame: number;
  fps: number;
  detections: DetectionRecord[];
  selectedDetectionId: string | null;
  onSelectDetection: (id: string | null) => void;
  onAddBox: (bbox: [number, number, number, number], piiClass: PIIClass) => void;
  onUpdateBox: (id: string, bbox: [number, number, number, number]) => void;
  toolMode: CanvasToolMode;
  onToolModeChange: (mode: CanvasToolMode) => void;
  drawClass: PIIClass;
  onDrawClassChange: (cls: PIIClass) => void;
  onVideoLoadedMetadata: (duration: number, width: number, height: number) => void;
  onTimeUpdate: (currentTime: number) => void;
}

type DragAction =
  | { kind: "draw"; startX: number; startY: number; currX: number; currY: number }
  | {
      kind: "move";
      detId: string;
      startX: number;
      startY: number;
      origBox: [number, number, number, number];
    }
  | {
      kind: "resize";
      detId: string;
      handle: "nw" | "ne" | "sw" | "se";
      origBox: [number, number, number, number];
    };

const HANDLE_RADIUS = 7;

export const VideoCanvas: React.FC<VideoCanvasProps> = ({
  videoRef,
  videoUrl,
  videoWidth,
  videoHeight,
  currentFrame,
  detections,
  selectedDetectionId,
  onSelectDetection,
  onAddBox,
  onUpdateBox,
  toolMode,
  onToolModeChange,
  drawClass,
  onDrawClassChange,
  onVideoLoadedMetadata,
  onTimeUpdate,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const [livePreviewBlur, setLivePreviewBlur] = useState(true);
  const [dragAction, setDragAction] = useState<DragAction | null>(null);
  const [displaySize, setDisplaySize] = useState<{ w: number; h: number }>({
    w: 960,
    h: 540,
  });

  useEffect(() => {
    const updateSize = () => {
      const video = videoRef.current;
      if (!video) return;
      const rect = video.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setDisplaySize({ w: Math.round(rect.width), h: Math.round(rect.height) });
      }
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    if (containerRef.current) ro.observe(containerRef.current);
    if (videoRef.current) ro.observe(videoRef.current);
    window.addEventListener("resize", updateSize);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", updateSize);
    };
  }, [videoRef, videoUrl]);

  const toCanvasCoords = useCallback(
    (clientX: number, clientY: number): { vx: number; vy: number } => {
      const canvas = canvasRef.current;
      if (!canvas) return { vx: 0, vy: 0 };
      const rect = canvas.getBoundingClientRect();
      const scaleX = videoWidth / Math.max(1, rect.width);
      const scaleY = videoHeight / Math.max(1, rect.height);
      const vx = Math.max(0, Math.min(videoWidth, (clientX - rect.left) * scaleX));
      const vy = Math.max(0, Math.min(videoHeight, (clientY - rect.top) * scaleY));
      return { vx, vy };
    },
    [videoWidth, videoHeight],
  );

  const drawOverlay = useCallback(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const cw = canvas.width;
    const ch = canvas.height;
    ctx.clearRect(0, 0, cw, ch);

    const sx = cw / Math.max(1, videoWidth);
    const sy = ch / Math.max(1, videoHeight);

    if (livePreviewBlur && video && video.readyState >= 2) {
      if (!offscreenRef.current) {
        offscreenRef.current = document.createElement("canvas");
      }
      const off = offscreenRef.current;
      for (const det of detections) {
        if (det.status !== "manual_redacted" && det.status !== "needs_qa") continue;
        const [x1, y1, x2, y2] = det.bbox_xyxy;
        const dx = Math.round(x1 * sx);
        const dy = Math.round(y1 * sy);
        const dw = Math.max(2, Math.round((x2 - x1) * sx));
        const dh = Math.max(2, Math.round((y2 - y1) * sy));

        const blockW = Math.max(2, Math.round(dw / 10));
        const blockH = Math.max(2, Math.round(dh / 10));
        off.width = blockW;
        off.height = blockH;
        const offCtx = off.getContext("2d");
        if (!offCtx) continue;
        offCtx.imageSmoothingEnabled = true;
        offCtx.drawImage(video, x1, y1, x2 - x1, y2 - y1, 0, 0, blockW, blockH);

        ctx.save();
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(off, 0, 0, blockW, blockH, dx, dy, dw, dh);
        ctx.restore();
      }
    }

    for (const det of detections) {
      if (det.status === "rejected" && det.id !== selectedDetectionId) continue;

      const [x1, y1, x2, y2] = det.bbox_xyxy;
      const rx = x1 * sx;
      const ry = y1 * sy;
      const rw = (x2 - x1) * sx;
      const rh = (y2 - y1) * sy;

      let stroke = "#F59E0B";
      let dashed: number[] = [];
      let fillAlpha = "rgba(245, 158, 11, 0.08)";

      if (det.status === "auto_redacted") {
        stroke = "#34D399";
        dashed = [6, 4];
        fillAlpha = "rgba(52, 211, 153, 0.05)";
      } else if (det.status === "manual_redacted") {
        stroke = "#38BDF8";
        dashed = [];
        fillAlpha = "rgba(56, 189, 248, 0.10)";
      } else if (det.status === "rejected") {
        stroke = "#64748B";
        dashed = [3, 3];
        fillAlpha = "rgba(100, 116, 139, 0.05)";
      }

      const isSelected = det.id === selectedDetectionId;

      ctx.save();
      ctx.fillStyle = fillAlpha;
      ctx.fillRect(rx, ry, rw, rh);

      ctx.strokeStyle = stroke;
      ctx.lineWidth = isSelected ? 2.5 : 1.75;
      ctx.setLineDash(dashed);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.setLineDash([]);

      const label = `${det.class} ${(det.confidence * 100).toFixed(0)}%`;
      ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      const textW = ctx.measureText(label).width;
      const badgeW = textW + 10;
      const badgeH = 18;
      const badgeY = Math.max(0, ry - badgeH);
      ctx.fillStyle = "#121417";
      ctx.fillRect(rx, badgeY, badgeW, badgeH);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.strokeRect(rx, badgeY, badgeW, badgeH);
      ctx.fillStyle = stroke;
      ctx.fillText(label, rx + 5, badgeY + 13);

      if (isSelected) {
        const corners: Array<[number, number]> = [
          [rx, ry],
          [rx + rw, ry],
          [rx, ry + rh],
          [rx + rw, ry + rh],
        ];
        ctx.fillStyle = "#F8FAFC";
        ctx.strokeStyle = "#121417";
        ctx.lineWidth = 1.5;
        for (const [cx, cy] of corners) {
          ctx.fillRect(cx - 4, cy - 4, 8, 8);
          ctx.strokeRect(cx - 4, cy - 4, 8, 8);
        }
      }
      ctx.restore();
    }

    if (dragAction?.kind === "draw") {
      const rx = Math.min(dragAction.startX, dragAction.currX) * sx;
      const ry = Math.min(dragAction.startY, dragAction.currY) * sy;
      const rw = Math.abs(dragAction.currX - dragAction.startX) * sx;
      const rh = Math.abs(dragAction.currY - dragAction.startY) * sy;
      ctx.save();
      ctx.strokeStyle = "#38BDF8";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 3]);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
      ctx.fillRect(rx, ry, rw, rh);
      ctx.restore();
    }
  }, [detections, dragAction, livePreviewBlur, selectedDetectionId, videoHeight, videoRef, videoWidth]);

  useEffect(() => {
    drawOverlay();
  }, [drawOverlay, currentFrame, displaySize]);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!videoUrl) return;
    const { vx, vy } = toCanvasCoords(e.clientX, e.clientY);
    e.currentTarget.setPointerCapture(e.pointerId);

    const scaleTol = Math.max(8, (HANDLE_RADIUS * videoWidth) / Math.max(1, displaySize.w));

    if (toolMode === "select" && !e.shiftKey) {
      if (selectedDetectionId) {
        const sel = detections.find((d) => d.id === selectedDetectionId);
        if (sel) {
          const [x1, y1, x2, y2] = sel.bbox_xyxy;
          const handles: Array<{ name: "nw" | "ne" | "sw" | "se"; hx: number; hy: number }> = [
            { name: "nw", hx: x1, hy: y1 },
            { name: "ne", hx: x2, hy: y1 },
            { name: "sw", hx: x1, hy: y2 },
            { name: "se", hx: x2, hy: y2 },
          ];
          for (const h of handles) {
            if (Math.hypot(vx - h.hx, vy - h.hy) <= scaleTol) {
              setDragAction({
                kind: "resize",
                detId: sel.id,
                handle: h.name,
                origBox: [...sel.bbox_xyxy],
              });
              return;
            }
          }
        }
      }

      for (let i = detections.length - 1; i >= 0; i -= 1) {
        const det = detections[i];
        if (det.status === "rejected") continue;
        const [x1, y1, x2, y2] = det.bbox_xyxy;
        if (vx >= x1 && vx <= x2 && vy >= y1 && vy <= y2) {
          onSelectDetection(det.id);
          setDragAction({
            kind: "move",
            detId: det.id,
            startX: vx,
            startY: vy,
            origBox: [...det.bbox_xyxy],
          });
          return;
        }
      }
      onSelectDetection(null);
    }

    setDragAction({ kind: "draw", startX: vx, startY: vy, currX: vx, currY: vy });
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragAction) return;
    const { vx, vy } = toCanvasCoords(e.clientX, e.clientY);

    if (dragAction.kind === "draw") {
      setDragAction({ ...dragAction, currX: vx, currY: vy });
      return;
    }

    if (dragAction.kind === "move") {
      const dx = Math.round(vx - dragAction.startX);
      const dy = Math.round(vy - dragAction.startY);
      const [ox1, oy1, ox2, oy2] = dragAction.origBox;
      const bw = ox2 - ox1;
      const bh = oy2 - oy1;
      const nx1 = Math.max(0, Math.min(videoWidth - bw, ox1 + dx));
      const ny1 = Math.max(0, Math.min(videoHeight - bh, oy1 + dy));
      onUpdateBox(dragAction.detId, [nx1, ny1, nx1 + bw, ny1 + bh]);
      return;
    }

    if (dragAction.kind === "resize") {
      let [x1, y1, x2, y2] = dragAction.origBox;
      if (dragAction.handle.includes("w")) x1 = Math.min(x2 - 8, Math.round(vx));
      if (dragAction.handle.includes("e")) x2 = Math.max(x1 + 8, Math.round(vx));
      if (dragAction.handle.includes("n")) y1 = Math.min(y2 - 8, Math.round(vy));
      if (dragAction.handle.includes("s")) y2 = Math.max(y1 + 8, Math.round(vy));
      onUpdateBox(dragAction.detId, [
        Math.max(0, x1),
        Math.max(0, y1),
        Math.min(videoWidth, x2),
        Math.min(videoHeight, y2),
      ]);
    }
  };

  const handlePointerUp = () => {
    if (!dragAction) return;
    if (dragAction.kind === "draw") {
      const x1 = Math.round(Math.min(dragAction.startX, dragAction.currX));
      const y1 = Math.round(Math.min(dragAction.startY, dragAction.currY));
      const x2 = Math.round(Math.max(dragAction.startX, dragAction.currX));
      const y2 = Math.round(Math.max(dragAction.startY, dragAction.currY));
      if (x2 - x1 >= 10 && y2 - y1 >= 10) {
        onAddBox([x1, y1, x2, y2], drawClass);
      }
    }
    setDragAction(null);
  };

  return (
    <div className="video-stage">
      <div className="canvas-toolbar">
        <div className="tool-group">
          <button
            type="button"
            className={`tool-btn ${toolMode === "select" ? "active" : ""}`}
            onClick={() => onToolModeChange("select")}
            title="Select, move, or resize bounding boxes"
          >
            <MousePointer2 size={14} />
            <span>Select / Edit</span>
          </button>
          <button
            type="button"
            className={`tool-btn ${toolMode === "draw" ? "active" : ""}`}
            onClick={() => onToolModeChange("draw")}
            title="Drag on video to draw a new redaction box (or hold Shift + drag)"
          >
            <PlusSquare size={14} />
            <span>Draw Box</span>
          </button>
          <select
            aria-label="New box PII class"
            className="select-compact"
            value={drawClass}
            onChange={(e) => onDrawClassChange(e.target.value as PIIClass)}
          >
            <option value="license_plate">license_plate</option>
            <option value="face">face</option>
            <option value="screen">screen</option>
          </select>
        </div>

        <div className="tool-group">
          <button
            type="button"
            className={`tool-btn ${livePreviewBlur ? "active-emerald" : ""}`}
            onClick={() => setLivePreviewBlur((v) => !v)}
            title="Toggle live pixelate preview over newly drawn and QA boxes"
          >
            {livePreviewBlur ? <Eye size={14} /> : <EyeOff size={14} />}
            <span>Live Blur Preview</span>
          </button>
        </div>
      </div>

      <div ref={containerRef} className="video-viewport">
        {videoUrl ? (
          <div className="video-frame-wrapper">
            <video
              ref={videoRef}
              src={videoUrl}
              playsInline
              preload="auto"
              onLoadedMetadata={(e) => {
                const v = e.currentTarget;
                onVideoLoadedMetadata(v.duration, v.videoWidth, v.videoHeight);
              }}
              onTimeUpdate={(e) => onTimeUpdate(e.currentTarget.currentTime)}
              onSeeked={drawOverlay}
              className="studio-video"
            />
            <canvas
              ref={canvasRef}
              width={displaySize.w}
              height={displaySize.h}
              className={`overlay-canvas ${toolMode === "draw" ? "cursor-crosshair" : ""}`}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
            />
          </div>
        ) : (
          <div className="empty-viewport">
            <p className="empty-title">No Video Loaded</p>
            <p className="empty-sub">
              Click <strong>Load Sample Dataset</strong> above or drop a redacted <code>.mp4</code>{" "}
              + <code>qa_review.json</code> pair.
            </p>
          </div>
        )}
      </div>
    </div>
  );
};
