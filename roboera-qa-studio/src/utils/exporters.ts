import { ActionInterval, PIIClass, QAReviewReport } from "../types/schema";

const COCO_CATEGORIES: Array<{ id: number; name: PIIClass; supercategory: string }> = [
  { id: 1, name: "face", supercategory: "pii" },
  { id: 2, name: "license_plate", supercategory: "pii" },
  { id: 3, name: "screen", supercategory: "pii" },
];

const CLASS_TO_CATEGORY_ID: Record<PIIClass, number> = {
  face: 1,
  license_plate: 2,
  screen: 3,
};

export function buildVerifiedRedactionsJson(report: QAReviewReport): string {
  const byClass: Record<string, number> = { face: 0, license_plate: 0, screen: 0 };
  let autoCount = 0;
  let needsQaCount = 0;

  for (const frame of report.frames) {
    if (frame.needs_qa && frame.review_status !== "approved") {
      needsQaCount += 1;
    }
    for (const det of frame.detections) {
      if (det.status === "rejected") {
        continue;
      }
      byClass[det.class] = (byClass[det.class] ?? 0) + 1;
      if (det.status === "auto_redacted" || det.status === "manual_redacted") {
        autoCount += 1;
      }
    }
  }

  const verified: QAReviewReport = {
    video_metadata: { ...report.video_metadata },
    summary: {
      auto_redacted_boxes: autoCount,
      needs_qa_frames: needsQaCount,
      detections_by_class: byClass,
    },
    frames: report.frames.map((f) => ({
      ...f,
      detections: f.detections.map((d) => ({ ...d, bbox_xyxy: [...d.bbox_xyxy] })),
    })),
  };

  return JSON.stringify(verified, null, 2) + "\n";
}

export function buildCocoAnnotationsJson(report: QAReviewReport): string {
  const images: Array<{
    id: number;
    file_name: string;
    width: number;
    height: number;
    frame_idx: number;
    timestamp_sec: number;
  }> = [];

  const annotations: Array<{
    id: number;
    image_id: number;
    category_id: number;
    bbox: [number, number, number, number];
    area: number;
    iscrowd: 0;
    score: number;
    status: string;
  }> = [];

  let nextAnnId = 1;
  const stem = report.video_metadata.source_file.replace(/\.[^.]+$/, "");

  for (const frame of report.frames) {
    const activeDets = frame.detections.filter((d) => d.status !== "rejected");
    if (activeDets.length === 0) {
      continue;
    }
    const imageId = frame.frame_idx + 1;
    images.push({
      id: imageId,
      file_name: `${stem}_frame_${String(frame.frame_idx).padStart(6, "0")}.jpg`,
      width: report.video_metadata.width,
      height: report.video_metadata.height,
      frame_idx: frame.frame_idx,
      timestamp_sec: frame.timestamp_sec,
    });

    for (const det of activeDets) {
      const [x1, y1, x2, y2] = det.bbox_xyxy;
      const bw = Math.max(0, x2 - x1);
      const bh = Math.max(0, y2 - y1);
      annotations.push({
        id: nextAnnId++,
        image_id: imageId,
        category_id: CLASS_TO_CATEGORY_ID[det.class],
        bbox: [x1, y1, bw, bh],
        area: bw * bh,
        iscrowd: 0,
        score: det.confidence,
        status: det.status,
      });
    }
  }

  const coco = {
    info: {
      description: "RoboEra Stage 2 Verified PII Detections",
      version: "1.0",
      date_created: new Date().toISOString(),
      source_video: report.video_metadata.source_file,
    },
    categories: COCO_CATEGORIES,
    images,
    annotations,
  };

  return JSON.stringify(coco, null, 2) + "\n";
}

export function buildRoboticsActionsJsonl(
  report: QAReviewReport,
  actions: ActionInterval[],
): string {
  if (actions.length === 0) {
    return "";
  }
  return (
    actions
      .map((a) =>
        JSON.stringify({
          episode_source: report.video_metadata.source_file,
          redacted_video: report.video_metadata.redacted_file,
          action_id: a.id,
          start_frame: a.start_frame,
          end_frame: a.end_frame,
          start_sec: Number(a.start_sec.toFixed(3)),
          end_sec: Number(a.end_sec.toFixed(3)),
          duration_sec: Number((a.end_sec - a.start_sec).toFixed(3)),
          verb: a.verb,
          target_object: a.target_object,
          hand_track: a.hand_track,
          speech_locale: a.speech_locale,
          speech_note: a.speech_note,
          qa_status: a.qa_status,
        }),
      )
      .join("\n") + "\n"
  );
}

export function triggerBlobDownload(
  content: string,
  filename: string,
  mimeType = "application/json",
): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
