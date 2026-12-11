export type PIIClass = "face" | "license_plate" | "screen";

export type DetectionStatus =
  | "auto_redacted"
  | "needs_qa"
  | "manual_redacted"
  | "rejected";

export type FrameReviewStatus = "unreviewed" | "approved" | "needs_re_redaction";

export interface DetectionRecord {
  id: string;
  class: PIIClass;
  confidence: number;
  status: DetectionStatus;
  bbox_xyxy: [number, number, number, number];
}

export interface FrameRecord {
  frame_idx: number;
  timestamp_sec: number;
  needs_qa: boolean;
  flag_reasons: string[];
  detections: DetectionRecord[];
  review_status?: FrameReviewStatus;
  reviewed_at?: string;
}

export interface VideoMetadata {
  source_file: string;
  redacted_file: string;
  width: number;
  height: number;
  fps: number;
  total_frames: number;
  processing_fps: number;
}

export interface SummaryStats {
  auto_redacted_boxes: number;
  needs_qa_frames: number;
  detections_by_class: Record<string, number>;
}

export interface QAReviewReport {
  video_metadata: VideoMetadata;
  summary: SummaryStats;
  frames: FrameRecord[];
}

export type ActionVerb =
  | "pick"
  | "place"
  | "open"
  | "close"
  | "push"
  | "pour"
  | "wipe"
  | "inspect"
  | "other";

export type HandTrack = "left_hand" | "right_hand" | "bimanual";
export type SpeechLocale = "en-IN" | "te-IN";

export interface ActionInterval {
  id: string;
  start_frame: number;
  end_frame: number;
  start_sec: number;
  end_sec: number;
  verb: ActionVerb;
  target_object: string;
  hand_track: HandTrack;
  speech_locale: SpeechLocale;
  speech_note: string;
  qa_status: "verified" | "needs_review";
}

export type CheckSeverity = "pass" | "warning";

export interface QAValidationCheck {
  id: string;
  label: string;
  severity: CheckSeverity;
  count: number;
  detail: string;
  frame_indices: number[];
}

export interface QAValidationReport {
  passed: boolean;
  checks: QAValidationCheck[];
}
