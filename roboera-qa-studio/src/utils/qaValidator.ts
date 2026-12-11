import {
  ActionInterval,
  QAReviewReport,
  QAValidationCheck,
  QAValidationReport,
} from "../types/schema";

export function validateDatasetForExport(
  report: QAReviewReport,
  actions: ActionInterval[],
): QAValidationReport {
  const unreviewedFrames = report.frames
    .filter((f) => f.needs_qa && f.review_status !== "approved")
    .map((f) => f.frame_idx);

  const overlapFrames = new Set<number>();
  let overlapPairs = 0;
  for (let i = 0; i < actions.length; i += 1) {
    for (let j = i + 1; j < actions.length; j += 1) {
      const a = actions[i];
      const b = actions[j];
      if (a.hand_track !== b.hand_track) {
        continue;
      }
      if (a.start_frame <= b.end_frame && b.start_frame <= a.end_frame) {
        overlapPairs += 1;
        overlapFrames.add(Math.max(a.start_frame, b.start_frame));
      }
    }
  }

  const shortActionFrames = actions
    .filter((a) => a.end_frame - a.start_frame < 6)
    .map((a) => a.start_frame);

  const motionBlurFrames = report.frames
    .filter((f) => f.flag_reasons.includes("motion_blur"))
    .map((f) => f.frame_idx);

  const checks: QAValidationCheck[] = [
    {
      id: "unreviewed_pii",
      label: "Unapproved needs_qa PII frames remaining",
      severity: unreviewedFrames.length === 0 ? "pass" : "warning",
      count: unreviewedFrames.length,
      detail:
        unreviewedFrames.length === 0
          ? "All flagged PII frames have been approved."
          : `${unreviewedFrames.length} flagged frame(s) still require reviewer approval.`,
      frame_indices: unreviewedFrames,
    },
    {
      id: "overlapping_actions",
      label: "Overlapping action intervals on same hand/track",
      severity: overlapPairs === 0 ? "pass" : "warning",
      count: overlapPairs,
      detail:
        overlapPairs === 0
          ? "No overlapping intervals detected on any hand track."
          : `${overlapPairs} overlapping interval pair(s) found on the same hand track.`,
      frame_indices: Array.from(overlapFrames).sort((a, b) => a - b),
    },
    {
      id: "short_actions",
      label: "Action clips shorter than 6 frames (< 0.2s)",
      severity: shortActionFrames.length === 0 ? "pass" : "warning",
      count: shortActionFrames.length,
      detail:
        shortActionFrames.length === 0
          ? "All action intervals meet the >= 6 frame minimum."
          : `${shortActionFrames.length} action interval(s) span fewer than 6 frames.`,
      frame_indices: shortActionFrames,
    },
    {
      id: "motion_blur_frames",
      label: "Frames flagged with motion_blur",
      severity: motionBlurFrames.length === 0 ? "pass" : "warning",
      count: motionBlurFrames.length,
      detail:
        motionBlurFrames.length === 0
          ? "No motion-blurred frames flagged in Stage 1."
          : `${motionBlurFrames.length} frame(s) flagged with motion_blur.`,
      frame_indices: motionBlurFrames,
    },
  ];

  const passed = checks.every((c) => c.severity === "pass");
  return { passed, checks };
}
