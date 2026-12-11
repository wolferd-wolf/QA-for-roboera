import React from "react";
import {
  AlertTriangle,
  CheckCircle2,
  PlusSquare,
  RotateCcw,
  ShieldAlert,
  Trash2,
  XCircle,
} from "lucide-react";
import {
  DetectionRecord,
  FrameRecord,
  FrameReviewStatus,
} from "../types/schema";

interface QaQueuePanelProps {
  frames: FrameRecord[];
  currentFrame: number;
  currentFrameRecord: FrameRecord | null;
  selectedDetectionId: string | null;
  onSelectFrame: (frameIdx: number) => void;
  onSelectDetection: (id: string | null) => void;
  onSetFrameReviewStatus: (frameIdx: number, status: FrameReviewStatus) => void;
  onToggleDetectionReject: (frameIdx: number, detId: string) => void;
  onDeleteDetection: (frameIdx: number, detId: string) => void;
  onStartDrawBox: () => void;
}

export const QaQueuePanel: React.FC<QaQueuePanelProps> = ({
  frames,
  currentFrame,
  currentFrameRecord,
  selectedDetectionId,
  onSelectFrame,
  onSelectDetection,
  onSetFrameReviewStatus,
  onToggleDetectionReject,
  onDeleteDetection,
  onStartDrawBox,
}) => {
  const flaggedFrames = frames.filter((f) => f.needs_qa);
  const approvedCount = flaggedFrames.filter((f) => f.review_status === "approved").length;
  const remainingCount = flaggedFrames.length - approvedCount;

  const activeDetections: DetectionRecord[] = currentFrameRecord?.detections ?? [];

  return (
    <aside className="side-panel">
      <div className="panel-header">
        <div className="panel-title-row">
          <ShieldAlert size={15} className="text-amber" />
          <h2>PII QA Queue</h2>
        </div>
        <div className="panel-stats mono-tabular">
          <span className="stat-pill amber">{remainingCount} pending</span>
          <span className="stat-pill emerald">{approvedCount} approved</span>
        </div>
      </div>

      <div className="inspector-card">
        <div className="inspector-top">
          <span className="mono-tabular frame-badge">FRAME #{currentFrame}</span>
          <div className="inspector-actions">
            <button
              type="button"
              className="btn-xs"
              onClick={onStartDrawBox}
              title="Draw a manual redaction box on this frame"
            >
              <PlusSquare size={12} />
              <span>Add Box</span>
            </button>
          </div>
        </div>

        <div className="review-btn-row">
          <button
            type="button"
            className={`review-btn approve ${
              currentFrameRecord?.review_status === "approved" ? "active" : ""
            }`}
            onClick={() => onSetFrameReviewStatus(currentFrame, "approved")}
          >
            <CheckCircle2 size={13} />
            <span>Approve Frame</span>
          </button>
          <button
            type="button"
            className={`review-btn reject ${
              currentFrameRecord?.review_status === "needs_re_redaction" ? "active" : ""
            }`}
            onClick={() => onSetFrameReviewStatus(currentFrame, "needs_re_redaction")}
          >
            <XCircle size={13} />
            <span>Needs Re-Redaction</span>
          </button>
        </div>

        {activeDetections.length === 0 ? (
          <p className="muted-note">
            No PII boxes on frame {currentFrame}. Use <strong>Add Box</strong> to redact missed
            items.
          </p>
        ) : (
          <ul className="detection-list">
            {activeDetections.map((det) => (
              <li
                key={det.id}
                className={`detection-item ${
                  det.id === selectedDetectionId ? "selected" : ""
                } ${det.status === "rejected" ? "rejected" : ""}`}
                onClick={() => onSelectDetection(det.id)}
              >
                <div className="det-main">
                  <span className={`status-dot ${det.status}`} />
                  <span className="det-class">{det.class}</span>
                  <span className="det-conf mono-tabular">
                    {(det.confidence * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="det-meta-row">
                  <span className="det-status mono-tabular">{det.status}</span>
                  <div className="det-controls">
                    <button
                      type="button"
                      className="icon-mini"
                      onClick={(e) => {
                        e.stopPropagation();
                        onToggleDetectionReject(currentFrame, det.id);
                      }}
                      title={
                        det.status === "rejected"
                          ? "Restore detection"
                          : "Reject false positive"
                      }
                    >
                      {det.status === "rejected" ? (
                        <RotateCcw size={12} />
                      ) : (
                        <XCircle size={12} />
                      )}
                    </button>
                    <button
                      type="button"
                      className="icon-mini danger"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteDetection(currentFrame, det.id);
                      }}
                      title="Delete box"
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="queue-scroll">
        <div className="section-subhead">
          <span>Flagged Frames ({flaggedFrames.length})</span>
          <span className="shortcut-hint mono-tabular">N / P</span>
        </div>
        {flaggedFrames.length === 0 ? (
          <p className="muted-note">No frames flagged for QA in this dataset.</p>
        ) : (
          <ul className="queue-list">
            {flaggedFrames.map((f) => {
              const isCurr = f.frame_idx === currentFrame;
              const isApproved = f.review_status === "approved";
              const isFlaggedBad = f.review_status === "needs_re_redaction";
              return (
                <li key={f.frame_idx}>
                  <button
                    type="button"
                    className={`queue-row ${isCurr ? "current" : ""}`}
                    onClick={() => onSelectFrame(f.frame_idx)}
                  >
                    <div className="queue-row-top">
                      <span className="mono-tabular">F{String(f.frame_idx).padStart(4, "0")}</span>
                      <span className="mono-tabular muted-text">
                        {f.timestamp_sec.toFixed(2)}s
                      </span>
                      {isApproved ? (
                        <CheckCircle2 size={13} className="text-emerald" />
                      ) : isFlaggedBad ? (
                        <XCircle size={13} className="text-red" />
                      ) : (
                        <AlertTriangle size={13} className="text-amber" />
                      )}
                    </div>
                    <div className="queue-reasons">
                      {f.flag_reasons.map((r) => (
                        <span key={r} className="reason-tag">
                          {r}
                        </span>
                      ))}
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </aside>
  );
};
