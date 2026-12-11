import React, { useEffect, useMemo, useRef } from "react";
import { AlertTriangle, CheckCircle2, Download, X } from "lucide-react";
import { ActionInterval, QAReviewReport } from "../types/schema";
import {
  buildCocoAnnotationsJson,
  buildRoboticsActionsJsonl,
  buildVerifiedRedactionsJson,
  triggerBlobDownload,
} from "../utils/exporters";
import { validateDatasetForExport } from "../utils/qaValidator";

interface ExportModalProps {
  open: boolean;
  onClose: () => void;
  report: QAReviewReport | null;
  actions: ActionInterval[];
  onJumpToFrame: (frameIdx: number) => void;
}

export const ExportModal: React.FC<ExportModalProps> = ({
  open,
  onClose,
  report,
  actions,
  onJumpToFrame,
}) => {
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  const validation = useMemo(() => {
    if (!report) return null;
    return validateDatasetForExport(report, actions);
  }, [report, actions]);

  if (!report || !validation) {
    return <dialog ref={dialogRef} className="studio-dialog" onClose={onClose} />;
  }

  return (
    <dialog
      ref={dialogRef}
      className="studio-dialog"
      onClose={onClose}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose();
      }}
    >
      <div className="dialog-card">
        <div className="dialog-header">
          <div>
            <h2>QA Validation & Dataset Export</h2>
            <p className="muted-text mono-tabular">
              Source: {report.video_metadata.source_file} ({report.video_metadata.total_frames}{" "}
              frames, {actions.length} action intervals)
            </p>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close export modal"
          >
            <X size={16} />
          </button>
        </div>

        <div className="validation-section">
          <div className="validation-banner">
            {validation.passed ? (
              <span className="banner-badge pass">
                <CheckCircle2 size={14} /> All Automated QA Checks Passed
              </span>
            ) : (
              <span className="banner-badge warn">
                <AlertTriangle size={14} /> Warnings Detected — Review or Export Anyway
              </span>
            )}
          </div>

          <ul className="check-list">
            {validation.checks.map((chk) => (
              <li key={chk.id} className={`check-row ${chk.severity}`}>
                <div className="check-main">
                  {chk.severity === "pass" ? (
                    <CheckCircle2 size={15} className="text-emerald" />
                  ) : (
                    <AlertTriangle size={15} className="text-amber" />
                  )}
                  <div>
                    <div className="check-title">{chk.label}</div>
                    <div className="check-detail">{chk.detail}</div>
                  </div>
                </div>
                {chk.frame_indices.length > 0 && (
                  <div className="frame-chip-row">
                    {chk.frame_indices.slice(0, 6).map((fIdx) => (
                      <button
                        key={fIdx}
                        type="button"
                        className="frame-jump-chip mono-tabular"
                        onClick={() => {
                          onJumpToFrame(fIdx);
                          onClose();
                        }}
                      >
                        F{fIdx}
                      </button>
                    ))}
                    {chk.frame_indices.length > 6 && (
                      <span className="muted-text mono-tabular">
                        +{chk.frame_indices.length - 6} more
                      </span>
                    )}
                  </div>
                )}
              </li>
            ))}
          </ul>
        </div>

        <div className="export-grid">
          <button
            type="button"
            className="export-card-btn"
            onClick={() =>
              triggerBlobDownload(
                buildVerifiedRedactionsJson(report),
                "qa_verified_redactions.json",
              )
            }
          >
            <Download size={16} className="text-emerald" />
            <div>
              <div className="export-title mono-tabular">qa_verified_redactions.json</div>
              <div className="export-sub">Updated Stage 1 schema + human approvals</div>
            </div>
          </button>

          <button
            type="button"
            className="export-card-btn"
            onClick={() =>
              triggerBlobDownload(
                buildCocoAnnotationsJson(report),
                "coco_pii_annotations.json",
              )
            }
          >
            <Download size={16} className="text-sky" />
            <div>
              <div className="export-title mono-tabular">coco_pii_annotations.json</div>
              <div className="export-sub">Standard COCO detection dataset</div>
            </div>
          </button>

          <button
            type="button"
            className="export-card-btn"
            onClick={() =>
              triggerBlobDownload(
                buildRoboticsActionsJsonl(report, actions),
                "robotics_actions.jsonl",
                "application/x-ndjson",
              )
            }
          >
            <Download size={16} className="text-amber" />
            <div>
              <div className="export-title mono-tabular">robotics_actions.jsonl</div>
              <div className="export-sub">Egocentric verb/object/ASR episode log</div>
            </div>
          </button>
        </div>
      </div>
    </dialog>
  );
};
