import React, { useRef } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  SkipBack,
  SkipForward,
} from "lucide-react";
import { ActionInterval, FrameRecord, HandTrack } from "../types/schema";

interface TimelineBarProps {
  totalFrames: number;
  fps: number;
  currentFrame: number;
  isPlaying: boolean;
  frames: FrameRecord[];
  actions: ActionInterval[];
  inFrame: number | null;
  outFrame: number | null;
  onSeekFrame: (frame: number) => void;
  onTogglePlay: () => void;
  onPrevFlagged: () => void;
  onNextFlagged: () => void;
}

const HAND_TRACKS: HandTrack[] = ["left_hand", "right_hand", "bimanual"];

export const TimelineBar: React.FC<TimelineBarProps> = ({
  totalFrames,
  fps,
  currentFrame,
  isPlaying,
  frames,
  actions,
  inFrame,
  outFrame,
  onSeekFrame,
  onTogglePlay,
  onPrevFlagged,
  onNextFlagged,
}) => {
  const trackRef = useRef<HTMLDivElement>(null);
  const maxIdx = Math.max(1, totalFrames - 1);

  const handleScrub = (clientX: number) => {
    const el = trackRef.current;
    if (!el || totalFrames <= 0) return;
    const rect = el.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    onSeekFrame(Math.round(ratio * maxIdx));
  };

  const currentSec = currentFrame / Math.max(1, fps);
  const totalSec = totalFrames / Math.max(1, fps);
  const playheadPct = (currentFrame / maxIdx) * 100;

  return (
    <div className="timeline-panel">
      <div className="transport-row">
        <div className="transport-controls">
          <button
            type="button"
            className="icon-btn"
            onClick={onPrevFlagged}
            title="Previous Flagged Frame (P)"
          >
            <SkipBack size={15} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => onSeekFrame(Math.max(0, currentFrame - 1))}
            title="Previous Frame (Left Arrow)"
          >
            <ChevronLeft size={16} />
          </button>
          <button
            type="button"
            className="icon-btn primary-transport"
            onClick={onTogglePlay}
            title="Play / Pause (Space)"
          >
            {isPlaying ? <Pause size={15} /> : <Play size={15} />}
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => onSeekFrame(Math.min(maxIdx, currentFrame + 1))}
            title="Next Frame (Right Arrow)"
          >
            <ChevronRight size={16} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={onNextFlagged}
            title="Next Flagged Frame (N)"
          >
            <SkipForward size={15} />
          </button>
        </div>

        <div className="timecode-readout mono-tabular">
          <span>
            FRAME <strong>{String(currentFrame).padStart(4, "0")}</strong> /{" "}
            {String(Math.max(0, totalFrames - 1)).padStart(4, "0")}
          </span>
          <span className="divider-dot">|</span>
          <span>
            {currentSec.toFixed(3)}s / {totalSec.toFixed(3)}s
          </span>
          <span className="divider-dot">|</span>
          <span>{fps.toFixed(2)} FPS</span>
        </div>

        <div className="io-badges mono-tabular">
          <span className={`io-chip ${inFrame !== null ? "set" : ""}`}>
            IN: {inFrame !== null ? inFrame : "--"}
          </span>
          <span className={`io-chip ${outFrame !== null ? "set" : ""}`}>
            OUT: {outFrame !== null ? outFrame : "--"}
          </span>
        </div>
      </div>

      <div
        ref={trackRef}
        className="scrubber-track"
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          handleScrub(e.clientX);
        }}
        onPointerMove={(e) => {
          if (e.buttons === 1) handleScrub(e.clientX);
        }}
      >
        {inFrame !== null && outFrame !== null && outFrame >= inFrame && (
          <div
            className="io-range-band"
            style={{
              left: `${(inFrame / maxIdx) * 100}%`,
              width: `${Math.max(0.5, ((outFrame - inFrame) / maxIdx) * 100)}%`,
            }}
          />
        )}

        {frames
          .filter((f) => f.needs_qa)
          .map((f) => {
            const leftPct = (f.frame_idx / maxIdx) * 100;
            const cls =
              f.review_status === "approved"
                ? "marker-approved"
                : f.review_status === "needs_re_redaction" ||
                    f.flag_reasons.includes("motion_blur")
                  ? "marker-red"
                  : "marker-amber";
            return (
              <div
                key={f.frame_idx}
                className={`qa-marker ${cls}`}
                style={{ left: `${leftPct}%` }}
                title={`Frame ${f.frame_idx}: ${f.flag_reasons.join(", ")}`}
              />
            );
          })}

        <div className="playhead" style={{ left: `${playheadPct}%` }} />
      </div>

      <div className="action-tracks">
        {HAND_TRACKS.map((track) => {
          const trackActions = actions.filter((a) => a.hand_track === track);
          return (
            <div key={track} className="action-track-row">
              <span className="track-label mono-tabular">{track.replace("_", " ")}</span>
              <div className="track-lane">
                {trackActions.map((act) => {
                  const leftPct = (act.start_frame / maxIdx) * 100;
                  const widthPct = Math.max(
                    0.8,
                    ((act.end_frame - act.start_frame) / maxIdx) * 100,
                  );
                  return (
                    <button
                      key={act.id}
                      type="button"
                      className="action-bar-pill"
                      style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                      onClick={() => onSeekFrame(act.start_frame)}
                      title={`${act.verb} ${act.target_object} (${act.start_frame}-${act.end_frame})`}
                    >
                      <span>
                        {act.verb} {act.target_object}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
