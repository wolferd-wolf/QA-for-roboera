import React, { useState } from "react";
import { Clapperboard, Languages, Plus, Trash2 } from "lucide-react";
import {
  ActionInterval,
  ActionVerb,
  HandTrack,
  SpeechLocale,
} from "../types/schema";

interface ActionPanelProps {
  currentFrame: number;
  fps: number;
  inFrame: number | null;
  outFrame: number | null;
  actions: ActionInterval[];
  onMarkIn: () => void;
  onMarkOut: () => void;
  onAddAction: (action: Omit<ActionInterval, "id" | "start_sec" | "end_sec">) => void;
  onDeleteAction: (id: string) => void;
  onSeekFrame: (frame: number) => void;
}

const VERBS: ActionVerb[] = [
  "pick",
  "place",
  "open",
  "close",
  "push",
  "pour",
  "wipe",
  "inspect",
  "other",
];

const HAND_TRACKS: Array<{ value: HandTrack; label: string }> = [
  { value: "right_hand", label: "Right Hand" },
  { value: "left_hand", label: "Left Hand" },
  { value: "bimanual", label: "Bimanual" },
];

export const ActionPanel: React.FC<ActionPanelProps> = ({
  currentFrame,
  fps,
  inFrame,
  outFrame,
  actions,
  onMarkIn,
  onMarkOut,
  onAddAction,
  onDeleteAction,
  onSeekFrame,
}) => {
  const [verb, setVerb] = useState<ActionVerb>("pick");
  const [handTrack, setHandTrack] = useState<HandTrack>("right_hand");
  const [targetObject, setTargetObject] = useState("steel_cup");
  const [speechLocale, setSpeechLocale] = useState<SpeechLocale>("en-IN");
  const [speechNote, setSpeechNote] = useState("");

  const canSave =
    inFrame !== null &&
    outFrame !== null &&
    outFrame > inFrame &&
    targetObject.trim().length > 0;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSave || inFrame === null || outFrame === null) return;
    onAddAction({
      start_frame: inFrame,
      end_frame: outFrame,
      verb,
      target_object: targetObject.trim(),
      hand_track: handTrack,
      speech_locale: speechLocale,
      speech_note: speechNote.trim(),
      qa_status: "verified",
    });
    setSpeechNote("");
  };

  return (
    <aside className="side-panel">
      <div className="panel-header">
        <div className="panel-title-row">
          <Clapperboard size={15} className="text-sky" />
          <h2>Egocentric Actions</h2>
        </div>
        <span className="stat-pill slate mono-tabular">{actions.length} clips</span>
      </div>

      <form className="action-form" onSubmit={handleSubmit}>
        <div className="io-button-row">
          <button
            type="button"
            className="btn-secondary"
            onClick={onMarkIn}
            title="Mark Action Start at current frame (I)"
          >
            Mark In (I)
            <span className="mono-tabular muted-text">
              {inFrame !== null ? ` #${inFrame}` : ""}
            </span>
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={onMarkOut}
            title="Mark Action End at current frame (O)"
          >
            Mark Out (O)
            <span className="mono-tabular muted-text">
              {outFrame !== null ? ` #${outFrame}` : ""}
            </span>
          </button>
        </div>

        <div className="field-block">
          <span className="field-label">Hand Track</span>
          <div className="segmented-row">
            {HAND_TRACKS.map((ht) => (
              <button
                key={ht.value}
                type="button"
                className={`seg-btn ${handTrack === ht.value ? "active" : ""}`}
                onClick={() => setHandTrack(ht.value)}
              >
                {ht.label}
              </button>
            ))}
          </div>
        </div>

        <div className="field-block">
          <span className="field-label">Action Verb</span>
          <div className="verb-grid">
            {VERBS.map((v) => (
              <button
                key={v}
                type="button"
                className={`verb-pill ${verb === v ? "active" : ""}`}
                onClick={() => setVerb(v)}
              >
                {v}
              </button>
            ))}
          </div>
        </div>

        <label className="field-block">
          <span className="field-label">Target Object</span>
          <input
            type="text"
            className="text-input mono-tabular"
            value={targetObject}
            onChange={(e) => setTargetObject(e.target.value)}
            placeholder="e.g., steel_cup, cabinet_door"
          />
        </label>

        <div className="field-block">
          <div className="field-label-row">
            <span className="field-label">
              <Languages size={12} /> Regional Speech / ASR Note
            </span>
            <select
              aria-label="Speech locale"
              className="select-compact"
              value={speechLocale}
              onChange={(e) => setSpeechLocale(e.target.value as SpeechLocale)}
            >
              <option value="en-IN">en-IN</option>
              <option value="te-IN">te-IN</option>
            </select>
          </div>
          <textarea
            rows={2}
            className="text-input"
            value={speechNote}
            onChange={(e) => setSpeechNote(e.target.value)}
            placeholder={
              speechLocale === "te-IN"
                ? "తెలుగు లేదా transliterated narration note..."
                : "Optional spoken narration transcript..."
            }
          />
        </div>

        <button type="submit" className="btn-primary full-width" disabled={!canSave}>
          <Plus size={14} />
          <span>
            Save Interval
            {inFrame !== null && outFrame !== null && outFrame > inFrame
              ? ` (${((outFrame - inFrame) / Math.max(1, fps)).toFixed(2)}s)`
              : ""}
          </span>
        </button>
      </form>

      <div className="queue-scroll">
        <div className="section-subhead">
          <span>Annotated Intervals ({actions.length})</span>
          <span className="mono-tabular muted-text">@{currentFrame}</span>
        </div>
        {actions.length === 0 ? (
          <p className="muted-note">
            Press <code>I</code> and <code>O</code> during playback to mark an action clip.
          </p>
        ) : (
          <ul className="action-list">
            {actions.map((act) => (
              <li key={act.id} className="action-card">
                <div className="action-card-top">
                  <button
                    type="button"
                    className="action-seek-btn"
                    onClick={() => onSeekFrame(act.start_frame)}
                  >
                    <span className="verb-tag">{act.verb}</span>
                    <span className="obj-name">{act.target_object}</span>
                  </button>
                  <button
                    type="button"
                    className="icon-mini danger"
                    onClick={() => onDeleteAction(act.id)}
                    title="Delete action interval"
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
                <div className="action-card-meta mono-tabular">
                  <span>
                    F{act.start_frame}–F{act.end_frame} ({(act.end_sec - act.start_sec).toFixed(2)}
                    s)
                  </span>
                  <span>{act.hand_track}</span>
                </div>
                {act.speech_note && (
                  <p className="speech-preview">
                    <span className="locale-badge mono-tabular">{act.speech_locale}</span>{" "}
                    {act.speech_note}
                  </p>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    </aside>
  );
};
