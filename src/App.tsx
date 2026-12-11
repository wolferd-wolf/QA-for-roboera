import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Download,
  Film,
  FolderOpen,
  HardDrive,
  ShieldCheck,
  Upload,
} from "lucide-react";
import { ActionPanel } from "./components/ActionPanel";
import { ExportModal } from "./components/ExportModal";
import { QaQueuePanel } from "./components/QaQueuePanel";
import { TimelineBar } from "./components/TimelineBar";
import { CanvasToolMode, VideoCanvas } from "./components/VideoCanvas";
import {
  ActionInterval,
  FrameRecord,
  FrameReviewStatus,
  PIIClass,
  QAReviewReport,
} from "./types/schema";
import {
  loadSessionFromIndexedDB,
  saveSessionToIndexedDB,
} from "./utils/storage";

export function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const objectUrlRef = useRef<string | null>(null);

  const [datasetKey, setDatasetKey] = useState<string | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [report, setReport] = useState<QAReviewReport | null>(null);
  const [actions, setActions] = useState<ActionInterval[]>([]);

  const [currentFrame, setCurrentFrame] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [selectedDetectionId, setSelectedDetectionId] = useState<string | null>(null);
  const [toolMode, setToolMode] = useState<CanvasToolMode>("select");
  const [drawClass, setDrawClass] = useState<PIIClass>("license_plate");

  const [inFrame, setInFrame] = useState<number | null>(null);
  const [outFrame, setOutFrame] = useState<number | null>(null);
  const [exportOpen, setExportOpen] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [statusBanner, setStatusBanner] = useState<string>(
    "Load a sample or drop MP4 + qa_review.json",
  );

  const fps = report?.video_metadata.fps || 30.0;
  const totalFrames = report?.video_metadata.total_frames || 0;
  const videoWidth = report?.video_metadata.width || 1280;
  const videoHeight = report?.video_metadata.height || 720;

  // Cleanup blob URL on unmount
  useEffect(() => {
    return () => {
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, []);

  // Autosave to IndexedDB whenever report or actions mutate
  useEffect(() => {
    if (!datasetKey || !report) return;
    const timer = window.setTimeout(() => {
      void saveSessionToIndexedDB(datasetKey, report, actions);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [datasetKey, report, actions]);

  const seekFrame = useCallback(
    (frameIdx: number) => {
      const clamped = Math.max(0, Math.min(Math.max(0, totalFrames - 1), frameIdx));
      setCurrentFrame(clamped);
      const video = videoRef.current;
      if (video && fps > 0) {
        video.currentTime = (clamped + 0.01) / fps;
      }
    },
    [fps, totalFrames],
  );

  const togglePlay = useCallback(() => {
    const video = videoRef.current;
    if (!video || !videoUrl) return;
    if (video.paused) {
      void video.play();
      setIsPlaying(true);
    } else {
      video.pause();
      setIsPlaying(false);
    }
  }, [videoUrl]);

  const flaggedIndices = useMemo(() => {
    if (!report) return [];
    return report.frames.filter((f) => f.needs_qa).map((f) => f.frame_idx);
  }, [report]);

  const jumpNextFlagged = useCallback(() => {
    if (flaggedIndices.length === 0) return;
    const next = flaggedIndices.find((idx) => idx > currentFrame) ?? flaggedIndices[0];
    seekFrame(next);
  }, [currentFrame, flaggedIndices, seekFrame]);

  const jumpPrevFlagged = useCallback(() => {
    if (flaggedIndices.length === 0) return;
    const prev =
      [...flaggedIndices].reverse().find((idx) => idx < currentFrame) ??
      flaggedIndices[flaggedIndices.length - 1];
    seekFrame(prev);
  }, [currentFrame, flaggedIndices, seekFrame]);

  // Global NLE keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (exportOpen) return;

      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        seekFrame(currentFrame + 1);
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        seekFrame(currentFrame - 1);
      } else if (e.key === "n" || e.key === "N") {
        e.preventDefault();
        jumpNextFlagged();
      } else if (e.key === "p" || e.key === "P") {
        e.preventDefault();
        jumpPrevFlagged();
      } else if (e.key === "i" || e.key === "I") {
        e.preventDefault();
        setInFrame(currentFrame);
      } else if (e.key === "o" || e.key === "O") {
        e.preventDefault();
        setOutFrame(currentFrame);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    currentFrame,
    exportOpen,
    jumpNextFlagged,
    jumpPrevFlagged,
    seekFrame,
    togglePlay,
  ]);

  const applyLoadedDataset = useCallback(
    async (key: string, nextVideoUrl: string, parsedReport: QAReviewReport) => {
      const saved = await loadSessionFromIndexedDB(key);
      if (saved) {
        setReport(saved.report);
        setActions(saved.actions);
        setStatusBanner(`Restored saved session for ${parsedReport.video_metadata.source_file}`);
      } else {
        setReport(parsedReport);
        setActions([]);
        setStatusBanner(`Loaded ${parsedReport.video_metadata.source_file}`);
      }
      setDatasetKey(key);
      setVideoUrl(nextVideoUrl);
      setCurrentFrame(0);
      setInFrame(null);
      setOutFrame(null);
      setSelectedDetectionId(null);
      setIsPlaying(false);
    },
    [],
  );

  const loadBundledSample = async (preset: "dashcam" | "synth") => {
    const mp4Path =
      preset === "dashcam" ? "./sample/sample_redacted.mp4" : "./sample/synth_redacted.mp4";
    const jsonPath =
      preset === "dashcam" ? "./sample/qa_review.json" : "./sample/synth_qa_review.json";
    try {
      setStatusBanner("Loading sample dataset");
      const resp = await fetch(jsonPath);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const parsed = (await resp.json()) as QAReviewReport;
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
        objectUrlRef.current = null;
      }
      await applyLoadedDataset(`sample:${preset}`, mp4Path, parsed);
    } catch (err) {
      setStatusBanner(`Failed to load sample dataset: ${String(err)}`);
    }
  };

  const handleFilesSelected = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    const videoFile = files.find(
      (f) => f.type.startsWith("video/") || /\.(mp4|webm|mov)$/i.test(f.name),
    );
    const jsonFile = files.find((f) => f.name.endsWith(".json"));

    if (!videoFile && !jsonFile) {
      setStatusBanner("Select a .mp4/.webm video and/or qa_review.json file.");
      return;
    }

    let nextUrl = videoUrl;
    if (videoFile) {
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
      nextUrl = URL.createObjectURL(videoFile);
      objectUrlRef.current = nextUrl;
    }

    if (jsonFile) {
      const text = await jsonFile.text();
      const parsed = JSON.parse(text) as QAReviewReport;
      const key = `local:${videoFile?.name ?? parsed.video_metadata.source_file}:${jsonFile.name}`;
      if (nextUrl) {
        await applyLoadedDataset(key, nextUrl, parsed);
      } else {
        setReport(parsed);
        setStatusBanner(`Loaded ${jsonFile.name} — now select matching video.`);
      }
    } else if (videoFile && nextUrl) {
      setVideoUrl(nextUrl);
      if (!report) {
        const stubReport: QAReviewReport = {
          video_metadata: {
            source_file: videoFile.name,
            redacted_file: videoFile.name,
            width: 1280,
            height: 720,
            fps: 30,
            total_frames: 1,
            processing_fps: 0,
          },
          summary: {
            auto_redacted_boxes: 0,
            needs_qa_frames: 0,
            detections_by_class: { face: 0, license_plate: 0, screen: 0 },
          },
          frames: [],
        };
        setDatasetKey(`local:${videoFile.name}`);
        setReport(stubReport);
      }
      setStatusBanner(`Loaded video ${videoFile.name}`);
    }
  };

  const currentFrameRecord = useMemo<FrameRecord | null>(() => {
    if (!report) return null;
    return report.frames.find((f) => f.frame_idx === currentFrame) ?? null;
  }, [report, currentFrame]);

  const mutateFrameRecord = useCallback(
    (frameIdx: number, updater: (prev: FrameRecord) => FrameRecord) => {
      setReport((prev) => {
        if (!prev) return prev;
        const idx = prev.frames.findIndex((f) => f.frame_idx === frameIdx);
        const nextFrames = [...prev.frames];
        if (idx >= 0) {
          nextFrames[idx] = updater(nextFrames[idx]);
        } else {
          const base: FrameRecord = {
            frame_idx: frameIdx,
            timestamp_sec: Number((frameIdx / Math.max(1, prev.video_metadata.fps)).toFixed(3)),
            needs_qa: false,
            flag_reasons: [],
            detections: [],
          };
          nextFrames.push(updater(base));
          nextFrames.sort((a, b) => a.frame_idx - b.frame_idx);
        }
        return { ...prev, frames: nextFrames };
      });
    },
    [],
  );

  const handleAddBox = (bbox: [number, number, number, number], piiClass: PIIClass) => {
    const newId = `manual_${currentFrame}_${Date.now()}`;
    mutateFrameRecord(currentFrame, (rec) => ({
      ...rec,
      detections: [
        ...rec.detections,
        {
          id: newId,
          class: piiClass,
          confidence: 1.0,
          status: "manual_redacted",
          bbox_xyxy: bbox,
        },
      ],
    }));
    setSelectedDetectionId(newId);
    setToolMode("select");
  };

  const handleUpdateBox = (detId: string, bbox: [number, number, number, number]) => {
    mutateFrameRecord(currentFrame, (rec) => ({
      ...rec,
      detections: rec.detections.map((d) =>
        d.id === detId ? { ...d, bbox_xyxy: bbox } : d,
      ),
    }));
  };

  const handleSetFrameReviewStatus = (frameIdx: number, status: FrameReviewStatus) => {
    mutateFrameRecord(frameIdx, (rec) => ({
      ...rec,
      review_status: status,
      reviewed_at: new Date().toISOString(),
    }));
  };

  const handleToggleDetectionReject = (frameIdx: number, detId: string) => {
    mutateFrameRecord(frameIdx, (rec) => ({
      ...rec,
      detections: rec.detections.map((d) => {
        if (d.id !== detId) return d;
        const nextStatus = d.status === "rejected" ? "needs_qa" : "rejected";
        return { ...d, status: nextStatus };
      }),
    }));
  };

  const handleDeleteDetection = (frameIdx: number, detId: string) => {
    mutateFrameRecord(frameIdx, (rec) => ({
      ...rec,
      detections: rec.detections.filter((d) => d.id !== detId),
    }));
    if (selectedDetectionId === detId) setSelectedDetectionId(null);
  };

  const handleAddAction = (
    payload: Omit<ActionInterval, "id" | "start_sec" | "end_sec">,
  ) => {
    const newAction: ActionInterval = {
      ...payload,
      id: `act_${Date.now()}`,
      start_sec: Number((payload.start_frame / Math.max(1, fps)).toFixed(3)),
      end_sec: Number((payload.end_frame / Math.max(1, fps)).toFixed(3)),
    };
    setActions((prev) => [...prev, newAction].sort((a, b) => a.start_frame - b.start_frame));
    setInFrame(null);
    setOutFrame(null);
  };

  return (
    <div
      className={`studio-shell ${dragOver ? "drag-active" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        void handleFilesSelected(e.dataTransfer.files);
      }}
    >
      {/* Top Studio Header */}
      <header className="studio-header">
        <div className="brand-block">
          <ShieldCheck size={16} strokeWidth={1.5} className="text-emerald" />
          <h1>RoboEra QA Studio</h1>
        </div>

        <div className="header-actions">
          <span className="status-pill mono-tabular">
            <HardDrive size={12} /> {statusBanner}
          </span>

          <button
            type="button"
            className="btn-secondary"
            onClick={() => void loadBundledSample("dashcam")}
            title="Load 18.6s street dashcam sample (557 frames, faces & license plates)"
          >
            <Film size={14} />
            <span>Load Sample Dataset</span>
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={() => void loadBundledSample("synth")}
            title="Load 10s synthetic multi-class sample (300 frames, faces, plates & screens)"
          >
            <Film size={14} />
            <span>Synthetic 10s Sample</span>
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={() => fileInputRef.current?.click()}
          >
            <FolderOpen size={14} />
            <span>Open MP4 + JSON</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept="video/*,.json"
            className="sr-only"
            onChange={(e) => void handleFilesSelected(e.target.files)}
          />

          <button
            type="button"
            className="btn-primary"
            disabled={!report}
            onClick={() => setExportOpen(true)}
          >
            <Download size={14} />
            <span>Validate & Export</span>
          </button>
        </div>
      </header>

      {/* Main 3-Column NLE Workspace */}
      <main className="studio-workspace">
        <QaQueuePanel
          frames={report?.frames ?? []}
          currentFrame={currentFrame}
          currentFrameRecord={currentFrameRecord}
          selectedDetectionId={selectedDetectionId}
          onSelectFrame={seekFrame}
          onSelectDetection={setSelectedDetectionId}
          onSetFrameReviewStatus={handleSetFrameReviewStatus}
          onToggleDetectionReject={handleToggleDetectionReject}
          onDeleteDetection={handleDeleteDetection}
          onStartDrawBox={() => setToolMode("draw")}
        />

        <section className="center-stage">
          <VideoCanvas
            videoRef={videoRef}
            videoUrl={videoUrl}
            videoWidth={videoWidth}
            videoHeight={videoHeight}
            currentFrame={currentFrame}
            fps={fps}
            detections={currentFrameRecord?.detections ?? []}
            selectedDetectionId={selectedDetectionId}
            onSelectDetection={setSelectedDetectionId}
            onAddBox={handleAddBox}
            onUpdateBox={handleUpdateBox}
            toolMode={toolMode}
            onToolModeChange={setToolMode}
            drawClass={drawClass}
            onDrawClassChange={setDrawClass}
            onVideoLoadedMetadata={(duration, w, h) => {
              setReport((prev) => {
                if (!prev) return prev;
                const estFrames =
                  prev.video_metadata.total_frames > 1
                    ? prev.video_metadata.total_frames
                    : Math.max(1, Math.round(duration * prev.video_metadata.fps));
                return {
                  ...prev,
                  video_metadata: {
                    ...prev.video_metadata,
                    width: prev.video_metadata.width || w,
                    height: prev.video_metadata.height || h,
                    total_frames: estFrames,
                  },
                };
              });
            }}
            onTimeUpdate={(t) => {
              const f = Math.min(Math.max(0, totalFrames - 1), Math.round(t * fps));
              setCurrentFrame(f);
            }}
            onOpenLocalFiles={() => fileInputRef.current?.click()}
          />

          <TimelineBar
            totalFrames={totalFrames}
            fps={fps}
            currentFrame={currentFrame}
            isPlaying={isPlaying}
            frames={report?.frames ?? []}
            actions={actions}
            inFrame={inFrame}
            outFrame={outFrame}
            onSeekFrame={seekFrame}
            onTogglePlay={togglePlay}
            onPrevFlagged={jumpPrevFlagged}
            onNextFlagged={jumpNextFlagged}
          />
        </section>

        <ActionPanel
          currentFrame={currentFrame}
          fps={fps}
          inFrame={inFrame}
          outFrame={outFrame}
          actions={actions}
          onMarkIn={() => setInFrame(currentFrame)}
          onMarkOut={() => setOutFrame(currentFrame)}
          onAddAction={handleAddAction}
          onDeleteAction={(id) => setActions((prev) => prev.filter((a) => a.id !== id))}
          onSeekFrame={seekFrame}
        />
      </main>

      {dragOver && (
        <div className="drop-overlay">
          <Upload size={32} className="text-sky" />
          <p>Drop redacted MP4 and qa_review.json</p>
        </div>
      )}

      <ExportModal
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        report={report}
        actions={actions}
        onJumpToFrame={seekFrame}
      />
    </div>
  );
}

export default App;
