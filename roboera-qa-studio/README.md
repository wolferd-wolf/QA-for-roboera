# RoboEra Stage 2 — Local QA & Egocentric Action Studio

Zero-backend, static browser application (`Vite + React + TypeScript + HTML5 Canvas`) for reviewing Stage 1 PII redactions, drawing/adjusting bounding boxes, annotating egocentric hand-object action intervals, running automated QA checks, and exporting training-ready datasets.

## Quick Start

```bash
npm install
npm run dev
```

Or build a static offline bundle (`dist/`):

```bash
npm run build
npm run preview
```

## Bundled Real-World Sample Datasets (`public/sample/`)

- **Load Sample Dataset** (`sample_redacted.mp4` + `qa_review.json`): Real Indian street scenes processed by Stage 1 (`indian_plates.mp4`), including `auto_redacted` HSRP/police plates, driver face redaction, and the unredacted 2-row commercial plate (`WB04 B-1189`) ready for manual bounding-box drawing.

## Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `Space` | Play / Pause video |
| `ArrowLeft` / `ArrowRight` | Step `-1` / `+1` frame (`1 / video_metadata.fps`) |
| `N` / `P` | Jump to Next / Previous `needs_qa` flagged frame |
| `I` / `O` | Mark Action Start (In-point) / End (Out-point) |
| `Shift + Drag` (or **Draw Box** mode) | Draw a new redaction bounding box on the canvas |
