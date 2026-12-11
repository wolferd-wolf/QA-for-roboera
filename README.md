# QA-for-roboera

End-to-end local privacy screening and egocentric action QA pipeline for robotics training videos:

1. **`roboera-pii-redactor/` (Stage 1)**: CPU-only Python CLI (`YuNet` + `YOLOv10n` + `YOLO11n` license plate ONNX + linear velocity interpolation) outputting `<name>_redacted.mp4` and `qa_review.json`.
2. **`roboera-qa-studio/` (Stage 2)**: Zero-backend Vite + React + TypeScript + HTML5 Canvas studio for inspecting/fixing flagged PII boxes, annotating egocentric hand-object action intervals (`en-IN` / `te-IN`), running automated QA checks, and exporting COCO JSON + Robotics JSONL.

## GitHub Pages Deployment

The GitHub Actions workflow `.github/workflows/deploy-pages.yml` builds `roboera-qa-studio/` and deploys it to GitHub Pages on every push to `main`.
