# Calisthenics Pose Engine

Local biomechanical analysis for handstand video. MediaPipe Pose tracks the athlete frame by frame; a One-Euro Filter stabilizes the landmarks; the engine burns a colour-coded skeleton and plumb line into the export so alignment faults are visible without HUD clutter.

Runs entirely on your machine — web UI on localhost, or a CLI for playback and headless export.

---

## Capabilities

| Area | Detail |
|------|--------|
| Overlay | Per-segment colour from joint angle (green / amber / red), angle arcs, wrist plumb line |
| Tracking | Occlusion-aware left/right selection, body-relative overlay scale |
| Modes | Single-clip analysis; dual-clip comparison stacked to 9:16 |
| Interface | React web app with live preview, cancel, download to `~/Downloads` |
| CLI | Interactive OpenCV playback or file export |

The burned-in overlay is intentionally minimal: no metric panels, scores, or coaching text. Segment colour is the feedback.

---

## Quick start

**Requirements:** Python 3.11+, Node.js 20+, ffmpeg (optional, for audio on exports)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

mkdir -p models
curl -sSL -o models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task

brew install ffmpeg                # optional — macOS
# sudo apt install ffmpeg          # optional — Debian / Ubuntu

./run.sh
```

| Service | URL |
|---------|-----|
| Web app | http://localhost:5173 |
| API | http://127.0.0.1:8000 |

`run.sh` creates the model directory if needed, installs frontend dependencies on first run, and starts both processes. Stop with Ctrl-C.

Manual start:

```bash
uvicorn server.main:app --reload --port 8000   # terminal 1
cd web && npm install && npm run dev           # terminal 2
```

---

## Web app

1. Choose **Single** or **Compare**.
2. Drop a video (or two). Resolution presets: 720p for speed, 1080p for quality.
3. **Analyze** — live frames stream while the job runs; **Stop** cancels mid-run.
4. Preview the result, then **Download video** — file is written to your system Downloads folder (`~/Downloads` on macOS).

Supported inputs: `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v`, `.webm`.

---

## CLI

```bash
# Playback window
python handstand_analyzer.py path/to/clip.MOV

# Export with overlay
python handstand_analyzer.py path/to/clip.MOV -o out.mp4

# Side-by-side comparison (9:16)
python handstand_analyzer.py before.MOV after.MOV -o compare.mp4

# Output height (default 1080; comparison defaults to 1920)
python handstand_analyzer.py clip.MOV -o out.mp4 --height 720
```

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `F` | Fullscreen |
| `SPACE` | Pause / resume |
| `.` / `,` | Seek forward / back |

---

## Overlay reference

| Segment | Driven by |
|---------|-----------|
| Wrist → Elbow → Shoulder | Elbow angle |
| Shoulder → Hip | Worse of shoulder angle and body lean |
| Hip → Knee → Ankle | Worse of knee and hip angle |

| Colour | Threshold |
|--------|-----------|
| Green | ≥ 170° |
| Amber | 155–170° |
| Red | < 155° |

A piked hip turns the leg segments amber/red even when the knee is straight. The cyan vertical is the wrist plumb line — deviation of hip and ankle from that line indicates over- or underbalance.

---

## Repository layout

```
calisthenics-pose-engine/
├── handstand_analyzer.py   # Pose engine, rendering, CLI
├── text_overlay.py         # Optional Pillow typography helpers
├── server/
│   ├── main.py             # FastAPI application
│   └── jobs.py             # Background jobs, cancel, scratch storage
├── web/                    # React + Vite + Tailwind UI
├── models/                 # PoseLandmarker .task (gitignored)
├── uploads/                # Transient uploads / results (gitignored)
├── requirements.txt
└── run.sh
```

---

## HTTP API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Liveness; reports ffmpeg availability |
| `POST` | `/api/analyze` | Start a job (`files`, `mode`, `target_height`) |
| `GET` | `/api/jobs` | List jobs |
| `GET` | `/api/jobs/{id}` | Status, progress, ETA |
| `POST` | `/api/jobs/{id}/cancel` | Request cancellation |
| `GET` | `/api/jobs/{id}/frame` | Latest preview JPEG |
| `GET` | `/api/jobs/{id}/download` | Stream result; `?save=1` also copies to Downloads |

`mode`: `single` \| `compare`  
`target_height`: single `{0, 720, 1080, 1920}` (`0` = source resolution); compare `{1280, 1920, 2560}` (full stacked canvas height).

In compare mode, audio is taken from the first clip; mux duration follows the rendered video so the longer clip is not truncated.

---

## Performance notes

On Apple Silicon, expect roughly 15–20 analyzed frames per second at 1080p and ~55 at 480p. A one-minute 30 fps clip is on the order of two minutes at 1080p. Frames are downscaled before inference, so exporting at 1080p instead of 4K is close to a 4× reduction in work.

---

## Stack

| Layer | Packages |
|-------|----------|
| Vision | MediaPipe Pose Landmarker (Tasks API), OpenCV, NumPy |
| API | FastAPI, Uvicorn, python-multipart |
| UI | React, Vite, Tailwind CSS, Framer Motion |

NumPy is pinned below 2.0 for MediaPipe compatibility. MediaPipe 0.10.30+ requires the Tasks API and the `.task` model file under `models/`.
