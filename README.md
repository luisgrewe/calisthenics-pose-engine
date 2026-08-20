# Calisthenics Pose Engine

Local handstand analysis. You upload a clip; the app runs MediaPipe Pose on every frame, measures joint angles, and burns a colour-coded skeleton into a new video you can download. Everything stays on your machine.

---

## How it works

```
video file
   → decode frame (respect rotation metadata)
   → MediaPipe Pose Landmarker (33 landmarks)
   → pick left or right side (higher visibility wins)
   → One-Euro Filter (smooth jitter without much lag)
   → joint angles + lean vs vertical + distance from wrist plumb line
   → colour the skeleton + draw arcs / plumb line
   → write frame → ffmpeg re-encode + mux audio → MP4
```

There is **no separate “handstand ML model”**. The pose model is generic. Handstand-specific logic is the angle math and the overlay rules on top of those landmarks.

| Step | What actually happens |
|------|------------------------|
| Tracking | Full-body landmarks each frame; if one arm/leg is occluded, the clearer side is used |
| Smoothing | One-Euro Filter per joint axis so the skeleton does not flicker |
| Angles | Elbow, shoulder, hip, knee from 2D pixel positions (camera-plane angles, not true 3D) |
| Colour | Green / amber / red from how close each segment is to “straight” (~180°) |
| Plumb line | Vertical through the wrist — balance cue vs hip/ankle drift |
| Hold badge | Shown only while an inverted, decently aligned position is sustained (frame-counted, not wall-clock) |
| Export | Native resolution by default; OpenCV writes a temp file, then ffmpeg (if installed) re-encodes with libx264 and keeps audio |

### What you see in the UI

1. Drop one or more videos (each angle stays its **own** file — nothing is stacked or compared).
2. While jobs run you only see **progress** (%, frames, ETA). There is no live video preview — that looked broken and was removed on purpose.
3. When a job finishes, play the export in the browser, tick the clips you want, download to `~/Downloads`.
4. Stitch multi-angle clips in your editor if you want a reel.

Jobs are queued and processed **one at a time** on the API.

### Limits (important)

- **2D angles** — a camera that is not roughly side-on foreshortens joints; colours can look “too good” or “too bad”.
- **Not a coach** — no spoken cues, no score HUD in the export; colour is the feedback.
- **Handstand only** on `main` — other exercises belong on feature branches.
- **ffmpeg optional** — without it, exports still work but may be choppier and silent.

---

## Quick start

**Requirements:** Python 3.11+, Node.js 20+, ffmpeg (optional, for smooth audio exports)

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

`run.sh` downloads the pose model if needed, installs frontend deps on first run, and starts API + Vite. Stop with Ctrl-C (may take a moment if a job is mid-export).

Manual start:

```bash
uvicorn server.main:app --reload --port 8000   # terminal 1
cd web && npm install && npm run dev           # terminal 2
```

---

## Overlay reference

| Segment | Driven by |
|---------|-----------|
| Wrist → Elbow → Shoulder | Elbow angle (target ~180°) |
| Shoulder → Hip | Worse of shoulder angle and body lean |
| Hip → Knee → Ankle | Worse of knee and hip angle |

| Colour | Meaning |
|--------|---------|
| Green | ≥ 170° (looks locked) |
| Amber | 155–170° |
| Red | < 155° (clear bend) |

A piked hip turns the leg segments amber/red even when the knee itself is straight. The cyan line is the wrist plumb line.

---

## CLI

```bash
# Interactive playback
python handstand_analyzer.py path/to/clip.MOV

# Headless export
python handstand_analyzer.py path/to/clip.MOV -o out.mp4

# Optional height (0 = native, default)
python handstand_analyzer.py clip.MOV -o out.mp4 --height 1080
```

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `F` | Fullscreen |
| `SPACE` | Pause / resume |
| `.` / `,` | Seek forward / back |

---

## Repository layout

```
calisthenics-pose-engine/
├── handstand_analyzer.py   # Pose → biomechanics → overlay → export / CLI
├── text_overlay.py         # Pill badges (hold timer typography)
├── server/
│   ├── main.py             # FastAPI: upload, jobs, download
│   └── jobs.py             # FIFO worker queue, cancel, scratch files
├── web/                    # React + Vite UI
├── models/                 # pose_landmarker_full.task (gitignored)
├── uploads/                # Transient uploads / results (gitignored)
├── requirements.txt
└── run.sh
```

---

## HTTP API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Liveness; reports ffmpeg |
| `POST` | `/api/analyze` | `multipart` field `files` — one job per file |
| `GET` | `/api/jobs` | List jobs |
| `GET` | `/api/jobs/{id}` | Status, progress, ETA |
| `POST` | `/api/jobs/{id}/cancel` | Request cancel |
| `GET` | `/api/jobs/{id}/download` | Stream result; `?save=1` also copies to Downloads |

---

## Performance

On Apple Silicon, rough ballpark: ~15–20 analysed frames/s at 1080p, much faster at lower heights. A one-minute 30 fps clip is often on the order of a couple of minutes wall-clock at full HD. Native 4K is slower because every pixel goes through inference and drawing.

---

## Stack

| Layer | Packages |
|-------|----------|
| Vision | MediaPipe Pose Landmarker (Tasks API), OpenCV, NumPy |
| API | FastAPI, Uvicorn, python-multipart |
| UI | React, Vite, Tailwind CSS, Framer Motion |

NumPy is pinned below 2.0 for MediaPipe compatibility. MediaPipe 0.10.30+ needs the `.task` model under `models/`.
