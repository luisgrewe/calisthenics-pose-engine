# Calisthenics Pose Engine

Local biomechanical analysis for handstand and muscle-up video. MediaPipe Pose tracks the athlete frame by frame; a One-Euro Filter stabilizes the landmarks; the engine burns a colour-coded skeleton into the export so faults are visible without HUD clutter.

Runs entirely on your machine — web UI on localhost, or a CLI for playback and headless export.

---

## Capabilities

| Area | Detail |
|------|--------|
| Exercises | Handstand (line / lockout) and muscle-up (hang → lockout phases) |
| Overlay | Per-segment colour from joint angle (green / amber / red), angle arcs; handstand plumb line; muscle-up phase badge |
| Tracking | Occlusion-aware left/right selection, body-relative overlay scale |
| Batch | Upload one or more clips — each analysed independently, pick which to download |
| Interface | React web app with progress UI, cancel, download to `~/Downloads` |
| CLI | Interactive OpenCV playback or file export |

The burned-in overlay is intentionally minimal: no metric panels, scores, or coaching text. Segment colour (and muscle-up phase) is the feedback.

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

1. Choose **Handstand** or **Muscle-up**.
2. Drop one or more videos (each camera angle stays its own file).
3. **Analyze** — progress only while jobs run; **Stop** cancels the queue.
4. Preview any finished clip, select which to keep, then **Download** — files go to your system Downloads folder (`~/Downloads` on macOS). Stitch them in your editor if you want a multi-angle reel.

Supported inputs: `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v`, `.webm`.

---

## CLI

```bash
# Playback window
python handstand_analyzer.py path/to/clip.MOV

# Export with overlay
python handstand_analyzer.py path/to/clip.MOV -o out.mp4

# Muscle-up
python handstand_analyzer.py path/to/clip.MOV --exercise muscleup -o out.mp4

# Output height (default 0 = native)
python handstand_analyzer.py clip.MOV -o out.mp4 --height 1080
```

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `F` | Fullscreen |
| `SPACE` | Pause / resume |
| `.` / `,` | Seek forward / back |

---

## Overlay reference

### Handstand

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

### Muscle-up

Phases are inferred from elbow bend and hip height relative to the wrists (torso-normalised so side / front / 3/4 views stay comparable): **hang → pull → transition → dip → lockout**. Arm colour grades closeness to the phase’s target elbow angle (straight at hang/lockout, bent during pull/dip).

---

## Repository layout

```
calisthenics-pose-engine/
├── handstand_analyzer.py   # Handstand engine, rendering, CLI
├── muscle_up_analyzer.py   # Muscle-up phases + overlay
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
| `POST` | `/api/analyze` | Start jobs (`files`, `exercise`) — one job per file |
| `GET` | `/api/jobs` | List jobs |
| `GET` | `/api/jobs/{id}` | Status, progress, ETA |
| `POST` | `/api/jobs/{id}/cancel` | Request cancellation |
| `GET` | `/api/jobs/{id}/download` | Stream result; `?save=1` also copies to Downloads |

`exercise`: `handstand` \| `muscleup`. Exports keep the source resolution. Multiple uploads are queued and processed one at a time.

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
