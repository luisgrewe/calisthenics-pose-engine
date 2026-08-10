# Calisthenics Pose Engine

Biomechanical analysis of handstand videos using MediaPipe Pose. Tracks joints
frame-by-frame, smooths them with a One-Euro Filter, and draws a colour-coded
skeleton onto the video: each segment turns green, amber or red based on the
joint angles, so you see the errors instead of reading numbers.

Use it two ways:

- **Web app** — drag in a video, watch the analysis render live, download the result
- **CLI** — play back in a window, or export straight to a file

---

## Features

- **Colour-coded skeleton** — every segment is tinted by its joint angle, so mistakes are visible at a glance
- **Angle arcs** — an arc at each joint showing the interior angle being measured
- **Plumb line** — a vertical reference from the wrist to check balance and stacking
- **Body-relative sizing** — the overlay scales with the athlete, so it looks right in 4K and in a small comparison panel alike
- **One-Euro Filter** — adaptive low-latency smoothing that removes tracking jitter without adding lag
- **Occlusion-aware side selection** — binds to the more visible side of the body each frame
- **Comparison mode** — two clips stacked into one 9:16 portrait video, sized for Reels and TikTok
- **Live preview** — see frames render while the job is still processing

The overlay is deliberately free of text, panels and score readouts — the
segment colours carry the feedback.

---

## Project Structure

```
calisthenics-pose-engine/
├── handstand_analyzer.py   # analysis engine, rendering, CLI
├── server/
│   ├── main.py             # FastAPI routes
│   └── jobs.py             # background worker + job store
├── web/                    # React + Vite + Tailwind frontend
├── models/                 # pose model bundle (downloaded, gitignored)
├── uploads/                # transient uploads (gitignored)
├── uploads/                # transient uploads + scratch results (gitignored)
├── requirements.txt
└── run.sh                  # starts API + web UI together
```

---

## Setup

### 1. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate       # macOS / Linux
# .venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Pose model (one-time, ~9 MB)

MediaPipe 0.10.30+ uses the Tasks API, which needs a model bundle:

```bash
mkdir -p models
curl -sSL -o models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

### 3. ffmpeg

Keeps the original audio on exports. Without it everything still works, exports
are just silent — the web app shows a note when it is missing.

```bash
brew install ffmpeg        # macOS
# sudo apt install ffmpeg  # Debian / Ubuntu
```

In comparison mode the audio is taken from the first clip, and the export is
capped at the rendered video length so the longer clip is never truncated.

---

## Running the web app

```bash
./run.sh
```

This downloads the model if missing, installs frontend dependencies on first
run, and starts both servers:

- App → <http://localhost:5173>
- API → <http://127.0.0.1:8000>

To run the pieces separately:

```bash
uvicorn server.main:app --reload --port 8000    # terminal 1
cd web && npm install && npm run dev            # terminal 2
```

---

## Running the CLI

```bash
# Interactive playback
python handstand_analyzer.py handstand_videos/handstand.MOV

# Export a single video with the overlay burned in
python handstand_analyzer.py handstand_videos/handstand.MOV -o out.mp4

# Compare two clips, stacked into one 9:16 portrait video
python handstand_analyzer.py before.MOV after.MOV -o compare.mp4

# Pick an output height (default 1080, comparison defaults to 1920)
python handstand_analyzer.py clip.MOV -o out.mp4 --height 720
```

### Playback controls

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `F` | Toggle fullscreen |
| `SPACE` | Pause / resume |
| `.` / `,` | Seek forward / backward |

---

## Reading the overlay

| Segment | Coloured by |
|---------|-------------|
| **Wrist → Elbow → Shoulder** | Elbow angle |
| **Shoulder → Hip** | Shoulder angle and body lean, whichever is worse |
| **Hip → Knee → Ankle** | Knee and hip angle, whichever is worse |

| Colour | Meaning |
|--------|---------|
| Green | 170° or straighter |
| Amber | 155–170°, starting to buckle |
| Red | Below 155° |

Leg segments take the worse of knee and hip angle, so a pike shows up even with
straight knees. The vertical line runs through the wrist: the further your hips
and ankles sit from it, the more you are over- or underbalancing.

---

## API

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET` | `/api/health` | Service status and whether ffmpeg is available |
| `POST` | `/api/analyze` | Upload video(s), start a job. Fields: `files`, `mode`, `target_height` |
| `GET` | `/api/jobs` | List all jobs |
| `GET` | `/api/jobs/{id}` | Job status, progress and ETA |
| `GET` | `/api/jobs/{id}/frame` | Latest rendered frame as JPEG (live preview) |
| `GET` | `/api/jobs/{id}/download` | Finished MP4 |

`mode` is `single` or `compare`. Valid `target_height` values are
`0, 720, 1080, 1920` for single mode (0 keeps the source resolution) and
`1280, 1920, 2560` for compare mode, where the value is the height of the whole
stacked canvas.

---

## Performance

Processing runs at roughly 55 fps at 480p and 15–20 fps at 1080p on Apple
Silicon, so a one-minute 30 fps clip takes about two minutes at 1080p. Frames
are downscaled before inference, so exporting at 1080p instead of 4K is close to
a 4x speedup.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `opencv-python` | Video I/O and rendering |
| `mediapipe` | Pose landmark detection (Tasks API) |
| `numpy` | Vector math |
| `fastapi` / `uvicorn` | Web API |
| `python-multipart` | File upload parsing |

> **Note:** NumPy is pinned below 2.0 due to a known incompatibility with MediaPipe.
>
> **Note:** MediaPipe 0.10.30+ removed the legacy `mp.solutions.pose` API, so the
> engine uses the `PoseLandmarker` Tasks API and needs the `.task` model file.
