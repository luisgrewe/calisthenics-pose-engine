# Calisthenics Pose Engine

Real-time biomechanical analysis of handstand videos using MediaPipe Pose. Tracks joint positions frame-by-frame, smooths them with a One-Euro Filter, and renders a live HUD with angle metrics and semantic coaching cues.

---

## Features

- **One-Euro Filter** — adaptive low-latency smoothing eliminates tracking jitter without adding lag
- **Occlusion-aware side selection** — automatically binds to the more visible side of the body each frame
- **Biomechanics engine** — computes shoulder angle, hip angle, and ankle deviation from the plumb line
- **Live HUD overlay** — color-coded metrics (green = good, red = needs work) rendered directly on the video
- **Semantic coaching cues** — real-time text feedback such as "Open your shoulders more!" or "Perfect alignment!"

---

## Project Structure

```
calisthenics-pose-engine/
├── handstand_analyzer.py   # main analysis script
├── requirements.txt        # pinned dependencies
└── README.md
```

---

## Setup

### 1. Clone / enter the project

```bash
cd /path/to/calisthenics-pose-engine
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate       # macOS / Linux
# .venv\Scripts\activate        # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the pose model (one-time)

Modern MediaPipe (0.10.30+) uses the Tasks API, which needs a model bundle:

```bash
mkdir -p models
curl -sSL -o models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

---

## Usage

1. Place your handstand video file in the project folder.
2. Open `handstand_analyzer.py` and set the path on the last few lines:

```python
video_path = "handstand.mp4"   # change to your filename
```

3. Run the script:

```bash
python handstand_analyzer.py
```

4. A window will open showing the video with the live overlay. Press **Q** to quit.

---

## Controls

| Key | Action |
|-----|--------|
| `Q` | Quit the playback window |

---

## HUD Reference

| Metric | Description |
|--------|-------------|
| **Side** | Which side of the body is actively tracked (Left / Right) |
| **Shoulder** | Interior angle at the shoulder joint (Wrist → Shoulder → Hip) |
| **Hip** | Interior angle at the hip joint (Shoulder → Hip → Ankle) |
| **Ankle** | Horizontal pixel deviation of the ankle from the wrist plumb line |

Angles above **170°** are shown in green (straight). Below 170° they turn red (buckling).

### Coaching cues

| Condition | Message |
|-----------|---------|
| Shoulder angle < 165° | "Open your shoulders more!" |
| Ankle deviation > +30 px | "Overbalancing! Push through your fingers." |
| Ankle deviation < −30 px | "Underbalancing! Shift weight to your palms." |
| All metrics in range | "Perfect alignment!" |

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `opencv-python` | 4.11.x | Video I/O and rendering |
| `mediapipe` | 0.10.30+ | Pose landmark detection (Tasks API) |
| `numpy` | 1.26.x | Vector math |

> **Note:** NumPy 2.x is intentionally pinned below 2.0 due to a known incompatibility with MediaPipe.
>
> **Note:** MediaPipe 0.10.30+ removed the legacy `mp.solutions.pose` API, so the script uses the newer `PoseLandmarker` Tasks API and requires the `.task` model file from step 4.
