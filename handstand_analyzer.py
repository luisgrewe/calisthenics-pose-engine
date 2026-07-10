"""
Handstand Pose Analyzer v2
==========================
Production-grade biomechanical analysis of handstand video using MediaPipe Pose.

Usage:
    1. Set `video_path` in the __main__ block to your video file.
    2. Run: python handstand_analyzer.py
    3. Press 'q' to quit the playback window at any time.

Dependencies:
    pip install opencv-python mediapipe numpy

Model:
    Requires the MediaPipe Pose Landmarker task bundle. Download once with:
        mkdir -p models
        curl -sSL -o models/pose_landmarker_full.task \\
          https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
"""

import math
import os
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


# ---------------------------------------------------------------------------
# One-Euro Filter — low-latency adaptive signal smoothing
# ---------------------------------------------------------------------------

class OneEuroFilter:
    """
    Implements the One-Euro Filter for real-time signal smoothing.

    Dynamically adjusts the smoothing factor (alpha) based on the derivative
    of the signal, giving fast response to large movements while heavily
    smoothing micro-jitter during near-static poses.

    Reference: Casiez, G., Roussel, N., & Vogel, D. (2012).
    """

    def __init__(
        self,
        freq: float = 30.0,
        min_cutoff: float = 1.0,
        beta: float = 0.005,
        d_cutoff: float = 1.0,
    ) -> None:
        self._freq = freq
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: float) -> float:
        if self._x_prev is None:
            self._x_prev = x
            return x

        dx = (x - self._x_prev) * self._freq
        alpha_d = self._alpha(self._d_cutoff, self._freq)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        cutoff = self._min_cutoff + self._beta * abs(dx_hat)
        alpha = self._alpha(cutoff, self._freq)
        x_hat = alpha * x + (1.0 - alpha) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


# ---------------------------------------------------------------------------
# Pose Smoother — per-landmark, per-axis filter management
# ---------------------------------------------------------------------------

class PoseSmoother:
    """Manages independent One-Euro Filter instances for every tracked landmark axis."""

    TARGET_LANDMARK_NAMES = ["WRIST", "ELBOW", "SHOULDER", "HIP", "KNEE", "ANKLE", "EAR"]

    def __init__(self, freq: float = 30.0) -> None:
        self._filters: Dict[str, Dict[str, OneEuroFilter]] = defaultdict(dict)
        for name in self.TARGET_LANDMARK_NAMES:
            for side in ("LEFT", "RIGHT"):
                key = f"{side}_{name}"
                self._filters[key]["x"] = OneEuroFilter(freq=freq)
                self._filters[key]["y"] = OneEuroFilter(freq=freq)

    def smooth(self, key: str, x: float, y: float) -> Tuple[float, float]:
        return self._filters[key]["x"](x), self._filters[key]["y"](y)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class JointCoords:
    """Pixel-space coordinates of the seven tracked joints for one side."""
    wrist: Tuple[float, float] = (0.0, 0.0)
    elbow: Tuple[float, float] = (0.0, 0.0)
    shoulder: Tuple[float, float] = (0.0, 0.0)
    hip: Tuple[float, float] = (0.0, 0.0)
    knee: Tuple[float, float] = (0.0, 0.0)
    ankle: Tuple[float, float] = (0.0, 0.0)
    ear: Tuple[float, float] = (0.0, 0.0)


@dataclass
class BiomechanicsResult:
    """All computed biomechanical metrics for a single frame."""
    active_side: str = "NONE"
    # Joint angles
    shoulder_angle: float = 0.0      # Wrist → Shoulder → Hip
    hip_angle: float = 0.0           # Shoulder → Hip → Ankle
    elbow_angle: float = 0.0         # Wrist → Elbow → Shoulder  (target 180°)
    knee_angle: float = 0.0          # Hip → Knee → Ankle        (target 180°)
    # Body line metrics
    body_lean: float = 0.0           # degrees shoulder-ankle vector deviates from vertical
    shoulder_elevation: float = 0.0  # normalised ear-shoulder Y gap (shrug detection)
    ankle_deviation: float = 0.0     # horizontal px from wrist plumb line
    # Session intelligence
    steadiness: float = 100.0        # 0–100, derived from wrist X velocity
    alignment_score: float = 0.0     # 0–100 overall quality
    joints: JointCoords = field(default_factory=JointCoords)
    valid: bool = False


# ---------------------------------------------------------------------------
# Stability Tracker
# ---------------------------------------------------------------------------

class StabilityTracker:
    """
    Tracks session-level intelligence across frames:
      - Steadiness score (rolling wrist-velocity window)
      - Hold timer (state machine: IDLE → HOLDING → LOST)
      - Best frame detection (stores frame with highest alignment_score)
    """

    HOLD_ENTRY_SCORE = 60.0
    HOLD_EXIT_SCORE = 40.0
    HOLD_CONFIRM_FRAMES = 15   # ~0.5 s at 30 fps before registering a hold
    VELOCITY_WINDOW = 15       # frames for wrist-velocity rolling average
    NEW_BEST_FLASH_FRAMES = 60  # ~2 s at 30 fps

    # State constants
    IDLE = "IDLE"
    HOLDING = "HOLDING"
    LOST = "LOST"

    def __init__(self, fps: float = 30.0) -> None:
        self._fps = fps
        self._wrist_x_history: deque = deque(maxlen=self.VELOCITY_WINDOW + 1)
        self._state: str = self.IDLE
        self._candidate_frames: int = 0
        self._hold_start_time: Optional[float] = None
        self._best_score: float = 0.0
        self._best_frame: Optional[np.ndarray] = None
        self._new_best_flash_remaining: int = 0

    # ------------------------------------------------------------------

    def update(
        self, bio: BiomechanicsResult, frame: np.ndarray
    ) -> Tuple[float, float, bool]:
        """
        Process one frame.

        Returns:
            steadiness (0–100), hold_seconds (0 if not holding), is_flashing_new_best
        """
        steadiness = self._compute_steadiness(bio)
        hold_seconds = self._update_hold_timer(bio)
        is_new_best = self._update_best_frame(bio, frame)
        if is_new_best:
            self._new_best_flash_remaining = self.NEW_BEST_FLASH_FRAMES
        elif self._new_best_flash_remaining > 0:
            self._new_best_flash_remaining -= 1
        return steadiness, hold_seconds, self._new_best_flash_remaining > 0

    def best_score(self) -> float:
        return self._best_score

    def best_frame(self) -> Optional[np.ndarray]:
        return self._best_frame

    # ------------------------------------------------------------------

    def _compute_steadiness(self, bio: BiomechanicsResult) -> float:
        if not bio.valid:
            return 0.0
        self._wrist_x_history.append(bio.joints.wrist[0])
        if len(self._wrist_x_history) < 2:
            return 100.0
        velocities = [
            abs(self._wrist_x_history[i] - self._wrist_x_history[i - 1])
            for i in range(1, len(self._wrist_x_history))
        ]
        mean_vel = sum(velocities) / len(velocities)
        # 0 px/frame → 100%, 10+ px/frame → 0%
        return float(max(0.0, 100.0 - mean_vel * 10.0))

    def _update_hold_timer(self, bio: BiomechanicsResult) -> float:
        score = bio.alignment_score if bio.valid else 0.0
        now = time.monotonic()

        if self._state == self.IDLE:
            if score >= self.HOLD_ENTRY_SCORE:
                self._candidate_frames += 1
                if self._candidate_frames >= self.HOLD_CONFIRM_FRAMES:
                    self._state = self.HOLDING
                    self._hold_start_time = now
                    self._candidate_frames = 0
            else:
                self._candidate_frames = 0

        elif self._state == self.HOLDING:
            if score < self.HOLD_EXIT_SCORE:
                self._state = self.LOST

        elif self._state == self.LOST:
            self._state = self.IDLE
            self._candidate_frames = 0

        if self._state == self.HOLDING and self._hold_start_time is not None:
            return now - self._hold_start_time
        return 0.0

    def _update_best_frame(
        self, bio: BiomechanicsResult, frame: np.ndarray
    ) -> bool:
        if bio.valid and bio.alignment_score > self._best_score:
            self._best_score = bio.alignment_score
            self._best_frame = frame.copy()
            return True
        return False


# ---------------------------------------------------------------------------
# Core Analyzer
# ---------------------------------------------------------------------------

class HandstandAnalyzer:
    """
    Full pipeline: video I/O → pose estimation → smoothing →
    biomechanics → stability tracking → overlay rendering.
    """

    # BlazePose 33-point topology indices (stable across Tasks API versions)
    LEFT_LANDMARKS = {
        "WRIST": 15, "ELBOW": 13, "SHOULDER": 11,
        "HIP": 23,   "KNEE": 25,  "ANKLE": 27, "EAR": 7,
    }
    RIGHT_LANDMARKS = {
        "WRIST": 16, "ELBOW": 14, "SHOULDER": 12,
        "HIP": 24,   "KNEE": 26,  "ANKLE": 28, "EAR": 8,
    }

    DEFAULT_MODEL_PATH = "models/pose_landmarker_full.task"

    # Thresholds
    STRAIGHT_THRESHOLD = 170.0
    YELLOW_THRESHOLD = 155.0
    SHOULDER_CUE_THRESHOLD = 165.0
    ELBOW_CUE_THRESHOLD = 160.0
    KNEE_CUE_THRESHOLD = 160.0
    LEAN_CUE_THRESHOLD = 10.0
    SHRUG_THRESHOLD = 0.08          # normalised ear-shoulder gap
    BALANCE_THRESHOLD = 30.0        # px

    # Visual constants
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    HUD_W = 340                     # left panel width in px
    BOTTOM_H = 60                   # bottom strip height in px
    JOINT_RADIUS = 9
    ARC_RADIUS = 28
    LINE_THICKNESS = 3

    # Colours (BGR)
    C_GOOD = (50, 220, 50)
    C_WARN = (0, 190, 240)
    C_BAD = (50, 50, 220)
    C_PLUMB = (255, 220, 0)
    C_JOINT = (255, 255, 255)
    C_TEXT = (230, 230, 230)
    C_DIM = (130, 130, 130)
    C_PANEL = (18, 18, 18)
    C_NEW_BEST = (0, 210, 255)

    def __init__(
        self,
        video_path: str,
        model_path: str = DEFAULT_MODEL_PATH,
    ) -> None:
        self._video_path = video_path
        self._model_path = model_path
        self._cap: Optional[cv2.VideoCapture] = None
        self._fps: float = 30.0
        self._width: int = 0
        self._height: int = 0
        self._rotate_code: Optional[int] = None
        self._smoother: Optional[PoseSmoother] = None
        self._tracker: Optional[StabilityTracker] = None
        self._landmarker: Optional[vision.PoseLandmarker] = None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        self._open_video()
        self._smoother = PoseSmoother(freq=self._fps)
        self._tracker = StabilityTracker(fps=self._fps)

        landmarker = self._build_landmarker()
        try:
            self._landmarker = landmarker
            self._process_loop()
        finally:
            landmarker.close()
            self._cap.release()
            cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _open_video(self) -> None:
        cap = cv2.VideoCapture(self._video_path)
        if not cap.isOpened():
            raise FileNotFoundError(
                f"Cannot open video file: '{self._video_path}'\n"
                "Ensure the file exists and the path is correct."
            )
        self._cap = cap
        self._fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._rotate_code = self._resolve_rotation(cap)

    @staticmethod
    def _resolve_rotation(cap: cv2.VideoCapture) -> Optional[int]:
        try:
            meta = int(cap.get(cv2.CAP_PROP_ORIENTATION_META))
        except (AttributeError, ValueError):
            return None
        return {
            90: cv2.ROTATE_90_CLOCKWISE,
            180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE,
        }.get(meta % 360)

    def _build_landmarker(self) -> vision.PoseLandmarker:
        if not os.path.isfile(self._model_path):
            raise FileNotFoundError(
                f"Pose model not found: '{self._model_path}'\n"
                "Download it once with:\n"
                "  mkdir -p models && curl -sSL -o "
                "models/pose_landmarker_full.task \\\n"
                "    https://storage.googleapis.com/mediapipe-models/"
                "pose_landmarker/pose_landmarker_full/float16/latest/"
                "pose_landmarker_full.task"
            )
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=self._model_path
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        return vision.PoseLandmarker.create_from_options(options)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    _WIN_NAME = "Handstand Analyzer  [Q quit | F fullscreen]"

    def _process_loop(self) -> None:
        cv2.namedWindow(self._WIN_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self._WIN_NAME, 540, 960)   # sensible default size

        fullscreen = False
        frame_idx = 0

        while True:
            ret, frame = self._cap.read()
            if not ret:
                break

            if self._rotate_code is not None:
                frame = cv2.rotate(frame, self._rotate_code)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(frame_idx * 1000.0 / self._fps)
            results = self._landmarker.detect_for_video(mp_image, timestamp_ms)
            frame_idx += 1

            if results.pose_landmarks:
                bio = self._compute_biomechanics(
                    results.pose_landmarks[0], frame.shape
                )
            else:
                bio = BiomechanicsResult(valid=False)

            steadiness, hold_secs, is_new_best = self._tracker.update(bio, frame)
            bio.steadiness = steadiness

            output = self._render_overlay(frame, bio, hold_secs, is_new_best)
            cv2.imshow(self._WIN_NAME, output)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                prop = (
                    cv2.WINDOW_FULLSCREEN if fullscreen
                    else cv2.WINDOW_NORMAL
                )
                cv2.setWindowProperty(
                    self._WIN_NAME, cv2.WND_PROP_FULLSCREEN, prop
                )

    # ------------------------------------------------------------------
    # Biomechanics engine
    # ------------------------------------------------------------------

    def _compute_biomechanics(
        self,
        landmarks,
        shape: Tuple[int, int, int],
    ) -> BiomechanicsResult:
        h, w = shape[:2]

        left_vis = self._cumulative_visibility(landmarks, "LEFT")
        right_vis = self._cumulative_visibility(landmarks, "RIGHT")
        active_side = "LEFT" if left_vis >= right_vis else "RIGHT"
        lm_map = (
            self.LEFT_LANDMARKS if active_side == "LEFT"
            else self.RIGHT_LANDMARKS
        )

        joints_raw = self._extract_joints(landmarks, lm_map, w, h)
        if joints_raw is None:
            return BiomechanicsResult(valid=False)

        joints = self._apply_smoothing(joints_raw, active_side)

        shoulder_angle = self._angle_at_vertex(
            joints.wrist, joints.shoulder, joints.hip
        )
        hip_angle = self._angle_at_vertex(
            joints.shoulder, joints.hip, joints.ankle
        )
        elbow_angle = self._angle_at_vertex(
            joints.wrist, joints.elbow, joints.shoulder
        )
        knee_angle = self._angle_at_vertex(
            joints.hip, joints.knee, joints.ankle
        )

        # Body lean: angle of shoulder-to-ankle vector from vertical (upward = 0°)
        dx = joints.ankle[0] - joints.shoulder[0]
        dy = joints.ankle[1] - joints.shoulder[1]
        body_lean = float(
            math.degrees(math.atan2(abs(dx), abs(dy))) if dy != 0 else 0.0
        )

        # Shoulder elevation: normalised ear-shoulder Y gap relative to frame height
        ear_shoulder_dy = abs(joints.ear[1] - joints.shoulder[1]) / h
        shoulder_elevation = float(ear_shoulder_dy)

        ankle_deviation = joints.ankle[0] - joints.wrist[0]

        alignment_score = self._compute_alignment_score(
            elbow_angle, shoulder_angle, knee_angle,
            ankle_deviation, body_lean
        )

        return BiomechanicsResult(
            active_side=active_side,
            shoulder_angle=shoulder_angle,
            hip_angle=hip_angle,
            elbow_angle=elbow_angle,
            knee_angle=knee_angle,
            body_lean=body_lean,
            shoulder_elevation=shoulder_elevation,
            ankle_deviation=ankle_deviation,
            alignment_score=alignment_score,
            joints=joints,
            valid=True,
        )

    @staticmethod
    def _compute_alignment_score(
        elbow: float, shoulder: float, knee: float,
        ankle_dev: float, lean: float,
    ) -> float:
        score = 100.0
        score -= max(0.0, 180.0 - elbow)    * 0.30
        score -= max(0.0, 180.0 - shoulder) * 0.25
        score -= max(0.0, 180.0 - knee)     * 0.20
        score -= (abs(ankle_dev) / 30.0)    * 15.0
        score -= abs(lean)                  * 0.50
        return float(max(0.0, min(100.0, score)))

    def _cumulative_visibility(self, landmarks, side: str) -> float:
        lm_map = (
            self.LEFT_LANDMARKS if side == "LEFT" else self.RIGHT_LANDMARKS
        )
        return sum(landmarks[idx].visibility for idx in lm_map.values())

    def _extract_joints(
        self,
        landmarks,
        lm_map: Dict,
        w: int,
        h: int,
    ) -> Optional[JointCoords]:
        try:
            def px(key: str) -> Tuple[float, float]:
                lm = landmarks[lm_map[key]]
                return lm.x * w, lm.y * h

            return JointCoords(
                wrist=px("WRIST"),
                elbow=px("ELBOW"),
                shoulder=px("SHOULDER"),
                hip=px("HIP"),
                knee=px("KNEE"),
                ankle=px("ANKLE"),
                ear=px("EAR"),
            )
        except (IndexError, AttributeError):
            return None

    def _apply_smoothing(self, raw: JointCoords, side: str) -> JointCoords:
        def s(name: str, c: Tuple[float, float]) -> Tuple[float, float]:
            return self._smoother.smooth(f"{side}_{name}", c[0], c[1])

        return JointCoords(
            wrist=s("WRIST", raw.wrist),
            elbow=s("ELBOW", raw.elbow),
            shoulder=s("SHOULDER", raw.shoulder),
            hip=s("HIP", raw.hip),
            knee=s("KNEE", raw.knee),
            ankle=s("ANKLE", raw.ankle),
            ear=s("EAR", raw.ear),
        )

    @staticmethod
    def _angle_at_vertex(
        a: Tuple[float, float],
        vertex: Tuple[float, float],
        b: Tuple[float, float],
    ) -> float:
        va = np.array([a[0] - vertex[0], a[1] - vertex[1]], dtype=float)
        vb = np.array([b[0] - vertex[0], b[1] - vertex[1]], dtype=float)
        na, nb = np.linalg.norm(va), np.linalg.norm(vb)
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        cos_t = np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0)
        return float(math.degrees(math.acos(cos_t)))

    # ------------------------------------------------------------------
    # Coaching cues — priority-ranked
    # ------------------------------------------------------------------

    def _get_coaching_cue(self, bio: BiomechanicsResult) -> Tuple[str, Tuple]:
        """
        Returns (cue_text, colour) for the highest-priority active issue.
        Issues are ordered from most to least structurally critical.
        """
        checks: List[Tuple[bool, str]] = [
            (
                bio.elbow_angle < self.ELBOW_CUE_THRESHOLD,
                "Lock your elbows!",
            ),
            (
                bio.knee_angle < self.KNEE_CUE_THRESHOLD,
                "Squeeze your legs straight!",
            ),
            (
                bio.body_lean > self.LEAN_CUE_THRESHOLD,
                "Body tilting — stack your hips over hands.",
            ),
            (
                bio.shoulder_elevation < self.SHRUG_THRESHOLD,
                "Stop shrugging — push the floor away!",
            ),
            (
                bio.shoulder_angle < self.SHOULDER_CUE_THRESHOLD,
                "Open your shoulders more!",
            ),
            (
                bio.ankle_deviation > self.BALANCE_THRESHOLD,
                "Overbalancing! Push through your fingers.",
            ),
            (
                bio.ankle_deviation < -self.BALANCE_THRESHOLD,
                "Underbalancing! Shift weight to your palms.",
            ),
        ]
        for condition, cue in checks:
            if condition:
                return cue, self.C_BAD
        return "Perfect alignment!", self.C_GOOD

    # ------------------------------------------------------------------
    # Colour helper
    # ------------------------------------------------------------------

    def _quality_color(self, angle: float) -> Tuple[int, int, int]:
        if angle >= self.STRAIGHT_THRESHOLD:
            return self.C_GOOD
        if angle >= self.YELLOW_THRESHOLD:
            return self.C_WARN
        return self.C_BAD

    # ------------------------------------------------------------------
    # Rendering pipeline
    # ------------------------------------------------------------------

    def _render_overlay(
        self,
        frame: np.ndarray,
        bio: BiomechanicsResult,
        hold_secs: float,
        is_new_best: bool,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        canvas = frame.copy()

        if not bio.valid:
            self._draw_no_detection(canvas)
        else:
            j = bio.joints
            self._draw_plumb_line(canvas, int(j.wrist[0]))
            self._draw_skeleton(canvas, j, bio)
            self._draw_joints_circles(canvas, j)

        self._draw_left_panel(canvas, bio)
        self._draw_bottom_strip(canvas, bio, hold_secs)

        if is_new_best and bio.valid:
            self._draw_new_best_flash(canvas, self._tracker.best_score())

        if bio.valid:
            self._draw_coaching_cue(canvas, bio)

        return canvas

    def _draw_plumb_line(self, canvas: np.ndarray, wrist_x: int) -> None:
        h = canvas.shape[0]
        cv2.line(canvas, (wrist_x, h), (wrist_x, 0), self.C_PLUMB, 1, cv2.LINE_AA)

    # --- Skeleton with per-segment colour + angle arcs ---

    def _draw_skeleton(
        self,
        canvas: np.ndarray,
        j: JointCoords,
        bio: BiomechanicsResult,
    ) -> None:
        arm_col = self._quality_color(bio.elbow_angle)
        torso_col = self._quality_color(
            min(bio.shoulder_angle, 180.0 - bio.body_lean * 4)
        )
        # A good leg line requires both a straight knee AND an open hip.
        # Taking the minimum means a pike at the hip turns the leg segments
        # yellow/red even when the knee itself is straight.
        leg_col = self._quality_color(min(bio.knee_angle, bio.hip_angle))

        segments = [
            (j.wrist,    j.elbow,    arm_col),
            (j.elbow,    j.shoulder, arm_col),
            (j.shoulder, j.hip,      torso_col),
            (j.hip,      j.knee,     leg_col),
            (j.knee,     j.ankle,    leg_col),
        ]
        for a, b, col in segments:
            cv2.line(
                canvas,
                (int(a[0]), int(a[1])),
                (int(b[0]), int(b[1])),
                col, self.LINE_THICKNESS, cv2.LINE_AA,
            )

        # Angle arcs
        arc_joints = [
            (j.elbow,    j.wrist,    j.shoulder, bio.elbow_angle,    arm_col),
            (j.shoulder, j.wrist,    j.hip,      bio.shoulder_angle, torso_col),
            (j.hip,      j.shoulder, j.ankle,    bio.hip_angle,      torso_col),
            (j.knee,     j.hip,      j.ankle,    bio.knee_angle,     leg_col),
        ]
        for vertex, a, b, angle, col in arc_joints:
            self._draw_angle_arc(canvas, vertex, a, b, angle, col)

    def _draw_angle_arc(
        self,
        canvas: np.ndarray,
        vertex: Tuple[float, float],
        a: Tuple[float, float],
        b: Tuple[float, float],
        angle: float,
        color: Tuple[int, int, int],
    ) -> None:
        """Draw a small arc at `vertex` sweeping the interior angle between a and b."""
        vx, vy = int(vertex[0]), int(vertex[1])
        va = np.array([a[0] - vertex[0], a[1] - vertex[1]], dtype=float)
        vb = np.array([b[0] - vertex[0], b[1] - vertex[1]], dtype=float)
        na, nb = np.linalg.norm(va), np.linalg.norm(vb)
        if na < 1e-6 or nb < 1e-6:
            return

        angle_a = math.degrees(math.atan2(-va[1], va[0]))
        angle_b = math.degrees(math.atan2(-vb[1], vb[0]))

        # Ensure we sweep the shorter (interior) arc
        start = min(angle_a, angle_b)
        end = max(angle_a, angle_b)
        if end - start > 180:
            start, end = end, start + 360

        cv2.ellipse(
            canvas,
            (vx, vy),
            (self.ARC_RADIUS, self.ARC_RADIUS),
            0,
            -end, -start,
            color, 2, cv2.LINE_AA,
        )

    def _draw_joints_circles(
        self,
        canvas: np.ndarray,
        joints: JointCoords,
    ) -> None:
        for coord in (
            joints.wrist, joints.elbow, joints.shoulder,
            joints.hip, joints.knee, joints.ankle,
        ):
            cv2.circle(
                canvas,
                (int(coord[0]), int(coord[1])),
                self.JOINT_RADIUS,
                self.C_JOINT,
                -1,
                cv2.LINE_AA,
            )

    # --- Left HUD panel with metric bars ---

    def _draw_left_panel(
        self,
        canvas: np.ndarray,
        bio: BiomechanicsResult,
    ) -> None:
        h = canvas.shape[0]
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (self.HUD_W, h - self.BOTTOM_H),
                      self.C_PANEL, -1)
        cv2.addWeighted(overlay, 0.60, canvas, 0.40, 0, canvas)

        if not bio.valid:
            cv2.putText(
                canvas, "No detection", (12, 36),
                self.FONT, 0.6, self.C_DIM, 1, cv2.LINE_AA,
            )
            return

        pad = 14
        row_h = 38
        bar_w = 100
        bar_h = 10
        label_x = pad
        val_x = 130
        bar_x = 210

        def metric_color_angle(v: float) -> Tuple[int, int, int]:
            return self._quality_color(v)

        def metric_color_generic(
            v: float, lo: float, hi: float
        ) -> Tuple[int, int, int]:
            if v <= lo:
                return self.C_GOOD
            if v <= hi:
                return self.C_WARN
            return self.C_BAD

        def draw_row(
            idx: int,
            label: str,
            value_str: str,
            fill_frac: float,
            col: Tuple[int, int, int],
        ) -> None:
            y = pad + idx * row_h + row_h
            cv2.putText(canvas, label, (label_x, y),
                        self.FONT, 0.52, self.C_DIM, 1, cv2.LINE_AA)
            cv2.putText(canvas, value_str, (val_x, y),
                        self.FONT, 0.55, col, 1, cv2.LINE_AA)
            # empty bar track
            cv2.rectangle(canvas,
                          (bar_x, y - bar_h),
                          (bar_x + bar_w, y),
                          (50, 50, 50), -1)
            # filled portion
            filled = max(2, int(bar_w * max(0.0, min(1.0, fill_frac))))
            cv2.rectangle(canvas,
                          (bar_x, y - bar_h),
                          (bar_x + filled, y),
                          col, -1)

        rows = [
            (
                "Side",
                bio.active_side,
                1.0,
                self.C_TEXT,
            ),
            (
                "Elbow",
                f"{bio.elbow_angle:.1f}deg",
                bio.elbow_angle / 180.0,
                metric_color_angle(bio.elbow_angle),
            ),
            (
                "Shoulder",
                f"{bio.shoulder_angle:.1f}deg",
                bio.shoulder_angle / 180.0,
                metric_color_angle(bio.shoulder_angle),
            ),
            (
                "Hip",
                f"{bio.hip_angle:.1f}deg",
                bio.hip_angle / 180.0,
                metric_color_angle(bio.hip_angle),
            ),
            (
                "Knee",
                f"{bio.knee_angle:.1f}deg",
                bio.knee_angle / 180.0,
                metric_color_angle(bio.knee_angle),
            ),
            (
                "Body lean",
                f"{bio.body_lean:.1f}deg",
                max(0.0, 1.0 - bio.body_lean / 20.0),
                metric_color_generic(bio.body_lean, 5.0, 10.0),
            ),
            (
                "Ankle dev",
                f"{bio.ankle_deviation:+.0f}px",
                max(0.0, 1.0 - abs(bio.ankle_deviation) / 60.0),
                metric_color_generic(
                    abs(bio.ankle_deviation), 15.0, self.BALANCE_THRESHOLD
                ),
            ),
        ]

        for i, (label, val_str, frac, col) in enumerate(rows):
            draw_row(i, label, val_str, frac, col)

        # Best score in corner of panel
        best = self._tracker.best_score() if self._tracker else 0.0
        cv2.putText(
            canvas,
            f"Best: {best:.0f}",
            (pad, h - self.BOTTOM_H - 12),
            self.FONT, 0.5, self.C_DIM, 1, cv2.LINE_AA,
        )

    # --- Bottom strip ---

    def _draw_bottom_strip(
        self,
        canvas: np.ndarray,
        bio: BiomechanicsResult,
        hold_secs: float,
    ) -> None:
        h, w = canvas.shape[:2]
        y0 = h - self.BOTTOM_H

        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, y0), (w, h), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.70, canvas, 0.30, 0, canvas)

        cv2.line(canvas, (0, y0), (w, y0), (60, 60, 60), 1)

        mid_y = y0 + self.BOTTOM_H // 2 + 6

        # --- Left third: steadiness bar ---
        bar_left = 14
        bar_right = w // 3 - 14
        bar_mid_y = y0 + self.BOTTOM_H // 2

        cv2.putText(canvas, "Steady", (bar_left, y0 + 16),
                    self.FONT, 0.42, self.C_DIM, 1, cv2.LINE_AA)

        steady = bio.steadiness if bio.valid else 0.0
        s_col = (
            self.C_GOOD if steady >= 70 else
            self.C_WARN if steady >= 40 else
            self.C_BAD
        )
        track_h = 12
        cv2.rectangle(canvas,
                      (bar_left, bar_mid_y - track_h // 2),
                      (bar_right, bar_mid_y + track_h // 2),
                      (50, 50, 50), -1)
        filled = max(2, int((bar_right - bar_left) * steady / 100.0))
        cv2.rectangle(canvas,
                      (bar_left, bar_mid_y - track_h // 2),
                      (bar_left + filled, bar_mid_y + track_h // 2),
                      s_col, -1)
        cv2.putText(canvas, f"{steady:.0f}%",
                    (bar_right + 6, bar_mid_y + 5),
                    self.FONT, 0.46, s_col, 1, cv2.LINE_AA)

        # --- Centre: hold timer ---
        if hold_secs > 0:
            hold_str = f"Hold  {hold_secs:.1f}s"
            hold_col = self.C_GOOD
        else:
            hold_str = "Hold  --"
            hold_col = self.C_DIM
        (tw, _), _ = cv2.getTextSize(hold_str, self.FONT, 0.70, 2)
        cv2.putText(canvas, hold_str,
                    ((w - tw) // 2, mid_y),
                    self.FONT, 0.70, hold_col, 2, cv2.LINE_AA)

        # --- Right third: alignment score ---
        score = bio.alignment_score if bio.valid else 0.0
        score_str = f"{score:.0f}"
        score_col = (
            self.C_GOOD if score >= 80 else
            self.C_WARN if score >= 55 else
            self.C_BAD
        )
        (sw, _), _ = cv2.getTextSize(score_str, self.FONT, 1.4, 3)
        sx = w - 14 - sw
        cv2.putText(canvas, score_str, (sx, mid_y + 6),
                    self.FONT, 1.4, score_col, 3, cv2.LINE_AA)
        cv2.putText(canvas, "Score",
                    (sx, y0 + 16),
                    self.FONT, 0.42, self.C_DIM, 1, cv2.LINE_AA)

    # --- Coaching cue (bottom of video area) ---

    def _draw_coaching_cue(
        self,
        canvas: np.ndarray,
        bio: BiomechanicsResult,
    ) -> None:
        h, w = canvas.shape[:2]
        cue, color = self._get_coaching_cue(bio)

        (tw, th), _ = cv2.getTextSize(cue, self.FONT, 0.65, 2)
        x = (w - tw) // 2
        y = h - self.BOTTOM_H - 16

        cv2.putText(canvas, cue, (x + 2, y + 2),
                    self.FONT, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, cue, (x, y),
                    self.FONT, 0.65, color, 2, cv2.LINE_AA)

    # --- New best flash badge ---

    def _draw_new_best_flash(
        self,
        canvas: np.ndarray,
        score: float,
    ) -> None:
        h, w = canvas.shape[:2]
        text = f"NEW BEST  {score:.0f}"
        (tw, th), _ = cv2.getTextSize(text, self.FONT, 1.1, 3)
        x = (w - tw) // 2
        y = h // 2 + th // 2

        # Translucent backing pill
        pad = 18
        overlay = canvas.copy()
        cv2.rectangle(
            overlay,
            (x - pad, y - th - pad),
            (x + tw + pad, y + pad),
            (0, 0, 0), -1,
        )
        cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0, canvas)

        cv2.putText(canvas, text, (x + 2, y + 2),
                    self.FONT, 1.1, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, text, (x, y),
                    self.FONT, 1.1, self.C_NEW_BEST, 3, cv2.LINE_AA)

    # --- No-detection fallback ---

    def _draw_no_detection(self, canvas: np.ndarray) -> None:
        h, w = canvas.shape[:2]
        msg = "No pose detected"
        (tw, _), _ = cv2.getTextSize(msg, self.FONT, 0.65, 2)
        cv2.putText(
            canvas, msg,
            ((w - tw) // 2, (h - self.BOTTOM_H) // 2),
            self.FONT, 0.65, self.C_BAD, 2, cv2.LINE_AA,
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # -----------------------------------------------------------------------
    # Set the path to your handstand video file here.
    # Supported formats: .mp4, .mov, .avi, .mkv
    #
    # Controls:
    #   Q  — quit the playback window
    #   F  — toggle fullscreen
    # -----------------------------------------------------------------------
    video_path = "handstand_videos/handstand.MOV"

    try:
        analyzer = HandstandAnalyzer(video_path)
        analyzer.run()
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
        cv2.destroyAllWindows()
        sys.exit(0)
