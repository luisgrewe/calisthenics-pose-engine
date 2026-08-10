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

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import text_overlay

# Callback signature: (current_frame, total_frames, rendered_frame_or_None)
ProgressCallback = Callable[[int, int, Optional[np.ndarray]], None]
# Returns True when the caller wants the export to stop.
CancelCheck = Callable[[], bool]

# How often the export loop reports progress / emits a preview frame.
PROGRESS_INTERVAL = 5


class ExportCancelled(Exception):
    """Raised when an export is aborted by the caller (e.g. Stop button)."""


def _temp_path(suffix: str) -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    return path


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _mux_audio(
    video_path: str,
    audio_source: str,
    output_path: str,
    duration: Optional[float] = None,
) -> None:
    """
    Finalise an export: remux audio and re-encode video with ffmpeg.

    OpenCV's built-in avc1 writer is convenient but often produces choppy or
    broken H.264 at phone resolutions. When ffmpeg is available we re-encode
    with libx264 (CRF 18) for a stable, browser-friendly file. Without ffmpeg
    the OpenCV file is moved into place as-is.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)

    if not ffmpeg_available():
        shutil.move(video_path, output_path)
        return

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", video_path,
        "-i", audio_source,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-movflags", "+faststart",
    ]
    if duration and duration > 0:
        cmd += ["-t", f"{duration:.3f}"]
    else:
        cmd.append("-shortest")
    cmd.append(output_path)

    try:
        subprocess.run(cmd, check=True, capture_output=True)
        os.remove(video_path)
    except (subprocess.CalledProcessError, OSError):
        # Fall back to the silent OpenCV render rather than losing the export
        shutil.move(video_path, output_path)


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
        beta: float = 0.007,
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
    inverted: bool = False           # wrist below shoulder below hip below ankle
    alignment_score: float = 0.0     # 0–100 overall quality
    joints: JointCoords = field(default_factory=JointCoords)
    valid: bool = False


# ---------------------------------------------------------------------------
# Hold Timer
# ---------------------------------------------------------------------------

class HoldTimer:
    """
    Measures how long a usable handstand position is sustained.

    Counts frames rather than wall-clock time: an export renders far slower
    than real time, so a clock-based timer would report durations several
    times longer than what actually happens in the video.

    Entry and exit use different scores so a pose hovering around the
    threshold does not make the timer flicker on and off.
    """

    ENTRY_SCORE = 60.0
    EXIT_SCORE = 40.0
    CONFIRM_FRAMES = 12      # ~0.4 s at 30 fps before a hold counts
    GRACE_FRAMES = 8         # brief dips or lost tracking do not reset it

    def __init__(self, fps: float = 30.0) -> None:
        self._fps = max(fps, 1.0)
        self._holding = False
        self._candidate = 0
        self._grace = 0
        self._frames = 0
        self._best_frames = 0

    def update(self, bio: BiomechanicsResult) -> float:
        """Advance by one frame and return the current hold length in seconds."""
        score = bio.alignment_score if bio.valid else 0.0

        if not self._holding:
            if score >= self.ENTRY_SCORE:
                self._candidate += 1
                if self._candidate >= self.CONFIRM_FRAMES:
                    self._holding = True
                    self._frames = self._candidate
                    self._candidate = 0
                    self._grace = 0
            else:
                self._candidate = 0
        else:
            if score >= self.EXIT_SCORE:
                self._frames += 1
                self._grace = 0
            else:
                self._grace += 1
                if self._grace > self.GRACE_FRAMES:
                    self._best_frames = max(self._best_frames, self._frames)
                    self._holding = False
                    self._frames = 0
                    self._grace = 0
                else:
                    self._frames += 1

        return self._frames / self._fps if self._holding else 0.0

    def best_seconds(self) -> float:
        return max(self._best_frames, self._frames) / self._fps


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

    # Angle thresholds driving the segment colours
    STRAIGHT_THRESHOLD = 170.0
    YELLOW_THRESHOLD = 155.0

    # Visual constants, sized for a torso of REFERENCE_TORSO_PX and scaled
    # from there to match how large the athlete appears in frame.
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    REFERENCE_TORSO_PX = 190.0
    JOINT_RADIUS = 9
    ARC_RADIUS = 28
    LINE_THICKNESS = 3
    BADGE_FONT_RATIO = 0.052        # badge type size relative to frame width

    # Colours (BGR)
    C_GOOD = (50, 220, 50)
    C_WARN = (0, 190, 240)
    C_BAD = (50, 50, 220)
    C_PLUMB = (255, 220, 0)
    C_JOINT = (255, 255, 255)
    C_TEXT = (230, 230, 230)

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
        self._hold: Optional[HoldTimer] = None
        self._landmarker: Optional[vision.PoseLandmarker] = None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Interactive playback in an OpenCV window."""
        self.prepare()
        try:
            self._process_loop()
        finally:
            self.close()
            cv2.destroyAllWindows()

    def prepare(self) -> None:
        """
        Open the video and initialise the model, smoother and tracker.

        Separated from `run()` so the export path and `ComparisonAnalyzer`
        can drive the pipeline frame-by-frame without a display loop.
        """
        self._open_video()
        self._smoother = PoseSmoother(freq=self._fps)
        self._hold = HoldTimer(fps=self._fps)
        self._landmarker = self._build_landmarker()

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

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

    def display_size(self) -> Tuple[int, int]:
        """Frame size after applying orientation metadata (width, height)."""
        if self._rotate_code in (
            cv2.ROTATE_90_CLOCKWISE,
            cv2.ROTATE_90_COUNTERCLOCKWISE,
        ):
            return self._height, self._width
        return self._width, self._height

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
    # Frame-level helpers (shared by playback, export and comparison)
    # ------------------------------------------------------------------

    def read_frame(self, target_height: int = 0) -> Optional[np.ndarray]:
        """
        Read the next frame, apply rotation metadata, and optionally scale it.

        Returns None when the video is exhausted.
        """
        ret, frame = self._cap.read()
        if not ret:
            return None
        if self._rotate_code is not None:
            frame = cv2.rotate(frame, self._rotate_code)
        frame = self.scale_to_height(frame, target_height)
        return self._ensure_even_dims(frame)

    @staticmethod
    def scale_to_height(frame: np.ndarray, target_height: int) -> np.ndarray:
        """
        Resize preserving aspect ratio.

        `target_height == 0` keeps the source resolution (only even-pixel
        cropping is applied later for H.264).
        """
        h, w = frame.shape[:2]
        if target_height <= 0 or h == target_height:
            return frame
        scale = target_height / float(h)
        # Derive both sides from the same scale, then snap to even — forcing
        # height to an exact pixel value while rounding width independently
        # can subtly squash the frame.
        new_h = max(2, int(round(h * scale)) & ~1)
        new_w = max(2, int(round(w * scale)) & ~1)
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        return cv2.resize(frame, (new_w, new_h), interpolation=interp)

    @staticmethod
    def _ensure_even_dims(frame: np.ndarray) -> np.ndarray:
        """H.264 requires even width and height — crop a single pixel if needed."""
        h, w = frame.shape[:2]
        eh, ew = h & ~1, w & ~1
        if eh == h and ew == w:
            return frame
        return frame[:eh, :ew]

    def analyze_frame(self, frame: np.ndarray, ts_counter: int) -> np.ndarray:
        """Run inference, biomechanics and overlay rendering on one frame."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(ts_counter * 1000.0 / self._fps)
        results = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if results.pose_landmarks:
            bio = self._compute_biomechanics(results.pose_landmarks[0], frame.shape)
        else:
            bio = BiomechanicsResult(valid=False)

        return self._render_overlay(frame, bio, self._hold.update(bio))

    # ------------------------------------------------------------------
    # Headless export
    # ------------------------------------------------------------------

    def export(
        self,
        output_path: str,
        target_height: int = 1080,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> str:
        """
        Render the full video with overlays burned in and write it to disk.

        Frames are downscaled immediately after reading, so inference,
        drawing and encoding all run at the target size — going from 4K to
        1080p is roughly a 4x speedup.

        Returns the path to the written file.
        Raises ExportCancelled when cancel_check returns True.
        """
        self.prepare()
        tmp_video: Optional[str] = None
        try:
            total = max(1, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            write_fps = float(max(1.0, round(self._fps, 3)))

            # Probe size from the first frame, then analyse it — do NOT seek
            # back to 0. Rewinding HEVC/MOV via CAP_PROP_POS_FRAMES is unreliable
            # and is a common cause of duplicated / skipped / desynced frames.
            first = self.read_frame(target_height)
            if first is None:
                raise RuntimeError(f"No readable frames in '{self._video_path}'")
            out_h, out_w = first.shape[:2]

            tmp_video = _temp_path(".mp4")
            writer = cv2.VideoWriter(
                tmp_video,
                cv2.VideoWriter_fourcc(*"avc1"),
                write_fps,
                (out_w, out_h),
            )
            if not writer.isOpened():
                raise RuntimeError("Could not open a video writer (avc1/H.264)")

            try:
                idx = 0
                canvas = self.analyze_frame(first, idx)
                writer.write(canvas)
                idx = 1
                if progress_cb and idx % PROGRESS_INTERVAL == 0:
                    progress_cb(idx, total, canvas)

                while True:
                    if cancel_check and cancel_check():
                        raise ExportCancelled()
                    frame = self.read_frame(target_height)
                    if frame is None:
                        break
                    canvas = self.analyze_frame(frame, idx)
                    writer.write(canvas)
                    idx += 1
                    if progress_cb and idx % PROGRESS_INTERVAL == 0:
                        progress_cb(idx, total, canvas)
                if progress_cb:
                    progress_cb(total, total, None)
            finally:
                writer.release()

            _mux_audio(
                tmp_video, self._video_path, output_path,
                duration=idx / write_fps,
            )
            tmp_video = None  # owned by output_path / removed by mux
            return output_path
        except ExportCancelled:
            if tmp_video and os.path.exists(tmp_video):
                try:
                    os.remove(tmp_video)
                except OSError:
                    pass
            raise
        finally:
            self.close()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    _WIN_NAME = "Handstand Analyzer  [Q quit | F fullscreen | SPACE pause | , . seek]"

    # Arrow key codes (raw, without & 0xFF masking)
    _KEY_LEFT  = [63234, 81, 2]    # macOS / Linux / other
    _KEY_RIGHT = [63235, 83, 3]

    def _process_loop(self) -> None:
        cv2.namedWindow(self._WIN_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self._WIN_NAME, 540, 960)

        total_frames = max(1, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        SEEK_FRAMES = int(5 * self._fps)

        fullscreen = False
        paused = False
        frame_idx = 0
        mp_ts_counter = 0   # always increasing; decoupled from frame_idx for seek safety

        bio = BiomechanicsResult(valid=False)
        last_canvas: Optional[np.ndarray] = None

        while True:
            if not paused:
                ret, frame = self._cap.read()
                if not ret:
                    break

                if self._rotate_code is not None:
                    frame = cv2.rotate(frame, self._rotate_code)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(mp_ts_counter * 1000.0 / self._fps)
                results = self._landmarker.detect_for_video(mp_image, timestamp_ms)
                mp_ts_counter += 1
                frame_idx += 1

                if results.pose_landmarks:
                    bio = self._compute_biomechanics(
                        results.pose_landmarks[0], frame.shape
                    )
                else:
                    bio = BiomechanicsResult(valid=False)

                last_canvas = self._render_overlay(
                    frame, bio, self._hold.update(bio), paused
                )

            elif last_canvas is not None:
                last_canvas = last_canvas.copy()
                self._draw_pause_indicator(last_canvas)

            if last_canvas is not None:
                cv2.imshow(self._WIN_NAME, last_canvas)

            key = cv2.waitKey(30 if paused else 1)
            key_char = key & 0xFF

            window_closed = (
                cv2.getWindowProperty(self._WIN_NAME, cv2.WND_PROP_VISIBLE) < 1
            )
            if key_char == ord("q") or window_closed:
                break
            elif key_char == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    self._WIN_NAME, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )
            elif key_char == ord(" "):
                paused = not paused
            elif key_char == ord(",") or key in self._KEY_LEFT:
                new_pos = max(0, frame_idx - SEEK_FRAMES)
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, new_pos)
                frame_idx = new_pos
                paused = False
            elif key_char == ord(".") or key in self._KEY_RIGHT:
                new_pos = min(total_frames - 1, frame_idx + SEEK_FRAMES)
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, new_pos)
                frame_idx = new_pos
                paused = False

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

        # Image coordinates grow downwards, so an inverted body has the wrist
        # lowest and the ankle highest. Without this check a person standing
        # upright scores near-perfect on every angle.
        inverted = (
            joints.wrist[1] > joints.shoulder[1] > joints.hip[1] > joints.ankle[1]
        )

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
            inverted=inverted,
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
        hold_secs: float = 0.0,
        paused: bool = False,
    ) -> np.ndarray:
        """
        Draw the overlay: a plumb line, the colour-coded skeleton, an angle arc
        at each joint, and the hold timer once a position is being sustained.
        """
        canvas = frame.copy()

        if not bio.valid:
            self._draw_no_detection(canvas)
        else:
            j = bio.joints
            s = self._overlay_scale(j)
            self._draw_plumb_line(canvas, int(j.wrist[0]))
            self._draw_skeleton(canvas, j, bio, s)
            self._draw_joints_circles(canvas, j, s)

        if hold_secs > 0:
            self._draw_hold_badge(canvas, hold_secs)

        if paused:
            self._draw_pause_indicator(canvas)

        return canvas

    def _draw_hold_badge(self, canvas: np.ndarray, hold_secs: float) -> None:
        """
        A single rounded pill at the bottom centre, shown only while holding.

        The pill width is reserved for the widest realistic reading so the
        badge stays put instead of growing as the seconds tick over.
        """
        h, w = canvas.shape[:2]
        font_size = max(13, int(w * self.BADGE_FONT_RATIO))

        badge = text_overlay.render_pill(
            f"{hold_secs:.1f}s",
            font_size=font_size,
            dot_color=(74, 222, 128, 255),
            min_text_width=int(font_size * 2.6),
        )

        x = (w - badge.shape[1]) // 2
        y = h - badge.shape[0] - max(12, int(h * 0.035))
        text_overlay.blend(canvas, badge, x, y)

    def _overlay_scale(self, j: JointCoords) -> float:
        """
        Size the overlay against the athlete rather than the frame.

        Torso length is a stable proxy for how large the body appears, so the
        skeleton stays proportional whether the clip is 4K or a small
        comparison panel, and whether the athlete is close or far away.
        """
        torso = math.hypot(
            j.shoulder[0] - j.hip[0],
            j.shoulder[1] - j.hip[1],
        )
        if torso < 1e-6:
            return 1.0
        return float(min(2.0, max(0.35, torso / self.REFERENCE_TORSO_PX)))

    def _draw_plumb_line(self, canvas: np.ndarray, wrist_x: int) -> None:
        h = canvas.shape[0]
        cv2.line(canvas, (wrist_x, h), (wrist_x, 0), self.C_PLUMB, 1, cv2.LINE_AA)

    # --- Skeleton with per-segment colour + angle arcs ---

    def _draw_skeleton(
        self,
        canvas: np.ndarray,
        j: JointCoords,
        bio: BiomechanicsResult,
        s: float = 1.0,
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
        thickness = max(1, round(self.LINE_THICKNESS * s))
        for a, b, col in segments:
            cv2.line(
                canvas,
                (int(a[0]), int(a[1])),
                (int(b[0]), int(b[1])),
                col, thickness, cv2.LINE_AA,
            )

        # Angle arcs
        arc_joints = [
            (j.elbow,    j.wrist,    j.shoulder, arm_col),
            (j.shoulder, j.wrist,    j.hip,      torso_col),
            (j.hip,      j.shoulder, j.ankle,    torso_col),
            (j.knee,     j.hip,      j.ankle,    leg_col),
        ]
        for vertex, a, b, col in arc_joints:
            self._draw_angle_arc(canvas, vertex, a, b, col, s)

    def _draw_angle_arc(
        self,
        canvas: np.ndarray,
        vertex: Tuple[float, float],
        a: Tuple[float, float],
        b: Tuple[float, float],
        color: Tuple[int, int, int],
        s: float = 1.0,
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

        radius = max(5, round(self.ARC_RADIUS * s))
        cv2.ellipse(
            canvas,
            (vx, vy),
            (radius, radius),
            0,
            -end, -start,
            color, max(1, round(2 * s)), cv2.LINE_AA,
        )

    def _draw_joints_circles(
        self,
        canvas: np.ndarray,
        joints: JointCoords,
        s: float = 1.0,
    ) -> None:
        radius = max(2, round(self.JOINT_RADIUS * s))
        for coord in (
            joints.wrist, joints.elbow, joints.shoulder,
            joints.hip, joints.knee, joints.ankle,
        ):
            cv2.circle(
                canvas,
                (int(coord[0]), int(coord[1])),
                radius,
                self.C_JOINT,
                -1,
                cv2.LINE_AA,
            )

    # --- Pause indicator ---

    def _draw_pause_indicator(self, canvas: np.ndarray) -> None:
        """Draw two vertical bars (classic pause symbol) in the top-right corner."""
        h, w = canvas.shape[:2]
        bar_w, bar_h, gap = 8, 28, 6
        x = w - 20
        y = 16
        for bx in (x - bar_w - gap // 2, x + gap // 2):
            cv2.rectangle(canvas, (bx, y), (bx + bar_w, y + bar_h),
                          self.C_TEXT, -1, cv2.LINE_AA)

    # --- No-detection fallback ---

    def _draw_no_detection(self, canvas: np.ndarray) -> None:
        h, w = canvas.shape[:2]
        msg = "No pose detected"
        (tw, _), _ = cv2.getTextSize(msg, self.FONT, 0.65, 2)
        cv2.putText(
            canvas, msg, ((w - tw) // 2, h // 2),
            self.FONT, 0.65, self.C_BAD, 2, cv2.LINE_AA,
        )


# ---------------------------------------------------------------------------
# Comparison Analyzer — two videos stacked into one 9:16 portrait frame
# ---------------------------------------------------------------------------

class ComparisonAnalyzer:
    """
    Runs two independent analysis pipelines and stacks their output
    vertically into a single 9:16 portrait video, ready for Instagram.

    Each video keeps its own landmarker, smoother and stability tracker, so
    the two analyses never influence one another.
    """

    WIN_NAME = "Comparison  [Q quit | F fullscreen]"
    ASPECT_W, ASPECT_H = 9, 16

    def __init__(
        self,
        path_a: str,
        path_b: str,
        model_path: str = HandstandAnalyzer.DEFAULT_MODEL_PATH,
    ) -> None:
        self._a = HandstandAnalyzer(path_a, model_path)
        self._b = HandstandAnalyzer(path_b, model_path)
        self._audio_source = path_a

    # ------------------------------------------------------------------

    def export(
        self,
        output_path: str,
        target_height: int = 1920,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> str:
        """
        Render both videos stacked and write a 9:16 portrait file.

        Clips are aligned by wall-clock time, not by frame index. That keeps
        a 30 fps clip and a 60 fps clip playing at the same real-world speed
        instead of stretching the faster one into slow motion.
        """
        self._a.prepare()
        self._b.prepare()
        tmp_video: Optional[str] = None
        try:
            # 0 = size from the sources: each panel is tall enough for the
            # taller clip at native height, canvas stays 9:16.
            if target_height <= 0:
                _, ha = self._a.display_size()
                _, hb = self._b.display_size()
                target_height = max(ha, hb, 1) * 2

            out_h = max(2, target_height & ~1)
            out_w = max(2, int(out_h * self.ASPECT_W / self.ASPECT_H) & ~1)
            panel_h = out_h // 2

            fps_a = float(max(1.0, round(self._a._fps, 3)))
            fps_b = float(max(1.0, round(self._b._fps, 3)))
            n_a = max(1, int(self._a._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            n_b = max(1, int(self._b._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            dur_a = n_a / fps_a
            dur_b = n_b / fps_b
            duration = max(dur_a, dur_b)

            # Prefer the higher rate so the smoother source keeps its motion.
            # The slower clip simply holds its current frame between ticks.
            out_fps = max(fps_a, fps_b)
            total = max(1, int(round(duration * out_fps)))

            tmp_video = _temp_path(".mp4")
            writer = cv2.VideoWriter(
                tmp_video,
                cv2.VideoWriter_fourcc(*"avc1"),
                out_fps,
                (out_w, out_h),
            )
            if not writer.isOpened():
                raise RuntimeError("Could not open a video writer (avc1/H.264)")

            try:
                last_a: Optional[np.ndarray] = None
                last_b: Optional[np.ndarray] = None
                idx_a = 0
                idx_b = 0
                eof_a = False
                eof_b = False

                for out_i in range(total):
                    if cancel_check and cancel_check():
                        raise ExportCancelled()

                    t = out_i / out_fps
                    target_a = min(n_a - 1, int(t * fps_a))
                    target_b = min(n_b - 1, int(t * fps_b))

                    while not eof_a and idx_a <= target_a:
                        frame_a = self._a.read_frame(panel_h)
                        if frame_a is None:
                            eof_a = True
                            break
                        last_a = self._a.analyze_frame(frame_a, idx_a)
                        idx_a += 1

                    while not eof_b and idx_b <= target_b:
                        frame_b = self._b.read_frame(panel_h)
                        if frame_b is None:
                            eof_b = True
                            break
                        last_b = self._b.analyze_frame(frame_b, idx_b)
                        idx_b += 1

                    canvas = self._stack(last_a, last_b, out_w, panel_h)
                    writer.write(canvas)
                    if progress_cb and (out_i + 1) % PROGRESS_INTERVAL == 0:
                        progress_cb(out_i + 1, total, canvas)

                if progress_cb:
                    progress_cb(total, total, None)
            finally:
                writer.release()

            _mux_audio(
                tmp_video, self._audio_source, output_path,
                duration=total / out_fps,
            )
            tmp_video = None
            return output_path
        except ExportCancelled:
            if tmp_video and os.path.exists(tmp_video):
                try:
                    os.remove(tmp_video)
                except OSError:
                    pass
            raise
        finally:
            self._a.close()
            self._b.close()

    # ------------------------------------------------------------------

    def _stack(
        self,
        canvas_a: Optional[np.ndarray],
        canvas_b: Optional[np.ndarray],
        out_w: int,
        panel_h: int,
    ) -> np.ndarray:
        top = self._fit_panel(canvas_a, out_w, panel_h)
        bottom = self._fit_panel(canvas_b, out_w, panel_h)
        stacked = np.vstack([top, bottom])
        cv2.line(stacked, (0, panel_h), (out_w, panel_h), (255, 255, 255), 1)
        return stacked

    @staticmethod
    def _fit_panel(
        canvas: Optional[np.ndarray],
        box_w: int,
        box_h: int,
    ) -> np.ndarray:
        """Letterbox a panel into an exact box without stretching it."""
        panel = np.zeros((box_h, box_w, 3), dtype=np.uint8)
        if canvas is None:
            return panel

        h, w = canvas.shape[:2]
        scale = min(box_w / w, box_h / h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        resized = cv2.resize(canvas, (new_w, new_h), interpolation=cv2.INTER_AREA)

        x = (box_w - new_w) // 2
        y = (box_h - new_h) // 2
        panel[y:y + new_h, x:x + new_w] = resized
        return panel

    # ------------------------------------------------------------------

    def run(self, target_height: int = 1280) -> None:
        """Interactive side-by-side playback in an OpenCV window."""
        self._a.prepare()
        self._b.prepare()
        try:
            out_h = max(2, target_height & ~1)
            out_w = max(2, int(out_h * self.ASPECT_W / self.ASPECT_H) & ~1)
            panel_h = out_h // 2

            cv2.namedWindow(self.WIN_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.WIN_NAME, out_w // 2, out_h // 2)

            idx = 0
            last_a = last_b = None
            while True:
                frame_a = self._a.read_frame(panel_h)
                frame_b = self._b.read_frame(panel_h)
                if frame_a is None and frame_b is None:
                    break
                if frame_a is not None:
                    last_a = self._a.analyze_frame(frame_a, idx)
                if frame_b is not None:
                    last_b = self._b.analyze_frame(frame_b, idx)

                cv2.imshow(self.WIN_NAME, self._stack(last_a, last_b, out_w, panel_h))
                idx += 1

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                if cv2.getWindowProperty(self.WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self._a.close()
            self._b.close()
            cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Handstand pose analyzer — biomechanical video feedback.",
        epilog=(
            "Playback controls: Q quit | F fullscreen | SPACE pause | , . seek"
        ),
    )
    parser.add_argument(
        "videos", nargs="+", metavar="VIDEO",
        help="One video to analyze, or two to compare side-by-side",
    )
    parser.add_argument(
        "-o", "--output", metavar="PATH",
        help="Export to this file instead of opening a playback window",
    )
    parser.add_argument(
        "--height", type=int, default=1080, metavar="PX",
        help="Output height in pixels (default: 1080; comparison uses 1920)",
    )
    args = parser.parse_args()

    if len(args.videos) > 2:
        parser.error("provide at most two videos")

    for path in args.videos:
        if not os.path.isfile(path):
            print(f"[ERROR] Video not found: '{path}'", file=sys.stderr)
            return 1

    compare = len(args.videos) == 2

    try:
        if args.output:
            def report(current: int, total: int, _frame) -> None:
                pct = 100.0 * current / max(total, 1)
                print(f"\r  {pct:5.1f}%  ({current}/{total})", end="", flush=True)

            if compare:
                height = args.height if args.height != 1080 else 1920
                analyzer = ComparisonAnalyzer(args.videos[0], args.videos[1])
            else:
                height = args.height
                analyzer = HandstandAnalyzer(args.videos[0])

            print(f"Exporting to {args.output} at {height}px...")
            if not ffmpeg_available():
                print("[WARN] ffmpeg not found — export will have no audio.")
            analyzer.export(args.output, height, report)
            print(f"\nDone: {args.output}")
        else:
            if compare:
                ComparisonAnalyzer(args.videos[0], args.videos[1]).run()
            else:
                HandstandAnalyzer(args.videos[0]).run()
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
        cv2.destroyAllWindows()
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
