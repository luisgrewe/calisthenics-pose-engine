"""
Muscle-up pose analysis built on the same MediaPipe Pose pipeline as the
handstand analyzer.

No exercise-specific ML model is required — landmarks come from the general
pose landmarker. What changes is the biomechanics layer: phase detection and
phase-aware colouring that work from side, front, or three-quarter camera
angles using joint angles and relative landmark heights (scale-invariant).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

import text_overlay
from handstand_analyzer import HandstandAnalyzer, JointCoords


PHASE_LABELS = {
    "hang": "HANG",
    "pull": "PULL",
    "transition": "TRANSITION",
    "dip": "DIP",
    "lockout": "LOCKOUT",
    # Inverted / non-muscle-up poses (e.g. a handstand uploaded by mistake)
    "idle": "IDLE",
}


@dataclass
class MuscleUpState:
    phase: str = "hang"
    elbow_angle: float = 0.0
    hip_angle: float = 0.0
    knee_angle: float = 0.0
    shoulder_angle: float = 0.0
    # Positive = hip below wrists (hanging), torso-normalised
    bar_clearance: float = 0.0
    joints: JointCoords = field(default_factory=JointCoords)
    valid: bool = False


class PhaseTracker:
    """Short confirmation so phase labels do not flicker on occlusion."""

    CONFIRM_FRAMES = 4

    def __init__(self) -> None:
        self._phase = "hang"
        self._candidate: Optional[str] = None
        self._count = 0

    def update(self, raw: str) -> str:
        if raw == self._phase:
            self._candidate = None
            self._count = 0
            return self._phase

        if raw != self._candidate:
            self._candidate = raw
            self._count = 1
        else:
            self._count += 1
            if self._count >= self.CONFIRM_FRAMES:
                self._phase = raw
                self._candidate = None
                self._count = 0
        return self._phase


class MuscleUpAnalyzer(HandstandAnalyzer):
    """
    Same I/O / export / landmarker stack as HandstandAnalyzer; different
    biomechanics, colouring, and overlay (phase badge, no plumb line).
    """

    # Target elbow angles per phase. Colour grades closeness to the target —
    # bent elbows are expected (and "good") during pull / transition / dip.
    ELBOW_TARGETS = {
        "hang": 175.0,
        "pull": 95.0,
        "transition": 70.0,
        "dip": 100.0,
        "lockout": 175.0,
    }

    # Muted skeleton when the body is clearly not in a muscle-up orientation
    C_IDLE = (140, 140, 140)

    def __init__(
        self,
        video_path: str,
        model_path: str = HandstandAnalyzer.DEFAULT_MODEL_PATH,
    ) -> None:
        super().__init__(video_path, model_path)
        self._phase_tracker: Optional[PhaseTracker] = None

    def prepare(self) -> None:
        super().prepare()
        self._phase_tracker = PhaseTracker()
        self._hold = None

    def analyze_frame(self, frame: np.ndarray, ts_counter: int) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(ts_counter * 1000.0 / self._fps)
        results = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if results.pose_landmarks:
            state = self._compute_muscle_up(results.pose_landmarks[0], frame.shape)
        else:
            state = MuscleUpState(valid=False)

        if state.valid and self._phase_tracker is not None:
            state.phase = self._phase_tracker.update(state.phase)

        return self._render_muscle_up(frame, state)

    def _compute_muscle_up(
        self,
        landmarks,
        shape: Tuple[int, int, int],
    ) -> MuscleUpState:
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
            return MuscleUpState(valid=False)

        joints = self._apply_smoothing(joints_raw, active_side)

        elbow_angle = self._angle_at_vertex(
            joints.wrist, joints.elbow, joints.shoulder
        )
        shoulder_angle = self._angle_at_vertex(
            joints.elbow, joints.shoulder, joints.hip
        )
        hip_angle = self._angle_at_vertex(
            joints.shoulder, joints.hip, joints.knee
        )
        knee_angle = self._angle_at_vertex(
            joints.hip, joints.knee, joints.ankle
        )

        torso = math.hypot(
            joints.shoulder[0] - joints.hip[0],
            joints.shoulder[1] - joints.hip[1],
        )
        torso = max(torso, 1.0)
        # Image Y grows downward. Positive ⇒ hip below wrists (still hanging).
        bar_clearance = (joints.hip[1] - joints.wrist[1]) / torso
        # Ankle height vs shoulders, torso-normalised (positive ⇒ feet below).
        feet_drop = (joints.ankle[1] - joints.shoulder[1]) / torso
        phase = self._classify_phase(elbow_angle, bar_clearance, feet_drop)

        return MuscleUpState(
            phase=phase,
            elbow_angle=elbow_angle,
            hip_angle=hip_angle,
            knee_angle=knee_angle,
            shoulder_angle=shoulder_angle,
            bar_clearance=bar_clearance,
            joints=joints,
            valid=True,
        )

    @staticmethod
    def _classify_phase(elbow: float, clearance: float, feet_drop: float) -> str:
        """
        Elbow bend + hip-vs-wrist height → phase.

        Clearance / feet_drop are torso-normalised so side / front / 3/4
        cameras that see different absolute sizes still land in the same
        buckets.

        A handstand looks a lot like “hips above wrists + straight elbows”
        to a naive muscle-up classifier — that used to become LOCKOUT. Real
        muscle-ups keep the feet below the shoulders; inverted poses go to
        IDLE instead of a fake lockout.
        """
        # Feet clearly above the shoulders ⇒ inverted (handstand etc.)
        if feet_drop < -0.25:
            return "idle"

        above_bar = clearance <= 0.15

        if above_bar:
            # Support lockout still has legs hanging / standing under the bar,
            # never a full inversion.
            if feet_drop < 0.15:
                return "idle"
            if elbow >= 155.0:
                return "lockout"
            return "dip"

        if elbow >= 150.0:
            return "hang"
        if clearance <= 0.9 and elbow < 115.0:
            return "transition"
        return "pull"

    def _phase_elbow_color(
        self, elbow: float, phase: str
    ) -> Tuple[int, int, int]:
        if phase == "idle":
            return self.C_IDLE
        target = self.ELBOW_TARGETS.get(phase, 175.0)
        err = abs(elbow - target)
        if err <= 25.0:
            return self.C_GOOD
        if err <= 50.0:
            return self.C_WARN
        return self.C_BAD

    def _leg_color(
        self, hip: float, knee: float, phase: str
    ) -> Tuple[int, int, int]:
        if phase == "idle":
            return self.C_IDLE
        if phase in ("pull", "transition"):
            score = min(hip, knee)
            if score >= 140.0:
                return self.C_GOOD
            if score >= 110.0:
                return self.C_WARN
            return self.C_BAD
        return self._quality_color(min(hip, knee))

    def _render_muscle_up(
        self,
        frame: np.ndarray,
        state: MuscleUpState,
        paused: bool = False,
    ) -> np.ndarray:
        canvas = frame.copy()

        if not state.valid:
            self._draw_no_detection(canvas)
        else:
            j = state.joints
            s = self._overlay_scale(j)
            self._draw_mu_skeleton(canvas, j, state, s)
            self._draw_joints_circles(canvas, j, s)
            self._draw_phase_badge(canvas, state.phase)

        if paused:
            self._draw_pause_indicator(canvas)

        return canvas

    def _draw_mu_skeleton(
        self,
        canvas: np.ndarray,
        j: JointCoords,
        state: MuscleUpState,
        s: float,
    ) -> None:
        arm_col = self._phase_elbow_color(state.elbow_angle, state.phase)
        torso_col = (
            self.C_IDLE if state.phase == "idle"
            else self._quality_color(state.shoulder_angle)
        )
        leg_col = self._leg_color(state.hip_angle, state.knee_angle, state.phase)

        segments = [
            (j.wrist, j.elbow, arm_col),
            (j.elbow, j.shoulder, arm_col),
            (j.shoulder, j.hip, torso_col),
            (j.hip, j.knee, leg_col),
            (j.knee, j.ankle, leg_col),
        ]
        thickness = max(1, round(self.LINE_THICKNESS * s))
        for a, b, col in segments:
            cv2.line(
                canvas,
                (int(a[0]), int(a[1])),
                (int(b[0]), int(b[1])),
                col, thickness, cv2.LINE_AA,
            )

        self._draw_angle_arc(
            canvas, j.elbow, j.wrist, j.shoulder, arm_col, s
        )

    def _draw_phase_badge(self, canvas: np.ndarray, phase: str) -> None:
        h, w = canvas.shape[:2]
        font_size = max(13, int(w * self.BADGE_FONT_RATIO))
        label = PHASE_LABELS.get(phase, phase.upper())
        # Green for real phases; amber for “this is not a muscle-up”
        dot = (
            (250, 204, 21, 255) if phase == "idle" else (74, 222, 128, 255)
        )

        badge = text_overlay.render_pill(
            label,
            font_size=font_size,
            dot_color=dot,
            min_text_width=int(font_size * 4.5),
        )
        x = (w - badge.shape[1]) // 2
        y = h - badge.shape[0] - max(12, int(h * 0.035))
        text_overlay.blend(canvas, badge, x, y)

    def _process_loop(self) -> None:
        self._WIN_NAME = (
            "Muscle-up Analyzer  [Q quit | F fullscreen | SPACE pause | , . seek]"
        )
        super()._process_loop()
