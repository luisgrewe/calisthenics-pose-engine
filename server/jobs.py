"""
Background job management for video analysis.

Jobs run on worker threads and report progress into an in-memory store that
the HTTP layer polls. Every Nth rendered frame is also written to disk as a
JPEG so the frontend can show the analysis happening live.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import cv2
import numpy as np

# Import the engine from the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from handstand_analyzer import (  # noqa: E402
    ComparisonAnalyzer,
    ExportCancelled,
    HandstandAnalyzer,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
# Finished videos sit here until the user clicks Download; then they are
# copied into the system Downloads folder. This is scratch storage, not
# the place users look for their files.
RESULT_DIR = os.path.join(UPLOAD_DIR, "results")
DOWNLOADS_DIR = os.path.join(os.path.expanduser("~"), "Downloads")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(DOWNLOADS_DIR, exist_ok=True)

PREVIEW_MAX_WIDTH = 480
PREVIEW_JPEG_QUALITY = 70


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class Job:
    id: str
    mode: str                       # "single" | "compare"
    sources: List[str]
    target_height: int
    status: JobStatus = JobStatus.QUEUED
    current: int = 0
    total: int = 0
    error: Optional[str] = None
    output_path: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    @property
    def progress(self) -> float:
        if self.status is JobStatus.DONE:
            return 100.0
        if not self.total:
            return 0.0
        return min(100.0, 100.0 * self.current / self.total)

    @property
    def eta_seconds(self) -> Optional[float]:
        """Estimated seconds remaining, based on observed throughput."""
        if self.status is not JobStatus.PROCESSING or not self.started_at:
            return None
        if self.current <= 0 or self.total <= 0:
            return None
        elapsed = time.time() - self.started_at
        rate = self.current / elapsed
        if rate <= 0:
            return None
        return max(0.0, (self.total - self.current) / rate)

    def preview_path(self) -> str:
        return os.path.join(UPLOAD_DIR, f"{self.id}_live.jpg")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "mode": self.mode,
            "status": self.status.value,
            "progress": round(self.progress, 1),
            "current": self.current,
            "total": self.total,
            "error": self.error,
            "eta_seconds": self.eta_seconds,
            "has_preview": os.path.exists(self.preview_path()),
            "download_url": (
                f"/api/jobs/{self.id}/download"
                if self.status is JobStatus.DONE else None
            ),
        }


class JobStore:
    """Thread-safe registry of jobs."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, mode: str, sources: List[str], target_height: int) -> Job:
        job = Job(
            id=uuid.uuid4().hex[:12],
            mode=mode,
            sources=sources,
            target_height=target_height,
        )
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def all(self) -> List[Job]:
        with self._lock:
            return sorted(
                self._jobs.values(), key=lambda j: j.created_at, reverse=True
            )


store = JobStore()


def _write_preview(job: Job, frame: np.ndarray) -> None:
    """
    Save a downscaled JPEG of the current frame.

    Written to a temp path then renamed, so the HTTP layer never serves a
    partially written file.
    """
    h, w = frame.shape[:2]
    if w > PREVIEW_MAX_WIDTH:
        scale = PREVIEW_MAX_WIDTH / w
        frame = cv2.resize(
            frame, (PREVIEW_MAX_WIDTH, max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    # Encode in memory: cv2.imwrite picks its codec from the file extension,
    # which rules out writing to a '.tmp' path first.
    ok, buf = cv2.imencode(
        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_JPEG_QUALITY]
    )
    if not ok:
        return

    final = job.preview_path()
    tmp = final + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(buf.tobytes())
    os.replace(tmp, final)


def _cleanup_scratch(job: Job, output_path: Optional[str] = None) -> None:
    paths = [*job.sources, job.preview_path()]
    if output_path:
        paths.append(output_path)
    for path in paths:
        try:
            os.remove(path)
        except OSError:
            pass


def _run_job(job: Job) -> None:
    job.status = JobStatus.PROCESSING
    job.started_at = time.time()
    output_path = os.path.join(RESULT_DIR, f"{job.id}.mp4")

    def progress(current: int, total: int, frame: Optional[np.ndarray]) -> None:
        job.current = current
        job.total = total
        if frame is not None:
            try:
                _write_preview(job, frame)
            except Exception:
                pass  # a failed preview must never abort the export

    try:
        if job.mode == "compare":
            analyzer = ComparisonAnalyzer(job.sources[0], job.sources[1])
        else:
            analyzer = HandstandAnalyzer(job.sources[0])

        analyzer.export(
            output_path,
            job.target_height,
            progress,
            cancel_check=job.cancel_event.is_set,
        )

        if job.cancel_event.is_set():
            # Cancel landed after the last frame but before we marked done
            job.status = JobStatus.CANCELLED
            _cleanup_scratch(job, output_path)
        else:
            job.output_path = output_path
            job.status = JobStatus.DONE
            _cleanup_scratch(job)
    except ExportCancelled:
        job.status = JobStatus.CANCELLED
        _cleanup_scratch(job, output_path)
    except Exception as exc:
        job.error = f"{type(exc).__name__}: {exc}"
        job.status = JobStatus.ERROR
        _cleanup_scratch(job, output_path)
    finally:
        job.finished_at = time.time()


def submit(mode: str, sources: List[str], target_height: int) -> Job:
    """Create a job and start processing it on a daemon thread."""
    job = store.create(mode, sources, target_height)
    threading.Thread(target=_run_job, args=(job,), daemon=True).start()
    return job


def cancel(job_id: str) -> Optional[Job]:
    """
    Request cancellation of a queued/processing job.

    Returns the job, or None if it does not exist. Already-finished jobs are
    left unchanged (caller should treat that as a no-op / conflict).
    """
    job = store.get(job_id)
    if job is None:
        return None
    if job.status in (JobStatus.QUEUED, JobStatus.PROCESSING):
        job.cancel_event.set()
        # Queued jobs that never started the worker loop still need a status
        if job.status is JobStatus.QUEUED:
            job.status = JobStatus.CANCELLED
            job.finished_at = time.time()
            _cleanup_scratch(job)
    return job
