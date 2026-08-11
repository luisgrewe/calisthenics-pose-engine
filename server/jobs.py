"""
Background job management for video analysis.

Jobs run on a single worker thread (queued FIFO) and report progress into an
in-memory store that the HTTP layer polls. Each uploaded clip is its own job —
no stacked comparison. The UI shows progress only; the finished export is the
video users watch.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

# Import the engine from the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from handstand_analyzer import ExportCancelled, HandstandAnalyzer  # noqa: E402
from muscle_up_analyzer import MuscleUpAnalyzer  # noqa: E402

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

EXERCISES = ("handstand", "muscleup")


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class Job:
    id: str
    exercise: str                   # "handstand" | "muscleup"
    source_name: str                # original upload filename for the UI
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

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "exercise": self.exercise,
            "source_name": self.source_name,
            "status": self.status.value,
            "progress": round(self.progress, 1),
            "current": self.current,
            "total": self.total,
            "error": self.error,
            "eta_seconds": self.eta_seconds,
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

    def create(
        self,
        exercise: str,
        sources: List[str],
        target_height: int,
        source_name: str,
    ) -> Job:
        job = Job(
            id=uuid.uuid4().hex[:12],
            exercise=exercise,
            source_name=source_name,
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

# Single worker so MediaPipe / ffmpeg do not thrash when many clips are queued.
_job_queue: queue.Queue[Optional[Job]] = queue.Queue()
_worker_lock = threading.Lock()
_worker_started = False


def _ensure_worker() -> None:
    global _worker_started
    with _worker_lock:
        if _worker_started:
            return
        thread = threading.Thread(target=_worker_loop, daemon=True)
        thread.start()
        _worker_started = True


def _worker_loop() -> None:
    while True:
        job = _job_queue.get()
        try:
            if job is None:
                continue
            if job.cancel_event.is_set() or job.status is JobStatus.CANCELLED:
                continue
            _run_job(job)
        finally:
            _job_queue.task_done()


def _cleanup_scratch(job: Job, output_path: Optional[str] = None) -> None:
    paths = list(job.sources)
    if output_path:
        paths.append(output_path)
    for path in paths:
        try:
            os.remove(path)
        except OSError:
            pass


def _make_analyzer(job: Job):
    path = job.sources[0]
    if job.exercise == "muscleup":
        return MuscleUpAnalyzer(path)
    return HandstandAnalyzer(path)


def _run_job(job: Job) -> None:
    if job.cancel_event.is_set():
        job.status = JobStatus.CANCELLED
        job.finished_at = time.time()
        _cleanup_scratch(job)
        return

    job.status = JobStatus.PROCESSING
    job.started_at = time.time()
    output_path = os.path.join(RESULT_DIR, f"{job.id}.mp4")

    def progress(current: int, total: int, _frame=None) -> None:
        job.current = current
        job.total = total

    try:
        analyzer = _make_analyzer(job)
        analyzer.export(
            output_path,
            job.target_height,
            progress,
            cancel_check=job.cancel_event.is_set,
        )

        if job.cancel_event.is_set():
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


def submit(
    exercise: str,
    source_path: str,
    source_name: str,
    target_height: int = 0,
) -> Job:
    """Create a job and enqueue it on the shared worker."""
    if exercise not in EXERCISES:
        raise ValueError(f"unknown exercise: {exercise}")
    _ensure_worker()
    job = store.create(exercise, [source_path], target_height, source_name)
    _job_queue.put(job)
    return job


def submit_many(
    exercise: str,
    items: List[tuple],
    target_height: int = 0,
) -> List[Job]:
    """
    Enqueue one job per (path, original_filename) pair.
    Processed FIFO on the shared worker.
    """
    return [
        submit(exercise, path, name, target_height)
        for path, name in items
    ]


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
        if job.status is JobStatus.QUEUED:
            job.status = JobStatus.CANCELLED
            job.finished_at = time.time()
            _cleanup_scratch(job)
    return job


def cancel_many(job_ids: List[str]) -> List[Job]:
    out: List[Job] = []
    for job_id in job_ids:
        job = cancel(job_id)
        if job is not None:
            out.append(job)
    return out
