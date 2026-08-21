"""
Background job management for video analysis.

Jobs run on a single worker thread (queued FIFO) and report progress into an
in-memory store that the HTTP layer polls. Each uploaded clip is its own job —
no stacked comparison. The UI shows progress only; the finished export is the
video users watch.
"""

from __future__ import annotations

import logging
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

logger = logging.getLogger("calisthenics_engine.jobs")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
# Finished videos sit here until the user clicks Download; then they are
# copied into the system Downloads folder. This is scratch storage, not
# the place users look for their files.
RESULT_DIR = os.path.join(UPLOAD_DIR, "results")
DOWNLOADS_DIR = os.path.join(os.path.expanduser("~"), "Downloads")
MAX_STORED_JOBS = 200

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(DOWNLOADS_DIR, exist_ok=True)


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class Job:
    id: str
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
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def progress(self) -> float:
        with self._lock:
            if self.status is JobStatus.DONE:
                return 100.0
            if not self.total:
                return 0.0
            return min(100.0, 100.0 * self.current / self.total)

    @property
    def eta_seconds(self) -> Optional[float]:
        """Estimated seconds remaining, based on observed throughput."""
        with self._lock:
            if self.status is not JobStatus.PROCESSING or not self.started_at:
                return None
            if self.current <= 0 or self.total <= 0:
                return None
            elapsed = time.time() - self.started_at
            if elapsed <= 0:
                return None
            rate = self.current / elapsed
            if rate <= 0:
                return None
            return max(0.0, (self.total - self.current) / rate)

    def set_progress(self, current: int, total: int) -> None:
        with self._lock:
            self.current = current
            self.total = total

    def to_dict(self) -> dict:
        with self._lock:
            current = self.current
            total = self.total
            status = self.status
            error = self.error
            started_at = self.started_at

        if status is JobStatus.DONE:
            prog = 100.0
        elif not total:
            prog = 0.0
        else:
            prog = min(100.0, 100.0 * current / total)

        eta = None
        if status is JobStatus.PROCESSING and started_at and current > 0 and total > 0:
            elapsed = time.time() - started_at
            if elapsed > 0:
                rate = current / elapsed
                if rate > 0:
                    eta = max(0.0, (total - current) / rate)

        return {
            "id": self.id,
            "source_name": self.source_name,
            "status": status.value,
            "progress": round(prog, 1),
            "current": current,
            "total": total,
            "error": error,
            "eta_seconds": eta,
            "download_url": (
                f"/api/jobs/{self.id}/download"
                if status is JobStatus.DONE else None
            ),
        }


class JobStore:
    """Thread-safe registry of jobs with automatic old job pruning."""

    def __init__(self, max_jobs: int = MAX_STORED_JOBS) -> None:
        self._jobs: Dict[str, Job] = {}
        self._max_jobs = max_jobs
        self._lock = threading.Lock()

    def create(
        self,
        sources: List[str],
        target_height: int,
        source_name: str,
    ) -> Job:
        job = Job(
            id=uuid.uuid4().hex[:12],
            source_name=source_name,
            sources=sources,
            target_height=target_height,
        )
        with self._lock:
            self._jobs[job.id] = job
            self._prune_if_needed()
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def all(self) -> List[Job]:
        with self._lock:
            return sorted(
                self._jobs.values(), key=lambda j: j.created_at, reverse=True
            )

    def _prune_if_needed(self) -> None:
        if len(self._jobs) <= self._max_jobs:
            return
        # Find finished / terminal jobs sorted oldest first
        terminal = [
            j for j in self._jobs.values()
            if j.status in (JobStatus.DONE, JobStatus.ERROR, JobStatus.CANCELLED)
        ]
        terminal.sort(key=lambda j: j.created_at)
        excess = len(self._jobs) - self._max_jobs
        for j in terminal[:excess]:
            self._jobs.pop(j.id, None)
            _cleanup_scratch(j, j.output_path)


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
        thread = threading.Thread(target=_worker_loop, daemon=True, name="JobWorker")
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
        except Exception:
            logger.exception("Unexpected error in worker loop for job %s", getattr(job, 'id', 'unknown'))
        finally:
            _job_queue.task_done()


def _cleanup_scratch(job: Job, output_path: Optional[str] = None) -> None:
    paths = list(job.sources)
    if output_path:
        paths.append(output_path)
    for path in paths:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass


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
        job.set_progress(current, total)

    try:
        analyzer = HandstandAnalyzer(job.sources[0])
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
        logger.exception("Failed processing job %s", job.id)
        job.error = f"{type(exc).__name__}: {exc}"
        job.status = JobStatus.ERROR
        _cleanup_scratch(job, output_path)
    finally:
        job.finished_at = time.time()


def submit(
    source_path: str,
    source_name: str,
    target_height: int = 0,
) -> Job:
    """Create a job and enqueue it on the shared worker."""
    _ensure_worker()
    job = store.create([source_path], target_height, source_name)
    _job_queue.put(job)
    return job


def submit_many(
    items: List[tuple[str, str]],
    target_height: int = 0,
) -> List[Job]:
    """
    Enqueue one job per (path, original_filename) pair.
    Processed FIFO on the shared worker.
    """
    return [
        submit(path, name, target_height)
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
