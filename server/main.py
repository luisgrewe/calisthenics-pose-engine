"""
FastAPI server for the calisthenics pose analyzer.

Run with:
    uvicorn server.main:app --reload --port 8000
"""

from __future__ import annotations

import os
import shutil
import sys
import uuid
from typing import Any, Dict, List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from handstand_analyzer import ffmpeg_available  # noqa: E402

from . import jobs  # noqa: E402

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}

app = FastAPI(title="Calisthenics Pose Engine API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "ffmpeg": ffmpeg_available(),
        "audio_supported": ffmpeg_available(),
    }


def _save_upload(upload: UploadFile) -> tuple[str, str]:
    original = upload.filename or "video"
    ext = os.path.splitext(original)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{ext}'. "
                f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            ),
        )
    path = os.path.join(jobs.UPLOAD_DIR, f"{uuid.uuid4().hex[:12]}{ext}")
    with open(path, "wb") as fh:
        shutil.copyfileobj(upload.file, fh)
    return path, os.path.basename(original)


@app.post("/api/analyze")
async def analyze(
    files: List[UploadFile] = File(...),
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Start one independent handstand analysis job per uploaded file.

    Each clip is exported on its own; the client can download any subset and
    concatenate elsewhere.
    """
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one video")

    saved: List[tuple[str, str]] = []
    try:
        for upload in files:
            saved.append(_save_upload(upload))
    except Exception:
        for path, _name in saved:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass
        raise

    created = jobs.submit_many(saved, target_height=0)
    return {"jobs": [job.to_dict() for job in created]}


@app.get("/api/jobs")
def list_jobs() -> List[Dict[str, Any]]:
    return [job.to_dict() for job in jobs.store.all()]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    job = jobs.store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, Any]:
    job = jobs.store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status not in (jobs.JobStatus.QUEUED, jobs.JobStatus.PROCESSING):
        raise HTTPException(
            status_code=409,
            detail=f"Job cannot be cancelled (status: {job.status.value})"
        )
    jobs.cancel(job_id)
    refreshed = jobs.store.get(job_id)
    return refreshed.to_dict() if refreshed else job.to_dict()


@app.get("/api/jobs/{job_id}/download")
def download(job_id: str, save: bool = False) -> FileResponse:
    """
    Stream the finished video.

    With `save=1` the file is also copied into the user's Downloads folder
    (e.g. ~/Downloads on macOS) under a friendly name, then served from there.
    Without it, the response is for in-browser preview only.
    """
    job = jobs.store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status is not jobs.JobStatus.DONE or not job.output_path:
        raise HTTPException(
            status_code=409,
            detail=f"Job is not finished (status: {job.status.value})"
        )
    if not os.path.exists(job.output_path):
        raise HTTPException(status_code=410, detail="Output file is no longer available")

    base = os.path.splitext(job.source_name)[0] or "clip"
    # Keep downloads filesystem-safe and short
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in base)[:40]
    filename = f"handstand_{safe}_{job.id}.mp4"

    if save:
        dest = os.path.join(jobs.DOWNLOADS_DIR, filename)
        if not os.path.exists(dest):
            shutil.copy2(job.output_path, dest)
        return FileResponse(
            dest,
            media_type="video/mp4",
            filename=filename,
            content_disposition_type="attachment",
        )

    return FileResponse(
        job.output_path,
        media_type="video/mp4",
        filename=filename,
        content_disposition_type="inline",
    )
