"""
FastAPI server for the handstand analyzer.

Run with:
    uvicorn server.main:app --reload --port 8000
"""

from __future__ import annotations

import os
import shutil
import sys
import uuid
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from handstand_analyzer import ffmpeg_available  # noqa: E402

from . import jobs  # noqa: E402

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}

# Single mode scales each frame to this height (0 keeps the source size).
# Compare mode stacks two panels into one 9:16 frame, so the value is the
# height of the whole canvas — 1920 is a 1080x1920 portrait video.
ALLOWED_HEIGHTS = {
    "single": {0, 720, 1080, 1920},
    "compare": {1280, 1920, 2560},
}

app = FastAPI(title="Handstand Analyzer API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "ffmpeg": ffmpeg_available(),
        "audio_supported": ffmpeg_available(),
    }


def _save_upload(upload: UploadFile) -> str:
    ext = os.path.splitext(upload.filename or "")[1].lower()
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
    return path


@app.post("/api/analyze")
async def analyze(
    files: List[UploadFile] = File(...),
    mode: str = Form("single"),
    target_height: int = Form(1080),
) -> dict:
    if mode not in ("single", "compare"):
        raise HTTPException(400, "mode must be 'single' or 'compare'")

    expected = 2 if mode == "compare" else 1
    if len(files) != expected:
        raise HTTPException(
            400, f"mode '{mode}' requires exactly {expected} file(s)"
        )

    allowed = ALLOWED_HEIGHTS[mode]
    if target_height not in allowed:
        raise HTTPException(
            400,
            f"target_height for mode '{mode}' must be one of {sorted(allowed)}",
        )

    saved: List[str] = []
    try:
        for upload in files:
            saved.append(_save_upload(upload))
    except Exception:
        for path in saved:
            try:
                os.remove(path)
            except OSError:
                pass
        raise

    job = jobs.submit(mode, saved, target_height)
    return job.to_dict()


@app.get("/api/jobs")
def list_jobs() -> list:
    return [job.to_dict() for job in jobs.store.all()]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = jobs.store.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job.to_dict()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = jobs.store.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    if job.status not in (jobs.JobStatus.QUEUED, jobs.JobStatus.PROCESSING):
        raise HTTPException(
            409, f"job cannot be cancelled (status: {job.status.value})"
        )
    jobs.cancel(job_id)
    # Status may still be "processing" until the worker observes the flag
    refreshed = jobs.store.get(job_id)
    return refreshed.to_dict() if refreshed else job.to_dict()


@app.get("/api/jobs/{job_id}/frame")
def get_live_frame(job_id: str) -> Response:
    """Latest rendered frame, for the in-progress preview."""
    job = jobs.store.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")

    path = job.preview_path()
    if not os.path.exists(path):
        raise HTTPException(404, "no preview frame yet")

    with open(path, "rb") as fh:
        data = fh.read()
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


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
        raise HTTPException(404, "job not found")
    if job.status is not jobs.JobStatus.DONE or not job.output_path:
        raise HTTPException(409, f"job is not finished (status: {job.status.value})")
    if not os.path.exists(job.output_path):
        raise HTTPException(410, "output file is no longer available")

    suffix = "comparison" if job.mode == "compare" else "analysis"
    filename = f"handstand_{suffix}_{job.id}.mp4"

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
