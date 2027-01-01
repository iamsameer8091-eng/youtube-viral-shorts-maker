"""FastAPI backend serving the Viral Shorts Studio web UI and job API."""

from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..config import CAPTION_PRESETS, CaptionStyleName, FramingMode, ShortsConfig, WhisperModelSize
from ..downloader import is_youtube_url
from ..pipeline import run_shorts_pipeline

STATIC_DIR = Path(__file__).parent / "static"


class JobCreateRequest(BaseModel):
    youtube_url: str
    max_clips: int = Field(default=3, ge=1, le=10)
    min_duration: float = Field(default=15.0, ge=5.0, le=55.0)
    max_duration: float = Field(default=58.0, ge=10.0, le=120.0)
    framing: FramingMode = "smart_face"
    caption_style: CaptionStyleName = "viral_pop"
    captions_enabled: bool = True
    whisper_model: WhisperModelSize = "base"
    language: str | None = None
    prefer_youtube_subs: bool = True
    normalize_audio: bool = True


def _check_env_status() -> dict[str, Any]:
    def _has_mod(name: str) -> bool:
        try:
            __import__(name)
            return True
        except ImportError:
            return False

    has_ffmpeg = shutil.which("ffmpeg") is not None
    if not has_ffmpeg and _has_mod("imageio_ffmpeg"):
        has_ffmpeg = True

    return {
        "version": __version__,
        "ffmpeg": has_ffmpeg,
        "ffprobe": shutil.which("ffprobe") is not None,
        "yt_dlp": _has_mod("yt_dlp"),
        "faster_whisper": _has_mod("faster_whisper"),
        "opencv": _has_mod("cv2"),
    }


def _safe_filename(name: str) -> str:
    return Path(name).name.replace("..", "")


def create_app(output_dir: Path | None = None, uploads_dir: Path | None = None) -> FastAPI:
    import os

    default_out = Path(os.environ.get("SHORTS_OUTPUT_DIR", "outputs"))
    out_root = (output_dir or default_out).resolve()
    up_root = (uploads_dir or out_root / "_uploads").resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    up_root.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title="YouTube Viral Shorts Maker",
        version=__version__,
        description="Free local YouTube to vertical 9:16 shorts generator with animated captions.",
    )

    jobs_lock = threading.Lock()
    jobs: dict[str, dict[str, Any]] = {}

    def _update_job(job_id: str, **fields: Any) -> None:
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id].update(fields)

    def _load_manifest_from_disk(job_id: str) -> dict[str, Any] | None:
        manifest_file = out_root / _safe_filename(job_id) / "manifest.json"
        if not manifest_file.exists():
            return None
        try:
            return json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _run_background_job(
        job_id: str,
        source: str,
        config: ShortsConfig,
        *,
        cleanup_upload: Path | None = None,
    ) -> None:
        started = time.monotonic()
        try:
            manifest = run_shorts_pipeline(
                source,
                config,
                job_id=job_id,
                on_progress=lambda stage, msg, pct: _update_job(
                    job_id,
                    status="completed" if stage == "done" else "running",
                    stage=stage,
                    message=msg,
                    progress=round(pct, 4),
                    elapsed_seconds=round(time.monotonic() - started, 1),
                ),
            )
            _update_job(
                job_id,
                status="completed",
                stage="done",
                message=f"Generated {len(manifest.clips)} vertical Short(s).",
                progress=1.0,
                elapsed_seconds=round(time.monotonic() - started, 1),
                manifest=asdict(manifest),
                error=None,
            )
        except Exception as exc:
            _update_job(
                job_id,
                status="failed",
                stage="error",
                message=str(exc),
                error=str(exc),
                elapsed_seconds=round(time.monotonic() - started, 1),
            )
        finally:
            if cleanup_upload and cleanup_upload.exists():
                cleanup_upload.unlink(missing_ok=True)

    def _enqueue(source: str, config: ShortsConfig, source_label: str, cleanup_upload: Path | None = None) -> dict[str, Any]:
        job_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        record: dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "message": "Queued for processing…",
            "progress": 0.0,
            "elapsed_seconds": 0.0,
            "source_label": source_label,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "error": None,
            "manifest": None,
        }
        with jobs_lock:
            jobs[job_id] = record

        worker = threading.Thread(
            target=_run_background_job,
            args=(job_id, source, config),
            kwargs={"cleanup_upload": cleanup_upload},
            daemon=True,
        )
        worker.start()
        return record

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        env = _check_env_status()
        ready = env["ffmpeg"] and env["yt_dlp"]
        mode = "full" if (env["faster_whisper"] and env["opencv"]) else "cloud-lite"
        return {"status": "ok" if ready else "degraded", "ready": ready, "mode": mode, "dependencies": env}

    @app.get("/api/presets")
    def presets() -> dict[str, Any]:
        return {
            "caption_styles": [asdict(p) for p in CAPTION_PRESETS.values()],
            "framing_modes": [
                {
                    "id": "smart_face",
                    "label": "Smart Face Track",
                    "description": "OpenCV tracks the active speaker smoothly inside a 9:16 frame (auto-falls back to Blur BG if no face).",
                },
                {
                    "id": "blur_bg",
                    "label": "Blur Background",
                    "description": "Shows the full landscape frame over a cinematic blurred vertical backdrop.",
                },
                {
                    "id": "center",
                    "label": "Center Crop",
                    "description": "Crisp fast 9:16 crop centered on the frame.",
                },
            ],
            "whisper_models": ["tiny", "base", "small", "medium", "large-v3"],
        }

    @app.post("/api/jobs/url")
    def create_url_job(req: JobCreateRequest) -> JSONResponse:
        if not is_youtube_url(req.youtube_url):
            raise HTTPException(
                status_code=400,
                detail="Please enter a valid YouTube video URL (youtube.com/watch?v=... or youtu.be/...).",
            )
        if req.max_duration < req.min_duration:
            raise HTTPException(status_code=400, detail="max_duration must be >= min_duration.")
        config = ShortsConfig(
            output_dir=out_root,
            max_clips=req.max_clips,
            min_duration=req.min_duration,
            max_duration=req.max_duration,
            framing=req.framing,
            caption_style=req.caption_style,
            captions_enabled=req.captions_enabled,
            whisper_model=req.whisper_model,
            language=req.language or None,
            prefer_youtube_subs=req.prefer_youtube_subs,
            normalize_audio=req.normalize_audio,
        )
        record = _enqueue(req.youtube_url.strip(), config, source_label=req.youtube_url.strip())
        return JSONResponse(status_code=202, content=record)

    @app.post("/api/jobs/upload")
    async def create_upload_job(
        file: UploadFile = File(...),
        max_clips: int = Form(3),
        min_duration: float = Form(15.0),
        max_duration: float = Form(58.0),
        framing: FramingMode = Form("smart_face"),
        caption_style: CaptionStyleName = Form("viral_pop"),
        captions_enabled: bool = Form(True),
        whisper_model: WhisperModelSize = Form("base"),
        language: str = Form(""),
        normalize_audio: bool = Form(True),
    ) -> JSONResponse:
        filename = _safe_filename(file.filename or "upload.mp4")
        ext = Path(filename).suffix.lower()
        if ext not in (".mp4", ".mov", ".mkv", ".webm", ".m4v"):
            raise HTTPException(
                status_code=400,
                detail="Unsupported video format. Please upload .mp4, .mov, .mkv, or .webm.",
            )
        if max_duration < min_duration:
            raise HTTPException(status_code=400, detail="max_duration must be >= min_duration.")

        saved_path = up_root / f"{uuid.uuid4().hex[:10]}_{filename}"
        with saved_path.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)

        config = ShortsConfig(
            output_dir=out_root,
            max_clips=max(1, min(10, max_clips)),
            min_duration=max(5.0, min_duration),
            max_duration=max(min_duration, max_duration),
            framing=framing,
            caption_style=caption_style,
            captions_enabled=captions_enabled,
            whisper_model=whisper_model,
            language=language.strip() or None,
            prefer_youtube_subs=False,
            normalize_audio=normalize_audio,
        )
        record = _enqueue(str(saved_path), config, source_label=filename, cleanup_upload=saved_path)
        return JSONResponse(status_code=202, content=record)

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        combined: dict[str, dict[str, Any]] = {}
        # Persisted completed jobs from output directory
        for child in sorted(out_root.iterdir(), reverse=True):
            if not child.is_dir() or child.name.startswith("_"):
                continue
            manifest = _load_manifest_from_disk(child.name)
            if manifest:
                combined[child.name] = {
                    "job_id": child.name,
                    "status": "completed",
                    "stage": "done",
                    "message": f"Generated {len(manifest.get('clips', []))} Short(s).",
                    "progress": 1.0,
                    "source_label": manifest.get("title", child.name),
                    "created_at": manifest.get("created_at", ""),
                    "manifest": manifest,
                    "error": None,
                }
        # Overlay active / failed in-memory jobs
        with jobs_lock:
            for jid, rec in jobs.items():
                combined[jid] = dict(rec)

        ordered = sorted(combined.values(), key=lambda j: j.get("created_at", ""), reverse=True)
        return {"jobs": ordered[:30]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        safe_id = _safe_filename(job_id)
        with jobs_lock:
            if safe_id in jobs:
                return dict(jobs[safe_id])
        manifest = _load_manifest_from_disk(safe_id)
        if manifest:
            return {
                "job_id": safe_id,
                "status": "completed",
                "stage": "done",
                "progress": 1.0,
                "source_label": manifest.get("title", safe_id),
                "created_at": manifest.get("created_at", ""),
                "manifest": manifest,
                "error": None,
            }
        raise HTTPException(status_code=404, detail="Job not found.")

    @app.get("/api/jobs/{job_id}/files/{filename}")
    def get_job_file(job_id: str, filename: str, download: bool = False) -> FileResponse:
        safe_id = _safe_filename(job_id)
        safe_name = _safe_filename(filename)
        target = (out_root / safe_id / safe_name).resolve()
        if not target.is_file() or out_root not in target.parents:
            raise HTTPException(status_code=404, detail="File not found.")
        media_type = "video/mp4" if target.suffix.lower() == ".mp4" else "application/octet-stream"
        if target.suffix.lower() == ".srt":
            media_type = "text/plain; charset=utf-8"
        elif target.suffix.lower() == ".json":
            media_type = "application/json"
        headers = {"Content-Disposition": f'attachment; filename="{safe_name}"'} if download else {}
        return FileResponse(target, media_type=media_type, headers=headers)

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, Any]:
        safe_id = _safe_filename(job_id)
        with jobs_lock:
            jobs.pop(safe_id, None)
        target_dir = (out_root / safe_id).resolve()
        if target_dir.is_dir() and out_root in target_dir.parents:
            shutil.rmtree(target_dir, ignore_errors=True)
            return {"deleted": safe_id}
        raise HTTPException(status_code=404, detail="Job not found.")

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
