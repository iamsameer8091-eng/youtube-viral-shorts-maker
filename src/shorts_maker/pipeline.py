"""End-to-end orchestration pipeline for converting a video into viral vertical Shorts."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .captions import generate_ass_subtitles, generate_srt_subtitles
from .config import ShortsConfig, TranscriptSegment
from .downloader import load_source_video
from .highlight import find_viral_clips
from .renderer import render_short_clip
from .transcriber import load_transcript_json, save_transcript_json, transcribe_video

StageCallback = Callable[[str, str, float], None]
# Arguments: (stage_key, human_message, overall_progress_0_to_1)


def _slugify(value: str, max_len: int = 38) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return slug[:max_len] or "video"


@dataclass
class RenderedShort:
    """Output metadata for one generated vertical Short."""

    index: int
    title: str
    start: float
    end: float
    duration: float
    score: float
    hook_text: str
    reasons: list[str]
    transcript_excerpt: str
    video_file: str
    srt_file: str
    ass_file: str | None
    framing_requested: str
    framing_used: str
    framing_note: str | None
    face_coverage: float
    file_size_bytes: int
    audio_score: float
    hook_score: float
    pacing_score: float
    clarity_score: float


@dataclass
class JobManifest:
    """Complete record of one shorts-generation job saved as manifest.json."""

    job_id: str
    created_at: str
    source: str
    title: str
    uploader: str | None
    thumbnail_url: str | None
    source_duration: float
    source_width: int
    source_height: int
    language: str
    config: dict
    clips: list[RenderedShort]
    job_dir: str


def _emit(cb: StageCallback | None, stage: str, message: str, progress: float) -> None:
    if cb:
        cb(stage, message, max(0.0, min(1.0, progress)))


def run_shorts_pipeline(
    source: str,
    config: ShortsConfig,
    *,
    job_id: str | None = None,
    transcript_override: Path | None = None,
    preloaded_segments: list[TranscriptSegment] | None = None,
    on_progress: StageCallback | None = None,
) -> JobManifest:
    """Run download -> transcribe -> highlight detect -> reframe & render end to end."""
    job_id = job_id or f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    job_dir = (config.output_dir / job_id).resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="shorts_maker_"))

    try:
        # 1. Acquire source video (0% -> 22%)
        _emit(on_progress, "download", "Preparing source video…", 0.02)
        video = load_source_video(
            source,
            tmp_dir,
            download_subs=config.prefer_youtube_subs,
            language=config.language,
            on_progress=lambda msg, p: _emit(on_progress, "download", msg, 0.02 + p * 0.20),
        )

        # 2. Transcribe video (22% -> 52%)
        if preloaded_segments is not None:
            segments = preloaded_segments
            detected_lang = config.language or "custom"
            _emit(on_progress, "transcribe", f"Using {len(segments)} supplied transcript segments.", 0.52)
        elif transcript_override is not None:
            segments = load_transcript_json(transcript_override)
            detected_lang = config.language or "json"
            _emit(on_progress, "transcribe", f"Loaded {len(segments)} segments from transcript JSON.", 0.52)
        else:
            _emit(on_progress, "transcribe", "Starting speech transcription…", 0.24)
            segments, detected_lang = transcribe_video(
                video.path,
                model_size=config.whisper_model,
                language=config.language,
                total_duration=video.duration,
                subtitle_fallback=video.subtitle_path,
                prefer_subtitle_fallback=config.prefer_youtube_subs,
                on_progress=lambda msg, p: _emit(on_progress, "transcribe", msg, 0.24 + p * 0.28),
            )

        save_transcript_json(segments, job_dir / "transcript.json")

        # 3. Detect viral highlights (52% -> 62%)
        _emit(on_progress, "analyze", "Scanning audio energy and hook density…", 0.53)
        clips = find_viral_clips(
            segments,
            video.duration,
            video_path=video.path,
            max_clips=config.max_clips,
            min_duration=config.min_duration,
            max_duration=config.max_duration,
            on_progress=lambda msg, p: _emit(on_progress, "analyze", msg, 0.53 + p * 0.09),
        )
        if not clips:
            raise RuntimeError("No usable clip windows could be extracted from this video.")

        # 4. Generate captions + render vertical Shorts (62% -> 99%)
        rendered: list[RenderedShort] = []
        n_clips = len(clips)
        for idx, clip in enumerate(clips):
            base_p = 0.62 + (idx / n_clips) * 0.36
            span_p = 0.36 / n_clips
            slug = _slugify(clip.title)
            stem = f"short_{clip.index:02d}_{slug}"
            out_mp4 = job_dir / f"{stem}.mp4"
            out_srt = job_dir / f"{stem}.srt"
            out_ass: Path | None = None

            _emit(
                on_progress,
                "render",
                f"Preparing Short {clip.index}/{n_clips}: {clip.title}",
                base_p,
            )

            generate_srt_subtitles(segments, clip.start, clip.end, out_srt)
            if config.captions_enabled and segments:
                out_ass = job_dir / f"{stem}.ass"
                generate_ass_subtitles(
                    segments,
                    clip.start,
                    clip.end,
                    out_ass,
                    style_name=config.caption_style,
                    play_res_x=config.target_width,
                    play_res_y=config.target_height,
                )

            used_mode, fallback_reason, face_cov = render_short_clip(
                video,
                clip,
                out_mp4,
                ass_path=out_ass,
                config=config,
                on_progress=lambda msg, p, bp=base_p, sp=span_p: _emit(
                    on_progress, "render", msg, bp + p * sp
                ),
            )

            rendered.append(
                RenderedShort(
                    index=clip.index,
                    title=clip.title,
                    start=clip.start,
                    end=clip.end,
                    duration=round(clip.duration, 2),
                    score=clip.score,
                    hook_text=clip.hook_text,
                    reasons=clip.reasons,
                    transcript_excerpt=clip.transcript_excerpt,
                    video_file=out_mp4.name,
                    srt_file=out_srt.name,
                    ass_file=out_ass.name if out_ass else None,
                    framing_requested=config.framing,
                    framing_used=used_mode,
                    framing_note=fallback_reason,
                    face_coverage=face_cov,
                    file_size_bytes=out_mp4.stat().st_size if out_mp4.exists() else 0,
                    audio_score=clip.audio_score,
                    hook_score=clip.hook_score,
                    pacing_score=clip.pacing_score,
                    clarity_score=clip.clarity_score,
                )
            )

        if config.keep_source_video and video.path.parent == tmp_dir:
            dest_src = job_dir / f"source{video.path.suffix}"
            shutil.copy2(video.path, dest_src)

        cfg_dict = asdict(config)
        cfg_dict["output_dir"] = str(config.output_dir)

        manifest = JobManifest(
            job_id=job_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            source=source,
            title=video.title,
            uploader=video.uploader,
            thumbnail_url=video.thumbnail_url,
            source_duration=round(video.duration, 2),
            source_width=video.width,
            source_height=video.height,
            language=detected_lang,
            config=cfg_dict,
            clips=rendered,
            job_dir=str(job_dir),
        )

        manifest_path = job_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(asdict(manifest), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        _emit(on_progress, "done", f"Done! Generated {len(rendered)} vertical Short(s).", 1.0)
        return manifest
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
