"""YouTube video downloading (via yt-dlp) and local video metadata inspection."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from .config import VideoInfo

YOUTUBE_URL_RE = re.compile(
    r"^(https?://)?(www\.|m\.|music\.)?(youtube\.com/(watch\?v=|shorts/|live/|embed/)|youtu\.be/)[A-Za-z0-9_-]{6,}",
    re.IGNORECASE,
)

ProgressCallback = Callable[[str, float], None]


def is_youtube_url(source: str) -> bool:
    """Return True if *source* looks like a YouTube video URL."""
    return bool(YOUTUBE_URL_RE.match(source.strip()))


def ensure_ffmpeg() -> tuple[str, str]:
    """Locate ffmpeg and ffprobe binaries or raise a helpful RuntimeError."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError(
            "FFmpeg / FFprobe not found on PATH. Install FFmpeg first:\n"
            "  Ubuntu/Debian: sudo apt-get install ffmpeg\n"
            "  macOS:         brew install ffmpeg\n"
            "  Windows:       winget install Gyan.FFmpeg"
        )
    return ffmpeg, ffprobe


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den > 0:
                return round(num / den, 3)
        except ValueError:
            return 30.0
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return 30.0


def probe_video(
    video_path: Path,
    *,
    title: str | None = None,
    source_url: str | None = None,
    uploader: str | None = None,
    thumbnail_url: str | None = None,
    subtitle_path: Path | None = None,
) -> VideoInfo:
    """Inspect a local video file using ffprobe and return structured VideoInfo."""
    _, ffprobe = ensure_ffmpeg()
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {result.stderr.strip()}")

    data = json.loads(result.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise RuntimeError(f"No video stream found in: {video_path}")

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)

    # Account for rotation metadata on phone-recorded videos
    rotation = 0
    for sd in video_stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            try:
                rotation = int(abs(float(sd["rotation"])))
            except (TypeError, ValueError):
                pass
    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = int(abs(float(tags["rotate"])))
        except (TypeError, ValueError):
            pass
    if rotation in (90, 270):
        width, height = height, width

    fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
    duration = float(fmt.get("duration") or video_stream.get("duration") or 0.0)
    if duration <= 0:
        raise RuntimeError(f"Could not determine video duration for: {video_path}")

    return VideoInfo(
        path=video_path.resolve(),
        title=title or video_path.stem.replace("_", " ").replace("-", " ").strip() or "Untitled Video",
        duration=duration,
        width=width,
        height=height,
        fps=fps if fps > 0 else 30.0,
        has_audio=audio_stream is not None,
        source_url=source_url,
        uploader=uploader,
        thumbnail_url=thumbnail_url,
        subtitle_path=subtitle_path.resolve() if subtitle_path and subtitle_path.exists() else None,
    )


def _find_downloaded_subtitle(work_dir: Path, video_id: str) -> Path | None:
    """Pick the best downloaded subtitle file (prefer manual English/Hindi VTT/SRT)."""
    candidates = sorted(work_dir.glob(f"{video_id}*.vtt")) + sorted(work_dir.glob(f"{video_id}*.srt"))
    if not candidates:
        return None
    # Prefer English, then Hindi, then first available
    for token in (".en.", ".en-orig.", ".en-US.", ".hi.", ".hi-IN."):
        for path in candidates:
            if token in path.name:
                return path
    return candidates[0]


def download_youtube_video(
    url: str,
    work_dir: Path,
    *,
    download_subs: bool = True,
    language: str | None = None,
    max_height: int = 1080,
    on_progress: ProgressCallback | None = None,
) -> VideoInfo:
    """Download a YouTube video (and optionally captions) using yt-dlp."""
    ensure_ffmpeg()
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed. Run: pip install yt-dlp") from exc

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if on_progress:
        on_progress("Fetching YouTube video info…", 0.05)

    def _hook(d: dict) -> None:
        if not on_progress:
            return
        status = d.get("status")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            pct = (downloaded / total) if total > 0 else 0.0
            speed = d.get("speed")
            speed_str = f" ({speed / (1024 * 1024):.1f} MB/s)" if speed else ""
            on_progress(f"Downloading video… {int(pct * 100)}%{speed_str}", 0.08 + pct * 0.85)
        elif status == "finished":
            on_progress("Merging audio & video streams…", 0.96)

    sub_langs = [language] if language else ["en", "hi", "en-orig"]

    ydl_opts: dict = {
        "format": (
            f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
            f"bestvideo[height<={max_height}]+bestaudio/"
            f"best[height<={max_height}][ext=mp4]/best"
        ),
        "merge_output_format": "mp4",
        "outtmpl": str(work_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_hook],
    }

    if download_subs:
        ydl_opts.update(
            {
                "writesubtitles": True,
                "writeautomaticsub": True,
                "subtitleslangs": sub_langs,
                "subtitlesformat": "vtt/srt/best",
            }
        )

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url.strip(), download=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download YouTube video. Verify the URL is public and accessible. Details: {exc}"
        ) from exc

    video_id = str(info.get("id") or "video")
    expected_mp4 = work_dir / f"{video_id}.mp4"
    if not expected_mp4.exists():
        # Fall back to any video file created in work_dir matching video_id
        matches = [
            p
            for p in work_dir.glob(f"{video_id}.*")
            if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov")
        ]
        if not matches:
            raise RuntimeError("yt-dlp completed but no output video file was found.")
        expected_mp4 = matches[0]

    sub_path = _find_downloaded_subtitle(work_dir, video_id) if download_subs else None

    if on_progress:
        on_progress("Download complete.", 1.0)

    return probe_video(
        expected_mp4,
        title=info.get("title"),
        source_url=info.get("webpage_url") or url.strip(),
        uploader=info.get("uploader") or info.get("channel"),
        thumbnail_url=info.get("thumbnail"),
        subtitle_path=sub_path,
    )


def load_source_video(
    source: str,
    work_dir: Path,
    *,
    download_subs: bool = True,
    language: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> VideoInfo:
    """Load a video from either a YouTube URL or a local file path."""
    cleaned = source.strip()
    if is_youtube_url(cleaned):
        return download_youtube_video(
            cleaned,
            work_dir,
            download_subs=download_subs,
            language=language,
            on_progress=on_progress,
        )

    local_path = Path(cleaned).expanduser()
    if not local_path.exists():
        raise FileNotFoundError(
            f"Source is neither a valid YouTube URL nor an existing local file: {cleaned}"
        )
    if on_progress:
        on_progress("Reading local video metadata…", 1.0)
    return probe_video(local_path)
