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


def ensure_ffmpeg() -> tuple[str, str | None]:
    """Locate ffmpeg (or bundled imageio-ffmpeg) and optional ffprobe binary."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg = None
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg not found on PATH. Install FFmpeg first:\n"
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


def _probe_with_ffmpeg_stderr(ffmpeg: str, video_path: Path) -> tuple[int, int, float, float, bool]:
    """Fallback metadata parser using `ffmpeg -i` stderr when ffprobe is unavailable."""
    proc = subprocess.run([ffmpeg, "-i", str(video_path)], capture_output=True, text=True, check=False)
    stderr = proc.stderr or ""

    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if not dur_match:
        raise RuntimeError(f"Could not determine video duration for: {video_path}")
    duration = int(dur_match.group(1)) * 3600 + int(dur_match.group(2)) * 60 + float(dur_match.group(3))

    video_line = next((ln for ln in stderr.splitlines() if "Video:" in ln), "")
    if not video_line:
        raise RuntimeError(f"No video stream found in: {video_path}")

    res_match = re.search(r",\s*(\d{2,5})x(\d{2,5})\b", video_line)
    if not res_match:
        res_match = re.search(r"\b(\d{2,5})x(\d{2,5})\b", video_line)
    width = int(res_match.group(1)) if res_match else 0
    height = int(res_match.group(2)) if res_match else 0

    fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", video_line)
    fps = float(fps_match.group(1)) if fps_match else 30.0

    rot_match = re.search(r"displaymatrix:\s*rotation of\s*(-?\d+(?:\.\d+)?)\s*degrees", stderr)
    if rot_match and int(abs(float(rot_match.group(1)))) in (90, 270):
        width, height = height, width

    has_audio = "Audio:" in stderr
    return width, height, fps if fps > 0 else 30.0, duration, has_audio


def probe_video(
    video_path: Path,
    *,
    title: str | None = None,
    source_url: str | None = None,
    uploader: str | None = None,
    thumbnail_url: str | None = None,
    subtitle_path: Path | None = None,
) -> VideoInfo:
    """Inspect a local video file using ffprobe (or ffmpeg stderr fallback) and return VideoInfo."""
    ffmpeg, ffprobe = ensure_ffmpeg()
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if not ffprobe:
        width, height, fps, duration, has_audio = _probe_with_ffmpeg_stderr(ffmpeg, video_path)
        return VideoInfo(
            path=video_path.resolve(),
            title=title or video_path.stem.replace("_", " ").replace("-", " ").strip() or "Untitled Video",
            duration=duration,
            width=width,
            height=height,
            fps=fps,
            has_audio=has_audio,
            source_url=source_url,
            uploader=uploader,
            thumbnail_url=thumbnail_url,
            subtitle_path=subtitle_path.resolve() if subtitle_path and subtitle_path.exists() else None,
        )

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
    max_height: int = 720,
    on_progress: ProgressCallback | None = None,
) -> VideoInfo:
    """Download a YouTube video (and optionally captions) using yt-dlp."""
    ffmpeg_bin, _ = ensure_ffmpeg()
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
            f"best[height<={max_height}][ext=mp4]/"
            f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
            f"bestvideo[height<={max_height}]+bestaudio/"
            f"best[height<={max_height}]/best"
        ),
        "merge_output_format": "mp4",
        "ffmpeg_location": ffmpeg_bin,
        "outtmpl": str(work_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "retries": 5,
        "fragment_retries": 5,
        "file_access_retries": 3,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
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
        err_text = str(exc)
        if "confirm you" in err_text.lower() and "bot" in err_text.lower():
            raise RuntimeError(
                "YouTube blocked this cloud server with a bot verification check. "
                "Please switch to the 'Upload Video' tab to upload an MP4 directly from your device, "
                "or run the tool locally on your own computer/network where YouTube isn't blocked."
            ) from exc
        raise RuntimeError(
            f"Failed to download YouTube video. Verify the URL is public and accessible. Details: {err_text}"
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
