"""Command-line interface for YouTube Viral Shorts Maker."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from . import __version__
from .config import CAPTION_PRESETS, ShortsConfig
from .pipeline import run_shorts_pipeline


def _check_dependency(label: str, ok: bool, hint: str = "") -> bool:
    status = "OK" if ok else "MISSING"
    suffix = f" ({hint})" if hint else ""
    print(f"  [{status:7s}] {label}{suffix}")
    return ok


def _cmd_doctor(_: argparse.Namespace) -> int:
    print(f"youtube-viral-shorts-maker v{__version__} — Environment Check\n")
    all_ok = True
    all_ok &= _check_dependency("ffmpeg", shutil.which("ffmpeg") is not None, "install via apt/brew/winget")
    all_ok &= _check_dependency("ffprobe", shutil.which("ffprobe") is not None, "bundled with ffmpeg")

    for mod_name, pip_name in [
        ("yt_dlp", "yt-dlp"),
        ("faster_whisper", "faster-whisper"),
        ("cv2", "opencv-python-headless"),
        ("numpy", "numpy"),
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
    ]:
        try:
            __import__(mod_name)
            _check_dependency(pip_name, True)
        except ImportError:
            all_ok &= _check_dependency(pip_name, False, f"pip install {pip_name}")

    print()
    if all_ok:
        print("All checks passed! Ready to generate viral Shorts.")
        return 0
    print("Some dependencies are missing. Run: pip install -r requirements.txt")
    return 1


def _cmd_make(args: argparse.Namespace) -> int:
    config = ShortsConfig(
        output_dir=Path(args.output),
        max_clips=args.clips,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        framing=args.framing,
        caption_style=args.style,
        captions_enabled=not args.no_captions,
        whisper_model=args.model,
        language=args.language,
        prefer_youtube_subs=not args.force_whisper,
        normalize_audio=not args.no_loudnorm,
        keep_source_video=args.keep_source,
        ffmpeg_preset=args.preset,
    )

    last_line_len = 0

    def _progress(stage: str, message: str, pct: float) -> None:
        nonlocal last_line_len
        cols = shutil.get_terminal_size((80, 24)).columns
        if cols < 64:
            line = f"{int(pct * 100):3d}% | {stage}: {message}"
        else:
            bar_w = 18
            filled = int(round(pct * bar_w))
            bar = "#" * filled + "-" * (bar_w - filled)
            line = f"[{bar}] {int(pct * 100):3d}% | {stage:<10s} | {message}"
        max_w = max(20, cols - 1)
        if len(line) > max_w:
            line = line[: max_w - 1] + "…"
        pad = max(0, last_line_len - len(line))
        sys.stdout.write(f"\r{line}{' ' * pad}")
        sys.stdout.flush()
        last_line_len = len(line)
        if stage == "done":
            sys.stdout.write("\n")

    print(f"Generating up to {config.max_clips} Short(s) from: {args.source}\n")
    try:
        manifest = run_shorts_pipeline(
            args.source,
            config,
            transcript_override=Path(args.transcript) if args.transcript else None,
            on_progress=_progress,
        )
    except Exception as exc:
        sys.stdout.write("\n")
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"\nSource: {manifest.title} ({manifest.source_duration:.1f}s)")
    print(f"Saved to: {manifest.job_dir}\n")
    for clip in manifest.clips:
        note = f"  [{clip.framing_note}]" if clip.framing_note else ""
        print(
            f"  #{clip.index}  Score {clip.score:4.1f}/100 | "
            f"{clip.start:5.1f}s -> {clip.end:5.1f}s ({clip.duration:4.1f}s) | "
            f"{clip.framing_used}{note}\n"
            f"      Title: {clip.title}\n"
            f"      File:  {clip.video_file}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .web.app import create_app

    app = create_app(output_dir=Path(args.output))
    print(f"Starting YouTube Viral Shorts Studio at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="viral-shorts",
        description="Free local YouTube to vertical 9:16 viral Shorts generator with animated captions.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # make
    p_make = sub.add_parser("make", help="Generate viral vertical Shorts from a YouTube URL or local video.")
    p_make.add_argument("source", help="YouTube video URL or path to a local video file (.mp4, .mov, .mkv, .webm)")
    p_make.add_argument("-o", "--output", default="outputs", help="Output directory (default: outputs)")
    p_make.add_argument("-n", "--clips", type=int, default=3, help="Maximum number of Shorts to generate (default: 3)")
    p_make.add_argument("--min-duration", type=float, default=15.0, help="Minimum clip length in seconds (default: 15)")
    p_make.add_argument("--max-duration", type=float, default=58.0, help="Maximum clip length in seconds (default: 58)")
    p_make.add_argument(
        "--framing",
        choices=["smart_face", "blur_bg", "center"],
        default="smart_face",
        help="Vertical 9:16 reframing strategy (default: smart_face)",
    )
    p_make.add_argument(
        "--style",
        choices=list(CAPTION_PRESETS.keys()),
        default="viral_pop",
        help="Animated caption style preset (default: viral_pop)",
    )
    p_make.add_argument("--no-captions", action="store_true", help="Disable burned-in captions")
    p_make.add_argument(
        "--model",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        default="base",
        help="Local faster-whisper model size (default: base)",
    )
    p_make.add_argument("--language", default=None, help="Spoken language code (e.g. en, hi). Auto-detect if omitted")
    p_make.add_argument(
        "--force-whisper",
        action="store_true",
        help="Always run faster-whisper instead of reusing YouTube captions",
    )
    p_make.add_argument("--transcript", default=None, help="Optional path to a transcript JSON file")
    p_make.add_argument("--no-loudnorm", action="store_true", help="Skip EBU R128 loudness normalization")
    p_make.add_argument("--keep-source", action="store_true", help="Save a copy of the downloaded source video")
    p_make.add_argument(
        "--preset",
        choices=["ultrafast", "superfast", "veryfast", "fast", "medium"],
        default="veryfast",
        help="FFmpeg x264 speed preset (default: veryfast; use ultrafast on phones)",
    )
    p_make.set_defaults(func=_cmd_make)

    # serve
    p_serve = sub.add_parser("serve", help="Launch the local FastAPI web studio dashboard.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_serve.add_argument("-o", "--output", default="outputs", help="Outputs directory (default: outputs)")
    p_serve.add_argument("--log-level", default="info", help="Uvicorn log level (default: info)")
    p_serve.set_defaults(func=_cmd_serve)

    # doctor
    p_doc = sub.add_parser("doctor", help="Verify FFmpeg and Python dependencies are installed.")
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
