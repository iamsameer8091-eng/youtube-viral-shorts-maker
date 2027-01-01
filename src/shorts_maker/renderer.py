"""FFmpeg video composition & rendering pipeline for 9:16 vertical Shorts."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Callable

from .config import ClipCandidate, FramingMode, ShortsConfig, VideoInfo
from .downloader import ensure_ffmpeg
from .reframer import TrackResult, analyze_face_track, compute_vertical_crop_box, interpolate_crop_x

ProgressCallback = Callable[[str, float], None]


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a file path safely for FFmpeg filter arguments (ass=...)."""
    s = str(path.resolve()).replace("\\", "/")
    s = s.replace(":", "\\:").replace("'", "\\'").replace(",", "\\,").replace("[", "\\[").replace("]", "\\]")
    return s


def _build_audio_filter(has_audio: bool, normalize: bool) -> list[str]:
    if not has_audio:
        return ["-an"]
    args = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    if normalize:
        args = ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"] + args
    return args


def _render_with_ffmpeg_filter(
    video: VideoInfo,
    clip: ClipCandidate,
    output_path: Path,
    *,
    mode: FramingMode,
    ass_path: Path | None,
    config: ShortsConfig,
    on_progress: ProgressCallback | None = None,
) -> None:
    """Fast single-pass FFmpeg render for blur_bg or static center crop modes."""
    ffmpeg, _ = ensure_ffmpeg()
    tw, th = config.target_width, config.target_height
    duration = max(0.2, clip.end - clip.start)

    if mode == "blur_bg":
        # Blur at quarter resolution then upscale: visually smooth and ~10-15x faster on CPU/mobile.
        bw = max(64, (tw // 4) - ((tw // 4) % 2))
        bh = max(64, (th // 4) - ((th // 4) % 2))
        fg_and_bg = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={bw}:{bh}:force_original_aspect_ratio=increase:flags=fast_bilinear,"
            f"crop={bw}:{bh},boxblur=luma_radius=6:luma_power=2,"
            f"eq=brightness=-0.10:saturation=1.15,"
            f"scale={tw}:{th}:flags=fast_bilinear[bg2];"
            f"[fg]scale={tw}:{th}:force_original_aspect_ratio=decrease[fg2];"
            f"[bg2][fg2]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )
    else:
        crop_w, crop_h = compute_vertical_crop_box(video.width, video.height, tw, th)
        cx = max(0, (video.width - crop_w) // 2)
        cy = max(0, (video.height - crop_h) // 2)
        fg_and_bg = f"[0:v]crop={crop_w}:{crop_h}:{cx}:{cy},scale={tw}:{th}:flags=lanczos,setsar=1"

    if ass_path and ass_path.exists():
        ass_escaped = _escape_ffmpeg_filter_path(ass_path)
        filter_complex = f"{fg_and_bg},ass='{ass_escaped}'[outv]"
    else:
        filter_complex = f"{fg_and_bg}[outv]"

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-nostats",
        "-progress",
        "pipe:1",
        "-ss",
        f"{clip.start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(video.path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[outv]",
    ]
    if video.has_audio:
        cmd += ["-map", "0:a:0?"]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        config.ffmpeg_preset,
        "-crf",
        str(config.crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    cmd += _build_audio_filter(video.has_audio, config.normalize_audio)
    cmd += [str(output_path)]

    with tempfile.TemporaryFile(mode="w+b") as stderr_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            text=True,
            bufsize=1,
        )
        last_pct = -1
        total_us = max(1.0, duration * 1_000_000.0)
        if proc.stdout is not None:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                    val_str = line.split("=", 1)[1].strip()
                    if val_str.isdigit():
                        frac = min(0.99, int(val_str) / total_us)
                        pct_int = int(frac * 100)
                        if on_progress and pct_int >= last_pct + 2:
                            last_pct = pct_int
                            on_progress(
                                f"Rendering Short #{clip.index} ({mode})… {pct_int}%",
                                frac,
                            )
        ret = proc.wait()
        if ret != 0:
            stderr_file.seek(0)
            err_msg = stderr_file.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg render failed: {err_msg}")


def _render_with_dynamic_face_crop(
    video: VideoInfo,
    clip: ClipCandidate,
    track: TrackResult,
    output_path: Path,
    *,
    ass_path: Path | None,
    config: ShortsConfig,
    on_progress: ProgressCallback | None = None,
) -> None:
    """Pipe smoothly face-tracked cropped frames from OpenCV straight into FFmpeg."""
    import cv2

    ffmpeg, _ = ensure_ffmpeg()
    tw, th = config.target_width, config.target_height
    duration = max(0.2, clip.end - clip.start)
    cw, ch = track.crop_width, track.crop_height

    cap = cv2.VideoCapture(str(video.path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video for face-tracked render: {video.path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or video.fps or 30.0
    total_frames = max(1, int(round(duration * fps)))
    start_frame = max(0, int(round(clip.start * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    vf_parts = ["setsar=1"]
    if ass_path and ass_path.exists():
        vf_parts.append(f"ass='{_escape_ffmpeg_filter_path(ass_path)}'")
    vf = ",".join(vf_parts)

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{tw}x{th}",
        "-pix_fmt",
        "bgr24",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
    ]
    if video.has_audio:
        cmd += [
            "-ss",
            f"{clip.start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(video.path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
        ]
    else:
        cmd += ["-map", "0:v:0"]

    cmd += [
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        config.ffmpeg_preset,
        "-crf",
        str(config.crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-shortest",
    ]
    cmd += _build_audio_filter(video.has_audio, config.normalize_audio)
    cmd += [str(output_path)]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    default_x = max(0.0, (video.width - cw) / 2.0)
    cy = max(0, (video.height - ch) // 2)
    frames_written = 0

    try:
        assert proc.stdin is not None
        for idx in range(total_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            fh, fw = frame.shape[:2]
            rel_t = idx / fps
            cx = interpolate_crop_x(track.sample_times, track.sample_x, rel_t, default_x)
            cx = max(0, min(max(0, fw - cw), cx))
            cy_clamped = max(0, min(max(0, fh - ch), cy))

            cropped = frame[cy_clamped : cy_clamped + ch, cx : cx + cw]
            resized = cv2.resize(cropped, (tw, th), interpolation=cv2.INTER_LINEAR)
            proc.stdin.write(resized.tobytes())
            frames_written += 1

            if on_progress and idx % max(1, int(fps)) == 0:
                on_progress(
                    f"Rendering Short #{clip.index}… {int((idx / total_frames) * 100)}%",
                    idx / total_frames,
                )
    except BrokenPipeError:
        pass
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()

    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0 or frames_written == 0:
        raise RuntimeError(f"Dynamic face-tracked render failed (frames={frames_written}): {stderr_out.strip()}")


def render_short_clip(
    video: VideoInfo,
    clip: ClipCandidate,
    output_path: Path,
    *,
    ass_path: Path | None,
    config: ShortsConfig,
    on_progress: ProgressCallback | None = None,
) -> tuple[FramingMode, str | None, float]:
    """Render a single Short clip and return (actual_framing_used, fallback_reason, face_coverage)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if config.framing == "smart_face":
        track = analyze_face_track(
            video.path,
            clip.start,
            clip.end,
            video.width,
            video.height,
            target_w=config.target_width,
            target_h=config.target_height,
            sample_fps=config.face_sample_fps,
            ema_alpha=config.face_ema_alpha,
            min_coverage=config.face_min_coverage,
            on_progress=on_progress,
        )
        if track.mode_used == "smart_face":
            _render_with_dynamic_face_crop(
                video,
                clip,
                track,
                output_path,
                ass_path=ass_path,
                config=config,
                on_progress=on_progress,
            )
            return "smart_face", None, track.face_coverage

        if on_progress:
            on_progress(f"Rendering Short #{clip.index} ({track.mode_used})…", 0.0)
        _render_with_ffmpeg_filter(
            video,
            clip,
            output_path,
            mode=track.mode_used,
            ass_path=ass_path,
            config=config,
            on_progress=on_progress,
        )
        return track.mode_used, track.fallback_reason, track.face_coverage

    if on_progress:
        on_progress(f"Rendering Short #{clip.index} ({config.framing})…", 0.0)
    _render_with_ffmpeg_filter(
        video,
        clip,
        output_path,
        mode=config.framing,
        ass_path=ass_path,
        config=config,
        on_progress=on_progress,
    )
    return config.framing, None, 0.0
