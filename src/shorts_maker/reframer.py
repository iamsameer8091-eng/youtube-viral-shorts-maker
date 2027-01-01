"""9:16 vertical reframing engine with smart OpenCV face tracking and EMA smoothing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .config import FramingMode

ProgressCallback = Callable[[str, float], None]


@dataclass
class TrackResult:
    """Result of analyzing a clip for smart 9:16 reframing."""

    mode_used: FramingMode
    fallback_reason: str | None
    face_coverage: float            # Fraction of sampled frames containing a face
    crop_width: int
    crop_height: int
    src_width: int
    src_height: int
    # Per-frame smoothed crop top-left X positions (mapped linearly across sampled timestamps)
    sample_times: list[float]
    sample_x: list[float]


def compute_vertical_crop_box(
    src_w: int,
    src_h: int,
    target_w: int = 1080,
    target_h: int = 1920,
) -> tuple[int, int]:
    """Compute the largest crop box inside (src_w, src_h) matching target aspect ratio."""
    target_ratio = target_w / target_h
    src_ratio = src_w / src_h

    if src_ratio > target_ratio:
        # Horizontal / wide source: crop horizontally, preserve full height
        crop_h = src_h
        crop_w = int(round(src_h * target_ratio))
    else:
        # Already vertical or narrower: crop vertically, preserve full width
        crop_w = src_w
        crop_h = int(round(src_w / target_ratio))

    # Ensure even dimensions for YUV420p encoding
    crop_w = max(2, min(src_w, crop_w - (crop_w % 2)))
    crop_h = max(2, min(src_h, crop_h - (crop_h % 2)))
    return crop_w, crop_h


def smooth_crop_positions(
    raw_centers: list[float | None],
    src_w: int,
    crop_w: int,
    *,
    alpha: float = 0.22,
    deadzone_px: float = 18.0,
) -> list[float]:
    """Smooth horizontal face centers into stable crop top-left X coordinates.

    Handles missing detections by holding the last confident position, applies a
    deadzone to eliminate micro-jitter, and uses EMA smoothing for natural camera pan.
    """
    if not raw_centers:
        return []

    max_x = max(0.0, float(src_w - crop_w))
    default_x = max_x / 2.0

    # Initialize from first valid detection or center
    first_valid = next((c for c in raw_centers if c is not None), None)
    current_x = (
        max(0.0, min(max_x, first_valid - crop_w / 2.0))
        if first_valid is not None
        else default_x
    )

    smoothed: list[float] = []
    for center in raw_centers:
        if center is None:
            target_x = current_x
        else:
            target_x = max(0.0, min(max_x, center - crop_w / 2.0))

        # Ignore tiny oscillations inside the deadzone
        if abs(target_x - current_x) < deadzone_px:
            smoothed.append(round(current_x, 2))
            continue

        current_x = alpha * target_x + (1.0 - alpha) * current_x
        current_x = max(0.0, min(max_x, current_x))
        smoothed.append(round(current_x, 2))

    return smoothed


def interpolate_crop_x(
    sample_times: list[float],
    sample_x: list[float],
    rel_time: float,
    default_x: float,
) -> int:
    """Linearly interpolate the smoothed crop X offset at a clip-relative timestamp."""
    if not sample_times or not sample_x:
        return int(round(default_x))
    return int(round(float(np.interp(rel_time, sample_times, sample_x))))


def analyze_face_track(
    video_path: Path,
    start: float,
    end: float,
    src_w: int,
    src_h: int,
    *,
    target_w: int = 1080,
    target_h: int = 1920,
    sample_fps: float = 4.0,
    ema_alpha: float = 0.22,
    min_coverage: float = 0.20,
    on_progress: ProgressCallback | None = None,
) -> TrackResult:
    """Scan a clip interval with OpenCV Haar cascades to compute smoothed face tracking."""
    crop_w, crop_h = compute_vertical_crop_box(src_w, src_h, target_w, target_h)
    duration = max(0.1, end - start)

    # Already vertical / nearly vertical video needs no dynamic panning
    if (src_w / max(1, src_h)) <= (target_w / target_h) * 1.08:
        return TrackResult(
            mode_used="center",
            fallback_reason="Source video is already vertical",
            face_coverage=0.0,
            crop_width=crop_w,
            crop_height=crop_h,
            src_width=src_w,
            src_height=src_h,
            sample_times=[0.0, duration],
            sample_x=[float(max(0, (src_w - crop_w) // 2))] * 2,
        )

    try:
        import cv2
    except ImportError:
        return TrackResult(
            mode_used="blur_bg",
            fallback_reason="OpenCV unavailable; using blurred background",
            face_coverage=0.0,
            crop_width=crop_w,
            crop_height=crop_h,
            src_width=src_w,
            src_height=src_h,
            sample_times=[],
            sample_x=[],
        )

    detect_max_w = 640
    scale = min(1.0, detect_max_w / max(1, src_w))
    det_w = max(1, int(src_w * scale))
    det_h = max(1, int(src_h * scale))

    # Build a face detector compatible with both OpenCV 4.x (Haar) and OpenCV 5.x (YuNet)
    haar_cascade = None
    yunet_detector = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        candidate = cv2.CascadeClassifier(cascade_path)
        if not candidate.empty():
            haar_cascade = candidate
    elif hasattr(cv2, "FaceDetectorYN"):
        yunet_path = Path.home() / ".cache" / "viral-shorts" / "face_detection_yunet_2023mar.onnx"
        if yunet_path.exists():
            try:
                yunet_detector = cv2.FaceDetectorYN.create(
                    str(yunet_path), "", (det_w, det_h), 0.7, 0.3, 5000
                )
            except Exception:
                yunet_detector = None

    if haar_cascade is None and yunet_detector is None:
        return TrackResult(
            mode_used="blur_bg",
            fallback_reason=(
                "Face detector unavailable in this OpenCV build; auto-switched to blurred background"
            ),
            face_coverage=0.0,
            crop_width=crop_w,
            crop_height=crop_h,
            src_width=src_w,
            src_height=src_h,
            sample_times=[],
            sample_x=[],
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return TrackResult(
            mode_used="center",
            fallback_reason="Could not open video for face analysis",
            face_coverage=0.0,
            crop_width=crop_w,
            crop_height=crop_h,
            src_width=src_w,
            src_height=src_h,
            sample_times=[],
            sample_x=[],
        )

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step_sec = 1.0 / max(1.0, sample_fps)
    n_samples = max(1, int(duration / step_sec) + 1)

    sample_times: list[float] = []
    raw_centers: list[float | None] = []
    detected_count = 0

    try:
        for idx in range(n_samples):
            rel_t = min(duration, idx * step_sec)
            abs_t = start + rel_t
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(abs_t * fps)))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            small = cv2.resize(frame, (det_w, det_h)) if scale < 1.0 else frame
            faces: list[tuple[float, float, float, float]] = []

            if haar_cascade is not None:
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                gray = cv2.equalizeHist(gray)
                detected = haar_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.12,
                    minNeighbors=5,
                    minSize=(28, 28),
                )
                faces = [(float(x), float(y), float(w), float(h)) for (x, y, w, h) in detected]
            elif yunet_detector is not None:
                yunet_detector.setInputSize((small.shape[1], small.shape[0]))
                _, detected = yunet_detector.detect(small)
                if detected is not None and len(detected) > 0:
                    faces = [
                        (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
                        for row in detected
                    ]

            sample_times.append(rel_t)
            if not faces:
                raw_centers.append(None)
            else:
                detected_count += 1
                # Weight towards the largest/most prominent face (active speaker)
                largest = max(faces, key=lambda box: box[2] * box[3])
                x, _, w, _ = largest
                face_cx = (x + w / 2.0) / scale
                raw_centers.append(float(face_cx))

            if on_progress and idx % 8 == 0:
                on_progress("Tracking faces for smart crop…", idx / n_samples)
    finally:
        cap.release()

    total_sampled = max(1, len(raw_centers))
    coverage = detected_count / total_sampled

    if coverage < min_coverage:
        return TrackResult(
            mode_used="blur_bg",
            fallback_reason=(
                f"Low face coverage ({int(coverage * 100)}%); auto-switched to blurred background"
            ),
            face_coverage=round(coverage, 3),
            crop_width=crop_w,
            crop_height=crop_h,
            src_width=src_w,
            src_height=src_h,
            sample_times=[],
            sample_x=[],
        )

    smoothed_x = smooth_crop_positions(
        raw_centers,
        src_w,
        crop_w,
        alpha=ema_alpha,
        deadzone_px=max(12.0, crop_w * 0.025),
    )

    return TrackResult(
        mode_used="smart_face",
        fallback_reason=None,
        face_coverage=round(coverage, 3),
        crop_width=crop_w,
        crop_height=crop_h,
        src_width=src_w,
        src_height=src_h,
        sample_times=sample_times,
        sample_x=smoothed_x,
    )
