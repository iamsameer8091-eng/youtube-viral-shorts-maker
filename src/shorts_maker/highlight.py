"""100% free local viral moment detection using audio energy, pacing, and hook signals."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np

from .config import ClipCandidate, TranscriptSegment
from .downloader import ensure_ffmpeg

ProgressCallback = Callable[[str, float], None]

# English + Hinglish high-retention hook and emotional impact terms
HOOK_KEYWORDS: dict[str, float] = {
    # Strong curiosity / reveal hooks
    "secret": 1.6,
    "truth": 1.4,
    "mistake": 1.6,
    "mistakes": 1.6,
    "never": 1.3,
    "always": 1.0,
    "stop": 1.3,
    "wait": 1.2,
    "actually": 1.0,
    "nobody": 1.4,
    "everyone": 1.1,
    "reason": 1.1,
    "why": 1.1,
    "how": 1.0,
    "biggest": 1.4,
    "worst": 1.4,
    "best": 1.1,
    "crazy": 1.5,
    "insane": 1.5,
    "shocking": 1.6,
    "unbelievable": 1.6,
    "hack": 1.5,
    "hacks": 1.5,
    "trick": 1.4,
    "rule": 1.2,
    "warning": 1.5,
    "proven": 1.2,
    "exact": 1.1,
    "million": 1.3,
    "billion": 1.4,
    "money": 1.2,
    "free": 1.1,
    "viral": 1.3,
    "wrong": 1.3,
    "change": 1.1,
    "life": 1.0,
    "remember": 1.1,
    "imagine": 1.2,
    "listen": 1.3,
    "seriously": 1.2,
    # Hinglish / Hindi transliterated hooks
    "raaz": 1.6,
    "galti": 1.6,
    "sach": 1.4,
    "sachi": 1.4,
    "kaise": 1.1,
    "kyun": 1.1,
    "kyunki": 0.9,
    "sabse": 1.3,
    "khatarnak": 1.5,
    "zabardast": 1.4,
    "paisa": 1.2,
    "dimaag": 1.2,
    "kabhi": 1.2,
    "ruk": 1.2,
    "suno": 1.3,
    "dhyan": 1.2,
    "bada": 1.1,
    "asli": 1.4,
    "tarika": 1.2,
}

WEAK_START_WORDS = {"and", "but", "so", "or", "uh", "um", "yeah", "well", "aur", "par", "toh"}


def extract_audio_energy(video_path: Path, bin_seconds: float = 0.5) -> np.ndarray:
    """Decode audio via ffmpeg into mono 16kHz PCM and compute normalized RMS energy bins."""
    ffmpeg, _ = ensure_ffmpeg()
    sample_rate = 16000
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)

    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    bin_size = max(1, int(sample_rate * bin_seconds))
    n_bins = len(samples) // bin_size
    if n_bins == 0:
        rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
        return np.array([rms], dtype=np.float32)

    trimmed = samples[: n_bins * bin_size].reshape(n_bins, bin_size)
    rms_curve = np.sqrt(np.mean(trimmed**2, axis=1))

    # Normalize robustly against 95th percentile so one clap doesn't crush the curve
    p95 = float(np.percentile(rms_curve, 95)) if rms_curve.size else 0.0
    if p95 > 1e-6:
        rms_curve = np.clip(rms_curve / p95, 0.0, 1.25)
    return rms_curve


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9'\u0900-\u097F]+", text.lower())


def _score_hook_text(text: str) -> float:
    """Compute hook strength in [0, 1] from keywords, numbers, and punctuation."""
    tokens = _tokenize(text)
    if not tokens:
        return 0.0
    kw_sum = sum(HOOK_KEYWORDS.get(t, 0.0) for t in tokens)
    # Numbers like "3 rules", "10x", "90%" grab attention
    has_number = 0.6 if re.search(r"\b\d+(%|x|k|m)?\b", text.lower()) else 0.0
    questions = text.count("?") * 0.85
    exclaims = text.count("!") * 0.65
    raw = kw_sum + has_number + questions + exclaims
    return min(1.0, raw / 4.2)


def _score_audio_window(energy: np.ndarray, start: float, end: float, bin_seconds: float = 0.5) -> float:
    """Compute audio excitement score combining average level and peak energy spikes."""
    if energy.size == 0:
        return 0.5
    i0 = max(0, int(start / bin_seconds))
    i1 = min(energy.size, max(i0 + 1, int(math.ceil(end / bin_seconds))))
    window = energy[i0:i1]
    if window.size == 0:
        return 0.5
    mean_e = float(np.mean(window))
    peak_e = float(np.percentile(window, 90))
    std_e = float(np.std(window))
    # Reward energetic yet dynamic speech
    raw = 0.45 * mean_e + 0.35 * peak_e + 0.20 * min(1.0, std_e * 2.5)
    return float(max(0.0, min(1.0, raw)))


def _score_pacing(word_count: int, duration: float) -> float:
    """Score speech rate (ideal Shorts pacing: ~2.3 to 3.8 words/sec)."""
    if duration <= 0.1 or word_count == 0:
        return 0.1
    wps = word_count / duration
    if 2.3 <= wps <= 3.8:
        return 1.0
    if wps < 2.3:
        return max(0.15, wps / 2.3)
    # Slightly penalize rushed/unintelligible speed above 3.8 wps
    return max(0.35, 1.0 - (wps - 3.8) * 0.22)


def _make_clip_title(first_sentence: str, index: int) -> str:
    """Generate a concise punchy title from the clip's opening line."""
    cleaned = re.sub(r"\s+", " ", first_sentence).strip()
    if not cleaned:
        return f"Viral Highlight #{index}"
    # Cut at sentence end if reasonably short
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    title = parts[0] if parts else cleaned
    words = title.split()
    if len(words) > 9:
        title = " ".join(words[:9]).rstrip(",;:") + "…"
    return title


def _build_reasons(
    audio_s: float,
    hook_s: float,
    pacing_s: float,
    clarity_s: float,
    opening_text: str,
) -> list[str]:
    reasons: list[str] = []
    if hook_s >= 0.55:
        reasons.append("Strong curiosity hook")
    if "?" in opening_text:
        reasons.append("Opens with a question")
    if audio_s >= 0.65:
        reasons.append("High vocal energy")
    if pacing_s >= 0.78:
        reasons.append("Engaging fast pacing")
    if clarity_s >= 0.8:
        reasons.append("Clean sentence boundaries")
    if not reasons:
        reasons.append("Balanced retention window")
    return reasons[:3]


def _select_energy_only_clips(
    energy: np.ndarray,
    total_duration: float,
    max_clips: int,
    min_duration: float,
    max_duration: float,
    bin_seconds: float = 0.5,
) -> list[ClipCandidate]:
    """Fallback viral selection when no transcript exists (silent or music-only videos)."""
    target_len = min(max_duration, max(min_duration, min(35.0, total_duration)))
    if total_duration <= max_duration:
        return [
            ClipCandidate(
                index=1,
                start=0.0,
                end=round(total_duration, 2),
                score=72.0,
                title="Full Highlight Cut",
                hook_text="",
                reasons=["High-energy segment", "Full video fits Shorts duration"],
                transcript_excerpt="",
                audio_score=_score_audio_window(energy, 0.0, total_duration, bin_seconds),
            )
        ]

    step = max(2.0, target_len * 0.25)
    raw: list[tuple[float, float, float]] = []
    t = 0.0
    while t + min_duration <= total_duration + 0.01:
        end = min(total_duration, t + target_len)
        a_score = _score_audio_window(energy, t, end, bin_seconds)
        raw.append((t, end, a_score))
        t += step

    raw.sort(key=lambda item: item[2], reverse=True)
    chosen: list[ClipCandidate] = []
    for start, end, a_score in raw:
        if any(not (end <= c.start + 1.0 or start >= c.end - 1.0) for c in chosen):
            continue
        chosen.append(
            ClipCandidate(
                index=len(chosen) + 1,
                start=round(start, 2),
                end=round(end, 2),
                score=round(50.0 + a_score * 42.0, 1),
                title=f"Energy Peak #{len(chosen) + 1}",
                hook_text="",
                reasons=["Peak audio energy"],
                transcript_excerpt="",
                audio_score=round(a_score, 3),
            )
        )
        if len(chosen) >= max_clips:
            break
    chosen.sort(key=lambda c: c.score, reverse=True)
    for idx, c in enumerate(chosen, start=1):
        c.index = idx
    return chosen


def _iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def find_viral_clips(
    segments: list[TranscriptSegment],
    total_duration: float,
    *,
    video_path: Path | None = None,
    audio_energy: np.ndarray | None = None,
    max_clips: int = 3,
    min_duration: float = 15.0,
    max_duration: float = 58.0,
    bin_seconds: float = 0.5,
    on_progress: ProgressCallback | None = None,
) -> list[ClipCandidate]:
    """Rank and select the top non-overlapping viral clips from transcript + audio energy."""
    if on_progress:
        on_progress("Analyzing audio energy curve…", 0.2)

    if audio_energy is None:
        audio_energy = (
            extract_audio_energy(video_path, bin_seconds=bin_seconds)
            if video_path is not None
            else np.zeros(0, dtype=np.float32)
        )

    if not segments:
        if on_progress:
            on_progress("No speech found — selecting energy peaks…", 0.85)
        return _select_energy_only_clips(
            audio_energy, total_duration, max_clips, min_duration, max_duration, bin_seconds
        )

    if on_progress:
        on_progress("Scoring hook density, pacing, and sentence boundaries…", 0.55)

    # Short video fits as a single clip
    if total_duration <= max_duration:
        full_text = " ".join(s.text for s in segments).strip()
        opening = segments[0].text
        a_s = _score_audio_window(audio_energy, 0.0, total_duration, bin_seconds)
        h_s = _score_hook_text(full_text)
        w_count = sum(len(s.text.split()) for s in segments)
        p_s = _score_pacing(w_count, total_duration)
        score = min(98.0, max(45.0, (0.30 * a_s + 0.35 * h_s + 0.20 * p_s + 0.15) * 100.0))
        return [
            ClipCandidate(
                index=1,
                start=0.0,
                end=round(total_duration, 2),
                score=round(score, 1),
                title=_make_clip_title(opening, 1),
                hook_text=opening,
                reasons=_build_reasons(a_s, h_s, p_s, 1.0, opening),
                transcript_excerpt=full_text[:260] + ("…" if len(full_text) > 260 else ""),
                audio_score=round(a_s, 3),
                hook_score=round(h_s, 3),
                pacing_score=round(p_s, 3),
                clarity_score=1.0,
            )
        ]

    # Build sentence-aligned candidate windows across transcript segments
    candidates: list[tuple[float, int, int, float, float, float, float]] = []
    n_segs = len(segments)
    for i in range(n_segs):
        start_seg = segments[i]
        start_t = max(0.0, start_seg.start - 0.15)

        for j in range(i, n_segs):
            end_seg = segments[j]
            end_t = min(total_duration, end_seg.end + 0.25)
            dur = end_t - start_t
            if dur < min_duration:
                continue
            if dur > max_duration:
                break

            window_segs = segments[i : j + 1]
            full_text = " ".join(s.text for s in window_segs)
            opening_text = " ".join(s.text for s in window_segs[: min(2, len(window_segs))])
            word_count = len(full_text.split())

            # Sub-scores in [0, 1]
            audio_s = _score_audio_window(audio_energy, start_t, end_t, bin_seconds)
            hook_open = _score_hook_text(opening_text)
            hook_body = _score_hook_text(full_text)
            hook_s = min(1.0, 0.65 * hook_open + 0.35 * hook_body)
            pacing_s = _score_pacing(word_count, dur)

            # Clarity bonus for strong starts & clean sentence endings
            clarity_s = 0.45
            first_word = (_tokenize(start_seg.text) or [""])[0]
            if first_word and first_word not in WEAK_START_WORDS:
                clarity_s += 0.20
            if end_seg.text.rstrip().endswith((".", "!", "?", "।")):
                clarity_s += 0.25
            if i == 0 or (start_seg.start - segments[i - 1].end) >= 0.45:
                clarity_s += 0.10
            clarity_s = min(1.0, clarity_s)

            # Slight sweet-spot bonus for 24–48s Shorts duration
            ideal_dur_bonus = 1.0 - min(1.0, abs(dur - 36.0) / 36.0)

            composite = (
                0.28 * audio_s
                + 0.34 * hook_s
                + 0.18 * pacing_s
                + 0.12 * clarity_s
                + 0.08 * ideal_dur_bonus
            )
            candidates.append((composite, i, j, audio_s, hook_s, pacing_s, clarity_s))

    # Fallback if segment boundaries were too coarse to satisfy [min_duration, max_duration]
    if not candidates:
        return _select_energy_only_clips(
            audio_energy, total_duration, max_clips, min_duration, max_duration, bin_seconds
        )

    candidates.sort(key=lambda item: item[0], reverse=True)

    selected: list[ClipCandidate] = []
    for composite, i, j, audio_s, hook_s, pacing_s, clarity_s in candidates:
        start_t = round(max(0.0, segments[i].start - 0.15), 2)
        end_t = round(min(total_duration, segments[j].end + 0.25), 2)

        # Enforce non-overlapping diversity
        if any(_iou(start_t, end_t, c.start, c.end) > 0.15 for c in selected):
            continue

        window_segs = segments[i : j + 1]
        opening = window_segs[0].text
        full_text = " ".join(s.text for s in window_segs).strip()
        # Rescale nicely into intuitive 48–98 viral score range
        score_100 = round(min(98.0, max(45.0, 38.0 + composite * 62.0)), 1)

        selected.append(
            ClipCandidate(
                index=len(selected) + 1,
                start=start_t,
                end=end_t,
                score=score_100,
                title=_make_clip_title(opening, len(selected) + 1),
                hook_text=opening,
                reasons=_build_reasons(audio_s, hook_s, pacing_s, clarity_s, opening),
                transcript_excerpt=full_text[:280] + ("…" if len(full_text) > 280 else ""),
                audio_score=round(audio_s, 3),
                hook_score=round(hook_s, 3),
                pacing_score=round(pacing_s, 3),
                clarity_score=round(clarity_s, 3),
            )
        )
        if len(selected) >= max_clips:
            break

    if on_progress:
        on_progress(f"Selected {len(selected)} top viral moments.", 1.0)
    return selected
