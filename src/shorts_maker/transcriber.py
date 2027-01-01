"""Local speech-to-text transcription using faster-whisper plus VTT/SRT subtitle parser."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from .config import TranscriptSegment, WordTimestamp

ProgressCallback = Callable[[str, float], None]

_TIMECODE_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")


def _to_seconds(h: str | None, m: str, s: str, ms: str) -> float:
    return (int(h) if h else 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _synthesize_word_timings(text: str, start: float, end: float) -> list[WordTimestamp]:
    """Distribute timestamps proportionally by word length when word timings aren't provided."""
    tokens = [w for w in text.split() if w.strip()]
    if not tokens:
        return []
    duration = max(0.05, end - start)
    weights = [max(1, len(re.sub(r"\W+", "", t))) for t in tokens]
    total_w = sum(weights)
    cursor = start
    result: list[WordTimestamp] = []
    for token, weight in zip(tokens, weights):
        word_dur = duration * (weight / total_w)
        result.append(WordTimestamp(word=token, start=cursor, end=min(end, cursor + word_dur)))
        cursor += word_dur
    return result


def parse_subtitle_file(subtitle_path: Path) -> list[TranscriptSegment]:
    """Parse an SRT or WebVTT file (including YouTube auto-captions) into TranscriptSegments."""
    raw = Path(subtitle_path).read_text(encoding="utf-8", errors="replace")
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    segments: list[TranscriptSegment] = []
    i = 0
    seen_texts: set[str] = set()

    while i < len(lines):
        line = lines[i].strip()
        match = _TIMECODE_RE.search(line)
        if not match:
            i += 1
            continue

        start = _to_seconds(match.group(1), match.group(2), match.group(3), match.group(4))
        end = _to_seconds(match.group(5), match.group(6), match.group(7), match.group(8))
        i += 1

        cue_lines: list[str] = []
        while i < len(lines) and lines[i].strip() != "":
            cue_lines.append(lines[i].strip())
            i += 1

        cleaned = _TAG_RE.sub("", " ".join(cue_lines))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned or end - start < 0.08:
            continue

        # YouTube auto-VTT frequently emits rolling duplicate cues
        if segments and cleaned == segments[-1].text:
            segments[-1].end = max(segments[-1].end, end)
            segments[-1].words = _synthesize_word_timings(
                segments[-1].text, segments[-1].start, segments[-1].end
            )
            continue

        # Strip duplicated prefix if rolling cue extends the previous cue
        if segments and cleaned.startswith(segments[-1].text + " ") and (end - start) < 6.0:
            cleaned = cleaned[len(segments[-1].text) :].strip()
            if not cleaned:
                continue

        dedup_key = f"{round(start, 1)}:{cleaned}"
        if dedup_key in seen_texts:
            continue
        seen_texts.add(dedup_key)

        segments.append(
            TranscriptSegment(
                text=cleaned,
                start=start,
                end=end,
                words=_synthesize_word_timings(cleaned, start, end),
            )
        )

    return segments


def load_transcript_json(path: Path) -> list[TranscriptSegment]:
    """Load a previously saved transcript JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    segments: list[TranscriptSegment] = []
    for item in data:
        words = [
            WordTimestamp(word=str(w["word"]), start=float(w["start"]), end=float(w["end"]))
            for w in item.get("words", [])
        ]
        text = str(item.get("text", "")).strip()
        start = float(item["start"])
        end = float(item["end"])
        if not words and text:
            words = _synthesize_word_timings(text, start, end)
        segments.append(TranscriptSegment(text=text, start=start, end=end, words=words))
    return segments


def save_transcript_json(segments: list[TranscriptSegment], path: Path) -> Path:
    """Persist transcript segments with word-level timestamps as JSON."""
    payload = [
        {
            "text": seg.text,
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "words": [
                {"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3)}
                for w in seg.words
            ],
        }
        for seg in segments
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _detect_device_and_compute() -> tuple[str, str]:
    """Use CUDA float16 if available, otherwise CPU int8 for fast local inference."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def transcribe_video(
    video_path: Path,
    *,
    model_size: str = "base",
    language: str | None = None,
    total_duration: float = 0.0,
    subtitle_fallback: Path | None = None,
    prefer_subtitle_fallback: bool = False,
    on_progress: ProgressCallback | None = None,
) -> tuple[list[TranscriptSegment], str]:
    """Transcribe a video locally using faster-whisper (with optional subtitle shortcut).

    Returns (segments, detected_language_or_source).
    """
    if prefer_subtitle_fallback and subtitle_fallback and Path(subtitle_fallback).exists():
        if on_progress:
            on_progress("Loading YouTube captions…", 0.5)
        segs = parse_subtitle_file(subtitle_fallback)
        if segs:
            if on_progress:
                on_progress(f"Loaded {len(segs)} caption lines.", 1.0)
            return segs, language or "youtube-subs"

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        if subtitle_fallback and Path(subtitle_fallback).exists():
            segs = parse_subtitle_file(subtitle_fallback)
            if segs:
                return segs, "youtube-subs"
        if on_progress:
            on_progress("No subtitles/Whisper available — using audio energy detection…", 1.0)
        return [], "energy-only"

    device, compute_type = _detect_device_and_compute()
    if on_progress:
        on_progress(f"Loading Whisper '{model_size}' ({device}/{compute_type})…", 0.08)

    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    if on_progress:
        on_progress("Transcribing speech with word timestamps…", 0.16)

    raw_segments, info = model.transcribe(
        str(video_path),
        language=language or None,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        word_timestamps=True,
    )

    segments: list[TranscriptSegment] = []
    duration = total_duration or getattr(info, "duration", 0.0) or 1.0
    for seg in raw_segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        words: list[WordTimestamp] = []
        if seg.words:
            for w in seg.words:
                w_text = (w.word or "").strip()
                if w_text:
                    words.append(
                        WordTimestamp(word=w_text, start=float(w.start), end=float(w.end))
                    )
        if not words:
            words = _synthesize_word_timings(text, float(seg.start), float(seg.end))
        segments.append(
            TranscriptSegment(
                text=text,
                start=float(seg.start),
                end=float(seg.end),
                words=words,
            )
        )
        if on_progress:
            pct = min(0.98, 0.16 + 0.80 * (float(seg.end) / duration))
            on_progress(f"Transcribed {len(segments)} segments…", pct)

    detected_lang = getattr(info, "language", None) or language or "auto"
    if not segments and subtitle_fallback and Path(subtitle_fallback).exists():
        segs = parse_subtitle_file(subtitle_fallback)
        if segs:
            return segs, "youtube-subs"

    if on_progress:
        on_progress(f"Transcription complete ({len(segments)} segments, lang: {detected_lang}).", 1.0)
    return segments, detected_lang
