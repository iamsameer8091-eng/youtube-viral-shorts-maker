"""Dynamic word-by-word ASS subtitle generator and SRT exporter."""

from __future__ import annotations

import re
from pathlib import Path

from .config import CAPTION_PRESETS, CaptionStyleName, TranscriptSegment, WordTimestamp

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def _format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cc."""
    s = max(0.0, seconds)
    hours = int(s // 3600)
    minutes = int((s % 3600) // 60)
    secs = int(s % 60)
    centis = int(round((s - int(s)) * 100))
    if centis >= 100:
        secs += 1
        centis = 0
    if secs >= 60:
        minutes += 1
        secs = 0
    if minutes >= 60:
        hours += 1
        minutes = 0
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    s = max(0.0, seconds)
    hours = int(s // 3600)
    minutes = int((s % 3600) // 60)
    secs = int(s % 60)
    millis = int(round((s - int(s)) * 1000))
    if millis >= 1000:
        secs += 1
        millis = 0
    if secs >= 60:
        minutes += 1
        secs = 0
    if minutes >= 60:
        hours += 1
        minutes = 0
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _escape_ass_text(text: str) -> str:
    """Escape characters with special meaning in ASS override blocks."""
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def extract_clip_words(
    segments: list[TranscriptSegment],
    clip_start: float,
    clip_end: float,
) -> list[WordTimestamp]:
    """Slice and shift transcript word timings to be relative to [clip_start, clip_end]."""
    clip_dur = max(0.1, clip_end - clip_start)
    result: list[WordTimestamp] = []

    for seg in segments:
        if seg.end <= clip_start or seg.start >= clip_end:
            continue

        if seg.words:
            for w in seg.words:
                if w.end <= clip_start or w.start >= clip_end:
                    continue
                rel_s = max(0.0, w.start - clip_start)
                rel_e = min(clip_dur, max(rel_s + 0.04, w.end - clip_start))
                token = w.word.strip()
                if token:
                    result.append(WordTimestamp(word=token, start=rel_s, end=rel_e))
        else:
            tokens = [t for t in seg.text.split() if t.strip()]
            if not tokens:
                continue
            ov_s = max(clip_start, seg.start)
            ov_e = min(clip_end, seg.end)
            span = max(0.1, ov_e - ov_s)
            step = span / len(tokens)
            for idx, tok in enumerate(tokens):
                rel_s = max(0.0, (ov_s - clip_start) + idx * step)
                rel_e = min(clip_dur, rel_s + step)
                result.append(WordTimestamp(word=tok, start=rel_s, end=rel_e))

    result.sort(key=lambda w: w.start)
    return result


def chunk_words(
    words: list[WordTimestamp],
    words_per_chunk: int = 3,
    max_gap_seconds: float = 0.65,
) -> list[list[WordTimestamp]]:
    """Group consecutive words into tight visual caption chunks (breaking on pauses/punctuation)."""
    if not words:
        return []

    chunks: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []

    for w in words:
        if current:
            gap = w.start - current[-1].end
            ends_sentence = current[-1].word.rstrip().endswith((".", "!", "?", "।"))
            if len(current) >= words_per_chunk or gap >= max_gap_seconds or ends_sentence:
                chunks.append(current)
                current = []
        current.append(w)

    if current:
        chunks.append(current)
    return chunks


def generate_ass_subtitles(
    segments: list[TranscriptSegment],
    clip_start: float,
    clip_end: float,
    output_path: Path,
    *,
    style_name: CaptionStyleName = "viral_pop",
    play_res_x: int = 1080,
    play_res_y: int = 1920,
) -> Path:
    """Create a dynamic ASS subtitle file with active word pop highlighting."""
    preset = CAPTION_PRESETS[style_name]
    words = extract_clip_words(segments, clip_start, clip_end)
    chunks = chunk_words(words, words_per_chunk=preset.words_per_chunk)

    has_devanagari = any(_DEVANAGARI_RE.search(w.word) for w in words)
    font_name = "Noto Sans Devanagari" if has_devanagari else preset.font_name

    # Scale font & margins proportionally if user changes output resolution
    res_scale = play_res_y / 1920.0
    font_size = max(24, int(round(preset.font_size * res_scale)))
    margin_v = max(60, int(round(preset.margin_v * res_scale)))
    margin_h = max(40, int(round(72 * (play_res_x / 1080.0))))
    outline_w = round(preset.outline_width * res_scale, 1)
    shadow_d = round(preset.shadow_depth * res_scale, 1)

    header = f"""[Script Info]
Title: YouTube Viral Shorts Captions
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: {play_res_x}
PlayResY: {play_res_y}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},{preset.primary_color},{preset.highlight_color},{preset.outline_color},{preset.back_color},-1,0,0,0,100,100,1,0,{preset.border_style},{outline_w},{shadow_d},2,{margin_h},{margin_h},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []
    pop = preset.pop_scale

    for chunk in chunks:
        for active_idx, active_word in enumerate(chunk):
            ev_start = active_word.start
            if active_idx + 1 < len(chunk):
                ev_end = max(ev_start + 0.06, chunk[active_idx + 1].start)
            else:
                ev_end = max(ev_start + 0.12, active_word.end + 0.08)

            rendered_parts: list[str] = []
            for idx, w in enumerate(chunk):
                txt = _escape_ass_text(w.word)
                if preset.uppercase and not _DEVANAGARI_RE.search(txt):
                    txt = txt.upper()

                if idx == active_idx:
                    if pop > 100:
                        rendered_parts.append(
                            f"{{\\c{preset.highlight_color}\\fscx{pop}\\fscy{pop}}}{txt}"
                            f"{{\\c{preset.primary_color}\\fscx100\\fscy100}}"
                        )
                    else:
                        rendered_parts.append(
                            f"{{\\c{preset.highlight_color}}}{txt}{{\\c{preset.primary_color}}}"
                        )
                else:
                    rendered_parts.append(txt)

            line_text = " ".join(rendered_parts)
            events.append(
                f"Dialogue: 0,{_format_ass_time(ev_start)},{_format_ass_time(ev_end)},Default,,0,0,0,,{line_text}"
            )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return output_path


def generate_srt_subtitles(
    segments: list[TranscriptSegment],
    clip_start: float,
    clip_end: float,
    output_path: Path,
    *,
    words_per_chunk: int = 5,
) -> Path:
    """Export clean SRT subtitles for a single generated Short clip."""
    words = extract_clip_words(segments, clip_start, clip_end)
    chunks = chunk_words(words, words_per_chunk=words_per_chunk)

    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        start_t = _format_srt_time(chunk[0].start)
        end_t = _format_srt_time(max(chunk[0].start + 0.1, chunk[-1].end))
        text = " ".join(w.word for w in chunk)
        blocks.append(f"{idx}\n{start_t} --> {end_t}\n{text}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    return output_path
