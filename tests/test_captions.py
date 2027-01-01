"""Tests for ASS animated caption generation and SRT export."""

from __future__ import annotations

from pathlib import Path

from shorts_maker.captions import chunk_words, extract_clip_words, generate_ass_subtitles, generate_srt_subtitles
from shorts_maker.config import TranscriptSegment, WordTimestamp
from shorts_maker.transcriber import parse_subtitle_file


def _sample_segments() -> list[TranscriptSegment]:
    return [
        TranscriptSegment(
            text="Stop doing this mistake!",
            start=10.0,
            end=12.0,
            words=[
                WordTimestamp("Stop", 10.0, 10.4),
                WordTimestamp("doing", 10.4, 10.8),
                WordTimestamp("this", 10.8, 11.2),
                WordTimestamp("mistake!", 11.2, 12.0),
            ],
        ),
        TranscriptSegment(
            text="Here is the real secret.",
            start=12.8,
            end=15.0,
            words=[
                WordTimestamp("Here", 12.8, 13.1),
                WordTimestamp("is", 13.1, 13.4),
                WordTimestamp("the", 13.4, 13.7),
                WordTimestamp("real", 13.7, 14.2),
                WordTimestamp("secret.", 14.2, 15.0),
            ],
        ),
    ]


def test_extract_and_chunk_words() -> None:
    words = extract_clip_words(_sample_segments(), clip_start=10.0, clip_end=15.0)
    assert len(words) == 9
    assert words[0].start == 0.0
    chunks = chunk_words(words, words_per_chunk=3)
    # Pause / punctuation forces clean break after "mistake!"
    assert [w.word for w in chunks[0]] == ["Stop", "doing", "this"]
    assert [w.word for w in chunks[1]] == ["mistake!"]


def test_generate_ass_and_srt(tmp_path: Path) -> None:
    ass_path = tmp_path / "clip.ass"
    srt_path = tmp_path / "clip.srt"

    generate_ass_subtitles(_sample_segments(), 10.0, 15.0, ass_path, style_name="viral_pop")
    generate_srt_subtitles(_sample_segments(), 10.0, 15.0, srt_path)

    ass_text = ass_path.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in ass_text
    assert "PlayResY: 1920" in ass_text
    assert "STOP" in ass_text
    assert "\\fscx110\\fscy110" in ass_text
    assert ass_text.count("Dialogue:") == 9

    srt_text = srt_path.read_text(encoding="utf-8")
    assert "00:00:00,000 -->" in srt_text
    assert "secret." in srt_text


def test_parse_youtube_vtt_deduplicates_rolling_cues(tmp_path: Path) -> None:
    vtt = """WEBVTT

00:00:00.000 --> 00:00:02.000
Hello world

00:00:02.000 --> 00:00:04.000
Hello world

00:00:04.000 --> 00:00:06.000
Hello world this is a test
"""
    sub_file = tmp_path / "sample.en.vtt"
    sub_file.write_text(vtt, encoding="utf-8")
    segs = parse_subtitle_file(sub_file)
    assert len(segs) == 2
    assert segs[0].text == "Hello world"
    assert segs[1].text == "this is a test"
