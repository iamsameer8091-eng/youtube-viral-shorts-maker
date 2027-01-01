"""Tests for viral moment scoring, boundary snapping, and overlap pruning."""

from __future__ import annotations

import numpy as np

from shorts_maker.config import TranscriptSegment, WordTimestamp
from shorts_maker.highlight import find_viral_clips


def _seg(text: str, start: float, end: float) -> TranscriptSegment:
    words = text.split()
    step = (end - start) / max(1, len(words))
    return TranscriptSegment(
        text=text,
        start=start,
        end=end,
        words=[
            WordTimestamp(word=w, start=start + i * step, end=start + (i + 1) * step)
            for i, w in enumerate(words)
        ],
    )


def test_find_viral_clips_prefers_hook_and_energy() -> None:
    segments = [
        _seg("Welcome back everyone to another slow introduction about nothing in particular.", 0.0, 9.0),
        _seg("We will talk about some weather updates and random small talk today.", 9.5, 19.0),
        _seg("Stop making this biggest mistake! Here is the secret hack nobody tells you?", 20.0, 29.0),
        _seg("Three simple rules will change your results fast and save you hours every day!", 29.2, 39.0),
        _seg("Okay now let us slowly wrap up the middle section with neutral commentary.", 40.0, 50.0),
        _seg("Thanks for watching and see you in the next episode next week.", 50.5, 62.0),
    ]
    # Loud audio spike specifically over the viral hook window (20s..40s)
    energy = np.full(124, 0.25, dtype=np.float32)
    energy[40:80] = 0.95

    clips = find_viral_clips(
        segments,
        total_duration=62.0,
        audio_energy=energy,
        max_clips=2,
        min_duration=15.0,
        max_duration=24.0,
    )

    assert len(clips) >= 1
    top = clips[0]
    assert 19.0 <= top.start <= 22.0
    assert 38.0 <= top.end <= 42.0
    assert top.score >= 70.0
    assert any("hook" in r.lower() or "energy" in r.lower() for r in top.reasons)


def test_find_viral_clips_no_overlap() -> None:
    segments = [
        _seg(f"Stop! Secret tip number {i}: why does this crazy trick work so fast?", i * 6.0, (i + 1) * 6.0 - 0.2)
        for i in range(16)
    ]
    energy = np.ones(192, dtype=np.float32) * 0.7

    clips = find_viral_clips(
        segments,
        total_duration=96.0,
        audio_energy=energy,
        max_clips=3,
        min_duration=15.0,
        max_duration=22.0,
    )

    assert len(clips) == 3
    for a_idx in range(len(clips)):
        for b_idx in range(a_idx + 1, len(clips)):
            a, b = clips[a_idx], clips[b_idx]
            inter = max(0.0, min(a.end, b.end) - max(a.start, b.start))
            assert inter <= 3.5


def test_find_viral_clips_energy_fallback_without_transcript() -> None:
    energy = np.full(160, 0.2, dtype=np.float32)
    energy[20:60] = 0.95
    energy[100:140] = 0.85

    clips = find_viral_clips(
        [],
        total_duration=80.0,
        audio_energy=energy,
        max_clips=2,
        min_duration=15.0,
        max_duration=25.0,
    )
    assert len(clips) == 2
    assert clips[0].score >= clips[1].score
