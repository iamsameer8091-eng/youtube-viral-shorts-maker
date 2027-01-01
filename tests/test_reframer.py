"""Tests for 9:16 crop box math and EMA camera smoothing."""

from __future__ import annotations

from shorts_maker.reframer import compute_vertical_crop_box, interpolate_crop_x, smooth_crop_positions


def test_compute_vertical_crop_box_landscape() -> None:
    cw, ch = compute_vertical_crop_box(1920, 1080, 1080, 1920)
    assert ch == 1080
    assert cw % 2 == 0
    assert 606 <= cw <= 610


def test_compute_vertical_crop_box_portrait() -> None:
    cw, ch = compute_vertical_crop_box(1080, 1920, 1080, 1920)
    assert (cw, ch) == (1080, 1920)


def test_smooth_crop_positions_handles_gaps_and_bounds() -> None:
    raw = [200.0, 210.0, None, None, 1800.0, 1850.0, 1850.0]
    smoothed = smooth_crop_positions(raw, src_w=1920, crop_w=608, alpha=0.5, deadzone_px=10.0)
    assert len(smoothed) == len(raw)
    assert all(0.0 <= x <= 1920 - 608 for x in smoothed)
    # Missing detections hold prior value instead of snapping back to center
    assert smoothed[2] == smoothed[1]
    assert smoothed[3] == smoothed[1]
    # Moves smoothly toward right-side speaker
    assert smoothed[4] > smoothed[3]
    assert smoothed[6] >= smoothed[4]


def test_interpolate_crop_x() -> None:
    val = interpolate_crop_x([0.0, 2.0], [100.0, 500.0], 1.0, default_x=0.0)
    assert val == 300
