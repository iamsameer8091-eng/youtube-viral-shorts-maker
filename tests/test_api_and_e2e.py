"""Tests for FastAPI web studio routes and end-to-end synthetic rendering."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from shorts_maker.config import ShortsConfig, TranscriptSegment, WordTimestamp
from shorts_maker.downloader import ensure_ffmpeg, probe_video
from shorts_maker.pipeline import run_shorts_pipeline
from shorts_maker.web.app import create_app


def test_api_health_presets_and_validation(tmp_path: Path) -> None:
    app = create_app(output_dir=tmp_path / "out", uploads_dir=tmp_path / "up")
    client = TestClient(app)

    res = client.get("/")
    assert res.status_code == 200
    assert "Viral Shorts Maker" in res.text

    health = client.get("/api/health").json()
    assert health["ready"] is True
    assert health["dependencies"]["ffmpeg"] is True

    presets = client.get("/api/presets").json()
    assert len(presets["caption_styles"]) == 4
    assert len(presets["framing_modes"]) == 3

    bad = client.post("/api/jobs/url", json={"youtube_url": "https://example.com/not-youtube"})
    assert bad.status_code == 400

    missing = client.get("/api/jobs/does-not-exist")
    assert missing.status_code == 404


def test_end_to_end_pipeline_synthetic_video(tmp_path: Path) -> None:
    """Create a real 1280x720 MP4 with ffmpeg, run the full pipeline, verify 9:16 output + captions."""
    ffmpeg, _ = ensure_ffmpeg()
    src_video = tmp_path / "sample_landscape.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=18:size=1280x720:rate=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=18",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(src_video),
        ],
        check=True,
    )

    segments = [
        TranscriptSegment(
            text="Stop making this biggest mistake!",
            start=0.5,
            end=4.0,
            words=[
                WordTimestamp("Stop", 0.5, 1.1),
                WordTimestamp("making", 1.1, 1.8),
                WordTimestamp("this", 1.8, 2.3),
                WordTimestamp("biggest", 2.3, 3.0),
                WordTimestamp("mistake!", 3.0, 4.0),
            ],
        ),
        TranscriptSegment(
            text="Here is the exact secret hack for viral shorts.",
            start=4.5,
            end=9.5,
            words=[
                WordTimestamp("Here", 4.5, 5.0),
                WordTimestamp("is", 5.0, 5.3),
                WordTimestamp("the", 5.3, 5.6),
                WordTimestamp("exact", 5.6, 6.2),
                WordTimestamp("secret", 6.2, 7.0),
                WordTimestamp("hack", 7.0, 7.6),
                WordTimestamp("for", 7.6, 8.0),
                WordTimestamp("viral", 8.0, 8.7),
                WordTimestamp("shorts.", 8.7, 9.5),
            ],
        ),
    ]

    cfg = ShortsConfig(
        output_dir=tmp_path / "outputs",
        max_clips=1,
        min_duration=10.0,
        max_duration=20.0,
        target_width=540,
        target_height=960,
        framing="smart_face",  # should auto-fallback to blur_bg on testsrc (no faces)
        caption_style="viral_pop",
        ffmpeg_preset="ultrafast",
    )

    manifest = run_shorts_pipeline(
        str(src_video),
        cfg,
        preloaded_segments=segments,
        job_id="e2e-test-job",
    )

    assert manifest.job_id == "e2e-test-job"
    assert len(manifest.clips) == 1
    clip = manifest.clips[0]
    assert clip.framing_used == "blur_bg"
    assert clip.framing_note is not None

    out_mp4 = Path(manifest.job_dir) / clip.video_file
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000

    out_info = probe_video(out_mp4)
    assert out_info.width == 540
    assert out_info.height == 960
    assert out_info.has_audio is True
    assert 15.0 <= out_info.duration <= 19.0

    # Verify API serves the generated job and files cleanly
    app = create_app(output_dir=tmp_path / "outputs", uploads_dir=tmp_path / "up")
    client = TestClient(app)
    jobs_res = client.get("/api/jobs").json()
    assert any(j["job_id"] == "e2e-test-job" for j in jobs_res["jobs"])
    mp4_res = client.get(f"/api/jobs/e2e-test-job/files/{clip.video_file}")
    assert mp4_res.status_code == 200
    assert mp4_res.headers["content-type"] == "video/mp4"
