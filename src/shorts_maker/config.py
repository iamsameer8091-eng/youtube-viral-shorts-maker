"""Configuration models, enums, and caption style presets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

FramingMode = Literal["smart_face", "blur_bg", "center"]
CaptionStyleName = Literal["viral_pop", "clean_box", "mint_karaoke", "minimal"]
WhisperModelSize = Literal["tiny", "base", "small", "medium", "large-v3"]


@dataclass(frozen=True)
class CaptionStylePreset:
    """Visual styling tokens for ASS dynamic captions."""

    name: CaptionStyleName
    label: str
    description: str
    font_name: str
    font_size: int
    primary_color: str      # ASS &HAABBGGRR&
    highlight_color: str    # Active spoken word color (&HAABBGGRR&)
    outline_color: str      # Stroke or box color
    back_color: str         # Drop shadow / box background
    border_style: int       # 1 = outline + shadow, 3 = opaque box
    outline_width: float
    shadow_depth: float
    uppercase: bool
    margin_v: int           # Pixels from bottom on 1080x1920 canvas
    words_per_chunk: int
    pop_scale: int          # Active word scale percentage (e.g. 110)
    # CSS preview helpers for the Web UI
    preview_text_css: str
    preview_highlight_css: str
    preview_bg_css: str


CAPTION_PRESETS: dict[CaptionStyleName, CaptionStylePreset] = {
    "viral_pop": CaptionStylePreset(
        name="viral_pop",
        label="Viral Pop",
        description="Bold uppercase with electric yellow active word pop",
        font_name="DejaVu Sans",
        font_size=76,
        primary_color="&H00FFFFFF&",
        highlight_color="&H0033E0FF&",  # #FFE033 in BGR
        outline_color="&H00000000&",
        back_color="&H80000000&",
        border_style=1,
        outline_width=5.5,
        shadow_depth=2.5,
        uppercase=True,
        margin_v=360,
        words_per_chunk=3,
        pop_scale=110,
        preview_text_css="#FFFFFF",
        preview_highlight_css="#FFE033",
        preview_bg_css="transparent",
    ),
    "clean_box": CaptionStylePreset(
        name="clean_box",
        label="Studio Box",
        description="High-contrast dark pill backing with coral active word",
        font_name="DejaVu Sans",
        font_size=64,
        primary_color="&H00F5F5F7&",
        highlight_color="&H00365AFF&",  # #FF5A36 in BGR
        outline_color="&H30141418&",
        back_color="&H30141418&",
        border_style=3,
        outline_width=14.0,
        shadow_depth=0.0,
        uppercase=False,
        margin_v=340,
        words_per_chunk=4,
        pop_scale=106,
        preview_text_css="#F5F5F7",
        preview_highlight_css="#FF5A36",
        preview_bg_css="rgba(20, 20, 24, 0.85)",
    ),
    "mint_karaoke": CaptionStylePreset(
        name="mint_karaoke",
        label="Mint Pulse",
        description="Punchy uppercase captions with emerald-mint highlight",
        font_name="DejaVu Sans",
        font_size=72,
        primary_color="&H00FFFFFF&",
        highlight_color="&H009BE52C&",  # #2CE59B in BGR
        outline_color="&H00101412&",
        back_color="&H90000000&",
        border_style=1,
        outline_width=5.0,
        shadow_depth=2.0,
        uppercase=True,
        margin_v=360,
        words_per_chunk=3,
        pop_scale=108,
        preview_text_css="#FFFFFF",
        preview_highlight_css="#2CE59B",
        preview_bg_css="transparent",
    ),
    "minimal": CaptionStylePreset(
        name="minimal",
        label="Clean Minimal",
        description="Refined lower-third subtitles with subtle warm amber focus",
        font_name="Liberation Sans",
        font_size=56,
        primary_color="&H00F2F2F2&",
        highlight_color="&H0024BBFB&",  # #FBBB24 in BGR
        outline_color="&H00101010&",
        back_color="&H66000000&",
        border_style=1,
        outline_width=3.2,
        shadow_depth=1.5,
        uppercase=False,
        margin_v=280,
        words_per_chunk=5,
        pop_scale=102,
        preview_text_css="#F2F2F2",
        preview_highlight_css="#FBBF24",
        preview_bg_css="transparent",
    ),
}


@dataclass
class ShortsConfig:
    """User-configurable parameters for generating viral shorts."""

    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    max_clips: int = 3
    min_duration: float = 15.0
    max_duration: float = 58.0
    target_width: int = 1080
    target_height: int = 1920
    framing: FramingMode = "smart_face"
    caption_style: CaptionStyleName = "viral_pop"
    captions_enabled: bool = True
    whisper_model: WhisperModelSize = "base"
    language: str | None = None
    prefer_youtube_subs: bool = True
    normalize_audio: bool = True
    keep_source_video: bool = False
    face_sample_fps: float = 4.0
    face_ema_alpha: float = 0.22
    face_min_coverage: float = 0.20
    crf: int = 21
    ffmpeg_preset: str = "veryfast"

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.max_clips < 1:
            raise ValueError("max_clips must be >= 1")
        if self.min_duration < 5.0:
            raise ValueError("min_duration must be >= 5.0 seconds")
        if self.max_duration < self.min_duration:
            raise ValueError("max_duration must be >= min_duration")
        if self.caption_style not in CAPTION_PRESETS:
            raise ValueError(f"Unknown caption_style: {self.caption_style}")
        if self.framing not in ("smart_face", "blur_bg", "center"):
            raise ValueError(f"Unknown framing mode: {self.framing}")
        if self.target_width % 2 != 0 or self.target_height % 2 != 0:
            raise ValueError("target_width and target_height must be even integers")


@dataclass
class VideoInfo:
    """Metadata extracted via ffprobe / yt-dlp."""

    path: Path
    title: str
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    source_url: str | None = None
    uploader: str | None = None
    thumbnail_url: str | None = None
    subtitle_path: Path | None = None


@dataclass
class WordTimestamp:
    """Single word with precise start and end time in seconds."""

    word: str
    start: float
    end: float


@dataclass
class TranscriptSegment:
    """Contiguous spoken phrase/sentence with optional word timings."""

    text: str
    start: float
    end: float
    words: list[WordTimestamp] = field(default_factory=list)


@dataclass
class ClipCandidate:
    """A scored candidate segment suitable for a vertical Short."""

    index: int
    start: float
    end: float
    score: float            # 0..100 normalized viral score
    title: str
    hook_text: str
    reasons: list[str]
    transcript_excerpt: str
    audio_score: float = 0.0
    hook_score: float = 0.0
    pacing_score: float = 0.0
    clarity_score: float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)
