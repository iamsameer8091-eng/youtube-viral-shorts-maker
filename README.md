# YouTube Viral Shorts Maker

Free, **100% local** YouTube-to-vertical `9:16` Shorts generator with smart face tracking, audio/hook-based viral moment detection, and animated word-by-word captions — **no API keys or paid subscriptions required**.

---

## Features

- **Web Studio UI + CLI:** Use the sleek local browser studio (`viral-shorts serve`) or automate from the terminal (`viral-shorts make`).
- **YouTube URL & Local Videos:** Accepts public YouTube URLs (via `yt-dlp`) or local `.mp4`, `.mov`, `.mkv`, and `.webm` files.
- **Free Local Transcription:** Runs `faster-whisper` locally with word-level timestamps and VAD filtering (auto-detects CUDA GPU or CPU `int8`), with optional instant reuse of YouTube subtitles.
- **Smart Viral Moment Detection:** Ranks candidate clip windows (`min_duration`–`max_duration`) with zero external LLM calls by combining:
  - **Audio energy curve** (RMS loudness & dynamic peaks via FFmpeg PCM decode)
  - **Hook & curiosity lexicon** (English + Hinglish high-retention keywords, numbers, `?` / `!`)
  - **Speech pacing** (ideal Shorts words-per-second density)
  - **Sentence-boundary snapping** & non-overlapping diversity pruning
- **9:16 Vertical Reframing:**
  - `smart_face` — OpenCV face tracking with deadzone + EMA camera smoothing (automatically falls back to `blur_bg` on low-face videos like screen recordings or gaming)
  - `blur_bg` — Full landscape frame centered over a blurred vertical backdrop
  - `center` — Crisp fast center 9:16 crop
- **Animated Word-by-Word Captions (ASS):** Burned in via `libass` with active spoken-word color/scale pop. Includes 4 presets (`viral_pop`, `clean_box`, `mint_karaoke`, `minimal`) plus exported `.srt` files and Devanagari font detection.
- **Broadcast-Ready Audio:** Optional EBU R128 loudness normalization (`loudnorm=I=-14`).

---

## Architecture

```text
YouTube URL / Local Video
        │
        ▼
  downloader.py    (yt-dlp + ffprobe metadata)
        │
        ▼
  transcriber.py   (faster-whisper word timestamps / VTT/SRT fallback)
        │
        ▼
  highlight.py     (RMS energy + hook keywords + pacing + sentence snapping)
        │
        ▼
  reframer.py      (OpenCV face track + EMA smoothing / blur_bg / center)
        │
        ▼
  captions.py      (Dynamic ASS word-pop subtitles + SRT export)
        │
        ▼
  renderer.py      (FFmpeg H.264 1080×1920 + libass burn-in + EBU R128)
        │
        ▼
  outputs/<job_id>/short_*.mp4, short_*.srt, short_*.ass, transcript.json, manifest.json
```

---

## Requirements

- **Python** 3.10+
- **FFmpeg** & **FFprobe** compiled with `libx264` and `libass`
  - Ubuntu / Debian: `sudo apt-get install ffmpeg fonts-dejavu-core fonts-liberation`
  - macOS: `brew install ffmpeg`
  - Windows: `winget install Gyan.FFmpeg`

---

## Installation

```bash
git clone https://github.com/iamsameer8091-eng/youtube-viral-shorts-maker.git
cd youtube-viral-shorts-maker

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
viral-shorts doctor
```

---

## Usage

### 0. Phone se use karein (No PC needed — GitHub Mobile App)

1. Apne phone ke **GitHub app** mein ye repo kholein.
2. **`Actions`** tab par tap karein.
3. **`Make Viral Shorts`** select karein → **`Run workflow`** dabayein.
4. **YouTube Video URL** paste karein (aur chahein to clips count, framing, caption style, language chunein) → **`Run workflow`** par tap karein.
5. Job complete hone par (`✅`) run kholein aur **`Artifacts`** mein **`viral-shorts-<number>`** par tap karke ready `.mp4` Shorts download kar lein!

*(Artifact 7 days tak GitHub par download ke liye available rehta hai.)*

### 1. Web Studio Dashboard

```bash
viral-shorts serve --port 8000
```

Open `http://127.0.0.1:8000` in your browser to:
- Paste a YouTube link or drag-and-drop a local video
- Pick framing mode (`Smart Face Track`, `Blur Background`, `Center Crop`)
- Preview & select caption styles (`Viral Pop`, `Studio Box`, `Mint Pulse`, `Clean Minimal`)
- Watch live stage progress (`Source → Transcribe → Find Hooks → Reframe & Burn`)
- Preview playable `9:16` Shorts, inspect viral score breakdowns, and download `.mp4` / `.srt` / `manifest.json`
- Browse and manage previous studio runs from disk

### 2. Command Line (CLI)

```bash
# Generate top 3 viral Shorts from a YouTube URL
viral-shorts make "https://www.youtube.com/watch?v=VIDEO_ID" -n 3

# Process a local video with blur background & Studio Box captions
viral-shorts make ./podcast.mp4 --framing blur_bg --style clean_box --model small

# Force local Whisper for Hindi/Hinglish videos
viral-shorts make "https://youtu.be/VIDEO_ID" --force-whisper --language hi --style mint_karaoke

# Check installed dependencies
viral-shorts doctor
```

#### Useful CLI Flags

| Flag | Default | Description |
|---|---|---|
| `-o, --output` | `outputs` | Output directory for generated jobs |
| `-n, --clips` | `3` | Maximum number of viral Shorts to generate |
| `--min-duration` | `15` | Minimum clip length in seconds |
| `--max-duration` | `58` | Maximum clip length in seconds |
| `--framing` | `smart_face` | `smart_face`, `blur_bg`, or `center` |
| `--style` | `viral_pop` | `viral_pop`, `clean_box`, `mint_karaoke`, or `minimal` |
| `--model` | `base` | `faster-whisper` model (`tiny`, `base`, `small`, `medium`, `large-v3`) |
| `--language` | auto | Force language code (`en`, `hi`, etc.) |
| `--force-whisper` | off | Always run Whisper instead of reusing YouTube captions |
| `--transcript` | none | Supply a custom transcript JSON file |
| `--no-captions` | off | Render without burned-in ASS captions |
| `--no-loudnorm` | off | Disable EBU R128 loudness normalization |
| `--keep-source` | off | Save a copy of the downloaded source video |

---

## Caption Style Presets

| Preset ID | Look | Best For |
|---|---|---|
| `viral_pop` | Bold white uppercase, electric yellow active-word pop | Talking-head & viral tips |
| `clean_box` | Dark translucent pill box, coral active word | Podcasts & educational clips |
| `mint_karaoke` | Uppercase bold with emerald-mint word highlight | Tech, gaming & fast clips |
| `minimal` | Subtle lower-third subtitles with warm amber focus | Storytelling & documentaries |

---

## Running Tests

```bash
pytest -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
