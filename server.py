"""Cloud Run entrypoint for YouTube Viral Shorts Maker Web Studio."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for candidate in (ROOT / "vendor", ROOT / "src"):
    s = str(candidate)
    if candidate.is_dir() and s not in sys.path:
        sys.path.insert(0, s)

os.environ.setdefault("SHORTS_OUTPUT_DIR", "/tmp/shorts_outputs")

from shorts_maker.web.app import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
