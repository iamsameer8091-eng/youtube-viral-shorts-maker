(() => {
  const state = {
    sourceMode: "url",
    selectedFile: null,
    framing: "smart_face",
    captionStyle: "viral_pop",
    activeJobId: null,
    activeManifest: null,
    pollTimer: null,
  };

  const els = {
    envDot: document.getElementById("env-dot"),
    envLabel: document.getElementById("env-label"),
    tabUrl: document.getElementById("tab-url"),
    tabUpload: document.getElementById("tab-upload"),
    urlPanel: document.getElementById("input-url-panel"),
    uploadPanel: document.getElementById("input-upload-panel"),
    youtubeUrl: document.getElementById("youtube-url"),
    videoFile: document.getElementById("video-file"),
    dropzone: document.getElementById("dropzone"),
    dropTitle: document.getElementById("drop-title"),
    dropHint: document.getElementById("drop-hint"),
    submitUrlBtn: document.getElementById("submit-url-btn"),
    submitUploadBtn: document.getElementById("submit-upload-btn"),
    form: document.getElementById("generate-form"),
    formError: document.getElementById("form-error"),
    framingOptions: document.getElementById("framing-options"),
    captionOptions: document.getElementById("caption-style-options"),
    progressSection: document.getElementById("progress-section"),
    progressEyebrow: document.getElementById("progress-eyebrow"),
    progressTitle: document.getElementById("progress-title"),
    progressPct: document.getElementById("progress-pct"),
    progressElapsed: document.getElementById("progress-elapsed"),
    progressTrack: document.getElementById("progress-track"),
    progressFill: document.getElementById("progress-fill"),
    progressMsg: document.getElementById("progress-msg"),
    stepper: document.getElementById("pipeline-stepper"),
    resultsSection: document.getElementById("results-section"),
    resultsHeading: document.getElementById("results-heading"),
    resultsMeta: document.getElementById("results-meta"),
    shortsGrid: document.getElementById("shorts-grid"),
    copyManifestBtn: document.getElementById("copy-manifest-btn"),
    historyList: document.getElementById("history-list"),
    refreshHistoryBtn: document.getElementById("refresh-history-btn"),
  };

  const STAGE_ORDER = ["download", "transcribe", "analyze", "render"];

  function fmtTime(sec) {
    const s = Math.max(0, Math.round(Number(sec) || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${m}:${String(r).padStart(2, "0")}`;
  }

  function fmtBytes(bytes) {
    if (!bytes) return "";
    const mb = bytes / (1024 * 1024);
    return mb >= 1 ? `${mb.toFixed(1)} MB` : `${Math.round(bytes / 1024)} KB`;
  }

  function showError(msg) {
    if (!msg) {
      els.formError.textContent = "";
      els.formError.classList.add("hidden");
      return;
    }
    els.formError.textContent = msg;
    els.formError.classList.remove("hidden");
  }

  function setBusy(busy) {
    els.submitUrlBtn.disabled = busy;
    els.submitUploadBtn.disabled = busy || !state.selectedFile;
  }

  function setSourceMode(mode) {
    state.sourceMode = mode;
    showError("");
    const isUrl = mode === "url";
    els.tabUrl.classList.toggle("active", isUrl);
    els.tabUrl.setAttribute("aria-selected", String(isUrl));
    els.tabUpload.classList.toggle("active", !isUrl);
    els.tabUpload.setAttribute("aria-selected", String(!isUrl));
    els.urlPanel.classList.toggle("hidden", !isUrl);
    els.uploadPanel.classList.toggle("hidden", isUrl);
  }

  function renderFramingVisual(id) {
    if (id === "smart_face") {
      return `<div class="frame-sketch smart_face"><div class="frame-phone"><div class="face-dot"></div></div></div>`;
    }
    if (id === "blur_bg") {
      return `<div class="frame-sketch blur_bg"><div class="frame-phone"><div class="blur-bar"></div></div></div>`;
    }
    return `<div class="frame-sketch center"><div class="frame-phone"><div class="center-band"></div></div></div>`;
  }

  function renderFramingOptions(modes) {
    els.framingOptions.innerHTML = "";
    modes.forEach((mode) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const isSelected = state.framing === mode.id;
      btn.className = `option-card${isSelected ? " selected" : ""}`;
      btn.setAttribute("aria-pressed", String(isSelected));
      btn.dataset.framing = mode.id;
      btn.innerHTML = `
        ${renderFramingVisual(mode.id)}
        <span class="option-title">${mode.label}</span>
        <span class="option-desc">${mode.id === "smart_face" ? "Auto-tracks speaker" : mode.id === "blur_bg" ? "Full frame + blur" : "Fast center 9:16"}</span>
      `;
      btn.addEventListener("click", () => {
        state.framing = mode.id;
        els.framingOptions.querySelectorAll(".option-card").forEach((el) => {
          const active = el.dataset.framing === mode.id;
          el.classList.toggle("selected", active);
          el.setAttribute("aria-pressed", String(active));
        });
      });
      els.framingOptions.appendChild(btn);
    });
  }

  function renderCaptionOptions(styles) {
    els.captionOptions.innerHTML = "";
    styles.forEach((style) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const isSelected = state.captionStyle === style.name;
      btn.className = `option-card${isSelected ? " selected" : ""}`;
      btn.setAttribute("aria-pressed", String(isSelected));
      btn.dataset.style = style.name;

      const sampleWords = style.uppercase ? ["WATCH", "THIS", "NOW"] : ["Watch", "this", "now"];
      const bgStyle =
        style.preview_bg_css && style.preview_bg_css !== "transparent"
          ? `background:${style.preview_bg_css};`
          : "";
      btn.innerHTML = `
        <div class="caption-swatch">
          <span class="swatch-pill" style="${bgStyle}color:${style.preview_text_css};">
            ${sampleWords[0]} <span style="color:${style.preview_highlight_css};">${sampleWords[1]}</span> ${sampleWords[2]}
          </span>
        </div>
        <span class="option-title">${style.label}</span>
        <span class="option-desc">${style.description}</span>
      `;
      btn.addEventListener("click", () => {
        state.captionStyle = style.name;
        els.captionOptions.querySelectorAll(".option-card").forEach((el) => {
          const active = el.dataset.style === style.name;
          el.classList.toggle("selected", active);
          el.setAttribute("aria-pressed", String(active));
        });
      });
      els.captionOptions.appendChild(btn);
    });
  }

  function updateStepper(stage) {
    const activeIdx = stage === "done" ? STAGE_ORDER.length : STAGE_ORDER.indexOf(stage);
    els.stepper.querySelectorAll(".step-item").forEach((node) => {
      const idx = STAGE_ORDER.indexOf(node.dataset.stage);
      node.classList.remove("active", "done");
      if (activeIdx >= 0 && idx < activeIdx) {
        node.classList.add("done");
      } else if (idx === activeIdx) {
        node.classList.add("active");
      }
    });
  }

  function renderProgress(job) {
    els.progressSection.classList.remove("hidden");
    const pct = Math.max(0, Math.min(100, Math.round((job.progress || 0) * 100)));
    els.progressPct.textContent = `${pct}%`;
    els.progressFill.style.width = `${pct}%`;
    els.progressTrack.setAttribute("aria-valuenow", String(pct));
    els.progressElapsed.textContent = `${Number(job.elapsed_seconds || 0).toFixed(1)}s`;
    els.progressMsg.textContent = job.message || "Working…";

    if (job.status === "failed") {
      els.progressEyebrow.textContent = "Generation Failed";
      els.progressTitle.textContent = "Something went wrong";
      els.progressFill.style.background = "var(--danger)";
      showError(job.error || job.message || "Job failed.");
      return;
    }

    els.progressFill.style.background = "linear-gradient(90deg, var(--accent), #ff7a45)";
    if (job.status === "completed") {
      els.progressEyebrow.textContent = "Complete";
      els.progressTitle.textContent = "Shorts ready to download";
      updateStepper("done");
    } else {
      els.progressEyebrow.textContent = "Processing Job";
      els.progressTitle.textContent = job.source_label || "Generating Shorts…";
      updateStepper(job.stage || "download");
    }
  }

  function renderManifest(manifest) {
    state.activeManifest = manifest;
    els.resultsSection.classList.remove("hidden");
    els.resultsHeading.textContent = manifest.title || "Generated Shorts";
    els.resultsMeta.textContent = `${manifest.clips.length} Short(s) · Source ${fmtTime(manifest.source_duration)} (${manifest.source_width}×${manifest.source_height}) · Language: ${manifest.language}`;

    els.shortsGrid.innerHTML = "";
    manifest.clips.forEach((clip) => {
      const videoUrl = `/api/jobs/${encodeURIComponent(manifest.job_id)}/files/${encodeURIComponent(clip.video_file)}`;
      const srtUrl = `/api/jobs/${encodeURIComponent(manifest.job_id)}/files/${encodeURIComponent(clip.srt_file)}?download=true`;
      const dlUrl = `${videoUrl}?download=true`;

      const card = document.createElement("article");
      card.className = "short-card";

      const reasonsHtml = (clip.reasons || [])
        .map((r) => `<span class="reason-tag">${escapeHtml(r)}</span>`)
        .join("");

      const framingLabel =
        clip.framing_used === "smart_face"
          ? "Smart Face"
          : clip.framing_used === "blur_bg"
            ? "Blur BG"
            : "Center Crop";

      const noteHtml = clip.framing_note
        ? `<p class="framing-note">${escapeHtml(clip.framing_note)}</p>`
        : "";

      const metrics = [
        ["Hook", clip.hook_score],
        ["Energy", clip.audio_score],
        ["Pacing", clip.pacing_score],
        ["Clarity", clip.clarity_score],
      ]
        .map(
          ([label, val]) => `
        <div class="mini-metric">
          <div class="mini-metric-top"><span>${label}</span><span class="mono">${Math.round((val || 0) * 100)}%</span></div>
          <div class="mini-track"><div class="mini-fill" style="width:${Math.max(4, Math.round((val || 0) * 100))}%"></div></div>
        </div>
      `
        )
        .join("");

      card.innerHTML = `
        <div class="video-stage">
          <span class="score-badge">★ ${Number(clip.score).toFixed(1)}</span>
          <video src="${videoUrl}" controls preload="metadata" playsinline></video>
        </div>
        <div class="short-body">
          <h3 class="short-title">${escapeHtml(clip.title)}</h3>
          <div class="short-meta">
            <span>${fmtTime(clip.start)} → ${fmtTime(clip.end)}</span>
            <span>${Number(clip.duration).toFixed(1)}s</span>
            <span>${framingLabel}</span>
            <span>${fmtBytes(clip.file_size_bytes)}</span>
          </div>
          <div class="reasons-row">${reasonsHtml}</div>
          ${noteHtml}
          ${clip.transcript_excerpt ? `<p class="excerpt">${escapeHtml(clip.transcript_excerpt)}</p>` : ""}
          <div class="score-bars">${metrics}</div>
          <div class="short-actions">
            <a class="btn-primary" href="${dlUrl}" download="${escapeHtml(clip.video_file)}">Download MP4</a>
            <a class="btn-secondary" href="${srtUrl}" download="${escapeHtml(clip.srt_file)}">SRT</a>
          </div>
        </div>
      `;
      els.shortsGrid.appendChild(card);
    });
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      const deps = data.dependencies || {};
      const ok = data.ready;
      els.envDot.className = `status-dot ${ok ? "ready" : "warn"}`;
      if (ok && data.mode === "cloud-lite") {
        els.envLabel.textContent = "Ready · Cloud (FFmpeg + YT Captions)";
      } else {
        const parts = [
          deps.ffmpeg ? "FFmpeg" : "No FFmpeg",
          deps.faster_whisper ? "Whisper" : "No Whisper",
          deps.opencv ? "OpenCV" : "No OpenCV",
        ];
        els.envLabel.textContent = ok ? `Ready · ${parts.join(" · ")}` : `Setup needed · ${parts.join(" · ")}`;
      }
    } catch {
      els.envDot.className = "status-dot warn";
      els.envLabel.textContent = "Server unreachable";
    }
  }

  async function loadPresets() {
    const res = await fetch("/api/presets");
    const data = await res.json();
    renderFramingOptions(data.framing_modes || []);
    renderCaptionOptions(data.caption_styles || []);
  }

  async function loadHistory() {
    try {
      const res = await fetch("/api/jobs");
      const data = await res.json();
      const items = data.jobs || [];
      if (!items.length) {
        els.historyList.innerHTML =
          '<p class="empty-state">No previous runs yet. Paste a YouTube link or upload a video to generate your first Short.</p>';
        return;
      }

      els.historyList.innerHTML = "";
      items.forEach((job) => {
        const row = document.createElement("div");
        row.className = "history-row";
        const count = job.manifest?.clips?.length;
        const sub =
          job.status === "completed" && count
            ? `${count} Short(s) · ${fmtTime(job.manifest.source_duration)} source`
            : job.message || job.status;

        row.innerHTML = `
          <div class="history-info">
            <p class="history-title">${escapeHtml(job.source_label || job.job_id)}</p>
            <p class="history-sub">${escapeHtml(sub)}</p>
          </div>
          <div class="history-actions">
            <span class="status-pill ${escapeHtml(job.status)}">${escapeHtml(job.status)}</span>
            ${
              job.manifest
                ? `<button type="button" class="btn-secondary" data-view="${escapeHtml(job.job_id)}">Open</button>`
                : ""
            }
            <button type="button" class="btn-ghost" data-del="${escapeHtml(job.job_id)}" aria-label="Delete job">Delete</button>
          </div>
        `;

        const viewBtn = row.querySelector("[data-view]");
        if (viewBtn) {
          viewBtn.addEventListener("click", () => {
            renderManifest(job.manifest);
            els.resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
          });
        }

        const delBtn = row.querySelector("[data-del]");
        if (delBtn) {
          delBtn.addEventListener("click", async () => {
            await fetch(`/api/jobs/${encodeURIComponent(job.job_id)}`, { method: "DELETE" });
            if (state.activeManifest?.job_id === job.job_id) {
              els.resultsSection.classList.add("hidden");
              state.activeManifest = null;
            }
            loadHistory();
          });
        }

        els.historyList.appendChild(row);
      });
    } catch {
      /* ignore transient history fetch error */
    }
  }

  function startPolling(jobId) {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.activeJobId = jobId;

    const tick = async () => {
      try {
        const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        if (!res.ok) return;
        const job = await res.json();
        renderProgress(job);

        if (job.status === "completed") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          setBusy(false);
          if (job.manifest) {
            renderManifest(job.manifest);
          }
          loadHistory();
        } else if (job.status === "failed") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          setBusy(false);
          loadHistory();
        }
      } catch {
        /* retry next tick */
      }
    };

    tick();
    state.pollTimer = setInterval(tick, 1200);
  }

  function gatherOptions() {
    const minDur = Number(document.getElementById("min-duration").value) || 15;
    const maxDur = Number(document.getElementById("max-duration").value) || 58;
    return {
      max_clips: Number(document.getElementById("max-clips").value) || 3,
      min_duration: minDur,
      max_duration: Math.max(minDur, maxDur),
      framing: state.framing,
      caption_style: state.captionStyle,
      captions_enabled: document.getElementById("captions-enabled").checked,
      whisper_model: document.getElementById("whisper-model").value,
      language: document.getElementById("language").value || "",
      normalize_audio: document.getElementById("normalize-audio").checked,
      prefer_youtube_subs: document.getElementById("prefer-yt-subs").checked,
    };
  }

  function handleFileChosen(file) {
    if (!file) return;
    state.selectedFile = file;
    els.dropTitle.textContent = file.name;
    els.dropHint.textContent = `${fmtBytes(file.size)} · Ready to generate`;
    els.submitUploadBtn.disabled = false;
    showError("");
  }

  // Event bindings
  els.tabUrl.addEventListener("click", () => setSourceMode("url"));
  els.tabUpload.addEventListener("click", () => setSourceMode("upload"));

  els.dropzone.addEventListener("click", (e) => {
    if (e.target.closest("button")) return;
    els.videoFile.click();
  });
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.videoFile.click();
    }
  });
  els.videoFile.addEventListener("change", () => {
    if (els.videoFile.files?.[0]) handleFileChosen(els.videoFile.files[0]);
  });
  ["dragenter", "dragover"].forEach((evt) => {
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("dragover");
    });
  });
  els.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFileChosen(file);
  });

  els.form.addEventListener("submit", async (e) => {
    e.preventDefault();
    showError("");
    const opts = gatherOptions();

    try {
      setBusy(true);
      let res;
      if (state.sourceMode === "url") {
        const url = els.youtubeUrl.value.trim();
        if (!url) {
          setBusy(false);
          showError("Please paste a YouTube video URL first.");
          els.youtubeUrl.focus();
          return;
        }
        res = await fetch("/api/jobs/url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            youtube_url: url,
            ...opts,
            language: opts.language || null,
          }),
        });
      } else {
        if (!state.selectedFile) {
          setBusy(false);
          showError("Please choose a video file to upload.");
          return;
        }
        const fd = new FormData();
        fd.append("file", state.selectedFile);
        Object.entries(opts).forEach(([k, v]) => fd.append(k, String(v)));
        res = await fetch("/api/jobs/upload", { method: "POST", body: fd });
      }

      const payload = await res.json();
      if (!res.ok) {
        setBusy(false);
        showError(payload.detail || "Could not start job.");
        return;
      }

      renderProgress(payload);
      els.progressSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
      startPolling(payload.job_id);
      loadHistory();
    } catch (err) {
      setBusy(false);
      showError(`Request failed: ${err.message}`);
    }
  });

  els.copyManifestBtn.addEventListener("click", () => {
    if (!state.activeManifest) return;
    const url = `/api/jobs/${encodeURIComponent(state.activeManifest.job_id)}/files/manifest.json?download=true`;
    window.location.href = url;
  });

  els.refreshHistoryBtn.addEventListener("click", loadHistory);

  // Boot
  loadHealth();
  loadPresets();
  loadHistory();
})();
