// Adaptive Traffic Control Web Demo
//   Phase 1 (preview):  4 raw videos loop immediately while model infers in background.
//   Phase 2 (ready):    centered "Process" button appears over the 4 looping videos.
//   Phase 3 (detected): 4 full-FPS videos with bounding boxes + live per-direction averages.
//   Phase 4 (summary):  intersection signal cycle & summary tables.
"use strict";

const DIRS = ["north", "south", "east", "west"];
const LABELS = { north: "North", south: "South", east: "East", west: "West" };
const SHORT = { north: "N", south: "S", east: "E", west: "W" };
const STAGE_LABEL = { green: "Green", yellow: "Yellow", all_red: "All-Red" };
const BOX_COLORS = ["#e11d48", "#16a34a", "#2563eb", "#d97706", "#7c3aed", "#0891b2"];
const LIGHT_COLOR = {
  red: "#dc2626",
  yellow: "#eab308",
  green: "#16a34a",
  off: "#9ca3af",
};

// ---- DOM ----
const modelMetaEl = document.getElementById("modelMeta");
const statusTextEl = document.getElementById("statusText");
const topProgressEl = document.getElementById("topProgress");
const detectedControlsEl = document.getElementById("detectedControls");
const summaryControlsEl = document.getElementById("summaryControls");

const videoStageEl = document.getElementById("videoStage");
const summaryStageEl = document.getElementById("summaryStage");
const liveCardEl = document.getElementById("liveCard");
const liveMetricsEl = document.getElementById("liveMetrics");
const playbackClockEl = document.getElementById("playbackClock");
const playbackFillEl = document.getElementById("playbackFill");
const processOverlayEl = document.getElementById("processOverlay");

const btnProcess = document.getElementById("btnProcess");
const btnTogglePlay = document.getElementById("btnTogglePlay");
const btnSkipSummary = document.getElementById("btnSkipSummary");
const btnReplayDetected = document.getElementById("btnReplayDetected");
const btnBackPreview = document.getElementById("btnBackPreview");
const btnToggleCycle = document.getElementById("btnToggleCycle");
const btnRestartCycle = document.getElementById("btnRestartCycle");

const junctionCanvas = document.getElementById("junction");
const cycleNowLabel = document.getElementById("cycleNowLabel");
const cycleTimeLabel = document.getElementById("cycleTimeLabel");
const avgTableWrapEl = document.getElementById("avgTableWrap");
const planTableWrapEl = document.getElementById("planTableWrap");
const cycleTotalTagEl = document.getElementById("cycleTotalTag");
const formulaNoteEl = document.getElementById("formulaNote");

// ---- State ----
const app = {
  phase: "preview", // preview | ready | detected | summary
  info: null,
  classNames: [],
  sessionId: "",
  clips: {},
  warnings: {},
  bitmaps: {},
  loadedCounts: {},
  inferenceResult: null,
  pollTimer: null,
  rafId: null,
  playPaused: false,
  playElapsedSec: 0,
  previewCursors: {},
  previewLastMs: 0,
  lastDrawn: {},
  cycleRafId: null,
  cycleStartMs: 0,
  cyclePaused: false,
  cycleElapsedSec: 0,
  cycleSegments: [],
  cycleTotalSec: 0,
  finishTimer: null,
};

function initDOM() {
  for (const d of DIRS) {
    document.getElementById(`cam-${d}`).innerHTML = `
      <div class="cam-head">
        <h2>${LABELS[d]}</h2>
        <span class="cam-stat" id="stat-${d}"></span>
      </div>
      <div class="cam-viewport">
        <canvas id="canvas-${d}" width="640" height="360"></canvas>
      </div>
    `;
  }

  liveMetricsEl.innerHTML = DIRS.map(
    (d) => `
      <div class="live-row">
        <span class="live-dir">${LABELS[d]}</span>
        <span class="live-nums">
          <span class="live-cur" id="lcur-${d}">0 now</span>
          <span class="live-avg" id="lavg-${d}">0.00</span>
        </span>
      </div>`
  ).join("");
}

function setPhase(nextPhase) {
  app.phase = nextPhase;
  document.body.dataset.phase = nextPhase;

  const isVideoView = nextPhase !== "summary";
  videoStageEl.classList.toggle("hidden", !isVideoView);
  summaryStageEl.classList.toggle("hidden", isVideoView);
  processOverlayEl.classList.toggle("hidden", nextPhase !== "ready");
  liveCardEl.classList.toggle("hidden", nextPhase !== "detected");
  detectedControlsEl.classList.toggle("hidden", nextPhase !== "detected");
  summaryControlsEl.classList.toggle("hidden", nextPhase !== "summary");
  statusTextEl.classList.toggle("hidden", nextPhase === "detected" || nextPhase === "summary");

  if (nextPhase !== "preview") {
    topProgressEl.style.opacity = "0";
  } else {
    topProgressEl.style.opacity = "1";
  }
}

function setStatus(text, isError = false) {
  statusTextEl.textContent = text;
  statusTextEl.className = isError ? "status mono error" : "status mono";
}

// ---- Progressive ImageBitmap Preloader ----
async function decodeFrameBlob(blob) {
  if (typeof createImageBitmap === "function") {
    return await createImageBitmap(blob);
  }
  const url = URL.createObjectURL(blob);
  return await new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
    img.onerror = (err) => { URL.revokeObjectURL(url); reject(err); };
    img.src = url;
  });
}

function startProgressiveFrameLoader() {
  const maxN = Math.max(0, ...Object.values(app.clips).map((c) => c.num_frames));
  const queue = [];
  for (let i = 0; i < maxN; i++) {
    for (const d of DIRS) {
      const clip = app.clips[d];
      if (clip && i < clip.num_frames) queue.push([d, i]);
    }
  }

  for (const d of DIRS) {
    const clip = app.clips[d];
    app.bitmaps[d] = clip ? new Array(clip.num_frames).fill(null) : [];
    app.loadedCounts[d] = 0;
  }

  const updateContiguous = (d) => {
    const arr = app.bitmaps[d];
    let c = app.loadedCounts[d];
    while (c < arr.length && arr[c] !== null) c += 1;
    app.loadedCounts[d] = c;
  };

  const fetchOne = async (d, i) => {
    const url = `/api/frame?dir=${encodeURIComponent(d)}&i=${i}&sid=${encodeURIComponent(app.sessionId)}`;
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const blob = await res.blob();
        app.bitmaps[d][i] = await decodeFrameBlob(blob);
        updateContiguous(d);
        return;
      } catch (_err) {
        if (attempt >= 3) return;
        await new Promise((r) => setTimeout(r, 150 * attempt));
      }
    }
  };

  const worker = async () => {
    while (queue.length > 0) {
      const [d, i] = queue.shift();
      await fetchOne(d, i);
    }
  };

  return Promise.all(Array.from({ length: 6 }, worker));
}

// ---- Canvas Drawing ----
function ensureCanvasSize(canvas, width, height) {
  if (width > 0 && height > 0 && (canvas.width !== width || canvas.height !== height)) {
    canvas.width = width;
    canvas.height = height;
  }
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function drawPlaceholder(d, message, isError = false) {
  const canvas = document.getElementById(`canvas-${d}`);
  ensureCanvasSize(canvas, 640, 360);
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#141517";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = isError ? "#f87171" : "#9ca3af";
  ctx.font = "14px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(message, canvas.width / 2, canvas.height / 2);
  ctx.textAlign = "start";
}

function drawBoxes(ctx, rows, frameWidth) {
  if (!rows || rows.length === 0) return;
  const fs = Math.max(13, Math.round(frameWidth / 60));
  ctx.lineWidth = Math.max(2, Math.round(frameWidth / 440));
  ctx.font = `600 ${fs}px -apple-system, BlinkMacSystemFont, sans-serif`;

  for (const [x1, y1, x2, y2, label, score] of rows) {
    const color = BOX_COLORS[label % BOX_COLORS.length];
    ctx.strokeStyle = color;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const text = `${app.classNames[label] ?? label} ${score.toFixed(2)}`;
    const tw = ctx.measureText(text).width + 8;
    const th = fs + 5;
    const tx = Math.max(0, Math.min(x1, frameWidth - tw));
    const ty = y1 - th >= 0 ? y1 - th : y1;
    ctx.fillStyle = color;
    ctx.fillRect(tx, ty, tw, th);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(text, tx + 4, ty + fs);
  }
}

function drawCameraFrame(d, frameIdx, withBoxes) {
  const clip = app.clips[d];
  if (!clip) {
    if (app.lastDrawn[d] !== -999) {
      drawPlaceholder(d, app.warnings[d] || "No source", Boolean(app.warnings[d]));
      app.lastDrawn[d] = -999;
    }
    return;
  }

  const bmp = app.bitmaps[d]?.[frameIdx];
  if (!bmp) return;

  const drawKey = `${withBoxes ? "D" : "R"}:${frameIdx}`;
  if (app.lastDrawn[d] === drawKey) return;
  app.lastDrawn[d] = drawKey;

  const canvas = document.getElementById(`canvas-${d}`);
  ensureCanvasSize(canvas, clip.width, clip.height);
  const ctx = canvas.getContext("2d", { alpha: false });
  ctx.drawImage(bmp, 0, 0, clip.width, clip.height);

  if (withBoxes) {
    const detInfo = app.inferenceResult?.directions?.[d];
    if (detInfo && detInfo.detections[frameIdx]) {
      drawBoxes(ctx, detInfo.detections[frameIdx], clip.width);
    }
  }
}

// ---- Smooth rAF Video Playback ----
function stopVideoLoop() {
  if (app.rafId !== null) {
    cancelAnimationFrame(app.rafId);
    app.rafId = null;
  }
  if (app.finishTimer !== null) {
    clearTimeout(app.finishTimer);
    app.finishTimer = null;
  }
}

function maxClipDurationSec() {
  let maxDur = 0;
  for (const d of DIRS) {
    const clip = app.clips[d];
    if (clip && clip.num_frames > 0 && clip.fps > 0) {
      maxDur = Math.max(maxDur, clip.num_frames / clip.fps);
    }
  }
  return maxDur || 1;
}

function startRawPreviewLoop() {
  stopVideoLoop();
  app.playPaused = false;
  app.playElapsedSec = 0;
  app.previewLastMs = performance.now();
  app.previewCursors = Object.fromEntries(DIRS.map((d) => [d, 0]));
  app.lastDrawn = {};

  for (const d of DIRS) {
    document.getElementById(`stat-${d}`).textContent = "";
  }

  const tick = (now) => {
    if (app.phase !== "preview" && app.phase !== "ready") return;
    const dt = Math.min(0.1, Math.max(0, (now - app.previewLastMs) / 1000));
    app.previewLastMs = now;

    for (const d of DIRS) {
      const clip = app.clips[d];
      if (!clip) {
        drawCameraFrame(d, 0, false);
        continue;
      }
      const avail = app.loadedCounts[d] || 0;
      if (avail === 0) continue;
      let cursor = app.previewCursors[d] || 0;
      const next = cursor + dt * clip.fps;
      if (next >= clip.num_frames) {
        cursor = next % clip.num_frames;
      } else if (Math.floor(next) < avail) {
        cursor = next;
      }
      app.previewCursors[d] = cursor;
      drawCameraFrame(d, Math.min(Math.floor(cursor), avail - 1), false);
    }

    app.rafId = requestAnimationFrame(tick);
  };

  app.rafId = requestAnimationFrame(tick);
}

function updateLiveTelemetry(frameIndices) {
  const res = app.inferenceResult;
  if (!res) return;

  for (const d of DIRS) {
    const det = res.directions?.[d];
    const lavgEl = document.getElementById(`lavg-${d}`);
    const lcurEl = document.getElementById(`lcur-${d}`);
    const statEl = document.getElementById(`stat-${d}`);

    if (!det) {
      lavgEl.textContent = "0.00";
      lcurEl.textContent = "–";
      statEl.textContent = "–";
      continue;
    }

    const i = frameIndices[d] ?? 0;
    const curCount = det.counts[i] ?? 0;
    const runAvg = det.running_averages[i] ?? 0;

    lavgEl.textContent = runAvg.toFixed(2);
    lcurEl.textContent = `${curCount} now`;
    statEl.innerHTML = `<strong>${curCount}</strong> · avg ${runAvg.toFixed(2)}`;
  }
}

function startDetectedPlayback() {
  stopVideoLoop();
  stopCycleSimulation();
  setPhase("detected");

  app.playPaused = false;
  app.playElapsedSec = 0;
  app.lastDrawn = {};
  btnTogglePlay.textContent = "Pause";

  const totalDur = maxClipDurationSec();
  let prevTickMs = performance.now();

  const tick = (now) => {
    if (app.phase !== "detected") return;
    const dt = Math.min(0.1, Math.max(0, (now - prevTickMs) / 1000));
    prevTickMs = now;

    if (!app.playPaused) {
      const candidateSec = Math.min(app.playElapsedSec + dt, totalDur);
      let ready = true;
      for (const d of DIRS) {
        const clip = app.clips[d];
        if (!clip || clip.num_frames === 0) continue;
        const targetIdx = Math.min(Math.floor(candidateSec * clip.fps), clip.num_frames - 1);
        if (!app.bitmaps[d]?.[targetIdx]) {
          ready = false;
          break;
        }
      }
      if (ready) app.playElapsedSec = candidateSec;
    }

    const clamped = Math.min(app.playElapsedSec, totalDur);
    playbackClockEl.textContent = `${clamped.toFixed(1)} / ${totalDur.toFixed(1)} s`;
    playbackFillEl.style.width = `${((clamped / totalDur) * 100).toFixed(1)}%`;

    const frameIndices = {};
    let allEnded = true;
    for (const d of DIRS) {
      const clip = app.clips[d];
      if (!clip || clip.num_frames === 0) continue;
      const rawIdx = Math.floor(clamped * clip.fps);
      if (rawIdx < clip.num_frames - 1) allEnded = false;
      const idx = Math.min(rawIdx, clip.num_frames - 1);
      frameIndices[d] = idx;
      drawCameraFrame(d, idx, true);
    }

    updateLiveTelemetry(frameIndices);

    if (!app.playPaused && (clamped >= totalDur || allEnded)) {
      const finalIndices = {};
      for (const d of DIRS) {
        const clip = app.clips[d];
        if (clip && clip.num_frames > 0) {
          finalIndices[d] = clip.num_frames - 1;
          drawCameraFrame(d, clip.num_frames - 1, true);
        }
      }
      updateLiveTelemetry(finalIndices);
      playbackFillEl.style.width = "100%";
      app.rafId = null;
      app.finishTimer = setTimeout(() => {
        if (app.phase === "detected") enterSummaryPhase();
      }, 600);
      return;
    }

    app.rafId = requestAnimationFrame(tick);
  };

  app.rafId = requestAnimationFrame(tick);
}

// ---- Phase 4: Intersection Simulation & Summary ----
function stopCycleSimulation() {
  if (app.cycleRafId !== null) {
    cancelAnimationFrame(app.cycleRafId);
    app.cycleRafId = null;
  }
}

function buildCycleSegments(plan) {
  const segments = [];
  for (const p of plan.phases) {
    for (const stage of ["green", "yellow", "all_red"]) {
      if (p[stage] > 0) {
        segments.push({ phase: p.phase, approaches: p.approaches, stage, dur: p[stage] });
      }
    }
  }
  return segments;
}

function computeCycleState(segments, t) {
  let k = 0;
  let start = 0;
  while (k < segments.length - 1 && t >= start + segments[k].dur) {
    start += segments[k].dur;
    k += 1;
  }
  const seg = segments[k];
  const left = Math.max(0, start + seg.dur - t);
  const lights = {};
  const countdown = {};

  for (const d of DIRS) {
    const active = seg.approaches.includes(d);
    lights[d] = active && seg.stage !== "all_red" ? seg.stage : "red";
    if (active && seg.stage !== "all_red") {
      countdown[d] = Math.ceil(left);
    } else {
      let wait = left;
      for (let j = 1; j <= segments.length; j++) {
        const next = segments[(k + j) % segments.length];
        if (next.stage === "green" && next.approaches.includes(d)) break;
        wait += next.dur;
      }
      countdown[d] = Math.ceil(wait);
    }
  }

  return {
    lights,
    countdown,
    phase: seg.phase,
    stage: seg.stage,
    label: seg.phase,
    sublabel: STAGE_LABEL[seg.stage],
    left,
  };
}

function renderSummaryTables(data, activePhase = null) {
  const { plan, averages, directions } = data;

  const avgRows = DIRS.map((d) => {
    const info = directions[d];
    const frames = info ? info.num_frames : "–";
    const peak = info && info.counts.length ? Math.max(...info.counts) : "–";
    const avg = info ? averages[d].toFixed(2) : "0.00";
    return `
      <tr>
        <td>${LABELS[d]}</td>
        <td>${frames}</td>
        <td>${peak}</td>
        <td class="val-strong">${avg}</td>
      </tr>`;
  }).join("");

  avgTableWrapEl.innerHTML = `
    <table class="data-table">
      <thead>
        <tr><th>Approach</th><th>Frames</th><th>Peak</th><th>Avg</th></tr>
      </thead>
      <tbody>${avgRows}</tbody>
    </table>
  `;

  cycleTotalTagEl.textContent = `${plan.cycle_length} s cycle`;
  const planRows = plan.phases
    .map((p) => {
      const isActive = activePhase === p.phase;
      return `
        <tr class="${isActive ? "active-row" : ""}">
          <td>${p.phase}</td>
          <td>${p.demand.toFixed(2)}</td>
          <td class="val-green">${p.green} s</td>
          <td>${p.yellow} s</td>
          <td>${p.all_red} s</td>
        </tr>`;
    })
    .join("");

  planTableWrapEl.innerHTML = `
    <table class="data-table">
      <thead>
        <tr><th>Phase</th><th>Demand</th><th>Green</th><th>Yellow</th><th>All-Red</th></tr>
      </thead>
      <tbody>${planRows}</tbody>
    </table>
  `;

  formulaNoteEl.textContent =
    `green = min(${plan.timing.max_green}, ${plan.timing.min_green} + ${plan.timing.sec_per_vehicle} × max_avg)`;
}

function drawSignalLamp(ctx, x, y, light, horizontal) {
  const w = horizontal ? 58 : 22;
  const h = horizontal ? 22 : 58;
  drawRoundedRect(ctx, x - w / 2, y - h / 2, w, h, 6);
  ctx.fillStyle = "#18181b";
  ctx.fill();

  const colors = ["red", "yellow", "green"];
  const offsets = [-17, 0, 17];
  colors.forEach((col, i) => {
    const lx = horizontal ? x + offsets[i] : x;
    const ly = horizontal ? y : y + offsets[i];
    ctx.beginPath();
    ctx.arc(lx, ly, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = light === col ? LIGHT_COLOR[col] : "#3f3f46";
    ctx.fill();
  });
}

function drawCrossroads(state, averages) {
  const ctx = junctionCanvas.getContext("2d");
  const W = junctionCanvas.width;
  const mid = W / 2;
  const road = 172;
  const half = road / 2;

  // Crisp architectural stone blocks & charcoal asphalt
  ctx.fillStyle = "#ecece7";
  ctx.fillRect(0, 0, W, W);

  const block = mid - half - 10;
  const corners = [
    [6, 6],
    [mid + half + 4, 6],
    [6, mid + half + 4],
    [mid + half + 4, mid + half + 4],
  ];
  ctx.fillStyle = "#e2e2dc";
  for (const [cx, cy] of corners) {
    drawRoundedRect(ctx, cx, cy, block, block, 10);
    ctx.fill();
  }

  ctx.fillStyle = "#34373e";
  ctx.fillRect(mid - half, 0, road, W);
  ctx.fillRect(0, mid - half, W, road);

  ctx.fillStyle = "#3b3e46";
  ctx.fillRect(mid - half, mid - half, road, road);

  // Subtle center divider lines
  const stopGap = half + 30;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.32)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(mid, 0);
  ctx.lineTo(mid, mid - stopGap);
  ctx.moveTo(mid, mid + stopGap);
  ctx.lineTo(mid, W);
  ctx.moveTo(0, mid);
  ctx.lineTo(mid - stopGap, mid);
  ctx.moveTo(mid + stopGap, mid);
  ctx.lineTo(W, mid);
  ctx.stroke();

  // Dashed lane lines
  ctx.save();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
  ctx.lineWidth = 1.5;
  ctx.setLineDash([10, 10]);
  for (const off of [-half / 2, half / 2]) {
    ctx.beginPath();
    ctx.moveTo(mid + off, 0);
    ctx.lineTo(mid + off, mid - stopGap);
    ctx.moveTo(mid + off, mid + stopGap);
    ctx.lineTo(mid + off, W);
    ctx.moveTo(0, mid + off);
    ctx.lineTo(mid - stopGap, mid + off);
    ctx.moveTo(mid + stopGap, mid + off);
    ctx.lineTo(W, mid + off);
    ctx.stroke();
  }
  ctx.restore();

  // Crosswalks
  ctx.fillStyle = "#f4f4f2";
  for (let k = 0; k < 7; k++) {
    const p = mid - half + 11 + k * 23;
    ctx.fillRect(p, mid - half - 22, 11, 18);
    ctx.fillRect(p, mid + half + 4, 11, 18);
    ctx.fillRect(mid - half - 22, p, 18, 11);
    ctx.fillRect(mid + half + 4, p, 18, 11);
  }

  const spots = {
    north: { lamp: [mid, mid - half - 50], horiz: true, timer: [mid, mid - half - 76], tag: [mid, 24] },
    south: { lamp: [mid, mid + half + 50], horiz: true, timer: [mid, mid + half + 84], tag: [mid, W - 16] },
    west: { lamp: [mid - half - 50, mid], horiz: false, timer: [mid - half - 84, mid + 5], tag: [84, mid - half - 18] },
    east: { lamp: [mid + half + 50, mid], horiz: false, timer: [mid + half + 84, mid + 5], tag: [W - 84, mid - half - 18] },
  };

  ctx.textAlign = "center";
  const drawRoadText = (text, x, y, font, fill, bg) => {
    ctx.font = font;
    if (bg) {
      const tw = ctx.measureText(text).width + 10;
      ctx.fillStyle = bg;
      ctx.fillRect(x - tw / 2, y - 12, tw, 17);
    }
    ctx.fillStyle = fill;
    ctx.fillText(text, x, y);
  };

  for (const d of DIRS) {
    const s = spots[d];
    const col = state.lights[d];
    drawSignalLamp(ctx, s.lamp[0], s.lamp[1], col, s.horiz);

    if (state.countdown && state.countdown[d] != null) {
      drawRoadText(
        `${state.countdown[d]}s`,
        s.timer[0],
        s.timer[1],
        "700 13.5px -apple-system, BlinkMacSystemFont, sans-serif",
        "#ffffff",
        "#34373e"
      );
    }

    const avgVal = (averages?.[d] ?? 0).toFixed(1);
    const onRoad = d === "north" || d === "south";
    drawRoadText(
      `${SHORT[d]} · ${avgVal}`,
      s.tag[0],
      s.tag[1],
      "600 12px -apple-system, BlinkMacSystemFont, sans-serif",
      onRoad ? "#e5e7eb" : "#3f3f46",
      onRoad ? "#34373e" : null
    );
  }

  // Clean center phase plaque
  drawRoundedRect(ctx, mid - 58, mid - 29, 116, 58, 10);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = "#d4d4ce";
  ctx.stroke();

  ctx.fillStyle = "#161615";
  ctx.font = "700 15px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.fillText(state.label, mid, mid - 4);
  ctx.fillStyle =
    state.stage === "green"
      ? "#15803d"
      : state.stage === "yellow"
        ? "#b45309"
        : "#b91c1c";
  ctx.font = "600 12.5px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.fillText(`${state.sublabel} · ${Math.ceil(state.left)}s`, mid, mid + 16);
  ctx.textAlign = "start";
}

function startCycleSimulation() {
  stopCycleSimulation();
  const data = app.inferenceResult;
  if (!data) return;

  app.cycleSegments = buildCycleSegments(data.plan);
  app.cycleTotalSec = app.cycleSegments.reduce((s, seg) => s + seg.dur, 0) || 1;
  app.cyclePaused = false;
  app.cycleElapsedSec = 0;
  app.cycleStartMs = performance.now();
  btnToggleCycle.textContent = "Pause";

  let lastActivePhase = null;

  const tick = (now) => {
    if (app.phase !== "summary") return;
    if (!app.cyclePaused) {
      app.cycleElapsedSec = ((now - app.cycleStartMs) / 1000) % app.cycleTotalSec;
    } else {
      app.cycleStartMs = now - app.cycleElapsedSec * 1000;
    }

    const state = computeCycleState(app.cycleSegments, app.cycleElapsedSec);
    drawCrossroads(state, data.averages);

    cycleNowLabel.textContent = `${state.label} · ${state.sublabel} (${Math.ceil(state.left)}s)`;
    cycleTimeLabel.textContent = `${Math.floor(app.cycleElapsedSec)} / ${app.cycleTotalSec} s`;

    if (state.phase !== lastActivePhase) {
      lastActivePhase = state.phase;
      renderSummaryTables(data, state.phase);
    }

    app.cycleRafId = requestAnimationFrame(tick);
  };

  app.cycleRafId = requestAnimationFrame(tick);
}

function enterSummaryPhase() {
  stopVideoLoop();
  setPhase("summary");
  renderSummaryTables(app.inferenceResult, app.inferenceResult?.plan?.phases?.[0]?.phase || null);
  startCycleSimulation();
}

// ---- Background Inference Trigger & Polling ----
async function startAndPollInference() {
  if (app.pollTimer !== null) {
    clearInterval(app.pollTimer);
    app.pollTimer = null;
  }

  try {
    const startRes = await fetch("/api/inference/start", { method: "POST", body: "{}" });
    const initial = await startRes.json();
    await handleInferenceStatus(initial);
    if (initial.status === "done" || initial.status === "error") return;
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
    return;
  }

  app.pollTimer = setInterval(async () => {
    try {
      const res = await fetch("/api/inference/status");
      const st = await res.json();
      await handleInferenceStatus(st);
      if (st.status === "done" || st.status === "error") {
        clearInterval(app.pollTimer);
        app.pollTimer = null;
      }
    } catch (err) {
      setStatus(`Disconnected: ${err.message}`, true);
    }
  }, 250);
}

async function handleInferenceStatus(st) {
  if (st.status === "running" || st.status === "idle") {
    const pct = Math.round((st.progress || 0) * 100);
    topProgressEl.style.width = `${Math.max(3, pct)}%`;
    setStatus(`Inferring ${pct}%`);
    return;
  }

  if (st.status === "error") {
    topProgressEl.style.width = "0%";
    setStatus(`Error: ${st.error || "failed"}`, true);
    return;
  }

  if (st.status === "done") {
    topProgressEl.style.width = "100%";
    try {
      const res = await fetch("/api/inference/result");
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to load result");
      app.inferenceResult = data;
      setStatus("Ready");
      if (app.phase === "preview") {
        setPhase("ready");
      }
    } catch (err) {
      setStatus(`Error: ${err.message}`, true);
    }
  }
}

// ---- Controls ----
btnProcess.addEventListener("click", () => {
  if (!app.inferenceResult) return;
  startDetectedPlayback();
});

btnTogglePlay.addEventListener("click", () => {
  app.playPaused = !app.playPaused;
  btnTogglePlay.textContent = app.playPaused ? "Resume" : "Pause";
});

btnSkipSummary.addEventListener("click", () => {
  if (!app.inferenceResult) return;
  enterSummaryPhase();
});

btnReplayDetected.addEventListener("click", () => {
  if (!app.inferenceResult) return;
  startDetectedPlayback();
});

btnBackPreview.addEventListener("click", () => {
  stopCycleSimulation();
  setPhase(app.inferenceResult ? "ready" : "preview");
  setStatus(app.inferenceResult ? "Ready" : "Inferring…");
  startRawPreviewLoop();
});

btnToggleCycle.addEventListener("click", () => {
  app.cyclePaused = !app.cyclePaused;
  btnToggleCycle.textContent = app.cyclePaused ? "Resume" : "Pause";
});

btnRestartCycle.addEventListener("click", () => {
  startCycleSimulation();
});

// ---- Boot ----
async function boot() {
  initDOM();
  setPhase("preview");
  setStatus("Loading…");

  try {
    const res = await fetch("/api/info");
    const info = await res.json();
    app.info = info;
    app.classNames = info.class_names || [];
    app.sessionId = info.session_id || "";
    app.clips = info.clips || {};
    app.warnings = info.warnings || {};

    modelMetaEl.textContent =
      info.architecture === info.device
        ? info.architecture
        : `${info.architecture} · ${info.device}`;

    if (Object.keys(app.clips).length === 0) {
      for (const d of DIRS) {
        drawPlaceholder(d, app.warnings[d] || "No source", Boolean(app.warnings[d]));
      }
      setStatus("No valid video sources", true);
      return;
    }

    startProgressiveFrameLoader();
    startRawPreviewLoop();
    startAndPollInference();
  } catch (err) {
    setStatus(`Connection error: ${err.message}`, true);
  }
}

boot();
