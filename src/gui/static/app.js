// Adaptive traffic light demo (one cycle):
// 1) play the 4 original videos (no boxes),
// 2) show the cycle planned from the average counts and run it once on the junction,
// 3) replay the videos with bounding boxes + counts, then show the average counts.
"use strict";

const DIRS = ["north", "south", "east", "west"];
const NAMES = { north: "Bắc (North)", south: "Nam (South)", east: "Đông (East)", west: "Tây (West)" };
const LIGHT_TEXT = { red: "Đỏ", yellow: "Vàng", green: "Xanh" };
const STAGE_TEXT = { green: "Xanh", yellow: "Vàng", all_red: "Đỏ toàn phần" };
const PHASE_TEXT = { NS: "Bắc–Nam", EW: "Đông–Tây" };
const BOX_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"];
const COLOR = { red: "#e5484d", yellow: "#f5c542", green: "#30a46c", off: "#c8ccd2" };

const statusEl = document.getElementById("status");
let classNames = [];
let playTimer = null;
let warnings = {};  // per-approach source errors from the last Process

// ---- Setup: one panel per approach ----
for (const d of DIRS) {
  document.getElementById(d).innerHTML = `
    <h2>Chiều ${NAMES[d]}</h2>
    <canvas width="480" height="270"></canvas>
    <div class="meta">
      <span>Xe: <b class="count">–</b></span>
      <span class="light"><span class="dot"></span><span class="ltext">–</span></span>
    </div>`;
}
const panel = (d) => document.getElementById(d);

// All lights off: before Process and while the videos are being measured
const lightsOff = () => Object.fromEntries(DIRS.map((d) => [d, "off"]));
drawJunction({ lights: lightsOff(), label: "Chưa chạy" });
document.getElementById("centerInfo").innerHTML = "<p>Bấm Process để bắt đầu</p>";

// ---- Load model info (sources/timing come from the server's command line) ----
fetch("/api/info").then((r) => r.json()).then((info) => {
  classNames = info.class_names;
  document.getElementById("model").textContent =
    `Model: ${info.architecture}/${info.variant} · device ${info.device} · ` +
    (info.weights ? `weights ${info.weights}` : "CHƯA nạp weights (kết quả không có ý nghĩa)");
});

// ---- Process: run detection on the server, preload frames, then play ----
const button = document.getElementById("process");
button.addEventListener("click", async () => {
  clearInterval(playTimer);
  button.disabled = true;
  statusEl.textContent = "Đang chạy detector trên 4 video…";
  try {
    // Empty body: the server uses its own defaults for every setting
    const res = await fetch("/api/process", { method: "POST", body: "{}" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    warnings = data.warnings || {};
    statusEl.textContent = "Đang tải frame…";
    const images = await preload(data.directions);
    await playVideos(data, images, false);
    await runCycle(data.plan, data.averages);
    await playVideos(data, images, true);
    showAverages(data);
  } catch (err) {
    statusEl.textContent = "Lỗi: " + err.message;
  } finally {
    button.disabled = false;
  }
});

// Skipped approaches, appended to the status line
function warningText() {
  const dirs = Object.keys(warnings).map((d) => NAMES[d]);
  return dirs.length ? ` · Bỏ qua (lỗi nguồn): ${dirs.join(", ")}` : "";
}

// Fetch every processed frame as an Image before playback starts.
// Few requests at a time (plus retries) so the local server is not flooded.
async function preload(directions) {
  const out = {};
  const queue = [];
  for (const [d, info] of Object.entries(directions)) {
    out[d] = new Array(info.num_frames);
    for (let i = 0; i < info.num_frames; i++) queue.push([d, i]);
  }
  const total = queue.length;
  let done = 0;
  const loadOne = async (d, i) => {
    for (let attempt = 1; ; attempt++) {
      const img = new Image();
      img.src = `/api/frame?dir=${d}&i=${i}&t=${Date.now()}`;
      try {
        await img.decode();
        return img;
      } catch (err) {
        if (attempt >= 3) throw new Error(`không tải được frame ${i} của ${NAMES[d]}`);
      }
    }
  };
  const worker = async () => {
    while (queue.length) {
      const [d, i] = queue.shift();
      out[d][i] = await loadOne(d, i);
      done += 1;
      if (done % 50 === 0) statusEl.textContent = `Đang tải frame ${done}/${total}…`;
    }
  };
  await Promise.all(Array.from({ length: 8 }, worker));
  return out;
}

// ---- Steps 1 and 3: play the 4 videos; lights stay off ----
// Step 1 (withBoxes=false): original frames only. Step 3 (withBoxes=true): boxes,
// per-frame count and a running average over the frames shown so far.
function playVideos(data, images, withBoxes) {
  const steps = Math.max(...Object.values(data.directions).map((r) => r.num_frames));
  const sums = Object.fromEntries(DIRS.map((d) => [d, 0]));
  const label = withBoxes ? "Bước 3/3 · phát lại video có bounding box" : "Bước 1/3 · video gốc 4 hướng";
  drawJunction({ lights: lightsOff(), label: withBoxes ? "Phát lại" : "Video gốc" });
  document.getElementById("centerInfo").innerHTML = withBoxes
    ? "<p>Bước 3/3: phát lại 4 video kèm bounding box và số xe mỗi frame. Phát xong sẽ hiện số xe trung bình.</p>"
    : "<p>Bước 1/3: video gốc của 4 hướng (model đã chạy trên các video này để đếm xe).</p>";
  return new Promise((resolve) => {
    let step = 0;
    const render = () => {
      statusEl.textContent = `${label} (${step + 1}/${steps})` + warningText();
      for (const d of DIRS) {
        const info = data.directions[d];
        drawApproach(d, info, images[d], step, withBoxes);
        setLight(d, "off", null);
        if (!info || !withBoxes) { setCount(d, "–"); continue; }
        // A finished clip stays on its last frame and stops adding to the average
        const i = Math.min(step, info.num_frames - 1);
        if (step < info.num_frames) sums[d] += info.counts[i];
        const avg = sums[d] / Math.min(step + 1, info.num_frames);
        setCount(d, `${info.counts[i]} · TB ${avg.toFixed(1)}`);
      }
      step += 1;
      if (step >= steps) { clearInterval(playTimer); resolve(); }
    };
    render();
    playTimer = setInterval(render, data.dt * 1000);
  });
}

// ---- End: average vehicles per frame of each approach ----
function showAverages(data) {
  drawJunction({ lights: lightsOff(), label: "Kết quả" });
  const rows = DIRS.map((d) => {
    const info = data.directions[d];
    if (info) setCount(d, `TB ${data.averages[d].toFixed(2)}`);
    const frames = info ? info.num_frames : "–";
    const max = info ? Math.max(...info.counts) : "–";
    const avg = info ? data.averages[d].toFixed(2) : "– (không có video)";
    return `<tr><td>${NAMES[d]}</td><td>${frames}</td><td>${max}</td><td><b>${avg}</b></td></tr>`;
  }).join("");
  const ns = data.plan.phases[0], ew = data.plan.phases[1];
  document.getElementById("centerInfo").innerHTML = `
    <table>
      <tr><th>Hướng</th><th>Số frame</th><th>Nhiều nhất</th><th>Số xe TB / frame</th></tr>
      ${rows}
    </table>
    <p>Chu kỳ đã tính: Bắc–Nam xanh <b>${ns.green} s</b>, Đông–Tây xanh <b>${ew.green} s</b>,
      tổng <b>${data.plan.cycle_length} s</b>.</p>`;
  statusEl.textContent = "Hết demo." + warningText();
}

// ---- Step 2: run the planned cycle once, in real time ----
function runCycle(plan, averages) {
  // Flatten the plan into consecutive intervals: NS green, yellow, all-red, then EW
  const segments = [];
  for (const p of plan.phases) {
    for (const stage of ["green", "yellow", "all_red"]) {
      if (p[stage] > 0) segments.push({ phase: p.phase, approaches: p.approaches, stage, dur: p[stage] });
    }
  }
  const total = segments.reduce((sum, seg) => sum + seg.dur, 0);
  for (const d of DIRS) setCount(d, "–");  // averages are revealed at the end of step 3
  return new Promise((resolve) => {
    const t0 = performance.now();
    const render = () => {
      const t = (performance.now() - t0) / 1000;
      if (t >= total) {
        clearInterval(playTimer);
        drawJunction({ lights: lightsOff(), label: "Hết chu kỳ" });
        for (const d of DIRS) setLight(d, "off", null);
        showPlan(plan, averages, null);
        statusEl.textContent = `Đã chạy xong 1 chu kỳ (${total} s).` + warningText();
        return resolve();
      }
      const state = cycleState(segments, t);
      drawJunction(state);
      for (const d of DIRS) setLight(d, state.lights[d], state.countdown[d]);
      showPlan(plan, averages, state);
      statusEl.textContent = `Bước 2/3 · chạy chu kỳ đã tính (${Math.floor(t)}/${total} s)` + warningText();
    };
    render();
    playTimer = setInterval(render, 100);
  });
}

// Lights and per-approach countdowns at time t (seconds) inside the cycle
function cycleState(segments, t) {
  let k = 0, start = 0;
  while (t >= start + segments[k].dur) { start += segments[k].dur; k += 1; }
  const seg = segments[k];
  const left = start + seg.dur - t;
  const lights = {}, countdown = {};
  for (const d of DIRS) {
    const active = seg.approaches.includes(d);
    lights[d] = active && seg.stage !== "all_red" ? seg.stage : "red";
    if (active && seg.stage !== "all_red") {
      countdown[d] = Math.ceil(left);  // until green->yellow or yellow->red
    } else {
      // Red: wait until this approach's green starts (wrapping to the next cycle)
      let wait = left;
      for (let j = 1; j <= segments.length; j++) {
        const next = segments[(k + j) % segments.length];
        if (next.stage === "green" && next.approaches.includes(d)) break;
        wait += next.dur;
      }
      countdown[d] = Math.ceil(wait);
    }
  }
  return { lights, countdown, label: PHASE_TEXT[seg.phase], sublabel: STAGE_TEXT[seg.stage],
           phase: seg.phase, stage: seg.stage, left };
}

// ---- Centre info: the plan computed from the averages ----
function showPlan(plan, averages, state) {
  const avgText = (p) => p.approaches.map((d) => `${NAMES[d].split(" ")[0]} ${averages[d].toFixed(1)}`).join(", ");
  const rows = plan.phases.map((p) => `
    <tr${state && state.phase === p.phase ? ' class="active"' : ""}>
      <td>${PHASE_TEXT[p.phase]}</td><td>${avgText(p)}</td>
      <td>${p.green} s</td><td>${p.yellow} s</td><td>${p.all_red} s</td></tr>`).join("");
  const now = state ? `${PHASE_TEXT[state.phase]} · ${STAGE_TEXT[state.stage]} · còn ${Math.ceil(state.left)} s` : "đã xong";
  document.getElementById("centerInfo").innerHTML = `
    <table>
      <tr><th>Pha</th><th>Số xe TB / frame</th><th>Xanh</th><th>Vàng</th><th>Đỏ hết</th></tr>
      ${rows}
    </table>
    <p>Tổng chu kỳ: <b>${plan.cycle_length} s</b> · Đang chạy: <b>${now}</b></p>
    <p class="formula">Xanh = ${plan.timing.min_green} + ${plan.timing.sec_per_vehicle} × (số xe TB của hướng
      đông hơn), tối đa ${plan.timing.max_green} s</p>`;
}

// ---- One approach: video frame with boxes ----
function drawApproach(d, info, imgs, step, withBoxes) {
  const canvas = panel(d).querySelector("canvas");
  const ctx = canvas.getContext("2d");
  if (!info) {
    ctx.fillStyle = "#e9ecef"; ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = warnings[d] ? "#d1343a" : "#80868f"; ctx.font = "14px system-ui";
    ctx.fillText(warnings[d] ? "Lỗi nguồn: " + warnings[d] : "Không có nguồn video", 12, 24);
    return;
  }
  const i = Math.min(step, info.num_frames - 1);  // freeze on the last frame
  canvas.width = info.width; canvas.height = info.height;
  ctx.drawImage(imgs[i], 0, 0);
  if (!withBoxes) return;  // step 1 shows the original video only
  // Scale stroke/label with frame size so text stays readable when the canvas shrinks
  const fs = Math.max(13, Math.round(info.width / 55));
  ctx.lineWidth = Math.max(2, fs / 7); ctx.font = `${fs}px system-ui`;
  for (const [x1, y1, x2, y2, label, score] of info.detections[i]) {
    const color = BOX_COLORS[label % BOX_COLORS.length];
    ctx.strokeStyle = color; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const text = `${classNames[label] ?? label} ${score.toFixed(2)}`;
    const w = ctx.measureText(text).width + 6;
    const ty = Math.max(0, y1 - fs - 4);
    ctx.fillStyle = color; ctx.fillRect(x1, ty, w, fs + 4);
    ctx.fillStyle = "#fff"; ctx.fillText(text, x1 + 3, ty + fs);
  }
}

function setCount(d, text) {
  panel(d).querySelector(".count").textContent = text;
}

function setLight(d, light, countdown) {
  const el = panel(d);
  el.querySelector(".dot").className = "dot " + light;
  el.querySelector(".ltext").textContent = light === "off" ? "Đèn tắt" : `${LIGHT_TEXT[light]} · ${countdown} s`;
}

// ---- Centre: crossroads with crosswalks, 4 lights and countdowns ----
function drawJunction(s) {
  const c = document.getElementById("junction");
  const ctx = c.getContext("2d");
  const W = c.width, mid = W / 2, road = 120, h = road / 2;
  ctx.fillStyle = "#e3eadc"; ctx.fillRect(0, 0, W, W);  // light verge
  ctx.fillStyle = "#5b6068";
  ctx.fillRect(mid - h, 0, road, W);  // north-south road
  ctx.fillRect(0, mid - h, W, road);  // east-west road
  // Zebra crossings on the four edges of the box
  ctx.fillStyle = "#f4f4f4";
  for (let k = 0; k < 6; k++) {
    const p = mid - h + 6 + k * 19;
    ctx.fillRect(p, mid - h - 22, 10, 18);   // north
    ctx.fillRect(p, mid + h + 4, 10, 18);    // south
    ctx.fillRect(mid - h - 22, p, 18, 10);   // west
    ctx.fillRect(mid + h + 4, p, 18, 10);    // east
  }
  // Each light sits on its own road arm, on the road's centre axis, just outside
  // the crosswalk; its countdown is placed further out along the same axis
  const gap = h + 45;  // distance from the junction centre to the light
  const spots = {
    north: { dot: [mid, mid - gap], text: [mid, mid - gap - 20] },
    south: { dot: [mid, mid + gap], text: [mid, mid + gap + 29] },
    west: { dot: [mid - gap, mid], text: [mid - gap - 34, mid + 5] },
    east: { dot: [mid + gap, mid], text: [mid + gap + 34, mid + 5] },
  };
  ctx.font = "bold 13px system-ui"; ctx.textAlign = "center";
  for (const d of DIRS) {
    const [x, y] = spots[d].dot;
    ctx.beginPath(); ctx.arc(x, y, 11, 0, 2 * Math.PI);
    ctx.fillStyle = COLOR[s.lights[d]]; ctx.fill();
    ctx.fillStyle = "#fff";  // countdown sits on the dark road
    if (s.countdown) ctx.fillText(`${s.countdown[d]}s`, ...spots[d].text);
    ctx.fillStyle = s.lights[d] === "off" ? "#1c2024" : "#fff";
    ctx.fillText(d[0].toUpperCase(), x, y + 4);
  }
  ctx.fillStyle = "#fff"; ctx.textAlign = "center";
  ctx.font = "bold 15px system-ui";
  ctx.fillText(s.label, mid, s.sublabel ? mid - 2 : mid + 5);
  if (s.sublabel) { ctx.font = "13px system-ui"; ctx.fillText(s.sublabel, mid, mid + 16); }
  ctx.textAlign = "start";
}
