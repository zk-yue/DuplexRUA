"""Interactive real-time RUA Dashboard HTML/CSS/JS (preset command switching, no ASR)."""

RUA_WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>DuplexRUA — Real-Time Command Switching Console</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111b2e;
    --panel-2: #0a101d;
    --border: #253451;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 16px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 14px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }
  h1 { margin: 0; font-size: 18px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .badge {
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: var(--panel);
    border: 1px solid var(--border);
  }
  .badge.ok { background: rgba(34,197,94,0.16); color: #86efac; border-color: rgba(34,197,94,0.45); }
  .badge.busy { background: rgba(56,189,248,0.18); color: #7dd3fc; border-color: rgba(56,189,248,0.5); }
  .badge.warn { background: rgba(245,158,11,0.16); color: #fcd34d; border-color: rgba(245,158,11,0.45); }
  .badge.purple { background: rgba(167,139,250,0.16); color: #ddd6fe; border-color: rgba(167,139,250,0.45); }
  .badge.stopped { background: rgba(239,68,68,0.16); color: #fecaca; border-color: var(--red); }

  .layout {
    display: grid;
    grid-template-columns: minmax(480px, 1.35fr) minmax(380px, 1fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 1100px) { .layout { grid-template-columns: 1fr; } }

  .layout > div { min-width: 0; overflow-wrap: anywhere; }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    margin-bottom: 14px;
  }
  .card h2 {
    margin: 0 0 10px 0;
    font-size: 13px;
    color: #f8fafc;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .cam-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .cam-box { text-align: center; }
  .cam-box span { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  #spatial-panel { margin-top: 12px; }
  #spatial-controls { align-self: center; min-width: 0; color: var(--muted); font-size: 12px; line-height: 1.6; }
  #spatial-controls a { color: var(--accent); }
  #spatial-controls .row { flex-wrap: wrap; }
  #spatial-frame { color: var(--text); font-weight: 600; }
  #spatial-reading { margin: 6px 0; font-variant-numeric: tabular-nums; }
  #spatial-reading.held { color: #fcd34d; }
  #cam-d435.measurable { cursor: crosshair; object-fit: fill; }
  #spatial-source { position: relative; }
  #spatial-point {
    position: absolute; width: 12px; height: 12px; border: 2px solid white; border-radius: 50%;
    box-shadow: 0 0 0 1px #0b1120; transform: translate(-50%, -50%); pointer-events: none;
  }
  @media (max-width: 600px) { #spatial-panel .cam-grid { grid-template-columns: 1fr; } }
  .cam-img {
    width: 100%;
    aspect-ratio: 4 / 3;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: #020617;
    object-fit: cover;
    display: block;
  }
  .goal-banner {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 10px;
  }
  .goal-banner .title { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .goal-banner .text { font-size: 16px; font-weight: 600; color: #f8fafc; margin-top: 3px; }
  .goal-banner .say { font-size: 13px; color: #7dd3fc; margin-top: 5px; }

  .planner {
    margin-bottom: 10px;
    padding: 9px 12px;
    border-left: 4px solid var(--purple);
    border-radius: 8px;
    background: rgba(167,139,250,0.08);
    line-height: 1.5;
  }
  .planner.stopped { border-color: var(--red); background: rgba(239,68,68,0.12); }
  .planner.stopped #planner-advice { color: #fecaca; font-weight: 600; }
  #planner-details { font-size: 12px; color: var(--muted); }

  #understanding { line-height: 1.5; }
  #understanding h2 { flex-wrap: wrap; gap: 6px; margin-bottom: 5px; }
  #understanding-badge { text-transform: none; letter-spacing: normal; }
  #understanding-stats { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
  #understanding-strategy { margin: 8px 0; }
  #understanding summary { color: var(--accent); cursor: pointer; font-size: 13px; }
  #understanding dl {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr);
    gap: 6px 12px;
    margin: 8px 0 0;
    font-size: 13px;
  }
  #understanding dt { color: var(--muted); }
  #understanding dd { margin: 0; }

  .metric-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  .metric {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }
  .metric .k { font-size: 11px; color: var(--muted); }
  .metric .v { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; margin-top: 2px; }

  .preset-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  button {
    cursor: pointer;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 12px;
    background: #1e293b;
    color: #f8fafc;
    font-weight: 600;
    font-size: 13px;
    text-align: left;
    transition: background 0.12s, border-color 0.12s, transform 0.06s;
  }
  button:hover { background: #293851; border-color: #475569; }
  button:active { transform: translateY(1px); }
  button.preset-btn { display: flex; flex-direction: column; gap: 2px; }
  button.preset-btn .sub { font-size: 11px; font-weight: 400; color: var(--muted); }
  button.preset-btn.active { border-color: var(--accent); background: rgba(56,189,248,0.14); }
  button.primary { background: #0284c7; border-color: #38bdf8; text-align: center; }
  button.primary:hover { background: #0369a1; }
  button.danger { background: #991b1b; border-color: #ef4444; text-align: center; }
  button.danger:hover { background: #b91c1c; }
  button.warn { background: #92400e; border-color: #f59e0b; text-align: center; }
  button.warn:hover { background: #b45309; }

  .row { display: flex; gap: 8px; align-items: center; margin-top: 10px; }
  input[type="text"], select {
    flex: 1;
    min-width: 0;
    padding: 8px 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    font-size: 13px;
  }
  .log-box {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    height: 290px;
    overflow-y: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    line-height: 1.5;
    white-space: pre-wrap;
  }
  .log-box:empty::before { content: "Waiting for activity…"; color: var(--muted); }
  .log-line { margin-bottom: 5px; border-bottom: 1px dashed rgba(148,163,184,0.12); padding-bottom: 4px; }
  .c-preempt { color: #fcd34d; font-weight: 600; }
  .c-action { color: #7dd3fc; }
  .c-ok { color: #86efac; }
  .c-reflect { color: #ddd6fe; }
  .c-err { color: #fca5a5; }
  .c-dim { color: var(--muted); }
  .toggle-row { display: flex; gap: 10px; align-items: center; font-size: 12px; color: var(--muted); }
  @media (max-width: 600px) {
    .metric-grid { grid-template-columns: 1fr 1fr; }
    .row, .card h2 { flex-wrap: wrap; gap: 6px; }
  }
</style>
</head>
<body>
<header>
  <h1>DuplexRUA <span style="font-size:12px;font-weight:500;color:var(--muted);">A Real-Time Full-Duplex Inference Framework for Robot-Use Agents</span></h1>
  <div class="badges">
    <span id="state-badge" class="badge">Connecting...</span>
    <span id="model-badge" class="badge purple">VLM · RGB + pose</span>
    <span id="rt-badge" class="badge ok">Control · --</span>
    <span id="preempt-badge" class="badge">Preemptions: 0</span>
  </div>
</header>

<div class="layout">
  <!-- Left: Dual Cameras + Active Goal + Real Proprioception -->
  <div>
    <div class="card">
      <h2>
        <span>Live cameras · 640 × 480</span>
        <label class="toggle-row">
          <input type="checkbox" id="chk-vlm-overlay" /> Show VLM Pixel Ruler
        </label>
      </h2>
      <div class="cam-grid">
        <div class="cam-box">
          <span>Front D435 RGB</span>
          <div id="spatial-source">
            <img id="cam-d435" class="cam-img" alt="Front D435" />
            <div id="spatial-point" aria-hidden="true" hidden></div>
          </div>
        </div>
        <div class="cam-box">
          <span>Wrist Camera RGB</span>
          <img id="cam-wrist" class="cam-img" alt="Wrist Camera" />
        </div>
      </div>
      <section id="spatial-panel" aria-labelledby="spatial-title" hidden>
        <div class="cam-grid">
          <div class="cam-box">
            <span id="spatial-title"></span>
            <img id="cam-spatial" class="cam-img" alt="Spatial view" />
          </div>
          <div id="spatial-controls">
            <div id="spatial-frame"></div>
            <div id="spatial-reading" role="status"></div>
            <button id="spatial-resume" hidden>Resume live cameras</button>
            <div id="spatial-files" hidden>
              <div class="row">
                <a id="spatial-depth" download>Depth PNG · mm</a>
                <a id="spatial-cloud" download>RGB point cloud · PLY</a>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>

    <div class="card">
      <h2>
        Active goal &amp; robot state
        <span id="planner-badge" class="badge" hidden></span>
      </h2>
      <div class="goal-banner">
        <div class="title">Active Command (Click any preset on the right to preempt immediately)</div>
        <div class="text" id="active-goal">Idle — click a preset command to begin</div>
        <div class="say" id="assistant-say"></div>
      </div>
      <div id="planner" class="planner" hidden>
        <div id="planner-advice" role="status"></div>
        <div id="planner-details"></div>
      </div>
      <div class="metric-grid">
        <div class="metric"><div class="k">EEF TCP (m)</div><div class="v" id="m-tcp">--</div></div>
        <div class="metric"><div class="k">EEF RPY (°)</div><div class="v" id="m-yaw">--</div></div>
        <div class="metric"><div class="k">Gripper Gap</div><div class="v" id="m-gap">--</div></div>
        <div class="metric"><div class="k">Sim Clock / RTF</div><div class="v" id="m-clock">--</div></div>
      </div>
      <div style="margin-top:8px;font-size:12px;color:var(--muted);" id="bench-line">
        Offline Benchmark Eval (hidden from LLM): --
      </div>
      <div style="margin-top:4px;font-size:12px;color:#7dd3fc;display:none;" id="rt-metrics-line">
        Realtime Metrics: --
      </div>
    </div>

    <div class="card" id="conveyor-card" style="display:none;">
      <h2>
        <span>Conveyor belt control</span>
        <span id="belt-badge" class="badge">PAUSED · 0.03 m/s</span>
      </h2>
      <div class="row" style="margin-top:0;">
        <button class="primary" id="btn-belt-toggle" onclick="toggleBelt()">▶ 启动传送带</button>
        <button onclick="setBeltSpeed(0.02)">0.02 m/s</button>
        <button onclick="setBeltSpeed(0.03)">0.03 m/s</button>
        <button onclick="setBeltSpeed(0.05)">0.05 m/s</button>
        <button class="warn" onclick="setBeltSpeed(0.08)">0.08 m/s</button>
      </div>
    </div>

    <section class="card" id="understanding" aria-labelledby="understanding-title" hidden>
      <h2>
        <span id="understanding-title">System 0 · Task understanding</span>
        <span class="badge" id="understanding-badge" role="status"></span>
      </h2>
      <div id="understanding-stats"></div>
      <div id="understanding-context" hidden>
        <div id="understanding-strategy"></div>
        <details>
          <summary>Observation details</summary>
          <dl>
            <dt>Goal</dt><dd id="context-goal"></dd>
            <dt>Scene</dt><dd id="context-scene"></dd>
            <dt>Motion</dt><dd id="context-motion"></dd>
            <dt>Risks</dt><dd id="context-risks"></dd>
            <dt>Success</dt><dd id="context-success"></dd>
            <dt>Uncertainty</dt><dd id="context-uncertainty"></dd>
          </dl>
        </details>
      </div>
    </section>
  </div>

  <!-- Right: Instant Preset Switching + Auto-Switch Demo + Live SSE Timeline -->
  <div>
    <div class="card">
      <h2>
        <span>Preset Commands (Instant Mid-Task Switch)</span>
        <span style="font-size:11px;color:var(--muted);">No ASR · 1-Click Preempt</span>
      </h2>
      <div class="preset-grid" id="preset-grid"></div>
      <div class="row">
        <input id="custom-cmd" type="text" placeholder="输入自定义指令（执行中发送会立即打断切换）..." />
        <button class="primary" onclick="sendCustomCommand()">Send / Switch</button>
      </div>
      <div class="row" id="stack-demo-row">
        <button class="warn" style="flex:1;" onclick="runAutoSwitchDemo('on_approach')">
          ⚡ 抓前转向切换: 红→绿 ⏩ 蓝→绿
        </button>
        <button class="warn" style="flex:1;" onclick="runAutoSwitchDemo('on_grasp')">
          ⚡ 抓起后打断切换: 红→绿 ⏩ 蓝→绿
        </button>
      </div>
      <div class="row">
        <button class="danger" onclick="stopNow()">Stop / Halt</button>
        <button onclick="resetScene(true)">Reset (Random)</button>
        <button onclick="resetScene(false)">Reset (Fixed)</button>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>Live RUA Stream · Actions, Plans &amp; Checks</span>
        <button style="padding:3px 8px;font-size:11px;" onclick="clearLog()">Clear</button>
      </h2>
      <div id="log-box" class="log-box"></div>
    </div>
  </div>
</div>

<script>
let currentGoal = null;
let currentScene = "stack";
let beltRunning = false;
let presetsRendered = false;
let streamDeltaBuf = "";
let streamLineEl = null;
let requestedState = 0;
let renderedState = 0;
let spatialMode = "";
let spatialBusy = false;
let spatialHeld = false;
let sampleRequest = 0;

function appendLog(text, cls = "") {
  streamLineEl = null;
  streamDeltaBuf = "";
  const box = document.getElementById("log-box");
  const div = document.createElement("div");
  div.className = "log-line " + cls;
  div.textContent = text;
  box.appendChild(div);
  while (box.children.length > 200) box.removeChild(box.firstChild);
  box.scrollTop = box.scrollHeight;
}

function appendStreamDelta(delta) {
  const box = document.getElementById("log-box");
  if (!streamLineEl) {
    streamLineEl = document.createElement("div");
    streamLineEl.className = "log-line c-dim";
    box.appendChild(streamLineEl);
  }
  streamDeltaBuf += delta;
  streamLineEl.textContent = `[VLM stream] ${streamDeltaBuf}`;
  box.scrollTop = box.scrollHeight;
}

function clearLog() {
  document.getElementById("log-box").replaceChildren();
  streamLineEl = null;
  streamDeltaBuf = "";
}

function renderPresets(presets) {
  const grid = document.getElementById("preset-grid");
  if (!presetsRendered) {
    grid.replaceChildren();
    presets.forEach(p => {
      const btn = document.createElement("button");
      btn.className = "preset-btn";
      btn.dataset.cmd = p.command;
      const label = document.createElement("span");
      label.textContent = p.label;
      const command = document.createElement("span");
      command.className = "sub";
      command.textContent = p.command;
      btn.append(label, command);
      btn.onclick = () => sendCommand(p.command, "preset");
      grid.appendChild(btn);
    });
    presetsRendered = true;
  }
  grid.querySelectorAll("button.preset-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.cmd === currentGoal);
  });
}

function renderPlanner(p) {
  const badge = document.getElementById("planner-badge");
  const panel = document.getElementById("planner");
  badge.hidden = !p;
  panel.hidden = !p?.enabled;
  if (!p?.enabled) {
    badge.textContent = "Slow planner off";
    badge.className = "badge";
    return;
  }
  const stopped = !!p.stop_reason;
  const state = stopped ? "stopped" : p.in_flight ? "planning" : "idle";
  badge.textContent = `Slow planner · ${state}`;
  badge.className = "badge " + (stopped ? "stopped" : p.in_flight ? "purple" : "");
  panel.classList.toggle("stopped", stopped);
  const advice = document.getElementById("planner-advice");
  const text = stopped ? `Emergency stop · ${p.stop_reason}` : p.advice || "No current advice";
  if (advice.textContent !== text) advice.textContent = text;
  const details = [p.model, `Updates ${p.updates}`, `Errors ${p.errors}`];
  if (!stopped && p.advice && Number.isFinite(p.age_s)) details.push(`Frame age ${p.age_s.toFixed(1)} s`);
  document.getElementById("planner-details").textContent = details.filter(Boolean).join(" · ");
}

function renderUnderstanding(u, usage, epoch) {
  const card = document.getElementById("understanding");
  const control = u?.state === "control";
  const replay = u?.mode === "replay";
  card.hidden = !control && (!u?.enabled || u.state === "off");
  const context = document.getElementById("understanding-context");
  const brief = ["ready", "late", "restoring"].includes(u?.state) ? u.context : null;
  context.hidden = !brief;
  if (!brief || card.dataset.epoch !== String(epoch)) card.querySelector("details").open = false;
  card.dataset.epoch = epoch;
  if (card.hidden) return;

  const released = Number.isFinite(u.wait_ms);
  const pending = ["observing", "analyzing", "restoring"].includes(u.state);
  const labels = {
    observing: "Observing", analyzing: "Analyzing", ready: "Ready", late: "Ready after timeout",
    expired: "Summary expired", error: "Analysis failed", cancelled: "Cancelled",
    control: released ? "Delay only · no summary" : "Waiting · delay only",
  };
  if (replay) Object.assign(labels, {
    observing: "Pass 1 · Observing with arm held",
    analyzing: "Analyzing full pass",
    restoring: "Restoring initial layout",
    ready: "Pass 2 · Summary available",
    error: "Stopped · Replay failed",
  });
  const badge = document.getElementById("understanding-badge");
  const label = pending && released ? "Wait timed out · analyzing in background" : labels[u.state];
  if (badge.textContent !== label) badge.textContent = label || u.state;
  badge.className = "badge " + (u.state === "ready" ? "ok" : pending && !released ? "busy" : "warn");
  const stats = [];
  if (u.model && !control) stats.push(u.model);
  if (replay) {
    stats.push(`Front views ${u.samples_collected}/${u.sample_count}`);
    if (Number.isFinite(u.duration_s)) stats.push(`Pass length ${u.duration_s.toFixed(1)} sim s`);
    if (u.failure) stats.push(u.failure + " · Check setup and reset before retrying");
  }
  if (released) stats.push(`Wait ${Math.round(u.wait_ms)} ms`);
  if (Number.isFinite(u.elapsed_ms)) stats.push(`Analysis ${Math.round(u.elapsed_ms)} ms`);
  if (!control) stats.push(`Fast reads ${u.fast_reads}`, `Planner reads ${u.planner_reads}`);
  if (!control && usage) stats.push(`Session tokens ${usage.input_tokens} in / ${usage.output_tokens} out`);
  if (brief?.motion_state) stats.push(`Observed target motion: ${brief.motion_state}`);
  if (brief?.motion && replay) stats.push("Motion trend from pass 1");
  if (brief?.motion && !replay && !u.motion_fresh) stats.push("Motion estimate expired");
  const metrics = document.getElementById("understanding-stats");
  const text = stats.join(" · ");
  if (metrics.textContent !== text) metrics.textContent = text;
  if (!brief) return;

  const strategy = document.getElementById("understanding-strategy");
  if (strategy.textContent !== brief.strategy) strategy.textContent = brief.strategy;
  for (const key of ["goal", "scene", "motion", "risks", "success", "uncertainty"]) {
    const field = document.getElementById("context-" + key);
    const stale = key === "motion" && !replay && !u.motion_fresh;
    const value = stale ? "Expired · check the latest frames" : brief[key] || "—";
    field.classList.toggle("c-preempt", stale);
    if (field.textContent !== value) field.textContent = value;
  }
}

function renderStatus(s, request = ++requestedState) {
  // A delayed poll must not overwrite a newer emergency stop or goal switch.
  if (!s || request < renderedState) return;
  renderedState = request;
  currentGoal = s.current_goal;
  const sceneChanged = s.scene && s.scene !== currentScene;
  if (sceneChanged) {
    currentScene = s.scene;
    presetsRendered = false;
  }
  if (s.presets) renderPresets(s.presets);

  const isConveyor = (s.scene === "conveyor") || !!s.conveyor;
  const preview = s.understanding?.mode === "replay" && s.state === "running"
    && !Number.isFinite(s.understanding.execution_sim_t);
  document.querySelectorAll("#conveyor-card button").forEach(b => b.disabled = preview);
  document.getElementById("conveyor-card").style.display = isConveyor ? "block" : "none";
  document.getElementById("stack-demo-row").style.display = isConveyor ? "none" : "flex";
  const rtMetricsEl = document.getElementById("rt-metrics-line");
  rtMetricsEl.style.display = isConveyor ? "block" : "none";
  if (isConveyor && s.conveyor) {
    beltRunning = !!s.conveyor.running;
    const sp = Number(s.conveyor.speed_mps || 0).toFixed(2);
    const bBadge = document.getElementById("belt-badge");
    bBadge.textContent = `${beltRunning ? "RUNNING" : "ARMED"} · ${sp} m/s`;
    bBadge.className = "badge " + (beltRunning ? "busy" : "warn");
    document.getElementById("btn-belt-toggle").textContent = beltRunning ? "⏸ 暂停传送带" : "▶ 启动传送带";
  }
  if (isConveyor && s.realtime_metrics) {
    const rm = s.realtime_metrics;
    const fa = rm.first_action_latency_ms !== null ? `${rm.first_action_latency_ms}ms` : "--";
    const tg = rm.time_to_grasp_s !== null ? `${rm.time_to_grasp_s}s` : "--";
    const tc = rm.time_to_complete_s !== null ? `${rm.time_to_complete_s}s` : "--";
    const ttft = rm.avg_vlm_ttft_ms !== null ? `${rm.avg_vlm_ttft_ms}ms` : "--";
    const exec = Number.isFinite(rm.execution_first_action_ms) ? ` | pass 2 first_act=${rm.execution_first_action_ms}ms` : "";
    rtMetricsEl.textContent = preview ? "Observation only · execution metrics start on pass 2" :
      `Realtime Metrics: first_act=${fa}${exec} | grasp=${tg} | complete=${tc} | avg_TTFT=${ttft} | missed=${rm.target_missed}`;
  }

  renderPlanner(s.planner);
  renderUnderstanding(s.understanding, s.usage?.understanding, s.goal_epoch);
  const stopped = s.planner?.stop_reason;
  const stBadge = document.getElementById("state-badge");
  stBadge.textContent = stopped ? "EMERGENCY STOP" : `State: ${s.state.toUpperCase()}`;
  const stateStyle = s.state === "running" ? "busy" : s.state === "idle" ? "ok" : "warn";
  stBadge.className = "badge " + (stopped ? "stopped" : stateStyle);

  const modeTag = s.control_mode === "delta" ? "6-DoF Delta" : "Primitive";
  const model = s.planner?.enabled ? `Fast · ${s.model}` : s.model;
  const spatial = ["depth", "cloud"].includes(s.spatial_mode) ? s.spatial_mode : "";
  if (spatial !== spatialMode) {
    spatialMode = spatial;
    document.getElementById("spatial-panel").hidden = !spatial;
    document.getElementById("spatial-title").textContent =
      spatial === "cloud" ? "Point cloud · top-down height" : "Front depth · optical Z";
    resumeCameras();
  }
  const sensor = spatial ? `RGB + ${spatial} + pose` : "RGB + pose";
  document.getElementById("model-badge").textContent = `${model} · ${modeTag} · ${sensor}`;
  document.getElementById("preempt-badge").textContent =
    s.last_preempt_ms !== null
      ? `Preemptions: ${s.preemptions} (${s.last_preempt_ms} ms)`
      : `Preemptions: ${s.preemptions}`;

  document.getElementById("active-goal").textContent =
    s.current_goal || (stopped ? "Motion halted by slow planner" : "Idle — click a preset command to begin");
  document.getElementById("assistant-say").textContent = s.last_say ? `🤖 ${s.last_say}` : "";

  const p = s.proprioception || {};
  if (p.eef_pose) {
    const pos = p.eef_pose.position;
    document.getElementById("m-tcp").textContent = `${pos[0].toFixed(3)}, ${pos[1].toFixed(3)}, ${pos[2].toFixed(3)}`;
    const rpy = p.eef_pose.rpy_deg;
    document.getElementById("m-yaw").textContent = rpy
      ? `${rpy[0].toFixed(1)} / ${rpy[1].toFixed(1)} / ${rpy[2].toFixed(1)}°`
      : `${p.eef_pose.yaw_deg.toFixed(1)}°`;
  }
  if (p.gripper) {
    document.getElementById("m-gap").textContent = `${p.gripper.gap_mm.toFixed(1)} mm (${p.gripper.command.toFixed(2)})`;
  }
  if (p.timing) {
    const rtf = p.timing.realtime_factor.toFixed(2);
    const ms = p.timing.avg_step_ms.toFixed(1);
    document.getElementById("m-clock").textContent = `${p.timing.sim_time_s.toFixed(1)}s · ${rtf}x`;
    const rtb = document.getElementById("rt-badge");
    rtb.textContent = `Control · ${ms} ms (${rtf}x)`;
    rtb.className = "badge " + (p.timing.realtime_factor >= 0.94 ? "ok" : "warn");
  }
  const b = s.benchmark || {};
  const evalText = b.goal_eval ? `${b.goal_eval.summary} [completed=${b.goal_eval.completed}]` : "idle";
  const heldText = b.held_cube ? ` | oracle_held=${b.held_cube}` : "";
  document.getElementById("bench-line").textContent = preview ? "Scoring paused during task understanding" :
    `Offline Benchmark Eval (hidden from LLM): ${evalText}${heldText}`;
}

async function postJson(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body || {}),
  });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || resp.statusText);
  return data;
}

async function sendCommand(command, source = "preset") {
  try {
    await postJson("/api/rua/command", {command, source});
  } catch (err) {
    appendLog(`[ERR] ${err.message}`, "c-err");
  }
}

function sendCustomCommand() {
  const inp = document.getElementById("custom-cmd");
  const cmd = inp.value.trim();
  if (!cmd) return;
  sendCommand(cmd, "custom");
  inp.value = "";
}

async function runAutoSwitchDemo(trigger = "on_approach") {
  try {
    await postJson("/api/rua/scenario", {
      initial_goal: "把红色放到绿色物块上",
      switched_goal: "把蓝色放到绿色物块上",
      trigger,
    });
  } catch (err) {
    appendLog(`[ERR] ${err.message}`, "c-err");
  }
}

async function stopNow() {
  try { await postJson("/api/rua/stop", {reason: "user_stop"}); }
  catch (err) { appendLog(`[ERR] ${err.message}`, "c-err"); }
}

async function resetScene(randomize) {
  try {
    const st = await postJson("/api/rua/reset", {randomize_cubes: randomize});
    if (spatialMode) resumeCameras();
    renderStatus(st);
  } catch (err) {
    appendLog(`[ERR] ${err.message}`, "c-err");
  }
}

async function toggleBelt() {
  try {
    await postJson("/api/rua/conveyor", {running: !beltRunning});
    pollState();
  } catch (err) {
    appendLog(`[ERR] ${err.message}`, "c-err");
  }
}

async function setBeltSpeed(speed) {
  try {
    await postJson("/api/rua/conveyor", {speed});
    pollState();
  } catch (err) {
    appendLog(`[ERR] ${err.message}`, "c-err");
  }
}

function resumeCameras() {
  ++sampleRequest;
  spatialHeld = false;
  document.getElementById("spatial-point").hidden = true;
  const front = document.getElementById("cam-d435");
  front.onclick = null;
  front.classList.remove("measurable");
  document.getElementById("spatial-resume").hidden = true;
  const reading = document.getElementById("spatial-reading");
  reading.classList.remove("held");
  reading.textContent = "Click the front RGB view to hold the images and measure a point. The simulation keeps running.";
  refreshCameras();
}

async function inspectPixel(event, frame) {
  const img = event.currentTarget;
  const rect = img.getBoundingClientRect();
  const {width, height} = frame.metadata;
  const u = Math.floor((event.clientX - rect.left - img.clientLeft) * width / (rect.width - 2 * img.clientLeft));
  const v = Math.floor((event.clientY - rect.top - img.clientTop) * height / (rect.height - 2 * img.clientTop));
  if (u < 0 || v < 0 || u >= width || v >= height) return;
  const request = ++sampleRequest;
  spatialHeld = true;
  const point = document.getElementById("spatial-point");
  point.style.left = `${(u + 0.5) * 100 / width}%`;
  point.style.top = `${(v + 0.5) * 100 / height}%`;
  point.hidden = false;
  document.getElementById("spatial-resume").hidden = false;
  const reading = document.getElementById("spatial-reading");
  reading.classList.add("held");
  const note = "Images held · Simulation continues. ";
  reading.textContent = note + "Reading pixel…";
  try {
    const response = await fetch(`/api/spatial?seq=${frame.seq}&u=${u}&v=${v}`);
    const data = await response.json();
    if (request !== sampleRequest) return;
    if (!response.ok || data.seq !== frame.seq) throw new Error();
    const valid = Number.isFinite(data.depth_m) && data.xyz_m?.every(Number.isFinite);
    const value = valid
      ? `Depth ${data.depth_m.toFixed(3)} m · World XYZ (${data.xyz_m.map(n => n.toFixed(3)).join(", ")}) m`
      : "No depth reading";
    reading.textContent = note + `Pixel (${u}, ${v}) · ${value}`;
  } catch (_) {
    if (request === sampleRequest) reading.textContent = note + "Frame unavailable. Resume and try again.";
  }
}

document.getElementById("spatial-resume").onclick = resumeCameras;

async function refreshSpatial(vlm) {
  if (spatialBusy || spatialHeld) return;
  spatialBusy = true;
  const request = sampleRequest;
  try {
    const reply = await fetch("/api/spatial");
    if (!reply.ok) throw new Error();
    const frame = await reply.json();
    const urls = {
      "cam-d435": `/api/camera/${vlm ? "d435_vlm" : "d435"}.jpg`,
      "cam-wrist": `/api/camera/${vlm ? "wrist_vlm" : "wrist"}.jpg`,
      "cam-spatial": "/api/spatial/view.jpg",
    };
    // Swap all three images in one render, so clicks always refer to the displayed frame.
    const views = await Promise.all(Object.entries(urls).map(async ([id, url]) => {
      const image = new Image();
      image.id = id;
      image.className = "cam-img";
      image.alt = document.getElementById(id).alt;
      image.src = `${url}?seq=${frame.seq}`;
      await image.decode();
      return image;
    }));
    if (request !== sampleRequest || frame.mode !== spatialMode) return;
    views[0].classList.add("measurable");
    views[0].onclick = event => inspectPixel(event, frame);
    views.forEach(image => document.getElementById(image.id).replaceWith(image));
    document.getElementById("spatial-frame").textContent =
      `Frame #${frame.seq} · ${frame.sim_time_s.toFixed(2)} sim s`;
    for (const [kind, ext] of [["depth", "png"], ["cloud", "ply"]]) {
      const link = document.getElementById(`spatial-${kind}`);
      link.href = `/api/spatial/${kind}.${ext}?seq=${frame.seq}`;
      link.download = `${kind}-${frame.seq}.${ext}`;
    }
    document.getElementById("spatial-files").hidden = false;
  } catch (_) {
    if (request !== sampleRequest) return;
    document.getElementById("spatial-frame").textContent = "Waiting for synchronized frames…";
    document.getElementById("spatial-files").hidden = true;
  } finally {
    spatialBusy = false;
  }
}

function refreshCameras() {
  const ts = Date.now();
  const vlm = document.getElementById("chk-vlm-overlay").checked;
  if (spatialMode) return refreshSpatial(vlm);
  document.getElementById("cam-d435").src = `/api/camera/${vlm ? "d435_vlm" : "d435"}.jpg?t=${ts}`;
  document.getElementById("cam-wrist").src = `/api/camera/${vlm ? "wrist_vlm" : "wrist"}.jpg?t=${ts}`;
}

async function pollState() {
  const request = ++requestedState;
  try {
    const r = await fetch("/api/state");
    if (r.ok) renderStatus(await r.json(), request);
  } catch (_) {}
}

function logPlannerEvent(msg, t) {
  const tag = `[${t}] PLAN #${msg.epoch}.${msg.request_id}`;
  switch (msg.kind) {
    case "planner.started":
      appendLog(`${tag} started`, "c-reflect");
      break;
    case "planner.updated":
      appendLog(`${tag} (${msg.elapsed_ms} ms) · ${msg.advice || msg.reason || "No advice"}`, "c-reflect");
      break;
    case "planner.used":
      appendLog(`${tag} read by fast step ${msg.step} (age ${msg.age_s} s)`, "c-action");
      return;
    case "planner.expired":
      appendLog(`${tag} skipped · Frame #${msg.seq} too old`, "c-preempt");
      break;
    case "planner.error":
      appendLog(`${tag} failed · ${msg.error}`, "c-err");
      break;
    case "planner.stopped":
      appendLog(`${tag} EMERGENCY STOP (${msg.elapsed_ms} ms) · ${msg.reason}`, "c-err");
      break;
  }
  pollState();
}

function logUnderstandingEvent(msg, t) {
  const tag = `[${t}] SYSTEM 0 #${msg.epoch}`;
  switch (msg.kind) {
    case "understanding.started":
      appendLog(`${tag} ${msg.control ? "delay only" : "observing"}`, "c-action");
      break;
    case "understanding.pass_started":
      appendLog(`${tag} pass ${msg.pass_number} · ${msg.pass_number === 1 ? "observe" : "execute"}`, "c-action");
      break;
    case "understanding.sampled":
      appendLog(`${tag} full pass captured · ${msg.images.length} images, waiting for summary`, "c-reflect");
      break;
    case "understanding.released":
      appendLog(`${tag} execution released after ${msg.wait_ms} ms · ${msg.reason}`, "c-action");
      break;
    case "understanding.updated":
      appendLog(`${tag} summary ready in ${msg.elapsed_ms} ms${msg.late ? " (late)" : ""}`, "c-ok");
      break;
    case "understanding.used":
      appendLog(`${tag} summary read by ${msg.consumer} · turn ${msg.turn}`, "c-reflect");
      return;
    case "understanding.error":
      appendLog(`${tag} analysis failed · ${msg.error}`, "c-err");
      break;
    case "understanding.expired":
      appendLog(`${tag} summary expired`, "c-preempt");
      break;
  }
  pollState();
}

function connectSse() {
  const es = new EventSource("/api/events");
  es.onmessage = ev => {
    try {
      const msg = JSON.parse(ev.data);
      const t = msg.ts_str || "";
      if (msg.kind === "snapshot") {
        renderStatus(msg.status);
      } else if (msg.kind === "llm.delta") {
        appendStreamDelta(msg.delta || "");
      } else if (msg.kind === "goal.preempted") {
        appendLog(`[${t}] ⚡ PREEMPT (${msg.preempt_ms} ms): "${msg.previous_goal}" -> "${msg.new_goal}"`, "c-preempt");
        pollState();
      } else if (msg.kind === "goal.started") {
        appendLog(`[${t}] ▶ GOAL #${msg.epoch} (${msg.source}): ${msg.goal}`, "c-ok");
        pollState();
      } else if (msg.kind === "action.emit") {
        appendLog(`[${t}] → EXEC [s${msg.step}]: ${msg.raw}`, "c-action");
      } else if (msg.kind === "action.invalid") {
        appendLog(`[${t}] Invalid action at step ${msg.step} (${msg.attempts}/${msg.limit} consecutive)`, "c-err");
      } else if (msg.kind === "action.result") {
        const tag = msg.preempted ? "PREEMPTED" : (msg.ok ? "OK" : `ERR:${msg.error}`);
        appendLog(`[${t}]   ↳ ${msg.verb}: ${tag} (${msg.elapsed_ms} ms, ${msg.steps_taken} steps)`, msg.preempted ? "c-preempt" : (msg.ok ? "c-dim" : "c-err"));
      } else if (msg.kind.startsWith("understanding.")) {
        logUnderstandingEvent(msg, t);
      } else if (msg.kind.startsWith("planner.")) {
        logPlannerEvent(msg, t);
      } else if (msg.kind === "reflect.started") {
        appendLog(`[${t}] 🔍 REFLECTOR verifying step ${msg.step}...`, "c-reflect");
      } else if (msg.kind === "reflect.done") {
        appendLog(`[${t}] ✓ REFLECT (${msg.elapsed_ms} ms): completed=${msg.task_completed}, continue=${msg.should_continue} | ${msg.next_action_plan || msg.reason}`, "c-reflect");
        pollState();
      } else if (msg.kind === "goal.finished") {
        appendLog(`[${t}] 🏁 GOAL #${msg.epoch} FINISHED: status=${msg.status} (${msg.steps} steps)`, msg.status === "completed" ? "c-ok" : "c-preempt");
        pollState();
      } else if (msg.kind === "goal.stopped") {
        appendLog(`[${t}] ⏹ STOPPED (${msg.reason}, ${msg.preempt_ms} ms)`, "c-preempt");
        pollState();
      } else if (msg.kind === "scenario.switching") {
        appendLog(`[${t}] ⚡ SCENARIO TRIGGER (${msg.reason}) -> switching to "${msg.switched_goal}"`, "c-preempt");
      } else if (msg.kind === "error") {
        appendLog(`[${t}] ❌ ERROR: ${msg.message}`, "c-err");
      }
    } catch (_) {}
  };
  es.onerror = () => {
    es.close();
    setTimeout(connectSse, 1500);
  };
}

document.getElementById("custom-cmd").addEventListener("keydown", e => {
  if (e.key === "Enter") sendCustomCommand();
});

connectSse();
pollState();
refreshCameras();
setInterval(refreshCameras, 250);
setInterval(pollState, 600);
</script>
</body>
</html>
"""
