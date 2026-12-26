"""Interactive HTML/CSS/JS control panel served by the EEF-pose robot server."""

WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>DuplexRUA — EEF Pose Control</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-2: #0b1220;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
    --blue: #3b82f6;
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
    gap: 12px;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }
  h1 { margin: 0; font-size: 18px; font-weight: 600; letter-spacing: 0.2px; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .badge {
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: #1e293b;
    border: 1px solid var(--border);
  }
  .badge.ok { background: rgba(34,197,94,0.16); color: #86efac; border-color: rgba(34,197,94,0.45); }
  .badge.warn { background: rgba(245,158,11,0.16); color: #fcd34d; border-color: rgba(245,158,11,0.45); }
  .badge.busy { background: rgba(56,189,248,0.18); color: #7dd3fc; border-color: rgba(56,189,248,0.5); }

  .layout {
    display: grid;
    grid-template-columns: minmax(420px, 1.25fr) minmax(380px, 1fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 1024px) {
    .layout { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
    margin-bottom: 14px;
  }
  .card h2 {
    margin: 0 0 10px 0;
    font-size: 14px;
    color: #f8fafc;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .cam-main {
    width: 100%;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: #020617;
    aspect-ratio: 4 / 3;
    object-fit: cover;
    display: block;
  }
  .cam-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  .cam-view { text-align: center; }
  .cam-view span { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }

  .instruction-box {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 10px;
    font-size: 15px;
    font-weight: 500;
    color: #f8fafc;
  }
  .order-pills { display: flex; gap: 6px; margin-top: 6px; align-items: center; font-size: 12px; color: var(--muted); }
  .pill {
    padding: 2px 8px;
    border-radius: 4px;
    font-weight: 600;
    color: #fff;
  }
  .pill.red { background: #dc2626; }
  .pill.green { background: #16a34a; }
  .pill.blue { background: #2563eb; }

  .telemetry-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-top: 8px;
  }
  .metric {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px;
  }
  .metric .label { font-size: 11px; color: var(--muted); }
  .metric .val { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; margin-top: 2px; }

  .form-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 8px;
    margin-bottom: 10px;
  }
  .field label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 3px; }
  .field input, .field select {
    width: 100%;
    padding: 6px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px;
  }

  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
  button {
    cursor: pointer;
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 12px;
    background: #334155;
    color: #f8fafc;
    font-weight: 600;
    font-size: 13px;
    transition: background 0.12s, transform 0.06s;
  }
  button:hover:not(:disabled) { background: #475569; }
  button:active:not(:disabled) { transform: translateY(1px); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.primary { background: #0284c7; border-color: #38bdf8; }
  button.primary:hover:not(:disabled) { background: #0369a1; }
  button.success { background: #15803d; border-color: #22c55e; }
  button.success:hover:not(:disabled) { background: #166534; }
  button.warn { background: #b45309; border-color: #f59e0b; }
  button.warn:hover:not(:disabled) { background: #92400e; }

  .jog-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-top: 8px;
  }
  .cube-table {
    width: 100%;
    border-collapse: collapse;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    margin-top: 6px;
  }
  .cube-table th, .cube-table td {
    text-align: left;
    padding: 5px 6px;
    border-bottom: 1px solid rgba(148,163,184,0.16);
  }
  .cube-table th { color: var(--muted); font-family: inherit; }

  .llm-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 8px;
  }
  .log-box {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    height: 190px;
    overflow-y: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    line-height: 1.45;
    white-space: pre-wrap;
  }
  .log-entry { margin-bottom: 6px; border-bottom: 1px dashed rgba(148,163,184,0.15); padding-bottom: 4px; }
  .log-call { color: #7dd3fc; }
  .log-ok { color: #86efac; }
  .log-err { color: #fca5a5; }
</style>
</head>
<body>
<header>
  <h1>DuplexRUA — EEF Pose Control &amp; LLM Agent</h1>
  <div class="badges">
    <span id="status-badge" class="badge">Connecting...</span>
    <span id="speed-badge" class="badge">Mode: --</span>
    <span id="stage1-badge" class="badge">Stage 1: --</span>
    <span id="stage2-badge" class="badge">Stage 2: --</span>
    <span id="complete-badge" class="badge">Task: --</span>
  </div>
</header>

<div class="layout">
  <!-- Left Column: Live Cameras + Task Status -->
  <div>
    <div class="card">
      <h2>
        <span>Front D435 &amp; Wrist Cameras (640×480)</span>
        <span style="font-size:11px;color:var(--muted)" id="step-label">Steps: 0</span>
      </h2>
      <div class="cam-row">
        <div class="cam-view">
          <span>Front D435 RGB (640×480)</span>
          <img id="cam-d435" class="cam-main" alt="D435 camera feed" />
        </div>
        <div class="cam-view">
          <span>Wrist Camera (640×480)</span>
          <img id="cam-wrist" class="cam-main" alt="Wrist camera feed" />
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Task &amp; Cube Telemetry</h2>
      <div class="instruction-box">
        <div id="instruction-text">Loading instruction...</div>
        <div class="order-pills">
          <span>Target (bottom → top):</span>
          <span id="order-pills"></span>
        </div>
      </div>
      <div class="telemetry-grid">
        <div class="metric"><div class="label">EEF TCP (m)</div><div class="val" id="eef-pos">--</div></div>
        <div class="metric"><div class="label">EEF Yaw (deg)</div><div class="val" id="eef-yaw">--</div></div>
        <div class="metric"><div class="label">Gripper Gap (mm)</div><div class="val" id="grip-gap">--</div></div>
      </div>
      <table class="cube-table">
        <thead><tr><th>Cube</th><th>X (m)</th><th>Y (m)</th><th>Z (m)</th><th>Yaw mod90 (°)</th></tr></thead>
        <tbody id="cube-tbody"></tbody>
      </table>
    </div>
  </div>

  <!-- Right Column: Interactive EEF Pose Controls + LLM Agent -->
  <div>
    <div class="card">
      <h2>Absolute EEF Pose Control</h2>
      <div class="form-grid">
        <div class="field"><label>X (m)</label><input id="in-x" type="number" step="0.005" min="0.30" max="0.68" value="0.450" /></div>
        <div class="field"><label>Y (m)</label><input id="in-y" type="number" step="0.005" min="-0.35" max="0.35" value="0.000" /></div>
        <div class="field"><label>Z (m)</label><input id="in-z" type="number" step="0.005" min="0.020" max="0.34" value="0.250" /></div>
        <div class="field"><label>Yaw (°)</label><input id="in-yaw" type="number" step="5" min="-90" max="90" value="0" /></div>
        <div class="field"><label>Gripper</label><input id="in-grip" type="number" step="0.1" min="-1" max="1" value="-1.0" /></div>
      </div>
      <div class="btn-row">
        <button id="btn-move" class="primary" onclick="sendMovePose()">Move to EEF Pose</button>
        <button id="btn-sync" onclick="syncPoseInputs()">Sync Current Pose</button>
        <button id="btn-home" onclick="sendAction('/api/go_home', {})">Go Home</button>
        <button id="btn-wait" onclick="sendAction('/api/wait_steps', {steps: 12})">Hold 12 Steps</button>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>Cartesian &amp; Gripper Jog</span>
        <select id="jog-step" style="background:var(--panel-2);color:var(--text);border:1px solid var(--border);border-radius:5px;padding:2px 6px;font-size:12px;">
          <option value="0.01">Step: 1 cm / 5°</option>
          <option value="0.02" selected>Step: 2 cm / 10°</option>
          <option value="0.05">Step: 5 cm / 20°</option>
        </select>
      </h2>
      <div class="jog-grid">
        <button onclick="sendJog(1,0,0,0)">+X (Forward)</button>
        <button onclick="sendJog(-1,0,0,0)">-X (Back)</button>
        <button onclick="sendJog(0,1,0,0)">+Y (Right)</button>
        <button onclick="sendJog(0,-1,0,0)">-Y (Left)</button>
        <button onclick="sendJog(0,0,1,0)">+Z (Up)</button>
        <button onclick="sendJog(0,0,-1,0)">-Z (Down)</button>
        <button onclick="sendJog(0,0,0,1)">+Yaw (CCW)</button>
        <button onclick="sendJog(0,0,0,-1)">-Yaw (CW)</button>
      </div>
      <div class="btn-row" style="margin-top:10px;">
        <button class="success" onclick="sendAction('/api/set_gripper', {command:'open', steps:14})">Open Gripper (-1.0)</button>
        <button class="warn" onclick="sendAction('/api/set_gripper', {command:'grasp', steps:16})">Grasp 45mm (+0.12)</button>
        <button onclick="sendAction('/api/set_gripper', {command:'close', steps:18})">Close (+0.60)</button>
      </div>
    </div>

    <div class="card">
      <h2>Scene &amp; Language Instruction</h2>
      <div class="field" style="margin-bottom:8px;">
        <label>Language Instruction (中 / EN)</label>
        <input id="in-instruction" type="text" value="从下到上依次为红、绿、蓝" style="font-family:inherit;" />
      </div>
      <div class="btn-row">
        <button class="primary" onclick="sendReset(true)">Apply &amp; Randomize Reset</button>
        <button onclick="sendReset(false)">Apply &amp; Fixed Layout</button>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>LLM Agent (大模型调用 EEF Pose)</span>
        <span id="llm-badge" class="badge">Idle</span>
      </h2>
      <div class="llm-grid">
        <div class="field">
          <label>Provider</label>
          <select id="llm-provider">
            <option value="openai">OpenAI-Compatible</option>
            <option value="gemini">Google Gemini</option>
          </select>
        </div>
        <div class="field"><label>Model</label><input id="llm-model" type="text" placeholder="gpt-4o / deepseek-chat / gemini-2.5-flash" /></div>
        <div class="field"><label for="llm-url">Base URL (optional)</label><input id="llm-url" type="text" placeholder="Server default" /></div>
        <div class="field"><label for="llm-key">API Key</label><input id="llm-key" type="password" autocomplete="off" /></div>
      </div>
      <p style="color:var(--muted);font-size:12px;">Leave Base URL blank to use the server’s key. Custom URLs use only the key entered here.</p>
      <div class="btn-row" style="margin-bottom:8px;">
        <button id="btn-llm-run" class="success" onclick="startLlmAgent()">Run LLM Agent (大模型执行堆叠)</button>
        <button onclick="clearLog()">Clear Log</button>
      </div>
      <div id="log-box" class="log-box">Ready. Click any EEF pose button or run the LLM agent.</div>
    </div>
  </div>
</div>

<script>
let lastState = null;
let syncedOnce = false;
let busy = false;

function appendLog(text, cls = "") {
  const box = document.getElementById("log-box");
  const div = document.createElement("div");
  div.className = "log-entry " + cls;
  div.textContent = `[${new Date().toLocaleTimeString()}] ${text}`;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}
function clearLog() {
  document.getElementById("log-box").innerHTML = "";
}
function setBusy(flag, label) {
  busy = flag;
  const badge = document.getElementById("status-badge");
  badge.textContent = label || (flag ? "Executing..." : "Online");
  badge.className = "badge " + (flag ? "busy" : "ok");
  document.querySelectorAll("button").forEach(b => {
    if (b.id !== "btn-sync") b.disabled = flag;
  });
}

function renderState(s) {
  if (!s || !s.eef_pose) return;
  lastState = s;
  document.getElementById("step-label").textContent = `Steps: ${s.step_count}`;
  const p = s.eef_pose.position;
  document.getElementById("eef-pos").textContent = `${p[0].toFixed(3)}, ${p[1].toFixed(3)}, ${p[2].toFixed(3)}`;
  document.getElementById("eef-yaw").textContent = `${s.eef_pose.yaw_deg.toFixed(1)}°`;
  document.getElementById("grip-gap").textContent = `${(s.gripper.gap_m * 1000).toFixed(1)} mm (${s.gripper.command.toFixed(2)})`;
  if (s.timing) {
    const sb = document.getElementById("speed-badge");
    const modePrefix = s.timing.realtime_sync ? "PhysX 1:1 RT" : "PhysX Uncapped";
    sb.textContent = s.timing.avg_step_ms > 0
      ? `${modePrefix} · ${s.timing.avg_step_ms.toFixed(1)} ms (${s.timing.realtime_factor.toFixed(2)}x)`
      : modePrefix;
    sb.className = "badge " + (s.timing.realtime_factor >= 0.95 ? "ok" : "");
  }

  const t = s.task;
  document.getElementById("instruction-text").textContent = t.instruction;
  const pills = document.getElementById("order-pills");
  pills.innerHTML = t.target_order.map(c => `<span class="pill ${c}">${c.toUpperCase()}</span>`).join(" → ");

  const s1 = document.getElementById("stage1-badge");
  s1.textContent = `Stage 1: ${t.stage1_stacked ? "OK" : "Pending"}`;
  s1.className = "badge " + (t.stage1_stacked ? "ok" : "");
  const s2 = document.getElementById("stage2-badge");
  s2.textContent = `Stage 2: ${t.stage2_stacked ? "OK" : "Pending"}`;
  s2.className = "badge " + (t.stage2_stacked ? "ok" : "");
  const comp = document.getElementById("complete-badge");
  comp.textContent = t.task_completed ? "Task: COMPLETED" : (t.all_stacked ? `Holding (${t.held_steps}/${t.success_hold_steps})` : `Reward: ${t.reward.toFixed(2)}`);
  comp.className = "badge " + (t.task_completed ? "ok" : (t.all_stacked ? "warn" : ""));

  const tbody = document.getElementById("cube-tbody");
  tbody.innerHTML = ["red", "green", "blue"].map(c => {
    const info = t.cube_poses[c];
    if (!info) return "";
    return `<tr><td><span class="pill ${c}">${c}</span></td><td>${info.pos[0].toFixed(3)}</td><td>${info.pos[1].toFixed(3)}</td><td>${info.pos[2].toFixed(3)}</td><td>${info.yaw_mod90_deg.toFixed(1)}</td></tr>`;
  }).join("");

  if (!syncedOnce) {
    syncPoseInputs();
    document.getElementById("in-instruction").value = t.instruction;
    syncedOnce = true;
  }
}

function syncPoseInputs() {
  if (!lastState) return;
  const p = lastState.eef_pose.position;
  document.getElementById("in-x").value = p[0].toFixed(3);
  document.getElementById("in-y").value = p[1].toFixed(3);
  document.getElementById("in-z").value = p[2].toFixed(3);
  document.getElementById("in-yaw").value = lastState.eef_pose.yaw_deg.toFixed(1);
  document.getElementById("in-grip").value = lastState.gripper.command.toFixed(2);
}

async function sendAction(url, body) {
  setBusy(true, "Executing...");
  appendLog(`POST ${url} ${JSON.stringify(body)}`, "log-call");
  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.statusText);
    renderState(data.state || data);
    refreshCameras();
    const summary = data.reached !== undefined ? `reached=${data.reached}, err=${data.pos_error_m}m` : "OK";
    appendLog(`Result: ${summary}`, "log-ok");
  } catch (err) {
    appendLog(`Error: ${err.message}`, "log-err");
  } finally {
    setBusy(false, "Online");
  }
}

function sendMovePose() {
  sendAction("/api/move_eef_pose", {
    x: parseFloat(document.getElementById("in-x").value),
    y: parseFloat(document.getElementById("in-y").value),
    z: parseFloat(document.getElementById("in-z").value),
    yaw_deg: parseFloat(document.getElementById("in-yaw").value),
    gripper: parseFloat(document.getElementById("in-grip").value),
  });
}

function sendJog(sx, sy, sz, syaw) {
  const stepM = parseFloat(document.getElementById("jog-step").value);
  const stepDeg = stepM === 0.01 ? 5 : (stepM === 0.02 ? 10 : 20);
  sendAction("/api/move_eef_delta", {
    dx: sx * stepM, dy: sy * stepM, dz: sz * stepM, dyaw_deg: syaw * stepDeg,
  });
}

function sendReset(randomize) {
  const instr = document.getElementById("in-instruction").value.trim();
  sendAction("/api/reset", {
    instruction: instr || null,
    randomize_cubes: randomize,
  });
}

let llmTraceIdx = 0;
async function startLlmAgent() {
  const payload = {
    provider: document.getElementById("llm-provider").value,
    model: document.getElementById("llm-model").value.trim(),
    base_url: document.getElementById("llm-url").value.trim(),
    api_key: document.getElementById("llm-key").value.trim(),
  };
  llmTraceIdx = 0;
  appendLog(`Starting LLM Agent (${payload.provider} ${payload.model || "default"})...`, "log-call");
  try {
    const resp = await fetch("/api/llm/run", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.statusText);
    document.getElementById("llm-key").value = "";
    pollLlmStatus();
  } catch (err) {
    appendLog(`LLM launch error: ${err.message}`, "log-err");
  }
}

async function pollLlmStatus() {
  try {
    const resp = await fetch("/api/llm/status");
    const data = await resp.json();
    const badge = document.getElementById("llm-badge");
    badge.textContent = data.running ? "Running..." : (data.error ? "Error" : (data.success ? "Completed" : "Idle"));
    badge.className = "badge " + (data.running ? "busy" : (data.success ? "ok" : (data.error ? "warn" : "")));
    const trace = data.trace || [];
    while (llmTraceIdx < trace.length) {
      const ev = trace[llmTraceIdx++];
      if (ev.type === "tool_call") {
        appendLog(`[LLM -> Tool] ${ev.name}(${JSON.stringify(ev.arguments)})`, "log-call");
      } else if (ev.type === "tool_result") {
        const done = ev.result && ev.result.task ? ev.result.task.task_completed : false;
        appendLog(`[Tool -> LLM] ${ev.name}: ${done ? "COMPLETED" : "ok"}`, "log-ok");
      } else if (ev.type === "assistant") {
        appendLog(`[LLM] ${ev.content}`);
      } else if (ev.type === "error") {
        appendLog(`[LLM Error] ${ev.error}`, "log-err");
      } else if (ev.type === "finish") {
        appendLog(`[LLM Done] success=${ev.success}`, ev.success ? "log-ok" : "log-err");
      }
    }
    if (data.running) {
      setTimeout(pollLlmStatus, 700);
    }
  } catch (e) {}
}

function refreshCameras() {
  const ts = Date.now();
  document.getElementById("cam-d435").src = `/api/camera/d435.jpg?t=${ts}`;
  document.getElementById("cam-wrist").src = `/api/camera/wrist.jpg?t=${ts}`;
}

async function pollState() {
  try {
    const resp = await fetch("/api/state");
    if (resp.ok) {
      const data = await resp.json();
      renderState(data);
      if (!busy) {
        const badge = document.getElementById("status-badge");
        badge.textContent = "Online";
        badge.className = "badge ok";
      }
    }
  } catch (e) {}
}

refreshCameras();
pollState();
setInterval(() => { pollState(); refreshCameras(); }, 1000);
</script>
</body>
</html>
"""
