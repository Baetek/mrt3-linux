"""HTML shells and WebSocket native-bridge shim for Linux Realtime UIs."""

from __future__ import annotations


def make_webkit_bridge_shim(app_name: str) -> str:
    """Inject a WebSocket bridge emulating macOS WKWebView's `auHost` message handler.

    Also intercepts `loadAudioPrompt` and `audioPrefill` to trigger a browser file picker
    and upload the selected audio file directly to the local FastAPI server.
    """
    return f"""
<script>
(function() {{
  const APP_NAME = {app_name!r};
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = proto + '//' + location.host + '/ws/' + APP_NAME;
  let ws = null;
  const outQueue = [];

  function triggerFileUpload(endpoint, extraCallback) {{
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = 'audio/*,.wav,.mp3,.flac,.ogg,.m4a';
    input.style.display = 'none';
    document.body.appendChild(input);
    input.addEventListener('change', async () => {{
      const file = input.files && input.files[0];
      document.body.removeChild(input);
      if (!file) return;
      const fd = new FormData();
      fd.append('file', file);
      try {{
        const resp = await fetch(endpoint, {{ method: 'POST', body: fd }});
        const data = await resp.json();
        if (extraCallback) extraCallback(data);
      }} catch (err) {{
        console.error('[LinuxBridge] Upload failed:', err);
      }}
    }});
    input.click();
  }}

  function sendRaw(msg) {{
    if (msg && msg.type === 'loadAudioPrompt') {{
      const idx = typeof msg.index === 'number' ? msg.index : 0;
      triggerFileUpload('/api/mrt2/audio-prompt/' + idx);
      return;
    }}
    if (msg && msg.type === 'audioPrefill') {{
      triggerFileUpload('/api/mrt2/audio-prefill');
      return;
    }}
    if (msg && msg.type === 'copyToClipboard' && msg.text && navigator.clipboard) {{
      navigator.clipboard.writeText(msg.text).catch(() => {{}});
      return;
    }}
    const payload = JSON.stringify(msg);
    if (ws && ws.readyState === WebSocket.OPEN) {{
      ws.send(payload);
    }} else {{
      outQueue.push(payload);
    }}
  }}

  window.__HOST_MODE__ = 'standalone';
  window.webkit = {{
    messageHandlers: {{
      auHost: {{
        postMessage: sendRaw
      }}
    }}
  }};

  function connect() {{
    ws = new WebSocket(wsUrl);
    ws.onopen = () => {{
      while (outQueue.length > 0) {{
        ws.send(outQueue.shift());
      }}
    }};
    ws.onmessage = (ev) => {{
      try {{
        const data = JSON.parse(ev.data);
        if (data && data.__event) {{
          if (typeof window.handleNativeEvent === 'function') {{
            window.handleNativeEvent({{ name: data.__event, value: data.value }});
          }}
        }} else if (data && typeof window.updateState === 'function') {{
          window.updateState(data);
        }}
      }} catch (err) {{
        console.error('[LinuxBridge] Failed handling WS message:', err);
      }}
    }};
    ws.onclose = () => {{
      setTimeout(connect, 1000);
    }};
    ws.onerror = () => {{
      try {{ ws.close(); }} catch (_) {{}}
    }};
  }}

  connect();
}})();
</script>
"""


LAUNCHER_SHELL_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Magenta RealTime — Linux CUDA Studio</title>
  <style>
    :root {
      --bg: #121316;
      --bar: #1a1c22;
      --border: #2b2e37;
      --fg: #eef1f7;
      --muted: #98a2b3;
      --accent: #71fade;
      --accent-dim: rgba(113, 250, 222, 0.14);
      --danger: #ff5c77;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    @keyframes spin { to { transform: rotate(360deg); } }
    html, body {
      height: 100%; width: 100%;
      background: var(--bg); color: var(--fg);
      font-family: Inter, system-ui, -apple-system, sans-serif;
      overflow: hidden;
    }
    .topbar {
      height: 44px;
      background: var(--bar);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 14px;
      gap: 12px;
      font-size: 13px;
    }
    .brand {
      display: flex; align-items: center; gap: 8px;
      font-weight: 600; letter-spacing: 0.2px; white-space: nowrap;
    }
    .dot {
      width: 9px; height: 9px; border-radius: 50%;
      background: var(--accent);
      box-shadow: 0 0 10px var(--accent);
    }
    .tabs {
      display: flex; align-items: center; gap: 4px;
      background: #121318; padding: 3px; border-radius: 8px;
      border: 1px solid var(--border);
    }
    .tab {
      background: transparent; color: var(--muted);
      border: none; padding: 5px 12px; border-radius: 6px;
      font-size: 12.5px; font-weight: 500; cursor: pointer;
      transition: all 0.15s ease;
    }
    .tab:hover { color: var(--fg); }
    .tab.active {
      background: var(--accent-dim);
      color: var(--accent);
    }
    .right {
      display: flex; align-items: center; gap: 10px;
    }
    select {
      background: #121318; color: var(--fg);
      border: 1px solid var(--border); border-radius: 6px;
      padding: 4px 8px; font-size: 12px; max-width: 210px;
    }
    .btn {
      background: #232630; color: var(--fg);
      border: 1px solid var(--border); border-radius: 6px;
      padding: 5px 10px; font-size: 12px; font-weight: 500;
      cursor: pointer; display: inline-flex; align-items: center; gap: 6px;
    }
    .btn:hover { border-color: #4b5163; }
    .btn.recording {
      border-color: var(--danger); color: var(--danger);
      background: rgba(255, 92, 119, 0.12);
    }
    .pill {
      font-size: 11.5px; color: var(--muted);
      background: #121318; border: 1px solid var(--border);
      padding: 4px 8px; border-radius: 6px; white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }
    .pill strong { color: var(--accent); font-weight: 600; }
    .viewport {
      width: 100%;
      height: calc(100vh - 44px);
      border: none;
      display: block;
      background: #1a1a1d;
    }
  </style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <span class="dot"></span>
      <span>MRT3 Linux</span>
      <span style="color:var(--muted);font-weight:400;font-size:11.5px;">Live Audio-to-Audio · CUDA</span>
    </div>

    <div class="right">
      <span class="pill" id="gpuPill">JAX CUDA</span>
      <select id="outSelect" title="PipeWire Audio Output Device"></select>
      <button class="btn" id="refreshAudioBtn" title="Refresh audio / Bluetooth devices">↻</button>
      <button class="btn" id="recBtn" title="Record live stereo audio">● Rec</button>
      <a class="btn" id="dlBtn" href="/api/a2a/recording.wav?stem=mix" download="mrt3_live_mix.wav" style="display:none;text-decoration:none;">⬇ WAV</a>
    </div>
  </div>

  <iframe id="appFrame" class="viewport" src="/ui/a2a"></iframe>

  <script>
    const outSelect = document.getElementById('outSelect');
    const gpuPill = document.getElementById('gpuPill');
    const recBtn = document.getElementById('recBtn');
    const dlBtn = document.getElementById('dlBtn');
    let isRecording = false;

    let lastAudioSig = '';
    async function loadAudioDevices(force = false) {
      try {
        const res = await fetch('/api/audio-devices');
        const data = await res.json();
        const sig = JSON.stringify([data.outputs, data.selectedOutput]);
        if (!force && sig === lastAudioSig) return;
        lastAudioSig = sig;
        outSelect.innerHTML = '';
        for (const d of data.outputs || []) {
          const opt = document.createElement('option');
          opt.value = d.id;
          opt.textContent = d.name + (d.default ? ' ★' : '');
          if (d.id === data.selectedOutput) opt.selected = true;
          outSelect.appendChild(opt);
        }
      } catch (e) {}
    }

    document.getElementById('refreshAudioBtn').addEventListener('click', () => loadAudioDevices(true));

    outSelect.addEventListener('change', async () => {
      await fetch('/api/audio-output', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ device: parseInt(outSelect.value, 10) }),
      });
      setTimeout(() => loadAudioDevices(true), 250);
    });

    recBtn.addEventListener('click', async () => {
      if (!isRecording) {
        await fetch('/api/a2a/record/start', { method: 'POST' });
        isRecording = true;
        recBtn.classList.add('recording');
        recBtn.textContent = '■ Stop Rec';
        dlBtn.style.display = 'none';
      } else {
        await fetch('/api/a2a/record/stop', { method: 'POST' });
        isRecording = false;
        recBtn.classList.remove('recording');
        recBtn.textContent = '● Rec';
        dlBtn.href = '/api/a2a/recording.wav?stem=mix&t=' + Date.now();
        dlBtn.style.display = 'inline-flex';
      }
    });

    async function pollStatus() {
      try {
        const res = await fetch('/api/status');
        const st = await res.json();
        if (st.a2aLoading) {
          gpuPill.innerHTML = `<span style="display:inline-block;width:10px;height:10px;border:2px solid rgba(113,250,222,0.25);border-top-color:#71fade;border-radius:50%;animation:spin 0.8s linear infinite;vertical-align:-1px;margin-right:6px;"></span><strong>Compiling…</strong>`;
          return;
        }
        const ms = st.a2aFrameMs || 0;
        const playing = !!st.a2aPlaying;
        const pct = ms > 0 ? Math.round((ms / 40.0) * 100) : 0;
        gpuPill.innerHTML = playing && ms > 0
          ? `CUDA <strong>${ms.toFixed(1)} ms</strong> (${pct}%)`
          : `CUDA <strong>Ready</strong> · ${st.a2aModel || 'MRT3'}`;
      } catch (e) {}
    }

    loadAudioDevices(true);
    pollStatus();
    setInterval(pollStatus, 800);
    setInterval(() => loadAudioDevices(false), 10000);
  </script>
</body>
</html>
"""


A2A_UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MRT3 — Live Audio-to-Audio (Linux CUDA)</title>
  <style>
    :root {
      --bg: #16171b;
      --card: #1f2128;
      --border: #2e313c;
      --fg: #f2f4f8;
      --muted: #9aa3b2;
      --accent: #71fade;
      --accent2: #8ab4f8;
      --warn: #ffb74d;
      --danger: #ff5c77;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    @keyframes spin { to { transform: rotate(360deg); } }
    body {
      background: var(--bg); color: var(--fg);
      font-family: Inter, system-ui, -apple-system, sans-serif;
      padding: 20px; max-width: 1120px; margin: 0 auto;
    }
    .header {
      display: flex; justify-content: space-between; align-items: center;
      margin-bottom: 18px; flex-wrap: wrap; gap: 12px;
    }
    h1 { font-size: 20px; font-weight: 600; display: flex; align-items: center; gap: 10px; }
    .badge {
      font-size: 11.5px; padding: 3px 8px; border-radius: 999px;
      background: rgba(113,250,222,0.12); color: var(--accent);
      border: 1px solid rgba(113,250,222,0.3); font-weight: 500;
    }
    .grid {
      display: grid; grid-template-columns: 1.2fr 1fr; gap: 16px;
    }
    @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 16px;
    }
    .card h2 {
      font-size: 13px; text-transform: uppercase; letter-spacing: 0.7px;
      color: var(--muted); margin-bottom: 14px; font-weight: 600;
    }
    .card-head {
      display: flex; justify-content: space-between; align-items: center;
      gap: 10px; margin-bottom: 12px;
    }
    .card-head h2 { margin-bottom: 0; }
    .btn.sm { padding: 4px 10px; font-size: 11.5px; border-radius: 6px; font-weight: 600; }
    .section-desc { font-size: 11.5px; color: #838c9e; line-height: 1.4; margin: -6px 0 12px 0; }
    .row { display: flex; align-items: center; gap: 10px; margin-bottom: 12px; }
    .btn {
      background: #292c36; color: var(--fg); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 14px; font-size: 13px; font-weight: 600;
      cursor: pointer; transition: 0.15s;
    }
    .btn:hover { border-color: #535a70; }
    .btn.primary { background: var(--accent); color: #101417; border-color: var(--accent); }
    .btn.primary.playing { background: var(--danger); border-color: var(--danger); color: #fff; }
    input[type="text"], select {
      background: #14161b; color: var(--fg); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 10px; font-size: 13px; width: 100%;
    }
    .roles { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
    .role-btn {
      background: #14161b; color: var(--muted); border: 1px solid var(--border);
      border-radius: 999px; padding: 6px 12px; font-size: 12.5px; cursor: pointer;
    }
    .role-btn.active {
      background: rgba(113,250,222,0.16); color: var(--accent); border-color: var(--accent);
    }
    .ctrl-item { margin-bottom: 11px; }
    .slider-row {
      display: grid; grid-template-columns: 142px 1fr 58px;
      align-items: center; gap: 10px; font-size: 13px;
    }
    .slider-row label { color: var(--fg); font-weight: 500; cursor: pointer; }
    .slider-row span { text-align: right; font-variant-numeric: tabular-nums; font-size: 12.5px; color: var(--accent); }
    .ctrl-desc { font-size: 11px; color: #838c9e; line-height: 1.35; margin-top: 2px; }
    input[type="range"] { accent-color: var(--accent); width: 100%; cursor: pointer; }
    .meter-wrap { margin-bottom: 12px; }
    .meter-label {
      display: flex; justify-content: space-between;
      font-size: 12px; color: var(--muted); margin-bottom: 4px;
    }
    .meter-bar {
      height: 10px; background: #12141a; border-radius: 6px;
      overflow: hidden; border: 1px solid var(--border);
    }
    .meter-fill {
      height: 100%; width: 0%; background: linear-gradient(90deg, #34d399, #71fade, #ffb74d);
      transition: width 0.06s linear;
    }
    .stats {
      display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 12px;
    }
    .stat {
      background: #14161b; border: 1px solid var(--border); border-radius: 8px;
      padding: 8px 10px;
    }
    .stat .k { font-size: 11px; color: var(--muted); }
    .stat .v { font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; margin-top: 2px; }
    .hint { font-size: 12px; color: var(--muted); line-height: 1.5; margin-top: 10px; }
    .mode-pills { display: flex; gap: 6px; margin-bottom: 12px; }
    @keyframes spin { to { transform: rotate(360deg); } }
    .spinner {
      display: inline-block; width: 14px; height: 14px; flex-shrink: 0;
      border: 2px solid rgba(113,250,222,0.25); border-top-color: var(--accent);
      border-radius: 50%; animation: spin 0.8s linear infinite;
    }
    .loading-banner {
      display: none; align-items: center; gap: 10px;
      background: rgba(113,250,222,0.08); border: 1px solid rgba(113,250,222,0.35);
      color: var(--fg); padding: 10px 14px; border-radius: 10px;
      margin-bottom: 14px; font-size: 13px;
    }
    .loading-banner.show { display: flex; }
    .loading-banner .sub { color: var(--muted); font-size: 12px; margin-left: auto; }
  </style>
</head>
<body>
  <div class="header">
    <h1>MRT3 Live Audio-to-Audio <span class="badge" id="modelBadge">mrt3_base</span></h1>
    <div style="display:flex;gap:8px;align-items:center;">
      <button class="btn primary" id="playBtn">▶ Start Accompaniment</button>
      <button class="btn" id="resetBtn" title="Clear MRT3's recent musical memory (KV-cache) for a fresh start without stopping audio">↺ Reset Context</button>
    </div>
  </div>
  <div id="loadingBanner" class="loading-banner">
    <span class="spinner"></span>
    <span id="loadingText">Compiling single-graph CUDA kernel…</span>
    <span class="sub">First run ~20s · cached on disk afterwards</span>
  </div>
  <div id="errBanner" style="display:none;background:rgba(255,92,119,0.14);border:1px solid var(--danger);color:#ffd5dc;padding:8px 12px;border-radius:8px;margin-bottom:14px;font-size:13px;"></div>

  <div class="grid">
    <div class="card">
      <h2>Style &amp; Role Steering</h2>
      <div class="section-desc">Describe the genre, vibe, or instrument tone you want MRT3 to play, then choose which band stems it should generate.</div>
      <div class="row">
        <input type="text" id="promptInput" placeholder="Style prompt (e.g. funky slap bass, jazz drums, lush strings)" value="funky bass" />
        <button class="btn" id="applyPromptBtn">Apply</button>
      </div>
      <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">Target Accompaniment Role <span style="color:#6f788a;">— isolates specific stems (Auto lets MRT3 decide)</span></div>
      <div class="roles" id="roleButtons"></div>

      <h2 style="margin-top:16px;">Audio Input Source</h2>
      <div class="section-desc">Channel auto-detects mono interfaces (like Scarlett Ch 1). Lower Buffer reduces latency; raise it if you hear audio dropouts.</div>
      <div class="mode-pills">
        <button class="role-btn active" id="modeLive">Live Mic / Line-In / Loopback</button>
        <button class="role-btn" id="modeFile">Looping Audio File</button>
      </div>
      <div id="liveDeviceControls">
        <div class="row">
          <div style="width:90px;font-size:12.5px;color:var(--muted);">Input</div>
          <select id="inDevSelect"></select>
        </div>
        <div class="row">
          <div style="width:90px;font-size:12.5px;color:var(--muted);">Output</div>
          <select id="outDevSelect"></select>
        </div>
        <div class="row">
          <div style="width:90px;font-size:12.5px;color:var(--muted);">Channel</div>
          <select id="chModeSelect">
            <option value="auto" selected>Auto (Mono Ch1/Ch2 or Stereo)</option>
            <option value="mono_l">Mono Ch 1 (Left / Scarlett In 1)</option>
            <option value="mono_r">Mono Ch 2 (Right / Scarlett In 2)</option>
            <option value="stereo">Stereo 1+2</option>
            <option value="mono_sum">Mono Sum (L+R)</option>
          </select>
        </div>
        <label style="display:flex;align-items:center;gap:8px;font-size:12.5px;color:var(--muted);margin-bottom:10px;cursor:pointer;">
          <input type="checkbox" id="monitorCheck" /> Monitor live input in output mix (use headphones!)
        </label>
      </div>
      <div id="fileControls" style="display:none;margin-bottom:10px;">
        <div class="row">
          <input type="file" id="fileInput" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a" style="font-size:12.5px;color:var(--muted);" />
        </div>
        <div id="fileNameLabel" style="font-size:12px;color:var(--accent);">No file loaded yet</div>
      </div>

      <h2 style="margin-top:16px;">Engine &amp; Latency</h2>
      <div class="row">
        <div style="width:90px;font-size:12.5px;color:var(--muted);">Buffer</div>
        <select id="bufSelect" title="Extra output jitter cushion on top of MRT3's 40 ms (25 Hz) codec frame. Lower = tighter feel; raise if you hear dropouts.">
          <option value="40">+0 ms extra (40 ms · Zero Cushion — Wired)</option>
          <option value="42.5">+2.5 ms extra (42.5 ms · Hair-Trigger)</option>
          <option value="45">+5 ms extra (45 ms · Studio Ultra-Low)</option>
          <option value="50">+10 ms extra (50 ms · Very Low)</option>
          <option value="55">+15 ms extra (55 ms · Low)</option>
          <option value="60" selected>+20 ms extra (60 ms · Low — Recommended)</option>
          <option value="80">+40 ms extra (80 ms · Balanced / BT)</option>
          <option value="120">+80 ms extra (120 ms · Smooth / BT Safe)</option>
          <option value="160">+120 ms extra (160 ms · Extra Safe)</option>
          <option value="240">+200 ms extra (240 ms · Max Cushion)</option>
        </select>
      </div>
      <label style="display:flex;align-items:center;gap:8px;font-size:12px;color:var(--muted);margin:-4px 0 10px 100px;cursor:pointer;">
        <input type="checkbox" id="ultraLowIoCheck" /> Ultra-Low 5 ms PipeWire I/O (2.5 ms block — Wired USB only)
      </label>
      <div class="ctrl-desc" style="margin:-6px 0 12px 100px;">Default I/O is 10 ms (5 ms block, BT-safe). Enable 5 ms I/O on wired interfaces to shave another ~10 ms round-trip.</div>
      <div class="row">
        <div style="width:90px;font-size:12.5px;color:var(--muted);">Precision</div>
        <select id="quantSelect" title="Weight precision for the JAX CUDA Graph engine. First switch to a new precision compiles once (~20s) and caches on disk.">
          <option value="int8" selected>INT8 — Fast &amp; Near-Lossless (~14 ms, ~60 W) ★</option>
          <option value="fp8">FP8 — Ada Native 8-bit (~14 ms, ~60 W)</option>
          <option value="int4">INT4 — Fastest &amp; Coolest, Group-64 (~10 ms, ~45 W)</option>
          <option value="bf16">BF16 — Full 16-bit Precision (~19 ms, ~80 W)</option>
        </select>
      </div>
      <div class="ctrl-desc" style="margin:-6px 0 10px 100px;">Each precision compiles once (~20s) then loads from disk cache in ~3s. Switching auto-resumes playback.</div>

      <div class="hint">
        Tip: Use headphones when jamming with a microphone so MRT3 doesn't hear its own output.
        On PipeWire, you can also route any app or DAW track into MRT3 using <code>qpwgraph</code> or <code>helvum</code>.
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>Mix, Gain &amp; Guidance Controls</h2>
        <button class="btn sm" id="resetDefaultsBtn" title="Reset all Mix, Gain & Guidance sliders to default without interrupting playback">↺ Reset Defaults</button>
      </div>
      <div class="section-desc">Double-click any slider or label to reset it individually.</div>

      <div class="ctrl-item">
        <div class="slider-row">
          <label for="sInputGain" data-reset="sInputGain" title="Double-click to reset (0.0 dB)">Input Gain</label>
          <input type="range" id="sInputGain" min="-24" max="30" step="0.5" value="0" data-default="0" />
          <span id="vInputGain">+0.0 dB</span>
        </div>
        <div class="ctrl-desc">Boosts or trims your incoming mic/instrument level before MRT3 listens to it.</div>
      </div>

      <div class="ctrl-item">
        <div class="slider-row">
          <label for="sOutVol" data-reset="sOutVol" title="Double-click to reset (0.0 dB)">Output Volume</label>
          <input type="range" id="sOutVol" min="-36" max="12" step="0.5" value="0" data-default="0" />
          <span id="vOutVol">+0.0 dB</span>
        </div>
        <div class="ctrl-desc">Master gain for MRT3's accompaniment output.</div>
      </div>

      <div class="ctrl-item">
        <div class="slider-row">
          <label for="sDryMix" data-reset="sDryMix" title="Double-click to reset (70%)">Dry Input Mix</label>
          <input type="range" id="sDryMix" min="0" max="1" step="0.02" value="0.7" data-default="0.7" />
          <span id="vDryMix">70%</span>
        </div>
        <div class="ctrl-desc">Amount of your original audio blended into the output (in File mode or when Monitor Live Input is on).</div>
      </div>

      <div class="ctrl-item">
        <div class="slider-row">
          <label for="sWetMix" data-reset="sWetMix" title="Double-click to reset (100%)">Wet Accomp Mix</label>
          <input type="range" id="sWetMix" min="0" max="1.5" step="0.02" value="1.0" data-default="1.0" />
          <span id="vWetMix">100%</span>
        </div>
        <div class="ctrl-desc">Relative level of MRT3's generated accompaniment in the mix.</div>
      </div>

      <div class="ctrl-item">
        <div class="slider-row">
          <label for="sCfgMc" data-reset="sCfgMc" title="Double-click to reset (1.4)">Style CFG</label>
          <input type="range" id="sCfgMc" min="-1" max="4" step="0.2" value="1.4" data-default="1.4" />
          <span id="vCfgMc">1.4</span>
        </div>
        <div class="ctrl-desc">How strongly MRT3 follows your text style prompt. Higher = stricter style adherence; 0 = ignore prompt.</div>
      </div>

      <div class="ctrl-item">
        <div class="slider-row">
          <label for="sCfgAud" data-reset="sCfgAud" title="Double-click to reset (0.60)">Audio CFG</label>
          <input type="range" id="sCfgAud" min="0" max="2" step="0.05" value="0.6" data-default="0.6" />
          <span id="vCfgAud">0.60</span>
        </div>
        <div class="ctrl-desc">How tightly MRT3 locks onto your playing (rhythm, key, dynamics). Higher = closer musical tracking.</div>
      </div>

      <div class="ctrl-item">
        <div class="slider-row">
          <label for="sCfgRole" data-reset="sCfgRole" title="Double-click to reset (3.6)">Role CFG</label>
          <input type="range" id="sCfgRole" min="-1" max="4" step="0.2" value="3.6" data-default="3.6" />
          <span id="vCfgRole">3.6</span>
        </div>
        <div class="ctrl-desc">How strictly MRT3 stays inside the selected Target Role (e.g., pure Bass vs bleeding into drums/keys).</div>
      </div>

      <div class="ctrl-item">
        <div class="slider-row">
          <label for="sDadAlpha" data-reset="sDadAlpha" title="Double-click to reset (0.90)">Self-Memory (α)</label>
          <input type="range" id="sDadAlpha" min="0" max="1" step="0.02" value="0.9" data-default="0.9" />
          <span id="vDadAlpha">0.90</span>
        </div>
        <div class="ctrl-desc">How much MRT3 attends to its own past output vs reacting fresh to you. Lower = quicker turns; higher = steadier groove.</div>
      </div>

      <div class="ctrl-item">
        <div class="slider-row">
          <label for="sTemp" data-reset="sTemp" title="Double-click to reset (1.00)">Temperature</label>
          <input type="range" id="sTemp" min="0.2" max="2.0" step="0.02" value="1.0" data-default="1.0" />
          <span id="vTemp">1.00</span>
        </div>
        <div class="ctrl-desc">Sampling randomness. Lower = safer, tighter playing; higher = more varied and adventurous ideas.</div>
      </div>

      <div class="ctrl-item">
        <div class="slider-row">
          <label for="sTopK" data-reset="sTopK" title="Double-click to reset (30)">Top-K</label>
          <input type="range" id="sTopK" min="1" max="256" step="1" value="30" data-default="30" />
          <span id="vTopK">30</span>
        </div>
        <div class="ctrl-desc">Limits sampling to the K most likely musical continuations. Lower = cleaner/focused; higher = wilder.</div>
      </div>

      <h2 style="margin-top:16px;">Live Meters &amp; Latency</h2>
      <div class="meter-wrap">
        <div class="meter-label"><span>Input Level</span><span id="inDbfs">-inf dBFS</span></div>
        <div class="meter-bar"><div class="meter-fill" id="inMeter"></div></div>
      </div>
      <div class="meter-wrap">
        <div class="meter-label"><span>Accompaniment Output</span><span id="outDbfs">-inf dBFS</span></div>
        <div class="meter-bar"><div class="meter-fill" id="outMeter"></div></div>
      </div>

      <div class="stats">
        <div class="stat"><div class="k">Total Frame</div><div class="v" id="stTotal">0.0 ms</div></div>
        <div class="stat"><div class="k">Buffer</div><div class="v" id="stBuf">0 ms</div></div>
        <div class="stat"><div class="k">Routing</div><div class="v" id="stRoute" style="font-size:13px;">auto</div></div>
        <div class="stat"><div class="k">Dropped</div><div class="v" id="stDrop">0</div></div>
      </div>
    </div>
  </div>

  <script>
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    let ws = null;
    const roles = ['', 'bass', 'drums', 'other', 'bass+drums', 'bass+other', 'drums+other', 'bass+drums+other'];
    const roleLabels = {'': 'Auto', 'bass': 'Bass', 'drums': 'Drums', 'other': 'Other', 'bass+drums': 'Bass+Drums', 'bass+other': 'Bass+Other', 'drums+other': 'Drums+Other', 'bass+drums+other': 'Full Band'};
    let currentRole = 'bass';
    let isPlaying = false;
    const sliderBindings = [];
    const activeSliders = new Set();

    const roleWrap = document.getElementById('roleButtons');
    roles.forEach(r => {
      const b = document.createElement('button');
      b.className = 'role-btn' + (r === currentRole ? ' active' : '');
      b.textContent = roleLabels[r];
      b.dataset.role = r;
      b.onclick = () => {
        currentRole = r;
        document.querySelectorAll('#roleButtons .role-btn').forEach(x => x.classList.toggle('active', x.dataset.role === r));
        send({ type: 'setRole', value: r || null });
      };
      roleWrap.appendChild(b);
    });

    function send(msg) {
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
    }

    function connect() {
      ws = new WebSocket(proto + '//' + location.host + '/ws/a2a');
      ws.onmessage = (ev) => {
        const st = JSON.parse(ev.data);
        isPlaying = !!st.isPlaying;
        const isLoading = !!st.isLoading;
        const playBtn = document.getElementById('playBtn');
        playBtn.disabled = isLoading;
        const quantEl = document.getElementById('quantSelect');
        if (quantEl) {
          quantEl.disabled = isLoading;
          if (st.quantMode && document.activeElement !== quantEl) {
            quantEl.value = st.quantMode;
          }
        }
        const qLabel = (st.quantMode || 'int8').toUpperCase();
        const loadingBanner = document.getElementById('loadingBanner');
        const loadingText = document.getElementById('loadingText');
        if (isLoading) {
          const msg = st.loadingMessage || `Compiling / Loading ${qLabel}…`;
          loadingText.textContent = msg;
          loadingBanner.classList.add('show');
          playBtn.textContent = `⏳ Compiling ${qLabel}…`;
          playBtn.classList.remove('playing');
        } else {
          loadingBanner.classList.remove('show');
          playBtn.textContent = isPlaying ? '■ Stop Accompaniment' : '▶ Start Accompaniment';
          playBtn.classList.toggle('playing', isPlaying);
        }
        const badge = document.getElementById('modelBadge');
        badge.textContent = isLoading ? `Compiling ${qLabel}…` : (st.modelName || 'No model loaded');
        const errBanner = document.getElementById('errBanner');
        if (st.error) {
          errBanner.textContent = st.error;
          errBanner.style.display = 'block';
        } else {
          errBanner.style.display = 'none';
        }
        if (st.inputFile) document.getElementById('fileNameLabel').textContent = 'Loaded: ' + st.inputFile;
        const bufEl = document.getElementById('bufSelect');
        if (st.bufferMsTarget && document.activeElement !== bufEl) {
          const vStr = String(st.bufferMsTarget).replace(/\\.0$/, '');
          bufEl.value = vStr;
        }
        const ulioEl = document.getElementById('ultraLowIoCheck');
        if (ulioEl && 'ultraLowIo' in st && document.activeElement !== ulioEl) {
          ulioEl.checked = !!st.ultraLowIo;
        }
        const chEl = document.getElementById('chModeSelect');
        if (st.inputChannelMode && document.activeElement !== chEl) {
          chEl.value = st.inputChannelMode;
        }
        if (st.params) {
          for (const b of sliderBindings) {
            if (b.key in st.params && !activeSliders.has(b.id)) {
              const v = Number(st.params[b.key]);
              if (Number.isFinite(v)) {
                b.el.value = String(v);
                b.vEl.textContent = b.fmt(v);
              }
            }
          }
          const mon = document.getElementById('monitorCheck');
          if ('monitor_live_input' in st.params && document.activeElement !== mon) {
            mon.checked = !!st.params.monitor_live_input;
          }
        }

        if (st.metrics) {
          const m = st.metrics;
          document.getElementById('stTotal').textContent = m.frameMs.toFixed(1) + ' ms';
          document.getElementById('stBuf').textContent = (m.bufferMs || 0).toFixed(0) + ' ms';
          document.getElementById('stRoute').textContent = st.effectiveChannelMode || st.inputChannelMode || 'auto';
          document.getElementById('stDrop').textContent = m.droppedFrames;
          document.getElementById('inDbfs').textContent = (m.inDbfs <= -100 ? '-inf' : m.inDbfs.toFixed(1)) + ' dBFS';
          document.getElementById('outDbfs').textContent = (m.outDbfs <= -100 ? '-inf' : m.outDbfs.toFixed(1)) + ' dBFS';
          document.getElementById('inMeter').style.width = Math.min(100, Math.max(m.inPeakL, m.inPeakR) * 100) + '%';
          document.getElementById('outMeter').style.width = Math.min(100, Math.max(m.outPeakL, m.outPeakR) * 100) + '%';
        }
      };
      ws.onclose = () => setTimeout(connect, 1000);
    }
    connect();

    document.getElementById('playBtn').onclick = () => send({ type: 'togglePlay' });
    document.getElementById('resetBtn').onclick = () => send({ type: 'reset' });
    document.getElementById('applyPromptBtn').onclick = () => send({ type: 'setPrompt', value: document.getElementById('promptInput').value });
    document.getElementById('promptInput').addEventListener('keydown', e => {
      if (e.key === 'Enter') send({ type: 'setPrompt', value: e.target.value });
    });

    function bindSlider(id, valId, key, fmt) {
      const el = document.getElementById(id);
      const vEl = document.getElementById(valId);
      const defVal = parseFloat(el.dataset.default);
      const binding = { id, el, vEl, key, fmt, defVal };
      sliderBindings.push(binding);

      const applyVal = (v) => {
        el.value = String(v);
        vEl.textContent = fmt(v);
        send({ type: 'param', key, value: v });
      };
      el.addEventListener('pointerdown', () => activeSliders.add(id));
      el.addEventListener('pointerup', () => activeSliders.delete(id));
      el.addEventListener('blur', () => activeSliders.delete(id));
      el.addEventListener('input', () => {
        const v = parseFloat(el.value);
        vEl.textContent = fmt(v);
        send({ type: 'param', key, value: v });
      });
      el.addEventListener('dblclick', () => applyVal(defVal));
      const lbl = document.querySelector(`label[data-reset="${id}"]`);
      if (lbl) lbl.addEventListener('dblclick', () => applyVal(defVal));
    }
    bindSlider('sInputGain', 'vInputGain', 'input_gain_db', v => (v >= 0 ? '+' : '') + v.toFixed(1) + ' dB');
    bindSlider('sOutVol', 'vOutVol', 'output_volume_db', v => (v >= 0 ? '+' : '') + v.toFixed(1) + ' dB');
    bindSlider('sDryMix', 'vDryMix', 'dry_mix', v => Math.round(v * 100) + '%');
    bindSlider('sWetMix', 'vWetMix', 'wet_mix', v => Math.round(v * 100) + '%');
    bindSlider('sCfgMc', 'vCfgMc', 'cfg_musiccoca', v => v.toFixed(1));
    bindSlider('sCfgAud', 'vCfgAud', 'cfg_audio', v => v.toFixed(2));
    bindSlider('sCfgRole', 'vCfgRole', 'cfg_role', v => v.toFixed(1));
    bindSlider('sDadAlpha', 'vDadAlpha', 'dad_alpha', v => v.toFixed(2));
    bindSlider('sTemp', 'vTemp', 'temperature', v => v.toFixed(2));
    bindSlider('sTopK', 'vTopK', 'top_k', v => String(Math.round(v)));

    document.getElementById('resetDefaultsBtn').onclick = () => {
      activeSliders.clear();
      for (const b of sliderBindings) {
        b.el.value = String(b.defVal);
        b.vEl.textContent = b.fmt(b.defVal);
      }
      send({ type: 'resetMixDefaults' });
    };

    document.getElementById('monitorCheck').addEventListener('change', e => {
      send({ type: 'param', key: 'monitor_live_input', value: e.target.checked });
    });
    document.getElementById('chModeSelect').addEventListener('change', e => {
      send({ type: 'setInputChannelMode', value: e.target.value });
    });
    document.getElementById('bufSelect').addEventListener('change', e => {
      send({ type: 'setBufferMs', value: parseFloat(e.target.value) });
    });
    document.getElementById('ultraLowIoCheck').addEventListener('change', e => {
      send({ type: 'setUltraLowIo', value: e.target.checked });
    });
    document.getElementById('quantSelect').addEventListener('change', e => {
      const mode = e.target.value;
      const quantEl = document.getElementById('quantSelect');
      const playBtn = document.getElementById('playBtn');
      const badge = document.getElementById('modelBadge');
      const loadingBanner = document.getElementById('loadingBanner');
      const loadingText = document.getElementById('loadingText');
      quantEl.disabled = true;
      playBtn.disabled = true;
      loadingText.textContent = `Switching to ${mode.toUpperCase()} — loading weights & compiling CUDA Graph…`;
      loadingBanner.classList.add('show');
      playBtn.textContent = `⏳ Compiling ${mode.toUpperCase()}…`;
      badge.textContent = `Compiling ${mode.toUpperCase()}…`;
      send({ type: 'setQuantMode', value: mode });
    });

    document.getElementById('modeLive').onclick = () => {
      document.getElementById('modeLive').classList.add('active');
      document.getElementById('modeFile').classList.remove('active');
      document.getElementById('liveDeviceControls').style.display = 'block';
      document.getElementById('fileControls').style.display = 'none';
      send({ type: 'setInputMode', value: 'live' });
    };
    document.getElementById('modeFile').onclick = () => {
      document.getElementById('modeFile').classList.add('active');
      document.getElementById('modeLive').classList.remove('active');
      document.getElementById('liveDeviceControls').style.display = 'none';
      document.getElementById('fileControls').style.display = 'block';
      send({ type: 'setInputMode', value: 'file' });
    };

    document.getElementById('fileInput').addEventListener('change', async (e) => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      const fd = new FormData();
      fd.append('file', f);
      document.getElementById('fileNameLabel').textContent = 'Uploading ' + f.name + '...';
      const resp = await fetch('/api/a2a/input-file', { method: 'POST', body: fd });
      const data = await resp.json();
      document.getElementById('fileNameLabel').textContent = data.ok ? ('Loaded: ' + f.name) : ('Failed: ' + (data.error || 'unknown'));
    });

    let lastDevSig = '';
    async function loadDevices(force = false) {
      try {
        const res = await fetch('/api/audio-devices');
        const data = await res.json();
        const sig = JSON.stringify([data.inputs, data.outputs, data.selectedInput, data.selectedOutput]);
        if (!force && sig === lastDevSig) return;
        lastDevSig = sig;
        const inSel = document.getElementById('inDevSelect');
        const outSel = document.getElementById('outDevSelect');
        inSel.innerHTML = ''; outSel.innerHTML = '';
        for (const d of data.inputs || []) {
          const opt = document.createElement('option');
          opt.value = d.id; opt.textContent = d.name + (d.default ? ' ★' : '');
          if (d.id === data.selectedInput) opt.selected = true;
          inSel.appendChild(opt);
        }
        for (const d of data.outputs || []) {
          const opt = document.createElement('option');
          opt.value = d.id; opt.textContent = d.name + (d.default ? ' ★' : '');
          if (d.id === data.selectedOutput) opt.selected = true;
          outSel.appendChild(opt);
        }
        inSel.onchange = () => {
          send({ type: 'setDevices', inputDevice: parseInt(inSel.value, 10) });
          setTimeout(() => loadDevices(true), 250);
        };
        outSel.onchange = () => {
          send({ type: 'setDevices', outputDevice: parseInt(outSel.value, 10) });
          setTimeout(() => loadDevices(true), 250);
        };
      } catch (e) {}
    }
    loadDevices(true);
    setInterval(() => loadDevices(false), 10000);
  </script>
</body>
</html>
"""
