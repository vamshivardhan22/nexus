(() => {
  const state = {
    sessionId: "default",
    ws: null,
    councilMode: false,
    ttsEnabled: false,
    streaming: false,
    recording: false,
    mediaRecorder: null,
    audioChunks: [],
    audioCtx: null,
    analyser: null,
    recStartTs: 0,
    recTimerId: null,
    rafId: null,
    currentTurn: null,
  };

  const el = (id) => document.getElementById(id);
  const wsBadge = el("ws-badge");
  const chatFeed = el("chat-feed");
  const promptInput = el("prompt-input");
  const sendBtn = el("send-btn");
  const cancelBtn = el("cancel-btn");
  const micBtn = el("mic-btn");
  const audioFileInput = el("audio-file-input");
  const providerSelect = el("provider-select");
  const councilToggle = el("council-toggle");
  const ttsToggle = el("tts-toggle");
  const pipelineBar = el("pipeline-bar");
  const pipelineDetail = el("pipeline-detail");
  const waveformBar = el("waveform-bar");
  const waveformCanvas = el("waveform-canvas");
  const recTimer = el("rec-timer");

  // --- Utilities ---
  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function renderMarkdownLite(raw) {
    let text = esc(raw);
    const codeBlocks = [];
    text = text.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre><code>${code}</code></pre>`);
      return `@@CODEBLOCK_${idx}@@`;
    });
    text = text.replace(/`([^`]+)`/g, "<code>$1</code>");
    text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    text = text.replace(/^### (.+)$/gm, "<h4>$1</h4>");
    text = text.replace(/^- (.+)$/gm, "<br/>&bull; $1");
    text = text.replace(/\n/g, "<br/>");
    text = text.replace(/@@CODEBLOCK_(\d+)@@/g, (_, idx) => codeBlocks[Number(idx)]);
    return text;
  }

  function scrollToBottom() {
    chatFeed.scrollTop = chatFeed.scrollHeight;
  }

  function setPipelineStage(activeStage, detail = "") {
    const order = ["stt", "intent", "tools", "stream"];
    pipelineBar.classList.remove("hidden");
    const activeIdx = order.indexOf(activeStage);
    pipelineBar.querySelectorAll(".pipe-step").forEach((node) => {
      const idx = order.indexOf(node.dataset.stage);
      node.classList.remove("active", "done");
      if (idx < activeIdx) node.classList.add("done");
      if (idx === activeIdx) node.classList.add("active");
    });
    pipelineDetail.textContent = detail;
  }

  function setStreamingUI(isStreaming) {
    state.streaming = isStreaming;
    sendBtn.classList.toggle("hidden", isStreaming);
    cancelBtn.classList.toggle("hidden", !isStreaming);
    if (!isStreaming) {
      setTimeout(() => pipelineBar.classList.add("hidden"), 900);
    }
  }

  // --- API Loaders ---
  async function fetchJSON(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }

  async function refreshHealth() {
    try {
      const data = await fetchJSON("/api/health");
      const nodes = el("provider-nodes");
      nodes.innerHTML = Object.entries(data.providers)
        .map(([name, ok]) => `<span class="node-chip ${ok ? "ready" : ""}">${esc(name)}</span>`)
        .join("");
      const w = data.whisper || {};
      const wLabel = w.local_available
        ? `Whisper: faster-whisper (${w.model})`
        : w.openai_available
        ? "Whisper: OpenAI API"
        : "Whisper: unavailable";
      el("whisper-pill").textContent = wLabel;
    } catch (err) {
      console.error("Health check failed:", err);
    }
  }

  async function refreshSessions() {
    const list = await fetchJSON("/api/sessions");
    const container = el("session-list");
    container.innerHTML = list
      .map(
        (s) => `
      <div class="session-item ${s.id === state.sessionId ? "active" : ""}" data-id="${esc(s.id)}">
        <span class="session-item-title">${esc(s.title)}</span>
        ${s.id !== "default" ? `<button class="del-x" data-del-session="${esc(s.id)}">&times;</button>` : ""}
      </div>`
      )
      .join("");
  }

  async function loadSession(sessionId) {
    state.sessionId = sessionId;
    const data = await fetchJSON(`/api/sessions/${encodeURIComponent(sessionId)}`);
    el("active-session-title").textContent = data.session.title || "Session";
    renderMessages(data.messages || []);
    await refreshSessions();
    connectWebSocket();
  }

  function renderMessages(messages) {
    if (!messages.length) {
      chatFeed.innerHTML = `
        <div class="welcome-card">
          <h2>Welcome to NEXUS Command Center</h2>
          <p>
            Speak via <strong>Whisper STT</strong> or type a command. NEXUS classifies your intent in real time,
            executes safe local tools (memory, tasks, AST math, workspace inspector), routes to the best available
            LLM (or parallel <strong>AI Council</strong>), and streams every stage live over WebSockets.
          </p>
        </div>`;
      return;
    }
    chatFeed.innerHTML = "";
    for (const m of messages) {
      if (m.role === "user") {
        appendUserMessage(m.content, m.input_mode, m.stt_ms);
      } else {
        appendSavedAssistantMessage(m);
      }
    }
    scrollToBottom();
  }

  function appendUserMessage(text, inputMode = "text", sttMs = 0) {
    const welcome = chatFeed.querySelector(".welcome-card");
    if (welcome) welcome.remove();
    const card = document.createElement("div");
    card.className = "msg-card user";
    const modeBadge =
      inputMode === "voice"
        ? `<span class="badge voice">VOICE ${sttMs ? `(${Math.round(sttMs)}ms STT)` : ""}</span>`
        : `<span class="badge">TEXT</span>`;
    card.innerHTML = `
      <div class="msg-header">${modeBadge}</div>
      <div class="msg-body">${renderMarkdownLite(text)}</div>
    `;
    chatFeed.appendChild(card);
    scrollToBottom();
  }

  function createLiveAssistantCard() {
    const welcome = chatFeed.querySelector(".welcome-card");
    if (welcome) welcome.remove();
    const card = document.createElement("div");
    card.className = "msg-card assistant";
    card.innerHTML = `
      <div class="msg-header"></div>
      <div class="trace-reason"></div>
      <div class="tool-pills"></div>
      <div class="council-grid hidden"></div>
      <div class="msg-body"><em>Orchestrating...</em></div>
    `;
    chatFeed.appendChild(card);
    scrollToBottom();
    return {
      card,
      header: card.querySelector(".msg-header"),
      reason: card.querySelector(".trace-reason"),
      tools: card.querySelector(".tool-pills"),
      councilGrid: card.querySelector(".council-grid"),
      body: card.querySelector(".msg-body"),
      rawText: "",
      councilBuffers: {},
    };
  }

  function appendSavedAssistantMessage(m) {
    const turn = createLiveAssistantCard();
    const trace = m.trace || {};
    const badges = [];
    if (m.intent) badges.push(`<span class="badge intent">${esc(m.intent)}</span>`);
    if (m.provider) badges.push(`<span class="badge provider">${esc(m.provider)}:${esc(m.model)}</span>`);
    if (m.latency_ms) badges.push(`<span class="badge metric">${Math.round(m.latency_ms)} ms</span>`);
    if (m.tokens_out) badges.push(`<span class="badge metric">${m.tokens_out} tok</span>`);
    if (m.cost_usd) badges.push(`<span class="badge metric">$${Number(m.cost_usd).toFixed(5)}</span>`);
    turn.header.innerHTML = badges.join("");
    turn.reason.textContent = trace.reason || "";
    if (Array.isArray(trace.tools)) {
      turn.tools.innerHTML = trace.tools
        .map((t) => `<div class="tool-pill">${esc(t.tool)} &bull; ${renderMarkdownLite(t.summary)} (${t.duration_ms}ms)</div>`)
        .join("");
    }
    if (Array.isArray(trace.council_members) && trace.council_members.length) {
      turn.councilGrid.classList.remove("hidden");
      turn.councilGrid.innerHTML = trace.council_members
        .map(
          (cm) => `
        <div class="council-card">
          <div class="council-card-head">${esc(cm.member)}</div>
          <div>${renderMarkdownLite(cm.text)}</div>
        </div>`
        )
        .join("");
    }
    turn.body.innerHTML = renderMarkdownLite(m.content || "");
  }

  async function refreshTasks() {
    const tasks = await fetchJSON("/api/tasks");
    const list = el("tasks-list");
    if (!tasks.length) {
      list.innerHTML = `<div class="note-body">No tasks yet. Try saying "Add a task to..."</div>`;
      return;
    }
    list.innerHTML = tasks
      .map(
        (t) => `
      <div class="item-card">
        <div class="item-top">
          <label class="task-row">
            <input type="checkbox" data-toggle-task="${esc(t.id)}" ${t.status === "done" ? "checked" : ""} />
            <span class="${t.status === "done" ? "task-done" : ""}">${esc(t.title)}</span>
          </label>
          <span class="prio-dot prio-${esc(t.priority)}">${esc(t.priority)}</span>
          <button class="del-x" data-del-task="${esc(t.id)}">&times;</button>
        </div>
      </div>`
      )
      .join("");
  }

  async function refreshNotes(query = "") {
    const notes = await fetchJSON(`/api/notes?q=${encodeURIComponent(query)}`);
    const list = el("notes-list");
    if (!notes.length) {
      list.innerHTML = `<div class="note-body">No memory notes yet. Say "Remember that..." to capture knowledge.</div>`;
      return;
    }
    list.innerHTML = notes
      .map(
        (n) => `
      <div class="item-card">
        <div class="item-top">
          <strong>${esc(n.title)}</strong>
          <button class="del-x" data-del-note="${esc(n.id)}">&times;</button>
        </div>
        <div class="note-body">${esc(n.content)}</div>
      </div>`
      )
      .join("");
  }

  async function refreshTelemetry(data = null) {
    const t = data || (await fetchJSON("/api/telemetry"));
    const grid = el("telemetry-grid");
    const intentRows = (t.intents || [])
      .map((i) => `<div class="bar-row"><span>${esc(i.intent)}</span><span>${i.count}</span></div>`)
      .join("") || `<div class="note-body">No routed turns yet.</div>`;
    const provRows = (t.providers || [])
      .map((p) => `<div class="bar-row"><span>${esc(p.provider)}</span><span>${p.count} (${p.tokens_out} tok)</span></div>`)
      .join("") || `<div class="note-body">No provider calls yet.</div>`;

    grid.innerHTML = `
      <div class="stat-card"><div class="stat-label">Responses</div><div class="stat-value">${t.total_responses}</div></div>
      <div class="stat-card"><div class="stat-label">Voice / Text</div><div class="stat-value">${t.voice_interactions} / ${t.text_interactions}</div></div>
      <div class="stat-card"><div class="stat-label">Avg Latency</div><div class="stat-value">${t.avg_latency_ms} ms</div></div>
      <div class="stat-card"><div class="stat-label">Avg Whisper STT</div><div class="stat-value">${t.avg_stt_ms} ms</div></div>
      <div class="stat-card"><div class="stat-label">Actual Cost</div><div class="stat-value">$${Number(t.total_cost_usd).toFixed(4)}</div></div>
      <div class="stat-card"><div class="stat-label">Routing Savings</div><div class="stat-value">$${Number(t.estimated_savings_usd).toFixed(4)}</div></div>
      <div class="stat-card wide"><div class="stat-label">Intent Breakdown</div>${intentRows}</div>
      <div class="stat-card wide"><div class="stat-label">Provider Distribution</div>${provRows}</div>
    `;
  }

  // --- WebSocket ---
  function connectWebSocket() {
    if (state.ws) {
      state.ws.onclose = null;
      state.ws.close();
    }
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/${encodeURIComponent(state.sessionId)}`);
    state.ws = ws;

    ws.onopen = () => {
      wsBadge.textContent = "WS LIVE";
      wsBadge.className = "status-pill online";
    };

    ws.onclose = () => {
      wsBadge.textContent = "OFFLINE";
      wsBadge.className = "status-pill offline";
      setStreamingUI(false);
    };

    ws.onmessage = (event) => {
      const ev = JSON.parse(event.data);
      handleWsEvent(ev);
    };
  }

  function ensureTurn() {
    if (!state.currentTurn) {
      state.currentTurn = createLiveAssistantCard();
    }
    return state.currentTurn;
  }

  function handleWsEvent(ev) {
    const t = ev.type;
    if (t === "stt.start") {
      setStreamingUI(true);
      setPipelineStage("stt", `Transcribing ${ev.filename}...`);
      return;
    }
    if (t === "stt.done") {
      setPipelineStage("intent", `Whisper: "${ev.text.slice(0, 48)}" (${ev.latency_ms}ms)`);
      return;
    }
    if (t === "user.accepted") {
      appendUserMessage(ev.text, ev.input_mode);
      state.currentTurn = createLiveAssistantCard();
      return;
    }
    if (t === "intent.routed") {
      setPipelineStage("intent", `${ev.intent} -> ${ev.provider}`);
      const turn = ensureTurn();
      turn.header.innerHTML = `
        <span class="badge intent">${esc(ev.intent)} (${Math.round(ev.confidence * 100)}%)</span>
        <span class="badge provider">${esc(ev.provider)}:${esc(ev.model)}</span>
      `;
      turn.reason.textContent = ev.reason;
      return;
    }
    if (t === "tool.start") {
      setPipelineStage("tools", `Running ${ev.tool}...`);
      return;
    }
    if (t === "tool.result") {
      const turn = ensureTurn();
      const pill = document.createElement("div");
      pill.className = "tool-pill";
      pill.innerHTML = `${esc(ev.tool)} &bull; ${renderMarkdownLite(ev.summary)} (${ev.duration_ms}ms)`;
      turn.tools.appendChild(pill);
      scrollToBottom();
      return;
    }
    if (t === "state.sync") {
      refreshTasks();
      refreshNotes(el("memory-search-input").value);
      return;
    }
    if (t === "council.start") {
      const turn = ensureTurn();
      turn.councilGrid.classList.remove("hidden");
      turn.councilGrid.innerHTML = "";
      return;
    }
    if (t === "council.member_start") {
      const turn = ensureTurn();
      const div = document.createElement("div");
      div.className = "council-card";
      div.innerHTML = `<div class="council-card-head">${esc(ev.member)}</div><div class="council-text">...</div>`;
      turn.councilGrid.appendChild(div);
      turn.councilBuffers[ev.member] = { el: div.querySelector(".council-text"), text: "" };
      return;
    }
    if (t === "council.member_delta") {
      const turn = ensureTurn();
      const buf = turn.councilBuffers[ev.member];
      if (buf) {
        buf.text += ev.delta;
        buf.el.innerHTML = renderMarkdownLite(buf.text);
        scrollToBottom();
      }
      return;
    }
    if (t === "llm.start") {
      setPipelineStage("stream", `Streaming ${ev.provider}:${ev.model}...`);
      return;
    }
    if (t === "llm.delta") {
      const turn = ensureTurn();
      turn.rawText += ev.delta;
      turn.body.innerHTML = renderMarkdownLite(turn.rawText);
      scrollToBottom();
      return;
    }
    if (t === "llm.done") {
      setStreamingUI(false);
      setPipelineStage("stream", `Completed in ${ev.latency_ms} ms`);
      const m = ev.message || {};
      const turn = ensureTurn();
      turn.header.innerHTML += `
        <span class="badge metric">${Math.round(ev.latency_ms)} ms</span>
        <span class="badge metric">${m.tokens_out || 0} tok</span>
        ${m.cost_usd ? `<span class="badge metric">$${Number(m.cost_usd).toFixed(5)}</span>` : ""}
      `;
      if (state.ttsEnabled && m.content && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
        const utt = new SpeechSynthesisUtterance(m.content.replace(/[#*`]/g, "").slice(0, 600));
        window.speechSynthesis.speak(utt);
      }
      state.currentTurn = null;
      refreshSessions();
      if (ev.telemetry) refreshTelemetry(ev.telemetry);
      return;
    }
    if (t === "cancelled" || t === "error") {
      setStreamingUI(false);
      if (t === "error") {
        const turn = ensureTurn();
        turn.body.innerHTML = `<span style="color:var(--rose)">Error: ${esc(ev.message)}</span>`;
      }
      state.currentTurn = null;
    }
  }

  function sendTextPrompt(text) {
    const clean = text.trim();
    if (!clean || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    setStreamingUI(true);
    setPipelineStage("intent", "Classifying intent...");
    state.ws.send(
      JSON.stringify({
        type: "text",
        content: clean,
        provider: providerSelect.value || null,
        council: state.councilMode,
      })
    );
    promptInput.value = "";
    promptInput.style.height = "auto";
  }

  function sendAudioBlob(blob, filename) {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    const reader = new FileReader();
    reader.onloadend = () => {
      setStreamingUI(true);
      setPipelineStage("stt", "Uploading voice payload...");
      state.ws.send(
        JSON.stringify({
          type: "audio",
          data_b64: reader.result,
          filename,
          provider: providerSelect.value || null,
          council: state.councilMode,
        })
      );
    };
    reader.readAsDataURL(blob);
  }

  // --- Microphone + Live Waveform ---
  function drawWaveform() {
    if (!state.recording || !state.analyser) return;
    const ctx = waveformCanvas.getContext("2d");
    const buf = new Uint8Array(state.analyser.frequencyBinCount);
    state.analyser.getByteTimeDomainData(buf);
    ctx.clearRect(0, 0, waveformCanvas.width, waveformCanvas.height);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#22d3ee";
    ctx.beginPath();
    const slice = waveformCanvas.width / buf.length;
    for (let i = 0; i < buf.length; i++) {
      const y = (buf[i] / 128.0) * (waveformCanvas.height / 2);
      if (i === 0) ctx.moveTo(0, y);
      else ctx.lineTo(i * slice, y);
    }
    ctx.stroke();
    state.rafId = requestAnimationFrame(drawWaveform);
  }

  async function toggleMic() {
    if (state.recording) {
      state.recording = false;
      micBtn.classList.remove("recording");
      micBtn.textContent = "Mic";
      waveformBar.classList.add("hidden");
      clearInterval(state.recTimerId);
      cancelAnimationFrame(state.rafId);
      if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
        state.mediaRecorder.stop();
      }
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const AudioContextCls = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AudioContextCls();
      const source = state.audioCtx.createMediaStreamSource(stream);
      state.analyser = state.audioCtx.createAnalyser();
      state.analyser.fftSize = 256;
      source.connect(state.analyser);

      state.audioChunks = [];
      state.mediaRecorder = new MediaRecorder(stream);
      state.mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) state.audioChunks.push(e.data);
      };
      state.mediaRecorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        if (state.audioCtx) state.audioCtx.close();
        const blob = new Blob(state.audioChunks, { type: "audio/webm" });
        sendAudioBlob(blob, "mic_recording.webm");
      };

      state.recording = true;
      state.recStartTs = Date.now();
      micBtn.classList.add("recording");
      micBtn.textContent = "Stop";
      waveformBar.classList.remove("hidden");
      state.recTimerId = setInterval(() => {
        const secs = Math.floor((Date.now() - state.recStartTs) / 1000);
        const mm = String(Math.floor(secs / 60)).padStart(2, "0");
        const ss = String(secs % 60).padStart(2, "0");
        recTimer.textContent = `${mm}:${ss}`;
      }, 250);
      state.mediaRecorder.start();
      drawWaveform();
    } catch (err) {
      alert("Microphone access failed: " + err.message);
    }
  }

  // --- Event Listeners ---
  sendBtn.addEventListener("click", () => sendTextPrompt(promptInput.value));
  cancelBtn.addEventListener("click", () => {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: "cancel" }));
    }
  });

  promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendTextPrompt(promptInput.value);
    }
  });

  micBtn.addEventListener("click", toggleMic);
  audioFileInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file) {
      sendAudioBlob(file, file.name);
      e.target.value = "";
    }
  });

  councilToggle.addEventListener("click", () => {
    state.councilMode = !state.councilMode;
    councilToggle.classList.toggle("active", state.councilMode);
    councilToggle.textContent = `Council: ${state.councilMode ? "ON" : "OFF"}`;
  });

  ttsToggle.addEventListener("click", () => {
    state.ttsEnabled = !state.ttsEnabled;
    ttsToggle.classList.toggle("active", state.ttsEnabled);
    ttsToggle.textContent = `Voice Reply: ${state.ttsEnabled ? "ON" : "OFF"}`;
    if (!state.ttsEnabled && "speechSynthesis" in window) window.speechSynthesis.cancel();
  });

  el("new-session-btn").addEventListener("click", async () => {
    const sess = await fetchJSON("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "New Session" }),
    });
    await loadSession(sess.id);
  });

  el("session-list").addEventListener("click", async (e) => {
    const delId = e.target.dataset.delSession;
    if (delId) {
      e.stopPropagation();
      await fetchJSON(`/api/sessions/${encodeURIComponent(delId)}`, { method: "DELETE" });
      if (state.sessionId === delId) await loadSession("default");
      else await refreshSessions();
      return;
    }
    const item = e.target.closest(".session-item");
    if (item) await loadSession(item.dataset.id);
  });

  document.querySelectorAll(".quick-btn").forEach((btn) => {
    btn.addEventListener("click", () => sendTextPrompt(btn.dataset.prompt));
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      el(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  el("quick-task-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = el("quick-task-input").value.trim();
    if (!title) return;
    await fetchJSON("/api/tasks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, priority: el("quick-task-prio").value }),
    });
    el("quick-task-input").value = "";
    await refreshTasks();
  });

  el("tasks-list").addEventListener("click", async (e) => {
    const delId = e.target.dataset.delTask;
    if (delId) {
      await fetchJSON(`/api/tasks/${encodeURIComponent(delId)}`, { method: "DELETE" });
      await refreshTasks();
    }
  });

  el("tasks-list").addEventListener("change", async (e) => {
    const tid = e.target.dataset.toggleTask;
    if (tid) {
      await fetchJSON(`/api/tasks/${encodeURIComponent(tid)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: e.target.checked ? "done" : "open" }),
      });
      await refreshTasks();
    }
  });

  el("memory-search-input").addEventListener("input", (e) => refreshNotes(e.target.value));

  el("quick-note-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await fetchJSON("/api/notes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: el("quick-note-title").value.trim(),
        content: el("quick-note-content").value.trim(),
        tags: ["manual"],
      }),
    });
    el("quick-note-title").value = "";
    el("quick-note-content").value = "";
    await refreshNotes(el("memory-search-input").value);
  });

  el("notes-list").addEventListener("click", async (e) => {
    const nid = e.target.dataset.delNote;
    if (nid) {
      await fetchJSON(`/api/notes/${encodeURIComponent(nid)}`, { method: "DELETE" });
      await refreshNotes(el("memory-search-input").value);
    }
  });

  // Settings modal
  const settingsModal = el("settings-modal");
  el("settings-open-btn").addEventListener("click", () => settingsModal.classList.remove("hidden"));
  el("settings-close-btn").addEventListener("click", () => settingsModal.classList.add("hidden"));
  el("settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const body = {
      cost_mode: el("cfg-cost").value,
      whisper_mode: el("cfg-whisper").value,
      ollama_base_url: el("cfg-ollama").value,
    };
    if (el("cfg-gemini").value.trim()) body.gemini_api_key = el("cfg-gemini").value.trim();
    if (el("cfg-openai").value.trim()) body.openai_api_key = el("cfg-openai").value.trim();
    if (el("cfg-anthropic").value.trim()) body.anthropic_api_key = el("cfg-anthropic").value.trim();
    await fetchJSON("/api/config/runtime", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    settingsModal.classList.add("hidden");
    await refreshHealth();
  });

  // Boot
  (async () => {
    await Promise.all([refreshHealth(), refreshTasks(), refreshNotes(), refreshTelemetry(), loadSession("default")]);
  })();
})();
