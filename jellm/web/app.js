/* jelSI Redesigned Dual-Persona Frontend (Everyday + Pro) */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const state = {
    config: null,
    hardware: null,
    engine: null,
    models: { local: [], curated: [] },
    kpkgs: [],
    docs: [],
    memories: [],
    conversations: [],
    activeConvId: null,
    messages: [],
    attachments: [],
    mcpServers: [],
    cluster: { identity: null, manifest: null, peers: [], connectors: [], queue: [] },
    selectedConnectors: new Set(),
    streaming: false,
    abortController: null,
    improveTarget: null,
    cmdkIndex: 0,
    cmdkItems: [],
  };

  /* ==================== HELPERS & CLIPBOARD ==================== */
  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function toast(msg, kind = "") {
    const host = $("#toast-container");
    if (!host) return;
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    host.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.2s";
      setTimeout(() => el.remove(), 220);
    }, 3200);
  }

  async function api(url, opts = {}) {
    const fetchOpts = { ...opts };
    if (fetchOpts.body && !(fetchOpts.body instanceof FormData) && typeof fetchOpts.body !== "string") {
      fetchOpts.headers = { "Content-Type": "application/json", ...(fetchOpts.headers || {}) };
      fetchOpts.body = JSON.stringify(fetchOpts.body);
    }
    const res = await fetch(url, fetchOpts);
    const ct = res.headers.get("content-type") || "";
    const data = ct.includes("application/json") ? await res.json() : await res.text();
    if (!res.ok) {
      const errMsg = (data && data.error) ? data.error : `Request failed (${res.status})`;
      throw new Error(errMsg);
    }
    return data;
  }

  async function copyText(text, label = "Copied to clipboard") {
    const val = String(text ?? "");
    if (!val) return false;
    // Layer 1: Native QtWebEngine bridge (most reliable on desktop)
    try {
      if (window.jellmBridge && typeof window.jellmBridge.copyText === "function") {
        window.jellmBridge.copyText(val);
        toast(label, "ok");
        return true;
      }
    } catch (_) {}
    // Layer 2: Loopback OS clipboard API
    try {
      const r = await api("/api/clipboard", { method: "POST", body: { text: val } });
      if (r && r.copied) {
        toast(label, "ok");
        return true;
      }
    } catch (_) {}
    // Layer 3: Browser Clipboard API / textarea fallback
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(val);
        toast(label, "ok");
        return true;
      }
    } catch (_) {}
    try {
      const ta = document.createElement("textarea");
      ta.value = val;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
      toast(label, "ok");
      return true;
    } catch (_) {
      toast("Could not copy to clipboard", "err");
      return false;
    }
  }

  function openModal(id) {
    const m = document.getElementById(id);
    if (m) m.classList.remove("hidden");
  }
  function closeModal(id) {
    const m = document.getElementById(id);
    if (m) m.classList.add("hidden");
  }
  function closeAllPopovers() {
    $("#model-quick-popover")?.classList.add("hidden");
    $("#composer-ais-popover")?.classList.add("hidden");
  }

  /* ==================== NAVIGATION & MODES ==================== */
  function switchTab(tabName) {
    closeAllPopovers();
    const activeNav = tabName === "collab-history" ? "collaborate" : tabName;
    $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === activeNav));
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
    if (tabName === "collaborate" || tabName === "collab-history") {
      probeAndSyncCluster(false);
      loadMeshModelRecommendation();
      loadWanInvites();
    } else if (tabName === "connect") {
      loadConnectors();
    } else if (tabName === "maisp") {
      loadMaispUI();
    } else if (tabName === "knowledge") {
      loadKpkgs();
      loadGroundingDocs();
      loadMemories();
    } else if (tabName === "share") {
      loadCluster();
    } else if (tabName === "models") {
      loadModels();
      loadHardware();
      if (document.documentElement.dataset.uiMode === "advanced") {
        loadMLStatus();
        loadDatasets();
        loadEvalCases();
        loadStorageConnections();
      }
    } else if (tabName === "settings") {
      populateSettingsForm();
      if (document.documentElement.dataset.uiMode === "advanced") {
        loadGuardrailAudit();
      }
    } else if (tabName === "dev-studio") {
      if (typeof loadDevStudioStatus === "function") loadDevStudioStatus();
    }
  }

  function switchSubtab(panelEl, subtabName) {
    $$(".subtab-btn", panelEl).forEach((b) => b.classList.toggle("active", b.dataset.subtab === subtabName));
    $$(".subtab-pane", panelEl).forEach((p) => p.classList.toggle("active", p.id === `subtab-${subtabName}`));
    if (subtabName === "jelnet") loadMLStatus();
    if (subtabName === "evals") { loadDatasets(); loadEvalCases(); }
    if (subtabName === "hardware") { loadHardware(); loadStorageConnections(); }
    if (subtabName === "set-safety") loadGuardrailAudit();
  }

  function applyTheme(theme) {
    const t = theme === "light" ? "light" : "dark";
    document.documentElement.dataset.theme = t;
  }

  function applyUiMode(mode, persist = false) {
    const m = mode === "advanced" ? "advanced" : "simple";
    document.documentElement.dataset.uiMode = m;
    $("#btn-mode-simple")?.classList.toggle("active", m === "simple");
    $("#btn-mode-advanced")?.classList.toggle("active", m === "advanced");
    // Ensure Everyday mode always lands on the primary visible subtab in Models
    if (m === "simple") {
      const modelsPanel = $("#tab-models");
      if (modelsPanel) switchSubtab(modelsPanel, "models-store");
    }
    if (persist) {
      api("/api/config", { method: "POST", body: { app: { ui_mode: m } } }).catch(() => {});
    }
  }

  function applyNetworkUI(enabled, autoSearch = null) {
    const on = Boolean(enabled);
    $("#btn-net-offline")?.classList.toggle("active", !on);
    $("#btn-net-online")?.classList.toggle("active", on);
    const chk = $("#set-internet-enabled");
    if (chk) chk.checked = on;
    const autoChk = $("#set-auto-search");
    if (autoChk && autoSearch !== null) autoChk.checked = Boolean(autoSearch);
    const webChk = $("#chk-use-web");
    if (webChk) {
      if (!on) webChk.checked = false;
      else if (autoSearch === true || state.config?.internet?.auto_search) webChk.checked = true;
    }
  }

  async function setNetworkMode(online) {
    try {
      const updated = await api("/api/config", {
        method: "POST",
        body: { internet: { enabled: online, auto_search: online } },
      });
      state.config = updated;
      applyNetworkUI(online, online);
      toast(
        online
          ? "Online Mode & Web Search enabled!"
          : "Offline Mode active (100% private & local)",
        "ok"
      );
    } catch (e) {
      toast(e.message, "err");
    }
  }

  /* ==================== ENGINE & HEALTH ==================== */
  function renderEngineState() {
    const eng = state.engine || {};
    const running = Boolean(eng.running);
    const activeModel = eng.active_model || state.config?.model?.active_gguf || "No model selected";
    const cleanName = activeModel.replace(/\.gguf$/i, "").replace(/-Q\d.*$/i, "");
    const accel = eng.gpu_backend ? `${eng.gpu_backend}${eng.gpu_layers_active > 0 ? " GPU" : " CPU"}` : "Local";

    const activeModelEl = $("#chat-active-model");
    if (activeModelEl) activeModelEl.textContent = `${cleanName} Â· ${accel}`;
    if ($("#models-active-name")) $("#models-active-name").textContent = cleanName;
    $("#models-accel-badge").textContent = running ? `${accel} Accelerated` : "Hardware-Agnostic Auto";
    $("#models-engine-meta").textContent = running
      ? `Running ${activeModel} on port ${eng.port || 8421} Â· ${eng.gpu_layers_active > 0 ? "GPU offload active" : "CPU mode"}`
      : (eng.last_error ? `Paused: ${eng.last_error}` : `Ready to start ${activeModel} locally on demand.`);

    const dot = $("#engine-dot");
    const lbl = $("#engine-status-label");
    if (dot) dot.className = `dot ${running ? "dot-ok" : "dot-warn"}`;
    if (lbl) lbl.textContent = running ? "Ready" : "Engine Idle";

    const btnText = running ? "Stop Engine" : (state.needsSetup ? "Install Engine" : "Start Engine");
    if ($("#btn-engine-toggle")) $("#btn-engine-toggle").textContent = btnText;
    if ($("#btn-models-engine-toggle")) $("#btn-models-engine-toggle").textContent = btnText;
    if ($("#stat-runtime-state")) $("#stat-runtime-state").textContent = running ? "Running" : (state.needsSetup ? "Setup Needed" : "Idle");
  }

  let _setupPollTimer = null;

  function renderSetupBanner(setupObj, needsSetup) {
    state.needsSetup = Boolean(needsSetup);
    const banner = $("#setup-banner");
    const isRunning = Boolean(setupObj?.running);
    if (!isRunning && _setupPollTimer) {
      clearInterval(_setupPollTimer);
      _setupPollTimer = null;
    }
    if (!banner) return;
    const show = Boolean(needsSetup || isRunning);
    banner.classList.toggle("hidden", !show);
    if (!show) return;

    const btn = $("#btn-run-runtime-setup");
    const progWrap = $("#setup-progress-wrap");
    const progBar = $("#setup-progress-bar");
    const progText = $("#setup-progress-text");
    const titleEl = $("#setup-banner-title");

    if (isRunning) {
      if (btn) { btn.disabled = true; btn.textContent = "Installing..."; }
      progWrap?.classList.remove("hidden");
      if (progBar) progBar.style.width = `${Math.max(4, Math.min(100, setupObj.pct || 5))}%`;
      if (progText) progText.textContent = setupObj.message || "Downloading local AI engine & model...";
      if (titleEl) titleEl.textContent = "Installing Local AI Engine & Starter Model...";
      if (!_setupPollTimer) {
        _setupPollTimer = setInterval(pollRuntimeSetup, 1200);
      }
    } else {
      const hasEngine = Boolean(state.engine?.runtime_installed || setupObj?.runtime_installed);
      const subEl = $("#setup-banner-sub");
      if (hasEngine) {
        if (titleEl) titleEl.textContent = "Local AI Engine Ready âœ“ â€” Download Starter Model to Begin";
        if (subEl) subEl.textContent = "Your hardware-accelerated local AI engine is already installed! Download Qwen3-4B (2.33 GB) once â€” everything runs 100% offline afterward.";
        if (btn) { btn.disabled = false; btn.textContent = "Download Starter Model (Qwen3-4B)"; }
      } else {
        if (titleEl) titleEl.textContent = "First-time setup needed: Install Local AI Engine & Starter Model";
        if (subEl) subEl.textContent = "Downloads the hardware-matched local engine (CUDA / Metal / Vulkan / CPU) + compact Qwen3-4B model (~2.4 GB). 100% offline afterward.";
        if (btn) { btn.disabled = false; btn.textContent = "Install Local Engine & Model"; }
      }
      if (setupObj?.error) {
        progWrap?.classList.remove("hidden");
        if (progBar) progBar.style.width = "0%";
        if (progText) progText.textContent = `Error: ${setupObj.error}`;
      } else {
        progWrap?.classList.add("hidden");
      }
    }
  }

  async function pollRuntimeSetup() {
    try {
      const st = await api("/api/runtime/setup/status");
      renderSetupBanner(st, st.needs_setup);
      if (!st.running) {
        if (_setupPollTimer) {
          clearInterval(_setupPollTimer);
          _setupPollTimer = null;
        }
        if (st.done && !st.error && !state._setupDoneToasted) {
          state._setupDoneToasted = true;
          toast("Local AI Engine & Qwen3-4B installed and ready!", "ok");
        } else if (st.error && !state._setupDoneToasted) {
          state._setupDoneToasted = true;
          toast(`Setup failed: ${st.error}`, "err");
        }
        await Promise.all([loadHealth(), loadModels()]);
      }
    } catch (_) {}
  }

  async function startRuntimeSetup() {
    try {
      state._setupDoneToasted = false;
      const st = await api("/api/runtime/setup", { method: "POST", body: { include_model: true } });
      renderSetupBanner(st, true);
      toast("Downloading local AI engine & starter model â€” watch progress at top!", "ok");
    } catch (e) {
      toast(e.message, "err");
    }
  }

  async function toggleEngine() {
    const running = Boolean(state.engine?.running);
    if (!running && state.needsSetup) {
      await startRuntimeSetup();
      return;
    }
    const btns = [$("#btn-engine-toggle"), $("#btn-models-engine-toggle")].filter(Boolean);
    btns.forEach((b) => { b.disabled = true; b.textContent = running ? "Stopping..." : "Starting..."; });
    try {
      const res = await api(running ? "/api/engine/stop" : "/api/engine/start", { method: "POST" });
      state.engine = res.engine || state.engine;
      renderEngineState();
      toast(running ? "Local AI engine stopped" : (res.started ? "Local AI engine is ready!" : (state.engine?.last_error || "Could not start engine â€” click Install Engine")), res.started || running ? "ok" : "err");
    } catch (e) {
      toast(e.message, "err");
    } finally {
      btns.forEach((b) => { b.disabled = false; });
      renderEngineState();
    }
  }

  async function loadHealth() {
    try {
      const h = await api("/api/health");
      state.engine = h.engine || {};
      if (h.hardware) state.hardware = h.hardware;
      renderSetupBanner(h.setup, h.needs_setup);
      renderEngineState();
      renderHardwareMini();
    } catch (_) {}
  }

  /* ==================== HARDWARE ==================== */
  function renderHardwareMini() {
    const hw = state.hardware;
    if (!hw) return;
    const ramFree = hw.ram_available_gb ?? hw.ram_free_gb ?? 0;
    const ramTot = hw.ram_total_gb ?? 16;
    const ramPct = Math.min(100, Math.max(5, Math.round(((ramTot - ramFree) / Math.max(1, ramTot)) * 100)));
    if ($("#mini-ram")) $("#mini-ram").textContent = `${ramFree.toFixed(1)} GB free`;
    if ($("#mini-ram-bar")) $("#mini-ram-bar").style.width = `${ramPct}%`;

    const diskFree = hw.disk_free_gb ?? 0;
    const diskTot = hw.disk_total_gb ?? 100;
    const diskPct = Math.min(100, Math.max(5, Math.round(((diskTot - diskFree) / Math.max(1, diskTot)) * 100)));
    if ($("#mini-disk")) $("#mini-disk").textContent = `${diskFree.toFixed(0)} GB free`;
    if ($("#mini-disk-bar")) $("#mini-disk-bar").style.width = `${diskPct}%`;

    if ($("#stat-ram-free")) $("#stat-ram-free").textContent = `${ramFree.toFixed(1)} / ${ramTot.toFixed(0)} GB`;
    if ($("#stat-disk-free")) $("#stat-disk-free").textContent = `${diskFree.toFixed(0)} GB`;

    const grid = $("#hw-telemetry-grid");
    if (grid) {
      grid.innerHTML = `
        <div class="stat-chip"><span>Platform</span><strong>${esc(hw.os || "Local")}</strong></div>
        <div class="stat-chip"><span>CPU Threads</span><strong>${esc(hw.cpu_threads || hw.cpu_count || "--")}</strong></div>
        <div class="stat-chip"><span>RAM Free</span><strong>${ramFree.toFixed(1)} / ${ramTot.toFixed(1)} GB</strong></div>
        <div class="stat-chip"><span>Storage Free</span><strong>${diskFree.toFixed(1)} GB</strong></div>
      `;
    }
  }

  async function loadHardware() {
    try {
      state.hardware = await api("/api/hardware");
      renderHardwareMini();
      const cfgHw = state.config?.hardware || {};
      const ramLim = Math.round(cfgHw.ram_limit_gb || 16);
      const diskLim = Math.round(cfgHw.storage_limit_gb || 100);
      if ($("#rng-ram-budget")) { $("#rng-ram-budget").value = ramLim; $("#lbl-ram-budget").textContent = ramLim; }
      if ($("#rng-storage-budget")) { $("#rng-storage-budget").value = diskLim; $("#lbl-storage-budget").textContent = diskLim; }
    } catch (_) {}
  }

  /* ==================== KNOWLEDGE PACKS (.kpkg) ==================== */
  function updateKpkgBadges() {
    const n = state.kpkgs.length;
    const navBadge = $("#nav-badge-kpkg");
    if (navBadge) {
      navBadge.textContent = String(n);
      navBadge.classList.toggle("badge-ok", n > 0);
    }

    const heroCount = $("#hero-kpkg-count");
    const heroPill = $("#hero-packs-pill");
    if (heroCount) heroCount.textContent = n > 0 ? `${n} Knowledge Pack${n === 1 ? "" : "s"}` : "Knowledge Packs";
    if (heroPill) {
      heroPill.textContent = n > 0 ? `${n} Ready` : "Ready";
      heroPill.className = `mini-pill ${n > 0 ? "pill-ok" : "pill-muted"}`;
    }
  }

  function renderKpkgGrid() {
    const host = $("#kpkg-list");
    if (!host) return;
    if (!state.kpkgs.length) {
      host.innerHTML = `<div class="empty-state">No Knowledge Packs installed yet. Use the Autonomous Pack Builder above or drop a <code>.kpkg</code> file!</div>`;
      return;
    }
    host.innerHTML = state.kpkgs.map((p) => {
      const fname = esc(p.filename || "");
      const kws = (p.trigger_keywords || []).slice(0, 5);
      const sampleTopic = kws[0] || p.name || "this topic";
      const statusText = p.trained ? "âœ“ Active &amp; Learned" : "âœ“ Active";
      return `
        <div class="pack-card pack-list-row is-active">
          <div class="pack-row-info">
            <div class="pack-name">${esc(p.name || p.filename)}</div>
            <div class="muted-xs pack-row-meta"><span class="status-ok-text">${statusText}</span> Â· ${esc(p.size_kb || 0)} KB Â· ${esc(p.privacy === "private" ? "Private" : "Shareable")}</div>
          </div>
          <div class="pack-card-foot">
            <button type="button" class="btn btn-secondary btn-xs btn-kpkg-try" data-pack-name="${esc(p.name || p.filename)}" data-topic="${esc(sampleTopic)}">Try in Chat</button>
            <button type="button" class="btn btn-ghost btn-xs btn-kpkg-inspect" data-filename="${fname}" title="Inspect chapters, rigor score &amp; Q&amp;A inside this pack">Inspect</button>
            <button type="button" class="btn btn-ghost btn-xs btn-kpkg-refine" data-filename="${fname}" title="Self-audit chapters, purge fluff/scrapes, re-author via official docs + Q&amp;A, self-exam &amp; patch gaps">Audit &amp; Refine</button>
            <button type="button" class="btn btn-ghost btn-xs btn-kpkg-deepen" data-filename="${fname}" title="Add 3 new Mastery-level technical modules &amp; re-train jelSI">Deepen</button>
            <a class="btn btn-ghost btn-xs btn-kpkg-export" href="/api/kpkg/${encodeURIComponent(p.filename || "")}/download" download="${fname}" data-filename="${fname}" title="Export signed .kpkg file to save or share">Export</a>
            <button type="button" class="btn btn-ghost btn-xs btn-kpkg-delete" data-filename="${fname}" title="Delete pack">Delete</button>
          </div>
        </div>
      `;
    }).join("");
  }

  async function loadKpkgs() {
    try {
      const res = await api("/api/kpkg/list");
      state.kpkgs = res.packages || [];
      updateKpkgBadges();
      renderKpkgGrid();
    } catch (_) {}
  }

  async function uploadKpkgFile(file) {
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    toast(`Importing ${file.name}...`);
    try {
      const res = await api("/api/kpkg/upload", { method: "POST", body: fd });
      toast(`"${res.name || file.name}" is verified, ON, and ready in chat!`, "ok");
      await loadKpkgs();
    } catch (e) {
      toast(e.message, "err");
    }
  }

  /* ==================== GROUNDING FILES & MEMORY ==================== */
  async function uploadGroundingFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const tags = ($("#grounding-upload-tags")?.value || "").trim();
    for (const f of files) {
      if (f.name.toLowerCase().endsWith(".kpkg")) {
        await uploadKpkgFile(f);
        continue;
      }
      const fd = new FormData();
      fd.append("file", f);
      fd.append("tags", tags);
      try {
        const res = await api("/api/grounding/upload", { method: "POST", body: fd });
        toast(`Added "${res.title || f.name}" (${res.chunks || 0} searchable sections)`, "ok");
      } catch (e) {
        toast(`Could not add ${f.name}: ${e.message}`, "err");
      }
    }
    await loadGroundingDocs();
  }

  function renderGroundingDocs() {
    const host = $("#grounding-doc-list");
    if (!host) return;
    if (!state.docs.length) {
      host.innerHTML = `<div class="empty-state">No files or notes added yet. Drop any PDF, document (.docx), spreadsheet, or note above!</div>`;
      return;
    }
    host.innerHTML = state.docs.map((d) => `
      <div class="list-row">
        <div class="list-row-body">
          <div class="list-row-title">
            <span>${esc(d.title)}</span>
            <span class="mini-pill ${d.enabled ? "pill-ok" : "pill-muted"}">${d.enabled ? "Active" : "Paused"}</span>
            ${(d.tags || []).map((t) => `<span class="tag-chip">${esc(t)}</span>`).join("")}
          </div>
          <div class="list-row-sub">${esc(d.source)} Â· ${esc(d.chunk_count ?? d.chunks ?? "")} chunks</div>
        </div>
        <div class="list-row-actions">
          <button type="button" class="btn btn-ghost btn-xs advanced-only btn-doc-chunks" data-doc-id="${d.id}" data-doc-title="${esc(d.title)}">Chunks</button>
          <label class="switch" title="Include this file in chat answers">
            <input type="checkbox" class="doc-toggle-chk" data-doc-id="${d.id}" ${d.enabled ? "checked" : ""} />
            <span class="slider"></span>
          </label>
          <button type="button" class="btn btn-ghost btn-xs btn-doc-del" data-doc-id="${d.id}">Delete</button>
        </div>
      </div>
    `).join("");
  }

  async function loadGroundingDocs() {
    try {
      const res = await api("/api/grounding/docs");
      state.docs = res.documents || [];
      renderGroundingDocs();
    } catch (_) {}
  }

  async function loadMemories() {
    try {
      const res = await api("/api/ml/status");
      state.memories = res.memories || [];
      const host = $("#memory-list");
      if (host) {
        if (!state.memories.length) {
          host.innerHTML = `<div class="empty-state">No saved memories yet. Tell jelSI something about your preferences above!</div>`;
        } else {
          host.innerHTML = state.memories.map((m) => `
            <div class="list-row">
              <div class="list-row-body">
                <div class="list-row-title">${esc(m.content)}</div>
                <div class="list-row-sub">${esc(m.kind || "fact")}</div>
              </div>
              <button type="button" class="btn btn-ghost btn-xs btn-mem-del" data-mem-id="${m.id}">Remove</button>
            </div>
          `).join("");
        }
      }
      if ($("#teach-stats") && res.reranker) {
        $("#teach-stats").textContent = `Local neural reranker step: ${res.reranker.step || 0} Â· Saved SFT examples: ${res.sft_count ?? 0}`;
      }
    } catch (_) {}
  }

  /* ==================== SHARE & OTHER AIs (jelMesh + Multi-LLM) ==================== */
  function updateShareBadges() {
    const connCount = (state.cluster.connectors || []).length;
    const peerCount = (state.cluster.peers || []).length;
    const collabBadge = $("#nav-badge-collab");
    if (collabBadge) {
      collabBadge.textContent = String(peerCount);
      collabBadge.classList.toggle("badge-ok", peerCount > 0);
    }
    const navBadge = $("#nav-badge-share");
    if (navBadge) {
      navBadge.textContent = String(connCount);
      navBadge.classList.toggle("badge-ok", connCount > 0);
    }
    const selCount = state.selectedConnectors.size;
    const aiLbl = $("#composer-ais-label");
    const aiBtn = $("#btn-composer-ais");
    if (aiLbl) aiLbl.textContent = selCount > 0 ? `Other AIs Â· ${selCount}` : "Other AIs";
    if (aiBtn) aiBtn.classList.toggle("active", selCount > 0);
  }

  function renderComposerAisPopover() {
    const host = $("#council-picker");
    if (!host) return;
    const conns = state.cluster.connectors || [];
    if (!conns.length) {
      host.innerHTML = `<div class="empty-state">No other AIs connected yet.<br/>Connect <strong>Ollama</strong>, <strong>LM Studio</strong>, or <strong>ChatGPT / Gemini</strong> in 1 click!</div>`;
      return;
    }
    host.innerHTML = conns.map((c) => {
      const checked = state.selectedConnectors.has(c.id);
      return `
        <label class="popover-row ${checked ? "active" : ""}">
          <div class="list-row-body">
            <div style="font-weight:600;">${esc(c.name)}</div>
            <div class="muted-xs">${esc(c.model || "")} Â· ${esc(c.base_url || "")}</div>
          </div>
          <input type="checkbox" class="council-chk" value="${esc(c.id)}" ${checked ? "checked" : ""} />
        </label>
      `;
    }).join("");
  }

  function renderClusterUI() {
    const { identity, peers, connectors } = state.cluster;
    const cfgCluster = state.config?.cluster || {};
    const sharingOn = Boolean(cfgCluster.listen_lan || cfgCluster.allow_peer_queries || cfgCluster.allow_knowledge_share);
    if ($("#chk-peer-sharing-easy")) $("#chk-peer-sharing-easy").checked = sharingOn;

    const port = state.cluster.network?.bound_port || state.config?.app?.port || 8420;
    const net = state.cluster.network || {};
    const lanUrl = net.share_url || (net.lan_ip ? `http://${net.lan_ip}:${port}` : "");
    const shareDisplay = lanUrl || `http://<your-lan-ip>:${port}`;
    if ($("#my-share-address")) $("#my-share-address").textContent = shareDisplay;
    const lanBadge = $("#my-share-lan-status");
    if (lanBadge) {
      if (sharingOn && net.lan_active && net.lan_ip) {
        lanBadge.textContent = "Live on LAN";
        lanBadge.className = "mini-pill pill-ok";
      } else if (sharingOn && net.lan_ip) {
        lanBadge.textContent = "LAN Ready";
        lanBadge.className = "mini-pill pill-ok";
      } else {
        lanBadge.textContent = "Sharing OFF";
        lanBadge.className = "mini-pill pill-warn";
      }
    }
    const myNodeName = cfgCluster.node_name || "jelSI-Local-Node";
    if ($("#my-node-name")) $("#my-node-name").textContent = myNodeName;
    const myNameInp = $("#my-node-name-input");
    if (myNameInp && document.activeElement !== myNameInp) myNameInp.value = myNodeName;
    if ($("#my-node-id") && identity) $("#my-node-id").textContent = (identity.node_id || "").slice(0, 14);

    // Connected Other AIs
    const connList = $("#connectors-list");
    if (connList) {
      if (!connectors.length) {
        connList.innerHTML = `<div class="empty-state">No other AIs connected yet. Pick a 1-click preset above to connect Ollama, LM Studio, or ChatGPT!</div>`;
      } else {
        connList.innerHTML = connectors.map((c) => `
          <div class="list-row">
            <div class="list-row-body">
              <div class="list-row-title">${esc(c.name)} <span class="mini-pill pill-accent">${esc(c.model || "default")}</span></div>
              <div class="list-row-sub">${esc(c.base_url)}</div>
            </div>
            <div class="list-row-actions">
              <button type="button" class="btn btn-secondary btn-xs btn-conn-test" data-conn-id="${esc(c.id)}">Test</button>
              <button type="button" class="btn btn-ghost btn-xs btn-conn-del" data-conn-id="${esc(c.id)}">Remove</button>
            </div>
          </div>
        `).join("");
      }
    }

    // Connected Friends / Peers
    const peerList = $("#peers-list");
    if (peerList) {
      if (!peers.length) {
        peerList.innerHTML = `<div class="empty-state">No friends connected yet. Share your address above or paste a friend's address to connect!</div>`;
      } else {
        const livenessMap = state.cluster.liveness || state.cluster.liveStates?.peer_liveness || {};
        peerList.innerHTML = peers.map((p) => {
          const isTrusted = p.trust === "trusted" || Boolean(p.trusted);
          const allowDel = Boolean(p.acl?.allow_delegation);
          const shareKpkgs = p.acl?.share_kpkgs !== false;
          const disp = p.display_name || p.nickname || p.node_name || p.name || p.node_id;
          const sharedSub = p.nickname && p.node_name && p.nickname !== p.node_name ? ` Â· Shared: ${p.node_name}` : "";
          const lv = livenessMap[p.node_id];
          let livePill = `<span class="mini-pill pill-muted">Unchecked</span>`;
          if (lv) {
            if (!lv.online) livePill = `<span class="mini-pill pill-warn">ðŸ”´ Offline</span>`;
            else if (lv.collab_ready) livePill = `<span class="mini-pill pill-ok">ðŸŸ¢ Online Â· ${Math.round(lv.latency_ms || 0)}ms Â· Ready</span>`;
            else livePill = `<span class="mini-pill pill-warn">ðŸŸ¡ Online Â· ${esc((lv.collab_reason || "Check remote trust").slice(0, 36))}</span>`;
          }
          return `
          <div class="peer-row-wrap">
            <div class="list-row">
              <div class="list-row-body">
                <div class="list-row-title">
                  <span>${esc(disp)}</span>
                  ${livePill}
                  <span class="mini-pill ${isTrusted ? "pill-ok" : "pill-warn"}">${isTrusted ? "Trusted" : "Pending"}</span>
                </div>
                <div class="list-row-sub">${esc(p.endpoint || p.url || "")}${esc(sharedSub)} Â· ID ${esc((p.node_id || "").slice(0, 12))}</div>
              </div>
              <div class="list-row-actions">
                <label class="cap-pill" style="cursor:pointer;" title="Allow this peer to run &amp; share Collaborative Mesh tasks">
                  <input type="checkbox" class="peer-acl-del-chk" data-peer-id="${esc(p.node_id)}" ${allowDel ? "checked" : ""} />
                  <span>Allow Tasks</span>
                </label>
                <label class="cap-pill" style="cursor:pointer;" title="Show or hide your shareable .kpkg Knowledge Packs to this connection">
                  <input type="checkbox" class="peer-acl-kpkg-chk" data-peer-id="${esc(p.node_id)}" ${shareKpkgs ? "checked" : ""} />
                  <span>${shareKpkgs ? "ðŸ‘ï¸ Show my .kpkgs" : "ðŸ™ˆ Hide my .kpkgs"}</span>
                </label>
                <button type="button" class="btn btn-secondary btn-xs btn-peer-kpkgs" data-peer-id="${esc(p.node_id)}" data-peer-name="${esc(disp)}" title="Browse and download individual Knowledge Packs shared by this peer">ðŸ“¦ View Packs</button>
                <button type="button" class="btn btn-ghost btn-xs btn-peer-rename" data-peer-id="${esc(p.node_id)}" data-current-nick="${esc(p.nickname || "")}" data-shared-name="${esc(p.node_name || "")}" title="Set a local nickname override (or leave blank to show their shared display name)">Nickname</button>
                <button type="button" class="btn btn-secondary btn-xs btn-peer-pull" data-peer-id="${esc(p.node_id)}">Pull Knowledge</button>
                <label class="switch" title="Trust this device">
                  <input type="checkbox" class="peer-trust-chk" data-peer-id="${esc(p.node_id)}" ${isTrusted ? "checked" : ""} />
                  <span class="slider"></span>
                </label>
                <button type="button" class="btn btn-ghost btn-xs btn-peer-del" data-peer-id="${esc(p.node_id)}">Remove</button>
              </div>
            </div>
            <div class="peer-kpkg-drawer hidden" data-drawer-peer="${esc(p.node_id)}"></div>
          </div>
        `;
        }).join("");
      }
    }

    const delSel = $("#delegate-peer-select");
    if (delSel) {
      delSel.innerHTML = peers.length
        ? peers.map((p) => `<option value="${esc(p.node_id)}">${esc(p.display_name || p.nickname || p.node_name || p.node_id)}</option>`).join("")
        : `<option value="">No peers connected</option>`;
    }

    const abPeerSel = $("#autobuild-peer");
    if (abPeerSel) {
      const prevVal = abPeerSel.value || "";
      abPeerSel.innerHTML =
        `<option value="">ðŸ¤ No Peer AI (Local Only)</option>` +
        connectors
          .map((c) => `<option value="${esc(c.id)}">ðŸ¤ ${esc(c.name)} (${esc(c.model || "API")})</option>`)
          .join("");
      if (prevVal && connectors.some((c) => c.id === prevVal)) {
        abPeerSel.value = prevVal;
      }
    }

    const outSel = $("#mesh-output-device-select");
    if (outSel) {
      const prevOut = outSel.value || "self";
      const selfName = state.config?.cluster?.node_name || "This Device";
      const outLiveness = state.cluster.liveness || state.cluster.liveStates?.peer_liveness || {};
      const opts = [
        `<option value="self">This Device (${esc(selfName)})</option>`,
        `<option value="all">All Online Connected Nodes</option>`,
        ...peers
          .filter((p) => p.trust === "trusted")
          .map((p) => {
            const lv = outLiveness[p.node_id];
            const isOff = lv && !lv.online;
            const label = p.display_name || p.nickname || p.node_name || p.node_id;
            return `<option value="${esc(p.node_id)}"${isOff ? " disabled" : ""}>${esc(label)}${isOff ? " (Offline)" : ""}</option>`;
          }),
      ];
      outSel.innerHTML = opts.join("");
      const keepOpt = Array.from(outSel.options).find((o) => o.value === prevOut && !o.disabled);
      outSel.value = keepOpt ? prevOut : "self";
    }

    updateShareBadges();
    renderComposerAisPopover();
    renderNodeMapSVG();
    renderBeehiveHardwareStrip();
    renderCollabJobs();
  }

  function renderBeehiveHardwareStrip() {
    const strip = $("#beehive-hardware-strip");
    if (!strip) return;
    const comp = state.cluster.computeProfile || {};
    const peers = state.cluster.peers || [];
    const lvMap = state.cluster.liveness || state.cluster.liveStates?.peer_liveness || {};
    const readyPeers = peers.filter((p) => {
      const lv = lvMap[p.node_id];
      return p.trust === "trusted" && p.acl?.allow_delegation && Boolean(lv && lv.online === true && lv.collab_ready === true);
    });
    const totalNodes = 1 + readyPeers.length;
    let totalRam = Number(comp.ram_total_gb || 0);
    let totalCores = Number(comp.cpu_cores || 0);
    let totalScore = Number(comp.compute_score || 0);
    for (const p of readyPeers) {
      const pc = p.node_card?.compute_profile || {};
      const lv = lvMap[p.node_id] || {};
      totalRam += Number(pc.ram_total_gb || 0);
      totalCores += Number(pc.cpu_cores || 0);
      totalScore += Number(lv.compute_score || pc.compute_score || 0);
    }
    const modeTxt = totalNodes > 1
      ? `<strong>âš¡ ${totalNodes} jelMesh Nodes Ready</strong>`
      : `<strong>âš¡ 1 Local Node</strong> <span class="muted-xs">(Connect &amp; trust another jelSI device below to pool hardware)</span>`;
    strip.innerHTML = `
      ${modeTxt}
      <span class="mini-pill pill-accent">âš¡ Combined Score: ${Math.round(totalScore)}</span>
      ${totalRam ? `<span class="mini-pill pill-ok">ðŸ§  ${totalRam.toFixed(0)} GB Combined RAM</span>` : ""}
      ${totalCores ? `<span class="mini-pill pill-muted">âš™ï¸ ${totalCores} Total Cores</span>` : ""}
    `;
  }

  function renderNodeMapSVG() {
    const host = $("#mesh-nodemap-canvas");
    if (!host) return;
    const identity = state.cluster.identity || {};
    const selfId = identity.node_id || "self";
    const selfName = state.config?.cluster?.node_name || "This Device";
    const comp = state.cluster.computeProfile || {};
    const selfScore = comp.compute_score ?? "--";
    const pill = $("#nodemap-self-score-pill");
    if (pill) pill.textContent = `My Score: ${selfScore}`;

    const peers = state.cluster.peers || [];
    const liveMap = state.cluster.liveStates?.node_states || {};
    const livenessMap = state.cluster.liveness || state.cluster.liveStates?.peer_liveness || {};
    const jobs = state.cluster.collabJobs || [];
    const latestLeaderId = state._liveCollabElection?.leader_node_id || jobs[0]?.leader_node_id || "";

    const onlinePeers = peers.filter((p) => livenessMap[p.node_id]?.online).length;
    const onlinePill = $("#nodemap-online-pill");
    if (onlinePill) {
      onlinePill.textContent = peers.length ? `${onlinePeers}/${peers.length} Peers Online` : "Solo Node";
      onlinePill.className = `mini-pill ${onlinePeers > 0 ? "pill-ok" : "pill-muted"}`;
    }

    const W = 760;
    const H = 290;
    const cx = W / 2;
    const cy = H / 2;
    const radiusX = Math.min(265, W * 0.36);
    const radiusY = Math.min(98, H * 0.35);

    const nodes = [
      {
        id: selfId,
        name: selfName,
        isSelf: true,
        trusted: true,
        allowDel: true,
        score: comp.compute_score || 0,
        gpu: comp.gpu_label || "Local",
        ram: comp.ram_total_gb ? `${comp.ram_total_gb} GB` : "",
        model: (comp.active_model || "").replace(/\.gguf$/i, ""),
        x: cx,
        y: cy,
        live: liveMap[selfId] || null,
        isLeader: (liveMap[selfId]?.is_leader) || (latestLeaderId && latestLeaderId === selfId),
        kpkgs: (state.cluster.manifest?.mounted_packages || []).map((p) => p.name || p.package_id),
      },
    ];

    peers.forEach((p, idx) => {
      const angle = (2 * Math.PI * idx) / Math.max(1, peers.length) - Math.PI / 2;
      const pComp = p.node_card?.compute_profile || {};
      const pid = p.node_id;
      const lv = livenessMap[pid] || null;
      const scoreVal = lv?.compute_score || pComp.compute_score || 0;
      nodes.push({
        id: pid,
        name: p.display_name || p.nickname || p.node_name || pid.slice(0, 10),
        sharedName: p.node_name || "",
        nickname: p.nickname || "",
        isSelf: false,
        trusted: p.trust === "trusted",
        allowDel: Boolean(p.acl?.allow_delegation),
        liveness: lv,
        score: scoreVal,
        gpu: lv?.gpu_label || pComp.gpu_label || (p.trust === "trusted" ? "Peer" : "Pending"),
        ram: pComp.ram_total_gb ? `${pComp.ram_total_gb} GB` : "",
        model: (lv?.active_model || p.node_card?.active_model || pComp.active_model || "").replace(/\.gguf$/i, ""),
        endpoint: p.endpoint || "",
        x: cx + radiusX * Math.cos(angle),
        y: cy + radiusY * Math.sin(angle),
        live: liveMap[pid] || null,
        isLeader: (lv ? Boolean(lv.online) : true) && ((liveMap[pid]?.is_leader) || (latestLeaderId && latestLeaderId === pid)),
        kpkgs: (p.node_card?.mounted_packages || []).map((k) => k.name || k.package_id),
        rawPeer: p,
      });
    });

    state._nodemapNodes = nodes;

    const edgesSvg = nodes.slice(1).map((nd) => {
      const online = nd.liveness ? Boolean(nd.liveness.online) : null;
      const ready = Boolean(nd.liveness?.collab_ready);
      const stroke = nd.live?.status === "working"
        ? "#06B6D4"
        : online === false
          ? "#F43F5E"
          : ready ? "#10B981" : (online === true ? "#F59E0B" : (nd.trusted ? "#6366F1" : "#94A3B8"));
      const dash = nd.live?.status === "working" ? "6 4" : (online === false || !ready ? "5 5" : "");
      return `<line x1="${cx}" y1="${cy}" x2="${nd.x.toFixed(1)}" y2="${nd.y.toFixed(1)}" stroke="${stroke}" stroke-width="${nd.live?.status === "working" ? 3 : 2}" ${dash ? `stroke-dasharray="${dash}"` : ""} stroke-opacity="0.85"/>`;
    }).join("");

    const nodesSvg = nodes.map((nd) => {
      const bw = 178;
      const bh = 72;
      const x = nd.x - bw / 2;
      const y = nd.y - bh / 2;
      const online = nd.liveness ? Boolean(nd.liveness.online) : null;
      const ready = Boolean(nd.liveness?.collab_ready);
      const border = nd.isLeader
        ? "#F59E0B"
        : nd.isSelf
          ? "#6366F1"
          : online === false ? "#F43F5E" : (ready ? "#10B981" : "#F59E0B");
      let statusTxt = nd.isSelf ? "ðŸŸ¢ LOCAL Â· ONLINE" : (nd.trusted ? "TRUSTED" : "PENDING");
      if (nd.live?.status) {
        statusTxt = `âš¡ ${nd.live.status.toUpperCase()}${nd.live.task ? " Â· " + nd.live.task.slice(0, 14) : ""}`;
      } else if (!nd.isSelf && nd.liveness) {
        if (!nd.liveness.online) statusTxt = "ðŸ”´ OFFLINE";
        else if (nd.liveness.collab_ready) statusTxt = `ðŸŸ¢ ONLINE Â· ${Math.round(nd.liveness.latency_ms || 0)}ms Â· READY`;
        else statusTxt = `ðŸŸ¡ ONLINE Â· CHECK TRUST`;
      }
      const crown = nd.isLeader ? "ðŸ‘‘ " : "";
      const scoreBadge = nd.score ? `âš¡ ${Math.round(nd.score)}` : "âš¡ --";
      return `
        <g class="nodemap-node" data-nm-id="${esc(nd.id)}">
          <rect class="nm-box" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${bh}" rx="12" fill="var(--bg-surface)" stroke="${border}" stroke-width="2"/>
          <text x="${(x + 12).toFixed(1)}" y="${(y + 22).toFixed(1)}" fill="var(--text-1)" font-size="12.5" font-weight="700">${esc((crown + nd.name).slice(0, 19))}</text>
          <text x="${(x + bw - 10).toFixed(1)}" y="${(y + 22).toFixed(1)}" text-anchor="end" fill="${nd.isLeader ? "#F59E0B" : "#06B6D4"}" font-size="11" font-weight="700">${esc(scoreBadge)}</text>
          <text x="${(x + 12).toFixed(1)}" y="${(y + 40).toFixed(1)}" fill="var(--text-3)" font-size="10.5">${esc(`${nd.gpu}${nd.ram ? " Â· " + nd.ram : ""}`.slice(0, 26))}</text>
          <text x="${(x + 12).toFixed(1)}" y="${(y + 56).toFixed(1)}" fill="${border}" font-size="10" font-weight="600">${esc(statusTxt.slice(0, 26))}</text>
        </g>
      `;
    }).join("");

    const emptyHint = peers.length === 0
      ? `<text x="${cx}" y="${H - 16}" text-anchor="middle" fill="var(--text-3)" font-size="12">Connect another device below to expand your live jelMesh swarm map</text>`
      : "";

    host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${edgesSvg}${nodesSvg}${emptyHint}</svg>`;
  }

  function showNodeMapInspector(nodeId) {
    const box = $("#mesh-nodemap-inspector");
    if (!box) return;
    const nd = (state._nodemapNodes || []).find((n) => n.id === nodeId);
    if (!nd) return;
    box.classList.remove("hidden");
    const packsHtml = nd.kpkgs?.length
      ? nd.kpkgs.map((k) => `<span class="mini-pill pill-accent">${esc(k)}</span>`).join(" ")
      : `<span class="muted-xs">No shared Knowledge Packs advertised</span>`;

    const sharedNote = (!nd.isSelf && nd.nickname && nd.sharedName && nd.nickname !== nd.sharedName)
      ? `<span class="muted-xs" style="margin-left:6px;">(Shared name: ${esc(nd.sharedName)})</span>`
      : "";

    const liveLine = (!nd.isSelf && nd.liveness)
      ? `<div class="muted-xs mt-4">Availability: <strong>${nd.liveness.online ? `ðŸŸ¢ Online (${Math.round(nd.liveness.latency_ms || 0)} ms)` : "ðŸ”´ Offline"}</strong> Â· ${esc(nd.liveness.collab_reason || "")}</div>`
      : "";

    box.innerHTML = `
      <div class="row-between">
        <div>
          <strong>${nd.isLeader ? "ðŸ‘‘ " : ""}${esc(nd.name)}</strong>${sharedNote}
          <span class="mini-pill ${nd.isSelf ? "pill-accent" : (nd.trusted ? "pill-ok" : "pill-warn")}" style="margin-left:6px;">${nd.isSelf ? "This Device" : (nd.trusted ? "Trusted Peer" : "Pending")}</span>
          <div class="muted-xs mt-4">Compute Score: <strong>${nd.score || "--"}</strong> Â· Hardware: ${esc(nd.gpu)} ${esc(nd.ram)} Â· Model: ${esc(nd.model || "Auto")}</div>
          ${liveLine}
        </div>
        ${nd.isSelf ? "" : `
          <div class="row-gap">
            <label class="cap-pill" style="cursor:pointer;" title="Allow this peer to participate in collaborative Mesh Team tasks">
              <input type="checkbox" class="nm-acl-del-chk" data-peer-id="${esc(nd.id)}" ${nd.allowDel ? "checked" : ""} />
              <span>Allow Mesh Team Tasks</span>
            </label>
          </div>
        `}
      </div>
      ${nd.isSelf ? "" : `
        <div class="row-gap mt-8">
          <input type="text" class="nm-nick-input" data-peer-id="${esc(nd.id)}" value="${esc(nd.nickname || "")}" placeholder="Optional local nickname (leave blank to show '${esc(nd.sharedName || nd.name)}')" style="max-width:340px;" />
          <button type="button" class="btn btn-secondary btn-xs btn-nm-save-nick" data-peer-id="${esc(nd.id)}">Save Nickname</button>
        </div>
      `}
      <div class="mt-8" style="display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
        <span class="muted-xs">Packs:</span> ${packsHtml}
      </div>
    `;
  }

  function renderLiveTaskBoard(election = null, tasks = null, skippedPeers = null, meta = null) {
    const board = $("#mesh-live-task-board");
    const list = $("#mesh-live-tasks-list");
    const leaderBadge = $("#mesh-live-leader-badge");
    const roleBanner = $("#mesh-live-role-banner");
    const titleEl = $("#mesh-live-board-title");
    const skipBox = $("#mesh-live-skipped-warn");
    if (!board || !list) return;

    const elec = election || state._liveCollabElection || {};
    const taskArr = tasks || state._liveCollabTasks || [];
    const skipped = skippedPeers || elec?.skipped_peers || [];
    const stage = String(meta?.stage || state._liveCollabStage || (taskArr.length ? "running" : "planning")).toLowerCase();
    const selfId = state.cluster.identity?.node_id || "";
    if (!elec?.leader_node_id && !taskArr.length && !meta?.job_id) return;

    board.classList.remove("hidden");

    const leaderId = meta?.leader_node_id || elec?.leader_node_id || "";
    const leaderName = meta?.leader_name || elec?.leader_name || "Leader";
    const iAmLeader = Boolean(selfId && leaderId && leaderId === selfId);
    const myRunningTask = taskArr.find((t) => t.assigned_node_id === selfId && String(t.status).toLowerCase() === "running");
    const myTasksCount = taskArr.filter((t) => t.assigned_node_id === selfId).length;

    if (roleBanner) {
      roleBanner.classList.toggle("is-leader", iAmLeader);
    }
    if (titleEl) {
      if (stage === "completed") {
        titleEl.textContent = `âœ… Collaborative Project Completed by Leader ${leaderName}`;
      } else if (myRunningTask) {
        titleEl.textContent = `âš¡ THIS DEVICE IS WORKING ON [${myRunningTask.task_id}]: ${myRunningTask.title}`;
      } else if (iAmLeader) {
        titleEl.textContent = `ðŸ‘‘ THIS DEVICE IS LEADING THIS PROJECT${meta?.message ? ` â€” ${meta.message}` : ""}`;
      } else {
        titleEl.textContent = `âš¡ LIVE MESH SYNC (Worker Node Â· ${myTasksCount} assigned here)${meta?.message ? ` â€” ${meta.message}` : ""}`;
      }
    }

    if (leaderBadge) {
      const tie = elec?.tie_broken_randomly ? " Â· 2.5% Tie-Break" : "";
      const sc = elec?.leader_score ? ` (âš¡ ${Math.round(elec.leader_score)}${tie})` : "";
      leaderBadge.textContent = `ðŸ‘‘ Leader: ${leaderName}${sc}`;
    }

    // Update 4-step Beehive Phase Stepper
    const stageRank = {
      probe: 0, elected: 0, planning: 0, planned: 1,
      assigned: 1, delegate: 1, running: 2, progress: 2,
      verifying: 3, verify: 3, completed: 4, done: 4,
    }[stage] ?? 1;
    const stepOrder = ["plan", "assign", "run", "compile"];
    stepOrder.forEach((key, idx) => {
      const el = $(`#beehive-stepper [data-bstep="${key}"]`);
      if (!el) return;
      el.classList.remove("active", "done");
      if (stageRank > idx || stageRank === 4) el.classList.add("done");
      else if (stageRank === idx) el.classList.add("active");
    });

    if (skipBox) {
      if (skipped.length) {
        skipBox.classList.remove("hidden");
        skipBox.innerHTML = `<strong>âš ï¸ ${skipped.length} peer(s) could not join this run:</strong> ` +
          skipped.map((s) => `${esc(s.node_name)} (<em>${esc(s.reason)}</em>)`).join(" Â· ");
      } else {
        skipBox.classList.add("hidden");
      }
    }

    if (!taskArr.length) {
      list.innerHTML = `<div class="muted-xs">ðŸ‘‘ Leader ${esc(leaderName)} is establishing the collaborative task list before assigning nodes...</div>`;
      return;
    }
    list.innerHTML = taskArr.map((t) => {
      const st = String(t.status || "pending").toLowerCase();
      const isMine = Boolean(selfId && t.assigned_node_id === selfId);
      let pill = `<span class="mini-pill pill-muted">â³ Queued</span>`;
      if (st === "planned") pill = `<span class="mini-pill pill-muted">ðŸ“‹ Planned</span>`;
      else if (st === "running") pill = `<span class="mini-pill pill-accent">âš¡ Working...</span>`;
      else if (t.verified) pill = `<span class="mini-pill pill-ok">âœ“ Verified${t.latency_ms ? ` Â· ${(t.latency_ms / 1000).toFixed(1)}s` : ""}</span>`;
      else if (st === "completed") pill = `<span class="mini-pill pill-ok">âœ… Done${t.latency_ms ? ` Â· ${(t.latency_ms / 1000).toFixed(1)}s` : ""}</span>`;
      else if (st === "failed") pill = `<span class="mini-pill pill-warn">âš ï¸ Failed</span>`;
      const nodeBadge = t.assigned_node_name
        ? `<span class="mini-pill ${isMine ? "pill-ok" : "pill-accent"}">${isMine ? "â˜… THIS DEVICE: " : ""}${esc(t.assigned_node_name)}</span>`
        : `<span class="mini-pill pill-muted">Pending Assignment</span>`;
      const errNote = t.error ? `<div class="muted-xs" style="color:#F59E0B;">${esc(t.error)}</div>` : "";
      const prevNote = t.output_preview
        ? `<div class="muted-xs mt-4" style="opacity:0.85;">${esc(t.output_preview)}${t.output_preview.length >= 175 ? "â€¦" : ""}</div>`
        : "";
      return `
        <div class="list-row" style="${isMine && st === "running" ? "border-color:#06B6D4; background:rgba(6,182,212,0.08);" : ""}">
          <div class="list-row-body">
            <div class="list-row-title">
              <span><strong>[${esc(t.task_id)}]</strong> ${esc(t.title)}</span>
              ${nodeBadge}
              ${pill}
            </div>
            ${errNote}
            ${prevNote}
          </div>
        </div>
      `;
    }).join("");
  }

  function renderLatestBeehiveResult(job) {
    const box = $("#mesh-latest-result");
    if (!box || !job || !job.final_output) return;
    const ver = job.verification || {};
    const arts = ver.artifacts || [];
    const artBtns = arts.map((a) => {
      const kind = a.kind === "kpkg" ? "kpkg" : "export";
      const dlHref = `/api/cluster/collab/jobs/${encodeURIComponent(job.job_id)}/artifact/${kind}/${encodeURIComponent(a.filename)}`;
      return `<a class="btn btn-primary btn-xs" href="${dlHref}" download="${esc(a.filename)}">â¬‡ ${esc(a.label || a.filename)}</a>`;
    }).join("");
    const deliveredTxt = (ver.delivered_to || []).length ? ` Â· Output Saved To: ${(ver.delivered_to || []).join(", ")}` : "";
    box.classList.remove("hidden");
    box.innerHTML = `
      <div class="row-between" style="flex-wrap:wrap; gap:8px;">
        <div>
          <span class="mini-pill pill-ok">âœ¨ Compiled Mesh Output</span>
          <strong style="margin-left:6px;">${esc((job.prompt || "Project").slice(0, 88))}</strong>
          <div class="muted-xs mt-4">ðŸ‘‘ Leader: ${esc(job.leader_name || "")} Â· ${ver.verified_tasks ?? 0}/${ver.total_tasks ?? (job.tasks || []).length} tasks verified${esc(deliveredTxt)}</div>
        </div>
        <div class="row-gap-wrap">
          ${artBtns}
          <button type="button" class="btn btn-secondary btn-xs btn-view-collab-job" data-job-id="${esc(job.job_id)}">Open Full Popup</button>
          <button type="button" class="btn btn-secondary btn-xs btn-followup-collab-job" data-job-id="${esc(job.job_id)}">ðŸ’¬ Follow-Up</button>
        </div>
      </div>
      <div class="msg-body scroll-y-max mt-10" style="max-height:280px; border-top:1px solid var(--border); padding-top:10px;">${renderMarkdown(job.final_output)}</div>
    `;
  }

  function renderCollabJobs() {
    const rawJobs = state.cluster.collabJobs || [];
    const cntStr = String(rawJobs.length);
    if ($("#collab-history-count")) $("#collab-history-count").textContent = cntStr;
    if ($("#collab-history-card-count")) $("#collab-history-card-count").textContent = cntStr;
    const host = $("#mesh-collab-jobs-list");
    if (!host) return;
    const q = ($("#mesh-jobs-search")?.value || "").trim().toLowerCase();
    const jobs = q
      ? rawJobs.filter((j) =>
          (j.prompt || "").toLowerCase().includes(q) ||
          (j.leader_name || "").toLowerCase().includes(q) ||
          (j.tasks || []).some((t) => (t.assigned_node_name || "").toLowerCase().includes(q) || (t.title || "").toLowerCase().includes(q))
        )
      : rawJobs;
    const selfId = state.cluster.identity?.node_id || "";
    if (!jobs.length) {
      host.innerHTML = rawJobs.length
        ? `<div class="empty-state">No projects match "${esc(q)}".</div>`
        : `<div class="empty-state">No completed collaborative projects yet. Launch a prompt above or click <strong>Sync from Peers</strong>!</div>`;
      return;
    }
    host.innerHTML = jobs.map((j) => {
      const elec = j.election || {};
      const ver = j.verification || {};
      const tieBadge = elec.tie_broken_randomly ? `<span class="mini-pill pill-warn">2.5% Tie</span>` : "";
      const ledByMe = j.leader_node_id && j.leader_node_id === selfId;
      const leaderLabel = ledByMe ? `ðŸ‘‘ Led by You` : `ðŸ‘‘ Leader: ${j.leader_name || "Peer"}`;
      const taskCounts = {};
      for (const t of (j.tasks || [])) {
        const nm = t.assigned_node_name || "Node";
        taskCounts[nm] = (taskCounts[nm] || 0) + 1;
      }
      const nodeChips = Object.entries(taskCounts)
        .map(([nm, cnt]) => `<span class="collab-task-chip">âš¡ ${esc(nm)}: ${cnt}</span>`)
        .join("");
      const whenTxt = j.updated_at ? new Date(j.updated_at).toLocaleString() : "";
      const arts = ver.artifacts || [];
      const artBadge = arts.length ? `<span class="mini-pill pill-ok">ðŸ“¦ ${arts.length} File${arts.length > 1 ? "s" : ""}</span>` : "";
      const delivBadge = (ver.delivered_to || []).length
        ? `<span class="mini-pill pill-muted">ðŸ’¾ ${esc((ver.delivered_to || []).join(", "))}</span>`
        : "";
      const totalTasks = ver.total_tasks ?? (j.tasks || []).length;
      const verTasks = ver.verified_tasks ?? 0;
      return `
        <div class="collab-project-card" data-job-id="${esc(j.job_id)}" role="button" tabindex="0">
          <div class="row-between" style="gap:6px;">
            <span class="mini-pill ${ledByMe ? "pill-accent" : "pill-ok"}">${esc(leaderLabel)}</span>
            <span class="muted-xs">${esc(whenTxt)}</span>
          </div>
          <div class="collab-project-title">${esc(j.prompt || "Collaborative Project")}</div>
          <div style="display:flex; flex-wrap:wrap; gap:4px; align-items:center;">
            <span class="mini-pill pill-ok">âœ“ ${verTasks}/${totalTasks} Verified</span>
            ${artBadge}
            ${delivBadge}
            ${tieBadge}
          </div>
          ${nodeChips ? `<div>${nodeChips}</div>` : ""}
          <div class="collab-project-actions">
            <div class="row-gap" style="gap:5px;">
              <button type="button" class="btn btn-primary btn-xs btn-view-collab-job" data-job-id="${esc(j.job_id)}">Open</button>
              <button type="button" class="btn btn-secondary btn-xs btn-rerun-collab-job" data-job-id="${esc(j.job_id)}" title="Re-run this exact prompt across jelMesh">ðŸ”„ Re-run</button>
              <button type="button" class="btn btn-ghost btn-xs btn-copy-collab-prompt" data-job-id="${esc(j.job_id)}" title="Copy original prompt">ðŸ“‹ Prompt</button>
            </div>
            <button type="button" class="btn btn-ghost btn-xs btn-delete-collab-job" data-job-id="${esc(j.job_id)}" title="Delete from local history" style="color:#F43F5E;">ðŸ—‘</button>
          </div>
        </div>
      `;
    }).join("");
  }

  function setMeshCancelButtonsVisible(running) {
    $("#btn-mesh-collab-cancel")?.classList.toggle("hidden", !running);
    $("#btn-mesh-live-cancel")?.classList.toggle("hidden", !running);
  }

  async function pollCollabLive() {
    try {
      const live = await api("/api/cluster/collab/live");
      state.cluster.liveStates = { ...(state.cluster.liveStates || {}), ...live };
      if (live.peer_liveness && Object.keys(live.peer_liveness).length) {
        state.cluster.liveness = { ...(state.cluster.liveness || {}), ...live.peer_liveness };
      }
      const activeJob = live.live_job || null;
      const badge = $("#nav-badge-collab");
      if (activeJob && activeJob.stage !== "completed" && activeJob.stage !== "cancelled") {
        state._activeMeshJobId = activeJob.job_id || state._activeMeshJobId || "";
        state._liveCollabElection = activeJob.election || state._liveCollabElection;
        state._liveCollabTasks = activeJob.tasks || [];
        state._liveCollabStage = activeJob.stage || "running";
        setMeshCancelButtonsVisible(true);
        const wrap = $("#mesh-collab-progress-wrap");
        const bar = $("#mesh-collab-progress-bar");
        const txt = $("#mesh-collab-progress-text");
        if (wrap) wrap.classList.remove("hidden");
        if (bar && activeJob.pct) bar.style.width = `${activeJob.pct}%`;
        if (txt && activeJob.message) txt.textContent = activeJob.message;
        renderLiveTaskBoard(activeJob.election, activeJob.tasks, activeJob.election?.skipped_peers, activeJob);
        renderNodeMapSVG();
        if (badge) {
          badge.textContent = "âš¡ Live";
          badge.classList.remove("hidden");
        }
      } else {
        if (!state._meshCollabRunning) {
          setMeshCancelButtonsVisible(false);
        }
        if (live.last_completed_job_id && live.last_completed_job_id !== state._lastSeenCompletedCollabId) {
          state._lastSeenCompletedCollabId = live.last_completed_job_id;
          await probeAndSyncCluster(false);
          const doneJob = (state.cluster.collabJobs || []).find((x) => x.job_id === live.last_completed_job_id);
          if (doneJob) {
            renderLiveTaskBoard(doneJob.election, doneJob.tasks, null, { ...doneJob, stage: "completed", pct: 100 });
            if (doneJob.final_output) renderLatestBeehiveResult(doneJob);
          }
        }
        updateShareBadges();
      }
    } catch (_) {}
  }

  async function probeAndSyncCluster(showToast = false) {
    try {
      const res = await api("/api/cluster/nodemap?probe=1");
      state.cluster.peers = res.peers || state.cluster.peers || [];
      state.cluster.liveness = res.liveness || {};
      state.cluster.liveStates = res.live_states || {};
      state.cluster.collabJobs = res.jobs || state.cluster.collabJobs || [];
      if (res.network) state.cluster.network = res.network;
      if (res.self_node) state.cluster.computeProfile = res.self_node;
      if (res.live_states?.live_job) {
        const lj = res.live_states.live_job;
        renderLiveTaskBoard(lj.election, lj.tasks, lj.election?.skipped_peers, lj);
      }
      renderClusterUI();
      if (showToast) {
        const onlineN = Object.values(state.cluster.liveness || {}).filter((x) => x.online).length;
        const syncedN = res.synced_jobs || 0;
        toast(`Probed peers (${onlineN} online)${syncedN ? ` Â· Synced ${syncedN} project(s)` : ""}`, "ok");
      }
    } catch (_) {
      await loadCluster();
    }
  }

  async function loadCluster() {
    try {
      const res = await api("/api/cluster/status");
      state.cluster = {
        identity: res.identity,
        manifest: res.manifest,
        network: res.network || {},
        computeProfile: res.compute_profile || {},
        liveStates: res.live_states || {},
        liveness: res.live_states?.peer_liveness || state.cluster.liveness || {},
        collabJobs: res.collab_jobs || [],
        peers: res.peers || [],
        connectors: res.connectors || [],
        queue: res.queue || [],
      };
      renderClusterUI();
    } catch (_) {}
  }

  function switchCollabModalTab(tabName) {
    $$(".collab-tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.ctab === tabName));
    $("#collab-pane-output")?.classList.toggle("hidden", tabName !== "output");
    $("#collab-pane-tasks")?.classList.toggle("hidden", tabName !== "tasks");
  }

  async function openCollabJobModal(jobId) {
    try {
      toast("Loading collaborative project...");
      const job = await api(`/api/cluster/collab/jobs/${encodeURIComponent(jobId)}`);
      state._activeCollabJob = job;
      state._activeCollabOutput = job.final_output || "";
      const elec = job.election || {};
      const ver = job.verification || {};
      const tasks = job.tasks || [];
      const whenTxt = job.updated_at ? new Date(job.updated_at).toLocaleString() : "";
      const delivTo = (ver.delivered_to || []).length ? ` Â· Delivered To: ${(ver.delivered_to || []).join(", ")}` : "";

      if ($("#collab-modal-title")) $("#collab-modal-title").textContent = (job.prompt || "Collaborative Project").slice(0, 96);
      if ($("#collab-modal-meta")) {
        $("#collab-modal-meta").textContent = `ðŸ‘‘ Leader: ${job.leader_name || "Leader"} (Score ${elec.leader_score ?? "--"}) Â· ${ver.verified_tasks ?? 0}/${ver.total_tasks ?? tasks.length} tasks verified${delivTo}${whenTxt ? ` Â· ${whenTxt}` : ""}`;
      }
      if ($("#collab-modal-prompt-box")) {
        $("#collab-modal-prompt-box").textContent = job.prompt || "";
      }
      if ($("#btn-collab-tab-tasks")) {
        $("#btn-collab-tab-tasks").textContent = `âš¡ Node Tasks & Raw Outputs (${tasks.length})`;
      }

      const taskCountByNode = {};
      for (const t of tasks) {
        const nid = t.assigned_node_id || t.assigned_node_name || "";
        taskCountByNode[nid] = (taskCountByNode[nid] || 0) + 1;
      }
      const elecHost = $("#collab-modal-election");
      if (elecHost) {
        const cands = (elec.candidates || []).map((c) => {
          const cnt = taskCountByNode[c.node_id] ?? taskCountByNode[c.node_name] ?? 0;
          const isL = c.node_id === elec.leader_node_id;
          return `<span class="collab-task-chip" style="${isL ? "border-color:#F59E0B;" : ""}">${isL ? "ðŸ‘‘ " : "âš¡ "}${esc(c.node_name)} Â· âš¡ ${Math.round(c.compute_score || 0)} Â· <strong>${cnt} task${cnt === 1 ? "" : "s"}</strong></span>`;
        }).join("");
        elecHost.innerHTML = `
          <div class="muted-xs"><strong>Mesh Workload &amp; Leader Election</strong> ${elec.tie_broken_randomly ? `(Random tie-break within ${elec.tie_margin_pct || 2.5}%)` : "(Highest compute score)"}:</div>
          <div class="mt-4">${cands || `<span class="muted-xs">Solo node execution</span>`}</div>
        `;
      }

      const artHost = $("#collab-modal-artifacts");
      if (artHost) {
        const arts = ver.artifacts || [];
        if (arts.length) {
          artHost.classList.remove("hidden");
          artHost.innerHTML = `
            <div class="card" style="padding:10px 12px; background:rgba(16,185,129,0.08); border-color:rgba(16,185,129,0.35);">
              <div class="muted-xs" style="color:#10B981;"><strong>ðŸ“¦ Generated Deliverables (${arts.length})</strong> â€” built &amp; verified by Leader ${esc(job.leader_name || "")}:</div>
              <div class="row-gap-wrap mt-6">
                ${arts.map((a) => {
                  const kind = a.kind === "kpkg" ? "kpkg" : "export";
                  const dlHref = `/api/cluster/collab/jobs/${encodeURIComponent(job.job_id)}/artifact/${kind}/${encodeURIComponent(a.filename)}`;
                  return `<a class="btn btn-primary btn-xs" href="${dlHref}" download="${esc(a.filename)}">â¬‡ ${esc(a.label || a.filename)} (${esc(a.size_kb ?? "--")} KB)</a>`;
                }).join("")}
              </div>
            </div>
          `;
        } else {
          artHost.classList.add("hidden");
          artHost.innerHTML = "";
        }
      }

      const tasksHost = $("#collab-modal-tasks");
      if (tasksHost) {
        tasksHost.innerHTML = tasks.map((t) => {
          const latTxt = t.latency_ms ? ` Â· ${(t.latency_ms / 1000).toFixed(1)}s` : "";
          const sbPill = t.sandbox_stdout
            ? `<span class="mini-pill pill-ok">ðŸ§ª Sandbox PASS</span>`
            : (t.sandbox_error ? `<span class="mini-pill pill-warn">ðŸ§ª Sandbox Note</span>` : "");
          const sbBox = t.sandbox_stdout
            ? `<div class="mt-8"><div class="muted-xs" style="color:#10B981;"><strong>Verified Offline Sandbox Output:</strong></div><pre class="code-out mt-4">${esc(t.sandbox_stdout)}</pre></div>`
            : (t.sandbox_error ? `<div class="muted-xs mt-6" style="color:#F59E0B;">Sandbox note: ${esc(t.sandbox_error)}</div>` : "");
          const instNote = t.instructions
            ? `<div class="muted-xs mt-6" style="padding:6px 8px; border-radius:6px; background:var(--bg-surface);"><strong>Assigned Brief:</strong> ${esc(t.instructions)}</div>`
            : "";
          const workerBody = t.output
            ? `<div class="msg-body mt-8" style="font-size:0.88rem; border-top:1px solid var(--border); padding-top:8px;">${renderMarkdown(t.output)}${sbBox}</div>`
            : `<div class="muted-xs mt-6">No raw worker output recorded for this subtask.</div>`;
          return `
            <details class="list-row" open style="display:block; padding:10px 12px;">
              <summary style="cursor:pointer; list-style:none; display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap;">
                <span><strong>[${esc(t.task_id)}]</strong> ${esc(t.title)}</span>
                <span class="row-gap" style="gap:6px;">
                  <span class="mini-pill pill-accent">âš¡ ${esc(t.assigned_node_name || "")}</span>
                  ${sbPill}
                  <span class="mini-pill ${t.verified ? "pill-ok" : "pill-warn"}">${t.verified ? "Verified âœ“" : esc(t.status || "Done")}${latTxt}</span>
                </span>
              </summary>
              ${instNote}
              ${workerBody}
            </details>
          `;
        }).join("");
      }

      if ($("#collab-modal-output")) {
        $("#collab-modal-output").innerHTML = renderMarkdown(job.final_output || "(No output stored yet)");
      }
      switchCollabModalTab("output");
      openModal("modal-collab-job");
      await loadCluster();
    } catch (err) {
      toast(err.message, "err");
    }
  }

  function setBeehiveFollowUp(job) {
    if (!job) {
      state._beehiveParentJobId = "";
      $("#beehive-followup-pill")?.classList.add("hidden");
      return;
    }
    state._beehiveParentJobId = job.job_id;
    const pill = $("#beehive-followup-pill");
    const txt = $("#beehive-followup-text");
    if (pill) pill.classList.remove("hidden");
    if (txt) txt.textContent = `ðŸ’¬ Following up on: "${(job.prompt || "Previous Project").slice(0, 80)}"`;
    closeModal("modal-collab-job");
    switchTab("collaborate");
    $("#mesh-collab-prompt")?.focus();
  }

  async function runBeehiveProject(promptOverride = null, parentJobIdOverride = null) {
    const promptInput = $("#mesh-collab-prompt");
    const prompt = (promptOverride !== null ? String(promptOverride) : (promptInput?.value || "")).trim();
    if (!prompt) return toast("Enter a prompt for your connected jelMesh devices first!", "err");
    if (promptInput && promptOverride !== null) promptInput.value = prompt;
    const parentJobId = parentJobIdOverride !== null ? parentJobIdOverride : (state._beehiveParentJobId || "");
    const targetOutputNodeId = $("#mesh-output-device-select")?.value || "self";
    const selectedModel = $("#mesh-model-select")?.value || "";
    $("#mesh-paused-banner")?.classList.add("hidden");

    const wrap = $("#mesh-collab-progress-wrap");
    const bar = $("#mesh-collab-progress-bar");
    const txt = $("#mesh-collab-progress-text");
    const btn = $("#btn-mesh-collab-run");
    wrap?.classList.remove("hidden");
    if (bar) bar.style.width = "6%";
    if (txt) txt.textContent = "Checking live node availability & hardware compute scores...";
    if (btn) btn.disabled = true;
    state._meshCollabRunning = true;
    state._activeMeshJobId = "";
    state._meshCollabAbort = new AbortController();
    setMeshCancelButtonsVisible(true);
    state._liveCollabTasks = [];
    state._liveCollabStage = "planning";

    try {
      const resp = await fetch("/api/cluster/collab/run/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state._meshCollabAbort.signal,
        body: JSON.stringify({
          prompt,
          parent_job_id: parentJobId || undefined,
          target_output_node_id: targetOutputNodeId,
          selected_model: selectedModel || undefined,
        }),
      });
      if (!resp.ok || !resp.body) throw new Error(`Mesh collaboration failed (${resp.status})`);
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      let curEv = "message";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const rawLine of lines) {
          const ln = rawLine.trimEnd();
          if (ln.startsWith("event:")) curEv = ln.slice(6).trim();
          else if (ln.startsWith("data:")) {
            let data;
            try { data = JSON.parse(ln.slice(5).trim()); } catch (_) { continue; }
            if (curEv === "progress") {
              if (data.job_id) state._activeMeshJobId = data.job_id;
              if (data.liveness) {
                state.cluster.liveness = { ...(state.cluster.liveness || {}), ...data.liveness };
                renderBeehiveHardwareStrip();
              }
              if (bar) bar.style.width = `${data.pct || 0}%`;
              if (txt) txt.textContent = data.message || "Working...";
              if (data.election) state._liveCollabElection = data.election;
              if (data.tasks) state._liveCollabTasks = data.tasks;
              if (data.stage) state._liveCollabStage = data.stage;
              if (data.election || data.tasks || data.stage || data.liveness) {
                renderLiveTaskBoard(
                  data.election || state._liveCollabElection,
                  data.tasks || state._liveCollabTasks,
                  data.skipped_peers,
                  data
                );
                renderNodeMapSVG();
              }
            } else if (curEv === "node_drop") {
              if (data.job_id) state._activeMeshJobId = data.job_id;
              if (txt) txt.textContent = data.message || "Node disconnected mid-project â€” waiting for your choice...";
              openNodeDropModal(data.job_id || state._activeMeshJobId, data.node_drop || data);
            } else if (curEv === "paused") {
              state._pausedMeshJobId = data.job_id || state._activeMeshJobId;
              state._pausedMeshPlan = data.verification?.fallback_plan || null;
              if (txt) txt.textContent = data.verification?.paused_reason || "Project paused waiting on disconnected node(s).";
              const banner = $("#mesh-paused-banner");
              const ptxt = $("#mesh-paused-text");
              if (ptxt) ptxt.textContent = data.verification?.paused_reason || "Paused until disconnected node(s) come back online.";
              banner?.classList.remove("hidden");
              toast("Mesh project paused â€” you can resume when node(s) reconnect or continue with a lower model.", "ok");
              await probeAndSyncCluster(false);
            } else if (curEv === "done") {
              if (bar) bar.style.width = "100%";
              const deliv = (data.verification?.delivered_to || []).join(", ");
              if (txt) txt.textContent = `âœ“ Compiled & verified by Leader ${data.leader_name || "Leader"}${deliv ? ` Â· Saved to ${deliv}` : ""}!`;
              state._liveCollabElection = data.election || state._liveCollabElection;
              state._liveCollabTasks = data.tasks || state._liveCollabTasks;
              state._liveCollabStage = "completed";
              state._lastSeenCompletedCollabId = data.job_id || state._lastSeenCompletedCollabId;
              renderLiveTaskBoard(state._liveCollabElection, state._liveCollabTasks, null, { ...data, stage: "completed" });
              renderLatestBeehiveResult(data);
              setBeehiveFollowUp(null);
              toast(`Mesh project compiled & delivered${deliv ? ` to ${deliv}` : ""}!`, "ok");
              if ((data.verification?.artifacts || []).some((a) => a.kind === "kpkg")) {
                loadKpkgs();
              }
              await probeAndSyncCluster(false);
            } else if (curEv === "cancelled") {
              if (bar) bar.style.width = "0%";
              if (txt) txt.textContent = "Cancelled by user.";
              state._liveCollabStage = "cancelled";
              toast("Mesh project cancelled.", "ok");
              await probeAndSyncCluster(false);
            } else if (curEv === "error") {
              throw new Error(data.error || "Mesh job failed");
            }
          }
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        if (bar) bar.style.width = "0%";
        if (txt) txt.textContent = "Cancelled by user.";
      } else {
        if (txt) txt.textContent = `Error: ${err.message}`;
        toast(err.message, "err");
      }
    } finally {
      state._meshCollabRunning = false;
      state._meshCollabAbort = null;
      setMeshCancelButtonsVisible(false);
      if (btn) btn.disabled = false;
    }
  }

  async function confirmCancelMeshProject() {
    closeModal("modal-confirm-cancel-collab");
    const jid = state._activeMeshJobId || state.cluster.liveStates?.active_job_id || state.cluster.liveStates?.live_job?.job_id || "";
    try {
      await api("/api/cluster/collab/cancel", { method: "POST", body: { job_id: jid } });
    } catch (_) {}
    if (state._meshCollabAbort) {
      try { state._meshCollabAbort.abort(); } catch (_) {}
    }
    state._meshCollabRunning = false;
    state._activeMeshJobId = "";
    state._liveCollabStage = "cancelled";
    setMeshCancelButtonsVisible(false);
    const bar = $("#mesh-collab-progress-bar");
    const txt = $("#mesh-collab-progress-text");
    if (bar) bar.style.width = "0%";
    if (txt) txt.textContent = "Mesh project cancelled by user.";
    $("#mesh-live-task-board")?.classList.add("hidden");
    const btn = $("#btn-mesh-collab-run");
    if (btn) btn.disabled = false;
    toast("Collaborative mesh project cancelled.", "ok");
    await probeAndSyncCluster(false);
  }

  async function loadMeshModelRecommendation() {
    const sel = $("#mesh-model-select");
    const pill = $("#mesh-pooled-hw-pill");
    if (!sel && !pill) return;
    try {
      const rec = await api("/api/cluster/collab/recommend-model");
      const hw = rec.hardware || {};
      if (pill) {
        pill.textContent = `Pooled: ${hw.online_node_count || 1} node${hw.online_node_count === 1 ? "" : "s"} Â· ${hw.total_pooled_ram_gb || 0} GB RAM${hw.rpc_pooling_available ? " Â· RPC" : ""}`;
      }
      if (sel) {
        const prev = sel.value;
        const best = rec.best_model || {};
        const opts = (rec.options || []).map((o) => {
          const tag = o.is_best_fit ? " â˜… Best Fit" : " (Lower / Faster Tier)";
          const rpcNote = o.needs_rpc_pool ? " [RPC Pool]" : "";
          const instNote = o.installed ? " âœ“" : "";
          return `<option value="${esc(o.filename)}">${esc(o.label)}${tag}${rpcNote}${instNote}</option>`;
        });
        sel.innerHTML = `<option value="">Auto â˜… ${esc(best.label || "Best Fit for Online Mesh")}</option>` + opts.join("");
        if (prev && [...sel.options].some((op) => op.value === prev)) sel.value = prev;
      }
    } catch (_) {}
  }

  function openNodeDropModal(jobId, plan) {
    state._nodeDropJobId = jobId || state._activeMeshJobId || "";
    const sum = $("#node-drop-summary");
    const sel = $("#node-drop-model-select");
    if (sum) sum.textContent = plan?.message || "One or more nodes disconnected mid-project. Pick a safe lower-tier model to continue smoothly or pause until reconnect.";
    if (sel) {
      const opts = plan?.recommended_options || [];
      const defFn = plan?.default_fallback_model?.filename || "";
      sel.innerHTML = opts.map((o) => {
        const star = o.filename === defFn ? " â˜… Recommended" : "";
        return `<option value="${esc(o.filename)}" ${o.filename === defFn ? "selected" : ""}>${esc(o.label)}${star}${o.installed ? " âœ“" : ""}</option>`;
      }).join("") || `<option value="Qwen3-4B-Q4_K_M.gguf">Qwen 3 4B (Safe Lower Tier)</option>`;
    }
    openModal("modal-node-drop");
  }

  async function resolveNodeDropDecision(action) {
    const jid = state._nodeDropJobId || state._activeMeshJobId || "";
    const model = $("#node-drop-model-select")?.value || "";
    closeModal("modal-node-drop");
    try {
      await api("/api/cluster/collab/node-drop/resolve", {
        method: "POST",
        body: { job_id: jid, action, fallback_model: model },
      });
      toast(action === "pause" ? "Pausing mesh project until node(s) reconnect..." : `Continuing mesh project with ${model || "recommended lower model"}...`, "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  }

  async function loadWanInvites() {
    const list = $("#wan-invites-list");
    if (!list) return;
    try {
      const res = await api("/api/cluster/invites");
      const active = (res.invites || []).filter((x) => !x.revoked);
      if (!active.length) {
        list.innerHTML = `<div class="muted-xs">No active Beyond-LAN authorization keys yet.</div>`;
        return;
      }
      list.innerHTML = active.slice(0, 6).map((inv) => `
        <div class="list-row">
          <div class="list-row-body">
            <div class="list-row-title">${esc(inv.label || inv.endpoint)} <span class="mini-pill pill-accent">${esc(inv.auth_hint || "")}</span></div>
            <div class="muted-xs">Expires: ${esc((inv.expires_at || "").slice(0, 16).replace("T", " "))} UTC Â· Redeemed: ${(inv.redeemed_by || []).length}</div>
          </div>
          <button type="button" class="btn btn-ghost btn-xs btn-revoke-wan-invite" data-invite-id="${esc(inv.invite_id)}" style="color:#F43F5E;">Revoke</button>
        </div>
      `).join("");
    } catch (_) {}
  }

  /* ==================== DOCUMENT, CHART & DIAGRAM STUDIO ==================== */
  state.studioFormat = "pptx";

  function openDocStudioModal(prefillFmt = null, prefillTopic = "", prefillInstructions = "") {
    if (prefillFmt) {
      state.studioFormat = prefillFmt;
      $$(".studio-fmt-btn").forEach((b) => b.classList.toggle("active", b.dataset.studioFmt === prefillFmt));
    }
    if (prefillTopic && $("#studio-topic")) $("#studio-topic").value = prefillTopic;
    if (prefillInstructions && $("#studio-instructions")) $("#studio-instructions").value = prefillInstructions;
    $("#studio-result-box")?.classList.add("hidden");
    openModal("modal-doc-studio");
    loadStudioExports();
    $("#studio-topic")?.focus();
  }

  async function loadStudioExports() {
    const host = $("#studio-exports-list");
    if (!host) return;
    try {
      let items = [];
      try {
        const hRes = await api("/api/studio/history");
        items = hRes.history || [];
      } catch (_) {
        const res = await api("/api/exports");
        items = res.exports || [];
      }
      state.studioHistory = items;
      if (!items.length) {
        host.innerHTML = `<div class="empty-state">No generated files yet â€” pick a format above and click <strong>Generate File</strong>!</div>`;
        return;
      }
      host.innerHTML = items.map((f, idx) => {
        const meta = f.meta || {};
        const stats = [];
        if (meta.slides) stats.push(`${meta.slides} slides`);
        if (meta.pages) stats.push(`${meta.pages}p`);
        if (meta.sections) stats.push(`${meta.sections} sections`);
        if (meta.sheets) stats.push(`${meta.sheets} sheets`);
        if (meta.tables) stats.push(`${meta.tables} tbl`);
        if (meta.charts) stats.push(`${meta.charts} chart${meta.charts === 1 ? "" : "s"}`);
        if (meta.diagrams) stats.push(`${meta.diagrams} diag`);
        const tsStr = f.created_at || f.modified_at ? new Date(f.created_at || f.modified_at).toLocaleString() : "";
        const subParts = [stats.join(" Â· "), tsStr].filter(Boolean).join(" Â· ");
        const promptPreview = (f.instructions || "").trim();
        return `
        <div class="list-row">
          <div class="list-row-body">
            <div class="list-row-title">
              <span>${esc(f.title || f.filename)}</span>
              <span class="mini-pill pill-accent">.${esc(f.format)}</span>
              <span class="muted-xs">${esc(f.size_kb)} KB</span>
            </div>
            <div class="muted-xs">${esc(f.filename)}${subParts ? ` Â· ${esc(subParts)}` : ""}</div>
            ${promptPreview ? `<div class="muted-xs" style="opacity:0.85;margin-top:2px;">Prompt: ${esc(promptPreview.length > 130 ? promptPreview.slice(0, 128) + "â€¦" : promptPreview)}</div>` : ""}
          </div>
          <div class="list-row-actions">
            <button type="button" class="btn btn-primary btn-xs btn-view-export" data-filename="${esc(f.filename)}" title="Preview inside jelSI">View</button>
            <button type="button" class="btn btn-ghost btn-xs btn-open-native-export" data-filename="${esc(f.filename)}" title="Open in default desktop app">Open App</button>
            <button type="button" class="btn btn-ghost btn-xs btn-load-studio-history" data-hist-idx="${idx}" title="Reload topic & instructions into form">Load</button>
            ${f.conv_id ? `<button type="button" class="btn btn-ghost btn-xs btn-open-studio-chat" data-conv-id="${esc(f.conv_id)}" title="Open in Chat history">Chat</button>` : ""}
            <a class="btn btn-secondary btn-xs" href="${esc(f.download_url)}" download="${esc(f.filename)}">Download</a>
            <button type="button" class="btn btn-ghost btn-xs btn-del-export" data-filename="${esc(f.filename)}">Delete</button>
          </div>
        </div>
      `;
      }).join("");
    } catch (err) {
      host.innerHTML = `<div class="empty-state">Could not load document history (${esc(err?.message || "connection interrupted")}). Click <strong>Refresh</strong> to retry.</div>`;
    }
  }

  async function openDocumentViewer(filename) {
    const fname = String(filename || "").trim();
    if (!fname) return;
    const titleEl = $("#doc-viewer-title");
    const metaEl = $("#doc-viewer-meta");
    const bodyEl = $("#doc-viewer-body");
    const dlEl = $("#btn-doc-viewer-download");
    const nativeBtn = $("#btn-doc-viewer-open-native");
    state._activeViewerFilename = fname;
    if (titleEl) titleEl.textContent = fname;
    if (metaEl) metaEl.textContent = "Loading previewâ€¦";
    if (dlEl) { dlEl.href = `/api/exports/${encodeURIComponent(fname)}`; dlEl.setAttribute("download", fname); }
    if (nativeBtn) nativeBtn.dataset.filename = fname;
    if (bodyEl) bodyEl.innerHTML = `<div class="empty-state">Rendering document previewâ€¦</div>`;
    openModal("modal-doc-viewer");

    let data = null;
    let lastErr = null;
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        data = await api(`/api/exports/${encodeURIComponent(fname)}/preview`);
        break;
      } catch (err) {
        lastErr = err;
        await new Promise((r) => setTimeout(r, 450));
      }
    }
    if (!data) {
      if (metaEl) metaEl.textContent = "Preview unavailable";
      if (bodyEl) bodyEl.innerHTML = `<div class="empty-state">Could not load inline preview (${esc(lastErr?.message || "Failed to fetch")}). Try <strong>Open in System App</strong> or <strong>Download</strong> above.</div>`;
      return;
    }
    if (metaEl) metaEl.textContent = `${String(data.ext || "").toUpperCase()} Â· ${data.size_kb || 0} KB Â· Saved in data/exports/`;
    if (!bodyEl) return;
    if (data.mode === "pdf" || data.mode === "iframe") {
      bodyEl.innerHTML = `<iframe src="${esc(data.inline_url)}" style="width:100%;height:70vh;border:none;border-radius:8px;background:#fff;"></iframe>`;
    } else if (data.mode === "image") {
      bodyEl.innerHTML = `<div style="text-align:center;"><img src="${esc(data.inline_url)}" alt="${esc(fname)}" style="max-width:100%;max-height:68vh;border-radius:8px;" /></div>`;
    } else if (data.mode === "svg") {
      bodyEl.innerHTML = `<div class="studio-svg-preview" style="max-height:68vh;overflow:auto;">${data.svg || ""}</div>`;
    } else {
      bodyEl.innerHTML = `<div class="doc-viewer-rich">${data.html || "<p>No preview content.</p>"}</div>`;
    }
  }

  async function openExportNatively(filename) {
    const fname = String(filename || "").trim();
    if (!fname) return;
    try {
      await api(`/api/exports/${encodeURIComponent(fname)}/open-native`, { method: "POST", body: {} });
      toast(`Opened "${fname}" in your default desktop app`, "ok");
    } catch (err) {
      toast(err.message || "Could not open file in system app", "err");
    }
  }

  async function runDocStudioGenerate() {
    const topic = ($("#studio-topic")?.value || "").trim();
    if (!topic) return toast("Enter a title or topic first!", "err");
    const instructions = ($("#studio-instructions")?.value || "").trim();
    const theme = $("#studio-theme")?.value || "dark";
    const includeCharts = Boolean($("#studio-include-charts")?.checked);
    const includeDiagrams = Boolean($("#studio-include-diagrams")?.checked);
    const btn = $("#btn-studio-generate");
    const cancelBtn = $("#btn-studio-cancel");
    const progBox = $("#studio-progress-box");
    const progLbl = $("#studio-progress-label");
    const progPct = $("#studio-progress-pct");
    const progFill = $("#studio-progress-fill");
    const box = $("#studio-result-box");
    const jobId = `studio-${Date.now()}`;
    state._activeStudioJobId = jobId;

    if (btn) { btn.disabled = true; btn.textContent = "Generatingâ€¦"; }
    if (cancelBtn) { cancelBtn.classList.remove("hidden"); cancelBtn.disabled = false; }
    if (progBox) progBox.classList.remove("hidden");
    if (progLbl) progLbl.textContent = `Starting ${state.studioFormat.toUpperCase()} generationâ€¦`;
    if (progPct) progPct.textContent = "4%";
    if (progFill) progFill.style.width = "4%";

    try {
      const resp = await fetch("/api/studio/generate/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: jobId,
          format: state.studioFormat,
          topic,
          instructions,
          theme,
          include_charts: includeCharts,
          include_diagrams: includeDiagrams,
          conv_id: state.activeConvId || null,
        }),
      });
      if (!resp.ok) {
        const errData = await resp.json().catch(() => ({}));
        throw new Error(errData.error || `HTTP ${resp.status}`);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      let res = null;
      let evName = "message";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() || "";
        for (const chunk of parts) {
          evName = "message";
          let dataStr = "";
          for (const ln of chunk.split("\n")) {
            if (ln.startsWith("event:")) evName = ln.slice(6).trim();
            else if (ln.startsWith("data:")) dataStr += ln.slice(5).trim();
          }
          if (!dataStr) continue;
          const ev = JSON.parse(dataStr);
          if (evName === "progress") {
            const pct = Math.max(0, Math.min(100, Number(ev.pct || 0)));
            if (progLbl) progLbl.textContent = ev.message || "Workingâ€¦";
            if (progPct) progPct.textContent = `${pct}%`;
            if (progFill) progFill.style.width = `${pct}%`;
          } else if (evName === "done") {
            res = ev;
            if (progLbl) progLbl.textContent = `Completed ${ev.filename || ""}!`;
            if (progPct) progPct.textContent = "100%";
            if (progFill) progFill.style.width = "100%";
          } else if (evName === "cancelled") {
            toast(ev.message || "Document generation cancelled.", "info");
            return;
          } else if (evName === "error") {
            throw new Error(ev.error || "Document Studio generation failed");
          }
        }
      }

      if (res && box) {
        const meta = res.meta || {};
        const statsParts = [];
        if (meta.slides) statsParts.push(`${meta.slides} slides`);
        if (meta.pages) statsParts.push(`${meta.pages} page${meta.pages === 1 ? "" : "s"}`);
        if (meta.sections) statsParts.push(`${meta.sections} sections`);
        if (meta.sheets) statsParts.push(`${meta.sheets} sheet${meta.sheets === 1 ? "" : "s"}`);
        if (meta.rows) statsParts.push(`${meta.rows} rows`);
        if (meta.charts) statsParts.push(`${meta.charts} chart${meta.charts === 1 ? "" : "s"}`);
        if (meta.diagrams) statsParts.push(`${meta.diagrams} diagram${meta.diagrams === 1 ? "" : "s"}`);
        if (meta.tables) statsParts.push(`${meta.tables} table${meta.tables === 1 ? "" : "s"}`);
        if (meta.visual_qa_passed === true) statsParts.push("Visual QA âœ“");
        statsParts.push(`${res.size_kb} KB`);
        box.classList.remove("hidden");
        box.innerHTML = `
          <div class="row-between">
            <div>
              <strong>âœ“ Created &amp; Verified: ${esc(res.filename)}</strong>
              <div class="muted-xs">${esc(statsParts.join(" Â· "))} Â· Saved locally in <code>data/exports/</code></div>
            </div>
            <div class="row-gap">
              <button type="button" class="btn btn-primary btn-xs btn-view-export" data-filename="${esc(res.filename)}">View</button>
              <button type="button" class="btn btn-ghost btn-xs btn-open-native-export" data-filename="${esc(res.filename)}">Open App</button>
              <a class="btn btn-secondary btn-xs" href="${esc(res.download_url)}" download="${esc(res.filename)}">Download ${esc(res.format.toUpperCase())}</a>
              ${res.png_download_url ? `<a class="btn btn-secondary btn-xs" href="${esc(res.png_download_url)}" download>Download PNG</a>` : ""}
            </div>
          </div>
          ${res.preview_svg ? `<div class="studio-svg-preview">${res.preview_svg}</div>` : ""}
        `;
        toast(`Generated "${res.filename}" â€” opening live preview!`, "ok");
        await loadStudioExports();
        state._activeViewerMeta = {
          filename: res.filename,
          format: state.studioFormat,
          topic,
          instructions,
          theme,
          include_charts: includeCharts,
          include_diagrams: includeDiagrams,
        };
        openDocumentViewer(res.filename);
        if (res.conv_id) {
          state.activeConvId = res.conv_id;
          try {
            await loadConversations();
            const mRes = await api(`/api/conversations/${res.conv_id}/messages`);
            state.messages = mRes.messages || [];
            state.attachments = mRes.attachments || [];
            renderConvAttachments();
            renderChatThread();
          } catch (_) {}
        }
      }
    } catch (err) {
      toast(err.message, "err");
    } finally {
      state._activeStudioJobId = "";
      if (btn) { btn.disabled = false; btn.textContent = "Generate File"; }
      if (cancelBtn) cancelBtn.classList.add("hidden");
      setTimeout(() => { if (!state._activeStudioJobId && progBox) progBox.classList.add("hidden"); }, 1800);
    }
  }

  async function cancelDocStudioGenerate() {
    const jid = state._activeStudioJobId || "";
    const cancelBtn = $("#btn-studio-cancel");
    if (cancelBtn) cancelBtn.disabled = true;
    try {
      await api("/api/studio/cancel", { method: "POST", body: { job_id: jid } });
      if ($("#studio-progress-label")) $("#studio-progress-label").textContent = "Cancelling after current stepâ€¦";
    } catch (_) {}
  }

  /* ==================== MANAGED RPC TENSOR POOLING & PROJECT MEMORY ==================== */
  async function loadRpcStatus() {
    try {
      const st = await api("/api/cluster/rpc/status");
      const pill = $("#rpc-worker-status");
      const btn = $("#btn-rpc-toggle");
      const epEl = $("#rpc-worker-endpoint");
      const chk = $("#chk-use-mesh-rpc-pool");
      if (chk) chk.checked = Boolean(st.use_mesh_rpc_pool);
      if (epEl) epEl.textContent = st.running ? (st.endpoint || "Running") : (st.binary_installed ? "Not running" : "ggml-rpc-server not found in runtime");
      if (pill) {
        pill.textContent = st.running ? "RPC Worker ON" : "RPC Worker OFF";
        pill.className = `mini-pill ${st.running ? "pill-ok" : "pill-warn"}`;
      }
      if (btn) {
        btn.dataset.running = st.running ? "1" : "0";
        btn.textContent = st.running ? "â¹ Stop Local RPC Worker" : "âš¡ Start Local RPC Worker";
        btn.disabled = !st.binary_installed && !st.running;
      }
    } catch (_) {}
  }

  async function toggleRpcWorker() {
    const btn = $("#btn-rpc-toggle");
    const isRunning = btn?.dataset.running === "1";
    if (btn) btn.disabled = true;
    try {
      const res = await api(isRunning ? "/api/cluster/rpc/stop" : "/api/cluster/rpc/start", { method: "POST", body: {} });
      if (res.ok === false) throw new Error(res.error || "RPC toggle failed");
      toast(isRunning ? "Stopped local RPC worker." : `Local RPC worker listening on ${res.endpoint}`, "ok");
      await loadRpcStatus();
    } catch (err) {
      toast(err.message, "err");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function pickWorkspaceFolder() {
    const inp = $("#set-workspace-dir");
    try {
      const res = await api("/api/system/pick-folder", { method: "POST", body: { start_dir: (inp?.value || "").trim() } });
      if (res.path && inp) {
        inp.value = res.path;
        await loadProjectMemories();
        toast("Workspace folder selected â€” click Save Settings to apply.", "ok");
      }
    } catch (err) {
      toast(err.message, "err");
    }
  }

  async function loadProjectMemories() {
    const box = $("#project-memory-list");
    if (!box) return;
    const ws = ($("#set-workspace-dir")?.value || state.config?.agent?.workspace_dir || "").trim();
    try {
      const q = ws ? `?workspace=${encodeURIComponent(ws)}` : "";
      const res = await api(`/api/project-memory${q}`);
      const list = res.episodes || [];
      if (!list.length) {
        box.innerHTML = `<div class="empty-state">No saved project memories yet${ws ? ` for this workspace` : ""}.</div>`;
        return;
      }
      box.innerHTML = list.map((ep) => `
        <div class="list-row">
          <div class="list-row-body">
            <div><span class="mini-pill pill-accent">${esc(ep.kind || "note")}</span> <span>${esc(ep.content)}</span></div>
            <div class="muted-xs">${esc(ep.workspace || "Global")}</div>
          </div>
          <button type="button" class="btn btn-ghost btn-xs btn-del-project-mem" data-ep-id="${ep.id}" title="Delete memory">âœ•</button>
        </div>
      `).join("");
    } catch (_) {}
  }

  async function addProjectMemory() {
    const inp = $("#project-memory-input");
    const kind = $("#project-memory-kind")?.value || "convention";
    const content = (inp?.value || "").trim();
    if (!content) return toast("Enter a project memory note first.", "err");
    const ws = ($("#set-workspace-dir")?.value || state.config?.agent?.workspace_dir || "global").trim() || "global";
    try {
      await api("/api/project-memory", { method: "POST", body: { workspace: ws, kind, content } });
      if (inp) inp.value = "";
      toast("Saved to Project Episodic Memory!", "ok");
      await loadProjectMemories();
    } catch (err) {
      toast(err.message, "err");
    }
  }

  /* ==================== GIT SAFETY, DIFF PROPOSALS, SKILLS, AUTOMATIONS, VOICE & ARTIFACT PREVIEW ==================== */
  function formatColoredDiff(diffText) {
    return String(diffText || "").split("\n").map((ln) => {
      if (ln.startsWith("+++") || ln.startsWith("---") || ln.startsWith("@@")) return `<span class="diff-ln-hdr">${esc(ln)}</span>`;
      if (ln.startsWith("+")) return `<span class="diff-ln-add">${esc(ln)}</span>`;
      if (ln.startsWith("-")) return `<span class="diff-ln-del">${esc(ln)}</span>`;
      return esc(ln);
    }).join("\n");
  }

  async function loadWorkspaceGitStatus() {
    const badge = $("#ws-git-badge");
    if (!badge) return;
    const ws = ($("#set-workspace-dir")?.value || state.config?.agent?.workspace_dir || "").trim();
    if (!ws) { badge.textContent = "Git: No Workspace"; badge.className = "mini-pill pill-warn"; return; }
    try {
      const st = await api(`/api/workspace/git/status?workspace=${encodeURIComponent(ws)}`);
      if (!st.is_git_repo) {
        badge.textContent = "Git: Not a Repo";
        badge.className = "mini-pill pill-warn";
      } else {
        badge.textContent = `Git: ${st.branch || "HEAD"} (${st.clean ? "clean" : `${st.changed_count} modified`})`;
        badge.className = `mini-pill ${st.clean ? "pill-ok" : "pill-accent"}`;
      }
    } catch (_) {}
  }

  async function createWorkspaceGitCheckpoint() {
    const ws = ($("#set-workspace-dir")?.value || state.config?.agent?.workspace_dir || "").trim();
    if (!ws) return toast("Set a Workspace Folder first.", "err");
    try {
      const res = await api("/api/workspace/git/checkpoint", { method: "POST", body: { workspace: ws, label: `manual-${Date.now()}` } });
      if (!res.ok) throw new Error(res.error || "Checkpoint failed");
      toast(`Git safety checkpoint saved (${(res.checkpoint_sha || "").slice(0, 10)})`, "ok");
      await loadWorkspaceGitStatus();
    } catch (err) { toast(err.message, "err"); }
  }

  async function loadWorkspaceProposals() {
    const box = $("#ws-proposals-list");
    if (!box) return;
    try {
      const ws = ($("#set-workspace-dir")?.value || state.config?.agent?.workspace_dir || "").trim();
      const q = ws ? `?workspace=${encodeURIComponent(ws)}` : "";
      const res = await api(`/api/workspace/proposals${q}`);
      const list = res.proposals || [];
      if (!list.length) {
        box.innerHTML = `<div class="empty-state">No staged multi-file diff proposals yet.</div>`;
        return;
      }
      box.innerHTML = list.map((p) => {
        const pillCls = p.status === "applied" ? "pill-ok" : (p.status === "pending" ? "pill-warn" : "pill-accent");
        const diffsHtml = (p.files || []).map((f) => `
          <details class="mt-4"><summary class="muted-xs"><strong>${esc(f.path)}</strong> (+${f.added_lines || 0} / -${f.removed_lines || 0}) Â· ${esc(f.syntax_note || "OK")}</summary>
            <div class="diff-preview-box mt-4">${formatColoredDiff(f.diff || "(No diff)")}</div>
          </details>`).join("");
        return `
          <div class="list-row" style="flex-direction:column; align-items:stretch;">
            <div class="row-between">
              <div><strong>${esc(p.summary)}</strong> <span class="mini-pill ${pillCls}">${esc(p.status)}</span> <span class="muted-xs">${p.file_count} file(s)</span></div>
              <div class="row-gap">
                ${p.status === "pending" ? `<button type="button" class="btn btn-primary btn-xs btn-tx-approve" data-tx-id="${esc(p.tx_id)}">Approve &amp; Apply</button><button type="button" class="btn btn-ghost btn-xs btn-tx-reject" data-tx-id="${esc(p.tx_id)}">Reject</button>` : ""}
                ${p.status === "applied" ? `<button type="button" class="btn btn-secondary btn-xs btn-tx-rollback" data-tx-id="${esc(p.tx_id)}">Undo Rollback</button>` : ""}
              </div>
            </div>
            ${diffsHtml}
          </div>`;
      }).join("");
    } catch (_) {}
  }

  async function loadLocalSkills() {
    try {
      const res = await api("/api/skills");
      state.localSkills = res.skills || [];
      const box = $("#skills-list");
      if (!box) return;
      if (!state.localSkills.length) {
        box.innerHTML = `<div class="empty-state">No local skills yet.</div>`;
        return;
      }
      box.innerHTML = state.localSkills.map((s) => `
        <div class="list-row">
          <div class="list-row-body">
            <div><span class="mini-pill pill-accent">/${esc(s.command)}</span> <strong>${esc(s.name)}</strong></div>
            <div class="muted-xs">${esc(s.description || (s.instructions || "").slice(0, 100))}</div>
          </div>
          ${s.builtin ? `<span class="muted-xs">Built-in</span>` : `<button type="button" class="btn btn-ghost btn-xs btn-del-skill" data-slug="${esc(s.slug)}">âœ•</button>`}
        </div>
      `).join("");
    } catch (_) {}
  }

  async function saveLocalSkill() {
    const name = ($("#skill-name")?.value || "").trim();
    const command = ($("#skill-cmd")?.value || "").trim();
    const triggers = ($("#skill-triggers")?.value || "").trim();
    const instructions = ($("#skill-instructions")?.value || "").trim();
    if (!name || !instructions) return toast("Skill name and instructions are required.", "err");
    try {
      await api("/api/skills", { method: "POST", body: { name, command, triggers, instructions } });
      if ($("#skill-name")) $("#skill-name").value = "";
      if ($("#skill-cmd")) $("#skill-cmd").value = "";
      if ($("#skill-triggers")) $("#skill-triggers").value = "";
      if ($("#skill-instructions")) $("#skill-instructions").value = "";
      toast(`Saved local skill "${name}"!`, "ok");
      await loadLocalSkills();
    } catch (err) { toast(err.message, "err"); }
  }

  function updateSlashCommandMenu(val) {
    const menu = $("#slash-cmd-menu");
    if (!menu) return;
    const v = String(val || "");
    if (!v.startsWith("/") || v.includes(" ")) {
      menu.classList.add("hidden");
      return;
    }
    const q = v.slice(1).toLowerCase();
    const baseCmds = [
      ...(state.localSkills || []).map((s) => ({ cmd: s.command, desc: s.name })),
      { cmd: "parallel", desc: "Parallel Subagents" },
      { cmd: "schedule", desc: "Schedule Automation" },
      { cmd: "skills", desc: "List Skills" },
    ];
    const seen = new Set();
    const filtered = baseCmds.filter((c) => {
      if (seen.has(c.cmd)) return false;
      seen.add(c.cmd);
      return !q || c.cmd.includes(q);
    }).slice(0, 8);
    if (!filtered.length) { menu.classList.add("hidden"); return; }
    menu.classList.remove("hidden");
    menu.innerHTML = filtered.map((c) => `<button type="button" class="slash-cmd-pill" data-slash-cmd="/${esc(c.cmd)} ">/${esc(c.cmd)} Â· ${esc(c.desc)}</button>`).join("");
  }

  async function loadAutomations() {
    try {
      const res = await api("/api/automations");
      const list = res.automations || [];
      const runs = res.runs || [];
      const box = $("#automations-list");
      const rbox = $("#automations-runs-list");
      if (box) {
        if (!list.length) {
          box.innerHTML = `<div class="empty-state">No scheduled automations yet (0% idle CPU).</div>`;
        } else {
          box.innerHTML = list.map((a) => `
            <div class="list-row">
              <div class="list-row-body">
                <div><strong>${esc(a.name)}</strong> <span class="mini-pill ${a.enabled ? "pill-ok" : "pill-warn"}">${a.enabled ? "Active" : "Paused"}</span> <span class="mini-pill pill-accent">${esc(a.trigger_type)}: ${esc(a.schedule || a.watch_dir)}</span></div>
                <div class="muted-xs">${esc(a.action_type)} Â· runs: ${a.run_count || 0} Â· ${esc((a.payload || "").slice(0, 75))}</div>
              </div>
              <div class="row-gap">
                <button type="button" class="btn btn-secondary btn-xs btn-auto-run" data-aid="${esc(a.id)}">Run</button>
                <button type="button" class="btn btn-ghost btn-xs btn-auto-toggle" data-aid="${esc(a.id)}" data-en="${a.enabled ? "0" : "1"}">${a.enabled ? "Pause" : "Resume"}</button>
                <button type="button" class="btn btn-ghost btn-xs btn-auto-del" data-aid="${esc(a.id)}">âœ•</button>
              </div>
            </div>`).join("");
        }
      }
      if (rbox) {
        rbox.innerHTML = runs.slice(0, 5).map((r) => `
          <div class="list-row">
            <div class="list-row-body">
              <div><span class="mini-pill ${r.status === "ok" ? "pill-ok" : "pill-warn"}">${esc(r.status)}</span> <strong>${esc(r.automation_name)}</strong> <span class="muted-xs">${esc(r.duration_sec)}s</span></div>
              <div class="muted-xs">${esc((r.output || "").slice(0, 120))}</div>
            </div>
          </div>`).join("");
      }
    } catch (_) {}
  }

  async function createAutomationFromForm() {
    const name = ($("#auto-name")?.value || "").trim() || "Local Automation";
    const trigger_type = $("#auto-trigger")?.value || "interval";
    const schedOrDir = ($("#auto-schedule")?.value || "").trim();
    const action_type = $("#auto-action")?.value || "chat_prompt";
    const payload = ($("#auto-payload")?.value || "").trim();
    if (!payload && action_type !== "kpkg_audit") return toast("Enter a prompt or command payload.", "err");
    try {
      await api("/api/automations", {
        method: "POST",
        body: {
          name,
          trigger_type,
          schedule: trigger_type === "watch" ? "" : (schedOrDir || "60"),
          watch_dir: trigger_type === "watch" ? schedOrDir : "",
          action_type,
          payload,
        },
      });
      if ($("#auto-name")) $("#auto-name").value = "";
      if ($("#auto-payload")) $("#auto-payload").value = "";
      toast("Local automation created!", "ok");
      await loadAutomations();
    } catch (err) { toast(err.message, "err"); }
  }

  async function loadVoiceStatus() {
    try {
      const st = await api("/api/voice/status");
      state._voiceStatus = st;
      const badge = $("#voice-status-badge");
      if (badge) {
        badge.textContent = st.local_stt_ready
          ? (st.stt_engine === "whisper.cpp" ? "Local Whisper STT + TTS Ready" : "Offline OS Speech + TTS Ready")
          : "Read-Aloud Ready Â· Install Whisper for Mic";
      }
      const setupMsg = $("#voice-setup-msg");
      if (setupMsg && st.setup && st.setup.status && st.setup.status !== "idle") {
        setupMsg.textContent = st.setup.status === "error"
          ? `Error: ${st.setup.error || st.setup.message}`
          : `${st.setup.message}${st.setup.progress_pct ? ` (${st.setup.progress_pct}%)` : ""}`;
      }
      const box = $("#voice-models-list");
      if (box && Array.isArray(st.catalog)) {
        box.innerHTML = st.catalog.map((m) => `
          <div class="list-row">
            <div class="list-row-body">
              <div><strong>${esc(m.name)}</strong> <span class="muted-xs">${esc(m.size_mb)} MB</span></div>
              <div class="muted-xs">${m.installed ? "âœ“ Installed in data/voice/" : "Optional on-demand download (0 MB until installed)"}</div>
            </div>
            ${m.installed ? `<span class="mini-pill pill-ok">Ready</span>` : `<button type="button" class="btn btn-secondary btn-xs btn-dl-whisper" data-mid="${esc(m.id)}">Download</button>`}
          </div>`).join("");
      }
    } catch (_) {}
  }

  function speakTextOffline(text) {
    if (!("speechSynthesis" in window)) return toast("Speech synthesis unavailable in this browser.", "err");
    if (window.speechSynthesis.speaking) {
      window.speechSynthesis.cancel();
      return;
    }
    const clean = String(text || "").replace(/```[\s\S]*?```/g, " code block ").replace(/[#*_`>]/g, " ").replace(/\s+/g, " ").trim();
    if (!clean) return;
    const utt = new SpeechSynthesisUtterance(clean.slice(0, 2800));
    window.speechSynthesis.speak(utt);
  }

  function _encodeMonoWav16k(floatChunks, inputSampleRate) {
    const totalLen = floatChunks.reduce((acc, c) => acc + c.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of floatChunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    const targetRate = 16000;
    const ratio = inputSampleRate / targetRate;
    const outLen = Math.max(1, Math.floor(merged.length / ratio));
    const pcm = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const srcIdx = Math.min(merged.length - 1, Math.floor(i * ratio));
      const s = Math.max(-1, Math.min(1, merged[srcIdx]));
      pcm[i] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
    }
    const buf = new ArrayBuffer(44 + pcm.length * 2);
    const view = new DataView(buf);
    const writeStr = (off, str) => { for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i)); };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + pcm.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, targetRate, true);
    view.setUint32(28, targetRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, pcm.length * 2, true);
    let pos = 44;
    for (let i = 0; i < pcm.length; i++, pos += 2) view.setInt16(pos, pcm[i], true);
    return new Blob([buf], { type: "audio/wav" });
  }

  async function toggleVoiceDictation() {
    const btn = $("#btn-chat-voice");
    // 1. If already recording local audio -> stop, encode 16kHz WAV, and transcribe offline via /api/voice/transcribe!
    if (state._voiceRec) {
      const rec = state._voiceRec;
      state._voiceRec = null;
      btn?.classList.remove("recording");
      if (btn) btn.title = "Voice Input (100% Local Offline)";
      try { rec.proc?.disconnect(); } catch (_) {}
      try { rec.src?.disconnect(); } catch (_) {}
      try { rec.stream?.getTracks().forEach((t) => t.stop()); } catch (_) {}
      try { await rec.ctx?.close(); } catch (_) {}
      if (!rec.chunks || !rec.chunks.length) {
        toast("No microphone audio captured.", "info");
        return;
      }
      toast("Transcribing voice locallyâ€¦", "info");
      try {
        const wavBlob = _encodeMonoWav16k(rec.chunks, rec.sampleRate || 48000);
        const fd = new FormData();
        fd.append("file", wavBlob, "dictation.wav");
        const resp = await fetch("/api/voice/transcribe", { method: "POST", body: fd });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
        const txt = String(data.text || "").trim();
        const inp = $("#chat-input");
        if (txt && inp) {
          inp.value = (inp.value ? inp.value + " " : "") + txt;
          inp.focus();
          toast("Transcribed locally!", "ok");
        } else {
          toast("Didn't catch any speech â€” try speaking a little closer to your mic.", "info");
        }
      } catch (err) {
        toast(err.message || "Local voice transcription failed.", "err");
      }
      return;
    }

    // 2. Check local offline STT readiness first (NEVER invoke QtWebEngine's crashing webkitSpeechRecognition!)
    let vst = state._voiceStatus || null;
    try {
      vst = await api("/api/voice/status");
      state._voiceStatus = vst;
    } catch (_) {}

    const isQtWebEngine = /QtWebEngine/i.test(navigator.userAgent || "");
    if (vst && vst.local_stt_ready) {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        toast("Microphone access is unavailable in this environment. You can also use Win+H (Windows) or Fn Fn (macOS) directly in the chat box.", "err");
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const ctx = new AudioCtx();
        const src = ctx.createMediaStreamSource(stream);
        const proc = ctx.createScriptProcessor(4096, 1, 1);
        const chunks = [];
        proc.onaudioprocess = (ev) => {
          const ch = ev.inputBuffer.getChannelData(0);
          chunks.push(new Float32Array(ch));
        };
        src.connect(proc);
        proc.connect(ctx.destination);
        state._voiceRec = { stream, ctx, src, proc, chunks, sampleRate: ctx.sampleRate || 48000 };
        btn?.classList.add("recording");
        if (btn) btn.title = "Listening locally â€” click again to stop & transcribe";
        toast("ðŸŽ™ï¸ Listening locallyâ€¦ click the mic again when done speaking.", "ok");
      } catch (err) {
        toast(`Microphone permission denied or unavailable: ${err.message || err}`, "err");
      }
      return;
    }

    // 3. In QtWebEngine when local Whisper isn't installed yet: NEVER call webkitSpeechRecognition (crashes renderer -> black screen!)
    if (isQtWebEngine) {
      toast("Offline Whisper voice engine isn't installed yet â€” opening Settings â†’ Local Voice for 1-click install (or use Win+H / Fn Fn right in the chat box).", "info");
      switchTab("settings");
      $("#btn-voice-oneclick-setup")?.scrollIntoView({ behavior: "smooth", block: "center" });
      return;
    }

    // 4. External Chrome/Edge/Safari fallback only (outside QtWebEngine)
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      toast("Install the 1-click Local Whisper Engine in Settings for offline mic input.", "info");
      return;
    }
    if (state._speechRec) {
      try { state._speechRec.stop(); } catch (_) {}
      state._speechRec = null;
      btn?.classList.remove("recording");
      return;
    }
    const rec = new SR();
    rec.lang = "en-US";
    rec.interimResults = false;
    rec.onresult = (ev) => {
      const txt = ev.results?.[0]?.[0]?.transcript || "";
      const inp = $("#chat-input");
      if (txt && inp) {
        inp.value = (inp.value ? inp.value + " " : "") + txt;
        inp.focus();
      }
    };
    rec.onend = () => { state._speechRec = null; btn?.classList.remove("recording"); };
    rec.onerror = () => { state._speechRec = null; btn?.classList.remove("recording"); };
    state._speechRec = rec;
    btn?.classList.add("recording");
    rec.start();
  }

  function renderOfflineMermaidToSvg(code) {
    // Ultra-lightweight offline Mermaid flowchart -> SVG renderer (0 KB external CDN!)
    const edges = [];
    const nodes = new Map();
    const addNode = (id, lbl) => {
      const cleanId = id.trim();
      if (!cleanId) return;
      if (!nodes.has(cleanId)) nodes.set(cleanId, (lbl || cleanId).replace(/^["'\[\(\{]+|["'\]\)\}]+$/g, "").trim());
      else if (lbl) nodes.set(cleanId, lbl.replace(/^["'\[\(\{]+|["'\]\)\}]+$/g, "").trim());
    };
    for (const raw of String(code || "").split("\n")) {
      const ln = raw.trim();
      if (!ln || /^(flowchart|graph|%%|subgraph|end)\b/i.test(ln)) continue;
      const m = ln.match(/^([A-Za-z0-9_-]+)(?:\[([^\]]+)\]|\(([^)]+)\)|\{([^}]+)\})?\s*--[->]+\s*(?:\|([^|]+)\|\s*)?([A-Za-z0-9_-]+)(?:\[([^\]]+)\]|\(([^)]+)\)|\{([^}]+)\})?/);
      if (m) {
        addNode(m[1], m[2] || m[3] || m[4]);
        addNode(m[6], m[7] || m[8] || m[9]);
        edges.push({ from: m[1], to: m[6], label: (m[5] || "").trim() });
      }
    }
    const list = Array.from(nodes.entries()).slice(0, 12);
    if (!list.length) return `<pre class="diff-preview-box">${esc(code)}</pre>`;
    const w = 500, rowH = 68, h = Math.max(180, list.length * rowH + 40);
    const pos = new Map();
    list.forEach(([id], i) => pos.set(id, { x: 80, y: 24 + i * rowH }));
    const edgeSvg = edges.map((e) => {
      const a = pos.get(e.from), b = pos.get(e.to);
      if (!a || !b) return "";
      const y1 = a.y + 40, y2 = b.y;
      return `<line x1="250" y1="${y1}" x2="250" y2="${y2}" stroke="#6366f1" stroke-width="2" marker-end="url(#arr)"/>` +
        (e.label ? `<text x="260" y="${(y1 + y2) / 2}" fill="#94a3b8" font-size="11">${esc(e.label)}</text>` : "");
    }).join("");
    const nodeSvg = list.map(([id, lbl]) => {
      const p = pos.get(id);
      return `<rect x="${p.x}" y="${p.y}" width="340" height="40" rx="8" fill="#1e293b" stroke="#6366f1" stroke-width="1.5"/>` +
        `<text x="250" y="${p.y + 25}" text-anchor="middle" fill="#f8fafc" font-size="13" font-family="system-ui,sans-serif">${esc(lbl.slice(0, 42))}</text>`;
    }).join("");
    return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;background:#0f172a;border-radius:8px;">
      <defs><marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#6366f1"/></marker></defs>
      ${edgeSvg}${nodeSvg}</svg>`;
  }

  function openArtifactPreview(rawContent) {
    const drawer = $("#artifact-preview-drawer");
    const body = $("#artifact-drawer-body");
    const titleEl = $("#artifact-drawer-title");
    const kindEl = $("#artifact-drawer-kind");
    if (!drawer || !body) return;
    const text = String(rawContent || "");
    let kind = "HTML", code = text, ext = "html";
    const mHtml = text.match(/```html\s*([\s\S]*?)```/i);
    const mSvg = text.match(/```svg\s*([\s\S]*?)```/i) || text.match(/(<svg[\s\S]*?<\/svg>)/i);
    const mMer = text.match(/```mermaid\s*([\s\S]*?)```/i);
    if (mHtml) { kind = "HTML"; code = mHtml[1].trim(); ext = "html"; }
    else if (mSvg) { kind = "SVG"; code = mSvg[1].trim(); ext = "svg"; }
    else if (mMer) { kind = "MERMAID"; code = mMer[1].trim(); ext = "svg"; }
    else if (/<!doctype\s+html|<html/i.test(text)) { kind = "HTML"; code = text; ext = "html"; }

    state._activeArtifact = { kind, code, ext };
    if (titleEl) titleEl.textContent = `Live ${kind} Preview`;
    if (kindEl) kindEl.textContent = kind;
    if (kind === "HTML") {
      body.innerHTML = "";
      const ifr = document.createElement("iframe");
      ifr.setAttribute("sandbox", "allow-scripts");
      ifr.srcdoc = code;
      body.appendChild(ifr);
    } else if (kind === "SVG") {
      body.innerHTML = `<div style="background:#ffffff;padding:12px;border-radius:8px;">${code}</div>`;
    } else {
      body.innerHTML = renderOfflineMermaidToSvg(code);
    }
    drawer.classList.remove("hidden");
  }

  /* ==================== MODELS & ML LAB ==================== */
  function renderModelsUI() {
    const activeFile = state.config?.model?.active_gguf || "";
    const localList = state.models.local || [];
    const curated = state.models.curated || [];
    const installedNames = new Set(localList.map((m) => m.filename));

    // Quick Model Popover in Chat Header
    const quick = $("#model-quick-list");
    if (quick) {
      if (!localList.length) {
        quick.innerHTML = `<div class="empty-state">No local GGUF models installed yet.</div>`;
      } else {
        quick.innerHTML = localList.map((m) => {
          const isAct = m.filename === activeFile;
          const label = m.filename.replace(/\.gguf$/i, "");
          return `
            <button type="button" class="popover-row btn-activate-model ${isAct ? "active" : ""}" data-filename="${esc(m.filename)}">
              <div class="list-row-body">
                <div style="font-weight:600;">${esc(label)}</div>
                <div class="muted-xs">${esc(m.size_gb ?? "")} GB</div>
              </div>
              ${isAct ? `<span class="mini-pill pill-ok">Active</span>` : `<span class="muted-xs">Use</span>`}
            </button>
          `;
        }).join("");
      }
    }

    // Installed Models List
    const instHost = $("#installed-models-list");
    if (instHost) {
      if (!localList.length) {
        instHost.innerHTML = `<div class="empty-state">No local models found yet. Download one from the recommended catalog below!</div>`;
      } else {
        instHost.innerHTML = localList.map((m) => {
          const isAct = m.filename === activeFile;
          const isEmbed = /embed/i.test(m.filename);
          return `
            <div class="list-row">
              <div class="list-row-body">
                <div class="list-row-title">
                  <span>${esc(m.filename)}</span>
                  ${isAct ? `<span class="mini-pill pill-ok">Active Brain</span>` : ""}
                  ${isEmbed ? `<span class="mini-pill pill-accent">Embeddings</span>` : ""}
                </div>
                <div class="list-row-sub">${esc(m.size_gb ?? "")} GB Â· Local GGUF</div>
              </div>
              <div class="list-row-actions">
                ${(!isAct && !isEmbed) ? `<button type="button" class="btn btn-primary btn-xs btn-activate-model" data-filename="${esc(m.filename)}">Use Model</button>` : ""}
                <button type="button" class="btn btn-ghost btn-xs btn-del-model" data-filename="${esc(m.filename)}">Delete</button>
              </div>
            </div>
          `;
        }).join("");
      }
    }

    // Curated Model Store
    const catHost = $("#catalog-models-list");
    if (catHost) {
      catHost.innerHTML = curated.map((m) => {
        const installed = installedNames.has(m.filename);
        const isAct = m.filename === activeFile;
        return `
          <div class="pack-card ${isAct ? "is-active" : ""}">
            <div class="pack-card-top">
              <div>
                <div class="pack-name">${esc(m.name)}</div>
                <div class="muted-xs mt-6"><span class="mini-pill pill-accent">${esc(m.tier || "Compact")}</span> Â· ${esc(m.size_gb || "?")} GB</div>
              </div>
            </div>
            <div class="pack-desc">${esc(m.description || "")}</div>
            <div class="pack-card-foot">
              <span class="muted-xs">Min ${esc(m.min_ram_gb || 8)} GB RAM</span>
              ${installed
                ? (isAct ? `<span class="mini-pill pill-ok">âœ“ Active</span>` : `<button type="button" class="btn btn-secondary btn-xs btn-activate-model" data-filename="${esc(m.filename)}">Switch to This</button>`)
                : `<button type="button" class="btn btn-primary btn-xs btn-download-model" data-model-id="${esc(m.id)}">Download</button>`}
            </div>
          </div>
        `;
      }).join("");
    }
  }

  async function loadModels() {
    try {
      const res = await api("/api/models");
      state.models = {
        local: res.local || res.installed || [],
        curated: res.curated || res.catalog || [],
      };
      renderModelsUI();
    } catch (_) {}
  }

  async function loadMLStatus() {
    try {
      const [ml, lora] = await Promise.all([api("/api/ml/status"), api("/api/ml/lora")]);
      const micro = ml.micro_llm || {};
      const host = $("#micro-stats");
      if (host) {
        const adapters = (micro.lora_adapters || []).length;
        host.innerHTML = `
          <div class="stat-chip"><span>Architecture</span><strong>${esc(micro.architecture || "jelNet-v2")}</strong></div>
          <div class="stat-chip"><span>Parameters</span><strong>${esc(micro.param_count ? (micro.param_count / 1000).toFixed(1) + "K" : "--")}</strong></div>
          <div class="stat-chip"><span>Vocab</span><strong>${esc(micro.vocab_size || 0)}</strong></div>
          <div class="stat-chip"><span>.kpkg LoRAs</span><strong>${adapters}</strong></div>
        `;
      }
      const lHost = $("#lora-list");
      if (lHost) {
        const adapters = lora.adapters || [];
        lHost.innerHTML = adapters.length
          ? adapters.map((a) => `
              <div class="list-row">
                <div class="list-row-body"><div class="list-row-title">${esc(a.filename || a)}</div></div>
                <button type="button" class="btn btn-ghost btn-xs btn-del-lora" data-lora="${esc(a.filename || a)}">Delete</button>
              </div>
            `).join("")
          : `<div class="empty-state">No external GGUF LoRA adapters uploaded yet.</div>`;
      }
    } catch (_) {}
  }

  async function loadDatasets() {
    try {
      const res = await api("/api/ml/datasets");
      const sft = res.sft || [];
      const host = $("#dataset-list");
      if (!host) return;
      host.innerHTML = sft.length
        ? sft.slice(0, 20).map((item) => `
            <div class="list-row">
              <div class="list-row-body">
                <div class="list-row-title">${esc((item.instruction || "").slice(0, 80))}</div>
                <div class="list-row-sub">${esc((item.output || "").slice(0, 110))}</div>
              </div>
              <button type="button" class="btn btn-ghost btn-xs btn-del-sft" data-idx="${item._index}">Remove</button>
            </div>
          `).join("")
        : `<div class="empty-state">No SFT training entries yet. Rate answers or turn on Knowledge Packs to build your local dataset.</div>`;
    } catch (_) {}
  }

  async function loadEvalCases() {
    try {
      const res = await api("/api/eval/cases");
      const cases = res.cases || [];
      const host = $("#eval-list");
      if (!host) return;
      host.innerHTML = cases.length
        ? cases.map((c) => `
            <div class="list-row">
              <div class="list-row-body">
                <div class="list-row-title">${esc(c.name)}</div>
                <div class="list-row-sub">${esc(c.prompt)} Â· Expect: ${esc((c.expected_keywords || []).join(", "))}</div>
              </div>
              <button type="button" class="btn btn-ghost btn-xs btn-del-eval" data-case-id="${c.id}">Delete</button>
            </div>
          `).join("")
        : `<div class="empty-state">No eval test cases yet.</div>`;
    } catch (_) {}
  }

  async function loadStorageConnections() {
    try {
      const res = await api("/api/storage/connections");
      const conns = res.connections || [];
      const host = $("#storage-connections-list");
      if (!host) return;
      host.innerHTML = conns.length
        ? conns.map((c) => `
            <div class="list-row">
              <div class="list-row-body">
                <div class="list-row-title">${esc(c.name || c.path)} <span class="mini-pill pill-ok">${esc(c.kind || "disk")}</span></div>
                <div class="list-row-sub">${esc(c.path || c.endpoint || "")}</div>
              </div>
              <button type="button" class="btn btn-ghost btn-xs btn-del-storage" data-conn-id="${esc(c.id)}">Disconnect</button>
            </div>
          `).join("")
        : `<div class="empty-state">No external storage drives connected.</div>`;
    } catch (_) {}
  }

  /* ==================== SETTINGS & SAFETY ==================== */
  function populateSettingsForm() {
    const c = state.config;
    if (!c) return;
    const setVal = (id, val) => { const el = document.getElementById(id); if (el) el.value = val ?? ""; };
    const setChk = (id, val) => { const el = document.getElementById(id); if (el) el.checked = Boolean(val); };

    setVal("set-assistant-name", c.model?.assistant_name || "jelSI");
    setVal("set-system-prompt", c.model?.system_prompt || "");
    setChk("set-auto-memory", c.learning?.auto_extract_memory ?? true);
    setChk("set-auto-compact", c.learning?.auto_compact_context ?? true);
    setChk("set-developer-mode", c.app?.developer_mode ?? false);
    setVal("set-code-workspace-dir", c.app?.code_workspace_dir || "");
    if (typeof applyDeveloperModeUI === "function") applyDeveloperModeUI(Boolean(c.app?.developer_mode));
    if (typeof syncPaletteFromConfig === "function") syncPaletteFromConfig(c.app || {});

    setChk("set-internet-enabled", c.internet?.enabled ?? false);
    setChk("set-auto-search", c.internet?.auto_search ?? false);
    setChk("set-deep-web", (c.internet?.deep_research_hops ?? 2) >= 2);
    setChk("set-js-scrape", c.internet?.js_scrape_enabled ?? true);
    setVal("set-brave-key", c.internet?.brave_api_key || "");
    setVal("set-tavily-key", c.internet?.tavily_api_key || "");
    setVal("set-searxng-url", c.internet?.searxng_url || "");
    setVal("set-blocked-domains", (c.internet?.blocked_domains || []).join(", "));
    setVal("set-allowed-domains", (c.internet?.allowed_domains || []).join(", "));

    setChk("set-agent-enabled", c.agent?.enabled ?? true);
    setVal("set-workspace-dir", c.agent?.workspace_dir || "");
    setChk("set-workspace-write", c.agent?.allow_workspace_write ?? false);
    setChk("set-workspace-cmds", c.agent?.allow_workspace_commands ?? false);

    setChk("gr-enabled", c.guardrails?.enabled ?? true);
    setChk("gr-pii-in", c.guardrails?.redact_pii_input ?? true);
    setChk("gr-injection", c.guardrails?.block_prompt_injection ?? true);
    setChk("gr-strict", c.guardrails?.strict_mode ?? false);
    setChk("gr-cluster-filter", c.guardrails?.cluster_privacy_filter ?? true);
    setVal("gr-blocked-topics", (c.guardrails?.blocked_topics || []).join(", "));
    setVal("gr-custom-rules", (c.guardrails?.custom_rules || []).join("\n"));

    setChk("set-smart-route", c.learning?.smart_routing_enabled ?? true);
    setChk("set-math-sandbox", c.learning?.math_sandbox_enabled ?? true);
    setChk("set-code-repair", c.learning?.code_self_repair_enabled ?? true);
    setChk("set-self-consistency", c.learning?.self_consistency_enabled ?? true);
    setChk("set-auto-specialist", c.learning?.auto_specialist_switch ?? false);
    setChk("set-gguf-embed", c.learning?.gguf_embeddings_enabled ?? false);

    const ngl = c.hardware?.gpu_layers ?? -1;
    setVal("set-gpu-layers", ngl === -1 ? "-1" : (ngl === 0 ? "0" : "99"));
    setVal("set-spec-ngram", c.hardware?.speculative_ngram || "auto");
    setVal("set-kv-quant", c.hardware?.kv_cache_quant || "kivi_q8_q4");
    setChk("set-prewarm", c.hardware?.predictive_prewarm_enabled ?? true);
    setChk("set-ngram-cache", c.hardware?.persistent_ngram_cache ?? true);
    setChk("set-adaptive-think", c.hardware?.adaptive_think_gating ?? true);
    setChk("set-low-ram-budget", c.hardware?.low_ram_prompt_budget ?? true);
    setChk("set-auto-draft", (c.hardware?.draft_model ?? "auto") !== "none");
    setVal("set-ctx", c.hardware?.context_length ?? 4096);
    setVal("set-max-tokens", c.hardware?.max_tokens ?? 1024);
    setVal("set-reasoning-budget", c.hardware?.reasoning_budget ?? 420);
    setVal("set-temp", c.hardware?.temperature ?? 0.65);

    if ($("#chat-backend-select")) $("#chat-backend-select").value = c.model?.active_backend || "llama_cpp";
  }

  async function saveAllSettings() {
    const splitCsv = (id) => (document.getElementById(id)?.value || "").split(",").map((s) => s.trim()).filter(Boolean);
    const splitLines = (id) => (document.getElementById(id)?.value || "").split("\n").map((s) => s.trim()).filter(Boolean);
    const patch = {
      app: {
        developer_mode: Boolean($("#set-developer-mode")?.checked),
        code_workspace_dir: ($("#set-code-workspace-dir")?.value || "").trim(),
        color_scheme: state.colorScheme || "emerald_synaptic",
        custom_colors: state.customColors || {},
        saved_palettes: state.savedPalettes || [],
      },
      model: {
        assistant_name: ($("#set-assistant-name")?.value || "jelSI").trim(),
        system_prompt: ($("#set-system-prompt")?.value || "").trim(),
      },
      internet: {
        enabled: Boolean($("#set-internet-enabled")?.checked),
        auto_search: Boolean($("#set-auto-search")?.checked),
        deep_research_hops: $("#set-deep-web")?.checked ? 2 : 1,
        js_scrape_enabled: Boolean($("#set-js-scrape")?.checked),
        brave_api_key: ($("#set-brave-key")?.value || "").trim(),
        tavily_api_key: ($("#set-tavily-key")?.value || "").trim(),
        searxng_url: ($("#set-searxng-url")?.value || "").trim(),
        blocked_domains: splitCsv("set-blocked-domains"),
        allowed_domains: splitCsv("set-allowed-domains"),
      },
      agent: {
        enabled: Boolean($("#set-agent-enabled")?.checked),
        workspace_dir: ($("#set-workspace-dir")?.value || "").trim(),
        allow_workspace_write: Boolean($("#set-workspace-write")?.checked),
        allow_workspace_commands: Boolean($("#set-workspace-cmds")?.checked),
      },
      guardrails: {
        enabled: Boolean($("#gr-enabled")?.checked),
        redact_pii_input: Boolean($("#gr-pii-in")?.checked),
        block_prompt_injection: Boolean($("#gr-injection")?.checked),
        strict_mode: Boolean($("#gr-strict")?.checked),
        cluster_privacy_filter: Boolean($("#gr-cluster-filter")?.checked),
        blocked_topics: splitCsv("gr-blocked-topics"),
        custom_rules: splitLines("gr-custom-rules"),
      },
      learning: {
        auto_extract_memory: Boolean($("#set-auto-memory")?.checked),
        auto_compact_context: Boolean($("#set-auto-compact")?.checked),
        smart_routing_enabled: Boolean($("#set-smart-route")?.checked),
        math_sandbox_enabled: Boolean($("#set-math-sandbox")?.checked),
        code_self_repair_enabled: Boolean($("#set-code-repair")?.checked),
        self_consistency_enabled: Boolean($("#set-self-consistency")?.checked),
        auto_specialist_switch: Boolean($("#set-auto-specialist")?.checked),
        gguf_embeddings_enabled: Boolean($("#set-gguf-embed")?.checked),
      },
      hardware: {
        gpu_layers: parseInt($("#set-gpu-layers")?.value || "-1", 10),
        speculative_ngram: $("#set-spec-ngram")?.value || "auto",
        kv_cache_quant: $("#set-kv-quant")?.value || "kivi_q8_q4",
        predictive_prewarm_enabled: Boolean($("#set-prewarm")?.checked),
        persistent_ngram_cache: Boolean($("#set-ngram-cache")?.checked),
        adaptive_think_gating: Boolean($("#set-adaptive-think")?.checked),
        low_ram_prompt_budget: Boolean($("#set-low-ram-budget")?.checked),
        draft_model: $("#set-auto-draft")?.checked ? "auto" : "none",
        context_length: parseInt($("#set-ctx")?.value || "4096", 10),
        max_tokens: parseInt($("#set-max-tokens")?.value || "1024", 10),
        reasoning_budget: parseInt($("#set-reasoning-budget")?.value || "420", 10),
        temperature: parseFloat($("#set-temp")?.value || "0.65"),
      },
    };
    try {
      state.config = await api("/api/config", { method: "POST", body: patch });
      applyNetworkUI(state.config.internet?.enabled);
      toast("Settings saved!", "ok");
    } catch (e) {
      toast(e.message, "err");
    }
  }

  async function loadGuardrailAudit() {
    try {
      const res = await api("/api/guardrails/audit");
      const rows = res.events || res.audit || [];
      const host = $("#gr-audit-list");
      if (!host) return;
      host.innerHTML = rows.length
        ? rows.slice(0, 20).map((e) => `
            <div class="list-row">
              <div class="list-row-body">
                <div class="list-row-title">${esc(e.stage || "guardrail")} â€” ${esc(e.action || "checked")}</div>
                <div class="list-row-sub">${esc((e.reasons || []).join("; ") || e.detail || "")}</div>
              </div>
            </div>
          `).join("")
        : `<div class="empty-state">No guardrail blocks recorded.</div>`;
    } catch (_) {}
  }

  /* ==================== MARKDOWN, LATEX MATH & MESSAGE RENDERING ==================== */
  function renderMarkdown(rawText) {
    if (window.jelSIMarkdown && typeof window.jelSIMarkdown.renderMarkdown === "function") {
      return window.jelSIMarkdown.renderMarkdown(rawText);
    }
    return `<p>${esc(String(rawText || "")).replace(/\n/g, "<br/>")}</p>`;
  }

  function splitThink(raw, isFinished = false) {
    const s = String(raw || "");
    const cleanXml = (txt) => txt.replace(/<\/?(?:untrusted_context\b[^>]*|think|jelSI)>/gi, "").trim();
    const m = s.match(/^<think>([\s\S]*?)<\/think>\s*/i);
    if (m) return { think: cleanXml(m[1]), answer: cleanXml(s.slice(m[0].length)), inThink: false };
    if (s.startsWith("<think>")) {
      const inner = s.slice(7).trim();
      if (isFinished) {
        // Recover gracefully if model hit token budget or wrote "Final Answer:" without closing </think>
        const faIdx = inner.search(/\bFinal\s+Answer\s*:/i);
        if (faIdx >= 0) {
          return {
            think: cleanXml(inner.slice(0, faIdx)),
            answer: cleanXml(inner.slice(faIdx).replace(/^\s*Final\s+Answer\s*:\s*/i, "")),
            inThink: false,
          };
        }
        return { think: "", answer: cleanXml(inner), inThink: false };
      }
      return { think: inner, answer: "", inThink: true };
    }
    return { think: "", answer: cleanXml(s), inThink: false };
  }

  function advanceMsgStep(msg, label) {
    if (!msg) return;
    const clean = String(label || "Working...").trim();
    if (!Array.isArray(msg._steps)) msg._steps = [];
    const now = Date.now();
    const cur = msg._steps[msg._steps.length - 1];
    if (cur && !cur.done && cur.label === clean) return;
    if (cur && !cur.done) {
      cur.done = true;
      cur.durationSec = Math.max(0.1, (now - cur.startedAt) / 1000);
    }
    msg._steps.push({ label: clean, startedAt: now, done: false, durationSec: 0 });
  }

  function finishMsgSteps(msg) {
    if (!msg || !Array.isArray(msg._steps)) return;
    const now = Date.now();
    msg._steps.forEach((s) => {
      if (!s.done) {
        s.done = true;
        s.durationSec = Math.max(0.1, (now - s.startedAt) / 1000);
      }
    });
  }

  function renderStepTimeline(msg) {
    const steps = Array.isArray(msg?._steps) ? msg._steps : [];
    if (!steps.length) return "";
    const now = Date.now();
    const rows = steps.map((s) => {
      const sec = s.done ? (s.durationSec || 0.1) : Math.max(0, (now - s.startedAt) / 1000);
      return `
        <div class="step-row ${s.done ? "done" : "active"}">
          ${s.done
            ? `<span class="step-check">âœ“</span>`
            : `<span class="thinking-dots"><span></span><span></span><span></span></span>`}
          <span class="step-label">${esc(s.label)}</span>
          <span class="step-timer">${sec.toFixed(1)}s</span>
        </div>`;
    }).join("");
    return `<div class="step-timeline">${rows}</div>`;
  }

  function mountInlineChartJs(canvas, spec) {
    if (!canvas || !spec || typeof window.Chart !== "function") return;
    try {
      const isDark = document.documentElement.dataset.theme !== "light";
      const txtCol = isDark ? "#e2e8f0" : "#0f172a";
      const mutedCol = isDark ? "#94a3b8" : "#475569";
      const gridCol = isDark ? "rgba(148,163,184,0.14)" : "rgba(15,23,42,0.09)";
      const ctypeRaw = String(spec.chart_type || "bar").toLowerCase();
      const chartType = ctypeRaw === "grouped_bar" ? "bar" : (ctypeRaw === "area" ? "line" : (ctypeRaw === "donut" ? "doughnut" : ctypeRaw));
      const isRadial = chartType === "pie" || chartType === "doughnut";
      const dual = Boolean(spec.dual_axis) && !isRadial;
      const fmtWithUnit = (v, unit) => {
        const n = Number(v);
        const s = Number.isFinite(n) ? (Math.abs(n) >= 1000 ? n.toLocaleString(undefined, { maximumFractionDigits: 1 }) : n.toLocaleString(undefined, { maximumFractionDigits: 2 })) : String(v);
        if (!unit) return s;
        if (unit === "$") return `$${s}`;
        if (unit === "%" || unit === "Â°F" || unit === "Â°C") return `${s}${unit}`;
        return `${s} ${unit}`;
      };
      const datasets = (spec.series || []).map((ser, idx) => {
        const col = ser.color || ["#14b8a6", "#6366f1", "#f59e0b", "#ec4899", "#06b6d4", "#10b981"][idx % 6];
        const ds = {
          label: ser.name || `Series ${idx + 1}`,
          data: ser.values || [],
          borderColor: col,
          backgroundColor: isRadial
            ? ["#14b8a6", "#6366f1", "#f59e0b", "#ec4899", "#06b6d4", "#10b981"]
            : (ctypeRaw === "area" ? `${col}2e` : (chartType === "bar" ? `${col}cc` : col)),
          borderWidth: chartType === "line" ? 2.6 : 1.5,
          tension: 0.28,
          fill: ctypeRaw === "area",
          pointRadius: chartType === "line" ? 4 : 3,
          pointHoverRadius: 6,
          borderRadius: chartType === "bar" ? 6 : 0,
          _unit: ser.unit || "",
        };
        if (!isRadial) ds.yAxisID = (dual && ser.y_axis === "right") ? "y1" : "y";
        return ds;
      });
      const scales = isRadial ? {} : {
        x: { ticks: { color: mutedCol, font: { size: 11.5 } }, grid: { display: false } },
        y: {
          position: "left",
          ticks: { color: mutedCol, font: { size: 11 } },
          grid: { color: gridCol },
          title: spec.y_label ? { display: true, text: spec.y_label, color: dual ? (datasets[0]?.borderColor || mutedCol) : mutedCol, font: { size: 11, weight: "600" } } : { display: false },
        },
      };
      if (dual) {
        const rSer = (spec.series || []).find((s) => s.y_axis === "right");
        scales.y1 = {
          position: "right",
          grid: { drawOnChartArea: false },
          ticks: { color: rSer?.color || mutedCol, font: { size: 11 } },
          title: spec.y_label_right ? { display: true, text: spec.y_label_right, color: rSer?.color || mutedCol, font: { size: 11, weight: "600" } } : { display: false },
        };
      }
      new window.Chart(canvas.getContext("2d"), {
        type: chartType,
        data: { labels: spec.labels || [], datasets },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: "index", intersect: false },
          plugins: {
            title: { display: Boolean(spec.title), text: spec.title || "", color: txtCol, font: { size: 15, weight: "700" }, align: "start", padding: { bottom: spec.subtitle ? 2 : 10 } },
            subtitle: { display: Boolean(spec.subtitle), text: spec.subtitle || "", color: mutedCol, font: { size: 12 }, align: "start", padding: { bottom: 10 } },
            legend: { display: isRadial || datasets.length > 1, position: "top", align: "start", labels: { color: mutedCol, usePointStyle: true, boxWidth: 10, font: { size: 11.5 } } },
            tooltip: {
              callbacks: {
                label: (ctx) => `${ctx.dataset.label}: ${fmtWithUnit(ctx.parsed?.y ?? ctx.parsed, ctx.dataset._unit)}`,
              },
            },
          },
          scales,
        },
      });
    } catch (_e) {
      // Fallback SVG remains cleanly visible if Chart.js encounters an edge case
    }
  }

  function renderThinkingPill(label, elapsedSec) {
    const tStr = typeof elapsedSec === "number" ? `${elapsedSec.toFixed(1)}s` : "";
    return `
      <div class="thinking-indicator">
        <span class="thinking-dots"><span></span><span></span><span></span></span>
        <span class="thinking-label">${esc(label || "Pondering...")}</span>
        ${tStr ? `<span class="thinking-timer">${tStr}</span>` : ""}
      </div>
    `;
  }

  function renderMessageNode(msg) {
    const row = document.createElement("div");
    row.className = `msg-row ${msg.role}`;
    if (msg.id) row.dataset.msgId = msg.id;

    if (msg.role === "user") {
      row.innerHTML = `
        <div class="msg-bubble">${esc(msg.content).replace(/\n/g, "<br/>")}</div>
        <div class="msg-actions">
          <button type="button" class="msg-act-btn btn-copy-msg" data-copy-text="${esc(msg.content)}">Copy Prompt</button>
        </div>
      `;
      return row;
    }

    const isWorking = Boolean(msg._streaming);
    const { think, answer, inThink } = splitThink(msg.content, !isWorking);
    const meta = msg.meta || {};
    const statusLabel = msg._statusLabel || (inThink ? "Thinking deeply..." : "Pondering your question...");
    const elapsedSec = msg._startedAt ? Math.max(0, (Date.now() - msg._startedAt) / 1000) : null;
    const thinkDurStr = msg._thinkElapsed ? ` Â· ${msg._thinkElapsed.toFixed(1)}s` : "";
    const sandboxVerified = think.includes("Offline Math Sandbox verified");
    const citations = meta.citations || [];
    const webSources = meta.web_sources || [];
    const peerInsights = meta.peer_insights || [];
    const memoriesUsed = meta.memories_used || [];
    const totalSources = citations.length + webSources.length + peerInsights.length + memoriesUsed.length;

    const thinkHtml = (think && !isWorking)
      ? `<details class="think-box">
           <summary>
             <span>${sandboxVerified ? "âœ“ Verified by Offline Math Sandbox" : `Thought Process${thinkDurStr}`}</span>
             ${sandboxVerified ? `<span class="mini-pill pill-ok">Exact Python</span>` : ""}
           </summary>
           <div class="think-body">${esc(think)}</div>
         </details>`
      : "";

    let bodyHtml = "";
    const stepTimelineHtml = isWorking ? renderStepTimeline(msg) : "";
    if (answer) {
      bodyHtml = renderMarkdown(answer) + (isWorking && !msg._postStatus ? `<span class="streaming-cursor"></span>` : "");
      if (isWorking && msg._postStatus) {
        bodyHtml += stepTimelineHtml || renderThinkingPill(msg._postStatus, elapsedSec);
      }
    } else if (isWorking) {
      bodyHtml = stepTimelineHtml || renderThinkingPill(statusLabel, elapsedSec);
    }

    let sourcesHtml = "";
    if (totalSources > 0) {
      const items = [
        ...citations.map((c) => `<div class="source-chip"><strong>${esc(c.title || c.source || "Knowledge")}</strong> â€” ${esc((c.snippet || c.content || "").slice(0, 150))}</div>`),
        ...webSources.map((w) => `<div class="source-chip"><strong>Web: ${esc(w.title || w.url)}</strong> â€” ${esc((w.snippet || "").slice(0, 140))}</div>`),
        ...peerInsights.map((p) => `<div class="source-chip"><strong>Other AI (${esc(p.name || p.source)})</strong> â€” ${esc((p.content || "").slice(0, 180))}</div>`),
        ...memoriesUsed.map((m) => `<div class="source-chip"><strong>Memory</strong> â€” ${esc(m.content || m)}</div>`),
      ].join("");
      sourcesHtml = `<details class="sources-drawer"><summary>Sources &amp; Knowledge Used (${totalSources})</summary><div class="sources-list">${items}</div></details>`;
    }

    const name = state.config?.model?.assistant_name || "jelSI";
    const promptForFeedback = meta.prompt || "";
    const usedWebNoLocal = webSources.length > 0 && !meta.has_local_kpkg_hit;
    const webSourceUrls = webSources.map((w) => w.url).filter(Boolean).slice(0, 4).join("\n");
    const skillSug = meta.skill_pack_suggestion || null;
    const skillCardHtml = (!isWorking && skillSug && skillSug.topic)
      ? `<div class="skill-pack-card">
           <div>
             <strong>âœ¨ Build a permanent Knowledge Pack for "${esc(skillSug.pack_name || skillSug.topic)}"?</strong>
             <div class="muted-xs">jelSI can automatically research this topic, compile a signed offline <code>.kpkg</code>, learn it, and self-test mastery.</div>
           </div>
           <div class="skill-pack-card-actions">
             <button type="button" class="btn btn-primary btn-xs btn-chat-autobuild" data-topic="${esc(skillSug.topic)}" data-depth="standard">Build Quick Pack (4 Ch)</button>
             <button type="button" class="btn btn-secondary btn-xs btn-chat-autobuild" data-topic="${esc(skillSug.topic)}" data-depth="deep">Build Deep Expert (7 Ch)</button>
             <button type="button" class="btn btn-ghost btn-xs btn-chat-autobuild-open" data-topic="${esc(skillSug.topic)}">Customize in Knowledge Hub â†’</button>
           </div>
         </div>`
      : "";

    const docSug = meta.doc_output_suggestion || null;
    let docCardHtml = "";
    if (!isWorking && docSug && docSug.format) {
      const rawPrompt = String(promptForFeedback || "").trim();
      const wpTitleMatch = String(answer || "").match(/<whitepaper\s+title=["']([^"']{4,100})["']/i);
      const objMatch = rawPrompt.match(/<objective>\s*([\s\S]*?)\s*<\/objective>/i);
      let rawCleanTopic = (wpTitleMatch ? wpTitleMatch[1] : (objMatch ? objMatch[1] : rawPrompt.replace(/<\/?[a-z_][^>]*>/gi, " ")))
        .replace(/^(?:please\s+)?(?:generate|create|write|build|draft|prepare|export)\s+(?:a\s+|an\s+)?(?:\d+\s*[-]?\s*(?:page|slide)s?\s+)?(?:white\s*paper|whitepaper|document|report|presentation|slide\s*deck)?\s*(?:document)?\s*[,:\-]?\s*/i, "")
        .replace(/\s+/g, " ")
        .trim();
      if (rawCleanTopic.length > 90) rawCleanTopic = rawCleanTopic.slice(0, 90).replace(/\s+\S*$/, "");
      const cleanTopic = rawCleanTopic ? (rawCleanTopic[0].toUpperCase() + rawCleanTopic.slice(1)) : "Executive Document";
      const isErrAnswer = /^\[(?:Error|Stream error):/i.test(String(answer || "").trim());
      const refsPrior = /\b(?:that|this|above|previous|prior)\s+(?:data|table|forecast|info|numbers?|results?)\b/i.test(rawPrompt);
      let priorContext = "";
      if (isErrAnswer || refsPrior || String(answer || "").trim().length < 180) {
        const recentGood = (state.messages || [])
          .filter((m) => m.role === "assistant" && m.content && !/^\[(?:Error|Stream error):/i.test(String(m.content).trim()))
          .slice(-2)
          .map((m) => String(m.content).slice(0, 3500));
        if (recentGood.length) priorContext = `Conversation Data Context:\n${recentGood.join("\n\n")}`;
      }
      const combinedInstr = [
        rawPrompt ? `Original Prompt & Requirements:\n${rawPrompt.slice(0, 4000)}` : "",
        (!isErrAnswer && answer) ? `Drafted Content:\n${String(answer).slice(0, 8000)}` : "",
        priorContext,
      ].filter(Boolean).join("\n\n");
      docCardHtml = `<div class="doc-suggest-card">
           <div>
             <strong>ðŸ“Š Export as ${esc(docSug.label || docSug.format.toUpperCase())}?</strong>
             <div class="muted-xs">jelSI can compile a finalized, verified offline file with charts &amp; workflow diagrams right now.</div>
           </div>
           <div class="skill-pack-card-actions">
             <button type="button" class="btn btn-primary btn-xs btn-chat-studio-preview" data-fmt="${esc(docSug.format)}" data-topic="${esc(cleanTopic)}" data-instr="${esc(combinedInstr)}">ðŸ‘ï¸ Generate &amp; Preview</button>
             <button type="button" class="btn btn-ghost btn-xs btn-chat-studio-open" data-fmt="${esc(docSug.format)}" data-topic="${esc(cleanTopic)}" data-instr="${esc(combinedInstr)}">Customize in Studio â†’</button>
           </div>
         </div>`;
    }

    const cj = meta.collab_job || null;
    const collabCardHtml = (!isWorking && cj && cj.job_id)
      ? `<div class="collab-summary-card">
           <div class="row-between">
             <div>
               <strong>ðŸŒ jelMesh Collaborative Run Â· ðŸ‘‘ Leader: ${esc(cj.leader_name || "Leader")}</strong>
               ${cj.election?.tie_broken_randomly ? `<span class="mini-pill pill-warn" style="margin-left:6px;">2.5% Tie-Break</span>` : ""}
               <span class="mini-pill pill-ok" style="margin-left:6px;">${cj.verification?.verified_tasks ?? 0}/${cj.verification?.total_tasks ?? (cj.tasks || []).length} Verified</span>
             </div>
             <button type="button" class="btn btn-secondary btn-xs btn-view-collab-job" data-job-id="${esc(cj.job_id)}">Inspect Tasks &amp; Election</button>
           </div>
           <div class="mt-6">
             ${(cj.tasks || []).map((t) => `<span class="collab-task-chip">${t.verified ? "âœ“" : "â€¢"} ${esc(t.task_id)}: ${esc(t.assigned_node_name || "")}</span>`).join("")}
           </div>
         </div>`
      : "";

    const gd = meta.generated_deliverable || null;
    let inlineDocHtml = "";
    if (!isWorking && gd && gd.filename) {
      const fmtUpper = String(gd.format || "DOC").toUpperCase();
      const sizeKb = gd.size_bytes ? `${(gd.size_bytes / 1024).toFixed(1)} KB` : "";
      const metaLine = [gd.summary, sizeKb, "Saved in data/exports/"].filter(Boolean).join(" Â· ");
      const isSvg = Boolean(gd.preview_svg && (gd.format === "chart" || gd.format === "diagram"));
      const useInteractiveChart = Boolean(
        gd.format === "chart"
        && gd.chart_spec
        && gd.chart_spec.chart_type !== "kpi"
        && typeof window.Chart === "function"
      );
      const previewUrl = gd.preview_url || `/api/exports/${encodeURIComponent(gd.filename)}/preview`;
      inlineDocHtml = `<div class="inline-doc-card">
        <div class="inline-doc-head">
          <div class="inline-doc-title-wrap">
            <span class="mini-pill pill-accent">${esc(fmtUpper)}</span>
            <strong>${esc(gd.title || gd.filename)}</strong>
            <span class="muted-xs">${esc(metaLine)}</span>
          </div>
          <div class="inline-doc-actions">
            <button type="button" class="btn btn-primary btn-xs btn-view-export" data-filename="${esc(gd.filename)}">ðŸ” Expand &amp; Revise</button>
            <button type="button" class="btn btn-ghost btn-xs btn-open-native-export" data-filename="${esc(gd.filename)}">Open App</button>
            <a class="btn btn-secondary btn-xs" href="${esc(gd.download_url || `/api/exports/${gd.filename}`)}" download="${esc(gd.filename)}">Download ${esc(fmtUpper)}</a>
            ${gd.png_download_url ? `<a class="btn btn-secondary btn-xs" href="${esc(gd.png_download_url)}" download>PNG</a>` : ""}
            <button type="button" class="btn btn-ghost btn-xs btn-toggle-inline-preview">Hide Preview</button>
          </div>
        </div>
        <div class="inline-doc-body">
          ${useInteractiveChart
            ? `<div class="inline-doc-chart-wrap"><canvas class="inline-doc-chart-canvas"></canvas></div>`
            : (isSvg
              ? `<div class="inline-doc-svg">${gd.preview_svg}</div>`
              : `<iframe class="inline-doc-frame" src="${esc(previewUrl)}" title="${esc(gd.title || gd.filename)}" loading="lazy"></iframe>`)}
        </div>
      </div>`;
    }

    const sd = meta.studio_deliverable || null;
    let studioCardHtml = "";
    if (!isWorking && sd && sd.filename) {
      const sMeta = sd.meta || {};
      const sStats = [];
      if (sMeta.slides) sStats.push(`${sMeta.slides} slides`);
      if (sMeta.pages) sStats.push(`${sMeta.pages} pages`);
      if (sMeta.sections) sStats.push(`${sMeta.sections} sections`);
      if (sMeta.sheets) sStats.push(`${sMeta.sheets} sheets`);
      if (sMeta.tables) sStats.push(`${sMeta.tables} tables`);
      if (sMeta.charts) sStats.push(`${sMeta.charts} charts`);
      if (sMeta.diagrams) sStats.push(`${sMeta.diagrams} diagrams`);
      if (sMeta.visual_qa_passed === true) sStats.push("Visual QA âœ“");
      if (sd.size_kb) sStats.push(`${sd.size_kb} KB`);
      studioCardHtml = `<div class="doc-suggest-card">
           <div>
             <strong>ðŸ“„ Verified Deliverable: ${esc(sd.filename)}</strong>
             <div class="muted-xs">${esc(sStats.join(" Â· "))} Â· Saved locally in <code>data/exports/</code></div>
           </div>
           <div class="skill-pack-card-actions">
             <button type="button" class="btn btn-primary btn-xs btn-view-export" data-filename="${esc(sd.filename)}">View</button>
             <button type="button" class="btn btn-ghost btn-xs btn-open-native-export" data-filename="${esc(sd.filename)}">Open App</button>
             <a class="btn btn-secondary btn-xs" href="${esc(sd.download_url || `/api/exports/${sd.filename}`)}" download="${esc(sd.filename)}">Download ${esc(String(sd.format || "").toUpperCase())}</a>
             ${sd.png_download_url ? `<a class="btn btn-secondary btn-xs" href="${esc(sd.png_download_url)}" download>Download PNG</a>` : ""}
             <button type="button" class="btn btn-ghost btn-xs btn-chat-studio-open" data-fmt="${esc(sd.format || "docx")}" data-topic="${esc(sd.topic || sd.title || "")}" data-instr="${esc(sd.instructions || "")}">Re-open in Studio</button>
           </div>
         </div>`;
    }

    row.innerHTML = `
      <div class="msg-bubble">
        <div class="msg-header">
          <img src="/static/favicon.svg" alt="jelSI" class="msg-avatar" />
          <span class="msg-author">${esc(name)}</span>
          ${isWorking ? `<span class="mini-pill pill-accent">Working</span>` : ""}
          ${meta.model ? `<span class="muted-xs">Â· ${esc(String(meta.model).replace(/\.gguf$/i, ""))}</span>` : ""}
        </div>
        ${thinkHtml}
        <div class="msg-content">${bodyHtml}</div>
        ${sourcesHtml}
        ${collabCardHtml}
        ${inlineDocHtml}
        ${studioCardHtml}
        ${docCardHtml}
        ${skillCardHtml}
      </div>
      ${isWorking ? "" : `
      <div class="msg-actions">
        <button type="button" class="msg-act-btn btn-copy-msg" data-copy-text="${esc(answer || msg.content)}">Copy</button>
        ${promptForFeedback ? `<button type="button" class="msg-act-btn btn-copy-msg" data-copy-text="${esc(promptForFeedback)}">Copy Prompt</button>` : ""}
        <button type="button" class="msg-act-btn btn-speak-msg" data-speak-text="${esc((answer || msg.content).slice(0, 3500))}" title="Read aloud offline (native Web Speech TTS)">ðŸ”Š Speak</button>
        ${/```(?:html|svg|mermaid)\b|<svg[\s>]|<!doctype\s+html/i.test(answer || msg.content) ? `<button type="button" class="msg-act-btn btn-preview-artifact" data-raw-content="${esc(answer || msg.content)}" title="Open live side preview pane">ðŸ‘ Preview</button>` : ""}
        <button type="button" class="msg-act-btn btn-fb-up" data-prompt="${esc(promptForFeedback)}" data-resp="${esc(answer || msg.content)}" title="Helpful â€” teaches jelSI to keep doing this">ðŸ‘ Good</button>
        <button type="button" class="msg-act-btn btn-fb-down" data-prompt="${esc(promptForFeedback)}" data-resp="${esc(answer || msg.content)}" title="Teach jelSI a better answer">ðŸ‘Ž Improve</button>
        <button type="button" class="msg-act-btn btn-save-to-pack ${usedWebNoLocal ? "btn-save-web-highlight" : ""}" data-prompt="${esc(promptForFeedback)}" data-resp="${esc(answer || msg.content)}" data-web-urls="${esc(webSourceUrls)}" title="Save this answer permanently into an existing or new offline .kpkg Knowledge Pack">${usedWebNoLocal ? "âœ¨ Save Web Answer to Pack" : "ðŸ“¦ Save to Pack"}</button>
      </div>`}
    `;
    if (!isWorking && gd && gd.chart_spec) {
      const cv = row.querySelector(".inline-doc-chart-canvas");
      if (cv) requestAnimationFrame(() => mountInlineChartJs(cv, gd.chart_spec));
    }
    return row;
  }

  function renderChatThread() {
    const container = $("#chat-messages");
    if (!container) return;
    const chatTabEl = $("#tab-chat");
    if (!state.messages.length) {
      if (chatTabEl) chatTabEl.classList.add("is-empty-chat");
      container.innerHTML = "";
      const hero = document.createElement("div");
      hero.id = "welcome-hero";
      hero.className = "welcome-hero";
      hero.innerHTML = window.__welcomeHeroHTML || "";
      container.appendChild(hero);
      const greetEl = $("#welcome-greeting", hero);
      if (greetEl) {
        const hr = new Date().getHours();
        greetEl.textContent = hr < 12 ? "Good morning â€” what shall we explore?" : (hr < 18 ? "What can I help you build today?" : "Good evening â€” what are we working on?");
      }
      updateKpkgBadges();
      bindHeroActions();
      return;
    }
    if (chatTabEl) chatTabEl.classList.remove("is-empty-chat");
    container.innerHTML = "";
    state.messages.forEach((m) => container.appendChild(renderMessageNode(m)));
    container.scrollTop = container.scrollHeight;
  }

  function updateTokenMeter(stats, ctxLimit) {
    const limit = ctxLimit || state.config?.hardware?.context_length || 4096;
    const used = stats?.last_turn_tokens || 0;
    const total = stats?.total_tokens || 0;
    const pct = Math.min(100, Math.round((used / Math.max(1, limit)) * 100));
    if ($("#chat-token-text")) $("#chat-token-text").textContent = `${used.toLocaleString()} / ${(limit / 1000).toFixed(0)}k`;
    if ($("#chat-token-total")) $("#chat-token-total").textContent = `${total.toLocaleString()} total`;
    if ($("#chat-token-bar")) $("#chat-token-bar").style.width = `${pct}%`;
  }

  /* ==================== CONVERSATIONS ==================== */
  function renderConversations() {
    const host = $("#conv-list");
    if (!host) return;
    const q = ($("#conv-search")?.value || "").trim().toLowerCase();
    const list = state.conversations.filter((c) => !q || (c.title || "").toLowerCase().includes(q));
    if ($("#conv-count")) $("#conv-count").textContent = String(state.conversations.length);
    if (!list.length) {
      host.innerHTML = `<div class="muted-xs" style="padding:10px 8px;">${q ? "No matching chats" : "No chats yet â€” say hi!"}</div>`;
      return;
    }

    const now = new Date();
    const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const startYesterday = startToday - 86400000;
    const groups = { Today: [], Yesterday: [], Earlier: [] };
    list.forEach((c) => {
      const ts = Date.parse(c.updated_at || c.created_at || "") || 0;
      if (ts >= startToday) groups.Today.push(c);
      else if (ts >= startYesterday) groups.Yesterday.push(c);
      else groups.Earlier.push(c);
    });

    let html = "";
    for (const [label, items] of Object.entries(groups)) {
      if (!items.length) continue;
      html += `<div class="conv-group-label">${label}</div>`;
      html += items.map((c) => `
        <div class="conv-item ${c.id === state.activeConvId ? "active" : ""}" data-conv-id="${c.id}">
          <span class="conv-item-title">${esc(c.title || "New Chat")}</span>
          <button type="button" class="conv-del-btn" data-del-conv="${c.id}" title="Delete chat">âœ•</button>
        </div>
      `).join("");
    }
    host.innerHTML = html;
  }

  async function loadConversations() {
    try {
      const res = await api("/api/conversations");
      state.conversations = res.conversations || [];
      renderConversations();
    } catch (_) {}
  }

  function formatBytesShort(bytes) {
    const n = Number(bytes || 0);
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  }

  function renderConvAttachments() {
    const bar = $("#chat-attachments-bar");
    const lbl = $("#chat-attach-label");
    const btn = $("#btn-chat-attach");
    const list = state.attachments || [];
    if (lbl) lbl.textContent = list.length ? `Files Â· ${list.length}` : "Add File";
    if (btn) btn.classList.toggle("active", list.length > 0);
    if (!bar) return;
    if (!list.length) {
      bar.classList.add("hidden");
      bar.innerHTML = "";
      return;
    }
    bar.classList.remove("hidden");
    bar.innerHTML = list.map((a) => {
      const thumb = (a.is_image && a.preview_url)
        ? `<img class="attach-thumb" src="${esc(a.preview_url)}" alt="${esc(a.filename)}" title="Click to view full image" onclick="window.open('${esc(a.preview_url)}', '_blank')" />`
        : `<span>ðŸ“„</span>`;
      return `
      <span class="chat-attach-chip" title="Attached to this conversation only (${esc(a.char_count || 0)} chars extracted)">
        ${thumb}
        <span class="attach-name">${esc(a.filename)}</span>
        <span class="attach-size">${esc(formatBytesShort(a.size_bytes || a.char_count))}</span>
        <button type="button" class="btn-remove-attach" data-attach-id="${a.id}" title="Remove from this chat">âœ•</button>
      </span>
    `;
    }).join("");
  }

  async function attachFilesToConversation(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    for (const file of files) {
      // .kpkg files still import directly as Knowledge Packs!
      if (file.name.toLowerCase().endsWith(".kpkg")) {
        await uploadKpkgFile(file);
        continue;
      }
      try {
        if (!state.activeConvId) {
          const conv = await api("/api/conversations", { method: "POST", body: { title: `Chat: ${file.name.slice(0, 44)}` } });
          state.activeConvId = conv.id;
          await loadConversations();
        }
        const fd = new FormData();
        fd.append("file", file);
        const res = await api(`/api/conversations/${state.activeConvId}/attachments`, { method: "POST", body: fd });
        state.attachments = res.attachments || [];
        renderConvAttachments();
        toast(`Attached "${file.name}" to this chat only (not added to global training)`, "ok");
      } catch (e) {
        toast(e.message, "err");
      }
    }
  }

  async function loadMcpServers() {
    try {
      const res = await api("/api/mcp/servers");
      state.mcpServers = res.servers || [];
      renderMcpServers();
    } catch (_) {}
  }

  function renderMcpServers() {
    const host = $("#mcp-servers-list");
    if (!host) return;
    const list = state.mcpServers || [];
    if (!list.length) {
      host.innerHTML = `<div class="empty-state">No MCP servers configured yet. Add a local stdio or HTTP MCP server above.</div>`;
      return;
    }
    host.innerHTML = list.map((s) => `
      <div class="list-row">
        <div class="list-row-body">
          <div class="list-row-title">
            <span>${esc(s.name)}</span>
            <span class="mini-pill pill-accent">${esc(s.transport)}</span>
            ${s.tool_count > 0 ? `<span class="mini-pill pill-ok">${s.tool_count} tools</span>` : ""}
          </div>
          <div class="list-row-sub">${esc(s.transport === "http" ? s.url : `${s.command} ${(s.args || []).join(" ")}`)}</div>
        </div>
        <div class="list-row-actions">
          <button type="button" class="btn btn-secondary btn-xs btn-mcp-test" data-mcp-id="${esc(s.id)}">Test</button>
          <button type="button" class="btn btn-ghost btn-xs btn-mcp-del" data-mcp-id="${esc(s.id)}">Remove</button>
        </div>
      </div>
    `).join("");
  }

  async function selectConversation(convId) {
    state.activeConvId = convId;
    renderConversations();
    switchTab("chat");
    try {
      const res = await api(`/api/conversations/${convId}/messages`);
      state.messages = res.messages || [];
      state.attachments = res.attachments || [];
      renderConvAttachments();
      renderChatThread();
      updateTokenMeter(res.token_stats, res.context_limit);
    } catch (e) {
      toast(e.message, "err");
    }
  }

  function startNewChat() {
    state.activeConvId = null;
    state.messages = [];
    state.attachments = [];
    renderConvAttachments();
    renderConversations();
    renderChatThread();
    updateTokenMeter({ last_turn_tokens: 0, total_tokens: 0 }, state.config?.hardware?.context_length);
    switchTab("chat");
    $("#chat-input")?.focus();
  }

  /* ==================== STREAMING CHAT ==================== */
  async function sendChatMessage(overridePrompt = null) {
    if (state.streaming) return;
    const input = $("#chat-input");
    const prompt = (overridePrompt !== null ? overridePrompt : (input?.value || "")).trim();
    if (!prompt) return;

    closeAllPopovers();
    switchTab("chat");
    if (input && overridePrompt === null) {
      input.value = "";
      input.style.height = "auto";
    }

    const useWeb = Boolean($("#chk-use-web")?.checked);
    const deepThink = Boolean($("#chk-deep-think")?.checked);
    const consult = Array.from(state.selectedConnectors);
    const backend = $("#chat-backend-select")?.value || undefined;

    // Optimistic UI
    if (!state.messages.length) $("#chat-messages").innerHTML = "";
    const userMsg = { role: "user", content: prompt };
    state.messages.push(userMsg);
    $("#chat-messages").appendChild(renderMessageNode(userMsg));

    const asstMsg = {
      role: "assistant",
      content: "",
      _streaming: true,
      _startedAt: Date.now(),
      _statusLabel: deepThink ? "Thinking deeply step-by-step..." : "Analyzing request...",
      _postStatus: "",
      _thinkElapsed: 0,
      _steps: [{ label: deepThink ? "Starting deep reasoning..." : "Analyzing request...", startedAt: Date.now(), done: false, durationSec: 0 }],
      meta: { prompt, citations: [], web_sources: [], peer_insights: [], memories_used: [] },
    };
    state.messages.push(asstMsg);
    const container = $("#chat-messages");
    container.appendChild(renderMessageNode(asstMsg));
    container.scrollTop = container.scrollHeight;

    state.streaming = true;
    state.abortController = new AbortController();
    $("#btn-send").disabled = true;
    $("#btn-stop").classList.remove("hidden");

    const rerenderLive = () => {
      const fresh = renderMessageNode(asstMsg);
      container.lastElementChild?.replaceWith(fresh);
      container.scrollTop = container.scrollHeight;
    };

    // Phase-aware rotating status phrases so longer steps feel visibly alive rather than stuck
    const _PHASE_PHRASES = {
      pondering: [
        "Pondering your question...",
        "Working on your problem...",
        "Putting the pieces together...",
        "Structuring the clearest answer...",
        "Double-checking the details...",
        "Refining the response...",
      ],
      thinking: [
        "Thinking deeply step-by-step...",
        "Working through the reasoning...",
        "Evaluating the key angles...",
        "Checking logic & edge cases...",
        "Synthesizing the best approach...",
        "Organizing the final answer...",
      ],
      grounding: [
        "Checking Knowledge Packs & files...",
        "Scanning verified local sources...",
        "Pulling the strongest evidence...",
        "Cross-referencing relevant passages...",
      ],
      web: [
        "Searching the live web & checking Knowledge Packs...",
        "Gathering verified web sources...",
        "Cross-checking live results...",
        "Filtering for authoritative data...",
      ],
      sandbox: [
        "Verifying math & data in Offline Sandbox...",
        "Crunching the exact numbers...",
        "Double-checking the calculation...",
      ],
      doc_build: [
        "Drafting structured document layout...",
        "Formatting charts & tables...",
        "Polishing visual presentation...",
        "Finalizing export artifact...",
      ],
      repair: [
        "Running local verification check...",
        "Polishing syntax & formatting...",
        "Confirming clean output...",
      ],
    };

    const _pickRotatingLabel = (baseLabel, phase, startedMs) => {
      const elapsedMs = Math.max(0, Date.now() - (startedMs || Date.now()));
      const stepIdx = Math.floor(elapsedMs / 4200);
      if (stepIdx <= 0) return baseLabel;
      const pool = _PHASE_PHRASES[phase] || _PHASE_PHRASES.pondering;
      const variants = [baseLabel, ...pool.filter((p) => p !== baseLabel)];
      return variants[stepIdx % variants.length];
    };

    // Smoothly tick the elapsed timer and rotate status phrases while working
    const timerHandle = setInterval(() => {
      if (!asstMsg._streaming) return;
      const phase = asstMsg._statusPhase || "pondering";
      const phaseStart = asstMsg._phaseChangedAt || asstMsg._startedAt || Date.now();
      const baseLbl = asstMsg._statusLabel || "Pondering your question...";
      const el = container.lastElementChild?.querySelector(".thinking-timer");
      const lblEl = container.lastElementChild?.querySelector(".thinking-label");
      if (lblEl && asstMsg._startedAt) {
        lblEl.textContent = _pickRotatingLabel(baseLbl, phase, phaseStart);
      }
      if (el && asstMsg._startedAt) {
        el.textContent = `${((Date.now() - asstMsg._startedAt) / 1000).toFixed(1)}s`;
      } else if (splitThink(asstMsg.content).inThink) {
        const sumSpan = container.lastElementChild?.querySelector(".think-box summary span:nth-child(2)");
        if (sumSpan && asstMsg._startedAt) {
          const rot = _pickRotatingLabel("Thinking deeply...", "thinking", phaseStart).replace(/\.+$/, "");
          sumSpan.textContent = `${rot}... (${((Date.now() - asstMsg._startedAt) / 1000).toFixed(1)}s)`;
        }
      }
    }, 120);

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.abortController.signal,
        body: JSON.stringify({
          conv_id: state.activeConvId,
          message: prompt,
          use_web: useWeb,
          deep_think: deepThink,
          consult_connectors: consult,
          backend,
        }),
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`Chat failed (${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      let currentEvent = "message";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";

        for (const rawLine of lines) {
          const line = rawLine.trimEnd();
          if (line.startsWith("event:")) {
            currentEvent = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            const payloadStr = line.slice(5).trim();
            if (!payloadStr) continue;
            let payload;
            try { payload = JSON.parse(payloadStr); } catch (_) { continue; }

            if (currentEvent === "status") {
              const lbl = payload.label || "Working...";
              asstMsg._statusPhase = payload.phase || asstMsg._statusPhase || "pondering";
              asstMsg._phaseChangedAt = Date.now();
              advanceMsgStep(asstMsg, lbl);
              if (splitThink(asstMsg.content).answer) {
                asstMsg._postStatus = lbl;
              } else {
                asstMsg._statusLabel = lbl;
              }
              rerenderLive();
            } else if (currentEvent === "start") {
              if (payload.conv_id) state.activeConvId = payload.conv_id;
              asstMsg.meta.citations = payload.citations || [];
              asstMsg.meta.web_sources = payload.web_sources || [];
              asstMsg.meta.peer_insights = payload.peer_insights || [];
              asstMsg.meta.memories_used = payload.memories_used || [];
              asstMsg.meta.skill_pack_suggestion = payload.skill_pack_suggestion || null;
              asstMsg.meta.doc_output_suggestion = payload.doc_output_suggestion || null;
              asstMsg.meta.has_local_kpkg_hit = Boolean(payload.has_local_kpkg_hit);
              const srcCnt = (asstMsg.meta.citations || []).length + (asstMsg.meta.web_sources || []).length;
              if (!asstMsg.content) {
                const nextLbl = srcCnt > 0
                  ? `Drafting response from ${srcCnt} verified source${srcCnt === 1 ? "" : "s"}...`
                  : "Drafting response...";
                advanceMsgStep(asstMsg, nextLbl);
                asstMsg._statusLabel = nextLbl;
                rerenderLive();
              }
            } else if (currentEvent === "delta") {
              const wasInThink = splitThink(asstMsg.content).inThink;
              asstMsg.content += payload.text || "";
              const nowParts = splitThink(asstMsg.content);
              if (wasInThink && !nowParts.inThink && !asstMsg._thinkElapsed) {
                asstMsg._thinkElapsed = Math.max(0.1, (Date.now() - asstMsg._startedAt) / 1000);
                advanceMsgStep(asstMsg, "Writing final answer...");
              }
              if (nowParts.answer) asstMsg._postStatus = "";
              rerenderLive();
            } else if (currentEvent === "done") {
              finishMsgSteps(asstMsg);
              asstMsg._streaming = false;
              asstMsg._postStatus = "";
              if (payload.assistant_message) {
                asstMsg.id = payload.assistant_message.id;
                asstMsg.content = payload.assistant_message.content || asstMsg.content;
                asstMsg.meta = { ...asstMsg.meta, ...(payload.assistant_message.meta || {}), prompt };
              }
              rerenderLive();
              if (payload.token_stats) updateTokenMeter(payload.token_stats, payload.context_limit);
              loadConversations();
              loadHealth();
            } else if (currentEvent === "error") {
              asstMsg._streaming = false;
              asstMsg._postStatus = "";
              asstMsg.content += `\n\n[Error: ${payload.error || "Unknown error"}]`;
              rerenderLive();
            }
          }
        }
      }
    } catch (err) {
      asstMsg._streaming = false;
      asstMsg._postStatus = "";
      if (err.name === "AbortError") {
        rerenderLive();
        toast("Stopped generation");
      } else {
        asstMsg.content = asstMsg.content || `[Error: ${err.message}]`;
        rerenderLive();
        toast(err.message, "err");
      }
    } finally {
      clearInterval(timerHandle);
      asstMsg._streaming = false;
      asstMsg._postStatus = "";
      state.streaming = false;
      state.abortController = null;
      $("#btn-send").disabled = false;
      $("#btn-stop").classList.add("hidden");
    }
  }

  /* ==================== COMMAND PALETTE (Ctrl+K) ==================== */
  function openCmdk() {
    openModal("modal-cmdk");
    const inp = $("#cmdk-input");
    if (inp) { inp.value = ""; inp.focus(); }
    renderCmdk("");
  }

  function renderCmdk(query) {
    const q = (query || "").trim().toLowerCase();
    const baseActions = [
      { label: "New Chat", sub: "Start a fresh conversation", run: () => startNewChat() },
      { label: "Open Collaborate (jelMesh)", sub: "Live NodeMap, connected devices, & shared mesh projects", run: () => switchTab("collaborate") },
      { label: "Open Connect", sub: "Link email, cloud storage, AI models, news/weather feeds, & SOAR tools", run: () => switchTab("connect") },
      { label: "Create Document, Deck or Chart", sub: "Build .pptx, .docx, .xlsx, .pdf, charts & diagrams locally", run: () => openDocStudioModal("pptx") },
      { label: "Open Cultivate", sub: "Teach jelSI new topics, inspect, refresh, or import .kpkg packs", run: () => switchTab("knowledge") },
      { label: "Other AIs (Multi-LLM)", sub: "Connect Ollama, LM Studio, ChatGPT, or Gemini", run: () => switchTab("share") },
      { label: "Switch AI Models", sub: "Manage or download local GGUF models", run: () => switchTab("models") },
      { label: "Settings & Safety", sub: "Privacy, guardrails, math sandbox, and speed", run: () => switchTab("settings") },
      { label: "Toggle Offline / Online Mode", sub: "Switch network privacy immediately", run: () => setNetworkMode(!state.config?.internet?.enabled) },
      { label: "Switch Everyday / Pro View", sub: "Toggle between calm Everyday and full Pro Studio", run: () => applyUiMode(document.documentElement.dataset.uiMode === "advanced" ? "simple" : "advanced", true) },
      { label: "Toggle Dark / Light Theme", sub: "Change visual appearance", run: () => toggleTheme() },
      { label: "Open Quick Guide & Shortcuts", sub: "How to get the most out of jelSI", run: () => openModal("modal-help") },
    ];
    const packActions = state.kpkgs.map((p) => {
      const topic = (p.trigger_keywords || [])[0] || p.name || p.filename;
      return {
        label: `Ask Pack: ${p.name || p.filename}`,
        sub: "Active Knowledge Pack Â· Ready in Chat",
        run: () => {
          switchTab("chat");
          const inp = $("#chat-input");
          if (inp) { inp.value = `Using ${p.name || p.filename}, explain ${topic}.`; inp.focus(); }
        },
      };
    });
    const chatActions = state.conversations.slice(0, 8).map((c) => ({
      label: `Chat: ${c.title || "Untitled"}`,
      sub: "Jump to recent conversation",
      run: () => selectConversation(c.id),
    }));

    const all = [...baseActions, ...packActions, ...chatActions];
    state.cmdkItems = all.filter((it) => !q || it.label.toLowerCase().includes(q) || it.sub.toLowerCase().includes(q)).slice(0, 12);
    state.cmdkIndex = 0;

    const host = $("#cmdk-list");
    if (!host) return;
    host.innerHTML = state.cmdkItems.length
      ? state.cmdkItems.map((it, idx) => `
          <button type="button" class="cmdk-item ${idx === 0 ? "active" : ""}" data-cmdk-idx="${idx}">
            <span>${esc(it.label)}</span>
            <span class="cmdk-item-sub">${esc(it.sub)}</span>
          </button>
        `).join("")
      : `<div class="empty-state">No matching actions</div>`;
  }

  function toggleTheme() {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    api("/api/config", { method: "POST", body: { app: { theme: next } } }).catch(() => {});
  }

  /* ==================== HERO & GLOBAL EVENT BINDINGS ==================== */
  function bindHeroActions() {
    const bindOnce = (el, fn) => {
      if (!el || el.dataset.heroBound === "1") return;
      el.dataset.heroBound = "1";
      el.addEventListener("click", fn);
    };
    bindOnce($("#hero-card-packs"), () => switchTab("knowledge"));
    bindOnce($("#hero-card-attach"), () => $("#chat-attach-input")?.click());
    bindOnce($("#hero-card-share"), () => switchTab("collaborate"));
    bindOnce($("#hero-card-create-doc"), () => openDocStudioModal("pptx"));
    $$("[data-prompt]", $("#hero-below-composer") || $("#welcome-hero") || document).forEach((el) => {
      bindOnce(el, () => sendChatMessage(el.dataset.prompt));
    });
  }

  function bindAllEvents() {
    // Capture welcome hero HTML template so New Chat restores it cleanly
    const heroEl = $("#welcome-hero");
    if (heroEl) window.__welcomeHeroHTML = heroEl.innerHTML;
    bindHeroActions();

    // Primary nav
    $$(".nav-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
    $$("[data-jump-tab]").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.jumpTab)));

    // Subtabs
    $$(".tab-panel").forEach((panel) => {
      $$(".subtab-btn", panel).forEach((b) => b.addEventListener("click", () => switchSubtab(panel, b.dataset.subtab)));
    });

    // Sidebar collapse / expand
    $("#btn-sidebar-collapse")?.addEventListener("click", () => document.body.classList.add("sidebar-collapsed"));
    $$(".btn-expand-sidebar").forEach((b) => b.addEventListener("click", () => document.body.classList.remove("sidebar-collapsed")));

    // Footer & topbar controls
    $("#btn-new-chat")?.addEventListener("click", startNewChat);
    $("#btn-net-offline")?.addEventListener("click", () => setNetworkMode(false));
    $("#btn-net-online")?.addEventListener("click", () => setNetworkMode(true));
    $("#btn-mode-simple")?.addEventListener("click", () => applyUiMode("simple", true));
    $("#btn-mode-advanced")?.addEventListener("click", () => applyUiMode("advanced", true));
    $("#btn-theme-toggle")?.addEventListener("click", toggleTheme);
    $("#btn-help-open")?.addEventListener("click", () => openModal("modal-help"));
    $("#btn-cmdk-open")?.addEventListener("click", openCmdk);
    $("#btn-engine-status-pill")?.addEventListener("click", toggleEngine);
    $("#btn-engine-toggle")?.addEventListener("click", toggleEngine);
    $("#btn-models-engine-toggle")?.addEventListener("click", toggleEngine);
    $("#btn-run-runtime-setup")?.addEventListener("click", startRuntimeSetup);

    // Conversations search & delegation
    $("#conv-search")?.addEventListener("input", renderConversations);
    $("#conv-list")?.addEventListener("click", async (e) => {
      const del = e.target.closest("[data-del-conv]");
      if (del) {
        e.stopPropagation();
        const id = Number(del.dataset.delConv);
        await api(`/api/conversations/${id}`, { method: "DELETE" });
        if (state.activeConvId === id) startNewChat();
        await loadConversations();
        return;
      }
      const item = e.target.closest("[data-conv-id]");
      if (item) selectConversation(Number(item.dataset.convId));
    });

    // Chat header popovers & controls
    $("#btn-model-pill")?.addEventListener("click", (e) => {
      e.stopPropagation();
      const pop = $("#model-quick-popover");
      const wasHidden = pop.classList.contains("hidden");
      closeAllPopovers();
      if (wasHidden) { loadModels(); pop.classList.remove("hidden"); }
    });
    $("#btn-composer-ais")?.addEventListener("click", (e) => {
      e.stopPropagation();
      const pop = $("#composer-ais-popover");
      const wasHidden = pop.classList.contains("hidden");
      closeAllPopovers();
      if (wasHidden) { renderComposerAisPopover(); pop.classList.remove("hidden"); }
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest(".popover, .composer-popover, #btn-model-pill, #btn-composer-ais")) {
        closeAllPopovers();
      }
    });

    $("#btn-compact-chat")?.addEventListener("click", async () => {
      if (!state.activeConvId) return toast("Start a conversation first");
      try {
        const res = await api(`/api/conversations/${state.activeConvId}/compact`, { method: "POST" });
        state.messages = res.messages || state.messages;
        renderChatThread();
        updateTokenMeter(res.token_stats, res.context_limit);
        toast("Compacted older messages to save context space!", "ok");
      } catch (e) { toast(e.message, "err"); }
    });

    $("#chat-backend-select")?.addEventListener("change", async (e) => {
      try {
        state.config = await api("/api/config", { method: "POST", body: { model: { active_backend: e.target.value } } });
        toast(`Switched backend to ${e.target.value === "micro_llm" ? "jelNet-v2" : "Local GGUF"}`, "ok");
      } catch (err) { toast(err.message, "err"); }
    });

    // Composer input & send + UC Berkeley Radix-style debounced predictive pre-warm
    const chatInput = $("#chat-input");
    let prewarmTimer = null;
    let lastPrewarmKey = "";
    chatInput?.addEventListener("input", () => {
      chatInput.style.height = "auto";
      chatInput.style.height = Math.min(160, chatInput.scrollHeight) + "px";
      if (prewarmTimer) clearTimeout(prewarmTimer);
      if (state.isStreaming || state.config?.hardware?.predictive_prewarm_enabled === false) return;
      const draft = (chatInput.value || "").trim();
      if (draft.length < 16) return;
      prewarmTimer = setTimeout(() => {
        if (state.isStreaming) return;
        const curDraft = (chatInput.value || "").trim();
        if (curDraft.length < 16) return;
        const key = `${state.activeConvId || 0}:${curDraft.slice(0, 64)}`;
        if (key === lastPrewarmKey) return;
        lastPrewarmKey = key;
        api("/api/chat/prewarm", {
          method: "POST",
          body: { conv_id: state.activeConvId || null, draft_text: curDraft },
        }).catch(() => {});
      }, 650);
    });
    chatInput?.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (prewarmTimer) { clearTimeout(prewarmTimer); prewarmTimer = null; }
        sendChatMessage();
      }
    });
    $("#btn-send")?.addEventListener("click", () => {
      if (prewarmTimer) { clearTimeout(prewarmTimer); prewarmTimer = null; }
      sendChatMessage();
    });
    $("#btn-stop")?.addEventListener("click", () => state.abortController?.abort());

    // Web Search check helper when Offline
    $("#chk-use-web")?.addEventListener("change", async (e) => {
      if (e.target.checked && !state.config?.internet?.enabled) {
        await setNetworkMode(true);
      }
    });

    // Chat file attach & drag-drop (scoped ONLY to active conversation, NOT global Grounding/Training!)
    $("#btn-chat-attach")?.addEventListener("click", () => $("#chat-attach-input")?.click());
    $("#chat-attach-input")?.addEventListener("change", (e) => {
      attachFilesToConversation(e.target.files);
      e.target.value = "";
    });
    $("#chat-attachments-bar")?.addEventListener("click", async (e) => {
      const btn = e.target.closest(".btn-remove-attach");
      if (!btn || !state.activeConvId) return;
      try {
        const res = await api(`/api/conversations/${state.activeConvId}/attachments/${btn.dataset.attachId}`, { method: "DELETE" });
        state.attachments = res.attachments || [];
        renderConvAttachments();
        toast("Removed file from this chat", "ok");
      } catch (err) { toast(err.message, "err"); }
    });

    const chatTab = $("#tab-chat");
    const dropOverlay = $("#chat-drop-overlay");
    let dragCounter = 0;
    chatTab?.addEventListener("dragenter", (e) => { e.preventDefault(); dragCounter++; dropOverlay?.classList.remove("hidden"); });
    chatTab?.addEventListener("dragleave", () => { dragCounter = Math.max(0, dragCounter - 1); if (!dragCounter) dropOverlay?.classList.add("hidden"); });
    chatTab?.addEventListener("dragover", (e) => e.preventDefault());
    chatTab?.addEventListener("drop", (e) => {
      e.preventDefault();
      dragCounter = 0;
      dropOverlay?.classList.add("hidden");
      if (e.dataTransfer?.files?.length) attachFilesToConversation(e.dataTransfer.files);
    });

    // Delegated chat message actions (Copy, Code Copy, Feedback)
    $("#chat-messages")?.addEventListener("click", async (e) => {
      const codeBtn = e.target.closest(".code-copy-btn");
      if (codeBtn) { copyText(codeBtn.dataset.code, "Code copied!"); return; }
      const copyBtn = e.target.closest(".btn-copy-msg");
      if (copyBtn) { copyText(copyBtn.dataset.copyText, "Copied!"); return; }
      const up = e.target.closest(".btn-fb-up");
      if (up) {
        up.classList.add("active");
        try {
          await api("/api/feedback", { method: "POST", body: { prompt: up.dataset.prompt, response: up.dataset.resp, rating: 1 } });
          toast("Thanks! jelSI learned from your positive feedback.", "ok");
        } catch (err) { toast(err.message, "err"); }
        return;
      }
      const down = e.target.closest(".btn-fb-down");
      if (down) {
        state.improveTarget = { prompt: down.dataset.prompt, response: down.dataset.resp };
        $("#improve-correction-text").value = "";
        openModal("modal-improve");
        return;
      }
      const savePackBtn = e.target.closest(".btn-save-to-pack");
      if (savePackBtn) {
        openSaveToPackModal(savePackBtn.dataset.prompt || "", savePackBtn.dataset.resp || "", savePackBtn.dataset.webUrls || "");
        return;
      }
      const autoBuildBtn = e.target.closest(".btn-chat-autobuild");
      if (autoBuildBtn) {
        switchTab("knowledge");
        if ($("#autobuild-topic")) $("#autobuild-topic").value = autoBuildBtn.dataset.topic || "";
        if ($("#autobuild-depth")) $("#autobuild-depth").value = autoBuildBtn.dataset.depth || "standard";
        runAutonomousKpkgBuild();
        return;
      }
      const openHubBtn = e.target.closest(".btn-chat-autobuild-open");
      if (openHubBtn) {
        switchTab("knowledge");
        if ($("#autobuild-topic")) {
          $("#autobuild-topic").value = openHubBtn.dataset.topic || "";
          $("#autobuild-topic").focus();
        }
        return;
      }
      const studioPreviewBtn = e.target.closest(".btn-chat-studio-preview");
      if (studioPreviewBtn) {
        openDocStudioModal(studioPreviewBtn.dataset.fmt || "chart", studioPreviewBtn.dataset.topic || "", studioPreviewBtn.dataset.instr || "");
        setTimeout(() => runDocStudioGenerate(), 60);
        return;
      }
      const studioOpenBtn = e.target.closest(".btn-chat-studio-open");
      if (studioOpenBtn) {
        openDocStudioModal(studioOpenBtn.dataset.fmt || "pptx", studioOpenBtn.dataset.topic || "", studioOpenBtn.dataset.instr || "");
        return;
      }
      const viewCollabBtn = e.target.closest(".btn-view-collab-job");
      if (viewCollabBtn) {
        openCollabJobModal(viewCollabBtn.dataset.jobId);
        return;
      }
    });

    async function openSaveToPackModal(promptText, respText, webUrlsStr) {
      const sel = $("#save-pack-target");
      const newWrap = $("#save-pack-new-wrap");
      const hint = $("#save-pack-match-hint");
      const titleInp = $("#save-pack-title");
      const contentInp = $("#save-pack-content");
      const newNameInp = $("#save-pack-new-name");

      const cleanTitle = (promptText || "Saved Answer").replace(/\s+/g, " ").trim().slice(0, 90);
      if (titleInp) titleInp.value = cleanTitle;
      const webSuffix = webUrlsStr ? `\n\nSources:\n${webUrlsStr.split("\n").filter(Boolean).map((u) => `- ${u}`).join("\n")}` : "";
      if (contentInp) contentInp.value = `${respText || ""}${webSuffix}`.trim();
      if (newNameInp) newNameInp.value = cleanTitle.slice(0, 48);

      let suggestions = [];
      try {
        const res = await api("/api/kpkg/suggest-target", { method: "POST", body: { prompt: promptText, answer: respText } });
        suggestions = res.suggestions || [];
      } catch (_) {}

      if (sel) {
        const opts = suggestions.map((s, i) =>
          `<option value="${esc(s.filename)}">${esc(s.name)} ${i === 0 && s.score >= 0.25 ? "â˜… Best Match" : ""} (${Math.round((s.score || 0) * 100)}% match)</option>`
        );
        opts.push(`<option value="__NEW__">+ Create a New Knowledge Pack...</option>`);
        sel.innerHTML = opts.join("");
        const bestIsWeak = !suggestions.length || (suggestions[0].score || 0) < 0.22;
        if (bestIsWeak) {
          sel.value = "__NEW__";
          newWrap?.classList.remove("hidden");
          if (hint) hint.textContent = "(No close existing pack â€” creating a new one)";
        } else {
          sel.value = suggestions[0].filename;
          newWrap?.classList.add("hidden");
          if (hint) hint.textContent = `(Auto-matched "${suggestions[0].name}")`;
        }
      }
      state._savePackSource = webUrlsStr ? webUrlsStr.split("\n")[0] : "chat";
      openModal("modal-save-to-pack");
    }

    $("#save-pack-target")?.addEventListener("change", (e) => {
      $("#save-pack-new-wrap")?.classList.toggle("hidden", e.target.value !== "__NEW__");
    });

    $("#btn-save-pack-submit")?.addEventListener("click", async () => {
      const target = $("#save-pack-target")?.value || "__NEW__";
      const createNewName = target === "__NEW__" ? ($("#save-pack-new-name")?.value || "").trim() : "";
      const title = ($("#save-pack-title")?.value || "").trim();
      const content = ($("#save-pack-content")?.value || "").trim();
      if (target === "__NEW__" && !createNewName) return toast("Enter a name for the new Knowledge Pack", "err");
      if (!content || content.length < 20) return toast("Content must be at least 20 characters", "err");
      const btn = $("#btn-save-pack-submit");
      if (btn) btn.disabled = true;
      try {
        const r = await api("/api/kpkg/append", {
          method: "POST",
          body: {
            target_filename: target === "__NEW__" ? "" : target,
            create_new_name: createNewName,
            title,
            content,
            source: state._savePackSource || "chat",
          },
        });
        closeModal("modal-save-to-pack");
        toast(`Saved & learned into "${r.name}" (${r.chapter_count} chapters)! Works 100% offline now.`, "ok");
        await loadKpkgs();
      } catch (err) {
        toast(err.message, "err");
      } finally {
        if (btn) btn.disabled = false;
      }
    });

    async function runAutonomousKpkgBuild(customChapters = null) {
      const topic = ($("#autobuild-topic")?.value || "").trim();
      if (!topic) return toast("Type a topic for jelSI to master first!", "err");
      const depth = $("#autobuild-depth")?.value || "standard";
      const useWeb = Boolean($("#autobuild-use-web")?.checked);
      const localFolder = ($("#autobuild-folder")?.value || "").trim();
      const seedUrls = ($("#autobuild-seed-urls")?.value || "").trim();
      const peerId = ($("#autobuild-peer")?.value || "").trim();

      const progWrap = $("#autobuild-progress-wrap");
      const progTxt = $("#autobuild-progress-text");
      const progPct = $("#autobuild-progress-pct");
      const progBar = $("#autobuild-progress-bar");
      const runBtn = $("#btn-autobuild-run");

      progWrap?.classList.remove("hidden");
      if (progTxt) progTxt.textContent = `Starting autonomous pack build for "${topic}"...`;
      if (progPct) progPct.textContent = "5%";
      if (progBar) progBar.style.width = "5%";
      if (runBtn) runBtn.disabled = true;

      try {
        const resp = await fetch("/api/kpkg/auto-build/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            topic,
            depth,
            use_web: useWeb,
            use_mesh: true,
            local_folder: localFolder,
            seed_urls: seedUrls,
            peer_connector_id: peerId,
            custom_chapters: customChapters,
          }),
        });
        if (!resp.ok || !resp.body) throw new Error(`Pack build failed (${resp.status})`);
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";
        let curEv = "message";
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() || "";
          for (const rawLine of lines) {
            const ln = rawLine.trimEnd();
            if (ln.startsWith("event:")) curEv = ln.slice(6).trim();
            else if (ln.startsWith("data:")) {
              let data;
              try { data = JSON.parse(ln.slice(5).trim()); } catch (_) { continue; }
              if (curEv === "progress") {
                if (progTxt) progTxt.textContent = data.message || "Building...";
                if (progPct) progPct.textContent = `${data.pct || 0}%`;
                if (progBar) progBar.style.width = `${data.pct || 0}%`;
              } else if (curEv === "node_drop") {
              if (data.job_id) state._activeMeshJobId = data.job_id;
              if (txt) txt.textContent = data.message || "Node disconnected mid-project â€” waiting for your choice...";
              openNodeDropModal(data.job_id || state._activeMeshJobId, data.node_drop || data);
            } else if (curEv === "paused") {
              state._pausedMeshJobId = data.job_id || state._activeMeshJobId;
              state._pausedMeshPlan = data.verification?.fallback_plan || null;
              if (txt) txt.textContent = data.verification?.paused_reason || "Project paused waiting on disconnected node(s).";
              const banner = $("#mesh-paused-banner");
              const ptxt = $("#mesh-paused-text");
              if (ptxt) ptxt.textContent = data.verification?.paused_reason || "Paused until disconnected node(s) come back online.";
              banner?.classList.remove("hidden");
              toast("Mesh project paused â€” you can resume when node(s) reconnect or continue with a lower model.", "ok");
              await probeAndSyncCluster(false);
            } else if (curEv === "done") {
                if (progTxt) progTxt.textContent = `âœ“ Built "${data.name}" (${data.chapter_count} chapters Â· ${data.mastery_passed}/${data.mastery_total} mastery checks passed!)`;
                if (progPct) progPct.textContent = "100%";
                if (progBar) progBar.style.width = "100%";
                $("#autobuild-plan-preview")?.classList.add("hidden");
                toast(`Knowledge Pack "${data.name}" is live, verified & trained!`, "ok");
                await loadKpkgs();
              } else if (curEv === "error") {
                throw new Error(data.error || "Build failed");
              }
            }
          }
        }
      } catch (err) {
        if (progTxt) progTxt.textContent = `Error: ${err.message}`;
        toast(err.message, "err");
      } finally {
        if (runBtn) runBtn.disabled = false;
      }
    }

    $("#btn-autobuild-plan")?.addEventListener("click", async () => {
      const topic = ($("#autobuild-topic")?.value || "").trim();
      if (!topic) return toast("Type a topic first to preview its curriculum", "err");
      const depth = $("#autobuild-depth")?.value || "standard";
      const box = $("#autobuild-plan-preview");
      try {
        toast("Drafting curriculum plan...");
        const plan = await api("/api/kpkg/plan", { method: "POST", body: { topic, depth } });
        state._plannedChapters = plan.chapters || [];
        if (box) {
          box.classList.remove("hidden");
          box.innerHTML = `
            <div class="row-between">
              <strong>Planned Pack: ${esc(plan.pack_name)} (${(plan.chapters || []).length} chapters)</strong>
              <button type="button" id="btn-autobuild-confirm-plan" class="btn btn-primary btn-xs">Build This Plan</button>
            </div>
            <div class="muted-xs mt-6">${esc(plan.description || "")}</div>
            <ol style="margin:8px 0 0 18px; display:flex; flex-direction:column; gap:4px;">
              ${(plan.chapters || []).map((c) => `<li><strong>${esc(c.title)}</strong> â€” <span class="muted-xs">${esc(c.focus || "")}</span></li>`).join("")}
            </ol>
          `;
          $("#btn-autobuild-confirm-plan")?.addEventListener("click", () => runAutonomousKpkgBuild(state._plannedChapters));
        }
      } catch (err) { toast(err.message, "err"); }
    });

    $("#btn-autobuild-run")?.addEventListener("click", () => runAutonomousKpkgBuild(null));

    $("#btn-improve-submit")?.addEventListener("click", async () => {
      const corr = ($("#improve-correction-text")?.value || "").trim();
      if (!corr || !state.improveTarget) return toast("Please write your preferred answer", "err");
      try {
        const res = await api("/api/feedback", {
          method: "POST",
          body: { prompt: state.improveTarget.prompt, response: state.improveTarget.response, rating: -1, correction: corr, patch_kpkg: true },
        });
        closeModal("modal-improve");
        const patchNote = res.patched_kpkg ? ` & auto-patched "${res.patched_kpkg.name}" (.kpkg)!` : "!";
        toast(`Saved & learned${patchNote}`, "ok");
        if (res.patched_kpkg) loadKpkgs();
      } catch (e) { toast(e.message, "err"); }
    });

    // Council AI picker inside chat popover
    $("#council-picker")?.addEventListener("change", (e) => {
      const chk = e.target.closest(".council-chk");
      if (!chk) return;
      if (chk.checked) state.selectedConnectors.add(chk.value);
      else state.selectedConnectors.delete(chk.value);
      updateShareBadges();
      renderComposerAisPopover();
    });

    async function openInspectKpkgModal(fname) {
      try {
        const data = await api(`/api/kpkg/${encodeURIComponent(fname)}/chapters`);
        state._inspectKpkgFilename = fname;
        $("#inspect-kpkg-title").textContent = data.name || fname;
        const rigorTxt = typeof data.avg_rigor_score === "number" ? ` Â· Technical Rigor: ${data.avg_rigor_score}/100` : "";
        const qaTxt = typeof data.qa_count === "number" ? ` Â· ${data.qa_count} Worked Q&A` : "";
        $("#inspect-kpkg-meta").textContent = `${(data.chapters || []).length} modules Â· ${data.chunk_count || 0} searchable chunks${rigorTxt}${qaTxt} Â· Domain: ${data.domain || "general"}`;
        const expLink = $("#btn-inspect-kpkg-export");
        if (expLink) {
          expLink.href = `/api/kpkg/${encodeURIComponent(fname)}/download`;
          expLink.setAttribute("download", fname);
        }
        const list = $("#inspect-kpkg-chapters");
        list.innerHTML = (data.chapters || []).map((c, idx) => {
          const rPill = typeof c.rigor_score === "number"
            ? `<span class="mini-pill ${c.rigor_score >= 70 ? "pill-ok" : (c.rigor_score >= 45 ? "pill-accent" : "pill-warn")}">Rigor ${c.rigor_score}/100</span>`
            : "";
          const qPill = c.qa_count ? `<span class="mini-pill pill-ok">${c.qa_count} Q&amp;A</span>` : "";
          return `
            <details class="sources-drawer" ${idx === 0 ? "open" : ""}>
              <summary style="display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap;">
                <span><strong>${idx + 1}. ${esc(c.title)}</strong> <span class="muted-xs">(${esc(c.char_count)} chars)</span></span>
                <span class="row-gap" style="gap:6px;">${rPill}${qPill}</span>
              </summary>
              <div class="muted-xs mt-4">Source: ${esc(c.source || "")}</div>
              <div class="msg-body mt-8" style="padding:10px 12px; border-top:1px solid var(--border);">${renderMarkdown(c.text || "")}</div>
            </details>
          `;
        }).join("") || `<div class="empty-state">No chapters found inside this pack.</div>`;
        openModal("modal-inspect-kpkg");
      } catch (err) { toast(err.message, "err"); }
    }

    async function runKpkgStreamOp({ kind, fname, url, body, initialMsg }) {
      if (!fname) return;
      const opWrap = $("#kpkg-op-status-wrap");
      const opTitle = $("#kpkg-op-status-title");
      const opPct = $("#kpkg-op-status-pct");
      const opTimer = $("#kpkg-op-status-timer");
      const opBar = $("#kpkg-op-status-bar");
      const opTxt = $("#kpkg-op-status-text");

      const mWrap = $("#inspect-kpkg-progress-wrap");
      const mBar = $("#inspect-kpkg-progress-bar");
      const mTxt = $("#inspect-kpkg-progress-text");
      const rBtn = $("#btn-inspect-kpkg-refine");
      const dBtn = $("#btn-inspect-kpkg-deepen");

      const isDeepen = kind === "deepen";
      const label = isDeepen ? `âš¡ Deepening "${fname}" (Mastery Tier)` : `ðŸ” Auditing & Refining "${fname}"`;
      const startedAt = Date.now();
      const fmtElapsed = () => {
        const s = Math.floor((Date.now() - startedAt) / 1000);
        return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
      };
      const setProgress = (pct, msg) => {
        const p = Math.max(0, Math.min(100, Number(pct) || 0));
        if (opBar) opBar.style.width = `${p}%`;
        if (opPct) opPct.textContent = `${p}%`;
        if (opTxt && msg) opTxt.textContent = msg;
        if (mBar) mBar.style.width = `${p}%`;
        if (mTxt && msg) mTxt.textContent = `${p}% Â· ${msg}`;
      };

      opWrap?.classList.remove("hidden");
      if (opTitle) opTitle.textContent = label;
      if (opTimer) opTimer.textContent = "0:00";
      mWrap?.classList.remove("hidden");
      setProgress(5, initialMsg);
      if (rBtn) rBtn.disabled = true;
      if (dBtn) dBtn.disabled = true;
      const tick = setInterval(() => {
        if (opTimer) opTimer.textContent = fmtElapsed();
      }, 1000);

      try {
        const resp = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body || {}),
        });
        if (!resp.ok || !resp.body) throw new Error(`${isDeepen ? "Deepen" : "Audit & Refine"} failed (${resp.status})`);
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";
        let curEv = "message";
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() || "";
          for (const rawLine of lines) {
            const ln = rawLine.trimEnd();
            if (ln.startsWith("event:")) curEv = ln.slice(6).trim();
            else if (ln.startsWith("data:")) {
              let data;
              try { data = JSON.parse(ln.slice(5).trim()); } catch (_) { continue; }
              if (curEv === "progress") {
                setProgress(data.pct || 0, data.message || "Working...");
              } else if (curEv === "done") {
                if (isDeepen) {
                  const msg = `âœ“ Deepened "${data.name}" to ${data.chapter_count} modules (+${(data.added_titles || []).length} Mastery Â· Rigor ${data.avg_rigor_score}/100 Â· ${data.qa_count} Q&A) in ${fmtElapsed()}!`;
                  setProgress(100, msg);
                  toast(msg, "ok");
                } else {
                  const warnTxt = (data.warnings || []).length ? ` (${data.warnings.length} warning(s))` : "";
                  const msg = `âœ“ Refined "${data.name}": Rigor ${data.rigor_before}â†’${data.rigor_after}/100 Â· Q&A ${data.qa_before}â†’${data.qa_after} Â· Exam ${data.exam_passed}/${data.exam_total} Â· Gaps Patched: ${data.gaps_patched}${warnTxt} (${fmtElapsed()})`;
                  setProgress(100, msg);
                  toast(`Refined "${data.name}": Rigor ${data.rigor_before}â†’${data.rigor_after}/100 Â· ${data.qa_after} Q&A!`, "ok");
                }
                await loadKpkgs();
                if (state._inspectKpkgFilename === fname && !$("#inspect-kpkg-modal")?.classList.contains("hidden")) {
                  await openInspectKpkgModal(fname);
                }
              } else if (curEv === "error") {
                throw new Error(data.error || `${isDeepen ? "Deepen" : "Audit & Refine"} failed`);
              }
            }
          }
        }
      } catch (err) {
        setProgress(0, `Error: ${err.message}`);
        toast(err.message, "err");
      } finally {
        clearInterval(tick);
        if (rBtn) rBtn.disabled = false;
        if (dBtn) dBtn.disabled = false;
      }
    }

    async function runKpkgAuditAndRefine(fname) {
      const peerId = ($("#autobuild-peer")?.value || "").trim();
      return runKpkgStreamOp({
        kind: "refine",
        fname,
        url: `/api/kpkg/${encodeURIComponent(fname)}/refine/stream`,
        body: { peer_connector_id: peerId },
        initialMsg: "Auditing chapters for scrape pollution, syntax errors, fluff & missing Q&A...",
      });
    }

    async function runKpkgDeepen(fname) {
      return runKpkgStreamOp({
        kind: "deepen",
        fname,
        url: `/api/kpkg/${encodeURIComponent(fname)}/deepen/stream`,
        body: { num_modules: 3 },
        initialMsg: "Planning 3 new Grandmaster / Principal-level technical modules...",
      });
    }

    $("#btn-inspect-kpkg-refine")?.addEventListener("click", () => {
      if (state._inspectKpkgFilename) runKpkgAuditAndRefine(state._inspectKpkgFilename);
    });

    $("#btn-inspect-kpkg-deepen")?.addEventListener("click", () => {
      if (state._inspectKpkgFilename) runKpkgDeepen(state._inspectKpkgFilename);
    });

    $("#btn-inspect-kpkg-export")?.addEventListener("click", () => {
      if (state._inspectKpkgFilename) toast(`Exporting ${state._inspectKpkgFilename}...`, "ok");
    });

    // Knowledge Pack grid buttons (Try in Chat, Inspect, Deepen, Refresh, Export, Delete)
    $("#kpkg-list")?.addEventListener("click", async (e) => {
      const tryBtn = e.target.closest(".btn-kpkg-try");
      if (tryBtn) {
        const name = tryBtn.dataset.packName;
        const topic = tryBtn.dataset.topic;
        switchTab("chat");
        const inp = $("#chat-input");
        if (inp) {
          inp.value = `Using the "${name}" Knowledge Pack, give me a rigorous, concrete technical breakdown of ${topic}.`;
          inp.focus();
        }
        return;
      }
      const inspectBtn = e.target.closest(".btn-kpkg-inspect");
      if (inspectBtn) {
        return openInspectKpkgModal(inspectBtn.dataset.filename);
      }
      const refineBtn = e.target.closest(".btn-kpkg-refine");
      if (refineBtn) {
        return runKpkgAuditAndRefine(refineBtn.dataset.filename);
      }
      const deepenBtn = e.target.closest(".btn-kpkg-deepen");
      if (deepenBtn) {
        return runKpkgDeepen(deepenBtn.dataset.filename);
      }
      const expBtn = e.target.closest(".btn-kpkg-export");
      if (expBtn) {
        toast(`Exporting ${expBtn.dataset.filename || ".kpkg"}...`, "ok");
        return;
      }
      const refreshBtn = e.target.closest(".btn-kpkg-refresh");
      if (refreshBtn) {
        const fname = refreshBtn.dataset.filename;
        refreshBtn.disabled = true;
        toast(`Refreshing "${fname}" with authoritative Web 2.0 technical updates...`);
        try {
          const r = await api(`/api/kpkg/${encodeURIComponent(fname)}/refresh`, { method: "POST" });
          toast(`Refreshed "${r.name}" (${r.chapter_count} chapters) & re-trained!`, "ok");
          await loadKpkgs();
        } catch (err) { toast(err.message, "err"); }
        finally { refreshBtn.disabled = false; }
        return;
      }
      const delBtn = e.target.closest(".btn-kpkg-delete");
      if (delBtn) {
        const fname = delBtn.dataset.filename;
        if (!confirm(`Delete Knowledge Pack "${fname}"?`)) return;
        try {
          await api(`/api/kpkg/${encodeURIComponent(fname)}`, { method: "DELETE" });
          toast("Knowledge Pack deleted", "ok");
          await loadKpkgs();
        } catch (err) { toast(err.message, "err"); }
      }
    });

    // Knowledge Pack import & create modal
    $("#btn-kpkg-import-trigger")?.addEventListener("click", () => $("#kpkg-upload-input")?.click());
    $("#kpkg-dropzone")?.addEventListener("click", () => $("#kpkg-upload-input")?.click());
    $("#kpkg-dropzone")?.addEventListener("dragover", (e) => { e.preventDefault(); $("#kpkg-dropzone").classList.add("dragover"); });
    $("#kpkg-dropzone")?.addEventListener("dragleave", () => $("#kpkg-dropzone").classList.remove("dragover"));
    $("#kpkg-dropzone")?.addEventListener("drop", (e) => {
      e.preventDefault();
      $("#kpkg-dropzone").classList.remove("dragover");
      if (e.dataTransfer?.files?.[0]) uploadKpkgFile(e.dataTransfer.files[0]);
    });
    $("#kpkg-upload-input")?.addEventListener("change", (e) => {
      if (e.target.files?.[0]) uploadKpkgFile(e.target.files[0]);
      e.target.value = "";
    });

    $("#btn-open-create-kpkg")?.addEventListener("click", () => openModal("modal-create-kpkg"));
    $("#btn-kpkg-create-submit")?.addEventListener("click", async () => {
      const name = ($("#kpkg-new-name")?.value || "").trim();
      const desc = ($("#kpkg-new-desc")?.value || "").trim();
      const kws = ($("#kpkg-new-keywords")?.value || "").trim();
      const text = ($("#kpkg-new-text")?.value || "").trim();
      const includeDocs = Boolean($("#kpkg-new-include-docs")?.checked);
      const privacy = $("#kpkg-new-privacy")?.value || "shareable";
      if (!name) return toast("Please enter a Pack Name", "err");
      if (!text && !includeDocs) return toast("Paste some notes or toggle 'Include My Uploaded Files'", "err");
      const pkgId = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "custom-pack";
      const btn = $("#btn-kpkg-create-submit");
      btn.disabled = true;
      btn.textContent = "Building & Activating...";
      try {
        await api("/api/kpkg/compile", {
          method: "POST",
          body: { package_id: pkgId, name, description: desc || `Custom Knowledge Pack: ${name}`, trigger_keywords: kws, text, include_grounding: includeDocs, privacy },
        });
        closeModal("modal-create-kpkg");
        ["kpkg-new-name", "kpkg-new-desc", "kpkg-new-keywords", "kpkg-new-text"].forEach((id) => { const el = document.getElementById(id); if (el) el.value = ""; });
        toast(`Created & activated "${name}"!`, "ok");
        await loadKpkgs();
      } catch (e) { toast(e.message, "err"); }
      finally { btn.disabled = false; btn.textContent = "Create & Activate Pack"; }
    });

    $("#btn-kpkg-route-test")?.addEventListener("click", async () => {
      const prompt = ($("#kpkg-route-input")?.value || "").trim();
      if (!prompt) return;
      try {
        const res = await api("/api/kpkg/route-test", { method: "POST", body: { prompt } });
        const out = $("#kpkg-route-out");
        out.textContent = JSON.stringify(res, null, 2);
        out.classList.remove("hidden");
      } catch (e) { toast(e.message, "err"); }
    });

    // Grounding Files & Notes
    const gdz = $("#grounding-dropzone");
    gdz?.addEventListener("click", () => $("#grounding-file-input")?.click());
    gdz?.addEventListener("dragover", (e) => { e.preventDefault(); gdz.classList.add("dragover"); });
    gdz?.addEventListener("dragleave", () => gdz.classList.remove("dragover"));
    gdz?.addEventListener("drop", (e) => { e.preventDefault(); gdz.classList.remove("dragover"); uploadGroundingFiles(e.dataTransfer?.files); });
    $("#grounding-file-input")?.addEventListener("change", (e) => { uploadGroundingFiles(e.target.files); e.target.value = ""; });

    $("#btn-grounding-add-text")?.addEventListener("click", async () => {
      const title = ($("#grounding-text-title")?.value || "").trim() || "Quick Note";
      const text = ($("#grounding-text-body")?.value || "").trim();
      const tags = ($("#grounding-text-tags")?.value || "").trim();
      if (!text) return toast("Please enter note content", "err");
      try {
        await api("/api/grounding/text", { method: "POST", body: { title, text, tags } });
        $("#grounding-text-title").value = "";
        $("#grounding-text-body").value = "";
        toast(`Saved note "${title}"`, "ok");
        await loadGroundingDocs();
      } catch (e) { toast(e.message, "err"); }
    });

    $("#btn-grounding-add-url")?.addEventListener("click", async () => {
      const url = ($("#grounding-url-input")?.value || "").trim();
      if (!url) return;
      try {
        await api("/api/grounding/url", { method: "POST", body: { url } });
        $("#grounding-url-input").value = "";
        toast("Web page indexed privately!", "ok");
        await loadGroundingDocs();
      } catch (e) { toast(e.message, "err"); }
    });

    $("#btn-grounding-search")?.addEventListener("click", async () => {
      const q = ($("#grounding-search-q")?.value || "").trim();
      if (!q) return;
      try {
        const res = await api("/api/grounding/search", { method: "POST", body: { query: q, top_k: 4 } });
        const host = $("#grounding-search-results");
        const hits = res.hits || [];
        host.classList.remove("hidden");
        host.innerHTML = hits.length
          ? hits.map((h) => `<div class="source-chip"><strong>${esc(h.title || "Doc")}</strong> (${Number(h.score || 0).toFixed(2)}) â€” ${esc((h.content || "").slice(0, 180))}</div>`).join("")
          : `<div class="muted-xs">No matching chunks found.</div>`;
      } catch (e) { toast(e.message, "err"); }
    });

    $("#grounding-doc-list")?.addEventListener("change", async (e) => {
      const chk = e.target.closest(".doc-toggle-chk");
      if (!chk) return;
      try {
        await api(`/api/grounding/docs/${chk.dataset.docId}`, { method: "PATCH", body: { enabled: chk.checked } });
        await loadGroundingDocs();
      } catch (err) { toast(err.message, "err"); }
    });

    $("#grounding-doc-list")?.addEventListener("click", async (e) => {
      const del = e.target.closest(".btn-doc-del");
      if (del) {
        await api(`/api/grounding/docs/${del.dataset.docId}`, { method: "DELETE" });
        toast("File removed", "ok");
        await loadGroundingDocs();
        return;
      }
      const chBtn = e.target.closest(".btn-doc-chunks");
      if (chBtn) {
        const res = await api(`/api/grounding/docs/${chBtn.dataset.docId}/chunks`);
        $("#modal-chunks-title").textContent = `Chunks: ${chBtn.dataset.docTitle}`;
        const list = $("#modal-chunks-list");
        list.innerHTML = (res.chunks || []).map((c, idx) => `
          <div class="list-row"><div class="list-row-body"><div class="list-row-title">Chunk #${idx + 1}</div><div class="list-row-sub" style="white-space:pre-wrap;">${esc(c.content)}</div></div></div>
        `).join("") || `<div class="empty-state">No chunks found.</div>`;
        openModal("modal-chunks");
      }
    });

    // Memory & Teaching
    $("#btn-memory-add")?.addEventListener("click", async () => {
      const content = ($("#memory-input")?.value || "").trim();
      if (!content) return;
      try {
        await api("/api/ml/memory", { method: "POST", body: { content, kind: "fact" } });
        $("#memory-input").value = "";
        toast("Saved to memory!", "ok");
        await loadMemories();
      } catch (e) { toast(e.message, "err"); }
    });
    $("#memory-list")?.addEventListener("click", async (e) => {
      const del = e.target.closest(".btn-mem-del");
      if (!del) return;
      await api(`/api/ml/memory/${del.dataset.memId}`, { method: "DELETE" });
      await loadMemories();
    });
    $("#btn-teach-save")?.addEventListener("click", async () => {
      const instruction = ($("#teach-instruction")?.value || "").trim();
      const ideal_output = ($("#teach-output")?.value || "").trim();
      if (!instruction || !ideal_output) return toast("Fill in both question and ideal answer", "err");
      try {
        await api("/api/ml/teach", { method: "POST", body: { instruction, ideal_output } });
        $("#teach-instruction").value = "";
        $("#teach-output").value = "";
        toast("jelSI learned your example!", "ok");
        await loadMemories();
      } catch (e) { toast(e.message, "err"); }
    });

    // Share & Other AIs Presets
    const AI_PRESETS = {
      ollama: { name: "Ollama Local", url: "http://127.0.0.1:11434/v1", model: "llama3.2", key: "" },
      lmstudio: { name: "LM Studio Local", url: "http://127.0.0.1:1234/v1", model: "local-model", key: "" },
      openai: { name: "ChatGPT (OpenAI)", url: "https://api.openai.com/v1", model: "gpt-4o-mini", key: "" },
      gemini: { name: "Gemini (OpenAI API)", url: "https://generativelanguage.googleapis.com/v1beta/openai/", model: "gemini-2.5-flash", key: "" },
    };
    $$("[data-ai-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = AI_PRESETS[btn.dataset.aiPreset];
        if (!p) return;
        $("#conn-name").value = p.name;
        $("#conn-url").value = p.url;
        $("#conn-model").value = p.model;
        $("#conn-key").value = p.key;
        (btn.dataset.aiPreset === "ollama" || btn.dataset.aiPreset === "lmstudio" ? $("#conn-model") : $("#conn-key")).focus();
        toast(`Pre-filled ${p.name} â€” verify model or key and click Connect AI`, "ok");
      });
    });

    $("#btn-conn-add")?.addEventListener("click", async () => {
      const name = ($("#conn-name")?.value || "").trim();
      const base_url = ($("#conn-url")?.value || "").trim();
      const model = ($("#conn-model")?.value || "").trim();
      const api_key = ($("#conn-key")?.value || "").trim();
      if (!name || !base_url) return toast("Enter a Display Name and Server Address", "err");
      try {
        await api("/api/cluster/connectors", { method: "POST", body: { name, base_url, model, api_key } });
        ["conn-name", "conn-url", "conn-model", "conn-key"].forEach((id) => { document.getElementById(id).value = ""; });
        toast(`Connected "${name}"! Toggle it in Chat under 'Other AIs'.`, "ok");
        await loadCluster();
      } catch (e) { toast(e.message, "err"); }
    });

    $("#connectors-list")?.addEventListener("click", async (e) => {
      const testBtn = e.target.closest(".btn-conn-test");
      if (testBtn) {
        try {
          const r = await api(`/api/cluster/connectors/${encodeURIComponent(testBtn.dataset.connId)}/test`, { method: "POST" });
          toast(r.ok ? "Connection works!" : (r.error || "Connection failed"), r.ok ? "ok" : "err");
        } catch (err) { toast(err.message, "err"); }
        return;
      }
      const delBtn = e.target.closest(".btn-conn-del");
      if (delBtn) {
        await api(`/api/cluster/connectors/${encodeURIComponent(delBtn.dataset.connId)}`, { method: "DELETE" });
        state.selectedConnectors.delete(delBtn.dataset.connId);
        await loadCluster();
      }
    });

    // Friends / Peers (jelMesh)
    $("#chk-peer-sharing-easy")?.addEventListener("change", async (e) => {
      const on = e.target.checked;
      try {
        state.config = await api("/api/config", {
          method: "POST",
          body: { cluster: { listen_lan: on, allow_peer_queries: on, allow_knowledge_share: on } },
        });
        await loadCluster();
        const addr = state.cluster.network?.share_url || $("#my-share-address")?.textContent || "";
        toast(on ? `Peer sharing live on LAN! Share ${addr} with friends.` : "Peer sharing paused (loopback-only).", "ok");
      } catch (err) { toast(err.message, "err"); }
    });

    $("#btn-save-node-name")?.addEventListener("click", async () => {
      const nextName = ($("#my-node-name-input")?.value || "").trim();
      if (!nextName) return toast("Enter a shared display name for this device", "err");
      try {
        state.config = await api("/api/config", { method: "POST", body: { cluster: { node_name: nextName } } });
        toast(`Saved shared device name: "${nextName}"`, "ok");
        await loadCluster();
      } catch (err) { toast(err.message, "err"); }
    });

    $("#btn-copy-share-addr")?.addEventListener("click", () => copyText($("#my-share-address")?.textContent || "", "Share address copied!"));

    $("#btn-peer-connect")?.addEventListener("click", async () => {
      const url = ($("#peer-url-input")?.value || "").trim();
      const name = ($("#peer-name-input")?.value || "").trim();
      if (!url) return toast("Paste your friend's jelSI address first", "err");
      try {
        await api("/api/cluster/peers/handshake", { method: "POST", body: { endpoint: url, nickname: name } });
        $("#peer-url-input").value = "";
        $("#peer-name-input").value = "";
        toast("Connected with signed Ed25519 handshake!", "ok");
        await loadCluster();
      } catch (e) { toast(e.message, "err"); }
    });

    $("#peers-list")?.addEventListener("change", async (e) => {
      const kpkgChk = e.target.closest(".peer-acl-kpkg-chk");
      if (kpkgChk) {
        try {
          await api(`/api/cluster/peers/${encodeURIComponent(kpkgChk.dataset.peerId)}/acl`, {
            method: "PATCH",
            body: { share_kpkgs: kpkgChk.checked },
          });
          const lbl = kpkgChk.closest("label")?.querySelector("span");
          if (lbl) lbl.textContent = kpkgChk.checked ? "ðŸ‘ï¸ Show my .kpkgs" : "ðŸ™ˆ Hide my .kpkgs";
          toast(kpkgChk.checked ? "Your shareable .kpkg packs are now visible to this peer." : "Your .kpkg packs are now hidden from this peer.", "ok");
        } catch (err) { toast(err.message, "err"); }
        return;
      }
      const aclChk = e.target.closest(".peer-acl-del-chk");
      if (aclChk) {
        try {
          await api(`/api/cluster/peers/${encodeURIComponent(aclChk.dataset.peerId)}/acl`, {
            method: "PATCH",
            body: { allow_delegation: aclChk.checked },
          });
          toast(aclChk.checked ? "Collaborative tasks enabled for peer!" : "Collaborative tasks disabled for peer", "ok");
          await probeAndSyncCluster(false);
        } catch (err) { toast(err.message, "err"); }
        return;
      }
      const chk = e.target.closest(".peer-trust-chk");
      if (!chk) return;
      await api(`/api/cluster/peers/${encodeURIComponent(chk.dataset.peerId)}`, {
        method: "PATCH",
        body: { trust: chk.checked ? "trusted" : "pending" },
      });
      await probeAndSyncCluster(false);
    });
    $("#peers-list")?.addEventListener("click", async (e) => {
      const viewKpkgs = e.target.closest(".btn-peer-kpkgs");
      if (viewKpkgs) {
        const pid = viewKpkgs.dataset.peerId;
        const pname = viewKpkgs.dataset.peerName || pid;
        const drawer = viewKpkgs.closest(".peer-row-wrap")?.querySelector(".peer-kpkg-drawer");
        if (!drawer) return;
        if (!drawer.classList.contains("hidden") && drawer.dataset.loaded === "1") {
          drawer.classList.add("hidden");
          return;
        }
        drawer.classList.remove("hidden");
        drawer.innerHTML = `<div class="muted" style="font-size:12px;">â³ Loading Knowledge Packs shared by ${esc(pname)}...</div>`;
        try {
          const data = await api(`/api/cluster/peers/${encodeURIComponent(pid)}/kpkgs`);
          drawer.dataset.loaded = "1";
          if (!data.visible) {
            drawer.innerHTML = `<div class="muted" style="font-size:12px;">ðŸ™ˆ ${esc(data.message || "This peer has hidden their Knowledge Packs for your connection.")}</div>`;
            return;
          }
          const pkgs = data.packages || [];
          if (!pkgs.length) {
            drawer.innerHTML = `<div class="muted" style="font-size:12px;">ðŸ“¦ ${esc(pname)} has no shareable Knowledge Packs installed right now.</div>`;
            return;
          }
          drawer.innerHTML = `
            <div class="peer-kpkg-header">
              <span>ðŸ“¦ Knowledge Packs on <strong>${esc(pname)}</strong> (${pkgs.length})</span>
              <button type="button" class="btn btn-ghost btn-xs btn-peer-kpkgs-close">Close</button>
            </div>
            <div class="peer-kpkg-grid">
              ${pkgs.map((pk) => `
                <div class="peer-kpkg-item">
                  <div class="peer-kpkg-meta">
                    <div class="peer-kpkg-name">
                      <strong>${esc(pk.name || pk.package_id)}</strong>
                      <span class="mini-pill pill-muted">${esc(pk.domain || "general")}</span>
                      <span class="muted" style="font-size:11px;">${Math.round(pk.size_kb || 0)} KB Â· ${pk.chunk_count || 0} chunks</span>
                    </div>
                    ${pk.description ? `<div class="muted" style="font-size:11.5px;margin-top:2px;">${esc(pk.description)}</div>` : ""}
                  </div>
                  <div>
                    ${pk.already_installed
                      ? `<button type="button" class="btn btn-ghost btn-xs btn-peer-kpkg-dl" data-peer-id="${esc(pid)}" data-pkg-id="${esc(pk.package_id)}" title="Re-download &amp; update local copy">âœ“ Installed</button>`
                      : `<button type="button" class="btn btn-primary btn-xs btn-peer-kpkg-dl" data-peer-id="${esc(pid)}" data-pkg-id="${esc(pk.package_id)}">â¬‡ï¸ Download</button>`
                    }
                  </div>
                </div>
              `).join("")}
            </div>
          `;
        } catch (err) {
          drawer.innerHTML = `<div class="muted" style="font-size:12px;color:var(--danger,#ef4444);">âš ï¸ ${esc(err.message || "Could not load peer Knowledge Packs")}</div>`;
        }
        return;
      }
      const closeDrawer = e.target.closest(".btn-peer-kpkgs-close");
      if (closeDrawer) {
        closeDrawer.closest(".peer-kpkg-drawer")?.classList.add("hidden");
        return;
      }
      const dlBtn = e.target.closest(".btn-peer-kpkg-dl");
      if (dlBtn) {
        const pid = dlBtn.dataset.peerId;
        const pkgId = dlBtn.dataset.pkgId;
        const origTxt = dlBtn.textContent;
        dlBtn.disabled = true;
        dlBtn.textContent = "â³ Verifying...";
        try {
          const r = await api(`/api/cluster/peers/${encodeURIComponent(pid)}/kpkgs/download`, {
            method: "POST",
            body: { package_id: pkgId },
          });
          dlBtn.textContent = "âœ“ Installed";
          dlBtn.classList.remove("btn-primary");
          dlBtn.classList.add("btn-ghost");
          toast(`Downloaded, verified & mounted "${r.installed?.name || pkgId}"!`, "ok");
          if (typeof loadKpkgs === "function") await loadKpkgs();
        } catch (err) {
          dlBtn.disabled = false;
          dlBtn.textContent = origTxt;
          toast(err.message || "Download failed", "err");
        }
        return;
      }
      const ren = e.target.closest(".btn-peer-rename");
      if (ren) {
        const pid = ren.dataset.peerId;
        const cur = ren.dataset.currentNick || "";
        const shared = ren.dataset.sharedName || pid;
        const val = prompt(`Set local display nickname for "${shared}" (leave blank to use their shared name):`, cur);
        if (val === null) return;
        try {
          await api(`/api/cluster/peers/${encodeURIComponent(pid)}`, { method: "PATCH", body: { nickname: val.trim() } });
          toast(val.trim() ? `Nickname set to "${val.trim()}"` : `Cleared nickname â€” showing "${shared}"`, "ok");
          await loadCluster();
        } catch (err) { toast(err.message, "err"); }
        return;
      }
      const pull = e.target.closest(".btn-peer-pull");
      if (pull) {
        try {
          const r = await api(`/api/cluster/peers/${encodeURIComponent(pull.dataset.peerId)}/pull-knowledge`, { method: "POST", body: {} });
          toast(`Pulled ${r.imported || 0} shared items from peer!`, "ok");
        } catch (err) { toast(err.message, "err"); }
        return;
      }
      const del = e.target.closest(".btn-peer-del");
      if (del) {
        await api(`/api/cluster/peers/${encodeURIComponent(del.dataset.peerId)}`, { method: "DELETE" });
        await loadCluster();
      }
    });

    $("#btn-delegate-send")?.addEventListener("click", async () => {
      const node_id = $("#delegate-peer-select")?.value;
      const prompt = ($("#delegate-prompt-input")?.value || "").trim();
      if (!node_id || !prompt) return toast("Pick a connected peer and enter a prompt", "err");
      try {
        const res = await api("/api/cluster/delegate", { method: "POST", body: { node_id, prompt } });
        const out = $("#delegate-out");
        out.textContent = JSON.stringify(res, null, 2);
        out.classList.remove("hidden");
      } catch (e) { toast(e.message, "err"); }
    });

    $("#btn-queue-flush")?.addEventListener("click", async () => {
      try {
        const r = await api("/api/cluster/queue/flush", { method: "POST" });
        toast(`Flushed queue (${r.processed || 0} processed)`, "ok");
      } catch (e) { toast(e.message, "err"); }
    });

    // Models actions (delegated across quick popover + installed + catalog)
    document.addEventListener("click", async (e) => {
      const act = e.target.closest(".btn-activate-model");
      if (act) {
        const filename = act.dataset.filename;
        closeAllPopovers();
        toast(`Switching to ${filename}...`);
        try {
          await api("/api/models/activate", { method: "POST", body: { filename } });
          state.config = await api("/api/config");
          await Promise.all([loadModels(), loadHealth()]);
          toast(`Now using ${filename}!`, "ok");
        } catch (err) { toast(err.message, "err"); }
        return;
      }
      const dl = e.target.closest(".btn-download-model");
      if (dl) {
        if (!state.config?.internet?.enabled) {
          toast("Switch to Online Mode in the bottom-left corner to download models", "err");
          return;
        }
        dl.disabled = true;
        dl.textContent = "Downloading...";
        try {
          await api("/api/models/download", { method: "POST", body: { model_id: dl.dataset.modelId } });
          toast("Model downloaded! Click 'Switch to This' to activate.", "ok");
          await loadModels();
        } catch (err) {
          toast(err.message, "err");
          dl.disabled = false;
          dl.textContent = "Download";
        }
        return;
      }
      const delM = e.target.closest(".btn-del-model");
      if (delM) {
        if (!confirm(`Delete model file ${delM.dataset.filename}?`)) return;
        await api(`/api/models/${encodeURIComponent(delM.dataset.filename)}`, { method: "DELETE" });
        toast("Model deleted", "ok");
        await loadModels();
      }
    });

    // Pro ML Studio actions
    $("#btn-train-micro")?.addEventListener("click", async () => {
      const corpus = ($("#micro-corpus-input")?.value || "").trim();
      toast("Training jelNet-v2 locally...");
      try {
        const r = await api("/api/ml/train-micro", { method: "POST", body: { corpus, epochs: 4 } });
        toast(`jelNet-v2 trained! Loss ${r.final_loss ?? ""}`, "ok");
        await loadMLStatus();
      } catch (e) { toast(e.message, "err"); }
    });
    $("#btn-train-reranker")?.addEventListener("click", async () => {
      try {
        await api("/api/ml/train-reranker", { method: "POST", body: {} });
        toast("Neural reranker updated!", "ok");
        await loadMLStatus();
      } catch (e) { toast(e.message, "err"); }
    });
    $("#btn-micro-generate")?.addEventListener("click", async () => {
      const prompt = ($("#micro-prompt-input")?.value || "").trim();
      if (!prompt) return;
      try {
        const r = await api("/api/ml/micro-generate", { method: "POST", body: { prompt, max_tokens: 80 } });
        const out = $("#micro-gen-out");
        out.textContent = r.text || r.output || JSON.stringify(r);
        out.classList.remove("hidden");
      } catch (e) { toast(e.message, "err"); }
    });

    $("#btn-lora-upload")?.addEventListener("click", () => $("#lora-file-input")?.click());
    $("#lora-file-input")?.addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      const fd = new FormData();
      fd.append("file", f);
      try {
        await api("/api/ml/lora/upload", { method: "POST", body: fd });
        toast("LoRA adapter uploaded!", "ok");
        await loadMLStatus();
      } catch (err) { toast(err.message, "err"); }
      e.target.value = "";
    });
    $("#lora-list")?.addEventListener("click", async (e) => {
      const b = e.target.closest(".btn-del-lora");
      if (!b) return;
      await api(`/api/ml/lora/${encodeURIComponent(b.dataset.lora)}`, { method: "DELETE" });
      await loadMLStatus();
    });
    $("#btn-export-qlora")?.addEventListener("click", async () => {
      try {
        const r = await api("/api/ml/lora/export-script", { method: "POST", body: {} });
        toast(`Exported QLoRA script: ${r.path || "ready"}`, "ok");
      } catch (e) { toast(e.message, "err"); }
    });

    $("#btn-dedup-datasets")?.addEventListener("click", async () => {
      const r = await api("/api/ml/datasets/deduplicate", { method: "POST" });
      toast(`Deduplicated datasets (removed ${r.removed || 0})`, "ok");
      await loadDatasets();
    });
    $("#dataset-list")?.addEventListener("click", async (e) => {
      const b = e.target.closest(".btn-del-sft");
      if (!b) return;
      await api(`/api/ml/datasets/sft/${b.dataset.idx}`, { method: "DELETE" });
      await loadDatasets();
    });

    $("#btn-eval-add")?.addEventListener("click", async () => {
      const name = ($("#eval-name")?.value || "").trim();
      const prompt = ($("#eval-prompt")?.value || "").trim();
      const kws = ($("#eval-keywords")?.value || "").split(",").map((s) => s.trim()).filter(Boolean);
      if (!name || !prompt) return toast("Enter test case name and prompt", "err");
      await api("/api/eval/cases", { method: "POST", body: { name, prompt, expected_keywords: kws } });
      $("#eval-name").value = ""; $("#eval-prompt").value = ""; $("#eval-keywords").value = "";
      toast("Eval case added!", "ok");
      await loadEvalCases();
    });
    $("#eval-list")?.addEventListener("click", async (e) => {
      const b = e.target.closest(".btn-del-eval");
      if (!b) return;
      await api(`/api/eval/cases/${b.dataset.caseId}`, { method: "DELETE" });
      await loadEvalCases();
    });
    $("#btn-eval-run")?.addEventListener("click", async () => {
      toast("Running Before/After Eval Suite...");
      try {
        const r = await api("/api/eval/run", { method: "POST", body: {} });
        if ($("#eval-results")) {
          $("#eval-results").textContent = `Base: ${r.base_avg_pct ?? 0}% â†’ Trained: ${r.trained_avg_pct ?? 0}% (Î” ${r.delta_pct >= 0 ? "+" : ""}${r.delta_pct ?? 0}%)`;
        }
        toast("Eval suite finished!", "ok");
      } catch (e) { toast(e.message, "err"); }
    });
    $("#btn-eval-quality-gate")?.addEventListener("click", async () => {
      const btn = $("#btn-eval-quality-gate");
      if (btn) btn.disabled = true;
      toast("Running 5-dimension Real-Model Quality & Regression Gate...");
      try {
        const r = await api("/api/eval/quality-gate", { method: "POST", body: { use_llm_judge: true } });
        const box = $("#eval-results");
        if (box) {
          const baseNote = r.baseline_pct != null ? ` Â· Baseline: ${r.baseline_pct}% (${r.delta_vs_baseline >= 0 ? "+" : ""}${r.delta_vs_baseline}%)` : "";
          const rows = (r.results || []).map((c) => `${c.passed ? "âœ…" : "âš ï¸"} ${c.name}: ${c.score_pct}%${c.issues?.length ? ` (${c.issues.join("; ")})` : ""}`).join("\n");
          box.innerHTML = `<strong>${r.passed ? "âœ… Quality Gate PASSED" : "âš ï¸ Quality Gate Flagged"}: ${r.avg_score_pct}% (${r.cases_passed}/${r.cases_total} cases)${esc(baseNote)}</strong><pre class="code-out mt-6">${esc(rows)}</pre>`;
        }
        toast(r.passed ? `Quality Gate PASSED (${r.avg_score_pct}%)!` : `Quality Gate scored ${r.avg_score_pct}%`, r.passed ? "ok" : "err");
      } catch (e) { toast(e.message, "err"); }
      finally { if (btn) btn.disabled = false; }
    });

    // Hardware & Storage
    $("#rng-ram-budget")?.addEventListener("input", (e) => { $("#lbl-ram-budget").textContent = e.target.value; });
    $("#rng-storage-budget")?.addEventListener("input", (e) => { $("#lbl-storage-budget").textContent = e.target.value; });
    $("#btn-save-hw-limits")?.addEventListener("click", async () => {
      try {
        await api("/api/hardware/limits", {
          method: "POST",
          body: {
            ram_limit_gb: Number($("#rng-ram-budget").value),
            storage_limit_gb: Number($("#rng-storage-budget").value),
          },
        });
        toast("Hardware budgets saved!", "ok");
        await loadHardware();
      } catch (e) { toast(e.message, "err"); }
    });
    $("#btn-export-pack")?.addEventListener("click", async () => {
      try {
        const r = await api("/api/ml/export-pack", { method: "POST", body: { label: "backup" } });
        toast(`Backup exported: ${r.path || r.filename || "saved"}`, "ok");
      } catch (e) { toast(e.message, "err"); }
    });
    $("#btn-storage-discover")?.addEventListener("click", async () => {
      const r = await api("/api/storage/discover");
      const drives = r.drives || [];
      $("#storage-discovered").innerHTML = drives.length
        ? drives.map((d) => `<div class="list-row"><div class="list-row-body"><div class="list-row-title">${esc(d.mountpoint || d.path)}</div><div class="list-row-sub">${esc(d.free_gb || 0)} GB free</div></div></div>`).join("")
        : `<div class="empty-state">No removable drives detected.</div>`;
    });
    $("#btn-storage-connect-path")?.addEventListener("click", async () => {
      const path = ($("#storage-custom-path")?.value || "").trim();
      if (!path) return;
      try {
        await api("/api/storage/connect", { method: "POST", body: { kind: "physical", name: path, path } });
        $("#storage-custom-path").value = "";
        toast("Storage folder mounted!", "ok");
        await loadStorageConnections();
      } catch (e) { toast(e.message, "err"); }
    });
    $("#storage-connections-list")?.addEventListener("click", async (e) => {
      const b = e.target.closest(".btn-del-storage");
      if (!b) return;
      await api(`/api/storage/${encodeURIComponent(b.dataset.connId)}`, { method: "DELETE" });
      await loadStorageConnections();
    });

    // Settings & Safety + MCP Servers
    $("#btn-save-all-settings")?.addEventListener("click", saveAllSettings);

    // --- Synaptic Craft UX Polish: Warm Time-of-Day Greeting, Quiet Zero Badges & Ctrl+N ---
    (function initSynapticPolish() {
      const greetEl = $("#welcome-greeting");
      if (greetEl) {
        const hr = new Date().getHours();
        const phrase = hr < 12 ? "Good morning â€” what shall we explore?" : (hr < 18 ? "What can I help you build today?" : "Good evening â€” what are we working on?");
        greetEl.textContent = phrase;
      }
      // Hide cluttering "0" sidebar badges automatically whenever count is 0
      const syncZeroBadges = () => {
        $$(".nav-badge").forEach((b) => {
          if (b.id === "nav-badge-dev" || b.textContent.trim() === "DEV") return;
          const v = (b.textContent || "").trim();
          b.classList.toggle("is-zero", v === "0" || v === "");
        });
      };
      syncZeroBadges();
      const navEl = document.querySelector(".nav-menu");
      if (navEl && typeof MutationObserver !== "undefined") {
        new MutationObserver(syncZeroBadges).observe(navEl, { childList: true, subtree: true, characterData: true });
      }
      // Sync centered empty-chat hero layout (Claude / ChatGPT / Gemini style!)
      const chatTabEl = $("#tab-chat");
      const syncEmptyChatState = () => {
        if (!chatTabEl) return;
        const curHero = $("#welcome-hero");
        const hasHero = Boolean(curHero && !curHero.classList.contains("hidden"));
        const hasMsgs = Boolean(document.querySelector("#chat-messages .msg-row"));
        chatTabEl.classList.toggle("is-empty-chat", !hasMsgs && hasHero);
      };
      syncEmptyChatState();
      const msgHost = $("#chat-messages");
      if (msgHost && typeof MutationObserver !== "undefined") {
        new MutationObserver(syncEmptyChatState).observe(msgHost, { childList: true, subtree: true, attributes: true, attributeFilter: ["class"] });
      }
      // Ctrl+N -> Instant New Chat (ChatGPT / Claude / Antigravity standard)
      document.addEventListener("keydown", (e) => {
        if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "n") {
          const tag = (document.activeElement?.tagName || "").toLowerCase();
          if (tag !== "input" && tag !== "textarea") {
            e.preventDefault();
            $("#btn-new-chat")?.click();
          }
        }
      });
    })();
    $("#btn-download-draft-accel")?.addEventListener("click", async () => {
      const btn = $("#btn-download-draft-accel");
      if (btn) { btn.disabled = true; btn.textContent = "Downloading (~400 MB)â€¦"; }
      try {
        await api("/api/models/download", { method: "POST", body: { model_id: "qwen3-0.6b-q4_k_m" } });
        toast("Started downloading Qwen3-0.6B Draft Accelerator! Check AI Models for progress.", "ok");
      } catch (err) {
        toast(err.message || "Could not start draft model download (enable Online Mode first).", "err");
      } finally {
        if (btn) { btn.disabled = false; btn.textContent = "âš¡ Download Qwen3-0.6B"; }
      }
    });

    // --- Appearance & Custom Color Palette Engine (11 Prebuilt + Component Pickers + Saved Presets) ---
    const COLOR_PALETTES = [
      { id: "emerald_synaptic", name: "Emerald Synaptic", baseTheme: "dark", colors: { "--bg-canvas": "#060d0b", "--bg-sidebar": "#0a1512", "--bg-surface": "#10201b", "--bg-elevated": "#162b24", "--bg-input": "#08110f", "--text-1": "#f2faf7", "--text-2": "#94b0a7", "--accent": "#2dd4bf" } },
      { id: "midnight_cobalt", name: "Midnight Cobalt", baseTheme: "dark", colors: { "--bg-canvas": "#070b14", "--bg-sidebar": "#0c1322", "--bg-surface": "#121c30", "--bg-elevated": "#192640", "--bg-input": "#090f1c", "--text-1": "#f1f5f9", "--text-2": "#94a3b8", "--accent": "#38bdf8" } },
      { id: "obsidian_violet", name: "Obsidian Violet", baseTheme: "dark", colors: { "--bg-canvas": "#0b0812", "--bg-sidebar": "#120d1e", "--bg-surface": "#1a132b", "--bg-elevated": "#231a38", "--bg-input": "#0e0a18", "--text-1": "#f5f3ff", "--text-2": "#a89ec9", "--accent": "#a78bfa" } },
      { id: "cyber_amber", name: "Cyber Amber", baseTheme: "dark", colors: { "--bg-canvas": "#0e0b07", "--bg-sidebar": "#17120c", "--bg-surface": "#211a11", "--bg-elevated": "#2b2216", "--bg-input": "#120e09", "--text-1": "#fef9ee", "--text-2": "#bda98b", "--accent": "#f59e0b" } },
      { id: "crimson_ops", name: "Crimson Ops", baseTheme: "dark", colors: { "--bg-canvas": "#0d080a", "--bg-sidebar": "#160d11", "--bg-surface": "#211319", "--bg-elevated": "#2c1a22", "--bg-input": "#110a0d", "--text-1": "#fff1f2", "--text-2": "#bfa0a8", "--accent": "#fb7185" } },
      { id: "nordic_frost", name: "Nordic Frost", baseTheme: "dark", colors: { "--bg-canvas": "#1d222b", "--bg-sidebar": "#242a35", "--bg-surface": "#2e3543", "--bg-elevated": "#384152", "--bg-input": "#1a1f27", "--text-1": "#eceff4", "--text-2": "#aab6c8", "--accent": "#88c0d0" } },
      { id: "solarized_ink", name: "Solarized Ink", baseTheme: "dark", colors: { "--bg-canvas": "#002b36", "--bg-sidebar": "#073642", "--bg-surface": "#0b414f", "--bg-elevated": "#104e5e", "--bg-input": "#00232c", "--text-1": "#eee8d5", "--text-2": "#93a1a1", "--accent": "#2aa198" } },
      { id: "forest_moss", name: "Forest Moss", baseTheme: "dark", colors: { "--bg-canvas": "#08100a", "--bg-sidebar": "#0f1c12", "--bg-surface": "#16291b", "--bg-elevated": "#1e3624", "--bg-input": "#0b150d", "--text-1": "#effaf1", "--text-2": "#95b59d", "--accent": "#84cc16" } },
      { id: "rose_quartz", name: "Rose Quartz Dark", baseTheme: "dark", colors: { "--bg-canvas": "#120911", "--bg-sidebar": "#1c0f1b", "--bg-surface": "#261525", "--bg-elevated": "#331c31", "--bg-input": "#150b14", "--text-1": "#fdf2f8", "--text-2": "#c49db9", "--accent": "#f472b6" } },
      { id: "paper_light", name: "Paper Light", baseTheme: "light", colors: { "--bg-canvas": "#f5faf8", "--bg-sidebar": "#eaf3ef", "--bg-surface": "#ffffff", "--bg-elevated": "#eef6f3", "--bg-input": "#ffffff", "--text-1": "#0a1714", "--text-2": "#4b5563", "--accent": "#0f766e" } },
      { id: "warm_sand_light", name: "Warm Sand Light", baseTheme: "light", colors: { "--bg-canvas": "#faf6f0", "--bg-sidebar": "#f2eadf", "--bg-surface": "#ffffff", "--bg-elevated": "#f6efe5", "--bg-input": "#ffffff", "--text-1": "#1c1917", "--text-2": "#57534e", "--accent": "#d97706" } },
    ];
    const PALETTE_CSS_KEYS = ["--bg-canvas", "--bg-sidebar", "--bg-surface", "--bg-elevated", "--bg-input", "--text-1", "--text-2", "--accent"];

    function _hexToRgba(hex, alpha) {
      const h = String(hex || "").replace("#", "");
      if (h.length !== 6) return `rgba(45, 212, 191, ${alpha})`;
      const r = parseInt(h.slice(0, 2), 16), g = parseInt(h.slice(2, 4), 16), b = parseInt(h.slice(4, 6), 16);
      return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
    function _contrastFg(hex) {
      const h = String(hex || "").replace("#", "");
      if (h.length !== 6) return "#060d0b";
      const lum = (0.299 * parseInt(h.slice(0, 2), 16) + 0.587 * parseInt(h.slice(2, 4), 16) + 0.114 * parseInt(h.slice(4, 6), 16)) / 255;
      return lum > 0.58 ? "#0a0f0d" : "#ffffff";
    }

    function applyColorPalette(schemeId, customOverrides = {}, baseThemeOverride = null) {
      const allPresets = [...COLOR_PALETTES, ...(state.savedPalettes || [])];
      const found = allPresets.find((p) => p.id === schemeId) || COLOR_PALETTES[0];
      const baseTheme = baseThemeOverride || found.baseTheme || "dark";
      document.documentElement.dataset.theme = baseTheme;
      const merged = { ...(found.colors || {}), ...(customOverrides || {}) };
      const rootStyle = document.documentElement.style;
      PALETTE_CSS_KEYS.forEach((k) => {
        if (merged[k]) rootStyle.setProperty(k, merged[k]);
      });
      if (merged["--accent"]) {
        rootStyle.setProperty("--accent-hover", merged["--accent"]);
        rootStyle.setProperty("--accent-soft", _hexToRgba(merged["--accent"], 0.15));
        rootStyle.setProperty("--accent-fg", _contrastFg(merged["--accent"]));
        rootStyle.setProperty("--cyan", merged["--accent"]);
        rootStyle.setProperty("--cyan-soft", _hexToRgba(merged["--accent"], 0.12));
      }
      state.colorScheme = found.id;
      state.customColors = { ...merged };
      // Sync color picker inputs
      $$("[data-css-var]").forEach((inp) => {
        const k = inp.dataset.cssVar;
        if (merged[k]) inp.value = merged[k];
      });
      renderPaletteGrids();
    }

    function renderPaletteGrids() {
      const makeCard = (p, removable = false) => {
        const c = p.colors || {};
        const act = state.colorScheme === p.id ? "active" : "";
        return `
          <div class="palette-card ${act}" data-palette-id="${esc(p.id)}">
            <div class="row-between">
              <div class="palette-dots">
                <span class="palette-dot" style="background:${esc(c["--bg-canvas"] || "#111")}"></span>
                <span class="palette-dot" style="background:${esc(c["--bg-surface"] || "#222")}"></span>
                <span class="palette-dot" style="background:${esc(c["--accent"] || "#2dd4bf")}"></span>
                <span class="palette-dot" style="background:${esc(c["--text-1"] || "#fff")}"></span>
              </div>
              ${removable ? `<button type="button" class="btn btn-ghost btn-xs btn-del-saved-palette" data-del-pid="${esc(p.id)}" title="Delete preset" style="padding:0 4px;">âœ•</button>` : ""}
            </div>
            <div class="palette-name">${esc(p.name)}</div>
          </div>
        `;
      };
      const grid = $("#palette-presets-grid");
      if (grid) grid.innerHTML = COLOR_PALETTES.map((p) => makeCard(p, false)).join("");
      const savedHost = $("#palette-saved-list");
      if (savedHost) {
        const saved = state.savedPalettes || [];
        savedHost.innerHTML = saved.length ? saved.map((p) => makeCard(p, true)).join("") : "";
      }
    }

    function syncPaletteFromConfig(appCfg) {
      state.savedPalettes = Array.isArray(appCfg.saved_palettes) ? appCfg.saved_palettes : [];
      const sid = appCfg.color_scheme || (appCfg.theme === "light" ? "paper_light" : "emerald_synaptic");
      const custom = (appCfg.custom_colors && typeof appCfg.custom_colors === "object") ? appCfg.custom_colors : {};
      applyColorPalette(sid, custom);
    }

    async function persistColorPalette(toastMsg = "Color palette saved!") {
      try {
        const baseTheme = document.documentElement.dataset.theme || "dark";
        await api("/api/config", {
          method: "POST",
          body: {
            app: {
              theme: baseTheme,
              color_scheme: state.colorScheme || "emerald_synaptic",
              custom_colors: state.customColors || {},
              saved_palettes: state.savedPalettes || [],
            },
          },
        });
        if (state.config?.app) {
          state.config.app.theme = baseTheme;
          state.config.app.color_scheme = state.colorScheme;
          state.config.app.custom_colors = { ...(state.customColors || {}) };
          state.config.app.saved_palettes = [...(state.savedPalettes || [])];
        }
        toast(toastMsg, "ok");
      } catch (err) {
        toast(err.message || "Could not save color palette", "err");
      }
    }

    const _onPaletteClick = (e) => {
      const del = e.target.closest(".btn-del-saved-palette");
      if (del && del.dataset.delPid) {
        e.stopPropagation();
        state.savedPalettes = (state.savedPalettes || []).filter((p) => p.id !== del.dataset.delPid);
        renderPaletteGrids();
        persistColorPalette("Deleted custom color preset");
        return;
      }
      const card = e.target.closest(".palette-card");
      if (!card || !card.dataset.paletteId) return;
      applyColorPalette(card.dataset.paletteId, {});
    };
    $("#palette-presets-grid")?.addEventListener("click", _onPaletteClick);
    $("#palette-saved-list")?.addEventListener("click", _onPaletteClick);

    $$("[data-css-var]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const k = inp.dataset.cssVar;
        const next = { ...(state.customColors || {}), [k]: inp.value };
        state.customColors = next;
        document.documentElement.style.setProperty(k, inp.value);
        if (k === "--accent") {
          document.documentElement.style.setProperty("--accent-hover", inp.value);
          document.documentElement.style.setProperty("--accent-soft", _hexToRgba(inp.value, 0.15));
          document.documentElement.style.setProperty("--accent-fg", _contrastFg(inp.value));
          document.documentElement.style.setProperty("--cyan", inp.value);
        }
      });
    });

    $("#btn-palette-save")?.addEventListener("click", () => persistColorPalette("Saved your color palette!"));
    $("#btn-palette-reset")?.addEventListener("click", () => {
      applyColorPalette("emerald_synaptic", {});
      persistColorPalette("Reset to default Emerald Synaptic palette");
    });
    $("#btn-palette-save-preset")?.addEventListener("click", () => {
      const name = ($("#palette-custom-name")?.value || "").trim();
      if (!name) return toast("Enter a name for your custom color scheme first.", "err");
      const pid = `custom_${Date.now()}`;
      const preset = {
        id: pid,
        name: name.slice(0, 32),
        baseTheme: document.documentElement.dataset.theme || "dark",
        colors: { ...(state.customColors || {}) },
      };
      state.savedPalettes = [...(state.savedPalettes || []), preset];
      state.colorScheme = pid;
      if ($("#palette-custom-name")) $("#palette-custom-name").value = "";
      renderPaletteGrids();
      persistColorPalette(`Saved custom preset "${preset.name}"!`);
    });
    $("#set-developer-mode")?.addEventListener("change", async (e) => {
      const enabled = Boolean(e.target.checked);
      applyDeveloperModeUI(enabled);
      try {
        await api("/api/config", { method: "POST", body: { app: { developer_mode: enabled } } });
        if (state.config?.app) state.config.app.developer_mode = enabled;
        toast(enabled ? "Developer Mode ON â€” Dev Studio unlocked in sidebar" : "Developer Mode OFF â€” Dev Studio hidden", "ok");
      } catch (err) {
        toast(err.message || "Could not toggle Developer Mode", "err");
      }
    });

    function applyDeveloperModeUI(enabled) {
      const navBtn = $("#nav-btn-dev-studio");
      if (navBtn) navBtn.classList.toggle("hidden", !enabled);
      if (!enabled && state.activeTab === "dev-studio") switchTab("chat");
    }

    state.devStudioMode = "patch";
    $$(".dev-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.devStudioMode = btn.dataset.devMode || "patch";
        $$(".dev-mode-btn").forEach((b) => {
          const isAct = b === btn;
          b.classList.toggle("active", isAct);
          b.classList.toggle("btn-primary", isAct);
          b.classList.toggle("btn-ghost", !isAct);
        });
      });
    });

    let _devRebuildPoll = null;
    async function pollDevRebuildStatus() {
      try {
        const st = await api("/api/self-code/rebuild/status");
        const banner = $("#dev-rebuild-banner");
        if (!banner) return;
        if (!st || st.status === "idle") {
          banner.classList.add("hidden");
          return;
        }
        banner.classList.remove("hidden");
        if ($("#dev-rebuild-title")) $("#dev-rebuild-title").textContent = `Rebuild: ${String(st.status || "").toUpperCase()}`;
        if ($("#dev-rebuild-msg")) $("#dev-rebuild-msg").textContent = st.message || "";
        if ($("#dev-rebuild-pct")) $("#dev-rebuild-pct").textContent = `${st.pct || 0}%`;
        if ($("#dev-rebuild-script")) {
          $("#dev-rebuild-script").innerHTML = st.updater_script
            ? `Updater script ready: <code>${esc(st.updater_script)}</code>`
            : (st.error ? `<span style="color:var(--err,#ef4444);">${esc(st.error.slice(0, 260))}</span>` : "");
        }
        if (st.status === "done" || st.status === "error") {
          if (_devRebuildPoll) { clearInterval(_devRebuildPoll); _devRebuildPoll = null; }
        }
      } catch (_) {}
    }

    async function loadDevStudioStatus() {
      try {
        const [st, diag] = await Promise.all([
          api("/api/self-code/status"),
          api("/api/self-code/diagnostics"),
        ]);
        const onlinePeers = Number(st.online_mesh_peers || 0);
        if ($("#dev-mesh-peers-hint")) {
          $("#dev-mesh-peers-hint").textContent = `Use connected mesh nodes for architecture advice on large refactors (${onlinePeers} online)`;
        }
        const rt = diag.runtime || {};
        if ($("#dev-health-summary")) {
          $("#dev-health-summary").innerHTML = `
            <div><strong>Runtime:</strong> ${rt.is_frozen_exe ? "Packaged <code>jelSI.exe</code>" : "Source Python"} Â· <strong>Live Web Override:</strong> ${rt.live_web_override ? "Active âœ“" : "Off"}</div>
            <div class="mt-4"><strong>Source Repo:</strong> <code>${esc(rt.source_root || "Not configured")}</code></div>
            <div class="mt-4"><strong>Engine:</strong> ${rt.engine_running ? "Running âœ“" : "Stopped"} Â· <code>${esc(rt.active_model || "none")}</code> Â· ctx ${esc(rt.context_length || "")}</div>
          `;
        }
        const errHost = $("#dev-errors-list");
        const errs = diag.recent_errors || [];
        if (errHost) {
          errHost.innerHTML = errs.length
            ? errs.map((e) => `<div class="list-row"><div class="list-row-body"><div class="muted-xs">${esc(String(e.timestamp || "").slice(0, 19))} Â· ${esc(e.source || "runtime")}</div><div style="font-size:12px;">${esc(e.preview || "")}</div></div></div>`).join("")
            : `<div class="empty-state">No recent runtime errors recorded.</div>`;
        }
        const bkHost = $("#dev-backups-list");
        const bks = st.backups || [];
        if (bkHost) {
          bkHost.innerHTML = bks.length
            ? bks.map((b) => `
              <div class="list-row">
                <div class="list-row-body">
                  <div class="list-row-title"><code>${esc(b.backup_id)}</code></div>
                  <div class="muted-xs">${esc(b.summary || "")} (${(b.files || []).length} file${(b.files || []).length === 1 ? "" : "s"})</div>
                </div>
                <div class="list-row-actions">
                  <button type="button" class="btn btn-ghost btn-xs btn-dev-rollback-id" data-backup-id="${esc(b.backup_id)}">Rollback</button>
                </div>
              </div>
            `).join("")
            : `<div class="empty-state">No self-code backups yet.</div>`;
        }
        await pollDevRebuildStatus();
      } catch (err) {
        if ($("#dev-health-summary")) $("#dev-health-summary").textContent = `Could not load diagnostics: ${err.message}`;
      }
    }

    async function runDevStudioAction(mode, promptText = "", backupId = "") {
      const btn = $("#btn-dev-run");
      const stLbl = $("#dev-run-status");
      const outEl = $("#dev-studio-output");
      if (btn) btn.disabled = true;
      if (stLbl) stLbl.textContent = mode === "diagnose" ? "Running live diagnosticsâ€¦" : (mode === "patch" ? "Running autonomous self-repair loopâ€¦" : "Workingâ€¦");
      try {
        const res = await api("/api/self-code/chat", {
          method: "POST",
          body: {
            mode,
            prompt: promptText,
            use_mesh: Boolean($("#dev-use-mesh")?.checked),
            backup_id: backupId,
          },
        });
        if (outEl) {
          outEl.innerHTML = typeof renderMarkdown === "function"
            ? renderMarkdown(res.content || "(No output)")
            : `<pre class="doc-viewer-pre">${esc(res.content || "")}</pre>`;
        }
        if (res.status === "applied") toast("Self-code patch applied & verified!", "ok");
        else if (res.status === "rolled_back") toast("Rolled back self-code snapshot.", "ok");
        else if (res.status === "rebuilding") {
          toast("Pre-flight tests & Windows rebuild started!", "ok");
          if (!_devRebuildPoll) _devRebuildPoll = setInterval(pollDevRebuildStatus, 3000);
        }
        await loadDevStudioStatus();
      } catch (err) {
        if (outEl) outEl.innerHTML = `<div class="empty-state" style="color:var(--err,#ef4444);">${esc(err.message || "Dev Studio request failed")}</div>`;
        toast(err.message || "Dev Studio request failed", "err");
      } finally {
        if (btn) btn.disabled = false;
        if (stLbl) stLbl.textContent = "";
      }
    }

    $("#btn-dev-refresh")?.addEventListener("click", loadDevStudioStatus);
    $("#btn-dev-run")?.addEventListener("click", () => {
      const p = ($("#dev-studio-prompt")?.value || "").trim();
      runDevStudioAction(state.devStudioMode || "patch", p);
    });
    $("#btn-dev-undo-last")?.addEventListener("click", () => runDevStudioAction("rollback", ""));
    $("#btn-dev-rebuild")?.addEventListener("click", () => runDevStudioAction("rebuild", ""));
    $("#dev-backups-list")?.addEventListener("click", (e) => {
      const rb = e.target.closest(".btn-dev-rollback-id");
      if (rb && rb.dataset.backupId) runDevStudioAction("rollback", "", rb.dataset.backupId);
    });
    $("#mcp-transport")?.addEventListener("change", (e) => {
      const isHttp = e.target.value === "http";
      $("#mcp-stdio-fields")?.classList.toggle("hidden", isHttp);
      $("#mcp-http-fields")?.classList.toggle("hidden", !isHttp);
    });
    $("#btn-mcp-add")?.addEventListener("click", async () => {
      const name = ($("#mcp-name")?.value || "").trim();
      const transport = $("#mcp-transport")?.value || "stdio";
      const command = ($("#mcp-cmd")?.value || "").trim();
      const args = ($("#mcp-args")?.value || "").trim();
      const url = ($("#mcp-url")?.value || "").trim();
      if (!name) return toast("Enter an MCP Server Name", "err");
      try {
        const r = await api("/api/mcp/servers", { method: "POST", body: { name, transport, command, args, url, enabled: true } });
        state.mcpServers = r.servers || [];
        renderMcpServers();
        ["mcp-name", "mcp-cmd", "mcp-args", "mcp-url"].forEach((id) => { const el = document.getElementById(id); if (el) el.value = ""; });
        toast(`Added MCP server "${name}" â€” click Test to discover tools!`, "ok");
      } catch (e) { toast(e.message, "err"); }
    });
    $("#mcp-servers-list")?.addEventListener("click", async (e) => {
      const testBtn = e.target.closest(".btn-mcp-test");
      if (testBtn) {
        try {
          const r = await api(`/api/mcp/servers/${encodeURIComponent(testBtn.dataset.mcpId)}/test`, { method: "POST" });
          await loadMcpServers();
          toast(r.ok ? `Connected! Discovered ${(r.tools || []).length} MCP tools.` : (r.error || "MCP test failed"), r.ok ? "ok" : "err");
        } catch (err) { toast(err.message, "err"); }
        return;
      }
      const delBtn = e.target.closest(".btn-mcp-del");
      if (delBtn) {
        await api(`/api/mcp/servers/${encodeURIComponent(delBtn.dataset.mcpId)}`, { method: "DELETE" });
        await loadMcpServers();
        toast("MCP server removed", "ok");
      }
    });
    $("#btn-gr-test")?.addEventListener("click", async () => {
      const text = ($("#gr-test-input")?.value || "").trim();
      if (!text) return;
      const r = await api("/api/guardrails/test", { method: "POST", body: { text } });
      const out = $("#gr-test-out");
      out.textContent = JSON.stringify(r, null, 2);
      out.classList.remove("hidden");
    });
    $("#btn-gr-clear-audit")?.addEventListener("click", async () => {
      await api("/api/guardrails/audit", { method: "DELETE" });
      await loadGuardrailAudit();
    });

    // Document, Chart & Diagram Studio bindings
    $("#btn-composer-studio")?.addEventListener("click", () => openDocStudioModal(state.studioFormat || "pptx"));
    $("#studio-format-grid")?.addEventListener("click", (e) => {
      const btn = e.target.closest(".studio-fmt-btn");
      if (!btn) return;
      state.studioFormat = btn.dataset.studioFmt || "pptx";
      $$(".studio-fmt-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });
    $("#btn-studio-generate")?.addEventListener("click", runDocStudioGenerate);
    $("#btn-studio-refresh-exports")?.addEventListener("click", loadStudioExports);
    $("#btn-doc-viewer-open-native")?.addEventListener("click", () => {
      if (state._activeViewerFilename) openExportNatively(state._activeViewerFilename);
    });
    $("#btn-doc-viewer-revise")?.addEventListener("click", async () => {
      const tweak = ($("#doc-viewer-revise-input")?.value || "").trim();
      if (!tweak) return toast("Describe the change you want before regenerating.", "err");
      const meta = state._activeViewerMeta || (state.studioHistory || []).find((x) => x.filename === state._activeViewerFilename) || null;
      if (!meta) {
        closeModal("modal-doc-viewer");
        openDocStudioModal(state.studioFormat || "docx", state._activeViewerFilename || "", `Revision requested:\n${tweak}`);
        return;
      }
      const updatedInstr = `${meta.instructions || ""}\n\nUSER REVISION REQUEST (APPLY CAREFULLY):\n${tweak}`.trim();
      if ($("#doc-viewer-revise-input")) $("#doc-viewer-revise-input").value = "";
      closeModal("modal-doc-viewer");
      openDocStudioModal(meta.format || state.studioFormat || "chart", meta.topic || meta.title || "", updatedInstr);
      setTimeout(() => runDocStudioGenerate(), 60);
    });
    $("#doc-viewer-revise-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        $("#btn-doc-viewer-revise")?.click();
      }
    });
    // Forward uncaught frontend JS errors into jelSI's live Self-Diagnostics ring buffer
    const _reportClientErr = (msg, source = "", stack = "") => {
      try {
        fetch("/api/self-code/client-error", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: String(msg || "").slice(0, 400), source: String(source || "").slice(0, 140), stack: String(stack || "").slice(0, 800) }),
        }).catch(() => {});
      } catch (_) {}
    };
    window.addEventListener("error", (ev) => {
      _reportClientErr(ev?.message || "JS Error", `${ev?.filename || ""}:${ev?.lineno || 0}`, ev?.error?.stack || "");
    });
    window.addEventListener("unhandledrejection", (ev) => {
      const r = ev?.reason;
      _reportClientErr(r?.message || String(r || "Unhandled rejection"), "promise", r?.stack || "");
    });
    document.addEventListener("click", (e) => {
      const viewBtn = e.target.closest(".btn-view-export");
      if (viewBtn && viewBtn.dataset.filename) {
        openDocumentViewer(viewBtn.dataset.filename);
        return;
      }
      const toggleInlineBtn = e.target.closest(".btn-toggle-inline-preview");
      if (toggleInlineBtn) {
        const body = toggleInlineBtn.closest(".inline-doc-card")?.querySelector(".inline-doc-body");
        if (body) {
          const isHidden = body.classList.toggle("hidden");
          toggleInlineBtn.textContent = isHidden ? "Show Preview" : "Hide Preview";
        }
        return;
      }
      const openAppBtn = e.target.closest(".btn-open-native-export");
      if (openAppBtn && openAppBtn.dataset.filename) {
        openExportNatively(openAppBtn.dataset.filename);
      }
    });
    $("#studio-exports-list")?.addEventListener("click", async (e) => {
      const loadBtn = e.target.closest(".btn-load-studio-history");
      if (loadBtn) {
        const item = (state.studioHistory || [])[Number(loadBtn.dataset.histIdx)];
        if (item) {
          const fmt = String(item.format || "docx").toLowerCase();
          if (["pptx", "docx", "xlsx", "pdf", "chart", "diagram"].includes(fmt)) {
            state.studioFormat = fmt;
            $$(".studio-fmt-btn").forEach((b) => b.classList.toggle("active", b.dataset.studioFmt === fmt));
          }
          if ($("#studio-topic")) $("#studio-topic").value = item.topic || item.title || "";
          if ($("#studio-instructions")) $("#studio-instructions").value = item.instructions || "";
          if (item.theme && $("#studio-theme")) $("#studio-theme").value = item.theme;
          if ($("#studio-include-charts") && typeof item.include_charts === "boolean") $("#studio-include-charts").checked = item.include_charts;
          if ($("#studio-include-diagrams") && typeof item.include_diagrams === "boolean") $("#studio-include-diagrams").checked = item.include_diagrams;
          toast(`Loaded "${item.title || item.filename}" into Document Studio`, "ok");
        }
        return;
      }
      const chatBtn = e.target.closest(".btn-open-studio-chat");
      if (chatBtn && chatBtn.dataset.convId) {
        closeModal("modal-doc-studio");
        await selectConversation(Number(chatBtn.dataset.convId));
        return;
      }
      const del = e.target.closest(".btn-del-export");
      if (!del) return;
      try {
        await api(`/api/exports/${encodeURIComponent(del.dataset.filename)}`, { method: "DELETE" });
        toast("Deleted exported file", "ok");
        await loadStudioExports();
      } catch (err) { toast(err.message, "err"); }
    });

    // jelMesh Interactive NodeMap & Collaborative Task Runner bindings
    $("#btn-nodemap-refresh")?.addEventListener("click", () => { probeAndSyncCluster(true); loadMeshModelRecommendation(); loadWanInvites(); });
    $("#btn-collab-sync-jobs")?.addEventListener("click", () => probeAndSyncCluster(true));
    $("#btn-node-drop-continue")?.addEventListener("click", () => resolveNodeDropDecision("continue"));
    $("#btn-node-drop-pause")?.addEventListener("click", () => resolveNodeDropDecision("pause"));
    $("#btn-mesh-resume-check")?.addEventListener("click", async () => {
      const jid = state._pausedMeshJobId;
      if (!jid) return;
      try {
        const res = await api(`/api/cluster/collab/jobs/${encodeURIComponent(jid)}/resume`, { method: "POST", body: { force_continue: false } });
        if (res.reconnected === false) {
          toast(`Still offline: ${(res.still_waiting_for || []).join(", ")}. Click 'Continue Now (Lower Model)' to finish without them.`, "err");
        } else {
          $("#mesh-paused-banner")?.classList.add("hidden");
          renderLatestBeehiveResult(res);
          toast("Nodes reconnected â€” mesh project resumed and completed!", "ok");
        }
      } catch (err) { toast(err.message, "err"); }
    });
    $("#btn-mesh-resume-fallback")?.addEventListener("click", async () => {
      const jid = state._pausedMeshJobId;
      if (!jid) return;
      const fb = state._pausedMeshPlan?.default_fallback_model?.filename || $("#mesh-model-select")?.value || "";
      try {
        toast(`Resuming project with ${fb || "lower-tier model"}...`);
        const res = await api(`/api/cluster/collab/jobs/${encodeURIComponent(jid)}/resume`, { method: "POST", body: { force_continue: true, fallback_model: fb } });
        $("#mesh-paused-banner")?.classList.add("hidden");
        renderLatestBeehiveResult(res);
        toast("Mesh project completed on remaining nodes!", "ok");
      } catch (err) { toast(err.message, "err"); }
    });
    $("#btn-wan-detect-addr")?.addEventListener("click", async () => {
      const btn = $("#btn-wan-detect-addr");
      if (btn) btn.disabled = true;
      try {
        const info = await api("/api/cluster/wan/detect?allow_public=1");
        if (info.is_wan && info.endpoint) {
          if ($("#wan-public-endpoint")) $("#wan-public-endpoint").value = info.endpoint;
          if ($("#wan-detect-hint")) $("#wan-detect-hint").textContent = info.hint || `Detected WAN: ${info.endpoint}`;
          toast(`Located WAN address (${info.mode}): ${info.endpoint}`, "ok");
        } else {
          if ($("#wan-detect-hint")) $("#wan-detect-hint").textContent = info.hint || "No WAN/public IP detected â€” only local LAN address found.";
          toast("Could not detect a public WAN address (only local LAN IP found). Check internet access or start Tailscale.", "err");
        }
      } catch (err) { toast(err.message, "err"); }
      finally { if (btn) btn.disabled = false; }
    });
    $("#btn-wan-create-invite")?.addEventListener("click", async () => {
      const endpoint = ($("#wan-public-endpoint")?.value || "").trim();
      const passphrase = ($("#wan-invite-passphrase")?.value || "").trim();
      try {
        const inv = await api("/api/cluster/invites/create", {
          method: "POST",
          body: {
            endpoint,
            passphrase,
            label: ($("#wan-invite-label")?.value || "").trim(),
            expires_hours: parseInt($("#wan-invite-hours")?.value || "72", 10),
            allow_delegation: Boolean($("#wan-scope-delegation")?.checked),
            allow_knowledge_share: Boolean($("#wan-scope-knowledge")?.checked),
            allow_rpc_pool: Boolean($("#wan-scope-rpc")?.checked),
          },
        });
        if (inv.endpoint && $("#wan-public-endpoint") && !endpoint) $("#wan-public-endpoint").value = inv.endpoint;
        if (inv.detected_wan?.hint && $("#wan-detect-hint")) $("#wan-detect-hint").textContent = inv.detected_wan.hint;
        $("#wan-invite-output")?.classList.remove("hidden");
        if ($("#wan-invite-token-out")) $("#wan-invite-token-out").value = inv.encrypted_key || inv.invite_token || "";
        if ($("#wan-auth-key-out")) $("#wan-auth-key-out").textContent = inv.auth_key || "";
        const pinRow = $("#wan-unlock-pin-row");
        if (inv.unlock_pin) {
          pinRow?.classList.remove("hidden");
          if ($("#wan-unlock-pin-out")) $("#wan-unlock-pin-out").textContent = inv.unlock_pin;
        } else {
          pinRow?.classList.add("hidden");
        }
        toast(inv.pqc_compliant ? "NIST PQC Hybrid connection key created (Scrypt + AES-256-GCM + ML-DSA-65)!" : "Encrypted connection key created!", "ok");
        await loadWanInvites();
      } catch (err) { toast(err.message, "err"); }
    });
    $("#btn-wan-copy-pin")?.addEventListener("click", () => {
      const pin = $("#wan-unlock-pin-out")?.textContent || "";
      if (pin && pin !== "--") copyText(pin, "Copied PQC Unlock PIN!");
    });
    $("#btn-wan-copy-invite")?.addEventListener("click", () => {
      const tok = $("#wan-invite-token-out")?.value || "";
      if (tok) copyText(tok, "Copied jelSI invite token + auth key!");
    });
    $("#wan-invites-list")?.addEventListener("click", async (e) => {
      const rev = e.target.closest(".btn-revoke-wan-invite");
      if (!rev) return;
      try {
        await api(`/api/cluster/invites/${encodeURIComponent(rev.dataset.inviteId)}`, { method: "DELETE" });
        toast("Authorization key revoked.", "ok");
        await loadWanInvites();
      } catch (err) { toast(err.message, "err"); }
    });
    $("#btn-wan-accept-invite")?.addEventListener("click", async () => {
      const invite = ($("#wan-accept-token")?.value || "").trim();
      if (!invite) return toast("Paste a remote jelsi-key:// or jelsi-invite:// token first", "err");
      try {
        const res = await api("/api/cluster/invites/accept", {
          method: "POST",
          body: {
            invite,
            passphrase: ($("#wan-accept-passphrase")?.value || "").trim(),
            auth_key: ($("#wan-accept-auth-key")?.value || "").trim(),
            nickname: ($("#wan-accept-nickname")?.value || "").trim(),
          },
        });
        if ($("#wan-accept-token")) $("#wan-accept-token").value = "";
        if ($("#wan-accept-passphrase")) $("#wan-accept-passphrase").value = "";
        if ($("#wan-accept-auth-key")) $("#wan-accept-auth-key").value = "";
        if ($("#wan-accept-nickname")) $("#wan-accept-nickname").value = "";
        toast(res.note || "Remote jelSI peer paired!", "ok");
        await loadCluster();
        await loadMeshModelRecommendation();
      } catch (err) { toast(err.message, "err"); }
    });
    $("#mesh-nodemap-canvas")?.addEventListener("click", (e) => {
      const nd = e.target.closest(".nodemap-node");
      if (nd) showNodeMapInspector(nd.dataset.nmId);
    });
    $("#mesh-nodemap-inspector")?.addEventListener("click", async (e) => {
      const saveBtn = e.target.closest(".btn-nm-save-nick");
      if (!saveBtn) return;
      const pid = saveBtn.dataset.peerId;
      const inp = $("#mesh-nodemap-inspector .nm-nick-input");
      const val = (inp?.value || "").trim();
      try {
        await api(`/api/cluster/peers/${encodeURIComponent(pid)}`, { method: "PATCH", body: { nickname: val } });
        toast(val ? `Nickname saved: "${val}"` : "Cleared local nickname (using shared display name)", "ok");
        await loadCluster();
        showNodeMapInspector(pid);
      } catch (err) { toast(err.message, "err"); }
    });
    $("#mesh-nodemap-inspector")?.addEventListener("change", async (e) => {
      const chk = e.target.closest(".nm-acl-del-chk");
      if (!chk) return;
      try {
        await api(`/api/cluster/peers/${encodeURIComponent(chk.dataset.peerId)}/acl`, {
          method: "PATCH",
          body: { allow_delegation: chk.checked },
        });
        toast(chk.checked ? "Peer enabled for Mesh Team tasks!" : "Peer disabled for Mesh Team tasks", "ok");
        await loadCluster();
      } catch (err) { toast(err.message, "err"); }
    });
    $("#mesh-jobs-search")?.addEventListener("input", () => renderCollabJobs());
    $("#btn-beehive-clear-followup")?.addEventListener("click", () => setBeehiveFollowUp(null));
    $$(".btn-beehive-quick").forEach((b) => {
      b.addEventListener("click", () => {
        const inp = $("#mesh-collab-prompt");
        if (inp) {
          inp.value = b.dataset.prompt || "";
          inp.focus();
          inp.setSelectionRange(inp.value.length, inp.value.length);
        }
      });
    });
    $("#mesh-collab-prompt")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        runBeehiveProject();
      }
    });
    $("#mesh-latest-result")?.addEventListener("click", (e) => {
      const viewBtn = e.target.closest(".btn-view-collab-job");
      if (viewBtn) return openCollabJobModal(viewBtn.dataset.jobId);
      const fuBtn = e.target.closest(".btn-followup-collab-job");
      if (fuBtn) {
        const job = (state.cluster.collabJobs || []).find((x) => x.job_id === fuBtn.dataset.jobId);
        if (job) setBeehiveFollowUp(job);
      }
    });
    $("#mesh-collab-jobs-list")?.addEventListener("click", async (e) => {
      const copyBtn = e.target.closest(".btn-copy-collab-prompt");
      if (copyBtn) {
        e.stopPropagation();
        const j = (state.cluster.collabJobs || []).find((x) => x.job_id === copyBtn.dataset.jobId);
        if (j) copyText(j.prompt || "", "Project prompt copied!");
        return;
      }
      const rerunBtn = e.target.closest(".btn-rerun-collab-job");
      if (rerunBtn) {
        e.stopPropagation();
        const j = (state.cluster.collabJobs || []).find((x) => x.job_id === rerunBtn.dataset.jobId);
        if (j?.prompt) {
          switchTab("collaborate");
          runBeehiveProject(j.prompt, "");
        }
        return;
      }
      const delBtn = e.target.closest(".btn-delete-collab-job");
      if (delBtn) {
        e.stopPropagation();
        if (!confirm("Delete this project from your local history?")) return;
        await api(`/api/cluster/collab/jobs/${encodeURIComponent(delBtn.dataset.jobId)}`, { method: "DELETE" });
        toast("Project removed from history", "ok");
        await loadCluster();
        return;
      }
      const btn = e.target.closest(".btn-view-collab-job");
      if (btn) {
        e.stopPropagation();
        return openCollabJobModal(btn.dataset.jobId);
      }
      const card = e.target.closest(".collab-project-card");
      if (card) openCollabJobModal(card.dataset.jobId);
    });
    $$(".collab-tab-btn").forEach((b) => {
      b.addEventListener("click", () => switchCollabModalTab(b.dataset.ctab));
    });
    $("#btn-collab-copy-prompt")?.addEventListener("click", () => {
      copyText(state._activeCollabJob?.prompt || "", "Original project prompt copied!");
    });
    $("#btn-collab-copy-output")?.addEventListener("click", () => {
      copyText(state._activeCollabOutput || "", "Compiled project output copied!");
    });
    $("#btn-collab-rerun")?.addEventListener("click", () => {
      const p = state._activeCollabJob?.prompt || "";
      if (!p) return;
      closeModal("modal-collab-job");
      switchTab("collaborate");
      runBeehiveProject(p, "");
    });
    $("#btn-open-collab-history")?.addEventListener("click", () => switchTab("collab-history"));
    $("#btn-open-collab-history-card")?.addEventListener("click", () => switchTab("collab-history"));
    $("#btn-back-to-collab")?.addEventListener("click", () => switchTab("collaborate"));
    $("#btn-back-to-collab-inline")?.addEventListener("click", () => switchTab("collaborate"));
    $("#btn-collab-followup")?.addEventListener("click", () => {
      if (state._activeCollabJob) setBeehiveFollowUp(state._activeCollabJob);
    });
    $("#btn-collab-delete")?.addEventListener("click", async () => {
      const jid = state._activeCollabJob?.job_id;
      if (!jid || !confirm("Delete this project from your local history?")) return;
      await api(`/api/cluster/collab/jobs/${encodeURIComponent(jid)}`, { method: "DELETE" });
      closeModal("modal-collab-job");
      toast("Project deleted", "ok");
      await loadCluster();
    });
    $("#btn-mesh-collab-run")?.addEventListener("click", () => runBeehiveProject());
    $("#btn-mesh-collab-cancel")?.addEventListener("click", () => openModal("modal-confirm-cancel-collab"));
    $("#btn-mesh-live-cancel")?.addEventListener("click", () => openModal("modal-confirm-cancel-collab"));
    $("#btn-confirm-cancel-collab-yes")?.addEventListener("click", () => confirmCancelMeshProject());

    // Document Studio cancel, RPC tensor pooling, native folder picker & Project Episodic Memory
    $("#btn-studio-cancel")?.addEventListener("click", () => cancelDocStudioGenerate());
    $("#btn-rpc-toggle")?.addEventListener("click", () => toggleRpcWorker());
    $("#chk-use-mesh-rpc-pool")?.addEventListener("change", async (e) => {
      try {
        await api("/api/config", { method: "POST", body: { cluster: { use_mesh_rpc_pool: Boolean(e.target.checked) } } });
        toast(e.target.checked ? "Mesh RPC memory pooling enabled (active on next model load)." : "Mesh RPC memory pooling disabled.", "ok");
      } catch (err) { toast(err.message, "err"); }
    });
    $("#btn-pick-workspace-dir")?.addEventListener("click", () => pickWorkspaceFolder());
    $("#btn-project-memory-refresh")?.addEventListener("click", () => loadProjectMemories());
    $("#btn-project-memory-add")?.addEventListener("click", () => addProjectMemory());
    $("#project-memory-list")?.addEventListener("click", async (e) => {
      const del = e.target.closest(".btn-del-project-mem");
      if (!del) return;
      try {
        await api(`/api/project-memory/${encodeURIComponent(del.dataset.epId)}`, { method: "DELETE" });
        await loadProjectMemories();
      } catch (err) { toast(err.message, "err"); }
    });

    // Slash commands, Voice, Artifact Preview Drawer, Git Safety, Diff Proposals, Skills & Automations
    // Tech-aware offline spellcheck bar for the main prompt entry field
    let _spellTimer = null;
    const _spellIgnored = new Set();
    const renderSpellBar = (issues) => {
      const bar = $("#chat-spell-bar");
      if (!bar) return;
      if (!issues || !issues.length) {
        bar.innerHTML = "";
        bar.classList.add("hidden");
        return;
      }
      bar.innerHTML = `<span class="spell-label">Spellcheck:</span>` + issues.map((it) => {
        const sug = (it.suggestions || [])[0] || "";
        if (!sug) return "";
        return `
          <span class="spell-chip" data-start="${it.start}" data-end="${it.end}" data-word="${esc(it.word)}" data-sug="${esc(sug)}">
            <span class="spell-wrong">${esc(it.word)}</span> â†’
            <button type="button" class="spell-fix-btn" title="Replace '${esc(it.word)}' with '${esc(sug)}'">${esc(sug)}</button>
            <button type="button" class="spell-ign-btn" title="Ignore '${esc(it.word)}'">âœ•</button>
          </span>
        `;
      }).join("");
      bar.classList.remove("hidden");
    };
    const scheduleChatSpellcheck = (val) => {
      if (_spellTimer) clearTimeout(_spellTimer);
      const txt = String(val || "");
      if (txt.trim().length < 3) {
        renderSpellBar([]);
        return;
      }
      _spellTimer = setTimeout(async () => {
        try {
          const res = await api("/api/spellcheck", {
            method: "POST",
            body: { text: txt, ignored: Array.from(_spellIgnored) },
          });
          // Only render if textarea hasn't changed while request was in flight
          if (($("#chat-input")?.value || "") === txt) {
            renderSpellBar(res.issues || []);
          }
        } catch (_) {}
      }, 360);
    };
    $("#chat-spell-bar")?.addEventListener("click", (e) => {
      const chip = e.target.closest(".spell-chip");
      if (!chip) return;
      const inp = $("#chat-input");
      if (!inp) return;
      if (e.target.closest(".spell-ign-btn")) {
        _spellIgnored.add((chip.dataset.word || "").toLowerCase());
        chip.remove();
        if (!$("#chat-spell-bar")?.querySelector(".spell-chip")) renderSpellBar([]);
        inp.focus();
        return;
      }
      if (e.target.closest(".spell-fix-btn")) {
        const start = Number(chip.dataset.start);
        const end = Number(chip.dataset.end);
        const sug = chip.dataset.sug || "";
        const val = inp.value || "";
        if (!Number.isNaN(start) && !Number.isNaN(end) && val.slice(start, end) === chip.dataset.word) {
          inp.value = val.slice(0, start) + sug + val.slice(end);
        } else {
          const rx = new RegExp(`\\b${chip.dataset.word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`);
          inp.value = val.replace(rx, sug);
        }
        inp.focus();
        scheduleChatSpellcheck(inp.value);
      }
    });

    $("#chat-input")?.addEventListener("input", (e) => {
      updateSlashCommandMenu(e.target.value);
      scheduleChatSpellcheck(e.target.value);
    });
    $("#slash-cmd-menu")?.addEventListener("click", (e) => {
      const pill = e.target.closest(".slash-cmd-pill");
      if (!pill) return;
      const inp = $("#chat-input");
      if (inp) { inp.value = pill.dataset.slashCmd || ""; inp.focus(); }
      $("#slash-cmd-menu")?.classList.add("hidden");
    });
    $("#btn-chat-voice")?.addEventListener("click", () => toggleVoiceDictation());
    $("#chat-messages")?.addEventListener("click", (e) => {
      const spk = e.target.closest(".btn-speak-msg");
      if (spk) { speakTextOffline(spk.dataset.speakText || ""); return; }
      const prv = e.target.closest(".btn-preview-artifact");
      if (prv) { openArtifactPreview(prv.dataset.rawContent || ""); return; }
    });
    $("#btn-artifact-close")?.addEventListener("click", () => $("#artifact-preview-drawer")?.classList.add("hidden"));
    $("#btn-artifact-copy")?.addEventListener("click", () => {
      if (state._activeArtifact?.code) copyTextReliable(state._activeArtifact.code, "Artifact copied!");
    });
    $("#btn-artifact-download")?.addEventListener("click", () => {
      if (!state._activeArtifact?.code) return;
      const blob = new Blob([state._activeArtifact.code], { type: "text/plain;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `jelsi-artifact.${state._activeArtifact.ext || "html"}`;
      a.click();
    });
    $("#btn-ws-git-status")?.addEventListener("click", () => loadWorkspaceGitStatus());
    $("#btn-ws-git-checkpoint")?.addEventListener("click", () => createWorkspaceGitCheckpoint());
    $("#btn-ws-proposals-refresh")?.addEventListener("click", () => loadWorkspaceProposals());
    $("#ws-proposals-list")?.addEventListener("click", async (e) => {
      const appBtn = e.target.closest(".btn-tx-approve");
      const rejBtn = e.target.closest(".btn-tx-reject");
      const rbBtn = e.target.closest(".btn-tx-rollback");
      try {
        if (appBtn) { await api(`/api/workspace/proposals/${encodeURIComponent(appBtn.dataset.txId)}/approve`, { method: "POST", body: {} }); toast("Changes atomically applied!", "ok"); await loadWorkspaceProposals(); await loadWorkspaceGitStatus(); }
        else if (rejBtn) { await api(`/api/workspace/proposals/${encodeURIComponent(rejBtn.dataset.txId)}/reject`, { method: "POST", body: {} }); toast("Proposal rejected.", "info"); await loadWorkspaceProposals(); }
        else if (rbBtn) { await api(`/api/workspace/proposals/${encodeURIComponent(rbBtn.dataset.txId)}/rollback`, { method: "POST", body: {} }); toast("Transaction rolled back cleanly!", "ok"); await loadWorkspaceProposals(); await loadWorkspaceGitStatus(); }
      } catch (err) { toast(err.message, "err"); }
    });
    $("#btn-skill-save")?.addEventListener("click", () => saveLocalSkill());
    $("#skills-list")?.addEventListener("click", async (e) => {
      const del = e.target.closest(".btn-del-skill");
      if (!del) return;
      await api(`/api/skills/${encodeURIComponent(del.dataset.slug)}`, { method: "DELETE" });
      await loadLocalSkills();
    });
    $("#btn-auto-create")?.addEventListener("click", () => createAutomationFromForm());
    $("#automations-list")?.addEventListener("click", async (e) => {
      const runB = e.target.closest(".btn-auto-run");
      const togB = e.target.closest(".btn-auto-toggle");
      const delB = e.target.closest(".btn-auto-del");
      try {
        if (runB) { toast("Running automationâ€¦", "info"); await api(`/api/automations/${encodeURIComponent(runB.dataset.aid)}/run`, { method: "POST", body: {} }); toast("Automation finished!", "ok"); await loadAutomations(); }
        else if (togB) { await api(`/api/automations/${encodeURIComponent(togB.dataset.aid)}`, { method: "PATCH", body: { enabled: togB.dataset.en === "1" } }); await loadAutomations(); }
        else if (delB) { await api(`/api/automations/${encodeURIComponent(delB.dataset.aid)}`, { method: "DELETE" }); await loadAutomations(); }
      } catch (err) { toast(err.message, "err"); }
    });
    // Collaborate 3-Sub-Tab Switcher & LAN/WAN Mode Switcher
    const switchCollabSubtab = (sub) => {
      $$(".collab-subnav-btn").forEach((b) => {
        const act = b.dataset.collabSubtab === sub;
        b.classList.toggle("active", act);
        b.setAttribute("aria-selected", act ? "true" : "false");
      });
      $$(".collab-subpanel").forEach((p) => p.classList.toggle("hidden", p.id !== `collab-sub-${sub}`));
      if (sub === "chat") loadMeshChat(true);
      if (sub === "workspace") loadMeshQueue();
    };
    $$(".collab-subnav-btn").forEach((b) => b.addEventListener("click", () => switchCollabSubtab(b.dataset.collabSubtab || "workspace")));
    $("#btn-collab-goto-connect")?.addEventListener("click", () => switchCollabSubtab("connect"));

    // --- Mesh Project Queue (Multi-User FIFO) ---
    async function loadMeshQueue() {
      const host = $("#mesh-queue-list");
      const badge = $("#mesh-queue-count");
      if (!host) return;
      try {
        const res = await api("/api/cluster/collab/queue");
        const items = res.queue || [];
        const activeCount = items.filter((x) => x.status === "running" || x.status === "queued").length;
        if (badge) badge.textContent = `${activeCount} active/queued`;
        if (!items.length) {
          host.innerHTML = `<div class="muted-xs">Queue is empty â€” click <strong>Add to Queue</strong> to line up multiple mesh projects cleanly.</div>`;
          return;
        }
        host.innerHTML = items.map((it) => {
          const stClass = it.status === "running" ? "pill-accent" : (it.status === "completed" ? "pill-ok" : "pill-muted");
          const posLbl = it.position > 0 ? `#${it.position} ` : "";
          const canCancel = it.status === "queued" || it.status === "running";
          return `
            <div class="list-row">
              <div class="list-row-body">
                <div class="list-row-title">
                  <span class="mini-pill ${stClass}">${esc(posLbl + it.status.toUpperCase())}</span>
                  <span>${esc((it.prompt || "").slice(0, 95))}${(it.prompt || "").length > 95 ? "â€¦" : ""}</span>
                </div>
                <div class="muted-xs">Requested by ${esc(it.requester_name || "local")}${it.error ? ` Â· Error: ${esc(it.error)}` : ""}</div>
              </div>
              <div class="list-row-actions">
                ${canCancel ? `<button type="button" class="btn btn-ghost btn-xs btn-cancel-queue-item" data-queue-id="${esc(it.queue_id)}">Cancel</button>` : ""}
              </div>
            </div>
          `;
        }).join("");
      } catch (_) {}
    }

    $("#btn-mesh-collab-queue")?.addEventListener("click", async () => {
      const prompt = ($("#mesh-collab-prompt")?.value || "").trim();
      if (!prompt) return toast("Enter a project prompt first!", "err");
      try {
        const res = await api("/api/cluster/collab/queue", {
          method: "POST",
          body: {
            prompt,
            target_node_id: $("#mesh-output-device-select")?.value || "self",
            use_rpc_pool: Boolean($("#mesh-use-rpc-pool")?.checked),
          },
        });
        toast(`Added project to Mesh Queue (#${res.item?.position || 1})`, "ok");
        if ($("#mesh-collab-prompt")) $("#mesh-collab-prompt").value = "";
        await loadMeshQueue();
      } catch (err) { toast(err.message || "Could not enqueue project", "err"); }
    });
    $("#btn-mesh-queue-refresh")?.addEventListener("click", loadMeshQueue);
    $("#mesh-queue-list")?.addEventListener("click", async (e) => {
      const btn = e.target.closest(".btn-cancel-queue-item");
      if (!btn || !btn.dataset.queueId) return;
      try {
        await api(`/api/cluster/collab/queue/${encodeURIComponent(btn.dataset.queueId)}`, { method: "DELETE" });
        toast("Cancelled queued mesh project", "ok");
        await loadMeshQueue();
      } catch (err) { toast(err.message, "err"); }
    });

    // --- Post-Quantum Encrypted Mesh Team Chat (ML-KEM-768 + ML-DSA-65) with Emojis ---
    const MESH_EMOJIS = ["ðŸ‘", "ðŸš€", "ðŸ”¥", "âœ…", "â¤ï¸", "ðŸ˜‚", "ðŸŽ‰", "ðŸ¤”", "ðŸ‘€", "ðŸ’¡", "ðŸ› ï¸", "âš ï¸", "ðŸ›", "ðŸ“„", "ðŸ“Š", "ðŸ”—", "ðŸ”", "ðŸ’»", "ðŸ§ ", "ðŸ™Œ", "ðŸ‘", "ðŸ˜…", "ðŸ˜Ž", "âœ¨"];
    const QUICK_REACTIONS = ["ðŸ‘", "ðŸš€", "ðŸ”¥", "âœ…", "ðŸ‘€", "ðŸŽ‰"];
    const emojiPickerEl = $("#mesh-emoji-picker");
    if (emojiPickerEl) {
      emojiPickerEl.innerHTML = MESH_EMOJIS.map((em) => `<button type="button" class="btn btn-ghost btn-xs mesh-emoji-pick" data-emoji="${em}" style="font-size:16px;padding:4px 7px;">${em}</button>`).join("");
      emojiPickerEl.classList.add("hidden");
      emojiPickerEl.style.display = "none";
      emojiPickerEl.addEventListener("click", (e) => {
        const b = e.target.closest(".mesh-emoji-pick");
        if (!b) return;
        const inp = $("#mesh-chat-input");
        if (inp) {
          inp.value = (inp.value || "") + b.dataset.emoji;
          inp.focus();
        }
      });
    }
    $("#btn-mesh-emoji-toggle")?.addEventListener("click", () => {
      if (!emojiPickerEl) return;
      const isHidden = emojiPickerEl.style.display === "none";
      emojiPickerEl.style.display = isHidden ? "flex" : "none";
      emojiPickerEl.classList.toggle("hidden", !isHidden);
    });

    async function loadMeshChat(markRead = false) {
      const host = $("#mesh-chat-messages");
      const sel = $("#mesh-chat-recipient");
      const unreadBadge = $("#mesh-chat-unread-badge");
      try {
        if (sel && state.clusterPeers) {
          const prev = sel.value;
          const opts = [`<option value="">All Mesh Peers (Broadcast)</option>`].concat(
            (state.clusterPeers || []).filter((p) => p.enabled).map((p) => `<option value="${esc(p.node_id)}">DM: ${esc(p.name || p.node_id)}${p.online ? " (Online)" : ""}</option>`)
          );
          sel.innerHTML = opts.join("");
          if (prev) sel.value = prev;
        }
        const res = await api(`/api/cluster/chat/messages?mark_read=${markRead ? 1 : 0}`);
        const msgs = res.messages || [];
        const unread = Number(res.unread_count || 0);
        if (unreadBadge) {
          unreadBadge.textContent = String(unread);
          unreadBadge.classList.toggle("hidden", unread <= 0);
        }
        if (!host) return;
        if (!msgs.length) {
          host.innerHTML = `<div class="empty-state">No mesh chat messages yet. Say hello to your connected devices! ðŸ‘‹</div>`;
          return;
        }
        const myNodeId = state.clusterIdentity?.node_id || "";
        host.innerHTML = msgs.map((m) => {
          const isMe = m.sender_node_id === myNodeId;
          const ts = m.created_at ? new Date(m.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";
          const rxEntries = Object.entries(m.reactions || {});
          const rxHtml = rxEntries.map(([em, users]) => `<button type="button" class="btn btn-ghost btn-xs btn-mesh-react" data-msg-id="${esc(m.msg_id)}" data-emoji="${esc(em)}" title="${esc((users || []).join(", "))}" style="padding:2px 6px;font-size:12px;">${em} ${(users || []).length}</button>`).join("");
          const addRxHtml = QUICK_REACTIONS.map((em) => `<button type="button" class="btn btn-ghost btn-xs btn-mesh-react" data-msg-id="${esc(m.msg_id)}" data-emoji="${em}" style="opacity:0.55;padding:1px 4px;font-size:11px;">${em}</button>`).join("");
          return `
            <div style="align-self:${isMe ? "flex-end" : "flex-start"};max-width:78%;border:1px solid var(--border);border-radius:12px;padding:9px 12px;background:${isMe ? "rgba(99,102,241,0.16)" : "var(--bg-panel)"};">
              <div class="row-between" style="gap:10px;margin-bottom:4px;">
                <strong style="font-size:12px;">${esc(m.sender_name || m.sender_node_id)}${m.recipient_node_id ? " â†’ DM" : ""}</strong>
                <span class="muted-xs">${m.pqc_encrypted ? "ðŸ” PQC" : "ðŸ”’"} Â· ${esc(ts)}</span>
              </div>
              <div style="font-size:14px;white-space:pre-wrap;word-break:break-word;">${esc(m.body)}</div>
              <div class="row-gap-wrap mt-6" style="gap:4px;">${rxHtml}<span style="margin-left:4px;">${addRxHtml}</span></div>
            </div>
          `;
        }).join("");
        host.scrollTop = host.scrollHeight;
      } catch (_) {}
    }

    async function sendMeshChat() {
      const inp = $("#mesh-chat-input");
      const body = (inp?.value || "").trim();
      if (!body) return;
      const recipient_node_id = $("#mesh-chat-recipient")?.value || "";
      try {
        await api("/api/cluster/chat/send", { method: "POST", body: { body, recipient_node_id } });
        if (inp) inp.value = "";
        if (emojiPickerEl) { emojiPickerEl.style.display = "none"; emojiPickerEl.classList.add("hidden"); }
        await loadMeshChat(true);
      } catch (err) { toast(err.message || "Failed to send mesh message", "err"); }
    }

    $("#btn-mesh-chat-send")?.addEventListener("click", sendMeshChat);
    $("#btn-mesh-chat-refresh")?.addEventListener("click", () => loadMeshChat(true));
    $("#mesh-chat-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMeshChat();
      }
    });
    $("#mesh-chat-messages")?.addEventListener("click", async (e) => {
      const rb = e.target.closest(".btn-mesh-react");
      if (!rb || !rb.dataset.msgId || !rb.dataset.emoji) return;
      try {
        await api("/api/cluster/chat/react", { method: "POST", body: { msg_id: rb.dataset.msgId, emoji: rb.dataset.emoji } });
        await loadMeshChat(true);
      } catch (_) {}
    });
    setInterval(() => {
      if (state.activeTab === "collaborate") {
        loadMeshQueue();
        const chatVisible = !$("#collab-sub-chat")?.classList.contains("hidden");
        loadMeshChat(chatVisible);
      }
    }, 4500);
    $$(".connect-mode-btn").forEach((b) => b.addEventListener("click", () => {
      const mode = b.dataset.connectMode || "lan";
      $$(".connect-mode-btn").forEach((x) => x.classList.toggle("active", x === b));
      $("#connect-panel-lan")?.classList.toggle("hidden", mode !== "lan");
      $("#connect-panel-wan")?.classList.toggle("hidden", mode !== "wan");
    }));

    $("#btn-voice-oneclick-setup")?.addEventListener("click", async () => {
      const btn = $("#btn-voice-oneclick-setup");
      if (btn) btn.disabled = true;
      try {
        await api("/api/voice/setup", { method: "POST", body: { model_id: "whisper-tiny-en" } });
        toast("Installing local Whisper binary & model into data/voice/â€¦", "ok");
        const poll = setInterval(async () => {
          await loadVoiceStatus();
          const st = state._voiceStatus?.setup?.status;
          if (st === "completed" || st === "error") {
            clearInterval(poll);
            if (btn) btn.disabled = false;
            if (st === "completed") toast("100% Local Whisper Voice Engine ready! Click the Mic in Chat to speak.", "ok");
          }
        }, 2200);
      } catch (err) {
        toast(err.message, "err");
        if (btn) btn.disabled = false;
      }
    });

    $("#voice-models-list")?.addEventListener("click", async (e) => {
      const dl = e.target.closest(".btn-dl-whisper");
      if (!dl) return;
      try {
        await api("/api/voice/download", { method: "POST", body: { model_id: dl.dataset.mid } });
        toast("Downloading optional Whisper STT modelâ€¦", "ok");
        setTimeout(loadVoiceStatus, 2500);
      } catch (err) { toast(err.message, "err"); }
    });

    // Modals close & Command Palette
    $$("[data-close-modal]").forEach((b) => b.addEventListener("click", () => closeModal(b.dataset.closeModal)));
    $$(".modal").forEach((m) => m.addEventListener("click", (e) => { if (e.target === m) m.classList.add("hidden"); }));

    $("#cmdk-input")?.addEventListener("input", (e) => renderCmdk(e.target.value));
    $("#cmdk-input")?.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") { e.preventDefault(); state.cmdkIndex = Math.min(state.cmdkItems.length - 1, state.cmdkIndex + 1); highlightCmdk(); }
      else if (e.key === "ArrowUp") { e.preventDefault(); state.cmdkIndex = Math.max(0, state.cmdkIndex - 1); highlightCmdk(); }
      else if (e.key === "Enter" && state.cmdkItems[state.cmdkIndex]) {
        e.preventDefault();
        const fn = state.cmdkItems[state.cmdkIndex].run;
        closeModal("modal-cmdk");
        fn();
      }
    });
    $("#cmdk-list")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-cmdk-idx]");
      if (!btn) return;
      const it = state.cmdkItems[Number(btn.dataset.cmdkIdx)];
      closeModal("modal-cmdk");
      it?.run();
    });

    // Global Keyboard Shortcuts
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        const open = !$("#modal-cmdk").classList.contains("hidden");
        if (open) closeModal("modal-cmdk"); else openCmdk();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "b") {
        e.preventDefault();
        document.body.classList.toggle("sidebar-collapsed");
      } else if (e.key === "Escape") {
        closeAllPopovers();
        $$(".modal").forEach((m) => m.classList.add("hidden"));
      }
    });
  }

  function highlightCmdk() {
    $$(".cmdk-item").forEach((el, idx) => el.classList.toggle("active", idx === state.cmdkIndex));
  }

  /* ==================== v1.3 EDITION, API KEYS, FEEDS, GROUPS & HIVE SCALING ==================== */
  async function loadEditionUI() {
    try {
      const data = await api("/api/editions");
      const active = data.active_edition || {};
      const editions = data.editions || [];
      if (active.display_name) {
        const brandNameEl = $(".brand-name");
        const brandTagEl = $(".brand-tag");
        if (brandNameEl && active.edition_id && active.edition_id !== "core") {
          brandNameEl.textContent = active.display_name;
        }
        if (brandTagEl && active.subtitle) {
          brandTagEl.textContent = active.subtitle;
        }
        document.title = `${active.display_name} â€” ${active.subtitle || "jel Synaptic Intelligence"}`;
      }
      if (Array.isArray(active.enabled_tabs) && active.enabled_tabs.length) {
        const mapped = new Set(active.enabled_tabs.map((t) => (t === "kpkg" ? "knowledge" : t)));
        mapped.add("chat");
        mapped.add("connect");
        mapped.add("settings");
        $$(".nav-btn[data-tab]").forEach((btn) => {
          const tab = btn.dataset.tab;
          if (tab && tab !== "models" && tab !== "share" && tab !== "dev-studio") {
            btn.classList.toggle("hidden", !mapped.has(tab));
          }
        });
      }
      const sel = $("#edition-select");
      if (sel) {
        sel.innerHTML = editions
          .map((e) => `<option value="${esc(e.edition_id)}" ${e.edition_id === active.edition_id ? "selected" : ""}>${esc(e.display_name)} â€” ${esc(e.subtitle)}</option>`)
          .join("");
      }
    } catch (_) {}
  }

  async function loadApiKeysUI() {
    const listEl = $("#apikey-list");
    if (!listEl) return;
    try {
      const data = await api("/api/auth/keys");
      const keys = data.keys || [];
      if (!keys.length) {
        listEl.innerHTML = `<div class="muted-xs">No API keys created yet. Local desktop UI works without keys unless loopback auth is enabled.</div>`;
        return;
      }
      listEl.innerHTML = keys
        .map(
          (k) => `
          <div class="list-item" style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <div>
              <strong>${esc(k.name)}</strong> <span class="muted-xs">(${esc((k.scopes || []).join(", "))})</span>
              <div class="muted-xs">ID: ${esc(k.key_id)} Â· Prefix: ${esc(k.prefix || "")}</div>
            </div>
            <button type="button" class="btn btn-ghost btn-xs" data-revoke-key="${esc(k.key_id)}">Revoke</button>
          </div>`
        )
        .join("");
      listEl.querySelectorAll("[data-revoke-key]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          await api(`/api/auth/keys/${encodeURIComponent(btn.dataset.revokeKey)}`, { method: "DELETE" });
          loadApiKeysUI();
        });
      });
    } catch (_) {}
  }

  async function loadMemoryTierAndScalingUI() {
    const el = $("#memory-tier-summary");
    if (!el) return;
    try {
      const [mt, sl] = await Promise.all([api("/api/system/memory-tier"), api("/api/system/scaling-ladder")]);
      const hp = mt.hot_pool || {};
      const sc = mt.scout || {};
      const lad = sl.scaling_ladder || {};
      const tier = lad.active_tier || {};
      el.innerHTML = `
        <div><strong>Synaptic Hot Pool:</strong> ${esc(String(hp.hot_pool_used_kb ?? 0))} KB / ${esc(String(hp.hot_pool_budget_mb ?? 256))} MB Â·
          <strong>Bloom Filters:</strong> ${esc(String(hp.bloom_filters_count ?? 0))} (${esc(String(hp.bloom_ram_kb ?? 0))} KB) Â·
          <strong>Scout Runs:</strong> ${esc(String(sc.total_runs ?? 0))} (${esc(String(sc.last_run_ms ?? 0))} ms) Â·
          <strong>Compressor:</strong> ${esc(hp.compressor || "zlib-9")}</div>
        <div class="mt-4"><strong>Active Scaling Tier:</strong> ${esc(tier.label || "Standard")} Â·
          <strong>Effective Hive RAM:</strong> ${esc(String(lad.effective_hive_ram_gb ?? 0))} GB (${esc(String(lad.rpc_peer_count ?? 0))} RPC peers)</div>
        ${lad.next_tier_hint ? `<div class="mt-4">${esc(lad.next_tier_hint)}</div>` : ""}
      `;
    } catch (_) {}
  }

  async function loadKpkgFeedsUI() {
    const listEl = $("#kpkg-feeds-list");
    if (!listEl) return;
    try {
      const data = await api("/api/kpkg/feeds");
      const feeds = data.feeds || [];
      if (!feeds.length) {
        listEl.innerHTML = `<div class="muted-xs">No subscribed feeds yet. Subscribe to a signed HTTPS or jelMesh `.kpkg` feed for automatic updates.</div>`;
        return;
      }
      listEl.innerHTML = feeds
        .map(
          (f) => `
          <div class="list-item" style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <div>
              <strong>${esc(f.name)}</strong> <span class="muted-xs">[${esc(f.source_type)}]</span>
              <div class="muted-xs">${esc(f.url || `${f.peer_node_id}:${f.package_id}`)} Â· Status: ${esc(f.last_status || "never synced")} ${f.installed_version ? `Â· v${esc(f.installed_version)}` : ""}</div>
            </div>
            <div class="row-gap">
              <button type="button" class="btn btn-secondary btn-xs" data-sync-feed="${esc(f.feed_id)}">Sync</button>
              <button type="button" class="btn btn-ghost btn-xs" data-del-feed="${esc(f.feed_id)}">Remove</button>
            </div>
          </div>`
        )
        .join("");
      listEl.querySelectorAll("[data-sync-feed]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          btn.disabled = true;
          try {
            const res = await api(`/api/kpkg/feeds/${encodeURIComponent(btn.dataset.syncFeed)}/sync`, { method: "POST", body: JSON.stringify({}) });
            showToast(res.updated ? `Feed updated to v${res.version}` : "Feed is already up to date", "ok");
            loadKpkgFeedsUI();
            loadKpkgs();
          } catch (err) {
            showToast(`Feed sync failed: ${err.message}`, "err");
          } finally {
            btn.disabled = false;
          }
        });
      });
      listEl.querySelectorAll("[data-del-feed]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          await api(`/api/kpkg/feeds/${encodeURIComponent(btn.dataset.delFeed)}`, { method: "DELETE" });
          loadKpkgFeedsUI();
        });
      });
    } catch (_) {}
  }

  async function loadMeshGroupsUI() {
    const listEl = $("#mesh-groups-list");
    if (!listEl) return;
    try {
      const data = await api("/api/cluster/groups");
      const groups = data.groups || [];
      if (!groups.length) {
        listEl.innerHTML = `<div class="muted-xs">No named mesh groups yet. Create one to auto-sync TLP-permitted packs across a team.</div>`;
        return;
      }
      listEl.innerHTML = groups
        .map(
          (g) => `
          <div class="list-item" style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <div>
              <strong>${esc(g.name)}</strong> <span class="muted-xs">(${esc(g.max_tlp)} Â· ${(g.member_node_ids || []).length} members)</span>
            </div>
            <div class="row-gap">
              <button type="button" class="btn btn-secondary btn-xs" data-sync-group="${esc(g.group_id)}">Sync Packs</button>
              <button type="button" class="btn btn-ghost btn-xs" data-del-group="${esc(g.group_id)}">Delete</button>
            </div>
          </div>`
        )
        .join("");
      listEl.querySelectorAll("[data-sync-group]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          btn.disabled = true;
          try {
            const res = await api(`/api/cluster/groups/${encodeURIComponent(btn.dataset.syncGroup)}/sync-kpkgs`, { method: "POST", body: JSON.stringify({}) });
            showToast(`Synced ${(res.synced || []).length} pack(s), skipped ${(res.skipped || []).length}`, "ok");
            loadKpkgs();
          } catch (err) {
            showToast(`Group sync failed: ${err.message}`, "err");
          } finally {
            btn.disabled = false;
          }
        });
      });
      listEl.querySelectorAll("[data-del-group]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          await api(`/api/cluster/groups/${encodeURIComponent(btn.dataset.delGroup)}`, { method: "DELETE" });
          loadMeshGroupsUI();
        });
      });
    } catch (_) {}
  }

  function bindV13PlatformEvents() {
    $("#btn-platform-refresh")?.addEventListener("click", () => {
      loadEditionUI();
      loadApiKeysUI();
      loadMemoryTierAndScalingUI();
    });
    $("#btn-edition-apply")?.addEventListener("click", async () => {
      const eid = $("#edition-select")?.value;
      if (!eid) return;
      try {
        await api("/api/editions/activate", { method: "POST", body: JSON.stringify({ edition_id: eid }) });
        await loadEditionUI();
        await loadMemoryTierAndScalingUI();
        showToast(`Activated edition: ${eid}`, "ok");
      } catch (err) {
        showToast(`Edition switch failed: ${err.message}`, "err");
      }
    });
    $("#btn-apikey-create")?.addEventListener("click", async () => {
      const name = ($("#apikey-name")?.value || "").trim() || "Integration Key";
      const scopes = ($("#apikey-scope")?.value || "chat,kpkg:read").split(",").map((s) => s.trim()).filter(Boolean);
      try {
        const res = await api("/api/auth/keys", { method: "POST", body: JSON.stringify({ name, scopes }) });
        const ban = $("#apikey-new-banner");
        if (ban && res.token) {
          ban.textContent = `Save this key now (shown once): ${res.token}`;
          ban.classList.remove("hidden");
        }
        if ($("#apikey-name")) $("#apikey-name").value = "";
        loadApiKeysUI();
      } catch (err) {
        showToast(`Create key failed: ${err.message}`, "err");
      }
    });
    $("#btn-kpkg-feeds-refresh")?.addEventListener("click", loadKpkgFeedsUI);
    $("#btn-kpkg-feed-add")?.addEventListener("click", async () => {
      const name = ($("#feed-name")?.value || "").trim();
      const source_type = $("#feed-source-type")?.value || "url";
      const target = ($("#feed-target")?.value || "").trim();
      const pinned = ($("#feed-pinned-pub")?.value || "").trim();
      if (!name || !target) return showToast("Enter a feed name and URL (or peer_id:package_id).", "err");
      const payload = { name, source_type, expected_author_pubkey_b64: pinned };
      if (source_type === "mesh_peer") {
        const parts = target.split(":");
        payload.peer_node_id = (parts[0] || "").trim();
        payload.package_id = (parts[1] || "").trim();
      } else {
        payload.url = target;
      }
      try {
        await api("/api/kpkg/feeds", { method: "POST", body: JSON.stringify(payload) });
        if ($("#feed-name")) $("#feed-name").value = "";
        if ($("#feed-target")) $("#feed-target").value = "";
        loadKpkgFeedsUI();
        showToast("Subscribed to Knowledge Feed", "ok");
      } catch (err) {
        showToast(`Feed subscribe failed: ${err.message}`, "err");
      }
    });
    $("#btn-mesh-groups-refresh")?.addEventListener("click", loadMeshGroupsUI);
    $("#btn-mesh-group-create")?.addEventListener("click", async () => {
      const name = ($("#mesh-group-name")?.value || "").trim();
      const max_tlp = $("#mesh-group-tlp")?.value || "TLP:GREEN";
      if (!name) return showToast("Enter a group name.", "err");
      try {
        await api("/api/cluster/groups", { method: "POST", body: JSON.stringify({ name, max_tlp }) });
        if ($("#mesh-group-name")) $("#mesh-group-name").value = "";
        loadMeshGroupsUI();
        showToast(`Created group: ${name}`, "ok");
      } catch (err) {
        showToast(`Create group failed: ${err.message}`, "err");
      }
    });
  }

  /* ==================== CONNECT (Services & Live Data Feeds) ==================== */
  const _connectState = {
    categories: [],
    connectors: [],
    category: "all",
    search: "",
    sort: "featured",
    activeId: null,
    registryUrl: "",
  };

  function _connectIconSvg(kind) {
    const map = {
      mail: '<path d="M4 4h16c1.1 0 2 .9 2 2v12c0 1.1-.9 2-2 2H4c-1.1 0-2-.9-2-2V6c0-1.1.9-2 2-2z"/><polyline points="22,6 12,13 2,6"/>',
      calendar: '<rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/>',
      cloud: '<path d="M18 10h-1.26A8 8 0 1 0 9 20h9a5 5 0 0 0 0-10z"/>',
      book: '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
      folder: '<path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/>',
      sparkles: '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>',
      cpu: '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>',
      sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>',
      rss: '<path d="M4 11a9 9 0 0 1 9 9"/><path d="M4 4a16 16 0 0 1 16 16"/><circle cx="5" cy="19" r="1"/>',
      chart: '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>',
      shield: '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
      zap: '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
      code: '<polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/>',
      message: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
      server: '<rect x="2" y="2" width="20" height="8" rx="2"/><rect x="2" y="14" width="20" height="8" rx="2"/>',
    };
    const inner = map[kind] || '<path d="M12 22v-5"/><path d="M9 8V2"/><path d="M15 8V2"/><path d="M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8Z"/>';
    return `<svg class="ic" viewBox="0 0 24 24">${inner}</svg>`;
  }

  function updateConnectBadges(connectedCount, totalCount) {
    const badge = $("#nav-badge-connect");
    if (badge) {
      badge.textContent = String(connectedCount || 0);
      badge.classList.toggle("is-zero", !connectedCount);
    }
    const sum = $("#connect-summary-count");
    if (sum) sum.textContent = `${connectedCount || 0} of ${totalCount || 0} active`;
  }

  function renderConnectCategories() {
    const bar = $("#connect-categories");
    if (!bar) return;
    bar.innerHTML = _connectState.categories
      .map((cat) => {
        const active = _connectState.category === cat.id ? " active" : "";
        return `<button type="button" class="subtab-btn${active}" data-connect-cat="${esc(cat.id)}">${esc(cat.label)}</button>`;
      })
      .join("");
  }

  function renderConnectList() {
    const host = $("#connect-list");
    if (!host) return;
    const q = (_connectState.search || "").trim().toLowerCase();
    let list = _connectState.connectors.filter((c) => {
      if (_connectState.category === "connected" && !(c.connected && c.enabled)) return false;
      if (_connectState.category !== "all" && _connectState.category !== "connected" && c.category !== _connectState.category) return false;
      if (!q) return true;
      const hay = `${c.name} ${c.description} ${c.category_label} ${(c.capabilities || []).join(" ")}`.toLowerCase();
      return hay.includes(q);
    });

    const sortBy = _connectState.sort || "featured";
    list = [...list].sort((a, b) => {
      if (sortBy === "connected") {
        const ca = a.connected && a.enabled ? 0 : 1;
        const cb = b.connected && b.enabled ? 0 : 1;
        if (ca !== cb) return ca - cb;
        return (a.featured_rank || 99) - (b.featured_rank || 99);
      }
      if (sortBy === "name") return a.name.localeCompare(b.name);
      if (sortBy === "category") {
        const cmp = a.category_label.localeCompare(b.category_label);
        return cmp !== 0 ? cmp : a.name.localeCompare(b.name);
      }
      return (a.featured_rank || 99) - (b.featured_rank || 99);
    });

    if (!list.length) {
      host.innerHTML = `<div class="empty-state">No matching connections found. Try clearing your search or choosing "All".</div>`;
      return;
    }

    host.innerHTML = list
      .map((c) => {
        const isActive = Boolean(c.connected && c.enabled);
        const statusHtml = isActive
          ? `<span class="connect-status on"><span class="dot dot-ok"></span>${c.zero_key ? "Active (Built-in)" : "Connected"}</span>`
          : `<span class="connect-status off">${c.zero_key ? "Built-in Â· Off" : "Not connected"}</span>`;
        const quickToggle = c.zero_key || c.connected
          ? `<button type="button" class="btn btn-ghost btn-xs btn-connect-toggle" data-cid="${esc(c.id)}" data-next="${isActive ? "0" : "1"}">${isActive ? "Disable" : "Enable"}</button>`
          : "";
        const actionLabel = c.fields && c.fields.length ? (c.connected ? "Configure" : "Connect") : (isActive ? "Configured" : "Enable");
        const actionBtn = c.fields && c.fields.length
          ? `<button type="button" class="btn ${isActive ? "btn-secondary" : "btn-primary"} btn-xs btn-connect-open" data-cid="${esc(c.id)}">${actionLabel}</button>`
          : "";
        return `
          <div class="connect-row${isActive ? " is-connected" : ""}" data-cid="${esc(c.id)}">
            <div class="connect-row-main">
              <div class="connect-icon-box">${_connectIconSvg(c.icon)}</div>
              <div class="connect-row-info">
                <div class="connect-row-head">
                  <span class="connect-name">${esc(c.name)}</span>
                  <span class="connect-cat-tag">${esc(c.category_label)}</span>
                  ${statusHtml}
                </div>
                <p class="connect-desc">${esc(c.description)}</p>
              </div>
            </div>
            <div class="connect-row-actions">
              ${quickToggle}
              ${actionBtn}
            </div>
          </div>`;
      })
      .join("");
  }

  async function loadConnectors() {
    try {
      const data = await api("/api/connectors");
      _connectState.categories = data.categories || [];
      _connectState.connectors = data.connectors || [];
      _connectState.registryUrl = data.registry_url || "";
      updateConnectBadges(data.connected_count, data.total_count);
      renderConnectCategories();
      renderConnectList();
    } catch (_) {}
  }

  function openConnectModal(cid) {
    const item = _connectState.connectors.find((c) => c.id === cid);
    if (!item) return;
    _connectState.activeId = cid;
    $("#modal-connect-title").textContent = item.name;
    $("#modal-connect-sub").textContent = item.description;
    const statusEl = $("#connect-test-status");
    if (statusEl) statusEl.textContent = "";
    const fieldsHost = $("#connect-config-fields");
    fieldsHost.innerHTML = (item.fields || [])
      .map((f) => {
        const curVal = (item.config && item.config[f.key]) || "";
        const ph = f.secret && item.has_secret && item.has_secret[f.key]
          ? `Saved (${curVal}) â€” leave blank to keep`
          : (f.placeholder || "");
        const inputVal = f.secret ? "" : curVal;
        return `
          <div>
            <label for="cf-${esc(f.key)}">${esc(f.label)}${f.required ? " *" : ""}</label>
            <input id="cf-${esc(f.key)}" name="${esc(f.key)}" type="${f.type === "password" ? "password" : "text"}" value="${esc(inputVal)}" placeholder="${esc(ph)}" autocomplete="off" />
          </div>`;
      })
      .join("");
    const disBtn = $("#btn-connect-disconnect");
    if (disBtn) disBtn.classList.toggle("hidden", !item.connected);
    openModal("modal-connect");
  }

  function _collectConnectFormValues() {
    const vals = {};
    $$("#connect-config-fields input").forEach((inp) => {
      vals[inp.name] = inp.value;
    });
    return vals;
  }

  function bindConnectEvents() {
    $("#connect-search")?.addEventListener("input", (e) => {
      _connectState.search = e.target.value || "";
      renderConnectList();
    });
    $("#connect-sort")?.addEventListener("change", (e) => {
      _connectState.sort = e.target.value || "featured";
      renderConnectList();
    });
    $("#connect-categories")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-connect-cat]");
      if (!btn) return;
      _connectState.category = btn.dataset.connectCat || "all";
      renderConnectCategories();
      renderConnectList();
    });
    $("#connect-list")?.addEventListener("click", async (e) => {
      const openBtn = e.target.closest(".btn-connect-open");
      if (openBtn) {
        openConnectModal(openBtn.dataset.cid);
        return;
      }
      const togBtn = e.target.closest(".btn-connect-toggle");
      if (togBtn) {
        const cid = togBtn.dataset.cid;
        const nextOn = togBtn.dataset.next === "1";
        try {
          const data = await api(`/api/connectors/${encodeURIComponent(cid)}/toggle`, {
            method: "POST",
            body: { enabled: nextOn },
          });
          _connectState.connectors = data.connectors || _connectState.connectors;
          updateConnectBadges(data.connected_count, data.total_count);
          renderConnectList();
          toast(nextOn ? "Connection enabled" : "Connection disabled", "ok");
        } catch (err) {
          toast(err.message, "err");
        }
      }
    });
    $("#btn-connect-test")?.addEventListener("click", async () => {
      if (!_connectState.activeId) return;
      const statusEl = $("#connect-test-status");
      if (statusEl) statusEl.textContent = "Testing connection...";
      try {
        const res = await api(`/api/connectors/${encodeURIComponent(_connectState.activeId)}/test`, {
          method: "POST",
          body: { config: _collectConnectFormValues() },
        });
        if (statusEl) {
          statusEl.textContent = `âœ“ ${res.message || "Connection verified"}`;
          statusEl.style.color = "var(--ok, #10b981)";
        }
      } catch (err) {
        if (statusEl) {
          statusEl.textContent = `âœ• ${err.message}`;
          statusEl.style.color = "var(--danger, #ef4444)";
        }
      }
    });
    $("#connect-config-form")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!_connectState.activeId) return;
      try {
        const data = await api(`/api/connectors/${encodeURIComponent(_connectState.activeId)}/connect`, {
          method: "POST",
          body: { config: _collectConnectFormValues(), enabled: true },
        });
        _connectState.connectors = data.connectors || _connectState.connectors;
        updateConnectBadges(data.connected_count, data.total_count);
        renderConnectList();
        closeModal("modal-connect");
        toast("Connection saved & enabled!", "ok");
      } catch (err) {
        toast(err.message, "err");
      }
    });
    $("#btn-connect-sync-github")?.addEventListener("click", async () => {
      const url = window.prompt(
        "Enter a GitHub raw registry.json URL to sync community or custom connections:",
        _connectState.registryUrl || "https://raw.githubusercontent.com/jelsoar/jelSI/main/registry.json"
      );
      if (!url || !url.trim()) return;
      try {
        const data = await api("/api/connectors/sync-registry", {
          method: "POST",
          body: { registry_url: url.trim() },
        });
        _connectState.connectors = data.connectors || _connectState.connectors;
        _connectState.registryUrl = data.registry_url || url.trim();
        updateConnectBadges(data.connected_count, data.total_count);
        renderConnectList();
        toast(`Synced ${data.synced_count || 0} connections from GitHub!`, "ok");
      } catch (err) {
        toast(err.message, "err");
      }
    });
    $("#btn-connect-disconnect")?.addEventListener("click", async () => {
      if (!_connectState.activeId) return;
      try {
        const data = await api(`/api/connectors/${encodeURIComponent(_connectState.activeId)}/disconnect`, {
          method: "POST",
          body: {},
        });
        _connectState.connectors = data.connectors || _connectState.connectors;
        updateConnectBadges(data.connected_count, data.total_count);
        renderConnectList();
        closeModal("modal-connect");
        toast("Disconnected.", "ok");
      } catch (err) {
        toast(err.message, "err");
      }
    });
  }

  /* ==================== DAILY GITHUB AUTO-UPDATER ==================== */
  let _latestUpdateInfo = null;

  function _renderUpdateSettingsUI(info) {
    if (!info) return;
    _latestUpdateInfo = info;
    const curEl = $("#set-current-version");
    if (curEl && info.current_version) curEl.textContent = `v${info.current_version}`;
    const chkDaily = $("#set-auto-update-daily");
    if (chkDaily && typeof info.auto_check_daily === "boolean") chkDaily.checked = info.auto_check_daily;
    const repoEl = $("#set-update-repo");
    if (repoEl && info.repo) repoEl.value = info.repo;
    const lastEl = $("#set-update-last-checked");
    if (lastEl) {
      lastEl.textContent = info.last_checked_at
        ? `Last checked ${new Date(info.last_checked_at * 1000).toLocaleString()}`
        : "Not checked yet";
    }
    const statusEl = $("#set-update-status");
    const installBtn = $("#btn-settings-install-update");
    if (info.update_available) {
      if (statusEl) {
        statusEl.textContent = `Update available: v${info.latest_version} (${info.release_name || "GitHub Release"})`;
        statusEl.style.color = "var(--ok, #10b981)";
      }
      if (installBtn) {
        installBtn.textContent = `Download & Install v${info.latest_version}`;
        installBtn.classList.remove("hidden");
      }
    } else {
      if (statusEl && info.last_checked_at) {
        statusEl.textContent = info.message || `You're up to date (v${info.current_version || "1.3.0"}).`;
        statusEl.style.color = "var(--text-2)";
      }
      if (installBtn) installBtn.classList.add("hidden");
    }
  }

  function _showUpdateModal(info) {
    if (!info || !info.update_available) return;
    $("#modal-update-title").textContent = info.release_name || `jelSI v${info.latest_version} Available`;
    $("#modal-update-versions").textContent = `Installed: v${info.current_version}  â†’  Latest: v${info.latest_version}`;
    $("#modal-update-notes").textContent = (info.release_notes || "A new release of jelSI is available on GitHub.").trim();
    const prog = $("#modal-update-progress");
    if (prog) prog.textContent = "";
    openModal("modal-update-available");
  }

  async function checkDailyUpdatesUI() {
    try {
      const info = await api("/api/updates/status");
      _renderUpdateSettingsUI(info);
      if (info.should_prompt) {
        _showUpdateModal(info);
      }
    } catch (_) {}
  }

  async function _runDownloadAndInstall(progressEl) {
    if (!_latestUpdateInfo) return;
    if (progressEl) {
      progressEl.textContent = "Downloading installer from GitHub...";
      progressEl.style.color = "var(--text-2)";
    }
    try {
      const res = await api("/api/updates/install", {
        method: "POST",
        body: {
          download_url: _latestUpdateInfo.download_url || "",
          asset_name: _latestUpdateInfo.asset_name || "",
        },
      });
      if (progressEl) {
        progressEl.textContent = `âœ“ ${res.message || "Installer launched."}`;
        progressEl.style.color = "var(--ok, #10b981)";
      }
      toast(res.message || "Update downloaded & launched!", "ok");
    } catch (err) {
      if (_latestUpdateInfo.html_url && String(err.message || "").includes("No direct installer")) {
        window.open(_latestUpdateInfo.html_url, "_blank");
        if (progressEl) progressEl.textContent = "Opened GitHub Releases page in your browser.";
        return;
      }
      if (progressEl) {
        progressEl.textContent = `âœ• ${err.message}`;
        progressEl.style.color = "var(--danger, #ef4444)";
      }
      toast(err.message, "err");
    }
  }

  function bindUpdateEvents() {
    $("#btn-check-updates")?.addEventListener("click", async () => {
      const statusEl = $("#set-update-status");
      if (statusEl) {
        statusEl.textContent = "Checking GitHub Releases...";
        statusEl.style.color = "var(--text-2)";
      }
      try {
        const info = await api("/api/updates/check", {
          method: "POST",
          body: {
            repo: ($("#set-update-repo")?.value || "jelsoar/jelSI").trim(),
            auto_check_daily: Boolean($("#set-auto-update-daily")?.checked ?? true),
          },
        });
        _renderUpdateSettingsUI(info);
        if (info.update_available) {
          toast(`Update v${info.latest_version} is available!`, "ok");
        } else {
          toast(info.message || "jelSI is up to date.", "ok");
        }
      } catch (err) {
        if (statusEl) {
          statusEl.textContent = `âœ• ${err.message}`;
          statusEl.style.color = "var(--danger, #ef4444)";
        }
        toast(err.message, "err");
      }
    });

    $("#btn-settings-install-update")?.addEventListener("click", () => {
      _runDownloadAndInstall($("#set-update-status"));
    });

    $("#btn-update-now")?.addEventListener("click", () => {
      _runDownloadAndInstall($("#modal-update-progress"));
    });

    $("#btn-update-remind")?.addEventListener("click", async () => {
      try {
        await api("/api/updates/remind-later", { method: "POST", body: {} });
        toast("We'll remind you tomorrow.", "ok");
      } catch (_) {}
      closeModal("modal-update-available");
    });

    const _dismissUpdate = async () => {
      try {
        await api("/api/updates/dismiss", {
          method: "POST",
          body: { version: _latestUpdateInfo?.latest_version || "" },
        });
      } catch (_) {}
      closeModal("modal-update-available");
    };
    $("#btn-update-close")?.addEventListener("click", _dismissUpdate);
    $("#btn-update-x")?.addEventListener("click", _dismissUpdate);
  }

  /* ==================== MAISP (Malware & AI Information Sharing Platform) ==================== */
  const _maispState = { records: [], threatClass: "", search: "", settings: {} };

  function _renderMaispList() {
    const host = $("#maisp-list");
    if (!host) return;
    const q = (_maispState.search || "").trim().toLowerCase();
    const list = _maispState.records.filter((r) => {
      if (_maispState.threatClass && r.threat_class !== _maispState.threatClass) return false;
      if (!q) return true;
      return `${r.title} ${r.summary} ${JSON.stringify(r.iocs)} ${(r.mitre_attack || []).join(" ")} ${(r.mitre_atlas || []).join(" ")}`.toLowerCase().includes(q);
    });
    if (!list.length) {
      host.innerHTML = `<div class="empty-state">No MAISP threat records match your filter. Click "Sync Public Feeds" or "+ Submit Threat".</div>`;
      return;
    }
    host.innerHTML = list.map((r) => {
      const tags = [...(r.mitre_atlas || []), ...(r.mitre_attack || [])].slice(0, 5).map((t) => `<span class="connect-cat-tag">${esc(t)}</span>`).join(" ");
      const shareBtn = r.tlp !== "TLP:RED"
        ? `<button type="button" class="btn btn-ghost btn-xs btn-maisp-share" data-mid="${r.id}">${r.shared_upstream ? "Shared âœ“" : "Share"}</button>`
        : `<span class="muted-xs">Local Only</span>`;
      return `
        <div class="connect-row">
          <div class="connect-row-main">
            <div class="connect-row-info">
              <div class="connect-row-head">
                <span class="connect-name">${esc(r.title)}</span>
                <span class="connect-cat-tag">${esc(r.threat_class.toUpperCase())}</span>
                <span class="connect-cat-tag">${esc(r.severity.toUpperCase())}</span>
                <span class="connect-cat-tag">${esc(r.tlp)}</span>
                ${tags}
              </div>
              <p class="connect-desc">${esc(r.summary || "")}</p>
              <div class="muted-xs mt-4">IOCs: ${(r.iocs || []).length} Â· Sightings: <strong>${r.sightings || 1}</strong> Â· Source: ${esc(r.source || "local")}</div>
            </div>
          </div>
          <div class="connect-row-actions">
            <button type="button" class="btn btn-secondary btn-xs btn-maisp-sighting" data-mid="${r.id}">+1 Sighting</button>
            ${shareBtn}
          </div>
        </div>`;
    }).join("");
  }

  async function loadMaispUI() {
    try {
      const [st, recData] = await Promise.all([api("/api/maisp/status"), api("/api/maisp/records")]);
      _maispState.records = recData.records || [];
      _maispState.settings = st.settings || {};
      const stats = st.stats || {};
      const badge = $("#nav-badge-maisp");
      if (badge) {
        badge.textContent = String(stats.total || 0);
        badge.classList.toggle("is-zero", !stats.total);
      }
      const sum = $("#maisp-stats-summary");
      if (sum) sum.textContent = `${stats.total || 0} threats (${stats.ai_attack || 0} AI Â· ${stats.malware || 0} Malware Â· ${stats.sightings || 0} sightings)`;
      if ($("#maisp-sharing-mode") && _maispState.settings.sharing_mode) $("#maisp-sharing-mode").value = _maispState.settings.sharing_mode;
      if ($("#maisp-max-tlp") && _maispState.settings.max_share_tlp) $("#maisp-max-tlp").value = _maispState.settings.max_share_tlp;
      _renderMaispList();
    } catch (_) {}
  }

  function _collectMaispForm() {
    const rawIocs = ($("#ms-iocs")?.value || "").split(/\r?\n/).map((s) => s.trim()).filter(Boolean).map((ln) => {
      const idx = ln.indexOf(":");
      return idx > 0 ? { type: ln.slice(0, idx).trim(), value: ln.slice(idx + 1).trim() } : { type: "indicator", value: ln };
    });
    return {
      title: ($("#ms-title")?.value || "").trim(),
      threat_class: $("#ms-class")?.value || "ai_attack",
      severity: $("#ms-sev")?.value || "high",
      tlp: $("#ms-tlp")?.value || "TLP:GREEN",
      summary: ($("#ms-summary")?.value || "").trim(),
      iocs: rawIocs,
      mitre_attack: ($("#ms-attack")?.value || "").split(",").map((s) => s.trim()).filter(Boolean),
      mitre_atlas: ($("#ms-atlas")?.value || "").split(",").map((s) => s.trim()).filter(Boolean),
      containment_playbook: ($("#ms-playbook")?.value || "").trim(),
    };
  }

  function bindMaispEvents() {
    $("#maisp-search")?.addEventListener("input", (e) => {
      _maispState.search = e.target.value || "";
      _renderMaispList();
    });
    $("#maisp-class-tabs")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-maisp-class]");
      if (!btn) return;
      _maispState.threatClass = btn.dataset.maispClass || "";
      $$("#maisp-class-tabs [data-maisp-class]").forEach((b) => b.classList.toggle("active", b === btn));
      _renderMaispList();
    });
    $("#btn-maisp-save-settings")?.addEventListener("click", async () => {
      try {
        await api("/api/maisp/settings", {
          method: "POST",
          body: {
            sharing_mode: $("#maisp-sharing-mode")?.value || "consume_only",
            max_share_tlp: $("#maisp-max-tlp")?.value || "TLP:GREEN",
          },
        });
        toast("MAISP sharing posture saved.", "ok");
      } catch (err) {
        toast(err.message, "err");
      }
    });
    $("#btn-maisp-ingest")?.addEventListener("click", async () => {
      toast("Syncing public MAISP threat feeds...", "ok");
      try {
        await api("/api/maisp/ingest", { method: "POST", body: {} });
        await loadMaispUI();
        toast("MAISP feeds synced!", "ok");
      } catch (err) {
        toast(err.message, "err");
      }
    });
    $("#btn-maisp-compile")?.addEventListener("click", async () => {
      try {
        const res = await api("/api/maisp/compile-kpkg", { method: "POST", body: {} });
        toast(`Compiled signed MAISP .kpkg (${res.record_count} threats, max ${res.max_tlp})!`, "ok");
        loadKpkgs();
      } catch (err) {
        toast(err.message, "err");
      }
    });
    $("#btn-maisp-new")?.addEventListener("click", () => {
      const prev = $("#ms-scrub-preview");
      if (prev) prev.style.display = "none";
      openModal("modal-maisp-submit");
    });
    $("#btn-ms-preview-scrub")?.addEventListener("click", async () => {
      const prev = $("#ms-scrub-preview");
      try {
        const res = await api("/api/maisp/sanitize-preview", { method: "POST", body: _collectMaispForm() });
        if (prev) {
          prev.style.display = "block";
          prev.textContent = `Scrubber Audit: ${res.redactions_total} redaction(s), ${res.dropped_private_iocs} private IOC(s) dropped. Sanitized Summary: ${res.sanitized?.summary || "(empty)"}`;
        }
      } catch (err) {
        toast(err.message, "err");
      }
    });
    $("#maisp-submit-form")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const res = await api("/api/maisp/records", { method: "POST", body: _collectMaispForm() });
        closeModal("modal-maisp-submit");
        $("#maisp-submit-form")?.reset();
        await loadMaispUI();
        toast(`Saved sanitized MAISP threat (${res.scrub?.redactions_total || 0} sensitive items scrubbed).`, "ok");
      } catch (err) {
        toast(err.message, "err");
      }
    });
    $("#maisp-list")?.addEventListener("click", async (e) => {
      const sBtn = e.target.closest(".btn-maisp-sighting");
      if (sBtn) {
        await api(`/api/maisp/records/${sBtn.dataset.mid}/sighting`, { method: "POST", body: {} });
        loadMaispUI();
        return;
      }
      const shBtn = e.target.closest(".btn-maisp-share");
      if (shBtn) {
        try {
          const res = await api("/api/maisp/share", { method: "POST", body: { record_id: Number(shBtn.dataset.mid) } });
          toast(res.message || "Shared sanitized record!", "ok");
          loadMaispUI();
        } catch (err) {
          toast(err.message, "err");
        }
      }
    });
  }

  /* ==================== BOOTSTRAP ==================== */
  async function init() {
    bindAllEvents();
    bindV13PlatformEvents();
    bindConnectEvents();
    bindUpdateEvents();
    bindMaispEvents();
    try {
      state.config = await api("/api/config");
      applyTheme(state.config.app?.theme || "dark");
      applyUiMode(state.config.app?.ui_mode || "simple", false);
      applyNetworkUI(state.config.internet?.enabled ?? false);
      populateSettingsForm();
    } catch (_) {}

    await Promise.all([
      loadHealth(),
      loadKpkgs(),
      loadConversations(),
      loadCluster(),
      loadModels(),
      loadMcpServers(),
      loadRpcStatus(),
      loadProjectMemories(),
      loadWorkspaceGitStatus(),
      loadWorkspaceProposals(),
      loadLocalSkills(),
      loadAutomations(),
      loadVoiceStatus(),
      loadEditionUI(),
      loadApiKeysUI(),
      loadMemoryTierAndScalingUI(),
      loadKpkgFeedsUI(),
      loadMeshGroupsUI(),
      loadConnectors(),
      checkDailyUpdatesUI(),
      loadMaispUI(),
    ]);

    // Check once per 24h while the desktop app remains open
    setInterval(checkDailyUpdatesUI, 86400 * 1000);

    setInterval(loadHealth, 12000);
    // Fast 1.5s in-memory Beehive live sync so BOTH Leader & Worker machines see instant task updates!
    setInterval(() => {
      if ($("#tab-collaborate")?.classList.contains("active")) {
        pollCollabLive();
      }
    }, 1500);
    // Light background live check every 4s so sidebar lights up with "ðŸ Live" even from Chat tab
    setInterval(() => {
      if (!$("#tab-collaborate")?.classList.contains("active")) {
        pollCollabLive();
      }
    }, 4000);
    setInterval(() => {
      if ($("#tab-collaborate")?.classList.contains("active")) {
        probeAndSyncCluster(false);
      }
    }, 15000);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
