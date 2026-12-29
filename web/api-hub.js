"use strict";
/* sparking Unified Single-Port (:8000) API & Password Hub + Inline Request Inspector.
   Zero external dependencies; XSS-hardened via esc(); supports plain HTTP LAN clipboard fallback. */
(function () {
  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
  const t = (k, p) => (window.BTI18N ? window.BTI18N.t(k, p) : k);

  function getUiAuthKey() {
    try { return sessionStorage.getItem("sparking.key") || ""; } catch (_) { return ""; }
  }

  function adminHeaders(jsonBody) {
    const k = getUiAuthKey();
    return {
      "x-sparking-admin": "1",
      ...(jsonBody ? { "Content-Type": "application/json" } : {}),
      ...(k ? { Authorization: `Bearer ${k}` } : {}),
    };
  }

  async function copyText(btn, val, origLabel) {
    let ok = false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(val);
        ok = true;
      }
    } catch (_) {}
    if (!ok) {
      const ta = document.createElement("textarea");
      ta.value = val;
      ta.readOnly = true;
      ta.style.cssText = "position:fixed;top:-9999px;left:-9999px;opacity:0";
      document.body.appendChild(ta);
      try { ta.focus({ preventScroll: true }); } catch (_) {}
      ta.select();
      try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
      ta.remove();
    }
    if (btn) {
      const prev = origLabel || btn.dataset.orig || btn.textContent;
      btn.dataset.orig = prev;
      btn.textContent = ok ? t("api.copied") : prev;
      btn.classList.toggle("copied", ok);
      clearTimeout(btn._ct);
      btn._ct = setTimeout(() => {
        btn.textContent = prev;
        btn.classList.remove("copied");
      }, 1400);
    }
  }

  const st = {
    loaded: false,
    model: "deepseek-v4.1-flash",
    apiKey: "",
    apiKeyEnabled: false,
    editable: false,
    reveal: false,
    agentTab: "claude",
    rotateArmed: false,
    rotateTimer: null,
    msg: "",
    msgKind: "",
    pdSupported: true,
    pdEditable: true,
    pdMode: "auto",
    pdPiggyMax: 48,
    pdMinSteps: 3,
    pdMaxPauseMs: 260,
    pdBurstSteps: 4,
    pdMsg: "",
    pdMsgKind: "",
    pdPopOpen: false,
    openTabFn: null,
    paneEl: null,

    // Inline Request Inspector (#p-mon)
    monEl: null,
    monTimer: null,
    monInFlight: false,
    monAbort: null,
    monLastHtml: "",
    monRecords: [],
    monSelId: null,
    monDetail: null,
    monView: "read",
    monFilter: "all",
  };

  function maskedKey(k) {
    if (!k) return t("api.noKey");
    if (st.reveal) return k;
    if (k.length <= 8) return "•".repeat(k.length);
    return k.slice(0, 3) + "•".repeat(Math.min(14, k.length - 7)) + k.slice(-4);
  }

  function baseOrigin() {
    return window.location.origin;
  }

  function buildAgentSnippet(kind) {
    const origin = baseOrigin();
    const v1 = `${origin}/v1`;
    const key = st.apiKey || "sk-spark-local";
    const model = st.model || "deepseek-v4.1-flash";
    if (kind === "claude") {
      return `export ANTHROPIC_BASE_URL="${origin}"\nexport ANTHROPIC_API_KEY="${key}"\nexport ANTHROPIC_MODEL="${model}"\nclaude`;
    }
    if (kind === "codex") {
      return `# ~/.codex/config.toml (OpenAI Responses API /v1/responses)\nmodel = "${model}"\nmodel_provider = "sparking"\n\n[model_providers.sparking]\nname = "sparking"\nbase_url = "${v1}"\nenv_key = "SPARKING_API_KEY"\nwire_api = "responses"\n\n# Shell:\nexport SPARKING_API_KEY="${key}"\ncodex`;
    }
    if (kind === "cursor") {
      return `OpenAI Base URL : ${v1}\nAPI Key         : ${key}\nModel ID        : ${model}\nProtocols       : /v1/chat/completions · /v1/responses · /v1/messages`;
    }
    return `curl ${v1}/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -H "Authorization: Bearer ${key}" \\\n  -d '{"model":"${model}","messages":[{"role":"user","content":"Write a lock-free ring buffer in C++20"}],"stream":true}'`;
  }

  function pdBadgeLabel(m) {
    if (m === "auto") return t("pd.modeAuto");
    if (m === "decode") return t("pd.modeDecode");
    if (m === "custom") return t("pd.modeCustom");
    return t("pd.modePrefill");
  }

  function pdIcon(m) {
    if (m === "auto") return "⚖️";
    if (m === "decode") return "🚀";
    if (m === "custom") return "🎛️";
    return "⚡";
  }

  function pdShortLabel(m) {
    if (m === "auto") return t("pd.shortAuto");
    if (m === "decode") return t("pd.shortDecode");
    if (m === "custom") return t("pd.shortCustom");
    return t("pd.shortPrefill");
  }

  function renderStrip() {
    const legacy = document.getElementById("api-strip");
    if (legacy) {
      legacy.hidden = true;
      legacy.innerHTML = "";
    }
    const wrap = document.getElementById("top-pd");
    if (!wrap) return;
    wrap.hidden = !st.pdSupported;
    if (!st.pdSupported) {
      wrap.removeAttribute("data-open");
      wrap.innerHTML = "";
      return;
    }
    if (st.pdPopOpen) wrap.setAttribute("data-open", "");
    else wrap.removeAttribute("data-open");

    const piggyVal = wrap.querySelector("#pd-pop-piggy") ? wrap.querySelector("#pd-pop-piggy").value : st.pdPiggyMax;
    const minVal = wrap.querySelector("#pd-pop-min") ? wrap.querySelector("#pd-pop-min").value : st.pdMinSteps;
    const pauseVal = wrap.querySelector("#pd-pop-pause") ? wrap.querySelector("#pd-pop-pause").value : st.pdMaxPauseMs;
    const burstVal = wrap.querySelector("#pd-pop-burst") ? wrap.querySelector("#pd-pop-burst").value : st.pdBurstSteps;

    const modes = ["decode", "auto", "prefill", "custom"];
    wrap.innerHTML =
      `<button type="button" class="pd-trig" data-pd-toggle aria-haspopup="true" aria-expanded="${st.pdPopOpen}" title="${esc(pdBadgeLabel(st.pdMode))}">` +
        `<span class="pd-trig-k">${esc(t("pd.stripLabel"))}</span>` +
        `<b class="pd-trig-v">${pdIcon(st.pdMode)} ${esc(pdShortLabel(st.pdMode))}</b>` +
      `</button>` +
      `<div class="pd-pop" role="dialog" aria-label="${esc(t("pd.stripLabel"))}">` +
        `<div class="pd-pop-hd"><span>${esc(t("pd.stripLabel"))}</span><small>${esc(t("pd.modeLabel"))}</small></div>` +
        `<div class="pd-opts" role="radiogroup">` +
          modes.map(m =>
            `<button type="button" class="pd-opt${st.pdMode === m ? " on" : ""}" role="radio" aria-checked="${st.pdMode === m}" data-pdmode-pick="${m}"${st.pdEditable ? "" : " disabled"}>` +
              `<span class="pd-opt-t">${esc(pdBadgeLabel(m))}</span>` +
              `<i class="pd-chk" aria-hidden="true">${st.pdMode === m ? "✓" : ""}</i>` +
            `</button>`
          ).join("") +
        `</div>` +
        (st.pdMode === "custom" ? (
          `<form class="pd-pop-form" id="pd-pop-form">` +
            `<div class="pd-pop-grid">` +
              `<label class="pd-pf"><span title="${esc(t("pd.piggyMax"))}">${esc(t("pd.piggyMax"))}</span><input id="pd-pop-piggy" type="number" min="0" max="512" value="${esc(piggyVal)}"${st.pdEditable ? "" : " disabled"}></label>` +
              `<label class="pd-pf"><span title="${esc(t("pd.minSteps"))}">${esc(t("pd.minSteps"))}</span><input id="pd-pop-min" type="number" min="1" max="16" value="${esc(minVal)}"${st.pdEditable ? "" : " disabled"}></label>` +
              `<label class="pd-pf"><span title="${esc(t("pd.maxPauseMs"))}">${esc(t("pd.maxPauseMs"))}</span><input id="pd-pop-pause" type="number" min="0" max="5000" value="${esc(pauseVal)}"${st.pdEditable ? "" : " disabled"}></label>` +
              `<label class="pd-pf"><span title="${esc(t("pd.burstSteps"))}">${esc(t("pd.burstSteps"))}</span><input id="pd-pop-burst" type="number" min="1" max="16" value="${esc(burstVal)}"${st.pdEditable ? "" : " disabled"}></label>` +
            `</div>` +
            (st.pdEditable ? `<button type="submit" class="as-btn accent pd-pop-save">${esc(t("pd.apply"))}</button>` : "") +
          `</form>`
        ) : "") +
        (st.pdMsg ? `<div class="ah-msg ${esc(st.pdMsgKind)}">${esc(st.pdMsg)}</div>` : "") +
      `</div>`;

    const popForm = wrap.querySelector("#pd-pop-form");
    if (popForm) {
      popForm.onsubmit = async e => {
        e.preventDefault();
        const piggy = parseInt(wrap.querySelector("#pd-pop-piggy")?.value ?? "64", 10);
        const minS = parseInt(wrap.querySelector("#pd-pop-min")?.value ?? "1", 10);
        const pauseMs = parseInt(wrap.querySelector("#pd-pop-pause")?.value ?? "650", 10);
        const burstS = parseInt(wrap.querySelector("#pd-pop-burst")?.value ?? "2", 10);
        await updatePdPolicy({
          mode: "custom",
          piggy_max: Number.isFinite(piggy) ? piggy : 64,
          min_steps: Number.isFinite(minS) ? minS : 1,
          max_pause_ms: Number.isFinite(pauseMs) ? pauseMs : 650,
          burst_steps: Number.isFinite(burstS) ? burstS : 2,
        });
      };
    }
  }

  function renderPane() {
    const root = st.paneEl || document.getElementById("p-api");
    if (!root) return;
    st.paneEl = root;
    const origin = baseOrigin();
    const v1 = `${origin}/v1`;
    const model = st.model || "deepseek-v4.1-flash";
    const snippet = buildAgentSnippet(st.agentTab);

    const protos = [
      ["OpenAI Chat", "POST /v1/chat/completions · tools · vision · reasoning_content"],
      ["Claude Code (Anthropic)", "POST /v1/messages · /v1/messages/count_tokens · x-api-key · thinking/tool_use"],
      ["Codex CLI (Responses)", "POST /v1/responses · /v1/responses/input_tokens · monotonic SSE"],
      ["OpenAI Completions & Models", "POST /v1/completions · GET /v1/models · /v1/models/{id}"],
      ["SGLang & Ops", "POST /tokenize · /detokenize · /flush_cache · GET /health_generate · /metrics"],
    ];

    const savedVal = root.querySelector("#ak-input") ? root.querySelector("#ak-input").value : "";

    root.innerHTML =
      `<div class="ah-grid">` +
        `<div class="ah-card">` +
          `<div class="ah-head"><h3>⚡ ${esc(t("api.hubTitle"))}</h3><p>${esc(t("api.hubSub"))}</p></div>` +
          `<div class="ah-rows">` +
            `<div class="ah-row"><span class="ah-k">${esc(t("api.endpoint"))}</span><code>${esc(v1)}</code><button type="button" class="as-btn" data-act="copy-v1">${esc(t("api.copy"))}</button></div>` +
            `<div class="ah-row"><span class="ah-k">${esc(t("api.anthropicEndpoint"))}</span><code>${esc(origin)}</code><button type="button" class="as-btn" data-act="copy-origin">${esc(t("api.copy"))}</button></div>` +
            `<div class="ah-row"><span class="ah-k">${esc(t("api.model"))}</span><code>${esc(model)}</code><button type="button" class="as-btn" data-act="copy-model">${esc(t("api.copy"))}</button></div>` +
            `<div class="ah-row"><span class="ah-k">${esc(t("api.password"))}</span><code class="as-key${st.reveal ? " rev" : ""}">${esc(maskedKey(st.apiKey))}</code>` +
              `<div class="ah-btns">` +
                (st.apiKey ? `<button type="button" class="as-btn" data-act="toggle-key">${esc(st.reveal ? t("api.hide") : t("api.show"))}</button>` : "") +
                (st.apiKey ? `<button type="button" class="as-btn" data-act="copy-key">${esc(t("api.copy"))}</button>` : "") +
              `</div>` +
            `</div>` +
          `</div>` +
          (st.editable ? (
            `<form class="ah-edit" id="ak-form">` +
              `<input id="ak-input" type="text" spellcheck="false" autocomplete="off" placeholder="${esc(t("api.customPlaceholder"))}" value="${esc(savedVal)}">` +
              `<button type="submit" class="as-btn accent ah-save">${esc(t("api.save"))}</button>` +
              `<button type="button" class="as-btn warn${st.rotateArmed ? " armed" : ""}" data-act="rotate-key">${esc(st.rotateArmed ? t("api.rotateConfirm") : t("api.rotate"))}</button>` +
            `</form>`
          ) : "") +
          (st.msg ? `<div class="ah-msg ${esc(st.msgKind)}">${esc(st.msg)}</div>` : "") +
          `<div class="ah-protos"><h4>${esc(t("api.protocolsTitle"))}</h4>` +
            `<div class="ah-plist">` +
              protos.map(p => `<div class="ah-pitem"><b><i>●</i> ${esc(p[0])}</b><span>${esc(p[1])}</span></div>`).join("") +
            `</div>` +
          `</div>` +
        `</div>` +
        `<div class="ah-col">` +
          `<div class="ah-card">` +
            `<div class="ah-head-row"><h3>${esc(t("api.snippetsTitle"))}</h3>` +
              `<button type="button" class="as-btn accent" data-act="copy-snippet">${esc(t("api.copy"))}</button>` +
            `</div>` +
            `<div class="ah-stabs" role="tablist">` +
              [["claude", "Claude Code"], ["codex", "Codex CLI"], ["cursor", "Cursor / OpenClaw"], ["curl", "cURL"]].map(([id, lbl]) =>
                `<button type="button" class="ah-stab${st.agentTab === id ? " on" : ""}" data-agent="${id}">${esc(lbl)}</button>`
              ).join("") +
            `</div>` +
            `<pre class="ah-code"><code>${esc(snippet)}</code></pre>` +
          `</div>` +
          (st.pdSupported ? (
            `<div class="ah-card pd-card">` +
              `<div class="ah-head"><h3>${esc(t("pd.title"))}</h3><p>${esc(t("pd.sub"))}</p></div>` +
              `<label class="pd-mode-pick"><span>${esc(t("pd.modeLabel"))}</span>` +
                `<select id="pd-mode-select" class="pd-select" data-pdmode-select${st.pdEditable ? "" : " disabled"} title="${esc(pdBadgeLabel(st.pdMode))}">` +
                  [["decode", "pd.shortDecode"], ["auto", "pd.shortAuto"], ["prefill", "pd.shortPrefill"], ["custom", "pd.shortCustom"]].map(([m, key]) =>
                    `<option value="${m}"${st.pdMode === m ? " selected" : ""}>${esc(t(key))}</option>`
                  ).join("") +
                `</select>` +
                `<small>${esc(pdBadgeLabel(st.pdMode))}</small>` +
              `</label>` +
              `<form class="ah-edit" id="pd-form">` +
                `<div class="pd-grid" style="flex:1 1 100%">` +
                  `<div class="pd-fld"><label for="pd-piggy" title="${esc(t("pd.piggyMax"))}">${esc(t("pd.piggyMax"))}</label><input id="pd-piggy" type="number" min="0" max="512" value="${esc(st.pdPiggyMax)}"${(!st.pdEditable || st.pdMode !== "custom") ? " disabled" : ""}></div>` +
                  `<div class="pd-fld"><label for="pd-min" title="${esc(t("pd.minSteps"))}">${esc(t("pd.minSteps"))}</label><input id="pd-min" type="number" min="1" max="16" value="${esc(st.pdMinSteps)}"${(!st.pdEditable || st.pdMode !== "custom") ? " disabled" : ""}></div>` +
                  `<div class="pd-fld"><label for="pd-pause" title="${esc(t("pd.maxPauseMs"))}">${esc(t("pd.maxPauseMs"))}</label><input id="pd-pause" type="number" min="0" max="5000" value="${esc(st.pdMaxPauseMs)}"${(!st.pdEditable || st.pdMode !== "custom") ? " disabled" : ""}></div>` +
                  `<div class="pd-fld"><label for="pd-burst" title="${esc(t("pd.burstSteps"))}">${esc(t("pd.burstSteps"))}</label><input id="pd-burst" type="number" min="1" max="16" value="${esc(st.pdBurstSteps)}"${(!st.pdEditable || st.pdMode !== "custom") ? " disabled" : ""}></div>` +
                `</div>` +
                (st.pdEditable && st.pdMode === "custom" ? `<button type="submit" class="as-btn accent ah-save">${esc(t("pd.apply"))}</button>` : "") +
              `</form>` +
              (st.pdMsg ? `<div class="ah-msg ${esc(st.pdMsgKind)}">${esc(st.pdMsg)}</div>` : "") +
            `</div>`
          ) : "") +
        `</div>` +
      `</div>`;

    const form = root.querySelector("#ak-form");
    if (form) {
      form.onsubmit = e => {
        e.preventDefault();
        const val = (root.querySelector("#ak-input")?.value || "").trim();
        if (val) updateApiKey({ api_key: val });
      };
    }
    const pdForm = root.querySelector("#pd-form");
    if (pdForm) {
      pdForm.onsubmit = e => {
        e.preventDefault();
        const piggy = parseInt(root.querySelector("#pd-piggy")?.value ?? "64", 10);
        const minS = parseInt(root.querySelector("#pd-min")?.value ?? "1", 10);
        const pauseMs = parseInt(root.querySelector("#pd-pause")?.value ?? "650", 10);
        const burstS = parseInt(root.querySelector("#pd-burst")?.value ?? "2", 10);
        updatePdPolicy({
          mode: "custom",
          piggy_max: Number.isFinite(piggy) ? piggy : 64,
          min_steps: Number.isFinite(minS) ? minS : 1,
          max_pause_ms: Number.isFinite(pauseMs) ? pauseMs : 650,
          burst_steps: Number.isFinite(burstS) ? burstS : 2,
        });
      };
    }
  }

  async function fetchApiInfo() {
    try {
      const r = await fetch("api/admin/api-info", { cache: "no-store", headers: adminHeaders(false) });
      if (!r.ok) return;
      const d = await r.json();
      st.loaded = true;
      if (d.model) st.model = d.model;
      st.apiKey = d.api_key || "";
      st.apiKeyEnabled = !!d.api_key_enabled;
      st.editable = !!d.editable;
      if (d.pd_policy && d.pd_policy.supported) {
        applyPdState(d.pd_policy);
      } else if (d.pd_policy && d.pd_policy.supported === false) {
        st.pdSupported = false;
      }
      renderStrip();
      if (st.paneEl && !st.paneEl.hidden) renderPane();
    } catch (_) {}
  }

  function applyPdState(p) {
    st.pdSupported = !!p.supported;
    st.pdEditable = !!p.editable;
    st.pdMode = p.mode || "decode";
    if (typeof p.piggy_max === "number") st.pdPiggyMax = p.piggy_max;
    if (typeof p.min_steps === "number") st.pdMinSteps = p.min_steps;
    if (typeof p.max_pause_ms === "number") st.pdMaxPauseMs = p.max_pause_ms;
    if (typeof p.burst_steps === "number") st.pdBurstSteps = p.burst_steps;
  }

  async function updatePdPolicy(payload) {
    st.pdMsg = "";
    try {
      const r = await fetch("api/admin/pd-policy", {
        method: "POST",
        headers: adminHeaders(true),
        body: JSON.stringify(payload),
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) {
        st.pdMsg = (d.error && d.error.message) || `HTTP ${r.status}`;
        st.pdMsgKind = "err";
        renderStrip();
        if (st.paneEl && !st.paneEl.hidden) renderPane();
        return false;
      }
      applyPdState(d);
      st.pdMsg = t("pd.savedOk");
      st.pdMsgKind = "ok";
      renderStrip();
      if (st.paneEl && !st.paneEl.hidden) renderPane();
      return true;
    } catch (e) {
      st.pdMsg = e.message || "Request failed";
      st.pdMsgKind = "err";
      renderStrip();
      if (st.paneEl && !st.paneEl.hidden) renderPane();
      return false;
    }
  }

  async function updateApiKey(payload) {
    st.msg = "";
    try {
      const r = await fetch("api/admin/api-key", {
        method: "POST",
        headers: adminHeaders(true),
        body: JSON.stringify(payload),
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) {
        st.msg = (d.error && d.error.message) || `HTTP ${r.status}`;
        st.msgKind = "err";
        renderPane();
        return;
      }
      st.apiKey = d.api_key || "";
      st.apiKeyEnabled = !!st.apiKey;
      if (st.apiKey) {
        try { sessionStorage.setItem("sparking.key", st.apiKey); } catch (_) {}
        window.dispatchEvent(new CustomEvent("sparking:key-rotated", { detail: st.apiKey }));
      }
      st.reveal = true;
      st.msg = t("api.savedOk");
      st.msgKind = "ok";
      const inp = st.paneEl && st.paneEl.querySelector("#ak-input");
      if (inp) inp.value = "";
      renderStrip();
      renderPane();
    } catch (e) {
      st.msg = e.message || "Request failed";
      st.msgKind = "err";
      renderPane();
    }
  }

  function handleAction(e) {
    const ab = e.target.closest("[data-agent]");
    if (ab) {
      st.agentTab = ab.dataset.agent;
      renderPane();
      return;
    }
    const btn = e.target.closest("[data-act]");
    if (!btn) return;
    const act = btn.dataset.act;
    const origin = baseOrigin();
    if (act === "copy-v1") copyText(btn, `${origin}/v1`);
    else if (act === "copy-origin") copyText(btn, origin);
    else if (act === "copy-model") copyText(btn, st.model || "deepseek-v4.1-flash");
    else if (act === "copy-key" && st.apiKey) copyText(btn, st.apiKey);
    else if (act === "copy-snippet") copyText(btn, buildAgentSnippet(st.agentTab));
    else if (act === "toggle-key") {
      st.reveal = !st.reveal;
      renderStrip();
      if (st.paneEl && !st.paneEl.hidden) renderPane();
    } else if (act === "open-api") {
      if (st.openTabFn) st.openTabFn("api");
    } else if (act === "rotate-key") {
      if (!st.rotateArmed) {
        st.rotateArmed = true;
        clearTimeout(st.rotateTimer);
        st.rotateTimer = setTimeout(() => { st.rotateArmed = false; if (st.paneEl && !st.paneEl.hidden) renderPane(); }, 4000);
        renderPane();
      } else {
        clearTimeout(st.rotateTimer);
        st.rotateArmed = false;
        updateApiKey({ action: "rotate" });
      }
    }
  }

  // ---- Inline Single-Page Request Inspector (#p-mon) ----
  async function refreshInlineMonitor(force) {
    if (!st.monEl || st.monEl.hidden || document.hidden) return;
    if (st.monInFlight && !force) return;
    if (st.monAbort) { try { st.monAbort.abort(); } catch (_) {} }
    const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    st.monAbort = ctrl;
    st.monInFlight = true;
    try {
      const k = getUiAuthKey();
      const hdrs = k ? { Authorization: `Bearer ${k}` } : {};
      const opts = ctrl ? { cache: "no-store", headers: hdrs, signal: ctrl.signal } : { cache: "no-store", headers: hdrs };
      const r = await fetch("api/monitor", opts);
      if (!r.ok) return;
      const d = await r.json();
      st.monRecords = d.records || [];
      if (st.monSelId && !st.monRecords.some(x => x.id === st.monSelId)) {
        st.monSelId = null;
        st.monDetail = null;
      }
      if (!st.monSelId && st.monRecords.length) {
        st.monSelId = st.monRecords[0].id;
      }
      if (st.monSelId) {
        const rd = await fetch(`api/monitor?id=${encodeURIComponent(st.monSelId)}`, opts);
        if (rd.ok) st.monDetail = await rd.json();
      } else {
        st.monDetail = null;
      }
      if (st.monEl && !st.monEl.hidden) drawInlineMonitor();
    } catch (_) {} finally {
      if (st.monAbort === ctrl) {
        st.monAbort = null;
        st.monInFlight = false;
      }
    }
  }

  function drawInlineMonitor() {
    const el = st.monEl;
    if (!el) return;
    const recs = st.monRecords.filter(r => {
      if (st.monFilter === "active") return r.state === "queued" || r.state === "generating";
      if (st.monFilter === "error") return r.state === "error" || (r.http_status && r.http_status >= 400);
      return true;
    });
    const listHtml = recs.length
      ? recs.map(r => {
          const u = r.usage || {}, tm = r.timings || {};
          const pTok = u.prompt_tokens ?? u.input_tokens ?? "-";
          const cTok = u.completion_tokens ?? u.output_tokens ?? "-";
          const tps = typeof tm.predicted_per_second === "number" && tm.predicted_per_second > 0 ? `${tm.predicted_per_second.toFixed(1)} tok/s` : "";
          const dt = new Date((r.started_at || 0) * 1000).toLocaleTimeString([], { hour12: false });
          return `<button type="button" class="im-row${r.id === st.monSelId ? " sel" : ""}" data-mid="${esc(r.id)}">` +
            `<div class="im-rtop"><b>${esc(r.path || "/v1/chat/completions")}</b><span class="im-st ${esc(r.state)}">${esc(r.state)}</span></div>` +
            `<div class="im-rsub"><span>${esc(dt)}</span><span>in:${esc(pTok)} out:${esc(cTok)}</span>${tps ? `<b>${esc(tps)}</b>` : ""}</div>` +
          `</button>`;
        }).join("")
      : `<div class="qnone">${esc(t("requests.noRequestsYet"))}</div>`;

    let detHtml = `<div class="qnone">${esc(t("requests.noRequestsYet"))}</div>`;
    if (st.monDetail) {
      const d = st.monDetail;
      let bodyTxt = "";
      if (st.monView === "read") {
        const parts = [];
        if (d.reasoning) parts.push(`/* --- Reasoning / Thinking --- */\n${d.reasoning}`);
        if (d.output) parts.push(d.output);
        if (Array.isArray(d.tool_calls) && d.tool_calls.length) {
          parts.push(`/* --- Tool Calls (${d.tool_calls.length}) --- */\n` + d.tool_calls.map(tc => `${tc.name}(${tc.arguments})`).join("\n"));
        }
        bodyTxt = parts.join("\n\n") || d.error_msg || "(empty)";
      } else if (st.monView === "input") {
        bodyTxt = d.input || "";
      } else {
        bodyTxt = d.response || d.output || "";
      }
      detHtml =
        `<div class="im-dhead">` +
          `<div class="ah-stabs">` +
            [["read", "Transcript"], ["input", "Raw Input"], ["response", "Raw Output"]].map(([v, lbl]) =>
              `<button type="button" class="ah-stab${st.monView === v ? " on" : ""}" data-mview="${v}">${esc(lbl)}</button>`
            ).join("") +
          `</div>` +
          `<div class="ah-btns">` +
            `<button type="button" class="as-btn" data-mact="copy">${esc(t("api.copy"))}</button>` +
            `<button type="button" class="as-btn warn" data-mact="clear">${esc(t("static.monitor.clearAll") || "Clear")}</button>` +
          `</div>` +
        `</div>` +
        `<pre class="ah-code im-pre"><code>${esc(bodyTxt)}</code></pre>`;
    }

    const nextHtml =
      `<div class="im-wrap">` +
        `<div class="im-left">` +
          `<div class="ah-stabs">` +
            [["all", "All"], ["active", "Active"], ["error", "Errors"]].map(([f, lbl]) =>
              `<button type="button" class="ah-stab${st.monFilter === f ? " on" : ""}" data-mflt="${f}">${esc(lbl)}</button>`
            ).join("") +
          `</div>` +
          `<div class="im-list">${listHtml}</div>` +
        `</div>` +
        `<div class="im-right">${detHtml}</div>` +
      `</div>`;
    if (nextHtml === st.monLastHtml) return;
    const prevList = el.querySelector(".im-list");
    const prevPre = el.querySelector(".im-pre");
    const listTop = prevList ? prevList.scrollTop : 0;
    const preTop = prevPre ? prevPre.scrollTop : 0;
    const preLeft = prevPre ? prevPre.scrollLeft : 0;
    st.monLastHtml = nextHtml;
    el.innerHTML = nextHtml;
    const nextList = el.querySelector(".im-list");
    const nextPre = el.querySelector(".im-pre");
    if (nextList && listTop) nextList.scrollTop = listTop;
    if (nextPre) {
      if (preTop) nextPre.scrollTop = preTop;
      if (preLeft) nextPre.scrollLeft = preLeft;
    }
  }

  document.addEventListener("click", async e => {
    const topPd = e.target.closest("#top-pd");
    if (topPd) {
      const tog = e.target.closest("[data-pd-toggle]");
      if (tog) {
        st.pdPopOpen = !st.pdPopOpen;
        if (!st.pdPopOpen) st.pdMsg = "";
        renderStrip();
        return;
      }
      const pick = e.target.closest("[data-pdmode-pick]");
      if (pick) {
        if (!st.pdEditable) return;
        const nextMode = pick.dataset.pdmodePick;
        if (nextMode === st.pdMode) {
          if (nextMode !== "custom") {
            st.pdPopOpen = false;
            renderStrip();
          }
          return;
        }
        const confirmed = window.confirm(t("pd.confirmMode", { mode: pdBadgeLabel(nextMode) }));
        if (!confirmed) return;
        if (nextMode === "custom") {
          st.pdMode = "custom";
          st.pdMsg = "";
          st.pdPopOpen = true;
          renderStrip();
          if (st.paneEl && !st.paneEl.hidden) renderPane();
          document.getElementById("pd-pop-piggy")?.focus();
        } else {
          const ok = await updatePdPolicy({ mode: nextMode });
          if (ok) {
            st.pdPopOpen = false;
            st.pdMsg = "";
            renderStrip();
          }
        }
        return;
      }
      return;
    }
    if (st.pdPopOpen) {
      st.pdPopOpen = false;
      st.pdMsg = "";
      renderStrip();
    }
    if (e.target.closest("#api-strip") || e.target.closest("#p-api")) {
      handleAction(e);
      return;
    }
    if (e.target.closest("#p-mon")) {
      const rb = e.target.closest("[data-mid]");
      if (rb) { st.monSelId = rb.dataset.mid; refreshInlineMonitor(true); return; }
      const vb = e.target.closest("[data-mview]");
      if (vb) { st.monView = vb.dataset.mview; drawInlineMonitor(); return; }
      const fb = e.target.closest("[data-mflt]");
      if (fb) { st.monFilter = fb.dataset.mflt; drawInlineMonitor(); return; }
      const ma = e.target.closest("[data-mact]");
      if (ma) {
        if (ma.dataset.mact === "copy" && st.monDetail) {
          const code = st.monEl.querySelector(".im-pre code");
          if (code) copyText(ma, code.textContent || "");
        } else if (ma.dataset.mact === "clear") {
          const k = getUiAuthKey();
          await fetch("api/monitor/clear", {
            method: "POST",
            headers: { "Content-Type": "application/json", ...(k ? { Authorization: `Bearer ${k}` } : {}) },
            body: "{}",
          }).catch(() => {});
          st.monRecords = []; st.monSelId = null; st.monDetail = null;
          drawInlineMonitor();
        }
      }
    }
  });

  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && st.pdPopOpen) {
      st.pdPopOpen = false;
      st.pdMsg = "";
      renderStrip();
      document.querySelector("#top-pd [data-pd-toggle]")?.focus();
    }
  });

  document.addEventListener("change", e => {
    const sel = e.target.closest("[data-pdmode-select]");
    if (!sel || !st.pdEditable) return;
    const nextMode = sel.value;
    if (nextMode === st.pdMode) return;
    const confirmed = window.confirm(t("pd.confirmMode", { mode: pdBadgeLabel(nextMode) }));
    if (!confirmed) {
      renderStrip();
      if (st.paneEl && !st.paneEl.hidden) renderPane();
      return;
    }
    if (nextMode === "custom") {
      st.pdMode = "custom";
      st.pdMsg = "";
      renderStrip();
      if (st.paneEl && !st.paneEl.hidden) renderPane();
    } else {
      updatePdPolicy({ mode: nextMode });
    }
  });

  window.addEventListener("sparking:auth", () => {
    fetchApiInfo();
  });

  window.SPARKING_API = {
    init(openTabFn) {
      st.openTabFn = openTabFn;
      renderStrip();
      fetchApiInfo();
    },
    sync(stateSnap) {
      if (stateSnap && stateSnap.engine && stateSnap.engine.model && stateSnap.engine.model !== st.model) {
        st.model = stateSnap.engine.model;
        renderStrip();
        if (st.paneEl && !st.paneEl.hidden) renderPane();
      }
      if (!st.loaded) fetchApiInfo();
    },
    mount(el) {
      st.paneEl = el;
      renderPane();
      fetchApiInfo();
    },
    mountMonitor(el, active) {
      st.monEl = el;
      clearInterval(st.monTimer);
      st.monTimer = null;
      if (!active && st.monAbort) {
        try { st.monAbort.abort(); } catch (_) {}
        st.monAbort = null;
        st.monInFlight = false;
      }
      if (active) {
        st.monLastHtml = "";
        drawInlineMonitor();
        refreshInlineMonitor(true);
        st.monTimer = setInterval(() => refreshInlineMonitor(false), 1500);
      }
    },
  };
})();
