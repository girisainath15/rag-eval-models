(() => {
  "use strict";

  // ------------------------------------------------------------------ helpers
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (x, d = 3) => (x == null || Number.isNaN(+x) ? "–" : Number(x).toFixed(d));
  const pct = (x, d = 1) => (x == null ? "–" : (100 * x).toFixed(d) + "%");
  const int = (x) => (x == null ? "–" : Number(x).toLocaleString());
  const dur = (s) => (s == null ? "–" : s < 60 ? `${s.toFixed(s < 10 ? 2 : 1)} s` : `${Math.floor(s / 60)} m ${Math.round(s % 60)} s`);
  const mb = (x) => (x == null ? "–" : x >= 1024 ? `${(x / 1024).toFixed(1)} GB` : `${Math.round(x)} MB`);
  const kch = (x) => (x >= 1000 ? `${(x / 1000).toFixed(x >= 10000 ? 0 : 1)}K ch` : `${x} ch`);
  const ago = (t) => (t ? new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "–");
  const M = ["answer_relevance", "context_relevance", "faithfulness", "hallucination"];
  const TALLY = { answer_relevance: "Irrelevant answers", context_relevance: "Irrelevant contexts",
    faithfulness: "Unfaithful", hallucination: "Hallucinated" };
  const store = {
    get(k, d) { try { const v = localStorage.getItem("rag-eval:" + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
    set(k, v) { try { localStorage.setItem("rag-eval:" + k, JSON.stringify(v)); } catch { /* private mode */ } },
  };
  let INFO = null;

  async function api(path, opts = {}) {
    const o = { ...opts };
    if (o.json !== undefined) {
      o.method = o.method || "POST";
      o.headers = { "Content-Type": "application/json" };
      o.body = JSON.stringify(o.json);
      delete o.json;
    }
    const r = await fetch(path, o);
    const text = await r.text();
    let data;
    try { data = text ? JSON.parse(text) : null; } catch { data = text; }
    if (!r.ok) {
      const d = data && data.detail;
      throw new Error(d ? (typeof d === "string" ? d : JSON.stringify(d)) : `${r.status} ${r.statusText}`);
    }
    return data;
  }

  let toastTimer;
  function toast(msg, err = false) {
    const t = $("#toast");
    t.textContent = msg;
    t.className = "show" + (err ? " err" : "");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (t.className = ""), err ? 6000 : 3000);
  }

  const mlabel = (m) => INFO.metrics[m].label;
  const verdict = (m, r) => (r == null
    ? `<span class="verdict na">n/a</span>`
    : `<span class="verdict ${r.pass ? "good" : "bad"}">${r.pass ? "✓" : "✗"} ${esc(r.pass ? INFO.metrics[m].good : INFO.metrics[m].bad)}</span>`);
  const pill = (v) => (v ? `<span class="pill ${v.pass ? "good" : "bad"}">${fmt(v.score)}</span>` : `<span class="pill na">–</span>`);
  const labelTag = (l) => (l == null ? `<span class="muted">–</span>` : l === 1
    ? `<span class="verdict good">grounded</span>` : `<span class="verdict bad">hallucinated</span>`);
  const meter = (score, thr, good) =>
    `<div class="meter"><div class="fill ${good ? "good" : "bad"}" style="width:${Math.max(1, Math.min(100, score * 100))}%"></div>` +
    `<div class="thr" style="left:calc(${thr * 100}% - 1px)" title="threshold ${fmt(thr)}"></div></div>`;

  function highlight(text, spans, cls = "") {
    if (!spans || !spans.length) return esc(text);
    let out = "", pos = 0;
    [...spans].sort((a, b) => a.start - b.start).forEach((s) => {
      if (s.start < pos) return;
      out += esc(text.slice(pos, s.start)) +
        `<mark class="${cls}" title="${s.score != null ? "score " + fmt(s.score) : "annotated"}">${esc(text.slice(s.start, s.end))}</mark>`;
      pos = s.end;
    });
    return out + esc(text.slice(pos));
  }

  function chips(container, selected, onChange) {
    container.innerHTML = M.map((m) =>
      `<label class="chip ${selected.includes(m) ? "on" : ""}" title="${esc(INFO.metrics[m].help)}">` +
      `<input type="checkbox" value="${m}" ${selected.includes(m) ? "checked" : ""}>${esc(mlabel(m))}</label>`).join("");
    container.onchange = (e) => {
      e.target.closest(".chip").classList.toggle("on", e.target.checked);
      if (onChange) onChange(picked(container));
    };
  }
  const picked = (container) => $$("input:checked", container).map((i) => i.value);

  // Metric result cards, shared by the Evaluate tab and the row detail dialog.
  function cards(results, metrics, item, ms = {}, missing = {}) {
    return `<div class="cards">${metrics.map((m) => {
      const meta = INFO.metrics[m], r = results[m];
      let body;
      if (!r) {
        const need = (missing[m] || meta.needs).join(" + ");
        body = `<div class="missing">Not scored: needs ${esc(need)}.</div>`;
      } else {
        body = `<div class="score-line"><div class="big">${fmt(r.score)}</div>${verdict(m, r)}` +
          `${meter(r.score, meta.threshold, r.pass)}<span class="thr-label">thr ${fmt(meta.threshold, 2)}</span></div>`;
        if (m === "context_relevance" && r.chunks) {
          body += `<div class="sub">${r.chunks.map((s, i) =>
            `<div class="subrow ${i === r.best_chunk ? "best" : ""}"><span class="lbl">Chunk ${i + 1}</span>` +
            `${meter(s, meta.threshold, s >= meta.threshold)}<span class="val">${fmt(s)}</span></div>`).join("")}</div>` +
            `<div class="note">Best chunk ${r.best_chunk + 1} · mean ${fmt(r.mean)} · ${pct(r.relevant_fraction, 0)} of chunks relevant</div>`;
        }
        if (m === "faithfulness") {
          if (r.sentences) {
            body += `<div class="sub">${r.sentences.map((s) =>
              `<div class="sent ${s.supported ? "" : "bad"}"><span class="s">${fmt(s.score)}</span>${esc(s.text)}</div>`).join("")}</div>`;
          }
          body += `<div class="note">Score: ${r.mode === "whole" ? "whole answer in one pass" : `weakest sentence, each checked against ${r.windows} context windows`}` +
            `${r.sentences && r.mode === "whole" ? " · per-sentence breakdown shown for reference" : ""}</div>`;
        }
        if (m === "hallucination" && item) {
          body += `<div class="answer-hl">${highlight(item.answer, r.spans)}</div>` +
            `<div class="note">${r.spans.length ? `${r.spans.length} unsupported span${r.spans.length > 1 ? "s" : ""} highlighted` : "No unsupported spans found."}${r.windows > 1 ? ` · ${r.windows} context windows` : ""}</div>`;
        }
      }
      return `<div class="card"><div class="card-top"><h3>${esc(meta.label)}</h3><span class="help">${esc(meta.help)}</span>` +
        `${ms[m] != null ? `<span class="ms">${fmt(ms[m], 1)} ms</span>` : ""}</div>${body}</div>`;
    }).join("")}</div>`;
  }

  // ------------------------------------------------------------------ tabs
  function showTab(name) {
    if (!["evaluate", "batch", "results", "models", "sizing"].includes(name)) name = "evaluate";
    $$(".tab").forEach((t) => (t.hidden = t.id !== "tab-" + name));
    $$(".tabs a").forEach((a) => a.classList.toggle("on", a.dataset.tab === name));
    if (!INFO) return;
    if (name === "batch") Batch.history();
    if (name === "results") Results.jobs();
    if (name === "models") Models.show();
    if (name === "sizing") Sizing.show();
  }
  window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));

  // ------------------------------------------------------------------ Evaluate tab
  const EXAMPLES = [
    { name: "Wrong year (hallucination)", query: "When was Acme founded?",
      chunks: ["Acme was founded in 1998 in Austin by Jane Ortiz.", "Acme makes industrial sensors."],
      answer: "Acme was founded in 2004 by Jane Ortiz." },
    { name: "Grounded answer", query: "When was Acme founded?",
      chunks: ["Acme was founded in 1998 in Austin by Jane Ortiz.", "Acme makes industrial sensors."],
      answer: "Acme was founded in 1998, in Austin, by Jane Ortiz." },
    { name: "One claim not supported", query: "How long is the warranty and what does it cover?",
      chunks: ["The warranty covers manufacturing defects for 24 months from the date of purchase. Water damage and accidental drops are not covered.",
        "Repairs under warranty are free of charge at any authorised service centre."],
      answer: "The warranty lasts 24 months and covers manufacturing defects. Repairs are free at authorised centres, and a replacement phone is provided within 48 hours." },
    { name: "Off-topic answer", query: "How do I reset my password?",
      chunks: ["To reset your password, click 'Forgot password' on the sign-in page. We will email you a link that is valid for 30 minutes.",
        "The premium plan costs $12 per month and includes priority support."],
      answer: "The premium plan costs $12 per month and includes priority support." },
    { name: "Retrieval missed the answer", query: "At what temperature does water boil on the summit of Mount Everest?",
      chunks: ["Mount Everest is Earth's highest mountain above sea level, on the border between Nepal and China.",
        "The first confirmed ascent of Everest was in 1953 by Edmund Hillary and Tenzing Norgay."],
      answer: "Water boils at about 70 °C on the summit of Mount Everest because the air pressure is so low." },
  ];

  const Evaluate = {
    init() {
      $("#example").innerHTML = `<option value="">Choose…</option>` + EXAMPLES.map((e, i) => `<option value="${i}">${esc(e.name)}</option>`).join("");
      $("#example").onchange = (e) => { if (e.target.value !== "") this.fill(EXAMPLES[+e.target.value]); };
      $("#add-chunk").onclick = () => { this.addChunk(""); $$("#chunks textarea").pop().focus(); };
      chips($("#eval-metrics"), store.get("eval-metrics", M), (v) => store.set("eval-metrics", v));
      $("#explain").checked = store.get("explain", false);
      $("#explain").onchange = (e) => store.set("explain", e.target.checked);
      const saved = store.get("eval-form", null);
      this.fill(saved || EXAMPLES[0]);
      $("#eval-form").onsubmit = (e) => { e.preventDefault(); this.run(); };
      $("#eval-form").onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); this.run(); } };
    },
    addChunk(text) {
      const wrap = document.createElement("div");
      wrap.className = "chunk";
      wrap.innerHTML = `<span class="idx"></span><textarea rows="2" placeholder="Retrieved chunk"></textarea>` +
        `<button type="button" class="btn ghost small rm" title="Remove chunk">✕</button>`;
      $("textarea", wrap).value = text;
      $(".rm", wrap).onclick = () => { wrap.remove(); if (!$$("#chunks .chunk").length) this.addChunk(""); this.renumber(); };
      $("#chunks").appendChild(wrap);
      this.renumber();
    },
    renumber() { $$("#chunks .idx").forEach((el, i) => (el.textContent = i + 1)); },
    fill(ex) {
      $("#query").value = ex.query || "";
      $("#answer").value = ex.answer || "";
      $("#chunks").innerHTML = "";
      (ex.chunks && ex.chunks.length ? ex.chunks : [""]).forEach((c) => this.addChunk(c));
    },
    item() {
      return { query: $("#query").value, chunks: $$("#chunks textarea").map((t) => t.value).filter((v) => v.trim()), answer: $("#answer").value };
    },
    async run() {
      const metrics = picked($("#eval-metrics"));
      if (!metrics.length) return toast("Pick at least one metric.", true);
      const item = this.item();
      store.set("eval-form", item);
      const btn = $("#eval-btn");
      btn.disabled = true; btn.textContent = "Evaluating…";
      try {
        const r = await api("/api/evaluate", { json: { ...item, metrics, explain: $("#explain").checked } });
        $("#eval-results").className = "";
        $("#eval-results").innerHTML = cards(r.results, metrics, item, r.ms, r.missing);
        $("#eval-time").textContent = `${fmt(r.total_ms, 0)} ms total`;
      } catch (e) {
        toast(e.message, true);
      } finally {
        btn.disabled = false; btn.textContent = "Evaluate";
      }
    },
  };

  // ------------------------------------------------------------------ Batch tab
  const Batch = {
    dataset: null, jobId: null, timer: null, hbTimer: null, es: null, feed: null,
    init() {
      $$("#src-switch button").forEach((b) => (b.onclick = () => this.source(b.dataset.src)));
      chips($("#batch-metrics"), store.get("batch-metrics", M), (v) => store.set("batch-metrics", v));
      $("#batch-size").value = String(store.get("batch-size", 32));
      $("#batch-size").onchange = (e) => store.set("batch-size", +e.target.value);
      $("#run-btn").onclick = () => this.run();
      const drop = $("#drop"), file = $("#file");
      file.onchange = () => file.files[0] && this.upload(file.files[0]);
      ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
      ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
      drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && this.upload(e.dataTransfer.files[0]));
      this.halubench();
      this.resume();
    },
    source(src) {
      $$("#src-switch button").forEach((b) => b.classList.toggle("on", b.dataset.src === src));
      $("#src-sample").hidden = src !== "sample";
      $("#src-upload").hidden = src !== "upload";
    },

    // ---- HaluBench sample
    async halubench() {
      let st;
      try { st = await api("/api/samples/halubench"); } catch (e) { $("#hb-desc").textContent = e.message; return; }
      $("#hb-desc").innerHTML = `<b>${esc(st.title)}</b> · ${esc(st.description)} <a href="${esc(st.url)}" target="_blank" rel="noopener">Dataset card</a> (CC BY-NC 2.0).`;
      const body = $("#hb-body");
      if (st.status === "ready") {
        clearInterval(this.hbTimer); this.hbTimer = null;
        if (body.dataset.ready) return;
        body.dataset.ready = "1";
        const srcs = Object.entries(st.sources);
        body.innerHTML =
          `<div class="field"><span>Sources <small class="muted">${int(st.total)} rows in the repo copy · click to include / exclude</small></span>` +
          `<div class="chips" id="hb-sources">${srcs.map(([k, v]) =>
            `<label class="chip on" title="median context ${int(v.median_context_chars)} characters (~${int(Math.round(v.median_context_chars / 4))} tokens)"><input type="checkbox" value="${esc(k)}" checked>${esc(k)} <span class="count">${int(v.rows)} · ~${kch(v.median_context_chars)}</span></label>`).join("")}</div>` +
          `<small class="muted">~ = median context length. Long contexts dominate run time and memory: covidQA (~16K characters, up to the 8K-token window) is about 10× slower per row than the rest.</small></div>` +
          `<div class="hb-grid">` +
          `<label class="field"><span>Rows</span><input type="number" id="hb-n" min="1" max="${st.total}" value="${store.get("hb-n", 1000)}"></label>` +
          `<label class="field"><span>Sampling</span><select id="hb-bal"><option value="1">Balanced across sources</option><option value="0">Random</option></select></label>` +
          `<label class="field"><span>Seed</span><input type="number" id="hb-seed" value="13"></label>` +
          `<div class="field"><button class="btn primary" id="hb-load">Load sample</button></div></div>`;
        $("#hb-sources").onchange = (e) => e.target.closest(".chip").classList.toggle("on", e.target.checked);
        $("#hb-load").onclick = () => this.loadSample();
      } else if (st.status === "downloading") {
        const p = st.total ? st.done / st.total : 0;
        body.innerHTML = `<div class="progress"><div style="width:${p * 100}%"></div></div><p class="muted small">Downloading HaluBench… ${pct(p, 0)}</p>`;
        if (!this.hbTimer) this.hbTimer = setInterval(() => this.halubench(), 1000);
      } else {
        clearInterval(this.hbTimer); this.hbTimer = null;
        body.innerHTML = (st.status === "error" ? `<p class="warn">Download failed: ${esc(st.error)}</p>` : "") +
          `<p class="muted small">samples/halubench.jsonl is missing from this copy of the repo. Download it once (7.5 MB) and it is saved there.</p>` +
          `<button class="btn primary" id="hb-dl">Download HaluBench</button>`;
        $("#hb-dl").onclick = async () => { await api("/api/samples/halubench/download", { method: "POST" }); this.halubench(); };
      }
    },
    async loadSample() {
      const n = Math.max(1, +$("#hb-n").value || 1000);
      store.set("hb-n", n);
      const sources = picked($("#hb-sources"));
      if (!sources.length) return toast("Pick at least one source.", true);
      const all = $$("#hb-sources input").length === sources.length;
      try {
        const ds = await api("/api/samples/halubench/load", {
          json: { n, sources: all ? [] : sources, seed: +$("#hb-seed").value || 0, balanced: $("#hb-bal").value === "1" },
        });
        this.showDataset(ds);
      } catch (e) { toast(e.message, true); }
    },

    // ---- upload
    async upload(file) {
      const card = $("#dataset-card");
      card.innerHTML = `<div class="ds-card muted">Reading ${esc(file.name)} (${(file.size / 1048576).toFixed(1)} MB)…</div>`;
      const fd = new FormData();
      fd.append("file", file);
      try {
        this.showDataset(await api("/api/datasets/upload", { method: "POST", body: fd }));
      } catch (e) {
        card.innerHTML = `<div class="ds-card"><p class="warn">${esc(e.message)}</p></div>`;
      } finally {
        $("#file").value = "";
      }
    },

    showDataset(ds) {
      this.dataset = ds;
      const s = ds.stats;
      const cols = Object.entries(ds.columns).map(([k, v]) => `${k} ← <code>${esc(v)}</code>`).join(" · ");
      const srcs = Object.entries(s.sources);
      $("#dataset-card").innerHTML = `<div class="ds-card">
        <div class="ds-head"><strong>${esc(ds.name)}</strong><span class="muted small">loaded · ${int(s.rows)} rows</span></div>
        ${ds.warnings.map((w) => `<p class="warn">⚠ ${esc(w)}</p>`).join("")}
        <div class="kv">
          <span>Columns: ${cols}</span>
        </div>
        <div class="kv">
          <span>Avg query <b>${int(s.avg_chars.query)}</b> chars</span>
          <span>Avg context <b>${int(s.avg_chars.context)}</b> chars in <b>${s.avg_chunks}</b> chunk(s)</span>
          <span>Avg answer <b>${int(s.avg_chars.answer)}</b> chars</span>
          <span>Labelled <b>${int(s.labelled)}</b></span>
          ${srcs.length ? `<span>Sources ${srcs.map(([k, v]) => `<span class="tag">${esc(k)} ${int(v)}</span>`).join(" ")}</span>` : ""}
        </div>
        ${previewTable(ds.preview)}
        <p class="muted small">Showing the first ${ds.preview.length} rows.</p></div>`;
      $("#run-panel").hidden = false;
      $("#row-limit").placeholder = `all (${int(s.rows)})`;
      $("#row-limit").max = s.rows;
      $("#run-panel").scrollIntoView({ behavior: "smooth", block: "nearest" });
    },

    // ---- run + live progress
    async run() {
      if (!this.dataset) return toast("Load data first.", true);
      const metrics = picked($("#batch-metrics"));
      if (!metrics.length) return toast("Pick at least one metric.", true);
      const limit = +$("#row-limit").value || null;
      try {
        const job = await api("/api/jobs", {
          json: { dataset_id: this.dataset.id, metrics, batch_size: +$("#batch-size").value, limit },
        });
        this.watch(job.id);
        this.history();
      } catch (e) { toast(e.message, true); }
    },
    async resume() {
      try {
        const jobs = await api("/api/jobs");
        const active = jobs.find((j) => j.status === "running" || j.status === "queued");
        if (active) this.watch(active.id);
      } catch { /* ignore */ }
    },
    // Live run: Server-Sent Events push every finished record, progress and CPU / memory samples.
    async watch(id) {
      this.jobId = id;
      if (this.es) { this.es.close(); this.es = null; }
      clearInterval(this.timer);
      let j;
      try { j = await api(`/api/jobs/${id}`); } catch (e) { return toast(e.message, true); }
      this.feedInit(j);
      this.live(j);
      Sys.streaming = true;
      if (!window.EventSource) return this.pollWatch(id);
      const es = new EventSource(`/api/jobs/${id}/stream`);
      this.es = es;
      es.addEventListener("rows", (e) => this.feedAppend(JSON.parse(e.data)));
      es.addEventListener("progress", (e) => this.live(JSON.parse(e.data)));
      es.addEventListener("system", (e) => Sys.push(JSON.parse(e.data)));
      es.addEventListener("end", (e) => { es.close(); this.es = null; this.finish(JSON.parse(e.data)); });
      // On a dropped connection the browser reconnects by itself and resumes after the last row it got.
    },
    pollWatch(id) {   // fallback for browsers without EventSource
      let shown = 0;
      const tick = async () => {
        let j;
        try { j = await api(`/api/jobs/${id}`); } catch (e) { clearInterval(this.timer); return toast(e.message, true); }
        if (j.done > shown) {
          const d = await api(`/api/jobs/${id}/rows?offset=${shown}&limit=${j.done - shown}`);
          this.feedAppend(d.rows);
          shown += d.rows.length;
        }
        this.live(j);
        if (!["running", "queued"].includes(j.status) && shown >= j.done) { clearInterval(this.timer); this.finish(j); }
      };
      tick();
      this.timer = setInterval(tick, 1000);
    },
    finish(j) {
      Sys.streaming = false;
      this.live(j);
      this.history();
      if (j.status === "done") toast(`Done: ${int(j.done)} rows in ${dur(j.elapsed)} · ${fmt(j.speed.rows_per_sec, 1)} rows/s`);
      if (j.status === "error") toast(j.error || "Run failed", true);
    },

    feedInit(j) {
      this.feed = { job: j, order: [], fails: Object.fromEntries(j.metrics.map((m) => [m, 0])), agree: {}, seen: 0 };
      $("#live").hidden = false;
      $("#feed-head").innerHTML = `<tr><th class="n">#</th><th>Query</th><th>Answer</th>` +
        j.metrics.map((m) => `<th class="n">${esc(mlabel(m))}</th>`).join("") +
        (j.has_labels ? `<th>Label</th>` : "") + (j.has_sources ? `<th>Source</th>` : "") + `</tr>`;
      $("#feed-body").innerHTML = "";
      $("#tally").innerHTML = "";
      $("#feed-count").textContent = "";
      $("#feed-body").onclick = (e) => {
        const tr = e.target.closest("tr[data-i]");
        if (tr) Detail.show(this.feed.job, this.feed.order, +tr.dataset.i);
      };
    },
    feedAppend(rows) {
      const f = this.feed;
      if (!f || !rows.length) return;
      const j = f.job;
      const box = $("#feed");
      rows.forEach((r) => {
        f.order.push(r.index);
        f.seen++;
        j.metrics.forEach((m) => {
          const v = r.scores && r.scores[m];
          if (!v) return;
          if (!v.pass) f.fails[m]++;
          if (r.label != null && (m === "faithfulness" || m === "hallucination")) {
            const a = f.agree[m] || (f.agree[m] = [0, 0]);
            a[0] += (v.pass ? 1 : 0) === r.label ? 1 : 0;
            a[1]++;
          }
        });
      });
      $("#feed-body").insertAdjacentHTML("beforeend", rows.map((r) => `<tr class="clickable" data-i="${r.index}">
        <td class="n">${r.index + 1}</td>
        <td class="text"><div class="clip">${esc(r.query) || `<span class="muted">–</span>`}</div></td>
        <td class="text"><div class="clip">${esc(r.answer)}</div></td>
        ${j.metrics.map((m) => `<td class="n">${r.scores ? pill(r.scores[m]) : `<span class="pill na">…</span>`}</td>`).join("")}
        ${j.has_labels ? `<td>${labelTag(r.label)}</td>` : ""}${j.has_sources ? `<td>${r.source ? `<span class="tag">${esc(r.source)}</span>` : ""}</td>` : ""}
      </tr>`).join(""));
      if ($("#follow").checked) box.scrollTop = box.scrollHeight;
      $("#feed-count").textContent = `· ${int(f.seen)} of ${int(j.rows)} records`;
      $("#tally").innerHTML = j.metrics.map((m) =>
        `<span class="verdict ${f.fails[m] ? "bad" : "good"}">${TALLY[m]} ${int(f.fails[m])}</span>`).join("") +
        Object.entries(f.agree).map(([m, [ok, n]]) =>
          `<span class="verdict na">${esc(mlabel(m))} agrees with label ${pct(ok / n, 0)}</span>`).join("");
    },

    live(j) {
      const el = $("#live-top");
      $("#live").hidden = false;
      const sp = j.speed, running = j.status === "running" || j.status === "queued";
      const p = j.rows ? j.done / j.rows : 0;
      const label = { queued: "Queued", running: "Running", done: "Finished", cancelled: "Cancelled", error: "Failed" }[j.status];
      const maxShare = Math.max(...j.metrics.map((m) => sp.per_metric[m].seconds || 0), 1e-9);
      const res = j.resources;
      el.innerHTML = `
        <div class="live-head"><h2>${label} · ${esc(j.name)}</h2>
          <div class="btn-row">${running ? `<button class="btn danger small" id="cancel-btn">Cancel</button>` :
            `<a class="btn primary small" href="#results" id="view-btn">View results →</a>`}</div></div>
        ${j.error ? `<p class="warn">${esc(j.error)}</p>` : ""}
        <div class="progress"><div style="width:${p * 100}%"></div></div>
        <div class="stats">
          <div class="stat"><div class="k">Rows</div><div class="v">${int(j.done)}<small>/ ${int(j.rows)}</small></div><div class="d">${pct(p, 0)} done</div></div>
          <div class="stat accent"><div class="k">Throughput</div><div class="v">${fmt(sp.rows_per_sec, 1)}<small>rows/s</small></div><div class="d">${j.metrics.length} metric${j.metrics.length > 1 ? "s" : ""} per row</div></div>
          <div class="stat"><div class="k">Time per row</div><div class="v">${fmt(sp.ms_per_row, 1)}<small>ms</small></div><div class="d">all metrics, amortised</div></div>
          <div class="stat"><div class="k">${running ? "Elapsed · ETA" : "Total time"}</div><div class="v">${dur(j.elapsed)}</div><div class="d">${running ? `ETA ${dur(sp.eta_seconds)}` : `${sp.batches} batches of ≤${j.batch_size}`}</div></div>
          <div class="stat"><div class="k">${j.batch_size === 1 ? "Latency per row" : "Latency per batch"}</div><div class="v">${fmt(sp.batch_ms_p50, 0)}<small>ms p50</small></div><div class="d">p95 ${fmt(sp.batch_ms_p95, 0)} ms</div></div>
          <div class="stat"><div class="k">CPU during run</div><div class="v">${res ? fmt(res.cpu_avg, 0) : "–"}<small>% avg</small></div><div class="d">${res ? `peak ${fmt(res.cpu_peak, 0)}% · ${fmt(res.cores_avg, 1)} cores busy` : "sampling…"}</div></div>
          <div class="stat"><div class="k">Peak memory</div><div class="v">${res ? mb(res.rss_peak_mb) : "–"}</div><div class="d">server process (models + data)</div></div>
        </div>
        <h3>Model time per metric</h3>
        <div class="bars">${j.metrics.map((m) => {
          const v = sp.per_metric[m];
          return `<div class="barrow"><span>${esc(mlabel(m))}</span><div class="track"><div style="width:${100 * (v.seconds || 0) / maxShare}%"></div></div>` +
            `<span class="val">${dur(v.seconds)} · ${fmt(v.rows_per_sec, 1)} rows/s · ${pct(v.share, 0)}</span></div>`;
        }).join("")}</div>
        <p class="note">Input: avg query ${int(j.input.query)} · context ${int(j.input.context)} (${j.input.chunks} chunks) · answer ${int(j.input.answer)} chars ·
          ${esc(INFO.precision)} on ${INFO.cpu_count} CPUs, threads: ${esc(String(INFO.threads))} · batch size ${j.batch_size}. Speed depends mostly on context length.
          Records arrive in groups of the batch size; use batch size 1 to see them one by one (slower).</p>`;
      const c = $("#cancel-btn");
      if (c) c.onclick = () => api(`/api/jobs/${j.id}/cancel`, { method: "POST" }).catch((e) => toast(e.message, true));
      const v = $("#view-btn");
      if (v) v.onclick = () => { Results.jobId = j.id; };
    },
    async history() {
      let jobs;
      try { jobs = await api("/api/jobs"); } catch { return; }
      const el = $("#history");
      if (!jobs.length) { el.className = "empty"; el.textContent = "No runs yet."; return; }
      el.className = "";
      el.innerHTML = `<div class="table-wrap"><table class="grid"><thead><tr>
        <th>Run</th><th>Status</th><th class="n">Rows</th><th>Metrics</th><th class="n">Batch</th><th class="n">Total time</th>
        <th class="n">Rows/s</th><th class="n">ms/row</th><th class="n">CPU avg</th><th class="n">Peak mem</th><th class="n">Avg context</th><th class="n">Started</th></tr></thead><tbody>
        ${jobs.map((j) => `<tr class="clickable" data-id="${j.id}">
          <td>${esc(j.name)}</td><td>${esc(j.status)}</td><td class="n">${int(j.done)} / ${int(j.rows)}</td>
          <td>${j.metrics.map((m) => `<span class="tag">${esc(mlabel(m))}</span>`).join(" ")}</td>
          <td class="n">${j.batch_size}</td><td class="n">${dur(j.elapsed)}</td>
          <td class="n"><b>${fmt(j.speed.rows_per_sec, 1)}</b></td><td class="n">${fmt(j.speed.ms_per_row, 1)}</td>
          <td class="n">${j.resources ? fmt(j.resources.cpu_avg, 0) + "%" : "–"}</td><td class="n">${j.resources ? mb(j.resources.rss_peak_mb) : "–"}</td>
          <td class="n">${int(j.input.context)} ch</td><td class="n">${ago(j.started)}</td></tr>`).join("")}
        </tbody></table></div>`;
      $$("tr[data-id]", el).forEach((tr) => (tr.onclick = () => { Results.jobId = tr.dataset.id; location.hash = "results"; }));
    },
  };

  // ------------------------------------------------------------------ CPU / memory meters
  const Sys = {
    hist: [], streaming: false, timer: null,
    init() {
      const s = INFO.system;
      $("#sys-note").textContent = s.container_limits
        ? `container limits: ${s.cpu_limit ? fmt(s.cpu_limit, 1) + " CPUs" : "no CPU limit"} · ${s.mem_limit_mb ? mb(s.mem_limit_mb) : "no memory limit"}`
        : `${s.logical_cpus} CPUs · sampled every ${s.interval}s`;
      this.poll();
      this.timer = setInterval(() => { if (!this.streaming && !$("#tab-batch").hidden) this.poll(); }, 1500);
    },
    async poll() {
      try {
        const d = await api("/api/system?seconds=120");
        this.hist = d.history;
        if (d.latest) this.render(d.latest);
      } catch { /* server busy or restarting */ }
    },
    push(s) {
      this.hist.push({ t: s.t, cpu: s.cpu, mem_pct: s.mem_pct, rss_mb: s.rss_mb });
      const cut = s.t - 120;
      while (this.hist.length && this.hist[0].t < cut) this.hist.shift();
      this.render(s);
    },
    level: (v) => (v >= 85 ? "high" : v >= 60 ? "mid" : ""),
    render(s) {
      $("#sys-cpu").innerHTML = `${fmt(s.cpu, 0)}%<small>${fmt(s.cores_busy, 1)} cores busy</small>`;
      const cb = $("#sys-cpu-bar");
      cb.style.width = `${Math.min(100, s.cpu)}%`;
      cb.className = this.level(s.cpu);
      $("#sys-cpu-d").textContent = `whole machine ${fmt(s.system_cpu, 0)}% · ${s.threads} threads in this server`;
      const lim = INFO.system.mem_limit_mb;
      $("#sys-mem-k").textContent = lim ? "Memory · container" : "Memory · machine";
      $("#sys-mem").innerHTML = `${fmt(s.mem_pct, 0)}%<small>${mb(s.mem_used_mb)} of ${mb(s.mem_total_mb)}</small>`;
      const mbar = $("#sys-mem-bar");
      mbar.style.width = `${Math.min(100, s.mem_pct)}%`;
      mbar.className = this.level(s.mem_pct);
      $("#sys-mem-d").textContent = `this server (models + data): ${mb(s.rss_mb)}`;
      const cores = s.per_core || [];
      const box = $("#sys-cores");
      if (box.children.length !== cores.length) box.innerHTML = cores.map(() => `<div class="core"><div></div></div>`).join("");
      cores.forEach((v, i) => {
        const bar = box.children[i].firstElementChild;
        bar.style.height = `${v}%`;
        box.children[i].title = `core ${i + 1}: ${v}%`;
      });
      $("#sys-cores-k").textContent = `· ${cores.length}`;
      $("#sys-cores-d").textContent = cores.length ? `busiest ${Math.max(...cores)}% · idle cores ${cores.filter((v) => v < 10).length}` : "";
      this.spark($("#sys-cpu-spark"), "cpu");
      this.spark($("#sys-mem-spark"), "mem_pct");
    },
    spark(svg, key) {
      const h = this.hist;
      const W = 300, H = 44, span = 120;
      const grid = `<line class="grid" x1="0" y1="${H / 2}" x2="${W}" y2="${H / 2}"/>`;
      if (h.length < 2) { svg.innerHTML = grid; return; }
      const t1 = h[h.length - 1].t, t0 = t1 - span;
      const pts = h.map((p) => [((p.t - t0) / span) * W, H - (Math.min(100, p[key]) / 100) * (H - 2) - 1]);
      const line = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
      svg.innerHTML = grid + `<polygon class="area" points="${pts[0][0].toFixed(1)},${H} ${line} ${pts[pts.length - 1][0].toFixed(1)},${H}"/>` +
        `<polyline class="line" points="${line}"/>`;
    },
  };

  function previewTable(rows) {
    return `<div class="table-wrap"><table class="grid"><thead><tr><th class="n">#</th><th>Query</th><th>Context</th><th>Answer</th><th>Label</th><th>Source</th></tr></thead><tbody>
      ${rows.map((r, i) => `<tr><td class="n">${i + 1}</td>
        <td class="text"><div class="clip">${esc(r.query) || `<span class="muted">–</span>`}</div></td>
        <td class="text"><div class="clip">${esc(r.chunks.join(" ⏐ "))}</div></td>
        <td class="text"><div class="clip">${esc(r.answer)}</div></td>
        <td>${labelTag(r.label)}</td><td>${r.source ? `<span class="tag">${esc(r.source)}</span>` : ""}</td></tr>`).join("")}
      </tbody></table></div>`;
  }

  // ------------------------------------------------------------------ Results tab
  const Results = {
    jobId: null, job: null, page: 0, size: 50, sort: "index", order: "asc", q: "", flag: "", rows: [],
    init() {
      $("#job-select").onchange = (e) => this.open(e.target.value);
      let t;
      $("#res-q").oninput = (e) => { clearTimeout(t); t = setTimeout(() => { this.q = e.target.value; this.page = 0; this.table(); }, 250); };
      $("#res-flag").onchange = (e) => { this.flag = e.target.value; this.page = 0; this.table(); };
    },
    async jobs() {
      let jobs;
      try { jobs = await api("/api/jobs"); } catch (e) { return toast(e.message, true); }
      const sel = $("#job-select");
      if (!jobs.length) {
        sel.innerHTML = `<option>No runs yet</option>`;
        return;
      }
      sel.innerHTML = jobs.map((j) => `<option value="${j.id}">${esc(j.name)} · ${int(j.done)} rows · ${esc(j.status)} · ${ago(j.started)}</option>`).join("");
      const id = jobs.some((j) => j.id === this.jobId) ? this.jobId : jobs[0].id;
      sel.value = id;
      this.open(id);
    },
    async open(id) {
      this.jobId = id;
      let j;
      try { j = await api(`/api/jobs/${id}`); } catch (e) { return toast(e.message, true); }
      this.job = j;
      $("#dl-csv").href = `/api/jobs/${id}/download?format=csv`;
      $("#dl-jsonl").href = `/api/jobs/${id}/download?format=jsonl`;
      this.summary(j);
      $("#res-table-panel").hidden = false;
      $$('#res-flag option[value$="_vs_label"]').forEach((o) => (o.hidden = !j.has_labels));
      $$("#res-flag option").forEach((o) => { if (M.includes(o.value)) o.hidden = !j.metrics.includes(o.value); });
      this.page = 0;
      this.table();
      if (j.status === "running" || j.status === "queued") setTimeout(() => this.jobId === id && location.hash === "#results" && this.open(id), 2000);
    },
    summary(j) {
      const s = j.summary, sp = j.speed;
      const tiles = j.metrics.map((m) => {
        const v = s.metrics[m] || {};
        return `<div class="stat"><div class="k">${esc(mlabel(m))}</div><div class="v">${pct(v.pass_rate)}<small>${esc(INFO.metrics[m].good.toLowerCase())}</small></div>` +
          `<div class="d">mean score ${fmt(v.mean)} · median ${fmt(v.median)} · n=${int(v.n)}</div></div>`;
      }).join("");
      let agree = "";
      const lab = Object.entries(s.labels);
      if (lab.length) {
        agree = `<div class="section-title">Agreement with labels <span class="muted small">(label 1 = grounded / PASS, 0 = hallucinated / FAIL)</span></div><div class="agree">` +
          lab.map(([m, v]) => `<div class="stat"><div class="k">${esc(mlabel(m))} vs label · n=${int(v.n)}</div>` +
            `<div class="v">${pct(v.accuracy)}<small>accuracy</small></div>` +
            `<div class="d">AUC ${fmt(v.auc)} · caught ${pct(v.caught)} of ${int(v.negatives)} bad answers · false alarms ${pct(v.false_alarms)} of ${int(v.positives)} good</div></div>`).join("") +
          `</div>`;
      }
      let bySrc = "";
      if (s.by_source.length > 1 || (s.by_source.length === 1 && s.by_source[0].source)) {
        const hasLab = s.by_source.some((g) => g.grounded_rate != null);
        bySrc = `<div class="section-title">By source</div><div class="table-wrap"><table class="grid"><thead><tr><th>Source</th><th class="n">Rows</th>
          <th class="n">Avg context</th>${hasLab ? `<th class="n">Grounded (label)</th>` : ""}
          ${j.metrics.map((m) => `<th class="n">${esc(mlabel(m))}</th>`).join("")}</tr></thead><tbody>
          ${s.by_source.map((g) => `<tr><td><span class="tag">${esc(g.source)}</span></td><td class="n">${int(g.n)}</td><td class="n">${int(g.avg_context_chars)} ch</td>
            ${hasLab ? `<td class="n">${pct(g.grounded_rate, 0)}</td>` : ""}
            ${j.metrics.map((m) => { const e = g.metrics[m]; return `<td class="n">${e ? `${pct(e.pass_rate, 0)} ${esc(INFO.metrics[m].good.toLowerCase())}` +
              (e.accuracy != null ? ` <span class="muted">· acc ${pct(e.accuracy, 0)}</span>` : "") : "–"}</td>`; }).join("")}</tr>`).join("")}
          </tbody></table></div>`;
      }
      $("#res-summary").className = "";
      $("#res-summary").innerHTML = `
        <div class="kv"><span>Status <b>${esc(j.status)}</b></span><span>Rows <b>${int(j.done)} / ${int(j.rows)}</b></span>
          <span>Total <b>${dur(j.elapsed)}</b></span><span>Throughput <b>${fmt(sp.rows_per_sec, 1)} rows/s</b></span>
          <span><b>${fmt(sp.ms_per_row, 1)}</b> ms/row</span><span>Batch <b>${j.batch_size}</b></span>
          ${j.resources ? `<span>CPU <b>${fmt(j.resources.cpu_avg, 0)}%</b> avg · peak ${fmt(j.resources.cpu_peak, 0)}%</span><span>Peak memory <b>${mb(j.resources.rss_peak_mb)}</b></span>` : ""}</div>
        <div class="stats">${tiles}</div>${agree}${bySrc}`;
    },
    async table() {
      if (!this.jobId) return;
      const qs = new URLSearchParams({ offset: this.page * this.size, limit: this.size, q: this.q, flag: this.flag, sort: this.sort, order: this.order });
      let d;
      try { d = await api(`/api/jobs/${this.jobId}/rows?${qs}`); } catch (e) { return toast(e.message, true); }
      this.rows = d.rows;
      const j = this.job;
      const arrow = (k) => (this.sort === k ? `<span class="arrow">${this.order === "asc" ? "▲" : "▼"}</span>` : "");
      const th = (k, label, cls = "") => `<th class="sortable ${cls}" data-sort="${k}">${label}${arrow(k)}</th>`;
      $("#res-table thead").innerHTML = `<tr>${th("index", "#", "n")}<th>Query</th><th>Context</th><th>Answer</th>` +
        j.metrics.map((m) => th(m, esc(mlabel(m)), "n")).join("") +
        (j.has_labels ? th("label", "Label") : "") + (j.has_sources ? th("source", "Source") : "") + `</tr>`;
      $("#res-table tbody").innerHTML = d.rows.length ? d.rows.map((r) => `<tr class="clickable" data-i="${r.index}">
          <td class="n">${r.index + 1}</td>
          <td class="text"><div class="clip">${esc(r.query) || `<span class="muted">–</span>`}</div></td>
          <td class="text"><div class="clip">${esc(r.context)}</div><span class="muted small">${r.n_chunks} chunk${r.n_chunks === 1 ? "" : "s"} · ${int(r.context_chars)} ch</span></td>
          <td class="text"><div class="clip">${esc(r.answer)}</div></td>
          ${j.metrics.map((m) => `<td class="n">${r.scores ? pill(r.scores[m]) : `<span class="pill na">…</span>`}</td>`).join("")}
          ${j.has_labels ? `<td>${labelTag(r.label)}</td>` : ""}${j.has_sources ? `<td>${r.source ? `<span class="tag">${esc(r.source)}</span>` : ""}</td>` : ""}
        </tr>`).join("") : `<tr><td colspan="20" class="empty">No rows match.</td></tr>`;
      $$("#res-table th.sortable").forEach((h) => (h.onclick = () => {
        const k = h.dataset.sort;
        if (this.sort === k) this.order = this.order === "asc" ? "desc" : "asc";
        else { this.sort = k; this.order = M.includes(k) ? "desc" : "asc"; }
        this.page = 0; this.table();
      }));
      $$("#res-table tr[data-i]").forEach((tr) => (tr.onclick = () => Detail.show(this.job, this.rows.map((x) => x.index), +tr.dataset.i)));
      const from = d.total ? d.offset + 1 : 0, to = d.offset + d.rows.length, pages = Math.max(1, Math.ceil(d.total / this.size));
      $("#res-count").textContent = `${int(d.total)} row${d.total === 1 ? "" : "s"}`;
      $("#pager").innerHTML = `<span>Rows ${int(from)}–${int(to)} of ${int(d.total)}</span><div class="btn-row">
        <button class="btn ghost small" id="pg-prev" ${this.page === 0 ? "disabled" : ""}>← Prev</button>
        <span class="small" style="align-self:center">Page ${this.page + 1} / ${pages}</span>
        <button class="btn ghost small" id="pg-next" ${this.page + 1 >= pages ? "disabled" : ""}>Next →</button></div>`;
      $("#pg-prev").onclick = () => { this.page--; this.table(); };
      $("#pg-next").onclick = () => { this.page++; this.table(); };
    },
  };

  // ------------------------------------------------------------------ row detail dialog
  const Detail = {
    index: null, row: null, job: null, order: [],
    show(job, order, index) { this.job = job; this.order = order; this.open(index); },
    init() {
      const dlg = $("#detail");
      $("#detail-close").onclick = () => dlg.close();
      dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
      $("#detail-prev").onclick = () => this.step(-1);
      $("#detail-next").onclick = () => this.step(1);
      dlg.addEventListener("keydown", (e) => {
        if (e.key === "ArrowLeft") this.step(-1);
        if (e.key === "ArrowRight") this.step(1);
      });
      $("#detail-copy").onclick = () => {
        if (!this.row) return;
        Evaluate.fill({ query: this.row.query, chunks: this.row.chunks, answer: this.row.answer });
        dlg.close();
        location.hash = "evaluate";
        Evaluate.run();
      };
    },
    step(d) {
      const k = this.order.indexOf(this.index);
      if (k >= 0 && this.order[k + d] != null) this.open(this.order[k + d]);
    },
    async open(index) {
      const j = this.job;
      let r;
      try { r = await api(`/api/jobs/${j.id}/rows/${index}`); } catch (e) { return toast(e.message, true); }
      this.index = index; this.row = r;
      const res = r.results || {};
      const cr = res.context_relevance;
      $("#detail-title").innerHTML = `Row ${index + 1} <span class="muted small">· id ${esc(r.id)}${r.source ? ` · ${esc(r.source)}` : ""}</span> ${r.label != null ? labelTag(r.label) : ""}`;
      $("#detail-body").innerHTML = `
        ${r.results ? cards(res, j.metrics, r) : `<p class="muted">Not evaluated yet.</p>`}
        <div class="block"><h3>Query</h3><div class="textbox">${esc(r.query) || `<span class="muted">–</span>`}</div></div>
        <div class="block"><h3>Context · ${r.chunks.length} chunk${r.chunks.length === 1 ? "" : "s"} · ${int(r.context_chars)} chars</h3>
          ${r.chunks.map((c, i) => `${r.chunks.length > 1 || cr ? `<div class="chunk-meta"><span>Chunk ${i + 1}${cr && i === cr.best_chunk ? " · best" : ""}</span>${cr ? `<span>context relevance ${fmt(cr.chunks[i])}</span>` : ""}</div>` : ""}
            <div class="textbox chunkbox ${cr && i === cr.best_chunk ? "best" : ""}">${esc(c)}</div>`).join("")}</div>
        <div class="block"><h3>Answer</h3><div class="textbox">${highlight(r.answer, res.hallucination ? res.hallucination.spans : [])}</div>
          ${res.hallucination ? `<div class="legend"><span><mark>highlighted</mark> = flagged as unsupported by the hallucination model</span></div>` : ""}</div>`;
      const order = this.order, k = order.indexOf(index);
      $("#detail-prev").disabled = k <= 0;
      $("#detail-next").disabled = k < 0 || k >= order.length - 1;
      const dlg = $("#detail");
      if (!dlg.open) dlg.showModal();
      $("#detail-body").scrollTop = 0;
    },
  };

  // ------------------------------------------------------------------ Models page (static model cards + live export info)
  const Models = {
    loaded: false,
    async show() {
      if (this.loaded) return;
      let d;
      try { d = await api("/api/models"); } catch (e) { $("#models-body").textContent = e.message; return; }
      this.loaded = true;
      $("#models-body").outerHTML = `<div id="models-body" style="display:flex;flex-direction:column;gap:16px">${this.render(d)}</div>`;
    },
    auc(x) {
      if (x == null) return "–";
      const cls = x >= 0.85 ? "score-hi" : x < 0.65 ? "score-lo" : "";
      return `<span class="${cls}">${fmt(x)}</span>`;
    },
    short: (name) => esc(String(name || "").split("/").pop()),
    link: (name, url) => (url ? `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(name)}</a>` : esc(name)),
    fileMb(live, file) { const f = (live.files || []).find((x) => x.name === file); return f ? `${fmt(f.mb, 1)} MB` : "–"; },
    unseenRange(c) {
      const sets = Object.values((c.unseen || {}).sets || {}).map((s) => s.auc).filter((x) => x != null);
      if (!sets.length) return "–";
      const lo = Math.min(...sets), hi = Math.max(...sets);
      return sets.length === 1 ? this.auc(lo) : `${this.auc(lo)}–${this.auc(hi)}`;
    },
    render(d) {
      const cards = d.cards, live = d.live, ms = M.filter((m) => cards[m]);
      if (!ms.length) return `<div class="panel empty">app/model_cards.json is missing. Run <code>python app/build_model_cards.py</code> on the training machine.</div>`;
      const a = cards[ms[0]].architecture || {};
      const totalInt8 = ms.reduce((s, m) => s + ((live[m].files.find((f) => f.name === "model.int8.onnx") || {}).mb || 0), 0);
      const overview = `<div class="panel">
        <div class="panel-head"><h2>Models</h2><span class="muted small">${ms.length} evaluators · ${fmt(totalInt8, 0)} MB of int8 ONNX in total</span></div>
        <p class="lead">Each evaluator is a 32M-parameter student, <b>${this.link(cards[ms[0]].student.name, cards[ms[0]].student.url)}</b>, distilled from a larger teacher on public datasets,
          then exported to ONNX and quantized to int8, so it runs on CPU with no PyTorch.</p>
        <div class="pipeline">
          ${[["1 · Data", "build_data.py: public datasets + hard negatives / perturbations, grouped stratified splits"],
             ["2 · Teacher", "a larger model scores every training row (cached)"],
             ["3 · Student", "trained on gold labels + teacher scores, early stopping on dev"],
             ["4 · Evaluate", "held-out test split + unseen datasets"],
             ["5 · ONNX fp32", `export.py, ~${fmt(cards[ms[0]].export.fp32_onnx_mb, 0)} MB, checked against PyTorch`],
             ["6 · int8", `dynamic quantization, ${fmt(totalInt8 / ms.length, 0)} MB, CPU serving`]]
            .map(([t, s], i) => `${i ? `<div class="pipe-arrow">→</div>` : ""}<div class="pipe-step"><b>${t}</b><span>${s}</span></div>`).join("")}
        </div>
        <div class="arch">${[
            `${esc((a.architectures || ["ModernBERT"])[0].replace(/For.*$/, ""))}`, `${a.num_hidden_layers} layers`, `hidden ${a.hidden_size}`,
            `${a.num_attention_heads} heads`, `FFN ${a.intermediate_size}`, `vocab ${int(a.vocab_size)}`, `window ${int(a.max_position_embeddings)} tokens`,
            `global attention every ${a.global_attn_every_n_layers} layers, local ${a.local_attention}`, "opset " + ((cards[ms[0]].export.int8_graph || {}).opset || "–")]
            .map((t) => `<span class="tag">${t}</span>`).join("")}</div>
        <div class="section-title">At a glance</div>
        <div class="table-wrap"><table class="grid"><thead><tr><th>Evaluator</th><th>Teacher</th><th>Student</th><th class="n">α (teacher share)</th>
          <th class="n">Train rows</th><th class="n">Test AUC</th><th class="n">Unseen AUC</th><th class="n">Threshold</th><th class="n">int8 ONNX</th><th class="n">fp32 ONNX</th></tr></thead><tbody>
          ${ms.map((m) => { const c = cards[m], l = live[m];
            const testAuc = m === "hallucination" ? (c.test && c.test.response || {}).auc : (c.test && c.test.all || {}).auc;
            return `<tr class="clickable" onclick="document.getElementById('mc-${m}').scrollIntoView({behavior:'smooth'})">
              <td><b>${esc(c.task)}</b></td><td>${this.short(c.teacher.name)} <span class="muted">${esc(c.teacher.params)}</span></td>
              <td>${this.short(c.student.name)}</td><td class="n">${c.training.alpha}</td>
              <td class="n">${int((c.splits || {}).total ? c.splits.total.train : null)}</td>
              <td class="n">${this.auc(testAuc)}${m === "hallucination" ? ` <span class="muted small">resp.</span>` : ""}</td>
              <td class="n">${this.unseenRange(c)}</td><td class="n">${fmt(l.threshold)}</td>
              <td class="n">${this.fileMb(l, "model.int8.onnx")}</td><td class="n muted">${c.export.fp32_onnx_mb ? fmt(c.export.fp32_onnx_mb, 0) + " MB" : "–"}</td></tr>`; }).join("")}
          </tbody></table></div>
        <p class="note">AUC colour: green ≥ 0.85, orange &lt; 0.65. "Unseen" = datasets the model never trained on (range across sets). The fp32 ONNX files and PyTorch
          checkpoints are not in the repo (over GitHub's 100 MB limit); only the int8 models ship. HaluBench's HaluEval / RAGTruth parts overlap training sources.</p>
      </div>`;
      return overview + ms.map((m) => this.card(m, cards[m], live[m])).join("");
    },
    card(m, c, l) {
      const isH = m === "hallucination";
      const kv = (rows) => `<table class="kvt">${rows.filter(Boolean).map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("")}</table>`;
      const sp = c.splits;
      const splitTable = sp ? `<div class="table-wrap" style="margin-top:10px"><table class="grid"><thead><tr><th>Dataset</th><th class="n">Train</th><th class="n">Dev</th><th class="n">Test</th></tr></thead><tbody>
          ${Object.entries(sp.by_dataset).sort((x, y) => y[1].train - x[1].train).map(([k, v]) => `<tr><td><span class="tag">${esc(k)}</span></td><td class="n">${int(v.train)}</td><td class="n">${int(v.dev)}</td><td class="n">${int(v.test)}</td></tr>`).join("")}
          ${sp.total ? `<tr><td><b>Total</b></td><td class="n"><b>${int(sp.total.train)}</b></td><td class="n"><b>${int(sp.total.dev)}</b></td><td class="n"><b>${int(sp.total.test)}</b></td></tr>` : ""}
        </tbody></table></div>` : "";
      let quality;
      if (isH) {
        const r = (label, x) => `<tr><td>${label}</td><td class="n">${int((x.response || x).n)}</td><td class="n">${x.token_f1 != null ? fmt(x.token_f1) : "–"}</td><td class="n">${x.span_f1 != null ? fmt(x.span_f1) : "–"}</td>
          <td class="n">${this.auc((x.response || x).auc)}</td><td class="n">${fmt((x.response || x).f1)}</td><td class="n">${fmt((x.response || x).accuracy)}</td></tr>`;
        const sets = Object.entries((c.unseen || {}).sets || {});
        quality = `<table class="grid"><thead><tr><th>Split</th><th class="n">n</th><th class="n">Token F1</th><th class="n">Span F1</th><th class="n">Resp. AUC</th><th class="n">Resp. F1</th><th class="n">Resp. acc</th></tr></thead><tbody>
          ${c.dev ? r("Dev", c.dev) : ""}${c.test ? r("Test", c.test) : ""}
          ${sets.map(([k, v]) => r(`Unseen · ${esc(k)}`, v)).join("")}
        </tbody></table>
        ${sets.filter(([, v]) => v.caught != null).map(([k, v]) => `<p class="note">${esc(k)}: flagged ${pct(v.caught, 0)} of hallucinated answers and passed ${pct(v.clean_accepted, 0)} of clean ones.</p>`).join("")}
        <p class="note">Token / span F1 = how well the flagged words match the gold hallucinated words. Response = whole answer flagged or not.</p>`;
      } else {
        const r = (label, x) => x ? `<tr><td>${label}</td><td class="n">${int(x.n)}</td><td class="n">${this.auc(x.auc)}</td><td class="n">${fmt(x.f1)}</td><td class="n">${fmt(x.precision)}</td><td class="n">${fmt(x.recall)}</td><td class="n">${fmt(x.accuracy)}</td></tr>` : "";
        const u = c.unseen || {};
        quality = `<table class="grid"><thead><tr><th>Split</th><th class="n">n</th><th class="n">AUC</th><th class="n">F1</th><th class="n">Precision</th><th class="n">Recall</th><th class="n">Accuracy</th></tr></thead><tbody>
          ${r("Dev", c.dev)}${r("Test", c.test && c.test.all)}${c.test_long ? r("Test · long (~5K tokens)", c.test_long) : ""}
          ${Object.entries(u.sets || {}).map(([k, v]) => r(`Unseen · ${esc(k)}`, v)).join("")}
          ${u.overall && Object.keys(u.sets || {}).length > 1 ? r("Unseen · overall", u.overall) : ""}
        </tbody></table>`;
      }
      const bySource = c.test && c.test.by_source && Object.keys(c.test.by_source).length ? `<details class="more"><summary>Test results by source${!isH && c.test.by_length ? " and by length" : ""}</summary>
        <div class="table-wrap" style="margin-top:8px"><table class="grid"><thead><tr><th>Source</th>${isH ? `<th class="n">Token F1</th><th class="n">Resp. AUC</th>` : `<th class="n">n</th><th class="n">AUC</th><th class="n">F1</th><th class="n">Accuracy</th>`}</tr></thead><tbody>
        ${Object.entries(c.test.by_source).map(([k, v]) => isH
          ? `<tr><td><span class="tag">${esc(k)}</span></td><td class="n">${fmt(v.token_f1)}</td><td class="n">${v.response_auc ? this.auc(v.response_auc) : "–"}</td></tr>`
          : `<tr><td><span class="tag">${esc(k)}</span></td><td class="n">${int(v.n)}</td><td class="n">${this.auc(v.auc)}</td><td class="n">${fmt(v.f1)}</td><td class="n">${fmt(v.accuracy)}</td></tr>`).join("")}
        ${!isH ? Object.entries(c.test.by_length || {}).map(([k, v]) => `<tr><td>length ${esc(k)} tokens</td><td class="n">${int(v.n)}</td><td class="n">${this.auc(v.auc)}</td><td class="n">${fmt(v.f1)}</td><td class="n">${fmt(v.accuracy)}</td></tr>`).join("") : ""}
        </tbody></table></div><p class="note">${isH
          ? "HaluEval test rows carry no gold word spans, so their token F1 is 0 by construction; judge them by response AUC. Perturbation rows are all hallucinated, so they have no AUC."
          : "Sources containing only one class have no AUC and a 0 F1 for that class; read their accuracy instead."}</p></details>` : "";
      const g = c.export.int8_graph || {};
      const io = (xs) => xs.map((x) => `<span class="mono">${esc(x.name)}</span> <span class="muted mono">[${x.shape.map(esc).join(", ")}] ${esc(x.type.replace("tensor(", "").replace(")", ""))}</span>`).join("<br>");
      return `<div class="panel model-card" id="mc-${m}">
        <div class="mc-head"><h2>${esc(c.task)}</h2><span class="muted small">${esc(c.project)} · ${esc(c.head)}</span></div>
        <p class="lead"><b>Input:</b> ${esc(c.input)} &nbsp;→&nbsp; <b>Output:</b> ${esc(c.output)}</p>
        <div class="mc-grid">
          <div class="mc-block"><h3>Teacher → student</h3>${kv([
            ["Teacher", `${this.link(c.teacher.name, c.teacher.url)} <span class="muted">(${esc(c.teacher.params)})</span>`],
            ["Student", `${this.link(c.student.name, c.student.url)} <span class="muted">(${esc(c.student.params)})</span>`],
            ["Loss mix α", `${c.training.alpha} — ${Math.round(c.training.alpha * 100)}% of the loss from the teacher's scores, ${Math.round((1 - c.training.alpha) * 100)}% from gold labels`],
            ["Teacher preset", `<span class="mono">--teacher ${esc(c.teacher.preset)}</span>`],
            ["Other students", (c.other_students || []).map((s) => this.short(s)).join(", ") || "–"]])}</div>
          <div class="mc-block"><h3>Training run</h3>${kv([
            ["Epochs (max)", c.training.epochs], ["Learning rate", esc(c.training.lr)],
            ["Train max length", `${int(c.training.train_max_len)} tokens <span class="muted">(serves up to ${int(l.serve_max_len)})</span>`],
            ["Best checkpoint", `step ${int(c.training.best_step)}`], ["Early stopping", esc(c.training.early_stopping)]])}
            <pre class="cmd">${esc(c.command)}</pre></div>
          <div class="mc-block"><h3>Training data</h3><ul class="dlist">${c.train_data.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>${splitTable}</div>
          <div class="mc-block"><h3>Unseen test data</h3><ul class="dlist">${c.unseen_data.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
            <h3 style="margin-top:14px">Quality</h3><div class="table-wrap">${quality}</div>${bySource}</div>
          <div class="mc-block wide"><h3>ONNX export &amp; config (deployed)</h3>
            <div class="mc-grid" style="margin-top:0">
              <div>${kv([
                ["Folder", `<span class="mono">${esc(l.dir)}</span>`],
                ["Served model", `<span class="mono">${esc(l.model_file)}</span> · <b>${this.fileMb(l, "model.int8.onnx")}</b>`],
                ["fp32 ONNX", c.export.fp32_onnx_mb ? `${fmt(c.export.fp32_onnx_mb, 1)} MB <span class="muted">(not in repo)</span>` : "–"],
                ["PyTorch checkpoint", c.export.checkpoint_mb ? `${fmt(c.export.checkpoint_mb, 1)} MB <span class="muted">(not in repo)</span>` : "–"],
                ["Quantization", esc(c.export.quantization)],
                ["Graph", `opset ${g.opset || "–"} · ${int(g.nodes)} nodes · ${Object.entries(g.quant_ops || {}).map(([k, v]) => `${esc(k)} ×${v}`).join(", ")}`],
                ["Runtime", `${esc((l.providers || []).join(", "))} · loaded in ${fmt(l.load_seconds, 2)} s`]])}</div>
              <div>${kv([
                ["Threshold", `<b>${fmt(l.threshold, 4)}</b> <span class="muted">(chosen on dev)</span>`],
                ["Window", `${int(l.serve_max_len)} tokens`], ["Tokenizer vocab", int(l.vocab_size)],
                ["Inputs", io(l.inputs)], ["Outputs", io(l.outputs)],
                ["Files", l.files.map((f) => `<span class="mono">${esc(f.name)}</span> <span class="muted">${f.bytes < 1048576 ? `${Math.max(1, Math.round(f.bytes / 1024))} KB` : `${fmt(f.bytes / 1048576, 1)} MB`}</span>`).join("<br>")]])}</div>
            </div>
            <details class="more"><summary>Config file (${esc(c.export.dir.split("/").pop().split("-")[0])}_config.json)</summary><pre class="cmd">${esc(JSON.stringify(l.config, null, 2))}</pre></details>
          </div>
        </div></div>`;
    },
  };

  // ------------------------------------------------------------------ Sizing page (measured memory and speed per token window)
  const Sizing = {
    loaded: false,
    async show() {
      if (this.loaded) return;
      let d;
      try { d = await api("/api/sizing"); } catch (e) { $("#sizing-body").textContent = e.message; return; }
      this.loaded = true;
      $("#sizing-body").outerHTML = `<div id="sizing-body" style="display:flex;flex-direction:column;gap:16px">${this.render(d)}</div>`;
    },
    win: (w) => (w ? int(w) : "7,999 <span class='muted small'>(full 8K)</span>"),
    tpc: (t) => (t === 1 ? "1 sequence" : int(t)),
    gb: (m) => (m == null ? "–" : `${(m / 1024).toFixed(1)} GB`),
    key: (r) => `${r.window}:${r.max_batch_tokens}`,
    memBar(m, ramGb, status) {
      if (status && status.startsWith("killed")) return `<span class="pill-bad">out of memory</span>`;
      if (m == null) return `<span class="muted">${esc(status || "–")}</span>`;
      const f = Math.min(1, m / 1024 / ramGb), cls = f > 0.75 ? "bad" : f > 0.5 ? "warn" : "mid";
      return `<div class="memcell"><b>${this.gb(m)}</b><div class="meter" title="${pct(f, 0)} of ${ramGb} GB"><div class="fill ${cls}" style="width:${(f * 100).toFixed(1)}%"></div></div></div>`;
    },
    autoTag(c, r) {
      const a = c.auto, same = (x) => r.window === x.max_len && r.max_batch_tokens === x.max_batch_tokens;
      return same(a.full) ? `<span class="pill-auto">auto ≥ ${a.full_window_min_gb} GB</span>`
        : same(a.small) ? `<span class="pill-auto">auto &lt; ${a.full_window_min_gb} GB</span>` : "";
    },
    changes(r) {
      if (r.window === 0 && r.max_batch_tokens === 1) return `<span class="muted">reference</span>`;
      if (!r.verdict_changes) return "–";
      const n = Object.values(r.verdict_changes).reduce((s, x) => s + x, 0);
      const tip = Object.entries(r.verdict_changes).map(([m, x]) => `${((INFO && INFO.metrics[m]) || {}).label || m}: ${x}`).join("\n");
      return `<span title="${esc(tip)}" class="${n ? "" : "score-hi"}">${n} of ${int(r.verdicts_compared)}</span>`;
    },
    // Largest window (then fastest) whose measured peak fits in ~70% of the RAM, from every machine's measurements.
    recommend(sweeps) {
      const best = {};
      for (const s of sweeps) for (const r of s.results) {
        const k = this.key(r), b = best[k] || (best[k] = { window: r.window, max_batch_tokens: r.max_batch_tokens, peak: null, speed: null, changes: r.verdict_changes, compared: r.verdicts_compared, oom: [] });
        if (r.status === "ok") { b.peak = Math.max(b.peak || 0, r.peak_rss_mb); b.speed = Math.max(b.speed || 0, r.rows_per_sec); }
        else if (r.status.startsWith("killed")) b.oom.push(s.env.ram_gb);
        if (r.verdict_changes) { b.changes = r.verdict_changes; b.compared = r.verdicts_compared; }
      }
      const cands = Object.values(best).filter((b) => b.peak && b.max_batch_tokens > 1);
      return [4, 8, 16, 32].map((ram) => {
        const fit = cands.filter((b) => b.peak / 1024 <= ram * 0.7 && !b.oom.some((g) => g >= ram));
        fit.sort((x, y) => (y.window || 7999) - (x.window || 7999) || y.speed - x.speed);
        return { ram, pick: fit[0] };
      });
    },
    render(d) {
      const c = d.current, sweeps = d.sweeps || [], runs = d.runs || [];
      const evals = sweeps.reduce((s, w) => s + w.dataset.rows * w.results.filter((r) => r.status === "ok").length, 0) + runs.reduce((s, r) => s + (r.records_done ?? r.records ?? 0), 0);
      const settings = sweeps.reduce((s, w) => s + w.results.length, 0) + runs.length;
      const head = `<div class="panel">
        <div class="panel-head"><h2>Sizing: memory and speed by sequence length</h2><span class="muted small">${int(evals)} records evaluated across ${settings} measured runs</span></div>
        <p class="lead">How much memory the four evaluators need depends on the <b>sequence length</b>: tokens of query + context + answer, capped by the
          token window (<code>MAX_LEN</code>). Longer contexts are split into overlapping windows. Measured with <code>python -m app.sizing</code>: each setting runs in a
          fresh process on the same rows, and "peak" is that process's maximum memory.</p>
        <div class="stats">
          <div class="stat accent"><div class="k">This server: window</div><div class="v">${c.max_len ? int(c.max_len) : "7,999"}<small>tokens</small></div><div class="d">${c.max_len ? "long contexts split into windows" : "the models' full 8K window"}</div></div>
          <div class="stat"><div class="k">Tokens per model call</div><div class="v">${int(c.max_batch_tokens)}</div><div class="d">MAX_BATCH_TOKENS</div></div>
          <div class="stat"><div class="k">Memory available</div><div class="v">${fmt(c.ram_gb, 1)}<small>GB</small></div><div class="d">${esc(c.ram_source)} · ${fmt(c.cpus, 0)} CPUs</div></div>
          <div class="stat"><div class="k">Why</div><div class="d" style="font-size:12.5px;color:var(--text);margin-top:4px">${esc(c.reason)}</div></div>
        </div>
        <p class="note" style="margin-top:0">Auto rule: at least ${c.auto.full_window_min_gb} GB → window ${c.auto.full.max_len ? int(c.auto.full.max_len) : "7,999 (8K)"}, ${int(c.auto.full.max_batch_tokens)} tokens per call;
          less → window ${int(c.auto.small.max_len)}, ${int(c.auto.small.max_batch_tokens)} tokens per call. Set <code>MAX_LEN</code> / <code>MAX_BATCH_TOKENS</code> to override.</p>
      </div>`;
      if (!sweeps.length) return head + `<div class="panel empty">No measurements yet. Run <code>python -m app.sizing</code>.</div>`;

      const tables = sweeps.map((s) => {
        const ds = s.dataset, rs = [...s.results].sort((a, b) => (b.window || 7999) - (a.window || 7999) || b.max_batch_tokens - a.max_batch_tokens);
        return `<div class="sweep-head"><h3>${esc(s.label)}</h3><span class="muted small">${esc(s.env.machine)} · ONNX Runtime ${esc(s.env.onnxruntime)} · ${esc(s.env.date)}</span></div>
          <p class="muted small" style="margin:0 0 8px"><b>${int(ds.rows)} records</b> of ${esc(ds.name)} (seed ${ds.seed}) · avg ${int(ds.avg_tokens)} tokens, longest ${int(ds.max_tokens)}
            (${int(ds.avg_context_chars)} / ${int(ds.max_context_chars)} context characters) · ${ds.rows_over_2048_tokens} of ${ds.rows} rows over 2,048 tokens · ${s.batch} rows per engine call</p>
          <div class="table-wrap"><table class="grid"><thead><tr><th>Window (seq length)</th><th>Tokens per call</th><th>Peak memory <span class="muted small">(bar = share of ${s.env.ram_gb} GB)</span></th>
            <th class="n">Models loaded</th><th class="n">Speed</th><th class="n">Time per row</th><th class="n">Total</th><th class="n">Verdicts changed</th></tr></thead><tbody>
          ${rs.map((r) => { const cur = r.window === c.max_len && r.max_batch_tokens === c.max_batch_tokens;
            return `<tr class="${cur ? "current" : ""}" title="${cur ? "This server's current setting" : ""}"><td>${this.win(r.window)}${this.autoTag(c, r)}</td><td>${this.tpc(r.max_batch_tokens)}</td>
              <td>${this.memBar(r.peak_rss_mb, s.env.ram_gb, r.status)}</td><td class="n muted">${this.gb(r.loaded_rss_mb)}</td>
              <td class="n">${r.rows_per_sec != null ? `${fmt(r.rows_per_sec, 2)} <span class="muted small">rows/s</span>` : "–"}</td>
              <td class="n">${r.s_per_row != null ? dur(r.s_per_row) : "–"}</td><td class="n">${r.seconds != null ? dur(r.seconds) : r.after_seconds != null ? `<span class="muted">after ${dur(r.after_seconds)}</span>` : "–"}</td>
              <td class="n">${this.changes(r)}</td></tr>`; }).join("")}
          </tbody></table></div>`;
      }).join("");
      const measured = `<div class="panel"><div class="panel-head"><h2>Peak memory by sequence length</h2><span class="muted small">longest HaluBench contexts (covidQA)</span></div>
        ${tables}
        <p class="note">"Verdicts changed" = pass/fail decisions (4 metrics × rows) that differ from the reference: the full 8K window with one sequence per model call.
          Batching several sequences per call shifts int8 scores slightly, and smaller windows let the model see less context at once. Hover for the per-metric split.
          Memory stays allocated after a run (ONNX Runtime keeps its buffers), so size the machine for the peak. Short inputs need far less: see the 8 short sample rows under End-to-end runs.</p></div>`;

      const rec = this.recommend(sweeps);
      const recPanel = `<div class="panel"><div class="panel-head"><h2>Which settings for which VM</h2><span class="muted small">largest window whose measured peak fits in ~70% of RAM</span></div>
        <div class="table-wrap"><table class="grid"><thead><tr><th>VM memory</th><th>MAX_LEN (window)</th><th>MAX_BATCH_TOKENS</th><th>Measured peak</th><th class="n">Speed on long rows</th><th class="n">Verdicts changed</th><th></th></tr></thead><tbody>
        ${rec.map(({ ram, pick: p }) => p ? `<tr class="${Math.abs(ram - c.ram_gb) < 2 ? "current" : ""}"><td><b>${ram} GB</b></td><td><code>${p.window}</code> <span class="muted small">${p.window ? "" : "(full 8K)"}</span></td><td><code>${p.max_batch_tokens}</code></td>
            <td>${this.gb(p.peak)}</td><td class="n">${fmt(p.speed, 2)} <span class="muted small">rows/s</span></td>
            <td class="n">${p.changes ? `${Object.values(p.changes).reduce((s, x) => s + x, 0)} of ${int(p.compared)}` : "–"}</td><td>${this.autoTag(c, p)}</td></tr>`
          : `<tr><td><b>${ram} GB</b></td><td colspan="6" class="muted">no measured setting fits</td></tr>`).join("")}
        </tbody></table></div>
        <p class="note">Speeds are from the measurements above (10 CPUs; covidQA rows average ~4K tokens). Fewer cores scale speed down roughly in proportion; memory does not depend on cores.
          The default <code>auto</code> setting picks the 8K window at ${c.auto.full_window_min_gb} GB or more and the small-memory setting below that.</p></div>`;

      const runsPanel = runs.length ? `<div class="panel"><div class="panel-head"><h2>End-to-end runs</h2><span class="muted small">through the server, as in the Batch tab</span></div>
        <div class="table-wrap"><table class="grid"><thead><tr><th>Where</th><th>Data</th><th class="n">Records</th><th class="n">Avg context</th><th>Window / tokens per call</th>
          <th class="n">Batch</th><th class="n">Total time</th><th class="n">Speed</th><th>Peak memory</th><th>Result</th></tr></thead><tbody>
        ${runs.map((r) => `<tr><td>${esc(r.where)}</td><td>${esc(r.dataset)}</td><td class="n"><b>${int(r.records)}</b></td><td class="n">${r.avg_context_chars ? kch(r.avg_context_chars) : "–"}</td>
          <td>${r.window ? int(r.window) : "7,999"} / ${int(r.max_batch_tokens)}</td><td class="n">${r.batch ?? "–"}</td><td class="n">${r.seconds != null ? dur(r.seconds) : "–"}</td>
          <td class="n">${r.rows_per_sec != null ? `${fmt(r.rows_per_sec, 2)} <span class="muted small">rows/s</span>` : "–"}</td>
          <td>${this.memBar(r.peak_rss_mb, r.ram_gb, r.outcome && r.outcome.startsWith("killed") ? r.outcome : null)}</td>
          <td>${r.outcome && r.outcome !== "ok" ? `<span class="pill-bad">${esc(r.outcome)}</span>` : `<span class="score-hi">ok</span>`}${r.note ? ` <span class="muted small">${esc(r.note)}</span>` : ""}</td></tr>`).join("")}
        </tbody></table></div></div>` : "";

      const how = `<div class="panel"><div class="panel-head"><h2>Measure your own machine</h2></div>
        <pre class="cmd">python -m app.sizing                                   # 16 covidQA rows x 7 settings, ~5-10 min
python -m app.sizing --rows 32 --configs 2048:4096 0:16384 --label "my VM"
docker compose stop && docker compose run --rm rag-eval python -m app.sizing --out /tmp/sizing.json && docker compose start</pre>
        <p class="note">Results are merged into <code>app/sizing.json</code> (or <code>--out</code>), which this page shows. A setting is <code>WINDOW:TOKENS</code>; window 0 = 8K, tokens 1 = one sequence per call (the reference).
          In Docker, stop the server while measuring: settings that don't fit are killed for memory, and they could take the server down with them.</p></div>`;
      return head + recPanel + measured + runsPanel + how;
    },
  };

  // ------------------------------------------------------------------ boot
  async function boot() {
    const status = $("#status");
    try {
      INFO = await api("/api/info");
    } catch (e) {
      status.className = "status err";
      status.lastElementChild.textContent = "Server not ready, retrying…";
      return setTimeout(boot, 2000);
    }
    status.className = "status ok";
    status.lastElementChild.textContent =
      `4 models ready · ${INFO.precision} · ${INFO.cpu_count} CPUs · threads ${INFO.threads} · ORT ${INFO.onnxruntime}` +
      (typeof INFO.max_len === "number" ? ` · window ${int(INFO.max_len)} tokens` : "");
    status.title = M.map((m) => `${INFO.metrics[m].label}: threshold ${fmt(INFO.metrics[m].threshold)}, window ${INFO.metrics[m].max_len} tokens, base ${INFO.metrics[m].base}`).join("\n") +
      `\nMAX_LEN ${INFO.max_len} · MAX_BATCH_TOKENS ${INFO.max_batch_tokens} (${INFO.limits_reason || ""})`;
    Evaluate.init();
    Batch.init();
    Sys.init();
    Results.init();
    Detail.init();
    showTab(location.hash.slice(1));
  }
  showTab(location.hash.slice(1));
  boot();
})();
