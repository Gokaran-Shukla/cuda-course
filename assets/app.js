/* C Mastery – front-end application.
 * Every feature is wrapped so that one failure never breaks the rest of the page. */
(function () {
  "use strict";
  const ROOT = document.body.dataset.root || "";
  const PAGE = document.body.dataset.page || "";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const safe = (name, fn) => { try { fn(); } catch (e) { console.error("[CM] " + name + " failed:", e); } };
  const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  window.CMEscape = escapeHtml;

  /* ------------------------------------------------------------ storage */
  const KEY = "cu-progress-v1";
  let memStore = null;
  const Store = {
    load() { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { return memStore || {}; } },
    save(d) { try { localStorage.setItem(KEY, JSON.stringify(d)); } catch (e) { memStore = d; } },
    update(fn) { const d = data(); fn(d); this.save(d); return d; },
  };
  function data() {
    const d = Store.load();
    d.quiz = d.quiz || {}; d.done = d.done || {}; d.review = d.review || []; d.code = d.code || {}; d.ex = d.ex || {};
    return d;
  }

  let toastTimer;
  function toast(msg) {
    const t = $("#toast"); if (!t) return;
    t.textContent = msg; t.hidden = false; t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.classList.remove("show"); setTimeout(() => (t.hidden = true), 300); }, 2200);
  }
  window.CMToast = toast;

  /* ------------------------------------------------------------ chrome */
  safe("theme", () => {
    $("#theme-btn").addEventListener("click", () => {
      const cur = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = cur;
      try { localStorage.setItem("cu-theme", cur); } catch (e) {}
      document.dispatchEvent(new Event("cu-theme"));
    });
  });
  safe("menu", () => {
    const sb = $("#sidebar");
    $("#menu-btn").addEventListener("click", () => sb.classList.toggle("open"));
    document.addEventListener("click", (e) => {
      if (sb.classList.contains("open") && !sb.contains(e.target) && e.target.id !== "menu-btn") sb.classList.remove("open");
    });
  });
  safe("readbar", () => {
    const bar = $("#readbar");
    const upd = () => { const h = document.documentElement.scrollHeight - innerHeight; bar.style.width = (h > 0 ? (scrollY / h) * 100 : 0) + "%"; };
    addEventListener("scroll", upd, { passive: true }); upd();
  });

  /* ------------------------------------------------------------ CUDA compiler service
   * Programs are compiled with nvcc and executed on an NVIDIA GPU by Compiler Explorer (godbolt.org). */
  const BASE_FLAGS = ["-std=c++17", "-O2", "-lineinfo", "--extended-lambda", "-arch=sm_75"];
  const NVCC_IDS = ["nvcc129u1", "nvcc128u1", "nvcc126u2", "nvcc131u1"];   // tried in order
  const lines = (arr) => (arr || []).map((x) => x.text).join("\n");
  const stripAnsi = (t) => (t || "").replace(/\x1b\[[0-9;]*m/g, "");

  async function fetchJSON(url, body, timeoutMs) {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const r = await fetch(url, { method: "POST", signal: ctl.signal,
        headers: { "Content-Type": "application/json", Accept: "application/json" }, body: JSON.stringify(body) });
      if (!r.ok) throw new Error("HTTP " + r.status);
      return await r.json();
    } finally { clearTimeout(t); }
  }
  async function godbolt(id, src, flags, stdin, timeoutMs, wantAsm) {
    const j = await fetchJSON(`https://godbolt.org/api/compiler/${id}/compile`, {
      source: src, lang: "cuda", allowStoreCodeDebug: false,
      options: { userArguments: flags.join(" "), executeParameters: { args: [], stdin: stdin || "" },
        compilerOptions: { executorRequest: !wantAsm, skipAsm: !wantAsm, overrides: [] },
        filters: wantAsm ? { execute: false, binary: false, labels: true, directives: true, commentOnly: true, demangle: true }
                         : { execute: true, binary: false }, tools: [], libraries: [] },
    }, timeoutMs);
    return j;
  }
  // A program may request libraries or macros with a comment such as  // nvcc-flags: -lcublas -lcurand
  const SAFE_FLAG = /^(-l(cuda|nvrtc|nvrtc_static|nvrtc-builtins_static|nvptxcompiler_static|cublas|cublasLt|curand|cufft|cusparse|cusolver|nvToolsExt|cublas_static|cublasLt_static|curand_static|cufft_static|cusparse_static|culibos)|-D[A-Za-z_]\w*(=[\w.]+)?|--use_fast_math|-O[0-3]|-G|-lineinfo|-rdc=true|-lcudadevrt|-maxrregcount=\d+|-Xptxas=-v)$/;
  function srcFlags(src) {
    const m = /^\s*\/\/\s*nvcc-flags:\s*(.+)$/m.exec(src || "");
    return m ? m[1].trim().split(/\s+/).filter((f) => SAFE_FLAG.test(f)) : [];
  }
  const CRun = {
    id: 0,
    async run(src, { stdin = "", extra = [], timeoutMs = 60000 } = {}) {
      const flags = BASE_FLAGS.concat(extra, srcFlags(src));
      let lastErr;
      for (let k = 0; k < NVCC_IDS.length; k++) {
        const id = NVCC_IDS[(this.id + k) % NVCC_IDS.length];
        try {
          const j = await godbolt(id, src, flags, stdin, timeoutMs, false);
          this.id = (this.id + k) % NVCC_IDS.length;
          const b = j.buildResult || {};
          const diag = stripAnsi([lines(b.stdout), lines(b.stderr)].filter(Boolean).join("\n"));
          const backend = "nvcc on an NVIDIA GPU (Compiler Explorer, " + id.replace(/^nvcc(\d\d)(\d)(u\d)?$/, "CUDA $1.$2") + ")";
          if (!j.didExecute) {
            const why = stripAnsi(lines(j.stderr) || lines(j.stdout));
            if (b.code === 0 && !diag) {
              return { compiled: true, diag: "", out: "", err: why || "The program was compiled but could not be executed (the GPU runners may be busy; try again).", code: -1, backend };
            }
            return { compiled: false, diag: diag || why || "Compilation failed.", backend };
          }
          return { compiled: true, diag, out: stripAnsi(lines(j.stdout)), err: stripAnsi(lines(j.stderr)), code: j.code,
                   timedOut: !!j.timedOut, backend };
        } catch (e) { lastErr = e; }
      }
      throw lastErr || new Error("Compiler Explorer is not reachable");
    },
    async ptx(src) {
      const id = NVCC_IDS[this.id];
      const j = await godbolt(id, src, BASE_FLAGS.concat(["--ptx"]), "", 60000, true);
      const devs = j.devices || {};
      const key = Object.keys(devs).find((k) => /ptx/i.test(k)) || Object.keys(devs)[0];
      const asm = key ? lines(devs[key].asm) : lines(j.asm);
      if (!asm.trim()) return stripAnsi(lines((j.buildResult || j).stderr) || lines(j.stderr) || "(no PTX produced)");
      return asm;
    },
  };
  window.CMRun = CRun;

  /* ------------------------------------------------------------ output rendering */
  function renderResult(outEl, r, ms) {
    let h = "";
    const diag = (r.diag || "").trim();
    if (!r.compiled) {
      outEl.className = "output err";
      h += `<div class="o-sec o-cerr"><div class="o-title">✗ Compilation failed</div><pre>${escapeHtml(diag)}</pre></div>`;
    } else {
      const crashed = r.code !== 0 || /ERROR: AddressSanitizer|runtime error:|LeakSanitizer/.test(r.err || "");
      outEl.className = "output " + (crashed ? "warnout" : "ok");
      if (diag) h += `<div class="o-sec o-warn"><div class="o-title">⚠ Compiler warnings</div><pre>${escapeHtml(diag)}</pre></div>`;
      h += `<div class="o-sec"><pre class="o-out">${r.out ? escapeHtml(r.out) : '<span class="muted">(no output)</span>'}</pre></div>`;
      if ((r.err || "").trim()) h += `<div class="o-sec o-stderr"><div class="o-title">stderr</div><pre>${escapeHtml(r.err)}</pre></div>`;
      let code = r.code;
      let note = "";
      if (r.timedOut) note = " (time limit exceeded: infinite loop?)";
      else if (code === 139 || code === -11) note = " (segmentation fault)";
      else if (code === 134 || code === -6) note = " (aborted)";
      else if (code === 136 || code === -8) note = " (floating-point exception)";
      h += `<div class="o-foot"><span class="exit ${code === 0 ? "good" : "bad"}">exit code ${code}${note}</span>` +
           `<span class="timing">${escapeHtml(r.backend || "")} · ${ms} ms</span></div>`;
    }
    outEl.innerHTML = h;
  }

  /* ------------------------------------------------------------ code blocks */
  function setupCode(block, idx) {
    const raw = $("textarea.raw", block);
    if (!raw) return;
    const original = raw.value;
    const actions = $(".code-actions", block);
    const pre = $("pre", block);
    const mode = block.dataset.mode || "";
    const btn = (label, cls, title) => {
      const b = document.createElement("button");
      b.className = "cbtn " + (cls || ""); b.textContent = label; if (title) b.title = title;
      actions.appendChild(b); return b;
    };
    let editor = null;
    const copyBtn = btn("Copy", "", "Copy code");
    copyBtn.addEventListener("click", async () => {
      const text = editor ? editor.value : original;
      try { await navigator.clipboard.writeText(text); toast("Copied ✓"); }
      catch (e) { const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove(); toast("Copied ✓"); }
    });
    if (!block.classList.contains("runnable")) return;

    const storeKey = PAGE === "playground" ? "playground" : location.pathname.split("/").pop() + "#" + idx;
    const editBtn = btn("✎ Edit", "", "Edit this code");
    const resetBtn = btn("↺ Reset", "", "Restore the original code"); resetBtn.hidden = true;
    const ptxBtn = btn("PTX", "", "Show the PTX assembly nvcc generates for the GPU code");
    const runBtn = btn("▶ Run", "run", "Compile with nvcc and run on a GPU (Ctrl+Enter)");

    const stdinDefault = $("textarea.stdin-default", block);
    const stdinWrap = document.createElement("details");
    stdinWrap.className = "stdin-wrap";
    stdinWrap.innerHTML = `<summary>Program input (stdin)</summary><textarea class="stdin" spellcheck="false" placeholder="Text typed here is sent to the program's standard input"></textarea>`;
    const stdinEl = $("textarea", stdinWrap);
    if (stdinDefault) { stdinEl.value = stdinDefault.value; stdinWrap.open = true; }
    block.appendChild(stdinWrap);
    const outEl = document.createElement("div"); outEl.className = "output"; outEl.hidden = true;
    block.appendChild(outEl);

    function openEditor(text) {
      if (editor) return;
      editor = document.createElement("textarea");
      editor.className = "editor"; editor.spellcheck = false; editor.value = text;
      editor.setAttribute("aria-label", "Code editor");
      const fit = () => { editor.style.height = "auto"; editor.style.height = Math.max(90, editor.scrollHeight + 4) + "px"; };
      editor.addEventListener("input", () => { fit(); Store.update((d) => { d.code[storeKey] = editor.value; }); });
      editor.addEventListener("keydown", (e) => {
        if (e.key === "Tab") {
          e.preventDefault();
          const s = editor.selectionStart, en = editor.selectionEnd;
          editor.value = editor.value.slice(0, s) + "    " + editor.value.slice(en);
          editor.selectionStart = editor.selectionEnd = s + 4; fit();
        } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); execute(); }
      });
      pre.hidden = true; block.insertBefore(editor, pre.nextSibling);
      fit(); editBtn.textContent = "✓ Editing"; editBtn.disabled = true; resetBtn.hidden = false;
    }
    const saved = data().code[storeKey];
    if (PAGE === "playground") openEditor(saved != null ? saved : original);
    else if (saved != null && saved !== original) openEditor(saved);
    editBtn.addEventListener("click", () => { openEditor(original); editor.focus(); });
    resetBtn.addEventListener("click", () => {
      if (editor) { editor.value = original; editor.dispatchEvent(new Event("input")); }
      Store.update((d) => { delete d.code[storeKey]; });
      toast("Code reset");
    });
    block.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); execute(); } });
    let busy = false;
    async function execute() {
      if (busy) return;
      busy = true; runBtn.disabled = true;
      outEl.hidden = false; outEl.className = "output running";
      outEl.textContent = "Compiling with nvcc and running on a GPU… (the first run can take 10–20 s)";
      const t0 = performance.now();
      try {
        const r = await CRun.run(editor ? editor.value : original, { stdin: stdinEl.value });
        renderResult(outEl, r, Math.round(performance.now() - t0));
      } catch (e) {
        outEl.className = "output err";
        outEl.innerHTML = "Could not reach Compiler Explorer (" + escapeHtml(e.message || String(e)) +
          "). Check your connection, or copy the code and run it on a machine with an NVIDIA GPU: <code>nvcc -std=c++17 -O2 prog.cu -o prog && ./prog</code>";
      } finally { busy = false; runBtn.disabled = false; }
    }
    runBtn.addEventListener("click", execute);
    ptxBtn.addEventListener("click", async () => {
      if (busy) return;
      busy = true; ptxBtn.disabled = true;
      outEl.hidden = false; outEl.className = "output running"; outEl.textContent = "Generating PTX with nvcc…";
      try {
        const asm = await CRun.ptx(editor ? editor.value : original);
        outEl.className = "output ok";
        outEl.innerHTML = `<div class="o-sec"><div class="o-title">PTX (the GPU's virtual assembly) generated by nvcc</div><pre class="o-out ptx">${escapeHtml(asm)}</pre></div>`;
      } catch (e) {
        outEl.className = "output err"; outEl.textContent = "Could not reach Compiler Explorer (" + (e.message || e) + ").";
      } finally { busy = false; ptxBtn.disabled = false; }
    });
  }
  safe("code", () => $$(".code").forEach((b, i) => safe("code#" + i, () => setupCode(b, i))));

  /* ------------------------------------------------------------ auto-graded exercises */
  let HARNESS = null;
  async function harness() {
    if (HARNESS) return HARNESS;
    const r = await fetch(ROOT + "assets/harness.cuh");
    HARNESS = await r.text();
    return HARNESS;
  }
  function parseChecks(out) {
    const res = [];
    let end = null;
    const clean = [];
    out.split("\n").forEach((ln) => {
      let m;
      if ((m = ln.match(/^@@CM:PASS@@(.*)$/))) res.push({ ok: true, expr: m[1] });
      else if ((m = ln.match(/^@@CM:FAIL@@(.*?)@@(.*)$/))) res.push({ ok: false, expr: m[1], msg: m[2] });
      else if ((m = ln.match(/^@@CM:END@@(\d+)\/(\d+)$/))) end = { pass: +m[1], total: +m[2] };
      else clean.push(ln);
    });
    return { res, end, out: clean.join("\n").replace(/\n{3,}/g, "\n\n").trim() };
  }
  function setupExercise(el) {
    const eid = el.dataset.eid;
    const starter = $("textarea.ex-starter", el).value;
    const tests = $("textarea.ex-tests", el).value;
    const wrap = $(".ex-editor-wrap", el), status = $(".ex-status", el), results = $(".ex-results", el);
    const runBtn = $(".ex-run", el), resetBtn = $(".ex-reset", el);
    const key = "ex:" + eid;
    const ed = document.createElement("textarea");
    ed.className = "editor"; ed.spellcheck = false; ed.setAttribute("aria-label", "Exercise code editor");
    const saved = data().code[key];
    ed.value = saved != null ? saved : starter;
    const fit = () => { ed.style.height = "auto"; ed.style.height = Math.max(120, ed.scrollHeight + 4) + "px"; };
    ed.addEventListener("input", () => { fit(); Store.update((d) => { d.code[key] = ed.value; }); });
    ed.addEventListener("keydown", (e) => {
      if (e.key === "Tab") {
        e.preventDefault();
        const st = ed.selectionStart, en = ed.selectionEnd;
        ed.value = ed.value.slice(0, st) + "    " + ed.value.slice(en);
        ed.selectionStart = ed.selectionEnd = st + 4; fit();
      } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); grade(); }
    });
    wrap.appendChild(ed); setTimeout(fit, 0);
    const markSolved = () => { status.textContent = "✓ Solved"; status.className = "ex-status solved"; el.classList.add("solved"); };
    if (data().ex[eid]) markSolved();
    resetBtn.addEventListener("click", () => {
      if (ed.value !== starter && !confirm("Replace your code with the starter code?")) return;
      ed.value = starter; ed.dispatchEvent(new Event("input"));
    });
    let busy = false;
    async function grade() {
      if (busy) return;
      busy = true; runBtn.disabled = true;
      results.hidden = false; results.className = "ex-results running";
      results.textContent = "Compiling your code with the tests (nvcc) and running on a GPU…";
      try {
        const h = await harness();
        const src = `${h}\n#line 1 "your_code.cu"\n${ed.value}\n#line 1 "tests.cu"\n${tests}\n`;
        const r = await CRun.run(src);
        let html = "";
        if (!r.compiled) {
          html = `<div class="ex-sum bad">Your code does not compile yet.</div><pre class="tb">${escapeHtml(r.diag)}</pre>`;
        } else {
          const p = parseChecks(r.out || "");
          const passed = p.res.filter((x) => x.ok).length;
          const sanit = false;
          const all = p.end && p.end.pass === p.end.total && p.end.total > 0 && r.code === 0 && !sanit;
          if (all) html += `<div class="ex-sum good">🎉 All ${p.end.total} checks passed!</div>`;
          else if (!p.end) html += `<div class="ex-sum bad">The program stopped before finishing the tests (${passed} passed so far) — exit code ${r.code}${r.timedOut ? ", time limit exceeded" : ""}.</div>`;
          else html += `<div class="ex-sum bad">${p.end.pass} / ${p.end.total} checks passed${sanit ? " — and a sanitizer reported a memory or UB error" : ""}</div>`;
          html += '<ul class="ex-list">' + p.res.map((x) => `<li class="${x.ok ? "pass" : "fail"}"><span class="ex-mark">${x.ok ? "✓" : "✗"}</span><code>${escapeHtml(x.expr.slice(0, 160))}</code>${x.ok ? "" : `<div class="ex-msg">${escapeHtml(x.msg || "")}</div>`}</li>`).join("") + "</ul>";
          if ((r.diag || "").trim()) html += `<div class="ex-out"><div class="col-title">⚠ Compiler warnings (fix these too)</div><pre>${escapeHtml(r.diag)}</pre></div>`;
          if (p.out) html += `<div class="ex-out"><div class="col-title">Your program's own output</div><pre>${escapeHtml(p.out)}</pre></div>`;
          if ((r.err || "").trim()) html += `<div class="ex-out"><div class="col-title">stderr</div><pre class="tb">${escapeHtml(r.err)}</pre></div>`;
          if (all) { Store.update((d) => { d.ex[eid] = Date.now(); }); markSolved(); refreshScores(); toast("🎉 Exercise solved!"); }
        }
        results.className = "ex-results"; results.innerHTML = html;
      } catch (e) {
        results.className = "ex-results err";
        results.textContent = "Could not reach Compiler Explorer (" + (e.message || e) + "). Copy your code and the tests (shown below) and compile them with nvcc on a GPU machine.";
      } finally { busy = false; runBtn.disabled = false; }
    }
    runBtn.addEventListener("click", grade);
  }
  safe("exercises", () => $$(".exercise").forEach((el) => safe("ex", () => setupExercise(el))));

  /* ------------------------------------------------------------ quizzes */
  function gradeQuiz(el) {
    const opts = $$(".opt", el);
    const chosen = opts.map((o) => $("input", o).checked);
    if (!chosen.some(Boolean)) { toast("Pick an answer first"); return null; }
    const ok = opts.every((o, i) => (o.dataset.correct === "1") === chosen[i]);
    opts.forEach((o, i) => {
      const c = o.dataset.correct === "1";
      o.classList.toggle("correct", c); o.classList.toggle("wrong", chosen[i] && !c);
      o.classList.toggle("missed", !chosen[i] && c && el.dataset.type === "multi");
      $("input", o).disabled = true;
    });
    return ok;
  }
  function showVerdict(el, ok) {
    const v = $(".verdict", el);
    v.textContent = ok ? "✓ Correct!" : el.dataset.type === "multi" ? "✗ Not quite: the correct set is highlighted." : "✗ Not quite.";
    v.className = "verdict " + (ok ? "good" : "bad");
    $(".explain", el).hidden = false; $(".check", el).hidden = true;
    const retry = $(".retry", el); if (retry) retry.hidden = false;
    el.classList.add("answered");
  }
  function resetQuiz(el) {
    $$(".opt", el).forEach((o) => { o.classList.remove("correct", "wrong", "missed"); const i = $("input", o); i.disabled = false; i.checked = false; });
    $(".verdict", el).textContent = ""; $(".explain", el).hidden = true; $(".check", el).hidden = false;
    const retry = $(".retry", el); if (retry) retry.hidden = true;
    el.classList.remove("answered");
  }
  window.CMQuiz = { gradeQuiz, showVerdict, resetQuiz };
  const recordQuiz = (qid, ok) => Store.update((d) => {
    const prev = d.quiz[qid] || { tries: 0 };
    d.quiz[qid] = { ok: prev.ok || ok, first: prev.tries === 0 ? ok : prev.first, tries: prev.tries + 1, t: Date.now() };
    if (!ok && !d.review.includes(qid)) d.review.push(qid);
    if (ok) d.review = d.review.filter((x) => x !== qid);
  });
  safe("quiz", () => {
    $$(".quiz").forEach((el) => {
      const qid = el.dataset.qid;
      $(".check", el).addEventListener("click", () => {
        const ok = gradeQuiz(el); if (ok === null) return;
        showVerdict(el, ok); recordQuiz(qid, ok); refreshScores();
      });
      $(".retry", el).addEventListener("click", () => resetQuiz(el));
      const st = data().quiz[qid]; if (st && st.ok) el.classList.add("was-correct");
    });
  });

  /* ------------------------------------------------------------ progress widgets */
  function modStats(m, d) {
    const exs = m.exercises || [];
    const qok = m.quizzes.filter((q) => d.quiz[q] && d.quiz[q].ok).length;
    const exok = exs.filter((e) => d.ex[e]).length;
    const total = m.quizzes.length + exs.length, ok = qok + exok;
    return { total, ok, qok, exok, qtotal: m.quizzes.length, extotal: exs.length,
             pct: total ? Math.round((ok / total) * 100) : 0, done: !!d.done[m.id] };
  }
  function ring(pct, done) {
    const r = 14, c = 2 * Math.PI * r;
    return `<svg viewBox="0 0 36 36" class="ringsvg${done ? " done" : ""}"><circle cx="18" cy="18" r="${r}" class="bg"/>` +
      `<circle cx="18" cy="18" r="${r}" class="fg" stroke-dasharray="${(c * pct) / 100} ${c}"/><text x="18" y="21.5">${done ? "✓" : pct}</text></svg>`;
  }
  function refreshScores() {
    const M = window.CM_MANIFEST || []; const d = data();
    M.forEach((m) => {
      const s = modStats(m, d);
      $$(`.mprog[data-mod="${m.id}"]`).forEach((e) => { e.textContent = s.done ? "✓" : s.ok ? s.pct + "%" : ""; e.classList.toggle("done", s.done); });
      $$(`.ring[data-mod="${m.id}"]`).forEach((e) => (e.innerHTML = ring(s.pct, s.done)));
      $$(`.mod-score[data-mod="${m.id}"]`).forEach((e) => {
        e.innerHTML = `<div class="meter"><div style="width:${s.pct}%"></div></div><span>${s.qok}/${s.qtotal} quizzes · ${s.exok}/${s.extotal} exercises${s.done ? " · module completed ✓" : ""}</span>`;
      });
    });
    safe("hero", () => {
      const hs = $("#hero-stats"); if (!hs) return;
      const all = M.reduce((a, m) => a + m.quizzes.length, 0);
      const allEx = M.reduce((a, m) => a + (m.exercises || []).length, 0);
      hs.innerHTML = `<div><b>${Object.values(d.quiz).filter((q) => q.ok).length}</b><span>/ ${all} quizzes solved</span></div>` +
        `<div><b>${Object.keys(d.ex).length}</b><span>/ ${allEx} exercises passed</span></div>` +
        `<div><b>${Object.keys(d.done).length}</b><span>/ ${M.length} modules done</span></div><div><b>${d.review.length}</b><span>in review deck</span></div>`;
      const cont = $("#continue-btn");
      if (d.last && cont) {
        const m = M.find((x) => x.id === d.last);
        if (m) { cont.href = "modules/" + m.id + ".html"; cont.textContent = `Continue: ${String(m.num).padStart(2, "0")}. ${m.title} →`; }
      }
    });
  }
  safe("scores", refreshScores);
  safe("lastvisit", () => { const art = $("article.module[data-module]"); if (art) Store.update((d) => (d.last = art.dataset.module)); });
  safe("markdone", () => {
    const b = $("#mark-done"); if (!b) return;
    const mod = b.dataset.mod;
    const upd = () => { const done = !!data().done[mod]; b.textContent = done ? "Completed ✓ (click to undo)" : "Mark module as completed ✓"; b.classList.toggle("ghost", done); };
    b.addEventListener("click", () => {
      Store.update((d) => { if (d.done[mod]) delete d.done[mod]; else d.done[mod] = Date.now(); });
      upd(); refreshScores(); if (data().done[mod]) toast("🎉 Module completed!");
    });
    upd();
  });

  /* ------------------------------------------------------------ search */
  safe("search", () => {
    const inp = $("#search"), box = $("#search-results");
    const docs = window.CM_SEARCH || [];
    let sel = -1;
    function run() {
      const q = inp.value.trim().toLowerCase();
      if (q.length < 2) { box.hidden = true; return; }
      const terms = q.split(/\s+/), res = [];
      for (const d of docs) {
        const t = d.t.toLowerCase(), x = d.x.toLowerCase();
        let score = 0, ok = true;
        for (const term of terms) {
          const inT = t.includes(term), cnt = x.split(term).length - 1;
          if (!inT && !cnt) { ok = false; break; }
          score += (inT ? 20 : 0) + Math.min(cnt, 10);
        }
        if (ok) res.push({ d, score });
      }
      res.sort((a, b) => b.score - a.score);
      sel = -1;
      if (!res.length) { box.innerHTML = '<div class="sr-empty">No results</div>'; box.hidden = false; return; }
      const rx = new RegExp("(" + terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "gi");
      box.innerHTML = res.slice(0, 12).map(({ d }) => {
        const i = d.x.toLowerCase().indexOf(terms[0]);
        const snip = escapeHtml(d.x.slice(Math.max(0, i - 50), i + 110)).replace(rx, "<mark>$1</mark>");
        return `<a class="sr" href="${ROOT}modules/${d.m}.html${d.s ? "#" + d.s : ""}"><span class="sr-mod">${escapeHtml(d.mt)}</span><b>${escapeHtml(d.t)}</b><span class="sr-snip">…${snip}…</span></a>`;
      }).join("");
      box.hidden = false;
    }
    let deb; inp.addEventListener("input", () => { clearTimeout(deb); deb = setTimeout(run, 120); });
    inp.addEventListener("keydown", (e) => {
      const items = $$(".sr", box);
      if (e.key === "ArrowDown") { sel = Math.min(sel + 1, items.length - 1); e.preventDefault(); }
      else if (e.key === "ArrowUp") { sel = Math.max(sel - 1, 0); e.preventDefault(); }
      else if (e.key === "Enter" && items[Math.max(sel, 0)]) { location.href = items[Math.max(sel, 0)].href; return; }
      else if (e.key === "Escape") { box.hidden = true; inp.blur(); return; }
      items.forEach((it, i) => it.classList.toggle("sel", i === sel));
    });
    document.addEventListener("click", (e) => { if (!box.contains(e.target) && e.target !== inp) box.hidden = true; });
    document.addEventListener("keydown", (e) => {
      const tag = (document.activeElement || {}).tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "/") { e.preventDefault(); inp.focus(); }
      if (e.key === "n" || e.key === "p") { const a = $(e.key === "n" ? ".prevnext .next" : ".prevnext .prev"); if (a && a.href) location.href = a.href; }
    });
  });

  /* ------------------------------------------------------------ playground */
  safe("playground", () => {
    if (PAGE !== "playground") return;
    const ex = {
      "Hello from the GPU": '#include <cstdio>\n\n__global__ void hello() {\n    printf("Hello from thread %d of block %d\\n", threadIdx.x, blockIdx.x);\n}\n\nint main() {\n    hello<<<2, 4>>>();          // 2 blocks x 4 threads\n    cudaDeviceSynchronize();    // wait so the output appears\n}',
      "Vector add (explicit copies)": '#include <cstdio>\n#include <vector>\n\n__global__ void add(const float *a, const float *b, float *c, int n) {\n    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i < n) c[i] = a[i] + b[i];\n}\n\nint main() {\n    const int n = 1 << 20;\n    std::vector<float> a(n, 1.0f), b(n, 2.0f), c(n);\n    float *da, *db, *dc;\n    cudaMalloc(&da, n * sizeof(float));\n    cudaMalloc(&db, n * sizeof(float));\n    cudaMalloc(&dc, n * sizeof(float));\n    cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice);\n    cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice);\n    add<<<(n + 255) / 256, 256>>>(da, db, dc, n);\n    cudaMemcpy(c.data(), dc, n * sizeof(float), cudaMemcpyDeviceToHost);\n    printf("c[0] = %.1f, c[n-1] = %.1f\\n", c[0], c[n - 1]);\n    cudaFree(da); cudaFree(db); cudaFree(dc);\n}',
      "Device properties": '#include <cstdio>\n\nint main() {\n    cudaDeviceProp p;\n    cudaGetDeviceProperties(&p, 0);\n    printf("GPU: %s (compute capability %d.%d)\\n", p.name, p.major, p.minor);\n    printf("SMs: %d, max threads/SM: %d, warp size: %d\\n", p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.warpSize);\n    printf("global memory: %.1f GiB, shared/block: %zu KiB, L2: %d MiB\\n",\n           p.totalGlobalMem / 1073741824.0, p.sharedMemPerBlock / 1024, p.l2CacheSize >> 20);\n}',
      "Shared-memory reduction": '#include <cstdio>\n\n__global__ void block_sum(const int *in, int *out, int n) {\n    __shared__ int s[256];\n    int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;\n    s[t] = i < n ? in[i] : 0;\n    __syncthreads();\n    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {\n        if (t < stride) s[t] += s[t + stride];\n        __syncthreads();\n    }\n    if (t == 0) atomicAdd(out, s[0]);\n}\n\nint main() {\n    const int n = 1000000;\n    int *in, *out;\n    cudaMallocManaged(&in, n * sizeof(int));\n    cudaMallocManaged(&out, sizeof(int));\n    for (int i = 0; i < n; i++) in[i] = 1;\n    *out = 0;\n    block_sum<<<(n + 255) / 256, 256>>>(in, out, n);\n    cudaDeviceSynchronize();\n    printf("sum = %d (expected %d)\\n", *out, n);\n}',
      "Timing a kernel": '#include <cstdio>\n\n__global__ void saxpy(int n, float a, const float *x, float *y) {\n    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i < n) y[i] = a * x[i] + y[i];\n}\n\nint main() {\n    const int n = 1 << 24;\n    float *x, *y;\n    cudaMalloc(&x, n * sizeof(float));\n    cudaMalloc(&y, n * sizeof(float));\n    cudaMemset(x, 0, n * sizeof(float));\n    cudaMemset(y, 0, n * sizeof(float));\n    cudaEvent_t start, stop;\n    cudaEventCreate(&start); cudaEventCreate(&stop);\n    saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, x, y);     // warm-up\n    cudaEventRecord(start);\n    saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, x, y);\n    cudaEventRecord(stop);\n    cudaEventSynchronize(stop);\n    float ms;\n    cudaEventElapsedTime(&ms, start, stop);\n    printf("%.3f ms, effective bandwidth %.1f GB/s\\n", ms, 3.0 * n * sizeof(float) / ms / 1e6);\n}',
      "A CUDA error (try it)": '#include <cstdio>\n\n__global__ void k(int *p) { p[threadIdx.x] = threadIdx.x; }\n\nint main() {\n    int *d;\n    cudaMalloc(&d, 32 * sizeof(int));\n    k<<<1, 2048>>>(d);                        // too many threads per block!\n    cudaError_t e = cudaGetLastError();\n    printf("launch: %s (%s)\\n", cudaGetErrorName(e), cudaGetErrorString(e));\n    return e == cudaSuccess ? 0 : 1;\n}',
    };
    const box = $("#pg-examples");
    Object.entries(ex).forEach(([name, code]) => {
      const b = document.createElement("button"); b.className = "btn ghost small"; b.textContent = name;
      b.addEventListener("click", () => {
        const ed = $("#pg .editor"); if (!ed) return;
        ed.value = code; ed.dispatchEvent(new Event("input"));
        ed.focus(); window.scrollTo({ top: 0, behavior: "smooth" });
      });
      box.appendChild(b);
    });
  });

  /* ------------------------------------------------------------ progress page */
  safe("progresspage", () => {
    if (PAGE !== "progress") return;
    const M = window.CM_MANIFEST || [];
    const render = () => {
      const d = data();
      const rows = M.map((m) => {
        const s = modStats(m, d);
        return `<tr><td>${String(m.num).padStart(2, "0")}</td><td><a href="modules/${m.id}.html">${escapeHtml(m.title)}</a></td>` +
          `<td><div class="meter"><div style="width:${s.pct}%"></div></div></td><td>${s.qok}/${s.qtotal}</td><td>${s.exok}/${s.extotal}</td><td>${s.done ? "✓" : ""}</td></tr>`;
      }).join("");
      const all = M.reduce((a, m) => a + m.quizzes.length, 0);
      const ok = Object.values(d.quiz).filter((q) => q.ok).length;
      const first = Object.values(d.quiz).filter((q) => q.first).length, tried = Object.keys(d.quiz).length;
      $("#progress-dash").innerHTML =
        `<div class="stat-row"><div><b>${ok}/${all}</b><span>quizzes solved</span></div>` +
        `<div><b>${tried ? Math.round((first / tried) * 100) : 0}%</b><span>right on first try</span></div>` +
        `<div><b>${Object.keys(d.done).length}/${M.length}</b><span>modules completed</span></div>` +
        `<div><b>${Object.keys(d.ex).length}/${M.reduce((a, m) => a + (m.exercises || []).length, 0)}</b><span>exercises passed</span></div>` +
        `<div><b>${d.review.length}</b><span>questions to review <a href="arena.html#review">→ practise</a></span></div></div>` +
        `<table class="prog-table"><thead><tr><th>#</th><th>Module</th><th>Mastery</th><th>Quizzes</th><th>Exercises</th><th>Done</th></tr></thead><tbody>${rows}</tbody></table>`;
    };
    render();
    $("#export-prog").addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(data(), null, 1)], { type: "application/json" });
      const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "c-mastery-progress.json"; a.click();
    });
    $("#import-prog").addEventListener("change", async (e) => {
      try { const d = JSON.parse(await e.target.files[0].text()); if (typeof d !== "object" || !d) throw 0; Store.save(d); render(); refreshScores(); toast("Progress imported ✓"); }
      catch (err) { toast("Could not import that file"); }
    });
    $("#reset-prog").addEventListener("click", () => {
      if (confirm("Erase all quiz results, exercises, completed modules and saved code in this browser?")) { Store.save({}); render(); refreshScores(); toast("Progress reset"); }
    });
  });

  /* ------------------------------------------------------------ practice arena */
  safe("arena", () => {
    if (PAGE !== "arena") return;
    const start = () => {
      const bank = window.CM_QUIZBANK, M = window.CM_MANIFEST || [];
      if (!bank) { setTimeout(start, 100); return; }
      const setup = $("#arena-setup"), arena = $("#arena");
      setup.innerHTML =
        `<div class="arena-mods">${M.map((m) => `<label><input type="checkbox" value="${m.id}" checked> ${String(m.num).padStart(2, "0")}. ${escapeHtml(m.title)}</label>`).join("")}</div>` +
        `<div class="arena-opts"><button class="btn ghost small" id="ar-all">All</button><button class="btn ghost small" id="ar-none">None</button>` +
        `<label>Questions <select id="ar-n"><option>10</option><option selected>20</option><option>40</option><option value="9999">All</option></select></label>` +
        `<label>Pool <select id="ar-pool"><option value="all">All questions</option><option value="review">My review deck (got wrong)</option><option value="new">Not answered yet</option><option value="multi">Multiple-answer only</option></select></label>` +
        `<button class="btn" id="ar-go">Start ▶</button></div>`;
      if (location.hash === "#review") $("#ar-pool").value = "review";
      $("#ar-all").onclick = () => $$(".arena-mods input").forEach((i) => (i.checked = true));
      $("#ar-none").onclick = () => $$(".arena-mods input").forEach((i) => (i.checked = false));
      $("#ar-go").onclick = () => {
        const mods = new Set($$(".arena-mods input:checked").map((i) => i.value));
        const d = data(), pool = $("#ar-pool").value;
        let qs = bank.filter((q) => mods.has(q.module));
        if (pool === "review") qs = qs.filter((q) => d.review.includes(q.id));
        if (pool === "new") qs = qs.filter((q) => !d.quiz[q.id]);
        if (pool === "multi") qs = qs.filter((q) => q.type === "multi");
        for (let i = qs.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [qs[i], qs[j]] = [qs[j], qs[i]]; }
        qs = qs.slice(0, +$("#ar-n").value);
        if (!qs.length) { toast("No questions match that selection"); return; }
        setup.hidden = true; play(qs, arena);
      };
    };
    function play(qs, arena) {
      let i = 0, score = 0; const results = [];
      const show = () => {
        if (i >= qs.length) return finish();
        const q = qs[i];
        const order = q.options.map((_, k) => k);
        for (let k = order.length - 1; k > 0; k--) { const j = Math.floor(Math.random() * (k + 1)); [order[k], order[j]] = [order[j], order[k]]; }
        const inp = q.type === "single" ? "radio" : "checkbox";
        arena.innerHTML = `<div class="arena-top"><span>Question ${i + 1} / ${qs.length}</span><span>Score ${score}</span><div class="meter"><div style="width:${(i / qs.length) * 100}%"></div></div></div>` +
          `<div class="quiz" data-qid="${q.id}" data-type="${q.type}"><div class="quiz-head"><span class="quiz-tag">${escapeHtml(q.moduleTitle)}</span>` +
          `<span class="quiz-badge ${q.type}">${q.type === "single" ? "Single answer" : "Multiple answers — select all that apply"}</span></div>` +
          `<div class="quiz-q">${q.q}</div><div class="opts">${order.map((k) => `<label class="opt" data-correct="${q.correct.includes(k) ? 1 : 0}"><input type="${inp}" name="a"><span class="opt-text">${q.options[k]}</span></label>`).join("")}</div>` +
          `<div class="quiz-actions"><button class="btn check">Check answer</button><button class="btn next-q" hidden>Next →</button><span class="verdict"></span>` +
          `<a class="muted small" href="${ROOT}modules/${q.module}.html">open lesson ↗</a></div><div class="explain" hidden>${q.explain}</div></div>`;
        const el = $(".quiz", arena);
        $(".check", el).onclick = () => {
          const ok = gradeQuiz(el); if (ok === null) return;
          showVerdict(el, ok); $(".next-q", el).hidden = false;
          if (ok) score++;
          results.push({ q, ok }); recordQuiz(q.id, ok); $(".next-q", el).focus();
        };
        $(".next-q", el).onclick = () => { i++; show(); window.scrollTo({ top: 0 }); };
      };
      const finish = () => {
        const pct = Math.round((score / qs.length) * 100);
        const missed = results.filter((r) => !r.ok);
        arena.innerHTML = `<div class="arena-done"><h2>${pct >= 90 ? "🏆" : pct >= 70 ? "🎯" : "📚"} ${score} / ${qs.length} (${pct}%)</h2>` +
          `<p>${pct >= 90 ? "Excellent: you have mastered this material." : pct >= 70 ? "Solid. Review the misses below." : "Revisit the lessons linked below, then try again."}</p>` +
          (missed.length ? `<h3>Review these</h3><ul>${missed.map((r) => `<li><a href="${ROOT}modules/${r.q.module}.html">${escapeHtml(r.q.moduleTitle)}</a>: ${r.q.q.replace(/<[^>]+>/g, "").slice(0, 120)}…</li>`).join("")}</ul>` : "") +
          `<button class="btn" onclick="location.reload()">New round</button></div>`;
        refreshScores();
      };
      show();
    }
    start();
  });
})();
