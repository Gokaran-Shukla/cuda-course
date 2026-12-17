/* C Mastery – step-by-step memory diagrams.
 * Renders :::mem blocks: stack frames, heap blocks and static data, with arrows for pointers. */
(function () {
  "use strict";
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const NS = "http://www.w3.org/2000/svg";

  function valueHtml(cell, key) {
    if (cell.ptr) {
      if (cell.null) return `<span class="mv-val mv-null" data-key="${esc(key)}">NULL</span>`;
      if (cell.garbage) return `<span class="mv-val mv-garb" data-key="${esc(key)}" title="uninitialised pointer: points anywhere">?? ↯</span>`;
      return `<span class="mv-val mv-ptr${cell.dangling ? " dangling" : ""}" data-key="${esc(key)}" data-to="${esc(cell.to)}"><span class="mv-dot"></span></span>`;
    }
    if (cell.items) {
      return `<span class="mv-items">` + cell.items.map((it, i) => {
        const k = it.label ? `${key}.${it.label}` : `${key}[${i}]`;
        const idx = it.label ? esc(it.label) : i;
        let inner;
        if (it.ptr) {
          if (it.null) inner = `<span class="mv-val mv-null" data-key="${esc(k)}">NULL</span>`;
          else if (it.garbage) inner = `<span class="mv-val mv-garb" data-key="${esc(k)}">??</span>`;
          else inner = `<span class="mv-val mv-ptr${it.dangling ? " dangling" : ""}" data-key="${esc(k)}" data-to="${esc(it.to)}"><span class="mv-dot"></span></span>`;
        } else {
          const g = it.v === "?";
          inner = `<span class="mv-val${g ? " mv-garb" : ""}" data-key="${esc(k)}">${g ? "??" : esc(it.v)}</span>`;
        }
        return `<span class="mv-item"><span class="mv-idx">${idx}</span>${inner}</span>`;
      }).join("") + `</span>`;
    }
    const g = cell.v === "?";
    return `<span class="mv-val${g ? " mv-garb" : ""}" data-key="${esc(key)}">${g ? "??" : esc(cell.v)}</span>`;
  }

  function rowHtml(cell, key) {
    return `<div class="mv-row${cell.changed ? " changed" : ""}" data-key="${esc(key)}">` +
      `<span class="mv-name">${esc(cell.name)}</span><span class="mv-type">${esc(cell.type)}</span>${valueHtml(cell, key)}</div>`;
  }

  function stepHtml(st, anyDev) {
    const frames = st.stack.map((f, i) => `<div class="mv-frame${i === st.stack.length - 1 ? " top" : ""}">` +
      `<div class="mv-fname">${esc(f.name)}()</div>` +
      (f.vars.length ? f.vars.map((c) => rowHtml(c, `${f.name}.${c.name}`)).join("") : '<div class="mv-empty">no locals</div>') + `</div>`).join("");
    const heap = st.heap.map((c) => `<div class="mv-block${c.freed ? " freed" : ""}${c.changed ? " changed" : ""}" data-key="${esc(c.name)}">` +
      `<div class="mv-bname">${esc(c.type)}${c.freed ? ' <span class="mv-freed">freed</span>' : ""}</div>` +
      `<div class="mv-bbody">${valueHtml(c, c.name)}</div></div>`).join("");
    const stat = st.static.map((c) => rowHtml(c, c.name)).join("");
    const dev = (st.device || []).map((c) => `<div class="mv-block device${c.freed ? " freed" : ""}${c.changed ? " changed" : ""}" data-key="${esc(c.name)}">` +
      `<div class="mv-bname">${esc(c.type)}${c.freed ? ' <span class="mv-freed">freed</span>' : ""}</div>` +
      `<div class="mv-bbody">${valueHtml(c, c.name)}</div></div>`).join("");
    const gpu = (st.device && st.device.length) || anyDev;
    return `<div class="mv-col mv-stack"><div class="mv-title">${gpu ? "Host (CPU) stack" : "Stack"} <span class="muted">(grows ↓)</span></div>${frames || '<div class="mv-empty">empty</div>'}</div>` +
      `<div class="mv-col mv-right"><div class="mv-title">${gpu ? "Host heap (CPU RAM)" : "Heap"}</div>${heap || '<div class="mv-empty">nothing allocated</div>'}` +
      (stat ? `<div class="mv-title">Static data</div><div class="mv-frame static">${stat}</div>` : "") + `</div>` +
      (gpu ? `<div class="mv-col mv-device"><div class="mv-title">GPU global memory</div>${dev || '<div class="mv-empty">nothing allocated</div>'}</div>` : "");
  }

  function drawArrows(memEl, svg) {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const box = memEl.getBoundingClientRect();
    svg.setAttribute("width", memEl.scrollWidth); svg.setAttribute("height", memEl.scrollHeight);
    const defs = document.createElementNS(NS, "defs");
    defs.innerHTML = '<marker id="mvh" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="mv-ahead"/></marker>' +
      '<marker id="mvhd" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="mv-ahead dang"/></marker>';
    svg.appendChild(defs);
    const find = (key) => memEl.querySelector(`.mv-val[data-key="${CSS.escape(key)}"]`) ||
      memEl.querySelector(`.mv-block[data-key="${CSS.escape(key)}"]`) || memEl.querySelector(`.mv-row[data-key="${CSS.escape(key)}"] .mv-val`);
    memEl.querySelectorAll(".mv-ptr").forEach((p) => {
      const tgt = find(p.dataset.to);
      const dot = p.querySelector(".mv-dot") || p;
      if (!tgt) { p.classList.add("unresolved"); p.title = "target " + p.dataset.to + " not shown"; return; }
      const a = dot.getBoundingClientRect(), b = tgt.getBoundingClientRect();
      const x1 = a.left + a.width / 2 - box.left + memEl.scrollLeft, y1 = a.top + a.height / 2 - box.top + memEl.scrollTop;
      let x2, y2;
      const tcx = b.left + b.width / 2 - box.left + memEl.scrollLeft, tcy = b.top + b.height / 2 - box.top + memEl.scrollTop;
      if (b.left - box.left > x1 + 20) { x2 = b.left - box.left + memEl.scrollLeft - 2; y2 = tcy; }
      else if (b.right - box.left < x1 - 20) { x2 = b.right - box.left + memEl.scrollLeft + 2; y2 = tcy; }
      else { x2 = tcx; y2 = (tcy > y1 ? b.top - box.top + memEl.scrollTop - 2 : b.bottom - box.top + memEl.scrollTop + 2); }
      const dx = Math.max(40, Math.abs(x2 - x1) * 0.5);
      let d;
      if (Math.abs(x2 - x1) < 30) { // same column: loop out to the right
        const bulge = Math.max(x1, x2) + 60 + Math.abs(y2 - y1) * 0.08;
        d = `M${x1},${y1} C${bulge},${y1} ${bulge},${y2} ${x2 + (x2 >= tcx ? 0 : 0)},${y2}`;
      } else {
        d = `M${x1},${y1} C${x1 + (x2 > x1 ? dx : -dx)},${y1} ${x2 + (x2 > x1 ? -dx : dx)},${y2} ${x2},${y2}`;
      }
      const path = document.createElementNS(NS, "path");
      path.setAttribute("d", d);
      path.setAttribute("class", "mv-arrow" + (p.classList.contains("dangling") ? " dang" : ""));
      path.setAttribute("marker-end", p.classList.contains("dangling") ? "url(#mvhd)" : "url(#mvh)");
      svg.appendChild(path);
    });
  }

  function mount(el) {
    let data;
    try { data = JSON.parse(el.querySelector('script[type="application/json"]').textContent); }
    catch (e) { el.innerHTML = '<div class="output err">Could not read this memory diagram.</div>'; return; }
    const steps = data.steps || [];
    const title = el.dataset.title || "Memory diagram";
    const codeHtml = (data.code || []).map((l, i) => `<div class="mv-cl" data-ln="${i + 1}"><span class="mv-lno">${i + 1}</span>${esc(l) || " "}</div>`).join("");
    el.innerHTML =
      `<div class="mv-head"><span class="mv-tag">🧠 Memory</span><b>${esc(title)}</b></div>` +
      `<div class="mv-controls"><button class="cbtn mv-first" title="First step">⏮</button><button class="cbtn mv-prev" title="Previous (←)">◀ Prev</button>` +
      `<input type="range" class="mv-slider" min="0" max="${Math.max(0, steps.length - 1)}" value="0" aria-label="Step">` +
      `<button class="cbtn run mv-next" title="Next (→)">Next ▶</button><button class="cbtn mv-play" title="Play">⏵ Play</button>` +
      `<span class="mv-stepno"></span></div>` +
      `<div class="mv-caption"></div>` +
      `<div class="mv-grid${codeHtml ? "" : " nocode"}">` + (codeHtml ? `<div class="mv-code">${codeHtml}</div>` : "") +
      `<div class="mv-mem" tabindex="0"><div class="mv-cols"></div><svg class="mv-arrows"></svg></div></div>` +
      `<div class="mv-legend"><span><i class="lg ptr"></i>pointer</span><span><i class="lg dang"></i>dangling pointer</span><span><i class="lg garb"></i>?? uninitialised</span><span><i class="lg chg"></i>changed in this step</span></div>`;
    const cols = el.querySelector(".mv-cols"), mem = el.querySelector(".mv-mem"), svg = el.querySelector(".mv-arrows");
    const slider = el.querySelector(".mv-slider"), cap = el.querySelector(".mv-caption"), no = el.querySelector(".mv-stepno");
    const codeEl = el.querySelector(".mv-code");
    let i = 0, timer = null;
    function show(k) {
      i = Math.max(0, Math.min(steps.length - 1, k));
      const st = steps[i];
      cols.innerHTML = stepHtml(st, steps.some((x) => x.device && x.device.length));
      cap.innerHTML = (st.line ? `<span class="mv-line">line ${st.line}</span> ` : "") + esc(st.caption || "");
      no.textContent = `step ${i + 1} / ${steps.length}`;
      slider.value = i;
      if (codeEl) {
        codeEl.querySelectorAll(".mv-cl").forEach((c) => c.classList.toggle("cur", +c.dataset.ln === st.line));
        const cur = codeEl.querySelector(".mv-cl.cur");
        if (cur) { const t = cur.offsetTop - codeEl.clientHeight / 2; codeEl.scrollTop = Math.max(0, t); }
      }
      requestAnimationFrame(() => drawArrows(mem, svg));
    }
    el.querySelector(".mv-first").onclick = () => show(0);
    el.querySelector(".mv-prev").onclick = () => show(i - 1);
    el.querySelector(".mv-next").onclick = () => show(i + 1);
    slider.oninput = () => show(+slider.value);
    const playBtn = el.querySelector(".mv-play");
    playBtn.onclick = () => {
      if (timer) { clearInterval(timer); timer = null; playBtn.textContent = "⏵ Play"; return; }
      if (i >= steps.length - 1) show(0);
      playBtn.textContent = "⏸ Pause";
      timer = setInterval(() => { if (i >= steps.length - 1) { clearInterval(timer); timer = null; playBtn.textContent = "⏵ Play"; return; } show(i + 1); }, 1400);
    };
    mem.addEventListener("keydown", (e) => { if (e.key === "ArrowRight") { show(i + 1); e.preventDefault(); } if (e.key === "ArrowLeft") { show(i - 1); e.preventDefault(); } });
    mem.addEventListener("scroll", () => drawArrows(mem, svg));
    addEventListener("resize", () => drawArrows(mem, svg));
    document.addEventListener("cu-theme", () => drawArrows(mem, svg));
    show(0);
  }
  function init() { document.querySelectorAll(".memviz").forEach((el) => { try { mount(el); } catch (e) { console.error("[CM] memviz", e); } }); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
