/* CUDA Mastery – interactive widgets: threadmap, coalesce, banks, occupancy, roofline, reducetree, plus intbits, floatbits, endian, ptrarith, structpad, ascii, bitops, sortviz, bsearch, bigo, editdist, cachesim, amdahl. */
(function () {
  "use strict";
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const args = (s) => { const o = {}; (s || "").split(/\s+/).filter(Boolean).forEach((kv) => { const [k, v] = kv.split("="); o[k] = v === undefined ? true : v; }); return o; };
  const W = {};

  /* -------------------------------------------- integer bits & two's complement */
  W.intbits = (el, a) => {
    let bits = +(a.bits || 8);
    let val = BigInt(a.value || 0);
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Integer bits & two's complement</b></div>
      <div class="w-row">Width <select class="w-width">${[8, 16, 32].map((b) => `<option ${b === bits ? "selected" : ""}>${b}</option>`).join("")}</select>
      Type a number <input class="w-in" type="text" value="${val}" size="14"> <button class="cbtn w-inc">+1</button><button class="cbtn w-dec">−1</button>
      <button class="cbtn w-neg">negate (−x)</button><button class="cbtn w-not">~x</button></div>
      <div class="w-bits"></div><div class="w-read"></div><p class="muted small">Click any bit to flip it. The leftmost bit has weight −2<sup>n−1</sup> for signed types, +2<sup>n−1</sup> for unsigned.</p>`;
    const bitsEl = el.querySelector(".w-bits"), read = el.querySelector(".w-read"), inp = el.querySelector(".w-in");
    const mask = () => (1n << BigInt(bits)) - 1n;
    const norm = () => { val = ((val % (1n << BigInt(bits))) + (1n << BigInt(bits))) & mask(); };
    function render() {
      norm();
      const u = val, s = u >= (1n << BigInt(bits - 1)) ? u - (1n << BigInt(bits)) : u;
      let h = "";
      for (let i = bits - 1; i >= 0; i--) {
        const b = (u >> BigInt(i)) & 1n;
        const w = i === bits - 1 ? "−2" : "2";
        h += `<button class="w-bit ${b ? "on" : ""}${i === bits - 1 ? " sign" : ""}${i % 8 === 7 && i !== bits - 1 ? " gap" : ""}" data-i="${i}" title="bit ${i}: weight ${i === bits - 1 ? "−" : ""}2^${i} (signed)"><span class="bv">${b}</span><span class="bw">${w}<sup>${i}</sup></span></button>`;
      }
      bitsEl.innerHTML = h;
      const hex = u.toString(16).toUpperCase().padStart(bits / 4, "0");
      read.innerHTML = `<div><b>unsigned</b> <code>uint${bits}_t</code> = <span class="big">${u}</span></div>
        <div><b>signed</b> <code>int${bits}_t</code> = <span class="big">${s}</span></div>
        <div><b>hex</b> = <code>0x${hex}</code> &nbsp; <b>range</b> signed [${-(1n << BigInt(bits - 1))}, ${(1n << BigInt(bits - 1)) - 1n}], unsigned [0, ${mask()}]</div>`;
      bitsEl.querySelectorAll(".w-bit").forEach((b) => (b.onclick = () => { val ^= 1n << BigInt(+b.dataset.i); inp.value = val; render(); }));
    }
    inp.oninput = () => { try { let t = inp.value.trim(); val = t.startsWith("-") ? -BigInt(t.slice(1).trim() || 0) : BigInt(t || 0); render(); } catch (e) {} };
    el.querySelector(".w-width").onchange = (e) => { bits = +e.target.value; render(); };
    el.querySelector(".w-inc").onclick = () => { val += 1n; render(); inp.value = val; };
    el.querySelector(".w-dec").onclick = () => { val -= 1n; render(); inp.value = val; };
    el.querySelector(".w-neg").onclick = () => { val = -val; render(); inp.value = val; };
    el.querySelector(".w-not").onclick = () => { val = ~val; render(); inp.value = val; };
    render();
  };

  /* -------------------------------------------- IEEE-754 float */
  W.floatbits = (el, a) => {
    const buf = new DataView(new ArrayBuffer(4));
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>IEEE-754 single precision (float)</b></div>
      <div class="w-row">Value <input class="w-in" type="text" value="${esc(a.value || "0.1")}" size="18">
      ${["0.1", "1", "-2.5", "3.14159", "16777217", "1e-45", "inf", "nan"].map((v) => `<button class="cbtn w-pre">${v}</button>`).join("")}</div>
      <div class="w-bits fbits"></div><div class="w-read"></div><p class="muted small">Click bits to flip them. Blue = sign, orange = 8 exponent bits (bias 127), green = 23 fraction bits.</p>`;
    const bitsEl = el.querySelector(".w-bits"), read = el.querySelector(".w-read"), inp = el.querySelector(".w-in");
    function fromNumber(x) { buf.setFloat32(0, x); render(); }
    function render() {
      const u = buf.getUint32(0), f = buf.getFloat32(0);
      let h = "";
      for (let i = 31; i >= 0; i--) {
        const b = (u >>> i) & 1, cls = i === 31 ? "sign" : i >= 23 ? "exp" : "frac";
        h += `<button class="w-bit f ${cls} ${b ? "on" : ""}${i === 30 || i === 22 ? " gap" : ""}" data-i="${i}"><span class="bv">${b}</span></button>`;
      }
      bitsEl.innerHTML = h;
      const s = u >>> 31, e = (u >>> 23) & 0xff, m = u & 0x7fffff;
      let kind, formula;
      if (e === 255) { kind = m ? "NaN" : (s ? "−infinity" : "+infinity"); formula = "exponent all ones"; }
      else if (e === 0) { kind = m ? "subnormal" : "zero"; formula = `(−1)<sup>${s}</sup> × 0.${m.toString(2).padStart(23, "0").replace(/0+$/, "") || "0"}<sub>2</sub> × 2<sup>−126</sup>`; }
      else { kind = "normal"; formula = `(−1)<sup>${s}</sup> × 1.${m.toString(2).padStart(23, "0").replace(/0+$/, "") || "0"}<sub>2</sub> × 2<sup>${e} − 127 = ${e - 127}</sup>`; }
      read.innerHTML = `<div><b>stored value</b> <span class="big">${Number.isNaN(f) ? "NaN" : f === Infinity ? "inf" : f === -Infinity ? "-inf" : f.toPrecision(9).replace(/\.?0+$/, "")}</span> <span class="muted">(exact: ${Number.isFinite(f) ? esc(f.toPrecision(20)) : "—"})</span></div>
        <div><b>hex</b> <code>0x${u.toString(16).toUpperCase().padStart(8, "0")}</code> · <b>${kind}</b> · sign ${s}, exponent ${e}, fraction 0x${m.toString(16)}</div><div class="formula">${formula}</div>`;
      bitsEl.querySelectorAll(".w-bit").forEach((b) => (b.onclick = () => { buf.setUint32(0, (u ^ (1 << +b.dataset.i)) >>> 0); inp.value = buf.getFloat32(0); render(); }));
    }
    const parse = (t) => { t = t.trim().toLowerCase(); return t === "inf" ? Infinity : t === "-inf" ? -Infinity : t === "nan" ? NaN : parseFloat(t); };
    inp.oninput = () => { const x = parse(inp.value); if (!Number.isNaN(x) || inp.value.trim().toLowerCase() === "nan") fromNumber(x); };
    el.querySelectorAll(".w-pre").forEach((b) => (b.onclick = () => { inp.value = b.textContent; fromNumber(parse(b.textContent)); }));
    fromNumber(parse(inp.value));
  };

  /* -------------------------------------------- endianness */
  W.endian = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Byte order (endianness)</b></div>
      <div class="w-row"><code>uint32_t x =</code> <input class="w-in" type="text" value="${esc(a.value || "0x12345678")}" size="14"> stored at address <code>0x1000</code></div>
      <div class="w-endian"></div><p class="muted small">x86-64 and most ARM systems are little-endian: the least significant byte comes first in memory. Network protocols use big-endian ("network byte order").</p>`;
    const out = el.querySelector(".w-endian"), inp = el.querySelector(".w-in");
    function render() {
      let v; try { v = Number(BigInt(inp.value.trim()) & 0xffffffffn); } catch (e) { return; }
      const bytes = [3, 2, 1, 0].map((i) => (v >>> (i * 8)) & 0xff);
      const row = (label, order) => `<div class="w-erow"><span class="w-elabel">${label}</span>` + order.map((b, k) => `<span class="w-byte c${bytes.indexOf(b) === -1 ? 0 : [3, 2, 1, 0][bytes.indexOf(b)]}"><span class="ba">0x${(0x1000 + k).toString(16)}</span>${b.toString(16).padStart(2, "0").toUpperCase()}</span>`).join("") + `</div>`;
      const le = [0, 1, 2, 3].map((i) => (v >>> (i * 8)) & 0xff);
      out.innerHTML = row("big-endian", bytes) + row("little-endian", le);
    }
    inp.oninput = render; render();
  };

  /* -------------------------------------------- pointer arithmetic */
  W.ptrarith = (el, a) => {
    const types = { char: 1, short: 2, int: 4, double: 8 };
    let t = a.type || "int", k = 0;
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Pointer arithmetic</b></div>
      <div class="w-row"><code><select class="w-type">${Object.keys(types).map((x) => `<option ${x === t ? "selected" : ""}>${x}</option>`).join("")}</select> a[8];</code>
      <code>p = a + </code><input class="w-k" type="range" min="0" max="7" value="0"> <b class="w-kv">0</b></div>
      <div class="w-ptr"></div><div class="w-read"></div>`;
    const out = el.querySelector(".w-ptr"), read = el.querySelector(".w-read");
    function render() {
      const sz = types[t], base = 0x7ffc1000;
      let h = '<div class="w-mem">';
      for (let b = 0; b < 8 * sz && b < 64; b++) {
        const elem = Math.floor(b / sz);
        h += `<span class="w-mb e${elem % 2} ${elem === k ? "sel" : ""}" title="byte ${b}">${b % sz === 0 ? `<span class="w-ei">a[${elem}]</span>` : ""}</span>`;
      }
      h += "</div>";
      out.innerHTML = h;
      read.innerHTML = `<div><code>p = a + ${k}</code> → address <code>0x${base.toString(16)} + ${k} × sizeof(${t}) = 0x${base.toString(16)} + ${k * sz} = 0x${(base + k * sz).toString(16)}</code></div>
        <div><code>*p</code> is <code>a[${k}]</code>; <code>p + 1</code> skips <b>${sz}</b> byte${sz > 1 ? "s" : ""}; <code>(char *)p + 1</code> always skips 1 byte.</div>`;
    }
    el.querySelector(".w-type").onchange = (e) => { t = e.target.value; render(); };
    el.querySelector(".w-k").oninput = (e) => { k = +e.target.value; el.querySelector(".w-kv").textContent = k; render(); };
    render();
  };

  /* -------------------------------------------- struct padding */
  W.structpad = (el, a) => {
    const T = { char: [1, 1], short: [2, 2], int: [4, 4], float: [4, 4], long: [8, 8], double: [8, 8], "void *": [8, 8] };
    let fields = (a.fields || "char,int,char,double,short").split(",").map((t, i) => ({ t: t.replace("_", " "), n: String.fromCharCode(97 + i) }));
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Struct layout & padding (x86-64)</b></div>
      <div class="w-fields"></div><div class="w-row"><button class="cbtn w-add">+ field</button><button class="cbtn run w-sort">Reorder: largest alignment first</button></div>
      <div class="w-layout"></div><div class="w-read"></div>`;
    const fe = el.querySelector(".w-fields"), lay = el.querySelector(".w-layout"), read = el.querySelector(".w-read");
    const colors = ["#4c8bf5", "#f2a93b", "#3fb57a", "#d9534f", "#8e6bd8", "#21a6b8", "#e36fb0", "#8a9a5b"];
    function render() {
      fe.innerHTML = fields.map((f, i) => `<span class="w-field" style="border-color:${colors[i % 8]}"><select data-i="${i}">${Object.keys(T).map((x) => `<option ${x === f.t ? "selected" : ""}>${x}</option>`).join("")}</select> ${f.n}; <button class="w-x" data-i="${i}" title="remove">×</button></span>`).join("");
      let off = 0, al = 1, cells = [], pad = 0;
      fields.forEach((f, i) => {
        const [sz, a2] = T[f.t]; al = Math.max(al, a2);
        while (off % a2) { cells.push({ pad: true }); off++; pad++; }
        for (let b = 0; b < sz; b++) cells.push({ i, first: b === 0 }); off += sz;
      });
      while (off % al) { cells.push({ pad: true }); off++; pad++; }
      lay.innerHTML = '<div class="w-mem wide">' + cells.map((c, b) => `<span class="w-mb ${c.pad ? "pad" : ""}" style="${c.pad ? "" : "background:" + colors[c.i % 8]}" title="offset ${b}">${c.first ? fields[c.i].n : ""}<span class="w-off">${b}</span></span>`).join("") + "</div>";
      read.innerHTML = `<b>sizeof = ${off}</b> bytes · alignment ${al} · <span class="${pad ? "bad" : "good"}">${pad} padding byte${pad === 1 ? "" : "s"}</span> (${Math.round((pad / off) * 100) || 0}% wasted)`;
      fe.querySelectorAll("select").forEach((s) => (s.onchange = () => { fields[+s.dataset.i].t = s.value; render(); }));
      fe.querySelectorAll(".w-x").forEach((b) => (b.onclick = () => { fields.splice(+b.dataset.i, 1); render(); }));
    }
    el.querySelector(".w-add").onclick = () => { fields.push({ t: "char", n: String.fromCharCode(97 + fields.length) }); render(); };
    el.querySelector(".w-sort").onclick = () => { fields.sort((x, y) => T[y.t][1] - T[x.t][1]); render(); };
    render();
  };

  /* -------------------------------------------- ASCII table */
  W.ascii = (el) => {
    let h = `<div class="w-head"><span class="w-tag">Widget</span><b>ASCII table</b> <span class="muted small">hover or tap a character</span></div><div class="w-ascii">`;
    const names = { 0: "\\0", 7: "\\a", 8: "\\b", 9: "\\t", 10: "\\n", 13: "\\r", 27: "ESC", 32: "space", 127: "DEL" };
    for (let c = 0; c < 128; c++) {
      const label = names[c] || (c < 32 ? "^" + String.fromCharCode(64 + c) : String.fromCharCode(c));
      const cls = c < 32 || c === 127 ? "ctl" : c >= 48 && c <= 57 ? "dig" : (c >= 65 && c <= 90) || (c >= 97 && c <= 122) ? "let" : "pun";
      h += `<span class="w-ac ${cls}" data-c="${c}"><b>${esc(label)}</b><i>${c}</i></span>`;
    }
    h += `</div><div class="w-read">Point at a character.</div>`;
    el.innerHTML = h;
    const read = el.querySelector(".w-read");
    el.querySelectorAll(".w-ac").forEach((s) => {
      const f = () => { const c = +s.dataset.c; read.innerHTML = `<code>'${c >= 32 && c < 127 ? esc(String.fromCharCode(c)) : esc(s.querySelector("b").textContent)}'</code> = decimal <b>${c}</b> = hex <code>0x${c.toString(16).padStart(2, "0")}</code> = binary <code>${c.toString(2).padStart(8, "0")}</code>${c >= 65 && c <= 90 ? ` · lower case is ${c + 32} ('${String.fromCharCode(c + 32)}'): <code>c | 0x20</code>` : ""}${c >= 48 && c <= 57 ? ` · digit value <code>c - '0'</code> = ${c - 48}` : ""}`; };
      s.onmouseenter = f; s.onclick = f;
    });
  };

  /* -------------------------------------------- bitwise operators */
  W.bitops = (el, a) => {
    let x = +(a.a || 0b10110110), y = +(a.b || 0b01101100), op = a.op || "&", sh = 2;
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Bitwise operators on 8-bit values</b></div>
      <div class="w-row"><code>uint8_t a =</code> <input class="w-a" size="6" value="${x}"> <code>b =</code> <input class="w-b" size="6" value="${y}">
      operator <select class="w-op">${["&", "|", "^", "~a", "a << n", "a >> n"].map((o) => `<option ${o === op ? "selected" : ""}>${o}</option>`).join("")}</select>
      <span class="w-shw">n = <input class="w-n" type="number" min="0" max="7" value="${sh}" style="width:3.5em"></span></div><div class="w-ops"></div>`;
    const out = el.querySelector(".w-ops");
    const row = (lab, v, cls = "") => `<div class="w-orow ${cls}"><span class="w-olab">${lab}</span>${[...v.toString(2).padStart(8, "0")].map((b) => `<span class="w-ob ${b === "1" ? "on" : ""}">${b}</span>`).join("")}<span class="w-oval">${v} = 0x${v.toString(16).padStart(2, "0")}</span></div>`;
    function render() {
      x = (+el.querySelector(".w-a").value) & 255; y = (+el.querySelector(".w-b").value) & 255; sh = (+el.querySelector(".w-n").value) & 7;
      op = el.querySelector(".w-op").value;
      el.querySelector(".w-shw").hidden = !op.includes("n");
      let r, rows = row("a", x);
      if (op === "&") r = x & y; else if (op === "|") r = x | y; else if (op === "^") r = x ^ y;
      else if (op === "~a") r = ~x & 255; else if (op === "a << n") r = (x << sh) & 255; else r = x >> sh;
      if (["&", "|", "^"].includes(op)) rows += row("b", y);
      rows += row(op === "~a" ? "~a" : op.replace("n", sh), r, "res");
      out.innerHTML = rows + (op === "a << n" ? `<p class="muted small">Shifting left by ${sh} multiplies by ${1 << sh} (mod 256 here, since bits fall off the top).</p>` :
        op === "a >> n" ? `<p class="muted small">Shifting an unsigned value right by ${sh} divides by ${1 << sh}, rounding down.</p>` :
        op === "&" ? '<p class="muted small">AND keeps a bit only where both have 1: use it to <b>test</b> or <b>clear</b> bits (masking).</p>' :
        op === "|" ? '<p class="muted small">OR sets a bit where either has 1: use it to <b>set</b> bits.</p>' :
        op === "^" ? '<p class="muted small">XOR sets a bit where they differ: use it to <b>toggle</b> bits. a ^ a == 0.</p>' : '<p class="muted small">NOT flips every bit.</p>');
    }
    el.querySelectorAll("input,select").forEach((i) => (i.oninput = render));
    render();
  };


  /* -------------------------------------------- sorting visualiser */
  W.sortviz = (el, a) => {
    const ALGS = { insertion: "Insertion sort", selection: "Selection sort", merge: "Merge sort", quick: "Quicksort (Lomuto)", heap: "Heapsort" };
    let alg = ALGS[a.alg] ? a.alg : "insertion", n = +(a.n || 24), data = [], trace = [], pos = 0, timer = null, disp = [];
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Sorting visualiser</b></div>
      <div class="w-row"><select class="sv-alg">${Object.entries(ALGS).map(([k, v]) => `<option value="${k}" ${k === alg ? "selected" : ""}>${v}</option>`).join("")}</select>
      n <select class="sv-n">${[8, 16, 24, 32, 48, 64].map((k) => `<option ${k === n ? "selected" : ""}>${k}</option>`).join("")}</select>
      input <select class="sv-kind"><option value="rand">random</option><option value="rev">reversed</option><option value="near">nearly sorted</option><option value="few">few distinct</option></select>
      <button class="cbtn sv-new">New input</button></div>
      <div class="w-row"><button class="cbtn sv-reset">⏮</button><button class="cbtn sv-step">Step ▶</button><button class="cbtn sv-play">▶ Play</button>
      speed <input class="sv-speed" type="range" min="1" max="60" value="20"> <span class="sv-stat muted small"></span></div>
      <div class="sv-bars"></div><div class="sv-msg small muted"></div>
      <p class="muted small">Yellow = being compared, red = being written or swapped, green = in final position. Count the comparisons: try 64 reversed elements with insertion sort, then with merge sort.</p>`;
    const bars = el.querySelector(".sv-bars"), stat = el.querySelector(".sv-stat"), msg = el.querySelector(".sv-msg");
    function makeData() {
      const kind = el.querySelector(".sv-kind").value;
      data = Array.from({ length: n }, (_, i) => i + 1);
      if (kind === "rev") data.reverse();
      else if (kind === "few") data = data.map(() => 1 + Math.floor(Math.random() * 5) * (n / 5));
      else for (let i = n - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [data[i], data[j]] = [data[j], data[i]]; }
      if (kind === "near") { data.sort((x, y) => x - y); for (let k = 0; k < Math.max(1, n / 12); k++) { const i = Math.floor(Math.random() * (n - 1)); [data[i], data[i + 1]] = [data[i + 1], data[i]]; } }
    }
    function record() {
      const A = data.slice(), T = [];
      const cmp = (i, j) => { T.push({ t: "cmp", i, j }); return A[i] - A[j]; };
      const swap = (i, j) => { T.push({ t: "swap", i, j }); [A[i], A[j]] = [A[j], A[i]]; };
      const set = (i, v) => { T.push({ t: "set", i, v }); A[i] = v; };
      const done = (i) => T.push({ t: "done", i });
      if (alg === "insertion") {
        for (let i = 1; i < n; i++) for (let j = i; j > 0 && cmp(j - 1, j) > 0; j--) swap(j - 1, j);
      } else if (alg === "selection") {
        for (let i = 0; i < n - 1; i++) { let m = i; for (let j = i + 1; j < n; j++) if (cmp(j, m) < 0) m = j; if (m !== i) swap(i, m); done(i); }
      } else if (alg === "merge") {
        const ms = (lo, hi) => { if (hi - lo < 2) return; const mid = (lo + hi) >> 1; ms(lo, mid); ms(mid, hi);
          const aux = A.slice(lo, hi); let i = 0, j = mid - lo, k = lo; const L = mid - lo, R = hi - lo;
          while (i < L && j < R) { T.push({ t: "cmp", i: lo + i, j: lo + j }); set(k++, aux[i] <= aux[j] ? aux[i++] : aux[j++]); }
          while (i < L) set(k++, aux[i++]); while (j < R) set(k++, aux[j++]); };
        ms(0, n);
      } else if (alg === "quick") {
        const qs = (lo, hi) => { if (lo > hi) return; if (lo === hi) { done(lo); return; } let i = lo;
          for (let j = lo; j < hi; j++) if (cmp(j, hi) < 0) { if (i !== j) swap(i, j); i++; }
          if (i !== hi) swap(i, hi); done(i); qs(lo, i - 1); qs(i + 1, hi); };
        qs(0, n - 1);
      } else {
        const sift = (i, end) => { for (;;) { let l = 2 * i + 1, m = i; if (l < end && cmp(l, m) > 0) m = l; if (l + 1 < end && cmp(l + 1, m) > 0) m = l + 1; if (m === i) return; swap(i, m); i = m; } };
        for (let i = (n >> 1) - 1; i >= 0; i--) sift(i, n);
        for (let end = n - 1; end > 0; end--) { swap(0, end); done(end); sift(0, end); }
      }
      for (let i = 0; i < n; i++) T.push({ t: "done", i });
      trace = T;
    }
    function reset() { stop(); makeData(); record(); pos = 0; disp = data.slice(); draw(null); }
    function counts(upto) { let c = 0, w = 0; for (let k = 0; k < upto; k++) { const e = trace[k]; if (e.t === "cmp") c++; else if (e.t === "swap") w += 2; else if (e.t === "set") w++; } return [c, w]; }
    const doneSet = new Set();
    function draw(ev) {
      const mx = Math.max(...disp);
      let h = "";
      for (let i = 0; i < n; i++) {
        let cls = doneSet.has(i) ? "done" : "";
        if (ev && (ev.t === "cmp") && (ev.i === i || ev.j === i)) cls = "cmp";
        if (ev && (ev.t === "swap") && (ev.i === i || ev.j === i)) cls = "wr";
        if (ev && ev.t === "set" && ev.i === i) cls = "wr";
        h += `<div class="sv-bar ${cls}" style="height:${(disp[i] / mx) * 100}%" title="${disp[i]}"></div>`;
      }
      bars.innerHTML = h;
      const [c, w] = counts(pos);
      stat.textContent = `step ${pos}/${trace.length} · comparisons ${c} · writes ${w}`;
      msg.textContent = !ev ? "Press Step or Play." : ev.t === "cmp" ? `compare a[${ev.i}]=${disp[ev.i]} with a[${ev.j}]=${disp[ev.j]}` :
        ev.t === "swap" ? `swap a[${ev.i}] and a[${ev.j}]` : ev.t === "set" ? `write ${ev.v} into a[${ev.i}]` : pos >= trace.length ? `sorted — ${c} comparisons for n = ${n} (n log₂ n ≈ ${Math.round(n * Math.log2(n))}, n²/2 = ${n * n / 2})` : `a[${ev.i}] is in its final position`;
    }
    function step() {
      if (pos >= trace.length) { stop(); return; }
      const ev = trace[pos++];
      if (ev.t === "swap") [disp[ev.i], disp[ev.j]] = [disp[ev.j], disp[ev.i]];
      else if (ev.t === "set") disp[ev.i] = ev.v;
      else if (ev.t === "done") doneSet.add(ev.i);
      draw(ev);
    }
    function stop() { if (timer) clearInterval(timer); timer = null; el.querySelector(".sv-play").textContent = "▶ Play"; }
    function play() { if (timer) { stop(); return; } if (pos >= trace.length) { pos = 0; disp = data.slice(); doneSet.clear(); }
      el.querySelector(".sv-play").textContent = "⏸ Pause";
      timer = setInterval(() => { const k = Math.max(1, Math.round(+el.querySelector(".sv-speed").value / 12)); for (let i = 0; i < k; i++) step(); }, Math.max(15, 600 / +el.querySelector(".sv-speed").value)); }
    el.querySelector(".sv-step").onclick = () => { stop(); step(); };
    el.querySelector(".sv-play").onclick = play;
    el.querySelector(".sv-reset").onclick = () => { stop(); pos = 0; disp = data.slice(); doneSet.clear(); draw(null); };
    el.querySelector(".sv-new").onclick = () => { doneSet.clear(); reset(); };
    el.querySelector(".sv-kind").onchange = () => { doneSet.clear(); reset(); };
    el.querySelector(".sv-alg").onchange = (e) => { alg = e.target.value; stop(); record(); pos = 0; disp = data.slice(); doneSet.clear(); draw(null); };
    el.querySelector(".sv-n").onchange = (e) => { n = +e.target.value; doneSet.clear(); reset(); };
    reset();
  };

  /* -------------------------------------------- binary search (lower bound) */
  W.bsearch = (el, a) => {
    let arr = [], target = 0, lo = 0, hi = 0, mid = -1, log = [], fin = false;
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Binary search: lower_bound</b></div>
      <div class="w-row">find first index with a[i] ≥ <input class="bs-t" type="text" size="5"> <button class="cbtn bs-step">Step ▶</button><button class="cbtn bs-run">Run all</button><button class="cbtn bs-new">New array</button></div>
      <div class="bs-cells"></div><ol class="bs-log small"></ol>
      <p class="muted small">Invariant: every index &lt; lo holds a value &lt; target, every index ≥ hi holds a value ≥ target. The live range [lo, hi) halves each step, so 16 elements need at most 5 steps and a million need 20.</p>`;
    const cells = el.querySelector(".bs-cells"), logEl = el.querySelector(".bs-log"), tin = el.querySelector(".bs-t");
    function newArr() { let v = Math.floor(Math.random() * 5); arr = Array.from({ length: 16 }, () => (v += Math.floor(Math.random() * 7))); target = +(a.target || arr[Math.floor(Math.random() * 16)] + (Math.random() < 0.3 ? 1 : 0)); tin.value = target; restart(); }
    function restart() { lo = 0; hi = arr.length; mid = -1; log = []; fin = false; draw(); }
    function draw() {
      cells.innerHTML = arr.map((v, i) => { const out = i < lo || i >= hi; const tags = [i === lo && !fin ? "lo" : "", i === mid ? "mid" : "", i === hi && !fin ? "hi" : "", fin && i === lo ? "answer" : ""].filter(Boolean).join(" ");
        return `<div class="bs-c ${out ? "out" : ""} ${i === mid ? "mid" : ""} ${fin && i === lo ? "ans" : ""}"><span class="bs-i">${i}</span><b>${v}</b><span class="bs-tag">${tags}</span></div>`; }).join("") +
        `<div class="bs-c end ${fin && lo === arr.length ? "ans" : ""}"><span class="bs-i">${arr.length}</span><b>·</b><span class="bs-tag">${hi === arr.length && !fin ? "hi" : ""}${fin && lo === arr.length ? "answer" : ""}</span></div>`;
      logEl.innerHTML = log.map((l) => `<li>${l}</li>`).join("");
    }
    function step() {
      if (fin) return;
      if (lo >= hi) { fin = true; mid = -1; log.push(`lo == hi == ${lo}: answer index ${lo}${lo < arr.length ? ` (a[${lo}] = ${arr[lo]})` : " (past the end: every element is smaller)"}`); draw(); return; }
      mid = lo + ((hi - lo) >> 1);
      if (arr[mid] < target) { log.push(`mid = ${lo} + (${hi} − ${lo})/2 = ${mid}; a[${mid}] = ${arr[mid]} &lt; ${target} → lo = ${mid + 1}`); lo = mid + 1; }
      else { log.push(`mid = ${lo} + (${hi} − ${lo})/2 = ${mid}; a[${mid}] = ${arr[mid]} ≥ ${target} → hi = ${mid}`); hi = mid; }
      draw();
    }
    tin.oninput = () => { target = +tin.value || 0; restart(); };
    el.querySelector(".bs-step").onclick = step;
    el.querySelector(".bs-run").onclick = () => { let g = 0; while (!fin && g++ < 40) step(); };
    el.querySelector(".bs-new").onclick = newArr;
    newArr();
  };

  /* -------------------------------------------- growth of functions */
  W.bigo = (el) => {
    const F = [["log₂ n", (n) => Math.log2(n), "#3fb57a"], ["n", (n) => n, "#4c8bf5"], ["n log₂ n", (n) => n * Math.log2(n), "#f2a93b"], ["n²", (n) => n * n, "#d9534f"], ["2ⁿ", (n) => Math.pow(2, n), "#8e5bd6"]];
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>How running time grows</b></div>
      <div class="w-row">plot n from 1 to <input class="bo-n" type="range" min="8" max="64" value="32"> <b class="bo-nv"></b>
      <label><input class="bo-log" type="checkbox" checked> logarithmic y-axis</label></div>
      <svg class="bo-svg" viewBox="0 0 640 260" width="640"></svg>
      <div class="w-row">table at n = <select class="bo-sel">${[10, 1000, 1e6, 1e9].map((v) => `<option value="${v}" ${v === 1e6 ? "selected" : ""}>${v.toLocaleString("en")}</option>`).join("")}</select> <span class="muted small">(time assumes 10⁹ simple operations per second)</span></div>
      <table class="bo-tab"></table>`;
    const svg = el.querySelector(".bo-svg");
    const fmtT = (ops) => { const s = ops / 1e9; if (!isFinite(s) || s > 3e17) return "longer than the age of the universe"; if (s < 1e-6) return (s * 1e9).toFixed(0) + " ns"; if (s < 1e-3) return (s * 1e6).toFixed(1) + " µs"; if (s < 1) return (s * 1e3).toFixed(1) + " ms"; if (s < 3600) return s.toFixed(1) + " s"; if (s < 86400 * 365) return (s / 3600).toFixed(1) + " hours"; return (s / 86400 / 365).toExponential(1) + " years"; };
    function render() {
      const N = +el.querySelector(".bo-n").value, lg = el.querySelector(".bo-log").checked; el.querySelector(".bo-nv").textContent = N;
      const top = lg ? Math.log10(Math.pow(2, N)) : N * N * 1.05;
      const X = (n) => 40 + (n - 1) / (N - 1) * 500, Y = (v) => { const t = lg ? Math.log10(Math.max(v, 1)) : Math.min(v, top); return 240 - t / top * 225; };
      let h = `<line x1="40" y1="240" x2="545" y2="240" stroke="currentColor" opacity=".3"/><line x1="40" y1="10" x2="40" y2="240" stroke="currentColor" opacity=".3"/>`;
      if (lg) for (let e = 0; e <= top; e += Math.max(1, Math.round(top / 6))) h += `<text x="36" y="${Y(Math.pow(10, e)) + 4}" text-anchor="end" font-size="10" fill="currentColor" opacity=".55">10${e ? "^" + e : "⁰"}</text><line x1="40" x2="545" y1="${Y(Math.pow(10, e))}" y2="${Y(Math.pow(10, e))}" stroke="currentColor" opacity=".08"/>`;
      const labels = [];
      F.forEach(([name, f, col]) => { let d = ""; for (let n = 1; n <= N; n += 0.25) d += (d ? "L" : "M") + X(n).toFixed(1) + "," + Y(f(n)).toFixed(1);
        h += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.5"/>`; labels.push([Y(f(N)), name, col]); });
      labels.sort((p, q) => q[0] - p[0]);
      for (let i = 1; i < labels.length; i++) if (labels[i - 1][0] - labels[i][0] < 15) labels[i][0] = labels[i - 1][0] - 15;
      labels.forEach(([y, name, col]) => (h += `<text x="550" y="${Math.max(12, y + 4)}" font-size="13" font-weight="700" fill="${col}">${name}</text>`));
      h += `<text x="545" y="256" text-anchor="end" font-size="12" fill="currentColor" opacity=".6">n = ${N}</text>${lg ? "" : '<text x="44" y="22" font-size="12" fill="currentColor" opacity=".6">operations (y-axis clipped at n²)</text>'}`;
      svg.innerHTML = h;
      const n = +el.querySelector(".bo-sel").value;
      el.querySelector(".bo-tab").innerHTML = "<tr><th>complexity</th><th>operations</th><th>time</th></tr>" + F.map(([name, f, col]) => { const v = f(n);
        return `<tr><td style="color:${col};font-weight:700">O(${name})</td><td>${!isFinite(v) || v > 1e300 ? "≈ 10^" + Math.round(n * Math.log10(2)).toLocaleString("en") : v < 1e6 ? Math.round(v).toLocaleString("en") : v.toExponential(2)}</td><td>${fmtT(v)}</td></tr>`; }).join("");
    }
    el.querySelectorAll("input,select").forEach((i) => (i.oninput = render));
    render();
  };

  /* -------------------------------------------- edit distance DP table */
  W.editdist = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Dynamic programming: edit distance</b></div>
      <div class="w-row">from <input class="ed-a" type="text" size="10" value="${esc(a.a || "kitten")}"> to <input class="ed-b" type="text" size="10" value="${esc(a.b || "sitting")}">
      <button class="cbtn ed-step">Fill next cell ▶</button><button class="cbtn ed-row">Fill row</button><button class="cbtn ed-all">Fill all</button><button class="cbtn ed-reset">⏮</button></div>
      <div class="ed-wrap"><table class="ed-tab"></table></div><div class="ed-msg small"></div>
      <p class="muted small">D[i][j] = edits to turn the first i letters of the top word into the first j letters of the other. Each cell needs only its three neighbours: ↖ (replace or match), ↑ (delete), ← (insert).</p>`;
    let A, B, D, k, cur;
    const tab = el.querySelector(".ed-tab"), msg = el.querySelector(".ed-msg");
  
  function init() {
      A = el.querySelector(".ed-a").value.slice(0, 12); B = el.querySelector(".ed-b").value.slice(0, 12);
      D = Array.from({ length: A.length + 1 }, (_, i) => Array.from({ length: B.length + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : null)));
      k = 0; cur = null; draw("Row 0 and column 0 are filled: turning a prefix into the empty string (or back) costs its length.");
    }
    const cells = () => A.length * B.length;
    function fillOne() {
      if (k >= cells()) return false;
      const i = Math.floor(k / B.length) + 1, j = (k % B.length) + 1; k++;
      const same = A[i - 1] === B[j - 1], d = D[i - 1][j - 1] + (same ? 0 : 1), up = D[i - 1][j] + 1, lf = D[i][j - 1] + 1;
      D[i][j] = Math.min(d, up, lf); cur = [i, j];
      msg.innerHTML = `D[${i}][${j}]: '${esc(A[i - 1])}' vs '${esc(B[j - 1])}' — ↖ ${D[i - 1][j - 1]}${same ? " + 0 (match)" : " + 1 (replace)"} = ${d}, ↑ ${D[i - 1][j]} + 1 = ${up}, ← ${D[i][j - 1]} + 1 = ${lf} → <b>${D[i][j]}</b>`;
      return true;
    }
    function path() { const P = new Set(); if (k < cells()) return P; let i = A.length, j = B.length; P.add(i + "," + j);
      while (i > 0 || j > 0) { if (i > 0 && j > 0 && D[i][j] === D[i - 1][j - 1] + (A[i - 1] === B[j - 1] ? 0 : 1)) { i--; j--; } else if (i > 0 && D[i][j] === D[i - 1][j] + 1) i--; else j--; P.add(i + "," + j); } return P; }
    function draw(text) {
      const P = path();
      let h = `<tr><th></th><th>ε</th>${[...B].map((c) => `<th>${esc(c)}</th>`).join("")}</tr>`;
      for (let i = 0; i <= A.length; i++) {
        h += `<tr><th>${i ? esc(A[i - 1]) : "ε"}</th>`;
        for (let j = 0; j <= B.length; j++) {
          let cls = D[i][j] === null ? "empty" : "";
          if (cur && cur[0] === i && cur[1] === j) cls += " cur";
          else if (cur && ((cur[0] - 1 === i && cur[1] - 1 === j) || (cur[0] - 1 === i && cur[1] === j) || (cur[0] === i && cur[1] - 1 === j))) cls += " dep";
          if (P.has(i + "," + j)) cls += " path";
          h += `<td class="${cls}">${D[i][j] === null ? "" : D[i][j]}</td>`;
        }
        h += "</tr>";
      }
      tab.innerHTML = h;
      if (text) msg.innerHTML = text;
      if (k >= cells() && A.length && B.length) msg.innerHTML += `<br><b>Edit distance = ${D[A.length][B.length]}</b>. The highlighted path from the bottom-right corner traces one optimal sequence of edits.`;
    }
    el.querySelector(".ed-step").onclick = () => { fillOne(); draw(); };
    el.querySelector(".ed-row").onclick = () => { const r = Math.floor(k / Math.max(1, B.length)); while (k < cells() && Math.floor(k / B.length) === r) fillOne(); draw(); };
    el.querySelector(".ed-all").onclick = () => { while (fillOne()); cur = null; draw(); };
    el.querySelector(".ed-reset").onclick = init;
    el.querySelectorAll("input").forEach((i) => (i.oninput = init));
    init();
  };


  /* -------------------------------------------- CUDA: grid / block / thread map */
  W.threadmap = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Grids, blocks, warps and threads</b></div>
      <div class="w-row">mode <select class="tm-mode"><option value="1">1-D</option><option value="2"${a.mode === "2" ? " selected" : ""}>2-D</option></select>
      <span class="tm-1d">n <input class="tm-n" type="number" value="${a.n || 40}" min="1" max="600" style="width:64px"> blockDim.x <select class="tm-bx">${[8, 16, 32, 64, 128].map((b) => `<option${b == (a.block || 16) ? " selected" : ""}>${b}</option>`).join("")}</select></span>
      <span class="tm-2d">width <input class="tm-w" type="number" value="20" min="1" max="64" style="width:52px"> height <input class="tm-h" type="number" value="10" min="1" max="40" style="width:52px">
      block <select class="tm-b2">${["8x4", "8x8", "16x4", "16x8", "32x2"].map((b) => `<option${b === "8x4" ? " selected" : ""}>${b}</option>`).join("")}</select></span></div>
      <div class="tm-grid"></div><div class="w-read tm-read"></div>
      <p class="muted small">Each square is one thread; colour = block, darker stripes = warps of 32 threads. Hover a thread to see its built-in variables. Hatched threads are launched but fail the bounds check, so they do nothing.</p>`;
    const g = el.querySelector(".tm-grid"), rd = el.querySelector(".tm-read");
    const pal = ["#4c8bf5", "#f2a93b", "#3fb57a", "#d9534f", "#8e6bd8", "#21a6b8", "#e36fb0", "#8a9a5b"];
    function render() {
      const mode = el.querySelector(".tm-mode").value;
      el.querySelector(".tm-1d").style.display = mode === "1" ? "" : "none";
      el.querySelector(".tm-2d").style.display = mode === "2" ? "" : "none";
      let h = "";
      if (mode === "1") {
        const n = Math.max(1, Math.min(600, +el.querySelector(".tm-n").value || 1)), bx = +el.querySelector(".tm-bx").value;
        const blocks = Math.ceil(n / bx);
        h += `<div class="tm-cap">gridDim.x = ⌈${n} / ${bx}⌉ = <b>${blocks}</b> blocks × ${bx} threads = ${blocks * bx} threads for ${n} elements</div><div class="tm-row1">`;
        for (let b = 0; b < blocks; b++) {
          h += `<div class="tm-block" style="border-color:${pal[b % 8]}"><div class="tm-bl">block ${b}</div><div class="tm-cells">`;
          for (let t = 0; t < bx; t++) {
            const i = b * bx + t, idle = i >= n, warp = Math.floor(t / 32);
            h += `<span class="tm-t${idle ? " idle" : ""}" style="background:${pal[b % 8]};opacity:${warp % 2 ? 0.7 : 1}" data-i="b=${b} t=${t} i=${i} w=${warp} n=${n}"></span>`;
          }
          h += "</div></div>";
        }
        h += "</div>";
      } else {
        const W2 = +el.querySelector(".tm-w").value || 1, H2 = +el.querySelector(".tm-h").value || 1;
        const [bx, by] = el.querySelector(".tm-b2").value.split("x").map(Number);
        const gx = Math.ceil(W2 / bx), gy = Math.ceil(H2 / by);
        h += `<div class="tm-cap">dim3 block(${bx}, ${by}); dim3 grid(⌈${W2}/${bx}⌉, ⌈${H2}/${by}⌉) = (<b>${gx}, ${gy}</b>)</div><table class="tm-2dt">`;
        for (let y = 0; y < gy * by; y++) {
          h += "<tr>";
          for (let x = 0; x < gx * bx; x++) {
            const bxi = Math.floor(x / bx), byi = Math.floor(y / by), tx = x % bx, ty = y % by, lin = ty * bx + tx, warp = Math.floor(lin / 32);
            const idle = x >= W2 || y >= H2, b = byi * gx + bxi;
            h += `<td class="tm-t${idle ? " idle" : ""}" style="background:${pal[b % 8]};opacity:${warp % 2 ? 0.7 : 1}" data-i="2d ${bxi} ${byi} ${tx} ${ty} ${x} ${y} ${warp} ${W2} ${H2}"></td>`;
          }
          h += "</tr>";
        }
        h += "</table>";
      }
      g.innerHTML = h;
      g.querySelectorAll(".tm-t").forEach((c) => (c.onmouseenter = () => {
        const d = c.dataset.i;
        if (d.startsWith("2d")) {
          const [, bx2, by2, tx, ty, x, y, w, W3, H3] = d.split(" ");
          rd.innerHTML = `<code>blockIdx = (${bx2}, ${by2})</code> · <code>threadIdx = (${tx}, ${ty})</code> · column <code>x = blockIdx.x*blockDim.x + threadIdx.x = ${x}</code>, row <code>y = ${y}</code> · warp ${w} of its block · ${+x < +W3 && +y < +H3 ? `element <code>[${y}][${x}]</code>, linear index <code>y*width + x = ${+y * +W3 + +x}</code>` : "<b>outside the image: idle</b>"}`;
        } else {
          const o = Object.fromEntries(d.split(" ").map((kv) => kv.split("=")));
          rd.innerHTML = `<code>blockIdx.x = ${o.b}</code> · <code>threadIdx.x = ${o.t}</code> · <code>i = blockIdx.x*blockDim.x + threadIdx.x = ${o.i}</code> · warp ${o.w} of its block · ${+o.i < +o.n ? "processes element " + o.i : "<b>i ≥ n: fails <code>if (i &lt; n)</code>, does nothing</b>"}`;
        }
      }));
    }
    el.querySelectorAll("input,select").forEach((i) => (i.oninput = render));
    render();
  };

  /* -------------------------------------------- CUDA: global-memory coalescing */
  W.coalesce = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Coalescing: which 32-byte sectors does one warp touch?</b></div>
      <div class="w-row">access <select class="co-p">
        <option value="seq">a[i]  (consecutive)</option><option value="off">a[i + offset]</option><option value="str">a[i * stride]</option>
        <option value="aos">AoS: p[i].x (struct of 3 floats)</option><option value="soa">SoA: x[i]</option><option value="rnd">a[random]</option><option value="bc">a[0]  (broadcast)</option></select>
      element <select class="co-e"><option value="4">4 B (float)</option><option value="8">8 B (double)</option><option value="16">16 B (float4)</option></select>
      <span class="co-k">k <input class="co-kv" type="number" value="2" min="1" max="64" style="width:52px"></span></div>
      <svg class="co-svg" viewBox="0 0 680 190" width="100%"></svg><div class="w-read co-out"></div>
      <p class="muted small">The memory system moves data in 32-byte sectors (four per 128-byte cache line). A warp's request is served by every distinct sector its 32 addresses fall in; efficiency = bytes used ÷ bytes moved.</p>`;
    const svg = el.querySelector(".co-svg"), out = el.querySelector(".co-out");
    function render() {
      const p = el.querySelector(".co-p").value, es = +el.querySelector(".co-e").value, k = Math.max(1, +el.querySelector(".co-kv").value || 1);
      el.querySelector(".co-k").style.display = (p === "off" || p === "str") ? "" : "none";
      let seed = 7; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
      const addr = [];
      for (let t = 0; t < 32; t++) {
        let idx;
        if (p === "seq" || p === "soa") idx = t; else if (p === "off") idx = t + k; else if (p === "str") idx = t * k;
        else if (p === "aos") idx = t * 3; else if (p === "bc") idx = 0; else idx = Math.floor(rnd() * 512);
        addr.push(idx * es);
      }
      const sectors = new Set(addr.flatMap((b) => { const s = []; for (let x = Math.floor(b / 32); x <= Math.floor((b + es - 1) / 32); x++) s.push(x); return s; }));
      const lines = new Set([...sectors].map((s) => Math.floor(s / 4)));
      const used = new Set(addr.flatMap((b) => Array.from({ length: es }, (_, i) => b + i))).size;
      const moved = sectors.size * 32;
      const maxB = Math.max(...addr) + es, span = Math.max(256, Math.ceil(maxB / 128) * 128), shown = Math.min(span, 2048);
      const X = (b) => 20 + (b / shown) * 640;
      let h = "";
      for (let t = 0; t < 32; t++) h += `<rect x="${20 + t * 20}" y="8" width="17" height="17" rx="3" fill="#4c8bf5"/><text x="${28.5 + t * 20}" y="20" font-size="8" text-anchor="middle" fill="#fff">${t}</text>`;
      h += `<text x="20" y="40" font-size="10" fill="currentColor" opacity=".6">warp lanes 0–31 ↓ addresses</text>`;
      for (let s = 0; s * 32 < shown; s++) {
        const on = sectors.has(s);
        h += `<rect x="${X(s * 32)}" y="120" width="${640 * 32 / shown - 1}" height="34" fill="${on ? "#f2a93b" : "none"}" fill-opacity="${on ? 0.35 : 0}" stroke="currentColor" stroke-opacity="${s % 4 === 0 ? 0.6 : 0.2}"/>`;
      }
      for (let l = 0; l * 128 <= shown; l++) h += `<text x="${X(l * 128) + 2}" y="168" font-size="9" fill="currentColor" opacity=".55">${l * 128}</text>`;
      addr.forEach((b, t) => { if (b < shown) h += `<line x1="${28.5 + t * 20}" y1="26" x2="${X(b) + 640 * es / shown / 2}" y2="120" stroke="#4c8bf5" stroke-opacity=".45"/><rect x="${X(b)}" y="124" width="${Math.max(1.5, 640 * es / shown - 1)}" height="26" fill="#4c8bf5"/>`; });
      h += `<text x="20" y="184" font-size="10" fill="currentColor" opacity=".6">byte address (sector boundaries every 32 B, lines every 128 B)${maxB > shown ? " — showing the first " + shown + " B" : ""}</text>`;
      svg.innerHTML = h;
      const eff = Math.min(100, 100 * used / moved);
      out.innerHTML = `${sectors.size} sector${sectors.size > 1 ? "s" : ""} (${lines.size} cache line${lines.size > 1 ? "s" : ""}) → <b>${moved} bytes moved</b> for ${used} bytes used: efficiency <b style="color:${eff > 90 ? "var(--good)" : eff > 40 ? "var(--warn)" : "var(--bad)"}">${eff.toFixed(0)}%</b>.` +
        ({ seq: " Perfect: 32 consecutive elements map to the fewest possible sectors.", off: " A misaligned start costs at most one extra sector: still good.", str: k > 1 ? ` Stride ${k} wastes ${(100 - eff).toFixed(0)}% of the bandwidth.` : "", aos: " Reading one field of an array of structs drags the other fields along: use a structure of arrays.", soa: " Structure of arrays: each field is contiguous, so this is fully coalesced.", rnd: " Random gathers touch almost one sector per thread.", bc: " All lanes read the same word: one sector, broadcast to the warp." }[p] || "");
    }
    el.querySelectorAll("input,select").forEach((i) => (i.oninput = render));
    render();
  };

  /* -------------------------------------------- CUDA: shared-memory bank conflicts */
  W.banks = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Shared-memory banks and conflicts</b></div>
      <div class="w-row">access <select class="bk-p"><option value="row">tile[ty][tx]  (row)</option><option value="col" selected>tile[tx][ty]  (column)</option><option value="str">s[tx * stride]</option><option value="bc">s[0]  (broadcast)</option></select>
      tile width <select class="bk-w"><option>32</option><option>16</option><option>64</option></select>
      <label><input type="checkbox" class="bk-pad"> pad +1 column</label>
      <span class="bk-s">stride <input class="bk-sv" type="number" value="2" min="1" max="64" style="width:52px"></span>
      element <select class="bk-e"><option value="4">4 B</option><option value="8">8 B</option></select></div>
      <div class="bk-grid"></div><div class="w-read bk-out"></div>
      <p class="muted small">Shared memory has 32 banks, each 4 bytes wide; word <i>w</i> lives in bank <i>w</i> mod 32. Lanes of a warp hitting <i>different words in the same bank</i> are serialised; the same word is broadcast for free.</p>`;
    const grid = el.querySelector(".bk-grid"), out = el.querySelector(".bk-out");
    function render() {
      const p = el.querySelector(".bk-p").value, W2 = +el.querySelector(".bk-w").value, pad = el.querySelector(".bk-pad").checked;
      const st = Math.max(1, +el.querySelector(".bk-sv").value || 1), es = +el.querySelector(".bk-e").value;
      el.querySelector(".bk-s").style.display = p === "str" ? "" : "none";
      const pitch = W2 + (pad ? 1 : 0);
      const words = [];
      for (let t = 0; t < 32; t++) {
        let e;
        if (p === "row") e = 0 * pitch + t; else if (p === "col") e = t * pitch + 0; else if (p === "str") e = t * st; else e = 0;
        const w0 = e * es / 4; words.push(Array.from({ length: es / 4 }, (_, i) => w0 + i));
      }
      const perBank = Array.from({ length: 32 }, () => new Set());
      words.forEach((ws) => ws.forEach((w) => perBank[w % 32].add(w)));
      const degree = Math.max(...perBank.map((s) => s.size)) * (es === 8 ? 0.5 : 1);
      let h = '<div class="bk-banks">';
      for (let b = 0; b < 32; b++) {
        const lanes = words.map((ws, t) => ws.some((w) => w % 32 === b) ? t : -1).filter((t) => t >= 0);
        const n = perBank[b].size;
        h += `<div class="bk-bank${n > 1 ? " conf" : ""}" title="bank ${b}: lanes ${lanes.join(", ") || "none"}; distinct words ${[...perBank[b]].join(", ") || "-"}"><div class="bk-n">${b}</div><div class="bk-bar" style="height:${Math.min(64, n * 8)}px"></div><div class="bk-c">${n || ""}</div></div>`;
      }
      h += "</div>";
      grid.innerHTML = h;
      const d = Math.max(1, Math.round(Math.max(...perBank.map((s) => s.size)) / (es === 8 ? 2 : 1)));
      out.innerHTML = `Worst bank holds <b>${Math.max(...perBank.map((s) => s.size))}</b> distinct word(s) → <b>${d === 1 ? "no conflict" : d + "-way conflict"}</b>: the access takes about ${d} shared-memory cycle${d > 1 ? "s" : ""} instead of 1.` +
        (p === "col" && !pad && W2 % 32 === 0 ? " Every element of a column lies in the same bank. Tick <i>pad +1 column</i> to fix it." : "") +
        (p === "col" && pad ? " Padding shifts each row by one bank, so a column spreads over all 32 banks." : "");
    }
    el.querySelectorAll("input,select").forEach((i) => (i.oninput = render));
    render();
  };

  /* -------------------------------------------- CUDA: occupancy calculator */
  W.occupancy = (el, a) => {
    const GPUS = { "sm_75 (T4, RTX 20xx)": { thr: 1024, blk: 16, reg: 65536, smem: 64, warps: 32, regMax: 255 },
                   "sm_80 (A100)": { thr: 2048, blk: 32, reg: 65536, smem: 164, warps: 64, regMax: 255 },
                   "sm_86 (RTX 30xx, A10)": { thr: 1536, blk: 16, reg: 65536, smem: 100, warps: 48, regMax: 255 },
                   "sm_89 (RTX 40xx, L4)": { thr: 1536, blk: 24, reg: 65536, smem: 100, warps: 48, regMax: 255 },
                   "sm_90 (H100)": { thr: 2048, blk: 32, reg: 65536, smem: 228, warps: 64, regMax: 255 } };
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Occupancy calculator</b></div>
      <div class="w-row">GPU <select class="oc-g">${Object.keys(GPUS).map((k) => `<option${k.startsWith("sm_80") ? " selected" : ""}>${k}</option>`).join("")}</select></div>
      <div class="w-row">threads/block <input class="oc-t" type="range" min="32" max="1024" step="32" value="${a.threads || 256}"> <b class="oc-tv"></b>
      registers/thread <input class="oc-r" type="range" min="16" max="255" value="${a.regs || 32}"> <b class="oc-rv"></b>
      shared mem/block <input class="oc-s" type="range" min="0" max="160" value="${a.smem || 0}"> <b class="oc-sv"></b> KiB</div>
      <div class="oc-bars"></div><div class="w-read oc-out"></div>
      <p class="muted small">Occupancy = active warps per SM ÷ maximum warps per SM. Each resource caps how many blocks fit on one SM at once; the smallest cap wins. Registers are allocated per warp in units of 256 (so 32 regs × 32 threads = 1024 per warp).</p>`;
    function render() {
      const G = GPUS[el.querySelector(".oc-g").value];
      const T = +el.querySelector(".oc-t").value, R = +el.querySelector(".oc-r").value, S = +el.querySelector(".oc-s").value;
      el.querySelector(".oc-tv").textContent = T; el.querySelector(".oc-rv").textContent = R; el.querySelector(".oc-sv").textContent = S;
      const warpsPerBlock = Math.ceil(T / 32);
      const regsPerWarp = Math.ceil(R * 32 / 256) * 256;
      const lim = {
        "threads per SM": Math.floor(G.thr / T),
        "blocks per SM": G.blk,
        "registers": Math.floor(G.reg / (regsPerWarp * warpsPerBlock)),
        "shared memory": S > 0 ? Math.floor(G.smem / (S + 1)) : Infinity,
      };
      if (R > G.regMax) lim["registers"] = 0;
      const blocks = Math.max(0, Math.min(...Object.values(lim)));
      const occ = Math.min(1, blocks * warpsPerBlock / G.warps);
      const minK = Object.entries(lim).filter(([, v]) => v === blocks).map(([k]) => k);
      el.querySelector(".oc-bars").innerHTML = Object.entries(lim).map(([k, v]) => {
        const shownV = v === Infinity ? "∞" : v; const w = v === Infinity ? 100 : Math.min(100, 100 * v / G.blk);
        return `<div class="oc-bar"><span>${k}</span><div><i style="width:${w}%;background:${minK.includes(k) ? "var(--bad)" : "var(--accent)"}"></i></div><b>${shownV} blocks</b></div>`;
      }).join("");
      el.querySelector(".oc-out").innerHTML = blocks === 0 ? "<b style='color:var(--bad)'>This configuration cannot launch</b> (a single block needs more than one SM provides)." :
        `<b>${blocks}</b> blocks × ${warpsPerBlock} warps = <b>${blocks * warpsPerBlock}</b> of ${G.warps} warps per SM → occupancy <b>${(occ * 100).toFixed(0)}%</b>. Limited by: <b>${minK.join(", ")}</b>.`;
    }
    el.querySelectorAll("input,select").forEach((i) => (i.oninput = render));
    render();
  };

  /* -------------------------------------------- CUDA: roofline model */
  W.roofline = (el, a) => {
    const GPUS = { "A100 (FP32)": [19.5, 1555], "H100 SXM (FP32)": [67, 3350], "RTX 4090 (FP32)": [82.6, 1008], "T4 (FP32)": [8.1, 320], "A100 (FP64)": [9.7, 1555] };
    const KERNELS = [["vector add  c=a+b", 1 / 12], ["SAXPY  y=ax+y", 2 / 12], ["reduction (sum)", 1 / 4], ["5-point stencil", 6 / 8], ["naive matmul N=1024", 0.25], ["tiled matmul (TILE=32)", 8], ["register-blocked matmul", 40], ["N-body (all pairs)", 200]];
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>The roofline model</b></div>
      <div class="w-row">GPU <select class="rf-g">${Object.keys(GPUS).map((k) => `<option>${k}</option>`).join("")}</select>
      kernel <select class="rf-k">${KERNELS.map(([n], i) => `<option value="${i}"${i === 0 ? " selected" : ""}>${n}</option>`).join("")}</select>
      or intensity <input class="rf-i" type="number" step="0.01" min="0.01" value="${KERNELS[0][1].toFixed(3)}" style="width:72px"> FLOP/byte</div>
      <svg class="rf-svg" viewBox="0 0 640 270" width="100%"></svg><div class="w-read rf-out"></div>
      <p class="muted small">Attainable performance = min(peak FLOP/s, bandwidth × arithmetic intensity). Left of the ridge point a kernel is <b>memory-bound</b>; right of it, <b>compute-bound</b>. Both axes are logarithmic.</p>`;
    const svg = el.querySelector(".rf-svg"), out = el.querySelector(".rf-out"), ki = el.querySelector(".rf-k"), ii = el.querySelector(".rf-i");
    function render() {
      const [peak, bw] = GPUS[el.querySelector(".rf-g").value];
      const I = Math.max(0.01, +ii.value || 0.01);
      const lx = (x) => 50 + (Math.log10(x) + 2) / 5 * 570, ly = (y) => 240 - (Math.log10(y) + 1) / 4 * 225;   // x: 0.01..1000, y: 0.1..1000 TFLOP/s
      let h = "";
      for (let e = -2; e <= 3; e++) h += `<line x1="${lx(10 ** e)}" y1="15" x2="${lx(10 ** e)}" y2="240" stroke="currentColor" opacity=".1"/><text x="${lx(10 ** e)}" y="255" font-size="10" text-anchor="middle" fill="currentColor" opacity=".6">${10 ** e}</text>`;
      for (let e = -1; e <= 3; e++) h += `<line x1="50" y1="${ly(10 ** e)}" x2="620" y2="${ly(10 ** e)}" stroke="currentColor" opacity=".1"/><text x="45" y="${ly(10 ** e) + 3}" font-size="10" text-anchor="end" fill="currentColor" opacity=".6">${10 ** e}</text>`;
      const ridge = peak * 1000 / bw;
      const xs = [0.01, ridge, 1000];
      h += `<path d="M${lx(0.01)},${ly(Math.max(0.1, bw * 0.01 / 1000))} L${lx(ridge)},${ly(peak)} L${lx(1000)},${ly(peak)}" stroke="var(--accent)" stroke-width="3" fill="none"/>`;
      h += `<text x="${lx(ridge)}" y="${ly(peak) - 8}" font-size="10" text-anchor="middle" fill="currentColor">ridge ${ridge.toFixed(1)} FLOP/B</text>`;
      KERNELS.forEach(([n, ai], i) => { const p = Math.min(peak, bw * ai / 1000); h += `<circle cx="${lx(ai)}" cy="${ly(Math.max(0.1, p))}" r="${i == ki.value ? 7 : 4}" fill="${i == ki.value ? "#f2a93b" : "#999"}" opacity="${i == ki.value ? 1 : 0.6}"><title>${n}</title></circle>`; });
      const att = Math.min(peak, bw * I / 1000);
      h += `<circle cx="${lx(I)}" cy="${ly(Math.max(0.1, att))}" r="6" fill="none" stroke="#d9534f" stroke-width="2.5"/>`;
      h += `<text x="335" y="268" font-size="10" text-anchor="middle" fill="currentColor" opacity=".7">arithmetic intensity (FLOP / byte of DRAM traffic)</text><text x="12" y="130" font-size="10" fill="currentColor" opacity=".7" transform="rotate(-90 12 130)" text-anchor="middle">TFLOP/s</text>`;
      svg.innerHTML = h;
      out.innerHTML = `At ${I.toFixed(3)} FLOP/byte the ceiling is <b>${att >= 1 ? att.toFixed(1) : att.toFixed(3)} TFLOP/s</b> (${(100 * att / peak).toFixed(1)}% of peak). ` +
        (I < ridge ? `<b>Memory-bound</b>: only more reuse (higher intensity) or less traffic can make it faster; more FLOP/s won't help.` : `<b>Compute-bound</b>: now instruction throughput (FMA, tensor cores) is the limit.`);
    }
    ki.oninput = () => { ii.value = KERNELS[+ki.value][1].toFixed(3); render(); };
    ii.oninput = render; el.querySelector(".rf-g").oninput = render;
    render();
  };

  /* -------------------------------------------- CUDA: parallel reduction tree */
  W.reducetree = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Tree reduction in shared memory</b></div>
      <div class="w-row">scheme <select class="rt-s"><option value="int">interleaved: if (t % (2·s) == 0) s[t] += s[t+s]</option><option value="seq">sequential: if (t &lt; s) s[t] += s[t+s]</option></select>
      <button class="cbtn rt-prev">◀</button><button class="cbtn run rt-next">Step ▶</button><button class="cbtn rt-reset">⏮</button></div>
      <svg class="rt-svg" viewBox="0 0 660 120" width="100%"></svg><div class="w-read rt-out"></div>
      <p class="muted small">16 elements, one per thread, with 8-thread "warps" (shown as two groups) to make divergence visible. Green = active thread this step, grey = idle. A warp is divergent if it has both.</p>`;
    let step = 0;
    const N = 16, WS = 8;
    function state(k, scheme) {
      let v = Array.from({ length: N }, (_, i) => ((i * 7) % 5) + 1);
      let actives = [];
      for (let st = 0, s = scheme === "int" ? 1 : N / 2; st < k; st++) {
        const act = [];
        const nv = v.slice();
        for (let t = 0; t < N; t++) {
          if (scheme === "int" ? (t % (2 * s) === 0) : (t < s)) { nv[t] = v[t] + v[t + s]; act.push(t); }
        }
        v = nv; actives = act;
        s = scheme === "int" ? s * 2 : s / 2;
      }
      return { v, actives };
    }
    function render() {
      const scheme = el.querySelector(".rt-s").value;
      step = Math.max(0, Math.min(4, step));
      const { v, actives } = state(step, scheme);
      let h = "";
      for (let t = 0; t < N; t++) {
        const x = 20 + t * 39 + (t >= WS ? 12 : 0);
        const on = actives.includes(t);
        h += `<rect x="${x}" y="40" width="34" height="34" rx="5" fill="${step === 0 ? "#4c8bf5" : on ? "#3fb57a" : "#bbb"}" opacity="${step === 0 || on ? 1 : 0.5}"/><text x="${x + 17}" y="62" text-anchor="middle" font-size="13" fill="#fff" font-weight="700">${v[t]}</text><text x="${x + 17}" y="90" text-anchor="middle" font-size="9" fill="currentColor" opacity=".6">t${t}</text>`;
      }
      h += `<text x="20" y="25" font-size="11" fill="currentColor" opacity=".7">warp 0</text><text x="${20 + 8 * 39 + 12}" y="25" font-size="11" fill="currentColor" opacity=".7">warp 1</text>`;
      svg.innerHTML = h;
      const div = [0, 1].filter((w) => { const a2 = actives.filter((t) => Math.floor(t / WS) === w).length; return a2 > 0 && a2 < WS; });
      const busy = [0, 1].filter((w) => actives.some((t) => Math.floor(t / WS) === w));
      out.innerHTML = step === 0 ? "Initial values: one per thread. Press Step." :
        `Step ${step}: ${actives.length} active threads in ${busy.length} warp(s); divergent warps: <b>${div.length ? div.join(", ") : "none"}</b>.` +
        (step === 4 ? ` Result s[0] = <b>${v[0]}</b>.` : "") +
        (scheme === "int" ? " Interleaved addressing keeps every warp busy but mostly idle (divergent), and its strided indices cause bank conflicts." : " Sequential addressing packs the active threads together: whole warps retire early instead of diverging.");
    }
    el.querySelector(".rt-next").onclick = () => { step++; render(); };
    el.querySelector(".rt-prev").onclick = () => { step--; render(); };
    el.querySelector(".rt-reset").onclick = () => { step = 0; render(); };
    el.querySelector(".rt-s").oninput = () => { step = 0; render(); };
    render();
  };

  /* -------------------------------------------- cache simulator for 2D traversal */
  W.cachesim = (el, a) => {
    const R = +(a.rows || 8), C = +(a.cols || 16);
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Cache simulator: traversal order vs. cache hits</b></div>
      <div class="w-row">order <select class="cs-ord"><option value="row">row by row: a[i][j], j inner</option><option value="col">column by column: a[i][j], i inner</option><option value="blk">blocked 4×4 tiles</option></select>
      cache line <select class="cs-line"><option value="4">16 B (4 ints)</option><option value="8">32 B (8 ints)</option><option value="16" selected>64 B (16 ints)</option></select>
      cache holds <select class="cs-cap"><option>2</option><option selected>4</option><option>8</option></select> lines (LRU)</div>
      <div class="w-row"><button class="cbtn cs-reset">⏮</button><button class="cbtn cs-step">Step ▶</button><button class="cbtn cs-play">▶ Play</button><button class="cbtn cs-all">Run all</button> <span class="cs-stat small"></span></div>
      <div class="cs-grid" style="grid-template-columns:repeat(${C},1fr)"></div>
      <div class="cs-cache small"></div>
      <p class="muted small">int a[${R}][${C}] in row-major order: each tint band is one cache line. A <b class="t-bad">miss</b> loads the whole line from memory (~100 ns); later accesses to the same line are <b class="t-good">hits</b> (~1 ns) — until the line is evicted.</p>`;
    let order = [], k = 0, cache = [], hits = 0, misses = 0, state = [], timer = null;
    const grid = el.querySelector(".cs-grid"), stat = el.querySelector(".cs-stat"), cv = el.querySelector(".cs-cache");
    const L = () => +el.querySelector(".cs-line").value, CAP = () => +el.querySelector(".cs-cap").value;
    function build() {
      const o = el.querySelector(".cs-ord").value; order = [];
      if (o === "row") { for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) order.push(i * C + j); }
      else if (o === "col") { for (let j = 0; j < C; j++) for (let i = 0; i < R; i++) order.push(i * C + j); }
      else { for (let bi = 0; bi < R; bi += 4) for (let bj = 0; bj < C; bj += 4) for (let i = bi; i < bi + 4; i++) for (let j = bj; j < bj + 4; j++) order.push(i * C + j); }
      k = 0; cache = []; hits = 0; misses = 0; state = new Array(R * C).fill(""); draw(-1);
    }
    function access() {
      if (k >= order.length) { stop(); return; }
      const idx = order[k++], line = Math.floor(idx / L()), pos = cache.indexOf(line);
      if (pos >= 0) { hits++; cache.splice(pos, 1); cache.push(line); state[idx] = "hit"; }
      else { misses++; cache.push(line); if (cache.length > CAP()) cache.shift(); state[idx] = "miss"; }
      draw(idx);
    }
    function draw(cur) {
      let h = "";
      for (let idx = 0; idx < R * C; idx++) {
        const line = Math.floor(idx / L()), cached = cache.includes(line);
        h += `<div class="cs-c b${line % 2} ${state[idx]} ${cached ? "in" : ""} ${idx === cur ? "cur" : ""}" title="a[${Math.floor(idx / C)}][${idx % C}] · line ${line}"></div>`;
      }
      grid.innerHTML = h;
      const tot = hits + misses;
      stat.innerHTML = `accesses ${tot}/${order.length} · <b class="t-good">hits ${hits}</b> · <b class="t-bad">misses ${misses}</b>${tot ? ` · hit rate ${(100 * hits / tot).toFixed(0)}%` : ""}`;
      cv.innerHTML = "cache (most recently used last): " + (cache.length ? cache.map((l) => `<span class="cs-line">line ${l}: a[${Math.floor(l * L() / C)}][${(l * L()) % C}…${(l * L()) % C + L() - 1}]</span>`).join(" ") : "<i>empty</i>");
    }
    function stop() { if (timer) clearInterval(timer); timer = null; el.querySelector(".cs-play").textContent = "▶ Play"; }
    el.querySelector(".cs-step").onclick = () => { stop(); access(); };
    el.querySelector(".cs-play").onclick = () => { if (timer) { stop(); return; } if (k >= order.length) build(); el.querySelector(".cs-play").textContent = "⏸ Pause"; timer = setInterval(access, 70); };
    el.querySelector(".cs-all").onclick = () => { stop(); while (k < order.length) access(); };
    el.querySelector(".cs-reset").onclick = () => { stop(); build(); };
    el.querySelectorAll("select").forEach((x) => (x.onchange = () => { stop(); build(); }));
    build();
  };


  /* -------------------------------------------- Amdahl's law */
  W.amdahl = (el, a) => {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Widget</span><b>Amdahl's law: how much can threads help?</b></div>
      <div class="w-row">parallel fraction p <input class="am-p" type="range" min="0" max="100" value="${+(a.p || 90)}"> <b class="am-pv"></b>
      threads N <input class="am-n" type="range" min="1" max="64" value="${+(a.n || 8)}"> <b class="am-nv"></b></div>
      <svg class="am-svg" viewBox="0 0 640 250" width="640"></svg><div class="am-out small"></div>
      <p class="muted small">speedup(N) = 1 / ((1 − p) + p / N). The serial part (1 − p) never gets faster, so the speedup can never exceed 1 / (1 − p) — 10× for p = 90%, however many cores you add.</p>`;
    const svg = el.querySelector(".am-svg"), out = el.querySelector(".am-out");
    const sp = (p, n) => 1 / ((1 - p) + p / n);
    function render() {
      const p = +el.querySelector(".am-p").value / 100, N = +el.querySelector(".am-n").value;
      el.querySelector(".am-pv").textContent = Math.round(p * 100) + "%"; el.querySelector(".am-nv").textContent = N;
      const X = (n) => 40 + (n - 1) / 63 * 560, Y = (s) => 230 - (s - 1) / 39 * 210;
      let h = `<line x1="40" y1="230" x2="600" y2="230" stroke="currentColor" opacity=".3"/><line x1="40" y1="20" x2="40" y2="230" stroke="currentColor" opacity=".3"/>`;
      for (const t of [1, 10, 20, 30, 40]) h += `<text x="34" y="${Y(t) + 4}" text-anchor="end" font-size="10" fill="currentColor" opacity=".6">${t}×</text>`;
      for (const t of [1, 16, 32, 48, 64]) h += `<text x="${X(t)}" y="245" text-anchor="middle" font-size="10" fill="currentColor" opacity=".6">${t}</text>`;
      h += `<path d="M${X(1)},${Y(1)} L${X(40)},${Y(40)}" stroke="currentColor" opacity=".25" stroke-dasharray="4 4" fill="none"/><text x="${X(38)}" y="${Y(40) + 4}" text-anchor="end" font-size="11" fill="currentColor" opacity=".5">ideal (linear)</text>`;
      const curve = (pp, col, w) => { let d = ""; for (let n = 1; n <= 64; n++) d += (d ? "L" : "M") + X(n).toFixed(1) + "," + Y(Math.min(40, sp(pp, n))).toFixed(1); return `<path d="${d}" fill="none" stroke="${col}" stroke-width="${w}"/>`; };
      [[0.5, "#999"], [0.75, "#aaa"], [0.95, "#bbb"], [0.99, "#ccc"]].forEach(([pp, c]) => { h += curve(pp, c, 1.2); h += `<text x="604" y="${Y(Math.min(40, sp(pp, 64))) + 4}" font-size="10" fill="currentColor" opacity=".55">${pp * 100}%</text>`; });
      h += curve(p, "#2856b6", 3);
      h += `<circle cx="${X(N)}" cy="${Y(Math.min(40, sp(p, N)))}" r="6" fill="#f2b632" stroke="#2856b6" stroke-width="2"/>`;
      svg.innerHTML = h;
      out.innerHTML = `With p = ${Math.round(p * 100)}% and N = ${N}: speedup <b>${sp(p, N).toFixed(2)}×</b>, efficiency ${(100 * sp(p, N) / N).toFixed(0)}% per thread. Upper limit with infinitely many threads: <b>${p < 1 ? (1 / (1 - p)).toFixed(1) + "×" : "∞"}</b>.`;
    }
    el.querySelectorAll("input").forEach((i) => (i.oninput = render));
    render();
  };

  function init() {
    document.querySelectorAll(".widget").forEach((el) => {
      const f = W[el.dataset.widget];
      if (!f) { el.innerHTML = '<div class="muted">Unknown widget: ' + esc(el.dataset.widget) + "</div>"; return; }
      try { f(el, args(el.dataset.args)); } catch (e) { console.error("[CM] widget", e); el.innerHTML = '<div class="muted">This widget failed to load.</div>'; }
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
