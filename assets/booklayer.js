/* The book layer: glossary pop-ups, first-reading mode, glossary filter. */
(() => {
  const ROOT = document.body.dataset.root || "";
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const GURL = document.body.dataset.glossary || ROOT + "glossary.html";
  const init = () => {
    let pop = document.getElementById("glpop");
    if (!pop) { pop = document.createElement("div"); pop.id = "glpop"; pop.className = "glpop"; pop.setAttribute("role", "tooltip"); pop.hidden = true; document.body.appendChild(pop); }
    let cur = null;
    const hide = () => { pop.hidden = true; cur = null; };
    const show = (b) => {
      const g = (window.CM_GLOSS || {})[b.dataset.g]; if (!g) return;
      pop.innerHTML = `<b>${esc(g[0])}</b><div>${g[1]}</div><a href="${GURL}#${b.dataset.g}">Open in the glossary</a>`;
      if (window.renderMathInElement === undefined && window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([pop]).catch(() => {});
      pop.hidden = false; cur = b;
      const r = b.getBoundingClientRect(), w = pop.offsetWidth, h = pop.offsetHeight;
      const left = Math.max(10, Math.min(r.left, document.documentElement.clientWidth - w - 10));
      pop.style.left = left + "px"; pop.style.top = (r.bottom + 8 + h < innerHeight ? r.bottom + 8 : Math.max(8, r.top - h - 8)) + "px";
    };
    document.addEventListener("click", (e) => {
      const b = e.target.closest && e.target.closest(".gl");
      if (b) { e.preventDefault(); if (cur === b) hide(); else show(b); } else if (!pop.contains(e.target)) hide();
    });
    addEventListener("scroll", hide, { passive: true });
    addEventListener("keydown", (e) => { if (e.key === "Escape") hide(); });

    // first reading: fold the sections named in the start card
    const card = document.querySelector(".startcard[data-second]");
    if (card) {
      const nums = card.dataset.second.split(" ");
      const text = (h) => { const c = h.cloneNode(true); c.querySelectorAll(".anchor, .headerlink").forEach((a) => a.remove()); return c.textContent.trim(); };
      [...document.querySelectorAll("h2")].forEach((h) => {
        if (!nums.includes(text(h).split(" ")[0])) return;
        const box = document.createElement("div"); box.className = "bl-second"; h.before(box); box.appendChild(h);
        const note = document.createElement("p"); note.className = "bl-second-note";
        note.innerHTML = 'You can leave this section for a second reading. <button type="button" class="gl-open btn ghost small">Show or hide it</button>';
        note.querySelector("button").addEventListener("click", () => box.classList.toggle("open"));
        box.appendChild(note);
        while (box.nextElementSibling && !/^H[12]$/.test(box.nextElementSibling.tagName) && !box.nextElementSibling.matches(".module-done, .prevnext, .bl-second")) box.appendChild(box.nextElementSibling);
      });
      const bar = document.createElement("div"); bar.className = "pathbar";
      bar.innerHTML = '<button type="button" data-p="first">First reading</button><button type="button" data-p="all">Everything</button>';
      card.after(bar);
      const set = (p) => { document.body.classList.toggle("bl-first", p === "first"); bar.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.p === p)); try { localStorage.setItem("bl-path", p); } catch (e) {} };
      bar.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) set(b.dataset.p); });
      let p = "all"; try { p = localStorage.getItem("bl-path") || "all"; } catch (e) {}
      set(p);
      const reveal = () => { const h = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1))); const s = h && h.closest(".bl-second"); if (s) { s.classList.add("open"); h.scrollIntoView(); } };
      addEventListener("hashchange", reveal); reveal();
    }
    const f = document.getElementById("gl-filter");
    if (f) f.addEventListener("input", () => { const q = f.value.trim().toLowerCase(); document.querySelectorAll(".gl-row").forEach((r) => { r.hidden = !!q && !r.dataset.t.includes(q); }); });
  };
  if (document.readyState === "loading") addEventListener("DOMContentLoaded", init); else init();
})();
