"""The book layer of the course: start cards, "Twenty books, one chapter", book map, glossary.

Plain-text sources in content/:
  _books.txt      = key | short name | title | authors | edition | best for | url (optional; "free URL" marks a free book)
                  n | chapter title | sections that teach it          (chapter lines, optional; sections like 3.1 3.4)
  _merge.txt      @ NN            one entry per module
                  plain: / can: / words: / second: / all: / differ:   and   key | what this book adds
  _glossary.txt   term, alias :: definition
  _bookmap.md     introduction of the book-map page

The build stops if a chapter points to a section that doesn't exist, a book is never used, or a module has no entry.
"""
from __future__ import annotations
import html
import json
import re
from pathlib import Path
import markdown

esc = html.escape


def inline(s: str) -> str:
    keep: list[str] = []

    def hide(m):
        keep.append(m.group(0))
        return f"MQ{len(keep) - 1}QM"
    s = re.sub(r"(?<!\\)\$[^$]+\$", hide, s)
    out = markdown.markdown(s, extensions=["attr_list"])
    if out.startswith("<p>") and out.endswith("</p>") and out.count("<p>") == 1:
        out = out[3:-4]
    return re.sub(r"MQ(\d+)QM", lambda m: esc(keep[int(m.group(1))], quote=False), out).replace("\n", " ")


NUMWORD = {15: "Fifteen", 16: "Sixteen", 17: "Seventeen", 18: "Eighteen", 19: "Nineteen", 20: "Twenty", 21: "Twenty-one", 22: "Twenty-two", 50: "Fifty"}


class Layer:
    def __init__(self, content: Path, glob: str = "[0-9][0-9]-*.md", page_url=lambda mid, sid: f"modules/{mid}.html#{sid}", data=None, noun: str = "module"):
        self.content, self.page_url, self.noun = Path(content), page_url, noun
        self.data = Path(data) if data else self.content
        self.books: dict = {}
        self.thing = "books"                       # "! things sources" in _books.txt: books, courses and guides together
        cur = None
        for ln in (self.data / "_books.txt").read_text().splitlines():
            if not ln.strip() or ln.startswith("#"):
                continue
            if ln.startswith("! things "):
                self.thing = ln.split()[2]
                continue
            if ln.startswith("="):
                f = [x.strip() for x in ln[1:].split("|")]
                url = f[6] if len(f) > 6 else ""
                cur = {"key": f[0], "short": f[1], "title": f[2], "by": f[3], "ed": f[4], "best": f[5],
                       "free": url.startswith("free "), "url": url.removeprefix("free ").strip(), "ch": []}
                self.books[f[0]] = cur
            else:
                n, t, refs = [x.strip() for x in ln.split("|")]
                cur["ch"].append((n, t, refs.replace(",", " ").split()))
        self.gloss: dict = {}
        self.names: dict = {}
        for ln in (self.data / "_glossary.txt").read_text().splitlines():
            if " :: " not in ln or ln.startswith("#"):
                continue
            names, d = ln.split(" :: ", 1)
            names = [x.strip() for x in names.split(",") if x.strip()]
            gid = re.sub(r"[^a-z0-9]+", "-", names[0].lower()).strip("-") or "x" + names[0].encode().hex()
            self.gloss[gid] = (names, d.strip())
            for x in names:
                if x.lower() in self.names:
                    raise SyntaxError(f"_glossary.txt: {x} is defined twice")
                self.names[x.lower()] = gid
        self.mod: dict = {}
        m = None
        for ln in (self.data / "_merge.txt").read_text().splitlines():
            if not ln.strip() or ln.startswith("#"):
                continue
            if ln.startswith("@"):
                m = self.mod.setdefault(ln[1:].strip(), {"plain": [], "can": [], "words": [], "second": [], "adds": [], "all": "", "differ": ""})
                continue
            k, _, v = ln.partition(":")
            if k in ("plain", "can"):
                m[k].append(v.strip())
            elif k == "words":
                m[k] += [x.strip() for x in v.split(",")]
            elif k == "second":
                m[k] += v.replace(",", " ").split()
            elif k in ("all", "differ"):
                m[k] = v.strip()
            else:
                key, _, t = ln.partition("|")
                m["adds"].append((key.strip(), t.strip()))
        # sections of the course
        self.sec: dict = {}
        self.files = sorted(self.content.glob(glob))
        for f in self.files:
            code = False
            for ln in f.read_text().splitlines():
                if ln.startswith("```"):
                    code = not code
                h = re.match(r"^## (\d+\.\d+)\s+(.*?)\s*(?:\{.*\})?$", ln) if not code else None
                if h:
                    self.sec[h.group(1)] = (f.stem, h.group(2))
        self.n = len(self.books)
        self.word = NUMWORD.get(self.n, str(self.n))
        self.check()

    def check(self):
        bad, used = [], set()
        for b in self.books.values():
            for n, t, refs in b["ch"]:
                if not refs:
                    bad.append(f"{b['key']} chapter {n} is mapped to no section")
                bad += [f"{b['key']} chapter {n}: no section {r}" for r in refs if r not in self.sec]
                used.add(b["key"])
        for f in self.files:
            num = f.stem[:2]
            m = self.mod.get(num)
            if not m:
                bad.append(f"_merge.txt has no entry for module {num}")
                continue
            for k in ("plain", "can", "words", "all", "differ", "adds"):
                if not m[k]:
                    bad.append(f"module {num}: no {k}")
            bad += [f"module {num}: word not in glossary: {w}" for w in m["words"] if w.lower() not in self.names]
            bad += [f"module {num}: unknown book {k}" for k, _ in m["adds"] if k not in self.books]
            bad += [f"module {num}: second-reading section {s} doesn't exist" for s in m["second"] if s not in self.sec]
            used |= {k for k, _ in m["adds"]}
        bad += [f"book {k} is never used" for k in self.books if k not in used]
        if bad:
            raise SyntaxError("book layer:\n  " + "\n  ".join(bad))

    # ---- pieces -----------------------------------------------------------------------------------------
    def start_card(self, num: str, tag: str = "b") -> str:
        m = self.mod[num]
        chips = "".join(f'<button type="button" class="gl chip" data-g="{self.names[w.lower()]}">{esc(w)}</button>' for w in m["words"])
        second = f' data-second="{" ".join(m["second"])}"' if m["second"] else ""
        return (f'<div class="startcard"{second}><div class="sc-h">In plain words</div>' + "".join(f"<p>{inline(x)}</p>" for x in m["plain"])
                + '<div class="sc-h">When you finish, you can</div><ul>' + "".join(f"<li>{inline(x)}</li>" for x in m["can"]) + "</ul>"
                + f'<div class="sc-h">Words you will meet <span class="sc-tip">tap one for its meaning</span></div><div class="chips">{chips}</div></div>')

    def merge_box(self, num: str, root: str = "../", mapurl: str = "book-map.html") -> str:
        m, k0 = self.mod[num], str(int(num))
        here: dict = {}
        for b in self.books.values():
            for n, t, refs in b["ch"]:
                r = [x for x in refs if x.split(".")[0] == k0]
                if r:
                    here.setdefault(b["key"], []).append((n, t, r))

        def chips(key):
            return "".join(f'<span class="chap">{"Ch. " if n[0].isdigit() else ""}{esc(n)}: {esc(t)} <span class="muted">→ {", ".join(r)}</span></span>'
                           for n, t, r in here.get(key, []))

        def link(key):
            return f'<a href="{root}{mapurl}#book-{key}"><b>{esc(self.books[key]["short"])}</b></a>'
        rows = "".join(f'<li>{link(k)} {inline(t)}<div class="chaps">{chips(k)}</div></li>' for k, t in m["adds"])
        noted = {k for k, _ in m["adds"]}
        rest = [k for k in here if k not in noted]
        more = (f'<details class="morebooks"><summary>{len(rest)} more {self.thing if len(rest) != 1 else self.thing[:-1]} with a chapter on this</summary><ul class="mergelist">'
                + "".join(f'<li>{link(k)}<div class="chaps">{chips(k)}</div></li>' for k in rest) + "</ul></details>") if rest else ""
        return (f'<div class="mergebox"><div class="sc-h">What they agree on</div><p>{inline(m["all"])}</p>'
                f'<div class="sc-h">What each {self.thing[:-1]} adds</div><ul class="mergelist">{rows}</ul>{more}'
                f'<div class="sc-h">Where they differ</div><p>{inline(m["differ"])}</p>'
                f'<p class="small muted">"Ch. 3 → 5.1" means: the main topics of Chapter 3 of that {self.thing[:-1]} are taught in section 5.1 here.</p></div>')

    @property
    def heading(self) -> str:
        return f"{self.word} {self.thing}, one chapter"

    def augment(self, mid: str, body: str, root: str = "../", mapurl: str = "book-map.html") -> str:
        """Module Markdown -> Markdown with the start card before the first section and the comparison at the end."""
        num = mid[:2]
        if num not in self.mod:
            return body
        i = re.search(r"^## ", body, re.M)
        i = i.start() if i else len(body)
        return (body[:i].rstrip() + "\n\n" + self.start_card(num) + "\n\n" + body[i:].rstrip()
                + f"\n\n## {self.heading}\n\n" + self.merge_box(num, root, mapurl) + "\n")

    def footer(self, root: str = "", mapurl: str = "book-map.html") -> str:
        li = "".join(f'<li><a href="{root}{mapurl}#book-{b["key"]}">{esc(b["title"])}</a> <span class="muted">{esc(b["by"])}</span></li>' for b in self.books.values())
        return f'<footer class="tenfoot"><details><summary><b>The {self.word.lower()} {self.thing} behind this course</b></summary><ol>{li}</ol></details></footer>'

    def home(self, mapurl: str = "book-map.html") -> str:
        def card(b):
            return (f'<a class="tencard" href="{mapurl}#book-{b["key"]}"><b>{esc(b["title"])}</b><span class="muted small">{esc(b["by"])} · {esc(b["ed"])}</span>'
                    f'<span class="small">{str(len(b["ch"])) + " chapters mapped" if b["ch"] else "merged by topic"}</span></a>')
        every = [card(b) for b in self.books.values()]
        cards = "".join(every if len(every) <= 25 else every[:12])
        rest = "" if len(every) <= 25 else (f'<details class="morebooks"><summary>Show the other {len(every) - 12} {self.thing}</summary>'
                                            f'<div class="tencards">{"".join(every[12:])}</div></details>')
        return (f'<h2 class="section-title">Built on {self.word.lower()} {self.thing}</h2><p>Every {self.noun} merges what these {self.thing} teach about its topic, and ends with a comparison: '
                f'what they agree on, what each adds, and where they differ. <a href="{mapurl}">See the book map</a>.</p><div class="tencards">{cards}</div>{rest}')

    def map_html(self, slug) -> str:
        """slug(mid, 'N.M Title') -> URL of a section."""
        titles = {}
        out = []
        for b in self.books.values():
            link = f' · <a href="{esc(b["url"])}" rel="noopener">{"read it free" if b["free"] else "book page"}</a>' if b["url"] else ""
            rows = ""
            for n, t, refs in b["ch"]:
                li = "".join(f'<li><a href="{slug(self.sec[r][0], r + " " + self.sec[r][1])}">{r} {inline(self.sec[r][1])}</a></li>' for r in refs)
                nm = f"{n}. {t}" if n[0].isdigit() else f"{n}: {t}"
                rows += f'<details class="fbch"><summary><b>{esc(nm)}</b> <span class="muted small">{len(refs)} section{"s" if len(refs) != 1 else ""}</span></summary><ul>{li}</ul></details>'
            if not b["ch"]:
                mods = [f for f in self.files if any(k == b["key"] for k, _ in self.mod[f.stem[:2]]["adds"])]
                rows = '<p class="small">Merged by topic, in: ' + ", ".join(
                    f'<a href="{slug(f.stem, "")}">{self.noun.capitalize()} {int(f.stem[:2])}</a>' for f in mods) + ".</p>"
            out.append(f'<section class="shelfbook" id="book-{b["key"]}"><h2>{esc(b["title"])}</h2><p class="muted">{esc(b["by"])}, {esc(b["ed"])}{link}</p>'
                       f'<p><b>Best for:</b> {inline(b["best"])}</p>{rows}</section>')
        return "".join(out)

    @property
    def nchapters(self) -> int:
        return sum(len(b["ch"]) for b in self.books.values())

    def map_intro(self) -> str:
        mapped = sum(1 for b in self.books.values() if b["ch"])
        t = (self.data / "_bookmap.md").read_text()
        for k, v in {"{books}": str(self.n), "{mapped}": str(mapped), "{chapters}": str(self.nchapters), "{modules}": str(len(self.files)), "{topic}": str(self.n - mapped)}.items():
            t = t.replace(k, v)
        return t

    def glossary_html(self) -> str:
        rows = "".join(f'<div class="gl-row" id="{g}" data-t="{esc((" ".join(n) + " " + re.sub("<[^>]+>", "", inline(d))).lower())}"><dt>{esc(", ".join(n))}</dt><dd>{inline(d)}</dd></div>'
                       for g, (n, d) in sorted(self.gloss.items(), key=lambda x: x[1][0][0].lower()))
        return f'<p>{len(self.gloss)} words, each explained in one or two plain sentences.</p><input id="gl-filter" class="gl-filter" type="search" placeholder="Filter the words…" aria-label="Filter the glossary"><dl class="glossary">{rows}</dl>'

    def glossary_js(self) -> str:
        return "window.CM_GLOSS=" + json.dumps({g: [n[0], inline(d)] for g, (n, d) in self.gloss.items()}, ensure_ascii=False) + ";\n"
