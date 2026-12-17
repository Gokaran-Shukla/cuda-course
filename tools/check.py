#!/usr/bin/env python3
"""Verify every CUDA example and exercise in the course.

Each runnable block is compiled with the real nvcc (warnings are errors unless the block is `warn`), and,
because this machine has no GPU, executed on the CPU emulator of the CUDA execution model (tools/cuemu.py).

Code-fence modes:
  ```cuda          nvcc compiles it warning-free; the emulator runs it with exit status 0
  ```cuda error    nvcc must FAIL to compile it
  ```cuda warn     nvcc must warn; the emulator runs it with exit 0
  ```cuda exit     compiles cleanly; the emulator run must exit non-zero (a reported CUDA error)
  ```cuda gpu      nvcc must compile it cleanly; not emulated (tensor cores, grid sync, libraries, timing)
  ```cuda norun    display only

Exercises: solution and starter must both compile with nvcc; on the emulator the solution must pass every
check and the starter must fail at least one.

usage: tools/check.py [glob]
"""
from __future__ import annotations
import re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cuemu import emulate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HARNESS = (ROOT / "assets" / "harness.cuh").read_text()
NVCC = ["nvcc", "-std=c++17", "-O2", "--extended-lambda", "-arch=sm_75", "-ccbin", "g++-12", "-Xcompiler", "-Wall",
        "-lcublas", "-lcurand", "-lcufft"]


def nvcc(src: str, link: bool = True) -> dict:
    with tempfile.TemporaryDirectory() as d:
        c = Path(d) / "main.cu"
        c.write_text(src)
        m = re.search(r"^\s*//\s*nvcc-flags:\s*(.+)$", src, re.M)
        extra = [f for f in (m.group(1).split() if m else []) if f in ("-rdc=true", "-lcudadevrt", "-lcuda", "-lnvrtc", "-lnvrtc_static", "-lnvrtc-builtins_static", "-lnvptxcompiler_static", "-lcusparse", "-lcusolver", "-lcublasLt", "--use_fast_math", "-lcublas_static", "-lcublasLt_static", "-lculibos", "-lcurand_static", "-lcufft_static", "-lcusparse_static")]
        cmd = NVCC + extra + [str(c), "-o", str(Path(d) / "main")]
        cp = subprocess.run(cmd, capture_output=True, text=True, cwd=d)
        err = cp.stderr.replace(str(c), "main.cu")
        return {"ok": cp.returncode == 0, "err": err, "warn": bool(re.search(r"warning", err, re.I))}


def blocks(text: str):
    lines = text.splitlines()
    i = 0
    out, exercises = [], []
    while i < len(lines):
        l = lines[i]
        if l.startswith(":::exercise"):
            j = i + 1; parts = {}
            while lines[j].strip() != ":::":
                m = re.match(r"^```cuda\s+(starter|solution|tests)\s*$", lines[j])
                if m:
                    k = j + 1; body = []
                    while not lines[k].startswith("```"):
                        body.append(lines[k]); k += 1
                    parts[m.group(1)] = "\n".join(body); j = k + 1; continue
                j += 1
            exercises.append((l[11:].strip(), parts, i + 1))
            i = j + 1; continue
        if l.startswith(":::mem"):
            while lines[i].strip() != ":::":
                i += 1
            i += 1; continue
        m = re.match(r"^```(\w+)?\s*(\w+)?\s*$", l)
        if m:
            lang, mode = m.group(1) or "", m.group(2) or ""
            j = i + 1; body = []
            while not lines[j].startswith("```"):
                body.append(lines[j]); j += 1
            stdin = ""
            if j + 1 < len(lines) and lines[j + 1].strip() == "```stdin":
                k = j + 2; sb = []
                while not lines[k].startswith("```"):
                    sb.append(lines[k]); k += 1
                stdin = "\n".join(sb) + "\n"
            out.append((lang, mode, "\n".join(body), i + 1, stdin))
            i = j + 1; continue
        i += 1
    return out, exercises


def check_refs(fname: str, text: str) -> list[str]:
    warns = []
    for m in re.finditer(r"^:::(answer|exercise)[^\n]*\n(.*?)^:::\s*$", text, re.S | re.M):
        body = m.group(2)
        if m.group(1) == "exercise":
            cm = re.search(r"```cuda solution\n(.*?)\n```", body, re.S)
        else:
            cm = re.search(r"```cuda(?: \w+)?\n(.*?)\n```", body, re.S)
        if not cm:
            continue
        tail = body[cm.end():]
        code = cm.group(1).split("\n")
        for r in re.finditer(r"\*\*L(\d+)(?:[–-]L?(\d+))?\*\*", tail):
            a = int(r.group(1)); b = int(r.group(2) or a)
            for n in (a, b):
                if n < 1 or n > len(code):
                    warns.append(f"{fname}: L{n} out of range ({len(code)} lines) in block '{code[0][:40]}'")
                elif not code[n - 1].strip():
                    warns.append(f"{fname}: L{n} -> blank line in block '{code[0][:40]}'")
    return warns


def assemble(user: str, tests: str) -> str:
    return f"{HARNESS}\n#line 1 \"your_code.cu\"\n{user}\n#line 1 \"tests.cu\"\n{tests}\n"


def check_block(args):
    fname, mode, code, ln, stdin = args
    where = f"{fname}:{ln}"
    c = nvcc(code)
    if mode == "error":
        return None if not c["ok"] else f"{where}: expected a compile error, but nvcc compiled it"
    if not c["ok"]:
        return f"{where}: nvcc error\n{c['err'][:3000]}"
    if mode == "warn" and not c["warn"]:
        return f"{where}: expected an nvcc warning"
    if mode != "warn" and c["warn"]:
        return f"{where}: unexpected nvcc warning\n{c['err'][:2000]}"
    if mode == "gpu":
        return None
    r = emulate(code, stdin=stdin)
    if not r["compiled"]:
        return f"{where}: emulator could not compile it\n{r['cerr'][:2500]}"
    if mode == "exit":
        return None if r["code"] not in (0, "timeout") else f"{where}: expected a non-zero exit, got {r['code']}"
    if r["code"] != 0:
        return f"{where}: emulated run failed (exit {r['code']})\n{r['out'][-800:]}\n{r['err'][-1200:]}"
    return None


def check_ex(args):
    fname, title, parts, ln = args
    where = f"{fname}:{ln} exercise '{title}'"
    if not all(k in parts for k in ("starter", "solution", "tests")):
        return f"{where}: missing parts"
    sol, sta = assemble(parts["solution"], parts["tests"]), assemble(parts["starter"], parts["tests"])
    c = nvcc(sol)
    if not c["ok"]:
        return f"{where}: solution does not compile with nvcc\n{c['err'][:3000]}"
    if c["warn"]:
        return f"{where}: solution compiles with nvcc warnings\n{c['err'][:2000]}"
    c2 = nvcc(sta)
    if not c2["ok"]:
        return f"{where}: the STARTER must compile with nvcc\n{c2['err'][:2000]}"
    r = emulate(sol)
    if not r["compiled"]:
        return f"{where}: emulator could not compile the solution\n{r['cerr'][:2500]}"
    if r["code"] != 0 or "@@CM:FAIL@@" in r["out"] or "@@CM:END@@" not in r["out"]:
        return f"{where}: solution fails its tests (exit {r['code']})\n{r['out'][-1500:]}\n{r['err'][-800:]}"
    r2 = emulate(sta)
    if r2["compiled"] and r2["code"] == 0 and "@@CM:FAIL@@" not in r2["out"] and "@@CM:END@@" in r2["out"]:
        return f"{where}: the STARTER already passes all tests"
    return None


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "*"
    files = sorted((ROOT / "content").glob(f"{pat}.md"))
    bjobs, ejobs, warns = [], [], []
    for f in files:
        if f.name.startswith("_"):
            continue
        text = f.read_text()
        bl, exs = blocks(text)
        for lang, mode, code, ln, stdin in bl:
            if lang == "cuda" and mode != "norun":
                bjobs.append((f.name, mode, code, ln, stdin))
        for title, parts, ln in exs:
            ejobs.append((f.name, title, parts, ln))
        warns += check_refs(f.name, text)
    with ThreadPoolExecutor(max_workers=4) as ex:
        bres = list(ex.map(check_block, bjobs))
        eres = list(ex.map(check_ex, ejobs))
    fails = [x for x in bres + eres if x]
    for x in fails:
        print("✗", x, "\n")
    for w in warns:
        print("⚠", w)
    print(f"{sum(1 for x in eres if not x)}/{len(ejobs)} exercises validated")
    print(f"{sum(1 for x in bres if not x)}/{len(bjobs)} code blocks OK, {len(warns)} line-ref warnings")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
