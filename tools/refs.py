#!/usr/bin/env python3
"""Print every **Ln** reference in answers next to the code line it points to (authoring aid)."""
import re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
for f in sorted((ROOT / "content").glob(f"{sys.argv[1] if len(sys.argv) > 1 else '*'}.md")):
    text = f.read_text()
    for m in re.finditer(r"^:::(answer|exercise)[^\n]*\n(.*?)^:::\s*$", text, re.S | re.M):
        body = m.group(2)
        cm = re.search(r"```cuda solution\n(.*?)\n```", body, re.S) if m.group(1) == "exercise" else re.search(r"```cuda(?: \w+)?\n(.*?)\n```", body, re.S)
        if not cm:
            continue
        code = cm.group(1).split("\n")
        refs = list(re.finditer(r"\*\*L(\d+)(?:[–-]L?(\d+))?\*\*(.{0,60})", body[cm.end():]))
        if not refs:
            continue
        print(f"=== {f.name}: {code[0][:50]}")
        for r in refs:
            n = int(r.group(1))
            line = code[n - 1] if 0 < n <= len(code) else "<<OUT OF RANGE>>"
            print(f"  L{n:<3}| {line.strip()[:46]:46} || {r.group(3).strip()}")
