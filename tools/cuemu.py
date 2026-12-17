"""Run a CUDA program on the CPU emulator in tools/emu (verification only; see emu/include/cuemu.h)."""
from __future__ import annotations
import re, subprocess, tempfile
from pathlib import Path

EMU_INC = Path(__file__).resolve().parent / "emu" / "include"

LAUNCH = re.compile(r"([A-Za-z_][\w:]*(?:\s*<[^<>;(){}]*(?:<[^<>;(){}]*>[^<>;(){}]*)*>)?)\s*<<<(.*?)>>>\s*\(", re.S)
DYN_SHARED = re.compile(
    r"extern\s+__shared__\s+(?:__align__\(\s*\d+\s*\)\s+|alignas\(\s*\d+\s*\)\s+)?([\w:]+(?:\s+[\w:]+)*?\s*\**)\s*(\w+)\s*\[\s*\]\s*;")


def translate(src: str) -> str:
    src = DYN_SHARED.sub(lambda m: f"{m.group(1).strip()}* {m.group(2)} = ({m.group(1).strip()}*)cuemu::dyn_smem;", src)
    src = LAUNCH.sub(lambda m: f"cuemu::launch_any(cuemu::cfg({m.group(2)}), [&](auto&... a_) {{ {m.group(1)}(a_...); }})(", src)
    return '#include "cuemu.h"\n#line 1\n' + src


def emulate(src: str, timeout: int = 120, stdin: str = "") -> dict:
    with tempfile.TemporaryDirectory() as d:
        c, exe = Path(d) / "main.cpp", Path(d) / "main"
        c.write_text(translate(src))
        cp = subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-I", str(EMU_INC), str(c), "-o", str(exe), "-lm", "-pthread"],
                            capture_output=True, text=True)
        if cp.returncode != 0:
            return {"compiled": False, "cerr": cp.stderr}
        try:
            rp = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout, input=stdin, cwd=d)
            return {"compiled": True, "code": rp.returncode, "out": rp.stdout, "err": rp.stderr}
        except subprocess.TimeoutExpired:
            return {"compiled": True, "code": "timeout", "out": "", "err": ""}


if __name__ == "__main__":
    import sys
    r = emulate(Path(sys.argv[1]).read_text())
    if not r["compiled"]:
        print(r["cerr"]); sys.exit(1)
    print(r["out"], end=""); print(r["err"], end="", file=sys.stderr); sys.exit(r["code"] if isinstance(r["code"], int) else 99)
