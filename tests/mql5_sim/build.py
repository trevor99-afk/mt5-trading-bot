"""Compile an ExecutorEA.mq5 source file as a console program (see mql5_shim.h). Windows + MSVC only.

The translation is purely mechanical (array syntax, inputs, string macros); no logic is changed.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

MAIN = r"""
int main(int argc, char **argv) {
   if(argc < 4) return 2;
   g_files = argv[1]; g_sim = argv[2]; g_instance = argv[3];
   if(sim_read("gv_reset", "") != "") g_gv.clear();
   int rc = OnInit();
   sim_trace(rc == INIT_SUCCEEDED ? "INIT_OK" : "INIT_FAILED");
   if(rc != INIT_SUCCEEDED) return 3;
   while(!sim_flag("stop") && !sim_flag("stop." + g_instance)) {
      if(!sim_flag("freeze") && !sim_flag("freeze." + g_instance)) OnTimer();
      Sleep(10);
   }
   OnDeinit(1);
   sim_trace("DEINIT");
   return 0;
}
"""


def vcvars() -> Path | None:
    roots = [os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")]
    found = [p for r in roots if r for p in Path(r).glob("Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat")]
    return sorted(found)[-1] if found else None


def translate(mq5: str) -> str:
    s = re.sub(r"^#property.*$", "", mq5, flags=re.M)
    s = re.sub(r'^(#define\s+\w+\s+)("[^"]*")', r"\1string(\2)", s, flags=re.M)     # string macros
    s = re.sub(r"\blong\b", "long long", s)
    s = re.sub(r"^input\s+", "static ", s, flags=re.M)
    s = re.sub(r"\bconst string &(\w+)\[\]", r"const mql_arr<string> &\1", s)        # array parameters
    s = re.sub(r"\bstring &(\w+)\[\]", r"mql_arr<string> &\1", s)
    s = re.sub(r"\bstring(\s+)(\w+)\[\];", r"mql_arr<string>\1\2;", s)               # dynamic arrays
    return '#include "mql5_shim.h"\n' + s + MAIN


def build(mq5_path: Path) -> Path:
    src = translate(Path(mq5_path).read_text(encoding="utf-8"))
    shim = (HERE / "mql5_shim.h").read_text(encoding="utf-8")
    key = hashlib.sha256((src + shim).encode()).hexdigest()[:16]
    out = Path(tempfile.gettempdir()) / "mql5_sim" / key
    exe = out / "ea.exe"
    if exe.exists():
        return exe
    out.mkdir(parents=True, exist_ok=True)
    (out / "ea.cpp").write_text(src, encoding="utf-8")
    bat = out / "build.bat"
    bat.write_text(f'@call "{vcvars()}" >nul\n@cl /nologo /std:c++17 /EHsc /O1 /W0 /I "{HERE}" ea.cpp /Fe:tmp.exe\n'
                   "@if errorlevel 1 exit /b 1\n@move /y tmp.exe ea.exe >nul\n", encoding="ascii")
    r = subprocess.run(["cmd", "/c", str(bat)], cwd=out, capture_output=True, text=True)
    if r.returncode or not exe.exists():
        raise RuntimeError("compile failed:\n" + r.stdout[-4000:] + r.stderr[-1000:])
    return exe
