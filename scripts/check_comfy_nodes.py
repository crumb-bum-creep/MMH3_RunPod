"""Fail unless ComfyUI loads every custom node pack the image ships and has the schedulers Studio offers.

    python scripts/check_comfy_nodes.py /ComfyUI

Runs ComfyUI's own startup (main.py --cpu --quick-test-for-ci: server, built-in and custom nodes,
then exit) in this process and inspects the result. ComfyUI only logs a warning when a pack fails
to import, and a pack that fails (RES4LYF without PyWavelets, say) silently takes its schedulers
with it, so the image build runs this.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

PACKS = ("ComfyUI-KJNodes", "ComfyUI-VideoHelperSuite", "ComfyUI-MiniMaxRefPack", "RES4LYF")
SCHEDULERS = ("beta57", "bong_tangent")  # added by RES4LYF; recipes may use them


def main() -> int:
    comfy_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/ComfyUI").resolve()
    sys.path.insert(0, str(comfy_dir))
    os.chdir(comfy_dir)
    sys.argv = [str(comfy_dir / "main.py"), "--cpu", "--quick-test-for-ci", "--disable-dynamic-vram"]
    try:
        runpy.run_path(str(comfy_dir / "main.py"), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            print(f"ComfyUI's startup exited with {exc.code}", file=sys.__stderr__, flush=True)
            return 1
    nodes, samplers = sys.modules["nodes"], sys.modules["comfy.samplers"]
    loaded = {Path(p).name for p in nodes.LOADED_MODULE_DIRS.values()}
    problems = [f"custom node pack {p} didn't load" for p in PACKS if p not in loaded]
    problems += [f"scheduler {s} isn't registered" for s in SCHEDULERS if s not in samplers.SCHEDULER_NAMES]
    if problems:
        # ComfyUI replaces sys.stdout/stderr with its log interceptor: write to the real streams
        print("ComfyUI node check FAILED:\n  " + "\n  ".join(problems), file=sys.__stderr__, flush=True)
        return 1
    print(f"ComfyUI node check ok: {', '.join(PACKS)}; schedulers {', '.join(SCHEDULERS)}", file=sys.__stdout__, flush=True)
    return 0


if __name__ == "__main__":
    code = main()
    os._exit(code)  # ComfyUI left worker threads running
