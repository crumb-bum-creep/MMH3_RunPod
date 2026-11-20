"""Check that every node the sidebar workflows use (config/workflows.yaml `url:` entries) exists in a running ComfyUI.

    python scripts/check_workflow_nodes.py --comfy http://127.0.0.1:8188

Downloads each workflow, applies Studio's install-time fixes (workflows.adapt), and
compares its node types with /object_info. GPU-only nodes that can't register on a
CPU runner (CI) are reported but don't fail the check.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from studio import workflows  # noqa: E402

GPU_ONLY = {"RTXVideoSuperResolution", "RTXVideoFrameGeneration", "RTXVideoHDR"}


def get(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "MMH3-Studio-CI"}), timeout=120) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", default="http://127.0.0.1:8188")
    a = ap.parse_args()
    known = set(get(a.comfy.rstrip("/") + "/object_info"))
    bad = False
    for wf in workflows.manifest().get("workflows") or []:
        if not wf.get("url"):
            continue  # CivitAI ones need a token
        data = workflows.adapt(get(wf["url"]), wf)
        missing = workflows.check(data, known)["missing_nodes"]
        hard = [m for m in missing if m not in GPU_ONLY]
        print(f"{wf['id']}: {'OK' if not missing else 'missing ' + ', '.join(missing)}"
              + (" (GPU-only, fine on CPU)" if missing and not hard else ""))
        bad |= bool(hard)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
