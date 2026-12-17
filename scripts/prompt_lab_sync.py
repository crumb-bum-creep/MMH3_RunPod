"""Re-embed Studio's config into the two local tools: Prompt Lab and the Batch Planner.

    python scripts/prompt_lab_sync.py

scripts/prompt_lab.py carries config/system_prompts.yaml. scripts/batch_planner.py carries
config/system_prompts.yaml, config/recipes.yaml and the turbo LoRAs of config/models.yaml
(the block between "# >>> embedded (planner_sync.py) >>>" and "# <<< embedded <<<").
Run after editing any of them; tests/test_units.py fails while they differ.
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "scripts" / "prompt_lab.py"
PLANNER = ROOT / "scripts" / "batch_planner.py"


def build_block(repo: Path = ROOT) -> str:
    """The Batch Planner's embedded block (prompts, recipes, turbo LoRAs)."""
    cfg = repo / "config"
    sp = yaml.safe_load((cfg / "system_prompts.yaml").read_text(encoding="utf-8")) or {}
    recipes = (yaml.safe_load((cfg / "recipes.yaml").read_text(encoding="utf-8")) or {}).get("families") or {}
    models = (yaml.safe_load((cfg / "models.yaml").read_text(encoding="utf-8")) or {}).get("models") or {}
    turbo = {mid: {"label": m.get("label") or mid, "file": m["file"], "used_by": m.get("used_by") or []}
             for mid, m in models.items() if m.get("role") == "turbo"}
    prompts_b64 = base64.b64encode(json.dumps(sp["prompts"], ensure_ascii=False).encode("utf-8")).decode("ascii")
    recipes_json = json.dumps(recipes, indent=1)
    turbo_json = json.dumps(turbo, indent=1)
    if "'''" in recipes_json or "'''" in turbo_json:
        raise ValueError("embedded JSON contains triple single quotes (''')")
    return ("# >>> embedded (planner_sync.py) >>>\n"
            f"SYSTEM_PROMPTS_VERSION = {int(sp.get('version') or 1)}\n"
            f"RECIPES = json.loads(r'''{recipes_json}''')\n"
            f"TURBO = json.loads(r'''{turbo_json}''')\n"
            f'PROMPTS = json.loads(base64.b64decode("{prompts_b64}").decode("utf-8"))\n'
            "# <<< embedded <<<")


def main() -> None:
    prompts = (yaml.safe_load((ROOT / "config" / "system_prompts.yaml").read_text(encoding="utf-8")) or {})["prompts"]
    blob = base64.b64encode(json.dumps(prompts, ensure_ascii=False).encode("utf-8")).decode("ascii")
    src = LAB.read_text(encoding="utf-8")
    src, n = re.subn(r'PROMPTS = json\.loads\(base64\.b64decode\("[^"]*"\)', f'PROMPTS = json.loads(base64.b64decode("{blob}")', src)
    assert n == 1, "PROMPTS line not found"
    LAB.write_text(src, encoding="utf-8")
    print(f"embedded {len(prompts)} prompts into {LAB.relative_to(ROOT)}")

    src = PLANNER.read_text(encoding="utf-8")
    src, n = re.subn(r"# >>> embedded \(planner_sync\.py\) >>>.*?# <<< embedded <<<",
                     lambda _m: build_block(ROOT), src, flags=re.S)
    assert n == 1, "embedded block not found in batch_planner.py"
    PLANNER.write_text(src, encoding="utf-8")
    print(f"embedded prompts, recipes and turbo LoRAs into {PLANNER.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
