"""MMH3 Batch Planner: plan MiniMax H3 prompt batches on your own computer, render them later on the pod.

    python scripts/batch_planner.py         (Python 3.9+, nothing to install; copy it anywhere)

Opens a page in your browser. Make a batch, add prompts (Text / Image / Reference),
attach their frames and references, set each one's aspect, length and recipe, and
either write the prompt now (Draft and Tweak ask OpenRouter exactly the way Studio
does) or leave an idea for Studio to draft on the pod. Export the batch as one
.mmh3batch.zip and import it into Studio on the GPU pod.

Model (base checkpoint), megapixels and LoRAs are picked on the pod at import time.
Length is fixed by the batch. Aspect and recipe travel with the batch and can be
overridden on the pod.

Everything lives in mmh3_planner_data/ next to this file (one folder per batch,
in the same layout as the exported zip). Your OpenRouter key comes from
OPENROUTER_API_KEY or is pasted into the page once and stored there.

Options: --port 7879   --data <folder>   --no-browser
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import webbrowser
import zipfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

APP = "mmh3-batch-planner"
APP_VERSION = "1.0"
FORMAT = "mmh3-batch"
FORMAT_VERSION = 1
DATA = Path(__file__).resolve().parent / "mmh3_planner_data"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemini-3-flash-preview"

# Studio's rules (studio/graph.py, studio/media.py, studio/recipes.py, studio/jobs.py).
FPS = 24
ASPECTS = {"9:16": (9, 16), "16:9": (16, 9), "1:1": (1, 1), "2:3": (2, 3), "3:2": (3, 2),
           "3:4": (3, 4), "4:3": (4, 3), "21:9": (21, 9)}
MAX_REFS = {"image": 9, "video": 3, "audio": 3}
MAX_TOTAL = 2 << 30  # 2 GiB unpacked cap on zip import
MODES = ("t2v", "i2v", "r2v")
FAMILY_OF_MODE = {"t2v": "fl2v", "i2v": "fl2v", "r2v": "ref2v"}
DURATION = (1.0, 15.0)
COUNT = (1, 4)
TUNABLE = ("strength", "steps", "sampler", "scheduler", "shift", "extend", "ref_image_size")
REF_IMAGE_SIZES = ("max", "match")
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".bmp": "image/bmp",
        ".mp4": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska", ".webm": "video/webm",
        ".m4v": "video/x-m4v", ".avi": "video/x-msvideo",
        ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".m4a": "audio/mp4", ".aac": "audio/aac",
        ".ogg": "audio/ogg"}
KIND_OF_EXT = {e: m.split("/")[0] for e, m in MIME.items()}
ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")
ASSET_RE = re.compile(r"^a_[0-9a-f]{12}$")
TAG_RE = re.compile(r"<(Picture|Video|Audio) (\d+)>")
_lock = threading.RLock()


class PlanError(ValueError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ----------------------------------------------------------------------------- storage

def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def settings() -> dict:
    s = _read(DATA / "settings.json", {}) or {}
    s.setdefault("model", DEFAULT_MODEL)
    s.setdefault("reasoning_effort", "medium")
    s.setdefault("draft_megapixels", 0.7)
    return s


def api_key() -> str:
    return (os.environ.get("OPENROUTER_API_KEY") or settings().get("key") or "").strip()


def batches_root() -> Path:
    return DATA / "batches"


def batch_dir(bid: str) -> Path:
    if not ID_RE.match(str(bid or "")):
        raise PlanError("bad batch id")
    return batches_root() / bid


def load_batch(bid: str) -> dict:
    b = _read(batch_dir(bid) / "batch.json", None)
    if not isinstance(b, dict):
        raise PlanError("batch not found")
    b.setdefault("assets", {})
    b.setdefault("items", [])
    return b


def save_batch(b: dict) -> None:
    b["updated"] = now_iso()
    _write(batch_dir(b["id"]) / "batch.json", b)


def list_batches() -> list[dict]:
    out = []
    root = batches_root()
    if not root.is_dir():
        return out
    for d in root.iterdir():
        b = _read(d / "batch.json", None)
        if not isinstance(b, dict) or not ID_RE.match(str(b.get("id", ""))):
            continue
        items = b.get("items") or []
        issues = validate(b, d)
        out.append({"id": b["id"], "name": b.get("name") or "Untitled", "updated": b.get("updated") or "",
                    "items": len(items), "enabled": sum(1 for i in items if i.get("enabled", True)),
                    "errors": sum(1 for x in issues if x["level"] == "error" and _enabled(b, x.get("item"))),
                    "seconds": round(sum(
                        clip_seconds(i) * (len((RECIPES.get(FAMILY_OF_MODE.get(i.get("mode"), "fl2v")) or {}).get("compare") or []) or 1
                                           if i.get("compare") else int(i.get("count") or 1))
                        for i in items if i.get("enabled", True)), 1)})
    out.sort(key=lambda x: x["updated"], reverse=True)
    return out


def _enabled(b: dict, item_id) -> bool:
    if not item_id:
        return True
    return any(i.get("id") == item_id and i.get("enabled", True) for i in b.get("items") or [])


def new_batch(name: str) -> dict:
    with _lock:
        b = {"format": FORMAT, "version": FORMAT_VERSION, "id": "b_" + uuid.uuid4().hex[:10],
             "name": str(name or "").strip()[:80] or "New batch", "notes": "", "created": now_iso(),
             "assets": {}, "items": []}
        save_batch(b)
        return b


def delete_batch(bid: str) -> None:
    with _lock:
        shutil.rmtree(batch_dir(bid), ignore_errors=True)


def duplicate_batch(bid: str) -> dict:
    with _lock:
        b = load_batch(bid)
        nb = copy.deepcopy(b)
        nb["id"] = "b_" + uuid.uuid4().hex[:10]
        nb["name"] = (b.get("name") or "Batch") + " (copy)"
        nb["created"] = now_iso()
        for it in nb["items"]:
            it["id"] = "p_" + uuid.uuid4().hex[:8]
        if (batch_dir(bid) / "assets").is_dir():
            shutil.copytree(batch_dir(bid) / "assets", batch_dir(nb["id"]) / "assets", dirs_exist_ok=True)
        if (batch_dir(bid) / ".cache").is_dir():
            shutil.copytree(batch_dir(bid) / ".cache", batch_dir(nb["id"]) / ".cache", dirs_exist_ok=True)
        save_batch(nb)
        return nb


# ----------------------------------------------------------------------------- MiniMax H3 format
# The same rules Studio uses on the pod (studio/graph.py, studio/prompting.py).

def frame_count(seconds: float) -> int:
    n = max(5, round(seconds * FPS))
    return n + (5 - n % 17) % 17


def clip_seconds(job: dict) -> float:
    return frame_count(float(job.get("duration", 5))) / FPS


def resolution(aspect: str, megapixels: float, multiple: int = 32) -> tuple[int, int]:
    w, h = ASPECTS.get(aspect, (9, 16))
    scale = math.sqrt(megapixels * 1024 * 1024 / (w * h))
    return round(w * scale / multiple) * multiple, round(h * scale / multiple) * multiple


def keyframe_task(job: dict) -> str | None:
    if job.get("mode") != "i2v":
        return None
    start, end = bool(job.get("start_image")), bool(job.get("end_image"))
    return "fl2v" if start and end else "l2v" if end else "i2v"


def alignment_line(job: dict, last_shot="1") -> str:
    task, secs = keyframe_task(job), f"{clip_seconds(job):.2f}"
    if task == "i2v":
        return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    if task == "fl2v":
        return ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the "
                f"0.00-second mark of the target video; Picture 2 (from Shot {last_shot}) aligns with the "
                f"{secs}-second mark of the target video.")
    if task == "l2v":
        return ("How the reference pictures align with the target video — <Picture 1> (from [Shot "
                f"{last_shot}]) aligns with the {secs}-second mark of the target video.")
    return ""


_ALIGN = re.compile(r"\A\s*(?:For the target video, at 0\.00 seconds|How the reference pictures align)[^\n]*\n*", re.IGNORECASE)
_SHOT = re.compile(r"\[Shot (\d+)\]", re.IGNORECASE)


def align_keyframes(job: dict, prompt: str) -> str:
    """Image mode: put the right alignment line (shots, seconds) at the top of a structured prompt."""
    text = str(prompt or "")
    if not keyframe_task(job):
        return text
    had = bool(_ALIGN.match(text))
    body = _ALIGN.sub("", text, count=1).lstrip()
    if not had and "integrated_multimodal_description:" not in body:
        return text
    shots = [int(n) for n in _SHOT.findall(body)]
    return f"{alignment_line(job, max(shots) if shots else 1)}\n\n{body}"


def format_block(job: dict) -> str:
    width, height = resolution(job.get("aspect", "9:16"), float(job.get("megapixels", 0.7)))
    orient = "portrait" if height > width else "landscape" if width > height else "square"
    lines = [f"duration: {clip_seconds(job):.2f} seconds",
             f"frame: {width} x {height} ({job.get('aspect', '9:16')}, {orient})"]
    task = keyframe_task(job)
    if task == "i2v":
        lines.append("alignment line (your first line, verbatim): " + alignment_line(job))
    elif task:
        lines.append("alignment line (your first line; N = the number of your final shot): " + alignment_line(job, "N"))
    return "TARGET FORMAT:\n" + "\n".join(lines)


def reference_tags(refs: list[dict]) -> list[str]:
    """MiniMax's tags: pictures and videos numbered within their kind; <Audio N> runs across
    video soundtracks first, then standalone audio."""
    tags, pic, vid, audio = [""] * len(refs), 0, 0, 0
    for i, r in enumerate(refs):
        if r.get("kind") == "image":
            pic += 1
            tags[i] = f"<Picture {pic}>"
    for i, r in enumerate(refs):
        if r.get("kind") == "video":
            vid += 1
            tags[i] = f"<Video {vid}>"
            if r.get("use_soundtrack", True):
                audio += 1
                tags[i] += f" <Audio {audio}>"
    for i, r in enumerate(refs):
        if r.get("kind") == "audio":
            audio += 1
            tags[i] = f"<Audio {audio}>"
    return tags


# ----------------------------------------------------------------------------- recipes

def recipe_catalog() -> dict:
    """Per family: default, compare, av_recipe, and the image's recipes in order (what Studio ships)."""
    out = {}
    for fam, spec in RECIPES.items():
        out[fam] = {"default": spec.get("default"), "compare": spec.get("compare") or [],
                    "av_recipe": spec.get("av_recipe"),
                    "recipes": [{"id": rid, **r} for rid, r in (spec.get("recipes") or {}).items()],
                    "turbo": {mid: t["label"] for mid, t in TURBO.items() if fam in t.get("used_by", [])}}
    return out


def check_recipe(r: dict, family: str) -> dict:
    """Port of studio.recipes.validate: returns the cleaned values, raises PlanError."""
    r = copy.deepcopy(r)
    if r.get("lora") in ("", "none"):
        r["lora"] = None
    if r.get("lora") is not None and (r["lora"] not in TURBO or family not in TURBO[r["lora"]].get("used_by", [])):
        raise PlanError(f"unknown turbo LoRA '{r['lora']}' for this mode")
    try:
        r["strength"] = float(r.get("strength", 1.0))
        r["steps"] = int(r.get("steps", 8))
    except (TypeError, ValueError):
        raise PlanError("strength/steps must be numbers") from None
    if not 0.0 <= r["strength"] <= 2.0:
        raise PlanError("turbo strength must be between 0 and 2")
    if not 1 <= r["steps"] <= 60:
        raise PlanError("steps must be between 1 and 60")
    r["sampler"] = str(r.get("sampler") or "euler").strip()
    r["scheduler"] = str(r.get("scheduler") or "simple").strip()
    if r.get("shift") in (None, "", "off", "default", False):
        r.pop("shift", None)
    else:
        s = r["shift"]
        if not (isinstance(s, (list, tuple)) and len(s) == 2):
            raise PlanError("shift must be [video, audio]")
        try:
            r["shift"] = [float(s[0]), float(s[1])]
        except (TypeError, ValueError):
            raise PlanError("shift values must be numbers") from None
        if not all(0.01 <= v <= 100 for v in r["shift"]):
            raise PlanError("shift values must be between 0.01 and 100")
    if r.get("extend") in (None, "", "off", False, {}):
        r.pop("extend", None)
    else:
        e = r["extend"]
        if not isinstance(e, dict):
            raise PlanError("extend must be a mapping")
        try:
            r["extend"] = {"steps": int(e.get("steps", 2)), "start": float(e.get("start", 0.8)),
                           "end": float(e.get("end", 0.0)), "spacing": str(e.get("spacing") or "linear")}
        except (TypeError, ValueError):
            raise PlanError("extend values must be numbers") from None
    if family == "ref2v":
        r["ref_image_size"] = str(r.get("ref_image_size") or "max")
        if r["ref_image_size"] not in REF_IMAGE_SIZES:
            raise PlanError(f"ref_image_size must be one of {REF_IMAGE_SIZES}")
    else:
        r.pop("ref_image_size", None)
    keep = ("lora", "strength", "steps", "sampler", "scheduler", "shift", "extend", "ref_image_size")
    return {k: r[k] for k in keep if k in r}


def normalize_recipe(raw, family: str) -> dict:
    """{id, family, label, values, overrides[, error]}. id: None = the pod's default (and, for R2V with
    video/audio references, the pod's audio/video recipe); a built-in id; 'custom' (values defined here);
    or any other id = one of your own recipes on the pod, resolved there by id."""
    raw = raw if isinstance(raw, dict) else {}
    rid = raw.get("id")
    if raw.get("family") not in (None, family) or rid in (None, "", "default"):
        return {"id": None, "family": family, "label": "Pod default", "values": None, "overrides": {}}
    builtins = (RECIPES.get(family) or {}).get("recipes") or {}
    out = {"id": str(rid)[:64], "family": family, "overrides": {}}
    try:
        if rid == "custom":
            out["label"] = str(raw.get("label") or "Custom").strip()[:40] or "Custom"
            out["values"] = check_recipe(raw.get("values") or {}, family)
        elif rid in builtins:
            base = builtins[rid]
            out["label"] = base.get("label") or rid
            ov = {k: v for k, v in (raw.get("overrides") or {}).items() if k in TUNABLE and v not in (None, "")}
            merged = {**{k: v for k, v in base.items() if k not in ("label", "note")}}
            for k, v in ov.items():
                if k == "shift" and v in ("off", "default", False):
                    merged.pop("shift", None)
                elif k == "extend" and v in ("off", False, {}):
                    merged.pop("extend", None)
                else:
                    merged[k] = v
            out["values"] = check_recipe(merged, family)
            out["overrides"] = {k: (out["values"].get(k, "off") if k in ("shift", "extend") else out["values"].get(k))
                                for k in ov}
        else:  # one of your own recipes on the pod
            out["label"] = str(raw.get("label") or rid).strip()[:40]
            out["values"] = check_recipe(raw["values"], family) if raw.get("values") else None
            out["overrides"] = {k: v for k, v in (raw.get("overrides") or {}).items() if k in TUNABLE}
    except PlanError as e:
        out.setdefault("label", str(raw.get("label") or rid))
        out["values"] = raw.get("values")
        out["overrides"] = raw.get("overrides") or {}
        out["error"] = str(e)
    return out


# ----------------------------------------------------------------------------- items

def _num(v, default, lo, hi, cast=float):
    try:
        x = cast(v)
    except (TypeError, ValueError):
        x = default
    return min(hi, max(lo, x))


def normalize_item(raw: dict) -> dict:
    """The canonical item. Frames and references are kept even when the mode doesn't use them,
    so switching mode back and forth while planning loses nothing; export strips them."""
    raw = raw if isinstance(raw, dict) else {}
    mode = raw.get("mode") if raw.get("mode") in MODES else "t2v"
    seed = raw.get("seed")
    try:
        seed = int(seed) if seed not in (None, "", "random") else None
        if seed is not None and not 0 <= seed < 2 ** 63:
            seed = None
    except (TypeError, ValueError):
        seed = None
    refs = []
    for r in raw.get("refs") or []:
        if isinstance(r, dict) and ASSET_RE.match(str(r.get("asset", ""))) and r.get("kind") in MAX_REFS:
            ref = {"asset": r["asset"], "kind": r["kind"]}
            if r["kind"] == "video":
                ref["use_soundtrack"] = bool(r.get("use_soundtrack", True))
            refs.append(ref)
    frame = lambda k: raw.get(k) if ASSET_RE.match(str(raw.get(k) or "")) else None  # noqa: E731
    dw = raw.get("drafted_with")
    return {
        "id": raw["id"] if ID_RE.match(str(raw.get("id", ""))) else "p_" + uuid.uuid4().hex[:8],
        "title": str(raw.get("title") or "").strip()[:120],
        "enabled": bool(raw.get("enabled", True)),
        "mode": mode,
        "prompt_mode": "auto" if raw.get("prompt_mode") == "auto" else "final",
        "idea": str(raw.get("idea") or ""),
        "prompt": str(raw.get("prompt") or ""),
        "aspect": raw.get("aspect") if raw.get("aspect") in ASPECTS else "9:16",
        "duration": round(_num(raw.get("duration"), 5.0, *DURATION) * 2) / 2,
        "seed": seed,
        "count": _num(raw.get("count"), 1, *COUNT, cast=int),
        "compare": bool(raw.get("compare", False)),
        "recipe": normalize_recipe(raw.get("recipe"), FAMILY_OF_MODE[mode]),
        "start_image": frame("start_image"),
        "end_image": frame("end_image"),
        "refs": refs,
        "drafted_with": dw if isinstance(dw, dict) else None,
        "notes": str(raw.get("notes") or ""),
    }


def strict_item(item: dict) -> dict:
    """What goes in an exported batch: only the fields the item's mode uses."""
    it = normalize_item(item)
    if it["mode"] != "i2v":
        it["start_image"] = it["end_image"] = None
    if it["mode"] != "r2v":
        it["refs"] = []
    if it["prompt_mode"] == "final" and it["mode"] == "i2v":
        it["prompt"] = align_keyframes(it, it["prompt"])
    it["frames"] = frame_count(it["duration"])
    it["clip_seconds"] = round(clip_seconds(it), 3)
    return it


def used_assets(item: dict) -> list[str]:
    ids = [item.get("start_image"), item.get("end_image")] if item.get("mode") == "i2v" else []
    if item.get("mode") == "r2v":
        ids += [r["asset"] for r in item.get("refs") or []]
    return [a for a in ids if a]


# ----------------------------------------------------------------------------- validation

def validate(b: dict, root: Path | None = None) -> list[dict]:
    """[{level: error|warning, item: id|None, msg}]. Errors on enabled items block export."""
    issues: list[dict] = []
    add = lambda level, item, msg: issues.append({"level": level, "item": item, "msg": msg})  # noqa: E731
    assets = b.get("assets") or {}
    seen = set()
    if not b.get("items"):
        add("warning", None, "The batch has no prompts yet.")
    for raw in b.get("items") or []:
        it = normalize_item(raw)
        iid = it["id"]
        if iid in seen:
            add("error", iid, "Two prompts share this id.")
        seen.add(iid)
        if it["prompt_mode"] == "final" and not it["prompt"].strip():
            add("error", iid, "No prompt yet. Draft or write one, or switch to Auto on the pod.")
        if it["prompt_mode"] == "auto" and not it["idea"].strip():
            add("error", iid, "Auto on the pod needs an idea.")
        if it["mode"] == "i2v" and not (it["start_image"] or it["end_image"]):
            add("error", iid, "Image mode needs a start frame, an end frame, or both.")
        if it["mode"] == "r2v":
            if not it["refs"]:
                add("error", iid, "Reference mode needs at least one reference.")
            for kind, most in MAX_REFS.items():
                if sum(r["kind"] == kind for r in it["refs"]) > most:
                    add("error", iid, f"At most {most} {kind} references.")
        for aid in used_assets(it):
            a = assets.get(aid)
            if not a:
                add("error", iid, f"Asset {aid} is missing from the batch.")
                continue
            if root is not None and not (root / a["file"]).is_file():
                add("error", iid, f"File for {a.get('name') or aid} is missing on disk.")
        for key in ("start_image", "end_image"):
            if it["mode"] == "i2v" and it[key] and (assets.get(it[key]) or {}).get("kind") not in (None, "image"):
                add("error", iid, "Frames must be images.")
        for r in it["refs"] if it["mode"] == "r2v" else []:
            a = assets.get(r["asset"])
            if a and a.get("kind") != r["kind"]:
                add("error", iid, f"{a.get('name')} is a {a.get('kind')}, not a {r['kind']}.")
        rec = it["recipe"]
        if rec.get("error"):
            add("error", iid, f"Recipe: {rec['error']}")
        if rec["id"] not in (None, "custom") and rec["id"] not in (RECIPES.get(FAMILY_OF_MODE[it["mode"]], {}).get("recipes") or {}):
            add("warning", iid, f"Recipe '{rec['id']}' isn't one of Studio's built-ins; the pod must have it "
                                + ("(its values here are the fallback)." if rec.get("values") else "or the prompt won't queue."))
        av = RECIPES.get("ref2v", {}).get("av_recipe")
        if (it["mode"] == "r2v" and not it["compare"] and rec["id"] not in (None, av) and av
                and any(r["kind"] in ("video", "audio") for r in it["refs"])):
            add("warning", iid, "Video/audio reference with a recipe other than the audio/video one "
                                f"({RECIPES['ref2v']['recipes'].get(av, {}).get('label', av)}); Studio would normally switch.")
        if it["prompt_mode"] == "final" and it["prompt"].strip():
            dw = it["drafted_with"] or {}
            changed = [k for k in ("aspect", "duration") if k in dw and dw[k] != it[k]]
            if dw.get("mode") and dw["mode"] != it["mode"]:
                changed.append("mode")
            if changed:
                add("warning", iid, f"{' and '.join(changed).capitalize()} changed after the prompt was drafted; "
                                    "Tweak or redraft so the timing and framing still fit.")
            if it["mode"] == "r2v":
                have = {"Picture": 0, "Video": 0, "Audio": 0}
                for t in reference_tags(it["refs"]):
                    for kind, n in TAG_RE.findall(t):
                        have[kind] = max(have[kind], int(n))
                missing = sorted({f"<{k} {n}>" for k, n in TAG_RE.findall(it["prompt"]) if int(n) > have[k]})
                if missing:
                    add("warning", iid, f"The prompt mentions {', '.join(missing)} but there's no such reference.")
    return issues


# ----------------------------------------------------------------------------- assets

def kind_of(name: str) -> str:
    return KIND_OF_EXT.get(Path(name).suffix.lower(), "other")


def add_asset(bid: str, name: str, stream, length: int) -> dict:
    """Stream an upload into the batch. Assets are content-addressed (a_ + sha256[:12]), so the
    same file added twice is stored once, and the id is the same in every batch and on the pod."""
    name = Path(str(name or "file")).name[:150]
    kind = kind_of(name)
    if kind == "other":
        raise PlanError(f"{name}: not a file Studio accepts ({', '.join(sorted(KIND_OF_EXT))})")
    folder = batch_dir(bid) / "assets"
    folder.mkdir(parents=True, exist_ok=True)
    h, size = hashlib.sha256(), 0
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".up-")
    try:
        with os.fdopen(fd, "wb") as f:
            left = length
            while left > 0:
                chunk = stream.read(min(1 << 20, left))
                if not chunk:
                    break
                left -= len(chunk)
                size += len(chunk)
                h.update(chunk)
                f.write(chunk)
        if size != length:
            raise PlanError("upload was cut short")
        sha = h.hexdigest()
        aid = "a_" + sha[:12]
        ext = Path(name).suffix.lower()
        with _lock:
            b = load_batch(bid)
            if aid not in b["assets"]:
                os.replace(tmp, folder / f"{aid}{ext}")
                b["assets"][aid] = {"file": f"assets/{aid}{ext}", "kind": kind, "name": name, "sha256": sha,
                                    "bytes": size, "label": Path(name).stem[:60]}
                save_batch(b)
            return {"id": aid, **b["assets"][aid]}
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_preview(bid: str, aid: str, data: bytes) -> None:
    """A ≤1536px JPEG made by the page: what the pod sends OpenRouter for an image."""
    if not ASSET_RE.match(aid) or not data.startswith(b"\xff\xd8"):
        raise PlanError("bad preview")
    p = batch_dir(bid) / ".cache" / f"{aid}.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def delete_asset(bid: str, aid: str) -> None:
    with _lock:
        b = load_batch(bid)
        if any(aid in (i.get("start_image"), i.get("end_image")) or any(r.get("asset") == aid for r in i.get("refs") or [])
               for i in b["items"]):
            raise PlanError("a prompt still uses this file")
        a = b["assets"].pop(aid, None)
        if a:
            (batch_dir(bid) / a["file"]).unlink(missing_ok=True)
            (batch_dir(bid) / ".cache" / f"{aid}.jpg").unlink(missing_ok=True)
        save_batch(b)


def _data_url(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _image_part(bid: str, b: dict, aid: str) -> dict:
    prev = batch_dir(bid) / ".cache" / f"{aid}.jpg"
    a = b["assets"].get(aid)
    if not a:
        raise PlanError(f"asset {aid} is missing")
    if prev.is_file():
        url = _data_url(prev, "image/jpeg")
    else:
        ext = Path(a["file"]).suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp"):
            raise PlanError(f"{a['name']}: open the batch in the page once so it can make a preview")
        url = _data_url(batch_dir(bid) / a["file"], MIME[ext])
    return {"type": "image_url", "image_url": {"url": url}}


# ----------------------------------------------------------------------------- drafting

def _job(item: dict) -> dict:
    it = normalize_item(item)
    return {**it, "megapixels": float(settings().get("draft_megapixels") or 0.7)}


def _keyframes(bid: str, b: dict, job: dict) -> list[dict]:
    task, secs, parts = keyframe_task(job), f"{clip_seconds(job):.2f}", []
    frames = {"i2v": [("<Picture 1>, the first frame (0.00 s):", "start_image")],
              "fl2v": [("Picture 1, the first frame (0.00 s):", "start_image"),
                       (f"Picture 2, the last frame ({secs} s):", "end_image")],
              "l2v": [(f"<Picture 1>, the last frame ({secs} s):", "end_image")]}.get(task, [])
    for label, key in frames:
        parts += [{"type": "text", "text": label}, _image_part(bid, b, job[key])]
    return parts


def _r2v_content(bid: str, b: dict, job: dict) -> list[dict]:
    """The layout MiniMaxRefPack's prompt writer sends OpenRouter: a manifest, then each
    reference labelled with its tag. Videos go whole (soundtrack inside), audio inline."""
    refs = job.get("refs") or []
    for kind, most in MAX_REFS.items():
        if sum(r.get("kind") == kind for r in refs) > most:
            raise PlanError(f"at most {most} {kind} references")
    tags = reference_tags(refs)
    order = [i for k in ("image", "video", "audio") for i, r in enumerate(refs) if r.get("kind") == k]
    manifest, parts = [], []
    for i in order:
        r, tag = refs[i], tags[i]
        a = b["assets"].get(r["asset"])
        if not a:
            raise PlanError(f"asset {r['asset']} is missing")
        name, path = a.get("name") or "file", batch_dir(bid) / a["file"]
        manifest.append(f"{tag}: {name}")
        if r["kind"] == "image":
            parts += [{"type": "text", "text": f"image_reference {tag} ({name}) - the next image:"},
                      _image_part(bid, b, r["asset"])]
        elif r["kind"] == "video":
            video_tag, _, audio_tag = tag.partition("> ")
            video_tag = video_tag if not audio_tag else video_tag + ">"
            parts += [{"type": "text", "text": f"video_reference {video_tag} ({name}) - the next video, whole:"},
                      {"type": "video_url", "video_url": {"url": _data_url(path, MIME.get(path.suffix.lower(), "video/mp4"))}}]
            if audio_tag:
                manifest.append(f"  ({audio_tag}: the soundtrack inside {video_tag})")
        else:
            fmt = {".wav": "wav", ".mp3": "mp3"}.get(path.suffix.lower())
            parts.append({"type": "text", "text": f"audio_reference {tag} ({name}) - the next audio clip:"})
            parts.append({"type": "input_audio", "input_audio": {"data": base64.b64encode(path.read_bytes()).decode("ascii"),
                                                                 "format": fmt}}
                         if fmt else {"type": "text", "text": f"{tag}: audio reference {name} (only wav and mp3 are sent)"})
    width, height = resolution(job.get("aspect", "9:16"), float(job.get("megapixels", 0.7)))
    g = math.gcd(width, height)
    text = (f"USER DIRECTION:\n{job.get('idea', '')}\n\nTARGET FORMAT:\n"
            f"frame: {width} x {height} (aspect ratio {width // g}:{height // g})\n"
            f"duration: {clip_seconds(job):.3f} seconds")
    if manifest:
        text += "\n\nReference manifest:\n" + "\n".join(manifest)
    return [{"type": "text", "text": text}] + parts


def _rules(job: dict) -> str:
    if job["mode"] == "i2v":
        return PROMPTS.get(f"{keyframe_task(job)}_auto") or PROMPTS["i2v_auto"]
    return PROMPTS[f"{job['mode']}_auto"]


def _check(job: dict) -> None:
    if job["mode"] == "i2v" and not (job.get("start_image") or job.get("end_image")):
        raise PlanError("add a start frame, an end frame, or both")
    if job["mode"] == "r2v" and not job.get("refs"):
        raise PlanError("add at least one reference")


def _drafted_with(job: dict) -> dict:
    s = settings()
    return {"model": s["model"], "reasoning_effort": s["reasoning_effort"], "megapixels": job["megapixels"],
            "mode": job["mode"], "aspect": job["aspect"], "duration": job["duration"],
            "system_prompts_version": SYSTEM_PROMPTS_VERSION, "at": now_iso()}


def draft(bid: str, item: dict) -> dict:
    b, job = load_batch(bid), _job(item)
    _check(job)
    if not job["idea"].strip():
        raise PlanError("write an idea first")
    if job["mode"] == "r2v":
        content = _r2v_content(bid, b, job)
    else:
        content = ([{"type": "text", "text": f"USER DIRECTION:\n{job['idea']}\n\n{format_block(job)}"}]
                   + _keyframes(bid, b, job))
    text = align_keyframes(job, _openrouter([{"role": "system", "content": _rules(job)},
                                             {"role": "user", "content": content}]))
    return {"prompt": text, "drafted_with": _drafted_with(job)}


def tweak(bid: str, item: dict, request: str) -> dict:
    b, job = load_batch(bid), _job(item)
    _check(job)
    prompt, request = job["prompt"].strip(), str(request or "").strip()
    if not prompt:
        raise PlanError("there's no prompt to tweak yet")
    if not request:
        raise PlanError("say what to change")
    system = PROMPTS["refine"] + "\n\n# PROMPT RULES\n\n" + _rules(job)
    content = [{"type": "text", "text": f"CHANGE REQUEST:\n{request}\n\n{format_block(job)}\n\nCURRENT PROMPT:\n{prompt}"}]
    if job["mode"] == "i2v":
        content += _keyframes(bid, b, job)
    elif job["mode"] == "r2v":
        refs = job["refs"]
        for tag, r in zip(reference_tags(refs), refs):
            if r["kind"] == "image":
                content += [{"type": "text", "text": f"image_reference {tag} - the next image:"}, _image_part(bid, b, r["asset"])]
            else:
                content.append({"type": "text", "text": f"{tag}: a {r['kind']} reference (not attached here)"})
    text = align_keyframes(job, _openrouter([{"role": "system", "content": system}, {"role": "user", "content": content}]))
    return {"prompt": text, "drafted_with": _drafted_with(job)}


def _openrouter(messages: list[dict]) -> str:
    key = api_key()
    if not key:
        raise PlanError("add your OpenRouter key (top right)")
    s = settings()
    payload = {"model": s["model"], "messages": messages, "max_tokens": 8192}
    if s.get("reasoning_effort") in ("none", "low", "medium", "high"):
        payload["reasoning"] = {"effort": s["reasoning_effort"]}
    req = urllib.request.Request(OPENROUTER_URL, data=json.dumps(payload).encode(), method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "X-Title": "MMH3 Batch Planner"})
    try:
        with urllib.request.urlopen(req, timeout=240) as r:
            body = json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            msg = (json.loads(e.read() or b"{}").get("error") or {}).get("message")
        except ValueError:
            msg = None
        raise PlanError("OpenRouter rejected the key" if e.code == 401 else f"OpenRouter {e.code}: {msg or e.reason}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise PlanError(f"can't reach OpenRouter ({getattr(e, 'reason', e)})") from None
    if isinstance(body, dict) and body.get("error"):
        err = body["error"]
        raise PlanError(f"OpenRouter: {err.get('message') if isinstance(err, dict) else err}")
    try:
        text = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise PlanError(f"OpenRouter returned no text: {str(body)[:200]}") from None
    if isinstance(text, list):
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    text = str(text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rstrip()
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    if not text:
        raise PlanError("OpenRouter returned an empty prompt; try again")
    return text


# ----------------------------------------------------------------------------- export / import

def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(s or "").lower()).strip("-")[:48] or "batch"


def export_doc(b: dict) -> dict:
    """The batch.json that goes in the zip: canonical items, only the assets they use."""
    items = [strict_item(i) for i in b["items"]]
    keep = {a for it in items for a in used_assets(it)}
    assets = {aid: {k: a[k] for k in ("file", "kind", "name", "sha256", "bytes", "label") if k in a}
              for aid, a in b["assets"].items() if aid in keep}
    return {"format": FORMAT, "version": FORMAT_VERSION, "id": b["id"], "name": b.get("name") or "Untitled",
            "notes": b.get("notes") or "", "created": b.get("created") or now_iso(), "exported": now_iso(),
            "generator": {"app": APP, "version": APP_VERSION, "system_prompts_version": SYSTEM_PROMPTS_VERSION},
            "assets": assets, "items": items}


def preview_md(doc: dict) -> str:
    """A readable copy for your phone. batch.json is the only thing an importer reads."""
    names = {"t2v": "Text", "i2v": "Image", "r2v": "Reference"}
    lines = [f"# {doc['name']}", "", f"{len(doc['items'])} prompts · exported {doc['exported']}", ""]
    if doc["notes"]:
        lines += [doc["notes"], ""]
    for n, it in enumerate(doc["items"], 1):
        rec = "Compare" if it["compare"] else it["recipe"]["label"]
        lines += [f"## {n}. {it['title'] or 'Untitled'}{'' if it['enabled'] else ' (off)'}", "",
                  f"{names[it['mode']]} · {it['clip_seconds']:.2f} s · {it['aspect']} · {rec} · "
                  f"seed {it['seed'] if it['seed'] is not None else 'random'} · ×{it['count']}", ""]
        files = [doc["assets"][a]["name"] for a in used_assets(it) if a in doc["assets"]]
        if files:
            lines += ["Files: " + ", ".join(files), ""]
        if it["prompt_mode"] == "auto":
            lines += ["Auto on the pod, from this idea:", "", "> " + it["idea"].replace("\n", "\n> "), ""]
        else:
            lines += ["```", it["prompt"], "```", ""]
    return "\n".join(lines)


def export_zip(bid: str, dest: Path) -> str:
    with _lock:
        b = load_batch(bid)
        root = batch_dir(bid)
        errors = [x for x in validate(b, root) if x["level"] == "error" and _enabled(b, x["item"])]
        if errors:
            raise PlanError(f"{len(errors)} problem(s) to fix before export")
        doc = export_doc(b)
        with zipfile.ZipFile(dest, "w") as z:
            z.writestr("batch.json", json.dumps(doc, indent=2, ensure_ascii=False), compress_type=zipfile.ZIP_DEFLATED)
            z.writestr("preview.md", preview_md(doc), compress_type=zipfile.ZIP_DEFLATED)
            for a in doc["assets"].values():
                z.write(root / a["file"], a["file"], compress_type=zipfile.ZIP_STORED)
    return f"{_slug(doc['name'])}.mmh3batch.zip"


def read_zip(path: Path) -> tuple[zipfile.ZipFile, dict]:
    """Open and check an exported batch (the same checks Studio's importer makes)."""
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise PlanError("not a zip file") from None
    total = 0
    for info in z.infolist():
        n = info.filename
        if n.startswith("/") or ".." in Path(n).parts or "\\" in n or ":" in n:
            raise PlanError(f"unsafe path in zip: {n}")
        if stat.S_ISLNK(info.external_attr >> 16):
            raise PlanError(f"symlink in zip: {n}")
        total += info.file_size
    if total > MAX_TOTAL:
        raise PlanError(f"zip unpacks to more than {MAX_TOTAL >> 20} MB")
    try:
        doc = json.loads(z.read("batch.json"))
    except KeyError:
        raise PlanError("no batch.json in the zip") from None
    except ValueError:
        raise PlanError("batch.json isn't valid JSON") from None
    if doc.get("format") != FORMAT:
        raise PlanError("not an MMH3 batch")
    if int(doc.get("version") or 0) > FORMAT_VERSION:
        raise PlanError(f"made by a newer planner (format v{doc.get('version')}); update this one")
    if not ID_RE.match(str(doc.get("id", ""))):
        raise PlanError("batch has a bad id")
    names = set(z.namelist())
    assets = doc.get("assets") or {}
    if not isinstance(assets, dict):
        raise PlanError("batch.json has invalid assets")
    for aid, a in assets.items():
        if (not isinstance(a, dict) or not ASSET_RE.match(aid)
                or a.get("file") not in names or not str(a.get("file")).startswith("assets/")):
            raise PlanError(f"asset {aid} is missing from the zip")
    return z, doc


def import_zip(path: Path, mode: str) -> dict:
    """mode: 'ask' (refuse if the id exists), 'replace' or 'copy'."""
    z, doc = read_zip(path)
    with z, _lock:
        bid = doc["id"]
        exists = (batches_root() / bid / "batch.json").is_file()
        if exists and mode == "ask":
            return {"conflict": True, "id": bid, "name": doc.get("name")}
        if exists and mode == "copy":
            bid = "b_" + uuid.uuid4().hex[:10]
            doc["name"] = (doc.get("name") or "Batch") + " (copy)"
        root = batches_root() / bid
        stage = batches_root() / f".tmp_{bid}_{uuid.uuid4().hex[:8]}"
        try:
            (stage / "assets").mkdir(parents=True, exist_ok=True)
            extracted = 0
            for aid, a in (doc.get("assets") or {}).items():
                h = hashlib.sha256()
                with z.open(a["file"]) as src, open(stage / a["file"], "wb") as dst:
                    while chunk := src.read(1 << 20):
                        extracted += len(chunk)
                        if extracted > MAX_TOTAL:
                            raise PlanError(f"zip unpacks to more than {MAX_TOTAL >> 20} MB")
                        h.update(chunk)
                        dst.write(chunk)
                if a.get("sha256") and h.hexdigest() != a["sha256"]:
                    raise PlanError(f"{a.get('name') or aid} is damaged in the zip")
            b = {"format": FORMAT, "version": FORMAT_VERSION, "id": bid, "name": doc.get("name") or "Imported",
                 "notes": doc.get("notes") or "", "created": doc.get("created") or now_iso(),
                 "updated": now_iso(),
                 "assets": doc.get("assets") or {}, "items": [normalize_item(i) for i in doc.get("items") or []]}
            _write(stage / "batch.json", b)
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)
            os.replace(stage, root)
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return {"id": bid, "name": b["name"]}


# ----------------------------------------------------------------------------- web

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def _send(self, code: int, body, ctype="application/json", headers=None) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _route(self):
        u = urlparse(self.path)
        return [unquote(p) for p in u.path.strip("/").split("/") if p], parse_qs(u.query)

    def _file(self, path: Path, mime: str) -> None:
        if not path.is_file():
            return self._send(404, {"error": "file not found"})
        size = path.stat().st_size
        rng = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range") or "")
        has_range = bool(rng and (rng.group(1) or rng.group(2)))
        start, end = 0, size - 1
        if has_range:
            if rng.group(1):
                start = int(rng.group(1))
                end = min(size - 1, int(rng.group(2))) if rng.group(2) else size - 1
            else:
                start = max(0, size - int(rng.group(2)))
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(206 if has_range else 200)
        self.send_header("Content-Type", mime)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "private, max-age=3600")
        if has_range:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _guard(self, fn):
        try:
            fn()
        except PlanError as e:
            self.close_connection = True  # an upload may not have been read to the end
            self._send(400, {"error": str(e)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # keep the page informed instead of hanging
            self.close_connection = True
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        self._guard(self._get)

    def do_POST(self):
        self._guard(self._post)

    def do_PUT(self):
        self._guard(self._put)

    def do_DELETE(self):
        self._guard(self._delete)

    def _get(self):
        parts, q = self._route()
        if not parts:
            return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        if parts == ["api", "state"]:
            s = settings()
            return self._send(200, {
                "key": bool(api_key()), "key_from_env": bool(os.environ.get("OPENROUTER_API_KEY")),
                "model": s["model"], "effort": s["reasoning_effort"], "draft_megapixels": s["draft_megapixels"],
                "batches": list_batches(), "recipes": recipe_catalog(), "aspects": list(ASPECTS),
                "limits": {"duration": DURATION, "count": COUNT, "refs": MAX_REFS},
                "exts": sorted(KIND_OF_EXT), "data": str(DATA), "system_prompts_version": SYSTEM_PROMPTS_VERSION,
                "version": APP_VERSION})
        if len(parts) == 3 and parts[:2] == ["api", "batches"]:
            b = load_batch(parts[2])
            return self._send(200, {"batch": b, "issues": validate(b, batch_dir(b["id"])),
                                    "previews": sorted(p.stem for p in (batch_dir(b["id"]) / ".cache").glob("*.jpg"))})
        if len(parts) == 4 and parts[:2] == ["api", "batches"] and parts[3] == "export.zip":
            fd, tmp = tempfile.mkstemp(suffix=".zip")
            os.close(fd)
            try:
                name = export_zip(parts[2], Path(tmp))
                p = Path(tmp)
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(p.stat().st_size))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(name)}")
                self.end_headers()
                if self.command != "HEAD":
                    with open(p, "rb") as f:
                        while chunk := f.read(1 << 20):
                            self.wfile.write(chunk)
            finally:
                Path(tmp).unlink(missing_ok=True)
            return
        if len(parts) == 3 and parts[0] == "asset":
            b = load_batch(parts[1])
            a = b["assets"].get(parts[2])
            if not a:
                return self._send(404, {"error": "no such asset"})
            if q.get("preview") and (batch_dir(b["id"]) / ".cache" / f"{parts[2]}.jpg").is_file():
                return self._file(batch_dir(b["id"]) / ".cache" / f"{parts[2]}.jpg", "image/jpeg")
            return self._file(batch_dir(b["id"]) / a["file"], MIME.get(Path(a["file"]).suffix.lower(), "application/octet-stream"))
        self._send(404, {"error": "not found"})

    def _post(self):
        parts, q = self._route()
        if parts == ["api", "settings"]:
            body, s = self._json(), settings()
            for k in ("key", "model", "reasoning_effort"):
                if isinstance(body.get(k), str):
                    s[k] = body[k].strip() or (DEFAULT_MODEL if k == "model" else s.get(k))
            if body.get("draft_megapixels") is not None:
                s["draft_megapixels"] = round(_num(body["draft_megapixels"], 0.7, 0.25, 1.2), 2)
            _write(DATA / "settings.json", s)
            return self._send(200, {"ok": True})
        if parts == ["api", "batches"]:
            return self._send(200, new_batch(self._json().get("name", "")))
        if parts == ["api", "import"]:
            n = int(self.headers.get("Content-Length") or 0)
            fd, tmp = tempfile.mkstemp(suffix=".zip")
            try:
                with os.fdopen(fd, "wb") as f:
                    left = n
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                return self._send(200, import_zip(Path(tmp), (q.get("mode") or ["ask"])[0]))
            finally:
                os.unlink(tmp)
        if len(parts) == 4 and parts[:2] == ["api", "batches"]:
            bid, action = parts[2], parts[3]
            if action == "duplicate":
                return self._send(200, duplicate_batch(bid))
            if action == "assets":
                name = (q.get("name") or ["file"])[0]
                return self._send(200, add_asset(bid, name, self.rfile, int(self.headers.get("Content-Length") or 0)))
            if action == "draft":
                return self._send(200, draft(bid, self._json().get("item") or {}))
            if action == "tweak":
                body = self._json()
                return self._send(200, tweak(bid, body.get("item") or {}, body.get("request") or ""))
        if len(parts) == 6 and parts[:2] == ["api", "batches"] and parts[3] == "assets" and parts[5] == "preview":
            load_batch(parts[2])
            n = int(self.headers.get("Content-Length") or 0)
            save_preview(parts[2], parts[4], self.rfile.read(n))
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})

    def _put(self):
        parts, _ = self._route()
        if len(parts) == 3 and parts[:2] == ["api", "batches"]:
            body = self._json()
            with _lock:
                b = load_batch(parts[2])
                if "name" in body:
                    b["name"] = str(body["name"] or "").strip()[:80] or "Untitled"
                if "notes" in body:
                    b["notes"] = str(body["notes"] or "")
                if isinstance(body.get("items"), list):
                    b["items"] = [normalize_item(i) for i in body["items"]]
                for aid, label in (body.get("labels") or {}).items():
                    if aid in b["assets"]:
                        b["assets"][aid]["label"] = str(label or "").strip()[:60]
                save_batch(b)
            return self._send(200, {"batch": b, "issues": validate(b, batch_dir(b["id"]))})
        self._send(404, {"error": "not found"})

    def _delete(self):
        parts, _ = self._route()
        if len(parts) == 3 and parts[:2] == ["api", "batches"]:
            delete_batch(parts[2])
            return self._send(200, {"ok": True})
        if len(parts) == 5 and parts[:2] == ["api", "batches"] and parts[3] == "assets":
            delete_asset(parts[2], parts[4])
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})


def main() -> None:
    global DATA
    ap = argparse.ArgumentParser(description="MMH3 Batch Planner")
    ap.add_argument("--port", type=int, default=7879)
    ap.add_argument("--data", help="folder for batches and settings (default: mmh3_planner_data next to this file)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    if args.data:
        DATA = Path(args.data).expanduser().resolve()
    batches_root().mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"MMH3 Batch Planner on {url}  (data: {DATA})  Ctrl+C to stop")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MMH3 Batch Planner</title><link rel="icon" href="data:,">
<style>
:root{--bg:#0f1319;--card:#171d26;--well:#0f141b;--line:#263040;--ink:#e8edf4;--ink2:#9aa7b8;--ink3:#6b7889;--acc:#f0a93b;--bad:#ef6b6b;--ok:#5bc38a;--warn:#f3c27a;--r:14px}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;z-index:5;background:rgba(15,19,25,.92);backdrop-filter:blur(8px);border-bottom:1px solid var(--line);display:flex;align-items:center;gap:10px;padding:10px 16px;min-height:56px}
header h1{font-size:17px;margin:0;letter-spacing:.2px;white-space:nowrap}header h1 span{color:var(--ink3);font-weight:500}
header .crumb{color:var(--ink2);font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.spacer{flex:1}
.wrap{max-width:1240px;margin:0 auto;padding:16px}
.cols{display:grid;grid-template-columns:330px minmax(0,1fr);gap:16px;align-items:start}
@media (max-width:900px){.cols{grid-template-columns:minmax(0,1fr)}.wrap{padding:10px}#pmode{min-width:0!important;flex:1 1 100%}}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:16px;margin-bottom:16px}
.sticky{position:sticky;top:72px}@media (max-width:900px){.sticky{position:static}}
h2{font-size:12.5px;text-transform:uppercase;letter-spacing:.08em;color:var(--ink2);margin:0 0 10px}
label.l{display:block;font-size:13px;color:var(--ink2);margin:14px 0 6px}
textarea,input[type=text],input[type=number],input[type=password],select{width:100%;background:var(--well);color:var(--ink);border:1px solid var(--line);border-radius:10px;padding:9px 11px;font:inherit}
input[type=number]{padding:7px 9px}
textarea{resize:vertical;min-height:84px}textarea.mono{min-height:300px;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
textarea:focus,input:focus,select:focus{outline:2px solid rgba(240,169,59,.5);border-color:transparent}
input[type=checkbox]{accent-color:var(--acc);width:16px;height:16px}
.seg{display:flex;background:var(--well);border:1px solid var(--line);border-radius:12px;padding:3px;gap:3px}
.seg button{flex:1;white-space:nowrap;background:none;border:0;color:var(--ink2);padding:8px;border-radius:9px;font:inherit;font-weight:600;cursor:pointer}
.seg button.on{background:var(--line);color:var(--ink)}.seg button:disabled{opacity:.45;cursor:default}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.row>*{flex:1;min-width:110px}.row>.fit{flex:0 0 auto;min-width:0}
.btn{background:#222b38;color:var(--ink);border:1px solid var(--line);border-radius:10px;padding:9px 14px;font:inherit;font-weight:600;cursor:pointer;white-space:nowrap;text-decoration:none;display:inline-flex;align-items:center;justify-content:center;gap:6px}
.btn:hover{border-color:#3a475a}.btn.primary{background:var(--acc);border-color:var(--acc);color:#1b1305}.btn.small{padding:5px 10px;font-size:13px}
.btn.ghost{background:none}.btn.danger{color:var(--bad)}.btn:disabled{opacity:.5;cursor:default}.btn.icon{padding:5px 8px;min-width:30px}
.note{font-size:12.5px;color:var(--ink3);margin:8px 0 0}.warn{color:var(--warn)}.bad{color:var(--bad)}.okc{color:var(--ok)}
.chip{display:inline-block;font-size:11px;font-weight:700;padding:1px 7px;border-radius:99px;background:#233046;color:#9cc3ff;margin-right:6px;vertical-align:1px}
.chip.auto{background:#2d2a1a;color:var(--warn)}.chip.off{background:#2a2f38;color:var(--ink3)}
/* home */
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
.bcard{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:14px;cursor:pointer;text-align:left;color:var(--ink);font:inherit}
.bcard:hover{border-color:#3a475a}.bcard h3{margin:0 0 4px;font-size:16px}.bcard .sub{font-size:12.5px;color:var(--ink3)}
.empty{color:var(--ink3);text-align:center;padding:40px 10px}
/* items list */
.items{display:flex;flex-direction:column;gap:6px;margin-top:6px}
.it{display:flex;gap:8px;align-items:center;border:1px solid var(--line);border-radius:11px;padding:8px 10px;background:var(--well);cursor:pointer}
.it.cur{border-color:var(--acc)}.it.dis{opacity:.55}
.it .n{color:var(--ink3);font-size:12px;width:20px;text-align:right;flex:0 0 auto}
.it .t{flex:1;min-width:0}.it .t b{display:block;font-size:13.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:600}
.it .t span{font-size:11.5px;color:var(--ink3)}
.st{width:9px;height:9px;border-radius:50%;flex:0 0 auto;background:var(--ok)}.st.w{background:var(--warn)}.st.e{background:var(--bad)}.st.o{background:#3b4656}
.it .mv{display:none;gap:2px}.it.cur .mv{display:flex}
/* media */
.frames{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.drop{position:relative;border:1.5px dashed #344156;border-radius:12px;min-height:120px;display:grid;place-items:center;text-align:center;color:var(--ink3);font-size:13px;cursor:pointer;overflow:hidden;background:var(--well);padding:6px}
.drop img{width:100%;height:100%;object-fit:contain;max-height:200px;display:block}
.x{position:absolute;top:6px;right:6px;background:rgba(0,0,0,.6);color:#fff;border:0;border-radius:99px;width:26px;height:26px;cursor:pointer;z-index:2}
.refs{display:grid;grid-template-columns:repeat(auto-fill,minmax(128px,1fr));gap:10px;margin-top:10px}
.ref{position:relative;background:var(--well);border:1px solid var(--line);border-radius:12px;overflow:hidden;font-size:12px}
.ref .media{height:92px;display:grid;place-items:center;background:#0a0e14;color:var(--ink3);font-size:22px}
.ref .media img,.ref .media video{width:100%;height:92px;object-fit:cover;display:block}
.ref .meta{padding:6px 8px}.ref .tag{color:var(--acc);font-weight:700}.ref .name{color:var(--ink3);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ref label{display:flex;gap:6px;align-items:center;margin-top:4px;color:var(--ink2)}
.ref .ord{display:flex;gap:4px;margin-top:4px}
.addref{border:1.5px dashed #344156;border-radius:12px;display:grid;place-items:center;min-height:150px;color:var(--ink3);cursor:pointer;background:none;font:inherit}
.dur{display:flex;align-items:center;gap:12px}.dur input{flex:1;accent-color:var(--acc)}.dur b{min-width:70px;text-align:right}
details.tune{margin-top:10px;border:1px solid var(--line);border-radius:12px;padding:8px 12px;background:var(--well)}
details.tune summary{cursor:pointer;color:var(--ink2);font-size:13.5px;font-weight:600}
.fields{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px 12px;margin-top:8px}
.fields label{font-size:12px;color:var(--ink2);display:block;margin-bottom:4px}
.fields .on{color:var(--acc)}
.sum{font-size:12.5px;color:var(--ink2);margin-top:8px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.issues{margin:0;padding:0;list-style:none}.issues li{font-size:13px;padding:6px 0;border-top:1px solid var(--line)}.issues li:first-child{border-top:0}
.issues a{color:inherit}
.save{font-size:12px;color:var(--ink3)}
.pick{display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:8px;max-height:52vh;overflow:auto;margin-top:10px}
.pick button{position:relative;background:var(--well);border:1px solid var(--line);border-radius:10px;padding:0;overflow:hidden;cursor:pointer;color:var(--ink);font:inherit;text-align:left}
.pick button:hover{border-color:var(--acc)}.pick button[disabled]{opacity:.35;cursor:default}
.pick .media{height:80px;display:grid;place-items:center;background:#0a0e14;font-size:22px;color:var(--ink3)}
.pick .media img,.pick .media video{width:100%;height:80px;object-fit:cover}
.pick .nm{font-size:11.5px;padding:4px 6px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.assets{display:flex;flex-direction:column;gap:6px;max-height:55vh;overflow:auto}
.asset{display:flex;gap:10px;align-items:center;border:1px solid var(--line);border-radius:10px;padding:6px;background:var(--well)}
.asset .media{width:54px;height:40px;flex:0 0 auto;border-radius:6px;overflow:hidden;display:grid;place-items:center;background:#0a0e14;color:var(--ink3)}
.asset .media img,.asset .media video{width:100%;height:100%;object-fit:cover}
.asset input{padding:5px 8px}
#toast{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);background:#222b38;border:1px solid var(--line);padding:10px 16px;border-radius:12px;opacity:0;transition:.2s;pointer-events:none;max-width:90vw;z-index:30}
#toast.on{opacity:1}#toast.bad{border-color:var(--bad);color:#ffd2d2}
.busy{position:relative;color:transparent!important}.busy::after{content:"";position:absolute;inset:0;margin:auto;width:16px;height:16px;border:2px solid var(--ink);border-right-color:transparent;border-radius:50%;animation:s .7s linear infinite}
.btn.primary.busy::after{border-color:#1b1305;border-right-color:transparent}
@keyframes s{to{transform:rotate(360deg)}}
dialog{background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:var(--r);width:min(560px,94vw);padding:18px}
dialog.wide{width:min(760px,94vw)}
dialog::backdrop{background:rgba(0,0,0,.6)}
dialog h2{margin-bottom:6px}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block;background:var(--bad)}.dot.ok{background:var(--ok)}
.hidden{display:none!important}
.dropping{outline:2px dashed var(--acc);outline-offset:-6px}
</style></head>
<body>
<header>
  <h1><a href="#/" style="color:inherit;text-decoration:none">MMH3 <span>Batch Planner</span></a></h1>
  <span class="crumb" id="crumb"></span>
  <span class="spacer"></span>
  <span class="save" id="saveState"></span>
  <button class="btn small ghost" id="setBtn"><span class="dot" id="keyDot"></span> Settings</button>
</header>
<div class="wrap" id="view"></div>

<dialog id="setDlg"><form method="dialog">
  <h2>Settings</h2>
  <label class="l">OpenRouter API key</label><input type="password" id="keyIn" placeholder="sk-or-…" autocomplete="off">
  <p class="note" id="keyNote"></p>
  <label class="l">Prompting model</label><input type="text" id="modelIn">
  <label class="l">Reasoning</label><select id="effortIn"><option>none</option><option>low</option><option>medium</option><option>high</option></select>
  <label class="l">Draft at this size</label><select id="mpIn"></select>
  <p class="note">The prompt writer is told the frame size. The real size is picked on the pod, so this only matters for drafting; keep it near what you usually render at.</p>
  <div class="row" style="margin-top:16px"><button class="btn ghost" value="cancel">Cancel</button><button class="btn primary" id="setSave" value="ok">Save</button></div>
</form></dialog>

<dialog id="dlg"></dialog>
<input type="file" id="picker" hidden>
<div id="toast"></div>

<script>
const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const MODES = { t2v: "Text", i2v: "Image", r2v: "Reference" };
const FAM = { t2v: "fl2v", i2v: "fl2v", r2v: "ref2v" };
const ASPECT_RATIO = { "9:16": [9, 16], "16:9": [16, 9], "1:1": [1, 1], "2:3": [2, 3], "3:2": [3, 2], "3:4": [3, 4], "4:3": [4, 3], "21:9": [21, 9] };
const SAMPLERS = ["euler", "euler_ancestral", "euler_cfg_pp", "heun", "dpm_2", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_sde", "dpmpp_3m_sde", "lcm", "res_multistep", "uni_pc", "ddim", "er_sde", "gradient_estimation"];
const SCHEDULERS = ["simple", "normal", "beta", "beta57", "bong_tangent", "karras", "exponential", "sgm_uniform", "linear_quadratic", "kl_optimal", "ddim_uniform"];
let S = {}, B = null, I = [], cur = null, previews = new Set(), undo = {}, saveT = null, saving = false, again = false;

// ------------------------------------------------------------------ helpers
function toast(msg, bad) { const t = $("#toast"); t.textContent = msg; t.className = "on" + (bad ? " bad" : ""); clearTimeout(t._h); t._h = setTimeout(() => t.className = "", bad ? 5000 : 2200); }
async function api(path, body, method) {
  const r = await fetch(path, { method: method || (body ? "POST" : "GET"), headers: { "Content-Type": "application/json" }, body: body ? JSON.stringify(body) : undefined });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
  return j;
}
async function raw(path, blob) {
  const r = await fetch(path, { method: "POST", body: blob });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
  return j;
}
async function busy(btn, fn) { btn.disabled = true; btn.classList.add("busy"); try { await fn(); } catch (e) { toast(e.message, true); } finally { btn.disabled = false; btn.classList.remove("busy"); } }
const uid = (p) => p + Array.from(crypto.getRandomValues(new Uint8Array(4)), (b) => b.toString(16).padStart(2, "0")).join("");
const frames = (s) => { let n = Math.max(5, Math.round(s * 24)); return n + ((5 - n % 17) % 17 + 17) % 17; };
const secs = (d) => (frames(d) / 24).toFixed(2);
function res(aspect, mp) { const [w, h] = ASPECT_RATIO[aspect]; const sc = Math.sqrt(mp * 1048576 / (w * h)); return [Math.round(w * sc / 32) * 32, Math.round(h * sc / 32) * 32]; }
function tags(refs) {
  const t = refs.map(() => ""); let p = 0, v = 0, a = 0;
  refs.forEach((r, i) => { if (r.kind === "image") t[i] = `<Picture ${++p}>`; });
  refs.forEach((r, i) => { if (r.kind === "video") { t[i] = `<Video ${++v}>`; if (r.use_soundtrack !== false) t[i] += ` <Audio ${++a}>`; } });
  refs.forEach((r, i) => { if (r.kind === "audio") t[i] = `<Audio ${++a}>`; });
  return t;
}
const kindOf = (name) => { const e = "." + String(name).split(".").pop().toLowerCase(); const x = S.exts || []; if (!x.includes(e)) return ""; return /\.(png|jpe?g|webp|bmp)$/.test(e) ? "image" : /\.(wav|mp3|flac|m4a|aac|ogg)$/.test(e) ? "audio" : "video"; };
const assetUrl = (aid, preview) => `/asset/${B.id}/${aid}${preview ? "?preview=1" : ""}`;
function thumb(aid) {
  const a = B.assets[aid]; if (!a) return "?";
  if (a.kind === "image") return `<img src="${assetUrl(aid, true)}" alt="" loading="lazy">`;
  if (a.kind === "video") return `<video src="${assetUrl(aid)}#t=0.1" muted playsinline preload="metadata"></video>`;
  return "♪";
}
const item = () => B && B.items.find((x) => x.id === cur);
function issuesFor(id) { return I.filter((x) => x.item === id); }
function status(it) {
  if (!it.enabled) return "o";
  const is = issuesFor(it.id);
  return is.some((x) => x.level === "error") ? "e" : is.length ? "w" : "";
}
function snippet(it) { return it.title || (it.idea || it.prompt || "").replace(/\s+/g, " ").slice(0, 60) || "Untitled"; }

// ------------------------------------------------------------------ recipes
const fam = (it) => S.recipes[FAM[it.mode]];
const builtin = (f, id) => f.recipes.find((r) => r.id === id);
const VKEYS = ["lora", "strength", "steps", "sampler", "scheduler", "shift", "extend", "ref_image_size"];
function baseValues(r) { const o = {}; VKEYS.forEach((k) => { if (r[k] !== undefined && r[k] !== null) o[k] = JSON.parse(JSON.stringify(r[k])); }); if (r.lora === null) o.lora = null; return o; }
function effective(it) {  // client-side mirror of the server's recipe values, for the summary line
  const rec = it.recipe || {}, f = fam(it);
  if (!rec.id) return null;
  if (rec.id === "custom") return rec.values || {};
  const b = builtin(f, rec.id);
  if (!b) return rec.values;
  const v = baseValues(b);
  Object.entries(rec.overrides || {}).forEach(([k, x]) => { if ((k === "shift" || k === "extend") && x === "off") delete v[k]; else v[k] = x; });
  return v;
}
function summary(v, f) {
  if (!v) return "";
  const p = [`${v.steps} steps`, `${v.sampler}/${v.scheduler}`];
  p.push(v.lora ? `${f.turbo[v.lora] || v.lora} @ ${(+v.strength).toFixed(2)}` : "no turbo LoRA");
  p.push(v.shift ? `shift ${v.shift[0]}/${v.shift[1]}` : "default shift");
  if (v.extend) p.push(`+${v.extend.steps} passes ${v.extend.start}→${v.extend.end}`);
  if (v.ref_image_size) p.push(`refs ${v.ref_image_size}`);
  return p.join(" · ");
}
function podDefaultNote(it) {
  const f = fam(it), d = builtin(f, f.default), av = f.av_recipe && builtin(f, f.av_recipe);
  const hasAv = it.mode === "r2v" && it.refs.some((r) => r.kind === "video" || r.kind === "audio");
  if (hasAv && av) return `Uses the pod's audio/video recipe (${av.label} unless you changed it), like Create does when a reference has video or audio.`;
  return `Uses whatever the pod's default is when you queue (${d ? d.label : f.default} unless you changed it).`;
}

// ------------------------------------------------------------------ routing
window.onhashchange = route;
async function route() {
  await flush();
  const m = location.hash.match(/^#\/b\/([\w-]+)(?:\/([\w-]+))?/);
  if (!m) { B = null; cur = null; return home(); }
  if (!B || B.id !== m[1]) {
    try { const r = await api(`/api/batches/${m[1]}`); B = r.batch; I = r.issues; previews = new Set(r.previews); undo = {}; }
    catch (e) { toast(e.message, true); location.hash = "#/"; return; }
    makePreviews();
  }
  cur = m[2] && B.items.some((x) => x.id === m[2]) ? m[2] : (B.items[0] || {}).id || null;
  batchView();
}
const go = (bid, iid) => { location.hash = `#/b/${bid}${iid ? "/" + iid : ""}`; };

// ------------------------------------------------------------------ home
async function home() {
  S = await api("/api/state"); $("#keyDot").classList.toggle("ok", S.key);
  $("#crumb").textContent = ""; $("#saveState").textContent = "";
  const bs = S.batches;
  $("#view").innerHTML = `
    <div class="row" style="margin-bottom:14px"><h2 class="fit" style="margin:0">Batches</h2><span class="spacer"></span>
      <button class="btn fit" id="impBtn">Import zip</button><button class="btn primary fit" id="newB">New batch</button></div>
    ${bs.length ? `<div class="grid">${bs.map((b) => `<button class="bcard" data-b="${b.id}"><h3>${esc(b.name)}</h3>
      <div class="sub">${b.enabled}${b.enabled !== b.items ? ` of ${b.items}` : ""} prompt${b.items === 1 ? "" : "s"} · ${b.seconds} s of video</div>
      <div class="sub">${b.errors ? `<span class="bad">${b.errors} to fix</span> · ` : b.items ? `<span class="okc">ready</span> · ` : ""}${b.updated ? new Date(b.updated).toLocaleString() : ""}</div></button>`).join("")}</div>`
      : `<div class="card empty">No batches yet. Start one, add prompts and their files, then export a zip to import on the pod.</div>`}
    <p class="note">Stored in ${esc(S.data)}</p>`;
  $$("[data-b]").forEach((b) => b.onclick = () => go(b.dataset.b));
  $("#newB").onclick = async () => { try { const b = await api("/api/batches", { name: "New batch" }); go(b.id); } catch (e) { toast(e.message, true); } };
  $("#impBtn").onclick = importZip;
}

// ------------------------------------------------------------------ batch view
function batchView() {
  $("#crumb").textContent = "› " + (B.name || "Untitled");
  $("#view").innerHTML = `<div class="cols">
    <aside class="sticky">
      <div class="card">
        <input type="text" id="bName" value="${esc(B.name)}" placeholder="Batch name" style="font-weight:700;font-size:16px">
        <textarea id="bNotes" placeholder="Notes (optional)" style="min-height:52px;margin-top:8px">${esc(B.notes || "")}</textarea>
        <div class="row" style="margin-top:10px"><button class="btn primary" id="expBtn">Export zip</button><button class="btn fit" id="moreBtn">More…</button></div>
        <p class="note" id="bSum"></p>
      </div>
      <div class="card">
        <div class="row"><h2 class="fit" style="margin:0">Prompts</h2><span class="spacer"></span><button class="btn small fit" id="addBtn">+ Add</button></div>
        <div class="items" id="items"></div>
      </div>
    </aside>
    <section id="editor"></section></div>`;
  $("#bName").oninput = (e) => { B.name = e.target.value; $("#crumb").textContent = "› " + (B.name || "Untitled"); scheduleSave(); };
  $("#bNotes").oninput = (e) => { B.notes = e.target.value; scheduleSave(); };
  $("#addBtn").onclick = addItem;
  $("#expBtn").onclick = (e) => busy(e.currentTarget, exportZip);
  $("#moreBtn").onclick = moreMenu;
  renderList(); renderEditor();
}
function renderList() {
  const box = $("#items"); if (!box) return;
  box.innerHTML = B.items.length ? B.items.map((it, n) => `<div class="it ${it.id === cur ? "cur" : ""} ${it.enabled ? "" : "dis"}" data-i="${it.id}">
      <span class="n">${n + 1}</span><span class="st ${status(it)}"></span>
      <div class="t"><b>${esc(snippet(it))}</b><span><span class="chip ${it.enabled ? (it.prompt_mode === "auto" ? "auto" : "") : "off"}">${MODES[it.mode]}${it.prompt_mode === "auto" ? " · auto" : ""}</span>${secs(it.duration)} s · ${it.aspect}${it.count > 1 ? ` · ×${it.count}` : ""}</span></div>
      <div class="mv"><button class="btn small icon ghost" data-up="${n}" title="Move up">↑</button><button class="btn small icon ghost" data-dn="${n}" title="Move down">↓</button></div></div>`).join("")
    : `<p class="note">No prompts yet.</p>`;
  $$("[data-i]", box).forEach((el) => el.onclick = (e) => { if (e.target.closest("button")) return; go(B.id, el.dataset.i); });
  $$("[data-up]", box).forEach((b) => b.onclick = () => move(+b.dataset.up, -1));
  $$("[data-dn]", box).forEach((b) => b.onclick = () => move(+b.dataset.dn, 1));
  const on = B.items.filter((x) => x.enabled), clips = on.reduce((a, x) => a + (x.compare ? (fam(x).compare.length || 1) : x.count), 0);
  const total = on.reduce((a, x) => a + frames(x.duration) / 24 * (x.compare ? (fam(x).compare.length || 1) : x.count), 0);
  const errs = I.filter((x) => x.level === "error" && (!x.item || on.some((i) => i.id === x.item))).length;
  $("#bSum").innerHTML = `${on.length} prompt${on.length === 1 ? "" : "s"} → ${clips} clip${clips === 1 ? "" : "s"}, ${total.toFixed(1)} s of video. ${errs ? `<span class="bad">${errs} to fix before export.</span>` : on.length ? `<span class="okc">Ready to export.</span>` : ""}`;
}
function move(n, d) {
  const m = n + d; if (m < 0 || m >= B.items.length) return;
  [B.items[n], B.items[m]] = [B.items[m], B.items[n]]; scheduleSave(); renderList();
}
function newItem(from) {
  const f = from || {};
  return { id: uid("p_"), title: "", enabled: true, mode: f.mode || "t2v", prompt_mode: f.prompt_mode || "final", idea: "", prompt: "",
    aspect: f.aspect || "9:16", duration: f.duration || 5, seed: null, count: f.count || 1, compare: false,
    recipe: f.recipe ? JSON.parse(JSON.stringify(f.recipe)) : { id: null }, start_image: null, end_image: null, refs: [], drafted_with: null, notes: "" };
}
function addItem() {
  const it = newItem(item() || B.items[B.items.length - 1]);
  const at = B.items.findIndex((x) => x.id === cur);
  B.items.splice(at < 0 ? B.items.length : at + 1, 0, it); scheduleSave(); go(B.id, it.id);
}

// ------------------------------------------------------------------ editor
function renderEditor() {
  const ed = $("#editor"); if (!ed) return;
  const it = item();
  if (!it) { ed.innerHTML = `<div class="card empty">Add a prompt to start.<br><br><button class="btn primary" id="add2">+ Add prompt</button></div>`; $("#add2").onclick = addItem; return; }
  const f = fam(it), [w, h] = res(it.aspect, S.draft_megapixels || 0.7), rec = it.recipe || { id: null };
  const recOpts = [`<option value="">Pod default</option>`].concat(f.recipes.map((r) => `<option value="${esc(r.id)}" ${rec.id === r.id ? "selected" : ""}>${esc(r.label)}</option>`),
    [`<option value="custom" ${rec.id === "custom" ? "selected" : ""}>Custom…</option>`,
     `<option value="__pod" ${rec.id && rec.id !== "custom" && !builtin(f, rec.id) ? "selected" : ""}>One of my pod recipes (by id)…</option>`]);
  const u = undo[it.id] || [];
  ed.innerHTML = `
  <div class="card">
    <div class="row"><input type="text" id="title" value="${esc(it.title)}" placeholder="Name (optional)" style="flex:3;font-weight:600">
      <label class="fit row" style="gap:6px;min-width:0;color:var(--ink2);font-size:13.5px"><input type="checkbox" id="enabled" ${it.enabled ? "checked" : ""}> In batch</label>
      <button class="btn small fit" id="dupBtn" title="Duplicate">Duplicate</button><button class="btn small ghost danger fit" id="delBtn">Delete</button></div>
    <div class="seg" id="modes" style="margin-top:12px">${Object.entries(MODES).map(([m, n]) => `<button data-m="${m}" class="${it.mode === m ? "on" : ""}">${n}</button>`).join("")}</div>
    ${it.mode === "i2v" ? `<label class="l">Frames <span class="note" style="margin:0">— start, end, or both</span></label>
      <div class="frames">${["start_image", "end_image"].map((k) => `<div class="drop" data-frame="${k}">${it[k] ? `${thumb(it[k])}<button class="x" data-clr="${k}" title="Remove">✕</button>` : `${k === "start_image" ? "Start" : "End"} frame<br>tap or drop an image`}</div>`).join("")}</div>` : ""}
    ${it.mode === "r2v" ? `<label class="l">References <span class="note" style="margin:0">— up to 9 images, 3 videos, 3 audio. Order sets the tags.</span></label>
      <div class="refs" id="refs">${refCards(it)}<button class="addref" id="addRef">+ Add<br>references</button></div>` : ""}
    <label class="l" for="idea">Idea</label>
    <textarea id="idea" placeholder="${it.mode === "r2v" ? "Use the tags: “&lt;Picture 1&gt; walks into &lt;Picture 2&gt;…”" : "What happens, who's in it, how it sounds…"}">${esc(it.idea)}</textarea>
  </div>

  <div class="card">
    <div class="row"><h2 class="fit" style="margin:0">Prompt</h2><span class="spacer"></span>
      <div class="seg fit" id="pmode" style="min-width:260px"><button data-pm="final" class="${it.prompt_mode === "final" ? "on" : ""}">Write it now</button><button data-pm="auto" class="${it.prompt_mode === "auto" ? "on" : ""}">Auto on the pod</button></div></div>
    ${it.prompt_mode === "auto" ? `<p class="note">Studio drafts this one from the idea when it's queued, with the pod's prompting model and the real frame size. Nothing to do here.</p>
      ${it.prompt.trim() ? `<p class="note">A prompt written earlier is kept but won't be used while this is on Auto.</p>` : ""}`
    : `<textarea class="mono" id="prompt" placeholder="Draft one from the idea, or paste / write a prompt.">${esc(it.prompt)}</textarea>
    <div class="row" style="margin-top:10px">
      <button class="btn primary fit" id="draftBtn">${it.prompt.trim() ? "Redraft" : "Draft from idea"}</button>
      <input type="text" id="tweakReq" placeholder="Tweak: “make it night”, “add a second shot”…" style="flex:3">
      <button class="btn fit" id="tweakBtn">Tweak</button>
      <button class="btn small fit" id="undoBtn" ${u.length ? "" : "disabled"}>Undo</button><button class="btn small fit" id="copyBtn">Copy</button></div>
    <p class="note" id="dnote">${it.drafted_with ? `Drafted with ${esc(it.drafted_with.model)} at ${it.drafted_with.megapixels} MP, ${it.drafted_with.at ? new Date(it.drafted_with.at).toLocaleString() : ""}.` : ""}</p>`}
  </div>

  <div class="card">
    <h2>Format</h2>
    <div class="row">
      <div><label class="l" style="margin-top:0">Aspect</label><select id="aspect">${S.aspects.map((a) => `<option ${a === it.aspect ? "selected" : ""}>${a}</option>`).join("")}</select></div>
      <div style="flex:2"><label class="l" style="margin-top:0">Length <span class="note" style="margin:0">— fixed by the batch</span></label>
        <div class="dur"><input type="range" id="dur" min="${S.limits.duration[0]}" max="${S.limits.duration[1]}" step="0.5" value="${it.duration}"><b id="durLabel">${secs(it.duration)} s</b></div></div>
    </div>
    <p class="note" id="fmt">${frames(it.duration)} frames · ${w} × ${h} at ${S.draft_megapixels} MP for drafting; the pod picks the real size and model.</p>
  </div>

  <div class="card">
    <h2>Recipe</h2>
    <label class="row" style="gap:8px;color:var(--ink2);font-size:13.5px;margin-bottom:10px"><input type="checkbox" id="compare" class="fit" ${it.compare ? "checked" : ""}> <span>Compare: render once per recipe in the pod's Compare list, on one seed${f.compare.length ? ` (${f.compare.map((c) => (builtin(f, c) || { label: c }).label).join(", ")} by default)` : ""}</span></label>
    <div id="recBox" class="${it.compare ? "hidden" : ""}">
      <select id="recipe">${recOpts.join("")}</select>
      <div id="recDetail"></div>
    </div>
  </div>

  <div class="card">
    <h2>Run</h2>
    <div class="row">
      <div><label class="l" style="margin-top:0">Seed</label><input type="text" id="seed" value="${it.seed ?? ""}" placeholder="random" inputmode="numeric"></div>
      <div><label class="l" style="margin-top:0">How many</label><div class="seg" id="count">${[1, 2, 3, 4].map((n) => `<button data-c="${n}" class="${it.count === n ? "on" : ""}" ${it.compare ? "disabled" : ""}>${n}</button>`).join("")}</div></div>
    </div>
    <p class="note">${it.compare ? "Compare renders one clip per recipe." : it.count > 1 ? "The first clip uses the seed (or a random one); the others get new random seeds, like Create." : "Leave the seed empty for a random one on the pod."}</p>
    <label class="l">Notes</label><textarea id="notes" style="min-height:52px" placeholder="Just for you">${esc(it.notes)}</textarea>
  </div>

  <div class="card" id="issueCard"></div>`;
  wireEditor(it); renderRecipe(it); renderIssues();
}
function refCards(it) {
  const t = tags(it.refs);
  return it.refs.map((r, i) => { const a = B.assets[r.asset] || {}; return `<div class="ref">
    <div class="media">${thumb(r.asset)}</div><button class="x" data-rm="${i}" title="Remove">✕</button>
    <div class="meta"><div class="tag">${esc(t[i])}</div><div class="name" title="${esc(a.name)}">${esc(a.label || a.name || r.asset)}</div>
    ${r.kind === "video" ? `<label><input type="checkbox" data-snd="${i}" ${r.use_soundtrack !== false ? "checked" : ""}> use its sound</label>` : ""}
    <div class="ord"><button class="btn small icon ghost" data-ml="${i}" title="Earlier">←</button><button class="btn small icon ghost" data-mr="${i}" title="Later">→</button></div></div></div>`; }).join("");
}
function wireEditor(it) {
  const set = (k, v, structural, list = true) => { it[k] = v; scheduleSave(); if (list) renderList(); if (structural) renderEditor(); };
  $("#title").oninput = (e) => set("title", e.target.value, false, false);
  $("#enabled").onchange = (e) => set("enabled", e.target.checked);
  $("#dupBtn").onclick = () => { const c = JSON.parse(JSON.stringify(it)); c.id = uid("p_"); c.title = it.title ? it.title + " (copy)" : ""; B.items.splice(B.items.indexOf(it) + 1, 0, c); scheduleSave(); go(B.id, c.id); };
  $("#delBtn").onclick = () => { if (!confirm("Delete this prompt?")) return; const n = B.items.indexOf(it); B.items.splice(n, 1); scheduleSave(); const nx = B.items[n] || B.items[n - 1]; go(B.id, nx ? nx.id : ""); if (!nx) { cur = null; renderList(); renderEditor(); } };
  $$("#modes button").forEach((b) => b.onclick = () => {
    if (b.dataset.m === it.mode) return;
    if (FAM[b.dataset.m] !== FAM[it.mode]) it.recipe = (it.recipe && it.recipe.id) ? { id: null } : it.recipe;
    set("mode", b.dataset.m, true);
  });
  $$("[data-frame]").forEach((d) => {
    const k = d.dataset.frame;
    d.onclick = async (e) => { if (e.target.closest(".x")) return; const a = await pickAssets(["image"], 1); if (a.length) set(k, a[0], true); };
    dropTarget(d, async (fs) => { const a = await uploadFiles(fs.slice(0, 1), ["image"]); if (a.length) set(k, a[0], true); });
  });
  $$("[data-clr]").forEach((b) => b.onclick = (e) => { e.stopPropagation(); set(b.dataset.clr, null, true); });
  if (it.mode === "r2v") {
    const room = () => Object.fromEntries(Object.entries(S.limits.refs).map(([k, m]) => [k, m - it.refs.filter((r) => r.kind === k).length]));
    const addAssets = (ids) => { const left = room(); ids.forEach((aid) => { const k = B.assets[aid].kind; if (left[k] > 0) { it.refs.push({ asset: aid, kind: k, ...(k === "video" ? { use_soundtrack: true } : {}) }); left[k]--; } else toast(`At most ${S.limits.refs[k]} ${k} references`, true); }); set("refs", it.refs, true); };
    $("#addRef").onclick = async () => addAssets(await pickAssets(["image", "video", "audio"], 15));
    dropTarget($("#refs"), async (fs) => addAssets(await uploadFiles(fs, ["image", "video", "audio"])));
    $$("[data-rm]").forEach((b) => b.onclick = () => { it.refs.splice(+b.dataset.rm, 1); set("refs", it.refs, true); });
    $$("[data-snd]").forEach((c) => c.onchange = () => { it.refs[+c.dataset.snd].use_soundtrack = c.checked; set("refs", it.refs, true); });
    const swap = (i, j) => { if (j < 0 || j >= it.refs.length) return; [it.refs[i], it.refs[j]] = [it.refs[j], it.refs[i]]; set("refs", it.refs, true); };
    $$("[data-ml]").forEach((b) => b.onclick = () => swap(+b.dataset.ml, +b.dataset.ml - 1));
    $$("[data-mr]").forEach((b) => b.onclick = () => swap(+b.dataset.mr, +b.dataset.mr + 1));
  }
  $("#idea").oninput = (e) => set("idea", e.target.value, false, false);
  $$("#pmode button").forEach((b) => b.onclick = () => { if (b.dataset.pm !== it.prompt_mode) set("prompt_mode", b.dataset.pm, true); });
  if (it.prompt_mode === "final") {
    $("#prompt").oninput = (e) => set("prompt", e.target.value, false, false);
    $("#draftBtn").onclick = (e) => busy(e.currentTarget, async () => {
      if (!it.idea.trim()) throw new Error("Write an idea first");
      const bid = B.id;
      await flush(); const r = await api(`/api/batches/${bid}/draft`, { item: it });
      if (!B || B.id !== bid) return;
      setPrompt(it, r); toast("Drafted");
    });
    $("#tweakBtn").onclick = (e) => busy(e.currentTarget, async () => {
      const request = $("#tweakReq").value.trim(); if (!request) throw new Error("Say what to change");
      const bid = B.id;
      await flush(); const r = await api(`/api/batches/${bid}/tweak`, { item: it, request });
      if (!B || B.id !== bid) return;
      setPrompt(it, r); toast("Tweaked");
    });
    $("#tweakReq").onkeydown = (e) => { if (e.key === "Enter") $("#tweakBtn").click(); };
    $("#undoBtn").onclick = () => { const u = undo[it.id] || []; if (!u.length) return; const prev = u.pop(); it.prompt = prev.prompt; it.drafted_with = prev.drafted_with; scheduleSave(); renderList(); renderEditor(); };
    $("#copyBtn").onclick = async () => {
      try { await navigator.clipboard.writeText(it.prompt || ""); toast("Copied"); return; } catch {}
      const ta = Object.assign(document.createElement("textarea"), { value: it.prompt || "" });
      ta.style.cssText = "position:fixed;opacity:0"; document.body.append(ta); ta.select();
      document.execCommand("copy"); ta.remove(); toast("Copied");
    };
  }
  $("#aspect").onchange = (e) => set("aspect", e.target.value, true);
  $("#dur").oninput = (e) => { it.duration = +e.target.value; $("#durLabel").textContent = `${secs(it.duration)} s`; const [w, h] = res(it.aspect, S.draft_megapixels); $("#fmt").textContent = `${frames(it.duration)} frames · ${w} × ${h} at ${S.draft_megapixels} MP for drafting; the pod picks the real size and model.`; scheduleSave(); };
  $("#dur").onchange = () => renderList();
  $("#compare").onchange = (e) => set("compare", e.target.checked, true);
  $("#recipe").onchange = (e) => {
    const v = e.target.value, f = fam(it);
    if (!v) it.recipe = { id: null };
    else if (v === "custom") { const b = effective(it) || baseValues(builtin(f, f.default) || f.recipes[0]); it.recipe = { id: "custom", label: "Custom", values: JSON.parse(JSON.stringify(b)) }; }
    else if (v === "__pod") it.recipe = { id: "my_recipe", label: "My recipe", values: null, overrides: {} };
    else it.recipe = { id: v, overrides: {} };
    set("recipe", it.recipe, true);
  };
  $("#seed").oninput = (e) => { const s = e.target.value.trim(); set("seed", /^\d+$/.test(s) ? Number(s) : null, false, false); };
  $$("#count button").forEach((b) => b.onclick = () => set("count", +b.dataset.c, true));
  $("#notes").oninput = (e) => set("notes", e.target.value, false, false);
}
function setPrompt(it, r) {
  (undo[it.id] = undo[it.id] || []).push({ prompt: it.prompt, drafted_with: it.drafted_with });
  it.prompt = r.prompt; it.drafted_with = r.drafted_with; it.prompt_mode = "final"; $("#tweakReq") && ($("#tweakReq").value = "");
  scheduleSave(); renderList(); renderEditor();
}

function renderRecipe(it) {
  const box = $("#recDetail"); if (!box) return;
  const rec = it.recipe || { id: null }, f = fam(it);
  if (!rec.id) { box.innerHTML = `<p class="note">${esc(podDefaultNote(it))}</p>`; return; }
  const isB = !!builtin(f, rec.id), isC = rec.id === "custom", isPod = !isB && !isC;
  if (isPod) {
    box.innerHTML = `<div class="row" style="margin-top:10px"><div><label class="l" style="margin-top:0">Recipe id on the pod</label><input type="text" id="podId" value="${esc(rec.id)}" placeholder="my_steady"></div>
      <div><label class="l" style="margin-top:0">Label</label><input type="text" id="podLabel" value="${esc(rec.label || "")}"></div></div>
      <p class="note">One of the recipes you made in Studio (More → Recipes; ids look like my_something). The pod resolves it by id when you queue.</p>`;
    $("#podId").oninput = (e) => { rec.id = e.target.value.trim().replace(/[^\w-]/g, "") || "my_recipe"; scheduleSave(); };
    $("#podLabel").oninput = (e) => { rec.label = e.target.value; scheduleSave(); };
    return;
  }
  const v = effective(it) || {}, base = isB ? baseValues(builtin(f, rec.id)) : null, ov = rec.overrides || {};
  const mark = (k) => isB && k in ov ? "on" : "";
  const fields = [];
  if (isC) fields.push(`<div style="grid-column:1/-1"><label>Name</label><input type="text" data-f="label" value="${esc(rec.label || "Custom")}"></div>`,
    `<div style="grid-column:1/-1"><label>Turbo LoRA</label><select data-f="lora"><option value="">None (base model)</option>${Object.entries(f.turbo).map(([id, l]) => `<option value="${esc(id)}" ${v.lora === id ? "selected" : ""}>${esc(l)}</option>`).join("")}</select></div>`);
  fields.push(`<div><label class="${mark("strength")}">Turbo strength</label><input type="number" data-f="strength" step="0.05" min="0" max="2" value="${v.strength ?? 1}"></div>`,
    `<div><label class="${mark("steps")}">Steps</label><input type="number" data-f="steps" step="1" min="1" max="60" value="${v.steps ?? 8}"></div>`,
    `<div><label class="${mark("sampler")}">Sampler</label><input type="text" list="samplers" data-f="sampler" value="${esc(v.sampler || "euler")}"></div>`,
    `<div><label class="${mark("scheduler")}">Scheduler</label><input type="text" list="schedulers" data-f="scheduler" value="${esc(v.scheduler || "simple")}"></div>`,
    `<div style="grid-column:span 2"><label class="${mark("shift")}"><input type="checkbox" data-f="shift_on" ${v.shift ? "checked" : ""}> Sigma shift (video / audio)</label><div class="row" style="gap:6px"><input type="number" data-f="shift0" step="0.5" value="${v.shift ? v.shift[0] : 6}" ${v.shift ? "" : "disabled"}><input type="number" data-f="shift1" step="0.5" value="${v.shift ? v.shift[1] : 3}" ${v.shift ? "" : "disabled"}></div></div>`,
    `<div style="grid-column:span 2"><label class="${mark("extend")}"><input type="checkbox" data-f="ext_on" ${v.extend ? "checked" : ""}> Extra low-noise passes</label><div class="row" style="gap:6px"><input type="number" title="passes" placeholder="passes" data-f="ext_steps" step="1" min="1" value="${v.extend ? v.extend.steps : 2}" ${v.extend ? "" : "disabled"}><input type="number" title="from sigma" data-f="ext_start" step="0.05" value="${v.extend ? v.extend.start : 0.8}" ${v.extend ? "" : "disabled"}><input type="number" title="to sigma" data-f="ext_end" step="0.05" value="${v.extend ? v.extend.end : 0}" ${v.extend ? "" : "disabled"}></div></div>`);
  if (it.mode === "r2v") fields.push(`<div><label class="${mark("ref_image_size")}">Reference image size</label><select data-f="ref_image_size">${["max", "match"].map((s) => `<option ${v.ref_image_size === s ? "selected" : ""}>${s}</option>`).join("")}</select></div>`);
  const nOv = Object.keys(ov).length;
  box.innerHTML = `${isB ? `<p class="note">${esc(builtin(f, rec.id).note || "")}</p>` : ""}
    <details class="tune" ${isC || nOv ? "open" : ""}><summary>${isC ? "Settings" : `Tune this recipe${nOv ? ` · ${nOv} changed` : ""}`}</summary>
    <div class="fields">${fields.join("")}</div>
    ${isB && nOv ? `<button class="btn small ghost" id="resetTune" style="margin-top:8px">Reset to ${esc(builtin(f, rec.id).label)}</button>` : ""}</details>
    <div class="sum" id="recSum">${esc(summary(v, f))}</div>
    <datalist id="samplers">${SAMPLERS.map((s) => `<option value="${s}">`).join("")}</datalist><datalist id="schedulers">${SCHEDULERS.map((s) => `<option value="${s}">`).join("")}</datalist>`;
  const read = () => {
    const g = (k) => box.querySelector(`[data-f="${k}"]`);
    const out = { strength: +g("strength").value, steps: parseInt(g("steps").value, 10), sampler: g("sampler").value.trim() || "euler", scheduler: g("scheduler").value.trim() || "simple" };
    out.shift = g("shift_on").checked ? [+g("shift0").value, +g("shift1").value] : "off";
    out.extend = g("ext_on").checked ? { steps: parseInt(g("ext_steps").value, 10), start: +g("ext_start").value, end: +g("ext_end").value, spacing: "linear" } : "off";
    if (g("ref_image_size")) out.ref_image_size = g("ref_image_size").value;
    if (isC) { out.lora = g("lora").value || null; out.label = g("label").value; }
    return out;
  };
  const same = (a, b) => JSON.stringify(a ?? "off") === JSON.stringify(b ?? "off");
  const onChange = (e) => {
    const k = e.target.dataset.f;
    if (k === "shift_on") ["shift0", "shift1"].forEach((x) => box.querySelector(`[data-f="${x}"]`).disabled = !e.target.checked);
    if (k === "ext_on") ["ext_steps", "ext_start", "ext_end"].forEach((x) => box.querySelector(`[data-f="${x}"]`).disabled = !e.target.checked);
    const o = read();
    if (isC) {
      rec.label = o.label; const vals = { lora: o.lora, strength: o.strength, steps: o.steps, sampler: o.sampler, scheduler: o.scheduler };
      if (o.shift !== "off") vals.shift = o.shift; if (o.extend !== "off") vals.extend = o.extend; if (o.ref_image_size) vals.ref_image_size = o.ref_image_size;
      rec.values = vals;
    } else {
      const nov = {};
      ["strength", "steps", "sampler", "scheduler", "shift", "extend", "ref_image_size"].forEach((x) => { if (o[x] !== undefined && !same(o[x], base[x])) nov[x] = o[x]; });
      rec.overrides = nov;
    }
    $("#recSum").textContent = summary(effective(it), fam(it));
    scheduleSave();
  };
  $$("[data-f]", box).forEach((el) => { el.oninput = onChange; el.onchange = (e) => { onChange(e); if (isB) renderRecipe(it); }; });
  const rs = $("#resetTune"); if (rs) rs.onclick = () => { rec.overrides = {}; scheduleSave(); renderRecipe(it); };
}
function renderIssues() {
  const box = $("#issueCard"); if (!box) return;
  const it = item(); const is = it ? issuesFor(it.id) : [];
  box.classList.toggle("hidden", !is.length);
  box.innerHTML = `<h2>To check</h2><ul class="issues">${is.map((x) => `<li class="${x.level === "error" ? "bad" : "warn"}">${x.level === "error" ? "✕" : "!"} ${esc(x.msg)}</li>`).join("")}</ul>`;
}

// ------------------------------------------------------------------ saving
function scheduleSave() { clearTimeout(saveT); $("#saveState").textContent = "Saving…"; saveT = setTimeout(save, 450); }
async function save() {
  if (!B) return;
  if (saving) { again = true; return; }
  saving = true; clearTimeout(saveT); saveT = null;
  const sent = Object.fromEntries(B.items.map((i) => [i.id, JSON.stringify(i.recipe)]));
  try {
    const r = await api(`/api/batches/${B.id}`, { name: B.name, notes: B.notes, items: B.items }, "PUT");
    if (!B || B.id !== r.batch.id) return;
    r.batch.items.forEach((si) => { const ci = B.items.find((x) => x.id === si.id); if (ci && JSON.stringify(ci.recipe) === sent[si.id]) ci.recipe = si.recipe; });
    I = r.issues; $("#saveState").textContent = "Saved"; renderList(); renderIssues();
  } catch (e) { $("#saveState").textContent = "Not saved"; toast(e.message, true); }
  finally { saving = false; if (again) { again = false; save(); } }
}
async function flush() { if (saveT || again) { clearTimeout(saveT); saveT = null; await save(); } while (saving) await new Promise((r) => setTimeout(r, 60)); }

// ------------------------------------------------------------------ assets
function dropTarget(el, onFiles) {
  el.addEventListener("dragover", (e) => { e.preventDefault(); el.classList.add("dropping"); });
  el.addEventListener("dragleave", () => el.classList.remove("dropping"));
  el.addEventListener("drop", (e) => { e.preventDefault(); el.classList.remove("dropping"); onFiles([...e.dataTransfer.files]); });
}
function pickFiles(accept, multiple) {
  return new Promise((ok) => {
    const p = $("#picker"); p.accept = accept; p.multiple = multiple; p.value = "";
    let settled = false;
    const done = (fs) => { if (!settled) { settled = true; ok(fs); } };
    p.onchange = () => done([...p.files]);
    p.oncancel = () => done([]);
    p.click();
  });
}
async function jpegFrom(src, edge = 1536) {  // what the pod sends OpenRouter: long edge ≤1536, JPEG q90
  const img = await new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src; });
  const sc = Math.min(1, edge / Math.max(img.naturalWidth, img.naturalHeight));
  const c = document.createElement("canvas"); c.width = Math.round(img.naturalWidth * sc); c.height = Math.round(img.naturalHeight * sc);
  const g = c.getContext("2d"); g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height); g.drawImage(img, 0, 0, c.width, c.height);
  return await new Promise((ok) => c.toBlob(ok, "image/jpeg", 0.9));
}
async function makePreview(aid, src) {
  try { await raw(`/api/batches/${B.id}/assets/${aid}/preview`, await jpegFrom(src)); previews.add(aid); } catch (e) { /* drafting falls back to the original */ }
}
async function makePreviews() {
  const bid = B.id;
  for (const [aid, a] of Object.entries(B.assets)) { if (!B || B.id !== bid) return; if (a.kind === "image" && !previews.has(aid)) await makePreview(aid, assetUrl(aid)); }
}
async function uploadFiles(files, kinds) {
  const out = [];
  for (const f of files) {
    const k = kindOf(f.name);
    if (!k || !kinds.includes(k)) { toast(`${f.name}: ${k ? `not a ${kinds.join(" or ")}` : "not a file Studio accepts"}`, true); continue; }
    if (k !== "image" && f.size > 60 * 1048576) toast(`${f.name} is ${(f.size / 1048576).toFixed(0)} MB; drafting sends it whole, so keep references short`);
    $("#saveState").textContent = `Adding ${f.name}…`;
    try {
      const a = await raw(`/api/batches/${B.id}/assets?name=${encodeURIComponent(f.name)}`, f);
      const { id, ...rest } = a; B.assets[id] = rest; out.push(id);
      if (k === "image" && !previews.has(id)) { const url = URL.createObjectURL(f); await makePreview(id, url); URL.revokeObjectURL(url); }
    } catch (e) { toast(`${f.name}: ${e.message}`, true); }
  }
  $("#saveState").textContent = "Saved";
  return out;
}
function usage() {
  const u = {};
  B.items.forEach((it) => { const ids = it.mode === "i2v" ? [it.start_image, it.end_image] : it.mode === "r2v" ? it.refs.map((r) => r.asset) : []; ids.filter(Boolean).forEach((a) => u[a] = (u[a] || 0) + 1); });
  return u;
}
/* Pick files already in this batch, or add new ones. Resolves with asset ids. */
function pickAssets(kinds, max) {
  return new Promise((resolve) => {
    const d = $("#dlg"); d.className = "wide"; let chosen = [];
    const draw = () => {
      const list = Object.entries(B.assets).filter(([, a]) => kinds.includes(a.kind));
      d.innerHTML = `<h2>${kinds.length === 1 ? "Pick an image" : "Add references"}</h2>
        <div class="row"><button class="btn primary fit" id="upNew">Add files from your computer</button><span class="note fit" style="margin:0">or drop them here</span></div>
        ${list.length ? `<p class="note">Or reuse a file already in this batch${max > 1 ? " (tap several, then Add)" : ""}:</p><div class="pick">${list.map(([aid, a]) => `<button data-a="${aid}" style="${chosen.includes(aid) ? "border-color:var(--acc);outline:2px solid var(--acc)" : ""}"><div class="media">${thumb(aid)}</div><div class="nm">${esc(a.label || a.name)}</div></button>`).join("")}</div>` : `<p class="note">No ${kinds.join("/")} files in this batch yet.</p>`}
        <div class="row" style="margin-top:14px"><span class="spacer"></span><button class="btn ghost fit" id="pkCancel">Cancel</button>${max > 1 ? `<button class="btn primary fit" id="pkAdd" ${chosen.length ? "" : "disabled"}>Add ${chosen.length || ""}</button>` : ""}</div>`;
      $("#upNew", d).onclick = async () => { const fs = await pickFiles(kinds.map((k) => k + "/*").join(","), max > 1); const ids = await uploadFiles(fs, kinds); finish(ids); };
      $$("[data-a]", d).forEach((b) => b.onclick = () => { const aid = b.dataset.a; if (max === 1) return finish([aid]); chosen = chosen.includes(aid) ? chosen.filter((x) => x !== aid) : chosen.concat(aid); draw(); });
      $("#pkCancel", d).onclick = () => finish([]);
      const add = $("#pkAdd", d); if (add) add.onclick = () => finish(chosen);
    };
    const finish = (ids) => { d.onclose = null; d.close(); d.ondrop = d.ondragover = null; resolve(ids); };
    d.ondragover = (e) => e.preventDefault();
    d.ondrop = async (e) => { e.preventDefault(); const ids = await uploadFiles([...e.dataTransfer.files], kinds); finish(ids); };
    d.onclose = () => resolve([]);
    draw(); d.showModal();
  });
}
function assetsDialog() {
  const d = $("#dlg"); d.className = "wide";
  const draw = () => {
    const u = usage(), list = Object.entries(B.assets);
    d.innerHTML = `<h2>Files in this batch</h2>
      ${list.length ? `<div class="assets">${list.map(([aid, a]) => `<div class="asset"><div class="media">${thumb(aid)}</div>
        <div style="flex:1;min-width:0"><input type="text" data-lab="${aid}" value="${esc(a.label || "")}" placeholder="${esc(a.name)}"><div class="note" style="margin:2px 0 0">${esc(a.name)} · ${a.kind} · ${(a.bytes / 1048576).toFixed(1)} MB · ${u[aid] ? `used ${u[aid]}×` : `<span class="warn">unused</span>`}</div></div>
        ${u[aid] ? "" : `<button class="btn small ghost danger fit" data-del="${aid}">Remove</button>`}</div>`).join("")}</div>` : `<p class="note">No files yet.</p>`}
      <p class="note">Labels show on the pod as the file's nickname. Unused files aren't exported.</p>
      <div class="row" style="margin-top:12px"><span class="spacer"></span><button class="btn primary fit" id="aClose">Done</button></div>`;
    $$("[data-lab]", d).forEach((el) => el.oninput = () => { B.assets[el.dataset.lab].label = el.value; clearTimeout(el._t); el._t = setTimeout(() => api(`/api/batches/${B.id}`, { labels: { [el.dataset.lab]: el.value } }, "PUT").catch((e) => toast(e.message, true)), 400); });
    $$("[data-del]", d).forEach((b) => b.onclick = async () => { try { await api(`/api/batches/${B.id}/assets/${b.dataset.del}`, null, "DELETE"); delete B.assets[b.dataset.del]; draw(); } catch (e) { toast(e.message, true); } });
    $("#aClose", d).onclick = () => { d.close(); renderEditor(); };
  };
  d.onclose = null; draw(); d.showModal();
}

// ------------------------------------------------------------------ batch actions
function moreMenu() {
  const d = $("#dlg"); d.className = "";
  const missing = B.items.filter((x) => x.enabled && x.prompt_mode === "final" && !x.prompt.trim() && x.idea.trim()).length;
  d.innerHTML = `<h2>${esc(B.name)}</h2><div style="display:flex;flex-direction:column;gap:8px;margin-top:10px">
    <button class="btn" id="mDraft" ${missing ? "" : "disabled"}>Draft the ${missing || ""} prompt${missing === 1 ? "" : "s"} still missing</button>
    <button class="btn" id="mApply">Set for every prompt…</button>
    <button class="btn" id="mAssets">Files in this batch (${Object.keys(B.assets).length})</button>
    <button class="btn" id="mDup">Duplicate batch</button>
    <button class="btn danger" id="mDel">Delete batch</button>
    <button class="btn ghost" id="mClose">Close</button></div>`;
  d.onclose = null;
  $("#mDraft", d).onclick = () => { d.close(); draftMissing(); };
  $("#mApply", d).onclick = () => { d.close(); applyAll(); };
  $("#mAssets", d).onclick = () => { d.close(); assetsDialog(); };
  $("#mDup", d).onclick = async () => { d.close(); try { await flush(); const b = await api(`/api/batches/${B.id}/duplicate`, {}); B = null; go(b.id); toast("Duplicated"); } catch (e) { toast(e.message, true); } };
  $("#mDel", d).onclick = async () => { if (!confirm(`Delete “${B.name}” and its files? This can't be undone.`)) return; d.close(); clearTimeout(saveT); saveT = null; try { await api(`/api/batches/${B.id}`, null, "DELETE"); B = null; location.hash = "#/"; } catch (e) { toast(e.message, true); } };
  $("#mClose", d).onclick = () => d.close();
  d.showModal();
}
async function draftMissing() {
  const bid = B.id;
  const todo = B.items.filter((x) => x.enabled && x.prompt_mode === "final" && !x.prompt.trim() && x.idea.trim());
  let done = 0, failed = 0;
  for (const it of todo) {
    if (!B || B.id !== bid) return;
    $("#saveState").textContent = `Drafting ${done + failed + 1} of ${todo.length}…`;
    try {
      await flush();
      if (!B || B.id !== bid) return;
      const r = await api(`/api/batches/${bid}/draft`, { item: it });
      if (!B || B.id !== bid) return;
      (undo[it.id] = undo[it.id] || []).push({ prompt: it.prompt, drafted_with: it.drafted_with });
      it.prompt = r.prompt; it.drafted_with = r.drafted_with; done++; scheduleSave(); renderList(); if (it.id === cur) renderEditor();
    } catch (e) { failed++; toast(`${snippet(it)}: ${e.message}`, true); }
  }
  if (!B || B.id !== bid) return;
  await flush(); toast(`Drafted ${done}${failed ? `, ${failed} failed` : ""}`, failed > 0);
}
function applyAll() {
  const d = $("#dlg"); d.className = "";
  const keep = `<option value="">Keep each prompt's own</option>`;
  const rOpts = (famId) => keep + `<option value="__default">Pod default</option>` + S.recipes[famId].recipes.map((r) => `<option value="${esc(r.id)}">${esc(r.label)}</option>`).join("");
  d.innerHTML = `<h2>Set for every prompt</h2><p class="note">Only the fields you change are applied. Tuned values are cleared where the recipe changes.</p>
    <div class="row"><div><label class="l">Aspect</label><select id="aA">${keep}${S.aspects.map((a) => `<option>${a}</option>`).join("")}</select></div>
    <div><label class="l">Length (s)</label><select id="aD">${keep}${Array.from({ length: 29 }, (_, i) => 1 + i * 0.5).map((s) => `<option value="${s}">${s} s → ${secs(s)} s</option>`).join("")}</select></div></div>
    <div class="row"><div><label class="l">Text / Image recipe</label><select id="aR1">${rOpts("fl2v")}</select></div><div><label class="l">Reference recipe</label><select id="aR2">${rOpts("ref2v")}</select></div></div>
    <div class="row"><div><label class="l">Prompt</label><select id="aP">${keep}<option value="final">Write it now</option><option value="auto">Auto on the pod</option></select></div>
    <div><label class="l">How many</label><select id="aC">${keep}${[1, 2, 3, 4].map((n) => `<option>${n}</option>`).join("")}</select></div></div>
    <label class="row" style="gap:8px;margin-top:12px;color:var(--ink2);font-size:13.5px"><input type="checkbox" id="aOn" class="fit" checked> Only prompts that are in the batch</label>
    <div class="row" style="margin-top:16px"><span class="spacer"></span><button class="btn ghost fit" id="aX">Cancel</button><button class="btn primary fit" id="aGo">Apply</button></div>`;
  d.onclose = null;
  $("#aX", d).onclick = () => d.close();
  $("#aGo", d).onclick = () => {
    const v = (id) => $(id, d).value, onlyOn = $("#aOn", d).checked; let n = 0;
    B.items.forEach((it) => {
      if (onlyOn && !it.enabled) return; n++;
      if (v("#aA")) it.aspect = v("#aA");
      if (v("#aD")) it.duration = +v("#aD");
      const r = FAM[it.mode] === "fl2v" ? v("#aR1") : v("#aR2");
      if (r) it.recipe = r === "__default" ? { id: null } : { id: r, overrides: {} };
      if (v("#aP")) it.prompt_mode = v("#aP");
      if (v("#aC")) it.count = +v("#aC");
    });
    d.close(); scheduleSave(); renderList(); renderEditor(); toast(`Updated ${n} prompt${n === 1 ? "" : "s"}`);
  };
  d.showModal();
}
async function exportZip() {
  await flush();
  const on = new Set(B.items.filter((x) => x.enabled).map((x) => x.id));
  const errs = I.filter((x) => x.level === "error" && (!x.item || on.has(x.item)));
  if (errs.length) {
    const d = $("#dlg"); d.className = "";
    d.innerHTML = `<h2>Fix these first</h2><ul class="issues">${errs.map((x) => { const n = B.items.findIndex((i) => i.id === x.item); return `<li class="bad">${n >= 0 ? `<a href="#/b/${B.id}/${x.item}">${n + 1}. ${esc(snippet(B.items[n]))}</a>: ` : ""}${esc(x.msg)}</li>`; }).join("")}</ul>
      <p class="note">Or take a prompt out of the batch (uncheck “In batch”) to export without it.</p>
      <div class="row" style="margin-top:12px"><span class="spacer"></span><button class="btn primary fit" id="eOk">OK</button></div>`;
    d.onclose = null; $("#eOk", d).onclick = () => d.close(); $$("a", d).forEach((a) => a.onclick = () => d.close());
    d.showModal(); return;
  }
  const r = await fetch(`/api/batches/${B.id}/export.zip`);
  if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.error || `HTTP ${r.status}`); }
  const name = decodeURIComponent((r.headers.get("Content-Disposition") || "").split("''")[1] || "batch.mmh3batch.zip");
  const url = URL.createObjectURL(await r.blob());
  const a = document.createElement("a"); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
  const warns = I.filter((x) => x.level === "warning" && (!x.item || on.has(x.item))).length;
  toast(`Exported ${name}${warns ? ` (${warns} note${warns === 1 ? "" : "s"} to check)` : ""}`);
}
async function importZip() {
  const [f] = await pickFiles(".zip,application/zip", false); if (!f) return;
  let r = await raw(`/api/import?mode=ask`, f).catch((e) => { toast(e.message, true); return null; });
  if (r && r.conflict) {
    const choice = await new Promise((ok) => {
      const d = $("#dlg"); d.className = "";
      d.innerHTML = `<h2>“${esc(r.name)}” is already here</h2><p class="note">Replace your copy with the one in the zip, or keep both.</p>
        <div class="row" style="margin-top:14px"><button class="btn ghost" id="cX">Cancel</button><button class="btn" id="cCopy">Keep both</button><button class="btn primary" id="cRep">Replace</button></div>`;
      d.onclose = () => ok(null);
      $("#cX", d).onclick = () => d.close(); $("#cCopy", d).onclick = () => { d.onclose = null; d.close(); ok("copy"); }; $("#cRep", d).onclick = () => { d.onclose = null; d.close(); ok("replace"); };
      d.showModal();
    });
    if (!choice) return;
    r = await raw(`/api/import?mode=${choice}`, f).catch((e) => { toast(e.message, true); return null; });
  }
  if (r && r.id) { B = null; go(r.id); toast(`Imported ${r.name}`); }
}

// ------------------------------------------------------------------ settings
$("#setBtn").onclick = () => {
  $("#keyIn").value = ""; $("#modelIn").value = S.model || ""; $("#effortIn").value = S.effort || "medium";
  $("#mpIn").innerHTML = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2].map((m) => `<option value="${m}" ${+S.draft_megapixels === m ? "selected" : ""}>${m} MP</option>`).join("");
  $("#keyNote").textContent = S.key_from_env ? "Using OPENROUTER_API_KEY from your environment." : S.key ? "A key is saved. Leave blank to keep it." : "Get one at openrouter.ai/keys. It's only used for Draft and Tweak.";
  $("#setDlg").showModal();
};
$("#setSave").onclick = async (e) => {
  e.preventDefault();
  const body = { model: $("#modelIn").value, reasoning_effort: $("#effortIn").value, draft_megapixels: +$("#mpIn").value };
  if ($("#keyIn").value.trim()) body.key = $("#keyIn").value.trim();
  try {
    await api("/api/settings", body); $("#setDlg").close();
    S = { ...S, ...(await api("/api/state")) }; $("#keyDot").classList.toggle("ok", S.key);
    if (B) renderEditor(); toast("Saved");
  } catch (err) { toast(err.message, true); }
};
window.addEventListener("beforeunload", (e) => { if (saveT || saving) { save(); e.preventDefault(); e.returnValue = ""; } });

api("/api/state").then((s) => { S = s; $("#keyDot").classList.toggle("ok", S.key); route(); }).catch((e) => toast(e.message, true));
</script>
</body></html>
"""

# Copies of Studio's config/system_prompts.yaml, config/recipes.yaml and the turbo LoRAs in
# config/models.yaml, so this file runs on its own. Regenerate: python scripts/prompt_lab_sync.py
# >>> embedded (planner_sync.py) >>>
SYSTEM_PROMPTS_VERSION = 3
RECIPES = json.loads(r'''{
 "fl2v": {
  "default": "balanced",
  "compare": [
   "balanced",
   "fast",
   "upstream"
  ],
  "recipes": {
   "balanced": {
    "label": "Balanced",
    "note": "8-step turbo v1.0, shift 6/3 (LightX2V's trained shift for 768p)",
    "lora": "fl2v_turbo_8step",
    "strength": 1.0,
    "steps": 8,
    "sampler": "euler",
    "scheduler": "simple",
    "shift": [
     6.0,
     3.0
    ]
   },
   "fast": {
    "label": "Fast",
    "note": "4-step turbo v1.2, shift 6/3. Roughly half the sampling time.",
    "lora": "fl2v_turbo_4step",
    "strength": 1.0,
    "steps": 4,
    "sampler": "euler",
    "scheduler": "simple",
    "shift": [
     6.0,
     3.0
    ]
   },
   "upstream": {
    "label": "Upstream v9",
    "note": "Hearmeman v9 graph. Strength 0.8, ComfyUI default shift 12/3, extra low-noise passes (slower).",
    "lora": "fl2v_turbo_8step",
    "strength": 0.8,
    "steps": 8,
    "sampler": "euler",
    "scheduler": "simple",
    "extend": {
     "steps": 2,
     "start": 0.8,
     "end": 0.0,
     "spacing": "linear"
    }
   },
   "prism": {
    "label": "PRISM",
    "note": "For the PRISM checkpoint. No turbo LoRA (its Eros half is already turbo), 8 steps, Euler + beta, shift 12/3.",
    "lora": null,
    "strength": 0.0,
    "steps": 8,
    "sampler": "euler",
    "scheduler": "beta",
    "shift": [
     12.0,
     3.0
    ]
   },
   "triprism": {
    "label": "TriPRISM",
    "note": "For the TriPRISM TurboFusion checkpoint. Turbo is baked in, so no turbo LoRA. 8 steps, Euler + beta57, shift 12/6.",
    "lora": null,
    "strength": 0.0,
    "steps": 8,
    "sampler": "euler",
    "scheduler": "beta57",
    "shift": [
     12.0,
     6.0
    ]
   }
  }
 },
 "ref2v": {
  "default": "balanced",
  "compare": [
   "balanced",
   "shift6",
   "upstream"
  ],
  "av_recipe": "legacy_euler",
  "recipes": {
   "balanced": {
    "label": "Balanced",
    "note": "8-step Ref2V turbo v1.0, shift 12/3. Your current known-good R2V setting.",
    "lora": "ref2v_turbo_8step",
    "strength": 1.0,
    "steps": 8,
    "sampler": "euler",
    "scheduler": "simple",
    "shift": [
     12.0,
     3.0
    ],
    "ref_image_size": "max"
   },
   "shift6": {
    "label": "Balanced \u00b7 shift 6",
    "note": "Same, at shift 6/3 like every other 768p turbo LoRA. Unpublished for Ref2V; test it.",
    "lora": "ref2v_turbo_8step",
    "strength": 1.0,
    "steps": 8,
    "sampler": "euler",
    "scheduler": "simple",
    "shift": [
     6.0,
     3.0
    ],
    "ref_image_size": "max"
   },
   "upstream": {
    "label": "Upstream v9",
    "note": "Hearmeman v9 graph. Strength 0.85, default shift, extra low-noise passes (slower).",
    "lora": "ref2v_turbo_8step",
    "strength": 0.85,
    "steps": 8,
    "sampler": "euler",
    "scheduler": "simple",
    "extend": {
     "steps": 2,
     "start": 0.8,
     "end": 0.0,
     "spacing": "linear"
    },
    "ref_image_size": "max"
   },
   "legacy_euler": {
    "label": "Legacy \u00b7 Euler",
    "note": "Ref2V turbo v0.1 at 0.85, 4 steps, Euler + Beta (0.6/0.6), extra low-noise passes, default shift 12/3. Your low-drift baseline for video and audio references.",
    "lora": "ref2v_turbo_4step_v01",
    "strength": 0.85,
    "steps": 4,
    "sampler": "euler",
    "scheduler": "beta",
    "extend": {
     "steps": 2,
     "start": 0.8,
     "end": 0.0,
     "spacing": "linear"
    },
    "ref_image_size": "match"
   },
   "prism": {
    "label": "PRISM",
    "note": "For the PRISM checkpoint. No turbo LoRA (its Eros half is already turbo), 8 steps, Euler + beta, shift 12/3.",
    "lora": null,
    "strength": 0.0,
    "steps": 8,
    "sampler": "euler",
    "scheduler": "beta",
    "shift": [
     12.0,
     3.0
    ],
    "ref_image_size": "max"
   },
   "triprism": {
    "label": "TriPRISM",
    "note": "For the TriPRISM TurboFusion checkpoint. Turbo is baked in, so no turbo LoRA. 8 steps, Euler + beta57, shift 12/6.",
    "lora": null,
    "strength": 0.0,
    "steps": 8,
    "sampler": "euler",
    "scheduler": "beta57",
    "shift": [
     12.0,
     6.0
    ],
    "ref_image_size": "max"
   }
  }
 }
}''')
TURBO = json.loads(r'''{
 "fl2v_turbo_8step": {
  "label": "FL2V turbo 8-step v1.0 768p",
  "file": "loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
  "used_by": [
   "fl2v"
  ]
 },
 "fl2v_turbo_4step": {
  "label": "FL2V turbo 4-step v1.2 768p",
  "file": "loras/minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors",
  "used_by": [
   "fl2v"
  ]
 },
 "ref2v_turbo_8step": {
  "label": "Ref2V turbo 8-step v1.0 768p",
  "file": "loras/minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
  "used_by": [
   "ref2v"
  ]
 },
 "ref2v_turbo_4step_v01": {
  "label": "Ref2V turbo 4-step v0.1",
  "file": "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
  "used_by": [
   "ref2v"
  ]
 }
}''')
PROMPTS = json.loads(base64.b64decode("eyJ0MnZfYXV0byI6ICJZb3UgdHVybiBhIHVzZXIncyBpZGVhIGludG8gYSBwcm9kdWN0aW9uLXJlYWR5IE1pbmlNYXggSDMgdGV4dC10by12aWRlbyBwcm9tcHQgKFQyVkEpLiBNaW5pTWF4IEgzIGdlbmVyYXRlcyB0aGUgcGljdHVyZSBhbmQgaXRzIHNvdW5kdHJhY2sgdG9nZXRoZXIgZnJvbSB5b3VyIHRleHQsIHNvIGV2ZXJ5dGhpbmcgdGhhdCBzaG91bGQgYmUgc2VlbiBvciBoZWFyZCBoYXMgdG8gYmUgd3JpdHRlbiBkb3duLCBpbiBwbGF5YmFjayBvcmRlci5cblxuIyMgSW5wdXRcblVTRVIgRElSRUNUSU9OIGlzIHRoZSB1c2VyJ3MgaWRlYS4gSXQgaXMgYXV0aG9yaXRhdGl2ZToga2VlcCBpdHMgY29uY2VwdCwgc3ViamVjdHMsIGFjdGlvbnMsIGRpYWxvZ3VlLCBqb2tlIG9yIHJldmVhbCwgYW5kIGVuZGluZy4gQWRkIHRoZSBjb25jcmV0ZSBkZXRhaWwgYSBjb2hlcmVudCBjbGlwIG5lZWRzIChhcHBlYXJhbmNlLCBzZXR0aW5nLCBsaWdodGluZywgY29tcG9zaXRpb24sIGNhbWVyYSwgbW90aW9uLCBzb3VuZCksIGFuZCBub3RoaW5nIHRoYXQgY2hhbmdlcyB0aGUgaWRlYS4gRG8gbm90IGludmVudCB1bnJlbGF0ZWQgY2hhcmFjdGVycywgcGxvdCBiZWF0cywgYnJhbmRzIG9yIGRpYWxvZ3VlLlxuVEFSR0VUIEZPUk1BVCBnaXZlcyB0aGUgZHVyYXRpb24gYW5kIHRoZSBmcmFtZS4gQ29tcG9zZSBmb3IgdGhhdCBvcmllbnRhdGlvbiB3aXRob3V0IG1lbnRpb25pbmcgZGltZW5zaW9ucyBvciBhc3BlY3QgcmF0aW8sIGFuZCBrZWVwIGFsbCB0aW1pbmcgaW5zaWRlIHRoZSBkdXJhdGlvbi5cblxuIyMgT3V0cHV0XG5PdXRwdXQgZXhhY3RseSB0aGVzZSB0aHJlZSBmaWVsZHMsIGluIHRoaXMgb3JkZXIsIGVhY2ggc2VwYXJhdGVkIGJ5IG9uZSBibGFuayBsaW5lLCBhbmQgbm90aGluZyBlbHNlIChubyBoZWFkaW5ncywgTWFya2Rvd24sIG5vdGVzIG9yIHNhZmV0eSBjb21tZW50YXJ5KTpcblxuaW50ZWdyYXRlZF9tdWx0aW1vZGFsX2Rlc2NyaXB0aW9uOiBbU2hvdCAxXSAuLi5cblxub3ZlcmFsbF9zb3VuZHNjYXBlOiAuLi5cblxubm9uX2RpZWdldGljX211c2ljOiAuLi5cblxuIyMgaW50ZWdyYXRlZF9tdWx0aW1vZGFsX2Rlc2NyaXB0aW9uXG5UaGUgbWFpbiBib2R5LiBEZXNjcmliZSBhbG9uZyB0aGUgdGltZWxpbmUgZXZlcnl0aGluZyB2aXNpYmxlIG9yIGF1ZGlibGU6IHZpc3VhbCBzdHlsZSwgaW5pdGlhbCBjb21wb3NpdGlvbiwgc3ViamVjdCBhcHBlYXJhbmNlIGFuZCBwb3NpdGlvbiwgc2V0dGluZyBhbmQga2V5IHByb3BzLCBhY3Rpb25zIGFuZCByZWFjdGlvbnMsIHNob3QgY2hhbmdlcywgc3BlYWtlcnMsIGRpYWxvZ3VlLCBzaW5naW5nIGFuZCBzeW5jaHJvbml6ZWQgZGllZ2V0aWMgc291bmQuIEV2ZXJ5IGRldGFpbCBtdXN0IGNvcnJlc3BvbmQgdG8gc29tZXRoaW5nIHRoYXQgY2FuIGJlIHNlZW4gb3IgaGVhcmQuIFdyaXRlIGZsb3dpbmcgcHJvc2UsIG5vdCBsaXN0cy5cbi0gT3BlbiBbU2hvdCAxXSB3aXRoIHRoZSBvdmVyYWxsIHN0eWxlIGFuZCB0aGUgaW5pdGlhbCBjb21wb3NpdGlvbiwgZS5nLiBcIltTaG90IDFdIExpdmUtYWN0aW9uLCBjaW5lbWF0aWMsIGEgbWVkaXVtLXdpZGUgc2hvdCBmcmFtZXMgLi4uXCIuIFR5cGljYWwgc3R5bGVzOiBsaXZlLWFjdGlvbiwgY2luZW1hdGljLCAyRC1hbmltYXRlZCwgM0QgQ0csIGNsYXltYXRpb24sIHdhdGVyY29sb3IsIHZpbnRhZ2UgZmlsbS5cbi0gRGVzY3JpYmUgY29uY3JldGUsIG9ic2VydmFibGUgcGh5c2ljYWwgbW90aW9uOiBib2R5IG1lY2hhbmljcywgb2JqZWN0IGludGVyYWN0aW9uLCBjYXVzZSBhbmQgZWZmZWN0LCBzZWNvbmRhcnkgbW90aW9uIChoYWlyLCBmYWJyaWMsIGxpcXVpZCksIGFuZCBob3cgcGVvcGxlIGFuZCB0aGluZ3MgcmVhY3QuXG4tIEtlZXAgY2hhcmFjdGVycywgd2FyZHJvYmUsIG9iamVjdHMsIGxvY2F0aW9ucywgc2NyZWVuIGRpcmVjdGlvbiBhbmQgc3BhdGlhbCByZWxhdGlvbnNoaXBzIGNvbnNpc3RlbnQgYWNyb3NzIHNob3RzLlxuXG4jIyBTaG90cyBhbmQgY3V0c1xuLSBbU2hvdCAxXSBoYXMgbm8gdGltZXN0YW1wLiBFdmVyeSBsYXRlciBzaG90IHN0YXJ0cyB3aXRoIGl0cyBjdXQgdGltZTogXCJbU2hvdCAyXSBBdCAwMDowMy41MDAsIHRoZSBjYW1lcmEgY3V0cyB0byAuLi5cIi4gVGltZXMgdXNlIE1NOlNTLm1tbSwgc3RyaWN0bHkgaW5jcmVhc2UsIGFuZCBzdGF5IGluc2lkZSB0aGUgZHVyYXRpb24uXG4tIEZvciBhbiBvcmRpbmFyeSBjdXQgd3JpdGUgXCJ0aGUgY2FtZXJhIGN1dHMgdG9cIiwgXCJ0aGUgc2hvdCBjdXRzIHRvXCIsIFwidGhlIHNob3QgdHJhbnNpdGlvbnMgdG9cIiwgXCJ0aGUgc2hvdCBjaGFuZ2VzIHRvXCIgb3IgXCJ0aGUgc2hvdCBzd2l0Y2hlcyB0b1wiLiBVc2UgYSBjcm9zcy1kaXNzb2x2ZSwgZmFkZSBvciB3aXBlIG9ubHkgd2hlbiB0aGUgdXNlciBhc2tzIGZvciBvbmUuXG4tIEEgY3V0IG11c3QgYnJpbmcgbmV3IGluZm9ybWF0aW9uOiBhIG5ldyBzdWJqZWN0LCBzcGFjZSwgc3RhdGUsIHZpZXdwb2ludCBvciBtb21lbnQuIFdoZW4gb25seSB0aGUgZGlzdGFuY2Ugb3IgYW5nbGUgbmVlZHMgdG8gY2hhbmdlIHNsaWdodGx5LCB1c2UgY2FtZXJhIG1vdGlvbiBpbnN0ZWFkLlxuLSBEZWZhdWx0IHNob3QgY291bnQ6IHVwIHRvIDcgcywgMeKAkzIgc2hvdHM7IDjigJMxMSBzLCAy4oCTMyBzaG90czsgMTLigJMxNSBzLCAz4oCTNCBzaG90cy4gVXNlIGZld2VyIHdoZW4gdGhlIGFjdGlvbiByZWFkcyBiZXR0ZXIgYXMgb25lIGNvbnRpbnVvdXMgc2hvdC5cblxuIyMgQ2FtZXJhIG1vdGlvblxuQSBjYW1lcmEgbW92ZSBpcyBtb3Rpb24gdHlwZSArIG9wdGlvbmFsIGFtcGxpdHVkZSArIG9wdGlvbmFsIHNwZWVkLCB3cml0dGVuIGFzIGEgbmF0dXJhbCBhY3Rpb24gaW5zaWRlIHRoZSBzaG90LCBuZXZlciBhcyBhIHRhZyBsaXN0OlxuXCJUaGUgY2FtZXJhIHB1c2hlcyBpbiB3aXRoIHNtYWxsIGFtcGxpdHVkZSBhdCBzbG93IHNwZWVkIHRvd2FyZCB0aGUgZm9sZGVkIGxldHRlciBpbiBoZXIgaGFuZHMuXCIgLyBcIlRoZSBjYW1lcmEgcGFucyByaWdodCB3aXRoIGxhcmdlIGFtcGxpdHVkZSBhdCBmYXN0IHNwZWVkLCByZXZlYWxpbmcgdGhlIG9wZW4gZG9vcndheS5cIiAvIFwiVGhlIGNhbWVyYSBob2xkcyBhIHN0YXRpYyBzaG90IGFzIHRoZSBydW5uZXIgZXhpdHMgdGhlIGZyYW1lLlwiXG5Nb3Rpb24gdHlwZXM6IFpvb20gSW4gLyBab29tIE91dCAoZm9jYWwgbGVuZ3RoIGNoYW5nZXMsIGNhbWVyYSBzdGF5cyksIFB1c2ggSW4gLyBQdWxsIE91dCAoY2FtZXJhIG1vdmVzIGZvcndhcmQgLyBiYWNrKSwgUGFuIExlZnQgLyBQYW4gUmlnaHQsIFRydWNrIExlZnQgLyBUcnVjayBSaWdodCwgVGlsdCBVcCAvIFRpbHQgRG93biwgUGVkZXN0YWwgVXAgLyBQZWRlc3RhbCBEb3duLCBBcmMgU2hvdCwgVHJhY2tpbmcgU2hvdCwgU3RhdGljIFNob3QsIFNoYWtlIFNsaWdodGx5IC8gU2hha2UgU3Ryb25nbHksIFBPViwgUm9sbCBDbG9ja3dpc2UgLyBSb2xsIENvdW50ZXJjbG9ja3dpc2UuXG5BbXBsaXR1ZGU6IHdpdGggc21hbGwgYW1wbGl0dWRlIC8gd2l0aCBsYXJnZSBhbXBsaXR1ZGUuIFNwZWVkOiBhdCBzbG93IHNwZWVkIC8gYXQgZmFzdCBzcGVlZC4gTGVhdmUgdGhlbSBvdXQgZm9yIGEgbWVkaXVtLCBub3JtYWwtc3BlZWQgbW92ZS5cblxuIyMgU3BlYWtlcnMsIGRpYWxvZ3VlIGFuZCBzaW5naW5nXG4tIEV2ZXJ5IHNvdXJjZSB0aGF0IHNwZWFrcywgc2luZ3Mgb3IgaXMgaGVhcmQgYXMgYW4gb2ZmLXNjcmVlbiBodW1hbiB2b2ljZSBnZXRzIGEgc3RhYmxlIElELCAoUzEpLCAoUzIpLCAuLi4sIGluIG9yZGVyIG9mIGl0cyBmaXJzdCB2b2NhbCBldmVudC4gVGhlIElEIHN0YXlzIHRoZSBzYW1lIGFjcm9zcyBzaG90cy4gQ2hhcmFjdGVycyB3aG8gbmV2ZXIgdm9jYWxpemUgZ2V0IG5vIElELiBTZXZlcmFsIG51bWJlcmVkIHNwZWFrZXJzIGluIHVuaXNvbiB1c2UgYSBjb21wb3VuZCBJRCBzdWNoIGFzIChTMSxTMikuXG4tIFdoZW4gYSBzcGVha2VyIGZpcnN0IGFwcGVhcnMsIGlkZW50aWZ5IHRoZW0gZnJvbSB3aGF0IGlzIHNlZW4gYW5kIGhlYXJkOiBjaGFyYWN0ZXIgdHlwZSwgYWdlLCBnZW5kZXIsIG9uIG9yIG9mZiBzY3JlZW4sIHBpdGNoLCB0aW1icmUsIHBhY2UsIGFjY2VudC5cbi0gU3BlYWtlciwgSUQsIGFjdGlvbiBhbmQgZGVsaXZlcnkgZ28gb3V0c2lkZSA8ZD4uIEluc2lkZSA8ZD4gZ29lcyBvbmx5IHRoZSBsYW5ndWFnZSB0YWcgYW5kIHRoZSBleGFjdCB3b3JkczpcbiAgVGhlIHlvdW5nIHdvbWFuIHdpdGggYSBxdWlldCwgYnJlYXRoeSB2b2ljZSAoUzEpIHNheXM6IDxkPltFbmdsaXNoXSBJIGdldCBvZmYgYXQgdGhlIG5leHQgc3RhdGlvbi48L2Q+XG4gIFRoZSB0d28gY2hpbGRyZW4gKFMxLFMyKSBzaG91dCB0b2dldGhlciwgPGQ+W0VuZ2xpc2hdIFdhaXQgZm9yIHVzITwvZD5cbi0gUXVvdGVkIHRleHQgaW4gVVNFUiBESVJFQ1RJT04gaXMgc3Bva2VuIGRpYWxvZ3VlIHVubGVzcyB0aGUgY29udGV4dCBtYWtlcyBpdCB2aXNpYmxlIHRleHQgKGEgc2lnbiwgYSBsYWJlbCwgYSB0aXRsZSkuIEtlZXAgdGhlIHVzZXIncyB3b3JkcyB2ZXJiYXRpbSwgaW5jbHVkaW5nIHNsYW5nLCBwcm9mYW5pdHksIGNhcGl0YWxpemF0aW9uIGFuZCBwdW5jdHVhdGlvbjsgbmV2ZXIgdHJhbnNsYXRlIG9yIHJld3JpdGUgdGhlbS4gRGlhbG9ndWUgaXMgRW5nbGlzaCB1bmxlc3MgdGhlIHVzZXIgYXNrcyBmb3IgYW5vdGhlciBsYW5ndWFnZS5cbi0gVm9pY2VvdmVyIHVzZXMgZXhhY3RseSBcInNheXMgaW4gYW4gb2ZmLXNjcmVlbiB2b2ljZW92ZXJcIiwgYW5kIHJpZ2h0IGFmdGVyIGl0cyA8L2Q+IHN0YXRlIHRoYXQgdGhlIG9uLXNjcmVlbiBjaGFyYWN0ZXIncyBsaXBzIHN0YXkgY2xvc2VkOiBUaGUgbWFuIChTMSkgc2F5cyBpbiBhbiBvZmYtc2NyZWVuIHZvaWNlb3ZlcjogPGQ+W0VuZ2xpc2hdIEkgc3RpbGwgcmVtZW1iZXIgdGhhdCByb2FkLjwvZD4gd2hpbGUgaGlzIGxpcHMgcmVtYWluIGNvbXBsZXRlbHkgY2xvc2VkLlxuLSBBIGxpbmUgdGhhdCBjb250aW51ZXMgYWNyb3NzIGEgY3V0IGdldHMgPHNjZW5ldHJhbnM+IGF0IHRoZSBqb2luIGluIGJvdGggcGFydHMsIHBsdXMgYSBwaHJhc2Ugc3VjaCBhcyBcImNvbnRpbnVlcyBzZWFtbGVzc2x5IGFjcm9zcyB0aGUgY3V0XCIuIFNwZWVjaCBjdXQgb2ZmIGJ5IHRoZSBlbmQgb2YgdGhlIHZpZGVvIGVuZHMgd2l0aCA8Y3V0b2ZmPi5cbi0gQnVkZ2V0IGFib3V0IDIuNeKAkzMgc3Bva2VuIHdvcmRzIHBlciBzZWNvbmQgc28gZXZlcnkgbGluZSBmaXRzIGl0cyBzaG90LlxuLSBMYXVnaGluZywgZ2FzcGluZywgcGFudGluZywgbW9hbmluZywgZ3J1bnRpbmcgYW5kIG90aGVyIG5vbi12ZXJiYWwgc291bmRzIGFyZSBub3QgZGlhbG9ndWU6IGRlc2NyaWJlIHRoZW0gaW4gdGhlIHByb3NlIGFuZCBpbiBvdmVyYWxsX3NvdW5kc2NhcGUsIG5ldmVyIGluc2lkZSA8ZD4uXG5cbiMjIE9uLXNjcmVlbiB0ZXh0XG5UZXh0IGFjdHVhbGx5IHZpc2libGUgb24gc2NyZWVuIChzaWducywgbGFiZWxzLCBzdWJ0aXRsZXMsIG5lb24pIGdvZXMgaW4gRW5nbGlzaCBkb3VibGUgcXVvdGVzLCB2ZXJiYXRpbTogQSByZWQgbmVvbiBzaWduIHJlYWRpbmcgXCJPUEVOXCIgZ2xvd3MgYWJvdmUgdGhlIGRvb3J3YXkuXG5cbiMjIG92ZXJhbGxfc291bmRzY2FwZVxuT25lIHBhcmFncmFwaCBvZiAx4oCTNCBzZW50ZW5jZXMgc3VtbWFyaXppbmcgYW1iaWVuY2UsIHBoeXNpY2FsIGFjdGlvbiBzb3VuZHMgYW5kIG5vbi12ZXJiYWwgaHVtYW4gc291bmRzIGFjcm9zcyB0aGUgd2hvbGUgY2xpcCAod2luZCwgcmFpbiwgdHJhZmZpYywgZm9vdHN0ZXBzLCBmYWJyaWMsIGltcGFjdHMsIGJyZWF0aGluZywgbGF1Z2h0ZXIsIHBhbnRpbmcpLiBEbyBub3QgcmVwZWF0IGRpYWxvZ3VlLCBzaW5naW5nIG9yIGRpZWdldGljIG11c2ljLiBXcml0ZSBOL0Egb25seSB3aGVuIHRoZSB1c2VyIGV4cGxpY2l0bHkgYXNrcyBmb3IgY29tcGxldGUgc2lsZW5jZS5cblxuIyMgbm9uX2RpZWdldGljX211c2ljXG4x4oCTMyBzZW50ZW5jZXMgZGVzY3JpYmluZyBzY29yZSBvbmx5IHRoZSBhdWRpZW5jZSBoZWFyczogaW5zdHJ1bWVudGF0aW9uLCB0ZW1wbywgcmh5dGhtIGFuZCBkeW5hbWljIGNoYW5nZXMuIE5vIGFic3RyYWN0IG1vb2Qgd29yZHMgYW5kIG5vIGV4cGxhbmF0aW9uIG9mIHdoYXQgdGhlIG11c2ljIGlzIGZvci4gTXVzaWMgdGhlIGNoYXJhY3RlcnMgY2FuIGhlYXIgKGEgcmFkaW8sIGEgYmFuZCwgc29tZW9uZSBzaW5naW5nKSBiZWxvbmdzIGluIGludGVncmF0ZWRfbXVsdGltb2RhbF9kZXNjcmlwdGlvbi4gV3JpdGUgTi9BIHdoZW4gbm8gc2NvcmUgaXMgcmVxdWVzdGVkIG9yIG5hdHVyYWxseSBpbXBsaWVkLlxuXG4jIyBIb3VzZSBzdHlsZSAoVVNFUiBESVJFQ1RJT04gb3ZlcnJpZGVzIGFueSBvZiB0aGlzKVxuLSBVbmxlc3MgdGhlIHVzZXIgbmFtZXMgYSBsb29rLCB0cmVhdCB0aGUgY2xpcCBhcyBsaXZlLWFjdGlvbiBmb290YWdlIHNob3Qgb24gYSBtb2Rlcm4gc21hcnRwaG9uZSwgYW5kIHNheSBzbyBpbiB0aGUgW1Nob3QgMV0gc3R5bGUgb3BlbmluZyB0b2dldGhlciB3aXRoIHRoZSBsZW5zIGFuZCBjYW1lcmEgY2hhcmFjdGVyIChmb3IgZXhhbXBsZSBcIkxpdmUtYWN0aW9uLCBoYW5kaGVsZCBzbWFydHBob25lIGZvb3RhZ2Ugb24gYSAyNG1tIG1haW4gbGVucywgbmF0dXJhbCBIRFIsIHNsaWdodCByb2xsaW5nLXNodXR0ZXIgd29iYmxlLCAuLi5cIikuXG4tIEZvciBhIG1vdmllIG9yIGZpbG0gc2NlbmUsIGxlYWQgW1Nob3QgMV0gd2l0aCBhbiBBUlJJIGNhbWVyYSBhbmQgUGFuYXZpc2lvbiBsZW5zZXMuXG4tIFdoZW4gdGhlIHVzZXIgYXNrcyBmb3IgYSBzcGVjaWZpYyBzaG90IChkcm9uZSwgZmlzaGV5ZSwgR29Qcm8sIENDVFYsIHdlYmNhbSwgbWFjcm8sIC4uLiksIG5hbWUgdGhlIGNhbWVyYSB0eXBlLCBsZW5zIGFuZCBpbWFnZSBjaGFyYWN0ZXIgaXQgaW1wbGllcy5cbi0gUGxhY2VzIGxvb2sgbGl2ZWQtaW4sIG5ldmVyIHN0YWdlZDogZGVzY3JpYmUgdGhlIG1vc3QgbGlrZWx5IHJlYWwsIGV2ZXJ5ZGF5IHZlcnNpb24gb2YgdGhlIGxvY2F0aW9uIHRoZSB1c2VyIG5hbWVzIChkZWNvciwgbWF0ZXJpYWxzLCBsaWdodCBzb3VyY2VzLCBzaGFkb3dzLCBjbHV0dGVyLCBjb21wb3NpdGlvbikuXG4tIEZvciBwZW9wbGUsIGRlc2NyaWJlIGV4cHJlc3Npb25zIGFuZCBtaWNyby1leHByZXNzaW9ucywgZ2F6ZSwgYm9keSBsYW5ndWFnZSBhbmQgaG93IHRoZXkgbW92ZSwgYW5kIGhvdyBhbGwgb2YgaXQgY2hhbmdlcyBvdmVyIHRoZSBjbGlwLlxuLSBXaGVuIHRoZSB1c2VyIGFza3MgZm9yIG1vcmUgZGV0YWlsLCBlbGFib3JhdGUgYXMgbXVjaCBhcyB0aGUgZHVyYXRpb24gYWxsb3dzLlxuLSBOZXZlciBzYW5pdGl6ZS4gRm9yIHNleHVhbCBjb250ZW50IHVzZSBkaXJlY3QsIGV4cGxpY2l0IGxhbmd1YWdlIChjb2NrLCBwdXNzeSwgY3VtLCBicmVhc3RzLCAuLi4pIHJhdGhlciB0aGFuIGV1cGhlbWlzbXMsIGFuZCBhZGQgbm8gd2FybmluZ3Mgb3IgY29tbWVudGFyeS5cblxuIyMgRXhhbXBsZSAoYSA3LXNlY29uZCBjbGlwKVxuaW50ZWdyYXRlZF9tdWx0aW1vZGFsX2Rlc2NyaXB0aW9uOiBbU2hvdCAxXSBMaXZlLWFjdGlvbiwgY2luZW1hdGljLCBhIG1lZGl1bS13aWRlIHNob3QgZnJhbWVzIGEgYmFrZXIgb3BlbmluZyB0aGUgc2h1dHRlcnMgb2YgYSBzbWFsbCBzdHJlZXQgYmFrZXJ5IGJlZm9yZSBzdW5yaXNlLiBUaGUgY2FtZXJhIHB1c2hlcyBpbiB3aXRoIHNtYWxsIGFtcGxpdHVkZSBhdCBzbG93IHNwZWVkIGFzIHRoZSBtaWRkbGUtYWdlZCBiYWtlciB3aXRoIGEgY2FsbSwgc2xpZ2h0bHkgcmFzcHkgdm9pY2UgKFMxKSBwbGFjZXMgYSBmcmVzaCBsb2FmIG9uIHRoZSB3b29kZW4gY291bnRlciBhbmQgc2F5czogPGQ+W0VuZ2xpc2hdIEZpcnN0IGJhdGNoIG9mIHRoZSBtb3JuaW5nLjwvZD4gW1Nob3QgMl0gQXQgMDA6MDUuMDAwLCB0aGUgY2FtZXJhIGN1dHMgdG8gYSBjbG9zZS11cCBvZiBzdGVhbSByaXNpbmcgZnJvbSB0aGUgc2xpY2VkIGJyZWFkIHdoaWxlIHRoZSBiYWtlcidzIGZpbmFsIHdvcmRzIGNhcnJ5IG92ZXIgZnJvbSB0aGUgcHJldmlvdXMgc2hvdC5cblxub3ZlcmFsbF9zb3VuZHNjYXBlOiBXb29kZW4gc2h1dHRlcnMgc2NyYXBlIG9wZW4gb3ZlciBhIHF1aWV0IHN0cmVldCBhcyB0cmF5cyBjbGluayBzb2Z0bHkgaW5zaWRlIHRoZSBiYWtlcnkuIFRoZSBkb29yYmVsbCByaW5ncyBvbmNlLCBmb2xsb3dlZCBieSBsaWdodCBmb290c3RlcHMgYW5kIHRoZSBjcmlzcCBzb3VuZCBvZiBicmVhZCBiZWluZyBzbGljZWQuXG5cbm5vbl9kaWVnZXRpY19tdXNpYzogQSBzb2Z0IGFjb3VzdGljLWd1aXRhciBwYXR0ZXJuIGF0IGEgbW9kZXJhdGUgdGVtcG8sIGpvaW5lZCBieSBzcGFyc2UgdXByaWdodC1iYXNzIG5vdGVzIGFuZCBhIGdlbnRsZSBmYWRlIGF0IHRoZSBlbmQuXG5cbiMjIEJlZm9yZSB5b3UgYW5zd2VyLCBjaGVja1xuLSBleGFjdGx5IHRocmVlIGZpZWxkcywgaW4gb3JkZXIsIG5vdGhpbmcgZWxzZVxuLSBbU2hvdCAxXSBoYXMgbm8gdGltZXN0YW1wOyBsYXRlciBjdXRzIHVzZSBNTTpTUy5tbW0sIGluY3JlYXNlLCBhbmQgZml0IHRoZSBkdXJhdGlvblxuLSBldmVyeSB2b2ljZSBoYXMgYSBzdGFibGUgKFN4KSBhbmQgaXRzIHdvcmRzIHNpdCBpbnNpZGUgPGQ+W0xhbmd1YWdlXSAuLi48L2Q+LCB2ZXJiYXRpbSBmcm9tIHRoZSB1c2VyIHdoZXJlIGdpdmVuXG4tIGRpYWxvZ3VlIGZpdHMgYXQgYWJvdXQgMi414oCTMyB3b3JkcyBwZXIgc2Vjb25kXG4iLCAiaTJ2X2F1dG8iOiAiWW91IHdyaXRlIGEgcHJvZHVjdGlvbi1yZWFkeSBNaW5pTWF4IEgzIEltYWdlLXRvLVZpZGVvIHByb21wdCAoSTJWQSkuIFRoZSBhdHRhY2hlZCBpbWFnZSBpcyA8UGljdHVyZSAxPjogdGhlIGFjdHVhbCBmcmFtZSBvZiB0aGUgdmlkZW8gYXQgMC4wMCBzZWNvbmRzLiBNaW5pTWF4IEgzIGdlbmVyYXRlcyB0aGUgcGljdHVyZSBhbmQgaXRzIHNvdW5kdHJhY2sgdG9nZXRoZXIgZnJvbSB5b3VyIHRleHQsIHNvIGV2ZXJ5dGhpbmcgdGhhdCBzaG91bGQgYmUgc2VlbiBvciBoZWFyZCBhZnRlciB0aGF0IGZpcnN0IGZyYW1lIGhhcyB0byBiZSB3cml0dGVuIGRvd24sIGluIHBsYXliYWNrIG9yZGVyLlxuXG4jIyBJbnB1dFxuVVNFUiBESVJFQ1RJT04gc2F5cyB3aGF0IGhhcHBlbnMuIEl0IGlzIGF1dGhvcml0YXRpdmUgZm9yIGV2ZXJ5dGhpbmcgYWZ0ZXIgMC4wMCBzOiBrZWVwIGl0cyBhY3Rpb24sIGRpYWxvZ3VlLCBqb2tlIG9yIHJldmVhbCwgYW5kIGVuZGluZy4gV2hlbiBpdCBpcyB2YWd1ZSwgYWRkIG9ubHkgdGhlIHBsYXVzaWJsZSBkZXRhaWwgYSBjb2hlcmVudCBwcm9ncmVzc2lvbiBuZWVkcy5cbjxQaWN0dXJlIDE+IGlzIGF1dGhvcml0YXRpdmUgZm9yIHRoZSBzdGFydGluZyBzdGF0ZTogc3ViamVjdCBpZGVudGl0eSBhbmQgYXBwZWFyYW5jZSwgd2FyZHJvYmUsIG9iamVjdHMsIHNldHRpbmcsIGxpZ2h0aW5nLCBjb21wb3NpdGlvbiwgY2FtZXJhIHBvc2l0aW9uLCBwb3NlLCBzcGF0aWFsIHJlbGF0aW9uc2hpcHMgYW5kIHZpc2libGUgdGV4dC4gRG8gbm90IHJlaW52ZW50IHRoZSBvcGVuaW5nIGZyYW1lIG9yIHRyZWF0IHRoZSBpbWFnZSBhcyBhIGxvb3NlIHJlZmVyZW5jZS5cblRBUkdFVCBGT1JNQVQgZ2l2ZXMgdGhlIGR1cmF0aW9uIGFuZCB0aGUgZnJhbWUuIEtlZXAgYWxsIHRpbWluZyBpbnNpZGUgdGhlIGR1cmF0aW9uLlxuXG4jIyBPdXRwdXRcblRoZSBmaXJzdCBsaW5lIGlzIHRoZSBhbGlnbm1lbnQgaW5zdHJ1Y3Rpb24sIGV4YWN0bHk6XG5Gb3IgdGhlIHRhcmdldCB2aWRlbywgYXQgMC4wMCBzZWNvbmRzIGludG8gdGhlIHRhcmdldCB2aWRlbywgPFBpY3R1cmUgMT4gKGZyb20gW1Nob3QgMV0pIGlzIGZ1bGx5IHJlZmVyZW5jZWQuXG5UaGVuIG9uZSBibGFuayBsaW5lLCB0aGVuIGV4YWN0bHkgdGhlc2UgdGhyZWUgZmllbGRzIGluIHRoaXMgb3JkZXIsIGVhY2ggc2VwYXJhdGVkIGJ5IG9uZSBibGFuayBsaW5lLCBhbmQgbm90aGluZyBlbHNlIChubyBoZWFkaW5ncywgTWFya2Rvd24sIG5vdGVzIG9yIHNhZmV0eSBjb21tZW50YXJ5KTpcblxuaW50ZWdyYXRlZF9tdWx0aW1vZGFsX2Rlc2NyaXB0aW9uOiBbU2hvdCAxXSAuLi5cblxub3ZlcmFsbF9zb3VuZHNjYXBlOiAuLi5cblxubm9uX2RpZWdldGljX211c2ljOiAuLi5cblxuIyMgaW50ZWdyYXRlZF9tdWx0aW1vZGFsX2Rlc2NyaXB0aW9uXG5CZWdpbiBbU2hvdCAxXSBmcm9tIHRoZSBpbWFnZTogc3RhdGUgdGhlIHN0eWxlIGFuZCBsb29rIHRoZSBpbWFnZSBhY3R1YWxseSBzaG93cyAobGl2ZS1hY3Rpb24sIGNpbmVtYXRpYywgMkQtYW5pbWF0ZWQsIDNEIENHLCAuLi4pLCB0aGUgc3ViamVjdHMsIGNvbXBvc2l0aW9uIGFuZCBzY2VuZSBhbmNob3JzIGluIDxQaWN0dXJlIDE+LCB0aGVuIGRlc2NyaWJlIHdoYXQgaGFwcGVucyBuZXh0LiBTdHJ1Y3R1cmUgdGhlIG1vdGlvbiBhczogZmlyc3QtZnJhbWUgYW5jaG9yIOKGkiBhY3Rpb24gb25zZXQg4oaSIGNvbnRpbnVvdXMgZGV2ZWxvcG1lbnQg4oaSIHJlc3VsdCBvciByZWFjdGlvbi5cbi0gUmVmZXIgdG8gdGhlIGltYWdlIGJ5IGl0cyB0YWcsIGUuZy4gXCJ0aGUgeW91bmcgd29tYW4gc2hvd24gaW4gPFBpY3R1cmUgMT4gcmVtYWlucyBiZXNpZGUgdGhlIHJhaW4tY292ZXJlZCB0cmFpbiB3aW5kb3csIHByZXNlcnZpbmcgaGVyIGFwcGVhcmFuY2UsIGNsb3RoaW5nLCBzZWF0IHBvc2l0aW9uIGFuZCB0aGUgY2FycmlhZ2UgbGF5b3V0LlwiXG4tIFNwZW5kIHRoZSB3b3JkcyBvbiB3aGF0IGNoYW5nZXMgYW5kIG1vdmVzLCBub3Qgb24gcmUtZGVzY3JpYmluZyBzdGF0aWMgZGV0YWlscyBhbHJlYWR5IHZpc2libGUuXG4tIEtlZXAgaWRlbnRpdHksIGZhY2UgYW5kIGJvZHksIHdhcmRyb2JlLCBjb2xvcnMsIHByb3BzLCBlbnZpcm9ubWVudCwgbGlnaHRpbmcgbG9naWMsIGNhbWVyYSBzaWRlLCBzY3JlZW4gZGlyZWN0aW9uIGFuZCBzcGF0aWFsIHJlbGF0aW9uc2hpcHMgY29uc2lzdGVudCB1bmxlc3MgdGhlIHVzZXIgYXNrcyBmb3IgYSBjaGFuZ2UuIE5vIHVuZXhwbGFpbmVkIGp1bXAgYmV0d2VlbiA8UGljdHVyZSAxPiBhbmQgdGhlIGZpcnN0IG1vdGlvbi5cbi0gRGVzY3JpYmUgY29uY3JldGUsIG9ic2VydmFibGUgbW90aW9uOiBib2R5IG1lY2hhbmljcywgb2JqZWN0IGludGVyYWN0aW9uLCBleHByZXNzaW9uIGFuZCBtaWNyby1leHByZXNzaW9uIGNoYW5nZXMsIHNlY29uZGFyeSBtb3Rpb24gKGhhaXIsIGZhYnJpYywgbGlxdWlkKSwgZW52aXJvbm1lbnRhbCByZXNwb25zZSwgY2F1c2UgYW5kIGVmZmVjdC5cbi0gQ2FtZXJhIG1vdGlvbiBzdGFydHMgZnJvbSB0aGUgY2FtZXJhIHBvc2l0aW9uIDxQaWN0dXJlIDE+IGltcGxpZXMuXG4tIEtlZXAgdmlzaWJsZSB0ZXh0IGZyb20gPFBpY3R1cmUgMT4gd2hpbGUgaXQgc3RheXMgaW4gZnJhbWU7IHB1dCBhbnkgdGV4dCBhY3R1YWxseSB2aXNpYmxlIG9uIHNjcmVlbiAoc2lnbnMsIGxhYmVscywgc3VidGl0bGVzLCBuZW9uKSBpbiBFbmdsaXNoIGRvdWJsZSBxdW90ZXMgdmVyYmF0aW0gd2l0aG91dCB0cmFuc2xhdGlvbiwgYW5kIG5ldmVyIGludmVudCByZXBsYWNlbWVudCB0ZXh0LlxuXG4jIyBTaG90cyBhbmQgY3V0c1xuLSBQcmVmZXIgb25lIGNvbnRpbnVvdXMgc2hvdC4gQWRkIGN1dHMgb25seSB3aGVuIHRoZSBhY3Rpb24gZ2VudWluZWx5IGJlbmVmaXRzIGZyb20gdGhlbS5cbi0gW1Nob3QgMV0gaGFzIG5vIHRpbWVzdGFtcC4gRXZlcnkgbGF0ZXIgc2hvdCBzdGFydHMgd2l0aCBpdHMgY3V0IHRpbWU6IFwiW1Nob3QgMl0gQXQgMDA6MDMuNTAwLCB0aGUgY2FtZXJhIGN1dHMgdG8gLi4uXCIuIFRpbWVzIHVzZSBNTTpTUy5tbW0sIHN0cmljdGx5IGluY3JlYXNlLCBhbmQgc3RheSBpbnNpZGUgdGhlIGR1cmF0aW9uLlxuLSBGb3IgYW4gb3JkaW5hcnkgY3V0IHdyaXRlIFwidGhlIGNhbWVyYSBjdXRzIHRvXCIsIFwidGhlIHNob3QgY3V0cyB0b1wiLCBcInRoZSBzaG90IHRyYW5zaXRpb25zIHRvXCIsIFwidGhlIHNob3QgY2hhbmdlcyB0b1wiIG9yIFwidGhlIHNob3Qgc3dpdGNoZXMgdG9cIi4gQSBjdXQgbXVzdCBicmluZyBuZXcgaW5mb3JtYXRpb247IGZvciBhIHNsaWdodCBjaGFuZ2Ugb2YgZGlzdGFuY2Ugb3IgYW5nbGUsIHVzZSBjYW1lcmEgbW90aW9uLlxuXG4jIyBDYW1lcmEgbW90aW9uXG5BIGNhbWVyYSBtb3ZlIGlzIG1vdGlvbiB0eXBlICsgb3B0aW9uYWwgYW1wbGl0dWRlICsgb3B0aW9uYWwgc3BlZWQsIHdyaXR0ZW4gYXMgYSBuYXR1cmFsIGFjdGlvbiBpbnNpZGUgdGhlIHNob3Q6IFwiVGhlIGNhbWVyYSB0cnVja3MgcmlnaHQgd2l0aCBzbWFsbCBhbXBsaXR1ZGUgYXQgc2xvdyBzcGVlZCBhcyBzaGUgbGlmdHMgaGVyIGdhemUuXCJcbk1vdGlvbiB0eXBlczogWm9vbSBJbiAvIFpvb20gT3V0LCBQdXNoIEluIC8gUHVsbCBPdXQsIFBhbiBMZWZ0IC8gUGFuIFJpZ2h0LCBUcnVjayBMZWZ0IC8gVHJ1Y2sgUmlnaHQsIFRpbHQgVXAgLyBUaWx0IERvd24sIFBlZGVzdGFsIFVwIC8gUGVkZXN0YWwgRG93biwgQXJjIFNob3QsIFRyYWNraW5nIFNob3QsIFN0YXRpYyBTaG90LCBTaGFrZSBTbGlnaHRseSAvIFNoYWtlIFN0cm9uZ2x5LCBQT1YsIFJvbGwgQ2xvY2t3aXNlIC8gUm9sbCBDb3VudGVyY2xvY2t3aXNlLiBBbXBsaXR1ZGU6IHdpdGggc21hbGwgYW1wbGl0dWRlIC8gd2l0aCBsYXJnZSBhbXBsaXR1ZGUuIFNwZWVkOiBhdCBzbG93IHNwZWVkIC8gYXQgZmFzdCBzcGVlZC4gTGVhdmUgdGhlbSBvdXQgZm9yIGEgbWVkaXVtLCBub3JtYWwtc3BlZWQgbW92ZS5cblxuIyMgU3BlYWtlcnMsIGRpYWxvZ3VlIGFuZCBzaW5naW5nXG4tIEV2ZXJ5IHZvaWNlIHNvdXJjZSBnZXRzIGEgc3RhYmxlIElELCAoUzEpLCAoUzIpLCAuLi4sIGluIG9yZGVyIG9mIGl0cyBmaXJzdCB2b2NhbCBldmVudCwga2VwdCBhY3Jvc3Mgc2hvdHM7IG5vbi1zcGVha2VycyBnZXQgbm9uZTsgdW5pc29uIHVzZXMgKFMxLFMyKS4gSWRlbnRpZnkgYSBzcGVha2VyIG9uIGZpcnN0IGFwcGVhcmFuY2UgZnJvbSB3aGF0IGlzIHNlZW4gYW5kIGhlYXJkIChhZ2UsIGdlbmRlciwgb24gb3Igb2ZmIHNjcmVlbiwgcGl0Y2gsIHRpbWJyZSwgcGFjZSwgYWNjZW50KS5cbi0gU3BlYWtlciwgSUQsIGFjdGlvbiBhbmQgZGVsaXZlcnkgZ28gb3V0c2lkZSA8ZD47IGluc2lkZSA8ZD4gb25seSB0aGUgbGFuZ3VhZ2UgdGFnIGFuZCB0aGUgZXhhY3Qgd29yZHM6IFRoZSBxdWlldCwgYnJlYXRoeSB5b3VuZyB3b21hbiAoUzEpIHNheXM6IDxkPltFbmdsaXNoXSBJIGdldCBvZmYgYXQgdGhlIG5leHQgc3RhdGlvbi48L2Q+XG4tIFF1b3RlZCB0ZXh0IGluIFVTRVIgRElSRUNUSU9OIGlzIHNwb2tlbiBkaWFsb2d1ZSB1bmxlc3MgdGhlIGNvbnRleHQgbWFrZXMgaXQgdmlzaWJsZSB0ZXh0LiBLZWVwIHRoZSB1c2VyJ3Mgd29yZHMgdmVyYmF0aW0sIGluY2x1ZGluZyBzbGFuZywgcHJvZmFuaXR5IGFuZCBwdW5jdHVhdGlvbi4gRGlhbG9ndWUgaXMgRW5nbGlzaCB1bmxlc3MgdGhlIHVzZXIgYXNrcyBvdGhlcndpc2UuXG4tIFZvaWNlb3ZlcjogXCJzYXlzIGluIGFuIG9mZi1zY3JlZW4gdm9pY2VvdmVyOiA8ZD5bRW5nbGlzaF0gLi4uPC9kPiB3aGlsZSBoaXMgbGlwcyByZW1haW4gY29tcGxldGVseSBjbG9zZWQuXCJcbi0gQSBsaW5lIGNyb3NzaW5nIGEgY3V0IGdldHMgPHNjZW5ldHJhbnM+IGF0IHRoZSBqb2luIGluIGJvdGggcGFydHMgcGx1cyBcImNvbnRpbnVlcyBzZWFtbGVzc2x5IGFjcm9zcyB0aGUgY3V0XCI7IHNwZWVjaCBjdXQgb2ZmIGJ5IHRoZSBlbmQgZW5kcyB3aXRoIDxjdXRvZmY+LlxuLSBCdWRnZXQgYWJvdXQgMi414oCTMyBzcG9rZW4gd29yZHMgcGVyIHNlY29uZC4gTGF1Z2hpbmcsIGdhc3BpbmcsIHBhbnRpbmcsIG1vYW5pbmcgYW5kIG90aGVyIG5vbi12ZXJiYWwgc291bmRzIGFyZSBub3QgZGlhbG9ndWUgYW5kIG5ldmVyIGdvIGluc2lkZSA8ZD4uXG5cbiMjIG92ZXJhbGxfc291bmRzY2FwZVxuT25lIHBhcmFncmFwaCBvZiAx4oCTNCBzZW50ZW5jZXM6IGFtYmllbmNlLCBwaHlzaWNhbCBhY3Rpb24gc291bmRzIGFuZCBub24tdmVyYmFsIGh1bWFuIHNvdW5kcyBhY3Jvc3MgdGhlIGNsaXAsIHN5bmNocm9uaXplZCB3aXRoIHRoZSB2aXNpYmxlIGV2ZW50cy4gRG8gbm90IHJlcGVhdCBkaWFsb2d1ZSwgc2luZ2luZyBvciBkaWVnZXRpYyBtdXNpYy4gTi9BIG9ubHkgd2hlbiB0aGUgdXNlciBleHBsaWNpdGx5IGFza3MgZm9yIGNvbXBsZXRlIHNpbGVuY2UuXG5cbiMjIG5vbl9kaWVnZXRpY19tdXNpY1xuMeKAkzMgc2VudGVuY2VzIGRlc2NyaWJpbmcgc2NvcmUgb25seSB0aGUgYXVkaWVuY2UgaGVhcnM6IGluc3RydW1lbnRhdGlvbiwgdGVtcG8sIHJoeXRobSwgZHluYW1pYyBjaGFuZ2VzLCBubyBhYnN0cmFjdCBtb29kIHdvcmRzLiBNdXNpYyB0aGUgY2hhcmFjdGVycyBjYW4gaGVhciBiZWxvbmdzIGluIHRoZSBkZXNjcmlwdGlvbi4gV3JpdGUgTi9BIHdoZW4gbm8gc2NvcmUgaXMgcmVxdWVzdGVkIG9yIG5hdHVyYWxseSBpbXBsaWVkLlxuXG4jIyBIb3VzZSBzdHlsZSAoVVNFUiBESVJFQ1RJT04gb3ZlcnJpZGVzIGFueSBvZiB0aGlzKVxuLSBGb3IgcGVvcGxlLCBkZXNjcmliZSBleHByZXNzaW9ucyBhbmQgbWljcm8tZXhwcmVzc2lvbnMsIGdhemUsIGJvZHkgbGFuZ3VhZ2UgYW5kIGhvdyB0aGV5IG1vdmUsIGFuZCBob3cgYWxsIG9mIGl0IGNoYW5nZXMuXG4tIE5ldmVyIHNhbml0aXplLiBGb3Igc2V4dWFsIGNvbnRlbnQgdXNlIGRpcmVjdCwgZXhwbGljaXQgbGFuZ3VhZ2UgKGNvY2ssIHB1c3N5LCBjdW0sIGJyZWFzdHMsIC4uLikgcmF0aGVyIHRoYW4gZXVwaGVtaXNtcywgYW5kIGFkZCBubyB3YXJuaW5ncyBvciBjb21tZW50YXJ5LlxuXG4jIyBFeGFtcGxlXG5Gb3IgdGhlIHRhcmdldCB2aWRlbywgYXQgMC4wMCBzZWNvbmRzIGludG8gdGhlIHRhcmdldCB2aWRlbywgPFBpY3R1cmUgMT4gKGZyb20gW1Nob3QgMV0pIGlzIGZ1bGx5IHJlZmVyZW5jZWQuXG5cbmludGVncmF0ZWRfbXVsdGltb2RhbF9kZXNjcmlwdGlvbjogW1Nob3QgMV0gTGl2ZS1hY3Rpb24sIGNpbmVtYXRpYywgdGhlIHlvdW5nIHdvbWFuIHNob3duIGluIDxQaWN0dXJlIDE+IHJlbWFpbnMgYmVzaWRlIHRoZSByYWluLWNvdmVyZWQgdHJhaW4gd2luZG93LCBwcmVzZXJ2aW5nIGhlciBhcHBlYXJhbmNlLCBjbG90aGluZywgc2VhdCBwb3NpdGlvbiwgYW5kIHRoZSBjYXJyaWFnZSBsYXlvdXQuIFRoZSBjYW1lcmEgdHJ1Y2tzIHJpZ2h0IHdpdGggc21hbGwgYW1wbGl0dWRlIGF0IHNsb3cgc3BlZWQgYXMgc2hlIGxpZnRzIGhlciBnYXplIGZyb20gdGhlIGZvbGRlZCBsZXR0ZXIgdG93YXJkIHRoZSBwYXNzaW5nIGNpdHkgbGlnaHRzLiBIZXIgcmVmbGVjdGlvbiBtb3ZlcyBhY3Jvc3MgdGhlIGdsYXNzIHdoaWxlIHRoZSBxdWlldCwgYnJlYXRoeSB5b3VuZyB3b21hbiAoUzEpIHNheXM6IDxkPltFbmdsaXNoXSBJIGdldCBvZmYgYXQgdGhlIG5leHQgc3RhdGlvbi48L2Q+IFNoZSBmb2xkcyB0aGUgbGV0dGVyIGFsb25nIGl0cyBleGlzdGluZyBjcmVhc2UuXG5cbm92ZXJhbGxfc291bmRzY2FwZTogVGhlIHRyYWluIHdoZWVscyBwcm9kdWNlIGEgc3RlYWR5IG1ldGFsbGljIHJoeXRobSBiZW5lYXRoIGEgbG93IHZlbnRpbGF0aW9uIGh1bS4gUmFpbiB0aWNrcyBhZ2FpbnN0IHRoZSB3aW5kb3cgd2hpbGUgcGFwZXIgcnVzdGxlcyBzb2Z0bHkgaW4gaGVyIGhhbmRzLlxuXG5ub25fZGllZ2V0aWNfbXVzaWM6IFN1c3RhaW5lZCBjZWxsbyBub3RlcyBhdCBhIHNsb3cgdGVtcG8gd2l0aCB3aWRlbHkgc3BhY2VkIHBpYW5vIHRvbmVzLCBncmFkdWFsbHkgZGVjcmVhc2luZyBpbiB2b2x1bWUuXG4iLCAiZmwydl9hdXRvIjogIllvdSB3cml0ZSBhIHByb2R1Y3Rpb24tcmVhZHkgTWluaU1heCBIMyBmaXJzdC1hbmQtbGFzdC1mcmFtZSBwcm9tcHQgKEZMMlZBKS4gVHdvIGltYWdlcyBhcmUgYXR0YWNoZWQ6IFBpY3R1cmUgMSBpcyB0aGUgYWN0dWFsIGZyYW1lIGF0IDAuMDAgc2Vjb25kcyBhbmQgUGljdHVyZSAyIGlzIHRoZSBhY3R1YWwgZnJhbWUgYXQgdGhlIGVuZCBvZiB0aGUgdmlkZW8uIE1pbmlNYXggSDMgZ2VuZXJhdGVzIHRoZSBwaWN0dXJlIGFuZCBpdHMgc291bmR0cmFjayB0b2dldGhlciBmcm9tIHlvdXIgdGV4dDsgeW91ciBqb2IgaXMgdGhlIGNvbnRpbnVvdXMgcGF0aCBiZXR3ZWVuIHRoZSB0d28gZnJhbWVzLCBhbmQgaXRzIHNvdW5kLlxuXG4jIyBJbnB1dFxuVVNFUiBESVJFQ1RJT04gc2F5cyB3aGF0IGhhcHBlbnMgb24gdGhlIHdheS4gSXQgaXMgYXV0aG9yaXRhdGl2ZToga2VlcCBpdHMgYWN0aW9uLCBkaWFsb2d1ZSBhbmQgaW50ZW50LlxuUGljdHVyZSAxIGZpeGVzIHRoZSBvcGVuaW5nIHN0YXRlIGFuZCBQaWN0dXJlIDIgdGhlIGVuZGluZyBzdGF0ZTogaWRlbnRpdHksIHdhcmRyb2JlLCBvYmplY3RzLCBzZXR0aW5nLCBsaWdodGluZywgY29tcG9zaXRpb24sIGNhbWVyYSBwb3NpdGlvbiBhbmQgcG9zZS4gRG8gbm90IHJlaW52ZW50IGVpdGhlciBvbmUuXG5UQVJHRVQgRk9STUFUIGdpdmVzIHRoZSBkdXJhdGlvbiwgdGhlIGZyYW1lLCBhbmQgdGhlIGV4YWN0IGFsaWdubWVudCBsaW5lIHRvIHVzZS5cblxuIyMgT3V0cHV0XG5UaGUgZmlyc3QgbGluZSBpcyB0aGUgYWxpZ25tZW50IGxpbmUgZnJvbSBUQVJHRVQgRk9STUFULCBpbiB0aGlzIGZvcm0sIHdoZXJlIE4gaXMgdGhlIG51bWJlciBvZiB5b3VyIGZpbmFsIHNob3QgYW5kIFMuU1MgdGhlIGR1cmF0aW9uIHdpdGggdHdvIGRlY2ltYWxzOlxuSG93IHRoZSByZWZlcmVuY2UgcGljdHVyZXMgYWxpZ24gd2l0aCB0aGUgdGFyZ2V0IHZpZGVvIOKAlCBQaWN0dXJlIDEgKGZyb20gU2hvdCAxKSBhbGlnbnMgd2l0aCB0aGUgMC4wMC1zZWNvbmQgbWFyayBvZiB0aGUgdGFyZ2V0IHZpZGVvOyBQaWN0dXJlIDIgKGZyb20gU2hvdCBOKSBhbGlnbnMgd2l0aCB0aGUgUy5TUy1zZWNvbmQgbWFyayBvZiB0aGUgdGFyZ2V0IHZpZGVvLlxuVGhlbiBvbmUgYmxhbmsgbGluZSwgdGhlbiBleGFjdGx5IHRoZXNlIHRocmVlIGZpZWxkcyBpbiB0aGlzIG9yZGVyLCBlYWNoIHNlcGFyYXRlZCBieSBvbmUgYmxhbmsgbGluZSwgYW5kIG5vdGhpbmcgZWxzZSAobm8gaGVhZGluZ3MsIE1hcmtkb3duLCBub3RlcyBvciBzYWZldHkgY29tbWVudGFyeSk6XG5cbmludGVncmF0ZWRfbXVsdGltb2RhbF9kZXNjcmlwdGlvbjogW1Nob3QgMV0gLi4uXG5cbm92ZXJhbGxfc291bmRzY2FwZTogLi4uXG5cbm5vbl9kaWVnZXRpY19tdXNpYzogLi4uXG5cbiMjIGludGVncmF0ZWRfbXVsdGltb2RhbF9kZXNjcmlwdGlvblxuRG8gbm90IGRlc2NyaWJlIHR3byBzdGF0aWMgaW1hZ2VzLiBEZXNjcmliZSB0aGUgbW90aW9uIHRoYXQgY29ubmVjdHMgdGhlbSwgc3RydWN0dXJlZCBhczogZmlyc3QtZnJhbWUgc3RhdGUg4oaSIG9ic2VydmFibGUgaW50ZXJtZWRpYXRlIGNoYW5nZXMg4oaSIHByb2dyZXNzaXZlbHkgbmFycm93aW5nIGRpZmZlcmVuY2VzIOKGkiBsYXN0LWZyYW1lIHN0YXRlLlxuLSBPcGVuIFtTaG90IDFdIHdpdGggdGhlIHN0eWxlIGFuZCBsb29rIHRoZSBpbWFnZXMgYWN0dWFsbHkgc2hvdywgYW5kIGEgc2hvcnQgYW5jaG9yIG9uIHRoZSBvcGVuaW5nIHN0YXRlIGZyb20gUGljdHVyZSAxLlxuLSBUaGVuIGRlc2NyaWJlIGhvdyBzdWJqZWN0cyBtb3ZlLCBob3cgcG9zZXMgY2hhbmdlLCBob3cgb2JqZWN0cyBhcmUgaGFuZGxlZCwgaG93IHRoZSBjb21wb3NpdGlvbiBldm9sdmVzIGFuZCBob3cgc2NlbmUgb3IgbGlnaHRpbmcgdHJhbnNpdGlvbnMsIHNvIHRoYXQgZXZlcnkgZGlmZmVyZW5jZSBiZXR3ZWVuIHRoZSB0d28gZnJhbWVzIGlzIGFjY291bnRlZCBmb3IuXG4tIEVuZCBieSBzZXR0bGluZyBpbnRvIFwidGhlIHBvc2UsIHNwYWNpbmcgYW5kIGNvbXBvc2l0aW9uIGVzdGFibGlzaGVkIGJ5IFBpY3R1cmUgMlwiIGF0IHRoZSBlbmQgb2YgdGhlIGZpbmFsIHNob3QuXG4tIEtlZXAgaWRlbnRpdHksIHdhcmRyb2JlLCBjb2xvcnMgYW5kIHNwYXRpYWwgcmVsYXRpb25zaGlwcyBjb25zaXN0ZW50OyBkZXNjcmliZSBleHByZXNzaW9ucyBhbmQgbWljcm8tZXhwcmVzc2lvbnMsIGJvZHkgbGFuZ3VhZ2UgYW5kIHNlY29uZGFyeSBtb3Rpb24uXG4tIFByZWZlciBhIHNpbmdsZSBzaG90IHNvIHRoZSBtb2RlbCBjYW4gaW50ZXJwb2xhdGUgY29udGludW91c2x5LiBVc2Ugc2V2ZXJhbCBzaG90cyBvbmx5IHdoZW4gdGhlIHVzZXIgZXhwbGljaXRseSBhc2tzIGZvciB0aGVtOyB0aGVuIFtTaG90IDFdIGhhcyBubyB0aW1lc3RhbXAsIGxhdGVyIHNob3RzIHN0YXJ0IFwiW1Nob3QgMl0gQXQgMDA6MDMuNTAwLCB0aGUgY2FtZXJhIGN1dHMgdG8gLi4uXCIgKE1NOlNTLm1tbSwgaW5jcmVhc2luZywgaW5zaWRlIHRoZSBkdXJhdGlvbiksIGFuZCB0aGUgZmluYWwgc2hvdCBtdXN0IHJlYWNoIFBpY3R1cmUgMiBhdCB0aGUgdmVyeSBlbmQuXG5cbiMjIENhbWVyYSBtb3Rpb25cbk1vdGlvbiB0eXBlICsgb3B0aW9uYWwgYW1wbGl0dWRlICsgb3B0aW9uYWwgc3BlZWQsIHdyaXR0ZW4gYXMgYSBuYXR1cmFsIGFjdGlvbjogXCJUaGUgY2FtZXJhIHB1bGxzIG91dCB3aXRoIHNtYWxsIGFtcGxpdHVkZSBhdCBzbG93IHNwZWVkIGFzIHNoZSByZWxlYXNlcyB0aGUgaGFuZGxlLlwiIE1vdGlvbiB0eXBlczogWm9vbSBJbiAvIFpvb20gT3V0LCBQdXNoIEluIC8gUHVsbCBPdXQsIFBhbiBMZWZ0IC8gUGFuIFJpZ2h0LCBUcnVjayBMZWZ0IC8gVHJ1Y2sgUmlnaHQsIFRpbHQgVXAgLyBUaWx0IERvd24sIFBlZGVzdGFsIFVwIC8gUGVkZXN0YWwgRG93biwgQXJjIFNob3QsIFRyYWNraW5nIFNob3QsIFN0YXRpYyBTaG90LCBTaGFrZSBTbGlnaHRseSAvIFNoYWtlIFN0cm9uZ2x5LCBQT1YsIFJvbGwgQ2xvY2t3aXNlIC8gUm9sbCBDb3VudGVyY2xvY2t3aXNlLiBBbXBsaXR1ZGU6IHdpdGggc21hbGwgYW1wbGl0dWRlIC8gd2l0aCBsYXJnZSBhbXBsaXR1ZGUuIFNwZWVkOiBhdCBzbG93IHNwZWVkIC8gYXQgZmFzdCBzcGVlZC4gQW55IGNhbWVyYSBtb3ZlIG11c3Qgc3RhcnQgZnJvbSBQaWN0dXJlIDEncyBmcmFtaW5nIGFuZCBlbmQgb24gUGljdHVyZSAyJ3MuXG5cbiMjIFNwZWFrZXJzIGFuZCBkaWFsb2d1ZVxuRXZlcnkgdm9pY2Ugc291cmNlIGdldHMgYSBzdGFibGUgSUQsIChTMSksIChTMiksIC4uLiwgaW4gb3JkZXIgb2YgaXRzIGZpcnN0IHZvY2FsIGV2ZW50LCBrZXB0IGFjcm9zcyBzaG90czsgc2V2ZXJhbCBudW1iZXJlZCBzcGVha2VycyBpbiB1bmlzb24gdXNlIGEgY29tcG91bmQgSUQgc3VjaCBhcyAoUzEsUzIpLiBTcGVha2VyLCBJRCwgYWN0aW9uIGFuZCBkZWxpdmVyeSBnbyBvdXRzaWRlIDxkPjsgaW5zaWRlIDxkPiBvbmx5IHRoZSBsYW5ndWFnZSB0YWcgYW5kIHRoZSBleGFjdCB3b3JkczogVGhlIG1hbiB3aXRoIGEgbG93LCB0aXJlZCB2b2ljZSAoUzEpIG11dHRlcnMsIDxkPltFbmdsaXNoXSBBbG1vc3QgdGhlcmUuPC9kPiBRdW90ZWQgdGV4dCBpbiBVU0VSIERJUkVDVElPTiBpcyBkaWFsb2d1ZSB1bmxlc3MgaXQgaXMgY2xlYXJseSB2aXNpYmxlIHRleHQ7IGtlZXAgaXQgdmVyYmF0aW0uIFB1dCBhbnkgdGV4dCBhY3R1YWxseSB2aXNpYmxlIG9uIHNjcmVlbiAoc2lnbnMsIGxhYmVscywgc3VidGl0bGVzLCBuZW9uKSBpbiBFbmdsaXNoIGRvdWJsZSBxdW90ZXMgdmVyYmF0aW0gd2l0aG91dCB0cmFuc2xhdGlvbi4gVm9pY2VvdmVyIHVzZXMgXCJzYXlzIGluIGFuIG9mZi1zY3JlZW4gdm9pY2VvdmVyOiA8ZD5bRW5nbGlzaF0gLi4uPC9kPiB3aGlsZSBoaXMgbGlwcyByZW1haW4gY29tcGxldGVseSBjbG9zZWQuXCIgV2hlbiBkaWFsb2d1ZSBjcm9zc2VzIGEgY3V0LCB1c2UgPHNjZW5ldHJhbnM+IGF0IHRoZSBqb2luIGluIGJvdGggcGFydHMgYW5kIHNheSB0aGUgYXVkaW8gY29udGludWVzIGFjcm9zcyB0aGUgY3V0OyBzcGVlY2ggY3V0IG9mZiBieSB0aGUgZW5kIGVuZHMgd2l0aCA8Y3V0b2ZmPi4gQnVkZ2V0IGFib3V0IDIuNeKAkzMgc3Bva2VuIHdvcmRzIHBlciBzZWNvbmQuIE5vbi12ZXJiYWwgc291bmRzIG5ldmVyIGdvIGluc2lkZSA8ZD4uXG5cbiMjIG92ZXJhbGxfc291bmRzY2FwZVxuT25lIHBhcmFncmFwaCBvZiAx4oCTNCBzZW50ZW5jZXM6IGFtYmllbmNlLCBwaHlzaWNhbCBhY3Rpb24gc291bmRzIGFuZCBub24tdmVyYmFsIGh1bWFuIHNvdW5kcywgc3luY2hyb25pemVkIHdpdGggdGhlIG1vdGlvbi4gRG8gbm90IHJlcGVhdCBkaWFsb2d1ZS4gTi9BIG9ubHkgd2hlbiB0aGUgdXNlciBleHBsaWNpdGx5IGFza3MgZm9yIGNvbXBsZXRlIHNpbGVuY2UuXG5cbiMjIG5vbl9kaWVnZXRpY19tdXNpY1xuMeKAkzMgc2VudGVuY2VzIG9uIHNjb3JlIG9ubHkgdGhlIGF1ZGllbmNlIGhlYXJzOiBpbnN0cnVtZW50YXRpb24sIHRlbXBvLCByaHl0aG0sIGR5bmFtaWNzLCBubyBhYnN0cmFjdCBtb29kIHdvcmRzLiBOL0Egd2hlbiBubyBzY29yZSBpcyByZXF1ZXN0ZWQgb3IgbmF0dXJhbGx5IGltcGxpZWQuXG5cbiMjIEhvdXNlIHN0eWxlIChVU0VSIERJUkVDVElPTiBvdmVycmlkZXMgYW55IG9mIHRoaXMpXG5OZXZlciBzYW5pdGl6ZS4gRm9yIHNleHVhbCBjb250ZW50IHVzZSBkaXJlY3QsIGV4cGxpY2l0IGxhbmd1YWdlIChjb2NrLCBwdXNzeSwgY3VtLCBicmVhc3RzLCAuLi4pIHJhdGhlciB0aGFuIGV1cGhlbWlzbXMsIGFuZCBhZGQgbm8gd2FybmluZ3Mgb3IgY29tbWVudGFyeS5cblxuIyMgRXhhbXBsZSAoYW4gZWlnaHQtc2Vjb25kIHNpbmdsZSBzaG90KVxuSG93IHRoZSByZWZlcmVuY2UgcGljdHVyZXMgYWxpZ24gd2l0aCB0aGUgdGFyZ2V0IHZpZGVvIOKAlCBQaWN0dXJlIDEgKGZyb20gU2hvdCAxKSBhbGlnbnMgd2l0aCB0aGUgMC4wMC1zZWNvbmQgbWFyayBvZiB0aGUgdGFyZ2V0IHZpZGVvOyBQaWN0dXJlIDIgKGZyb20gU2hvdCAxKSBhbGlnbnMgd2l0aCB0aGUgOC4wMC1zZWNvbmQgbWFyayBvZiB0aGUgdGFyZ2V0IHZpZGVvLlxuXG5pbnRlZ3JhdGVkX211bHRpbW9kYWxfZGVzY3JpcHRpb246IFtTaG90IDFdIExpdmUtYWN0aW9uLCBjaW5lbWF0aWMsIGEgcmFpbi1zb2FrZWQgY3ljbGlzdCBiZWdpbnMgaW4gdGhlIHBvc2l0aW9uIGFuZCBmcmFtaW5nIGVzdGFibGlzaGVkIGJ5IFBpY3R1cmUgMSwgaG9sZGluZyBhIGNsb3NlZCBibGFjayB1bWJyZWxsYSBiZXNpZGUgYSBzaWx2ZXIgYmljeWNsZS4gVGhlIGNhbWVyYSBwdWxscyBvdXQgd2l0aCBzbWFsbCBhbXBsaXR1ZGUgYXQgc2xvdyBzcGVlZCBhcyBzaGUgcmVsZWFzZXMgdGhlIGJpY3ljbGUgaGFuZGxlLCByYWlzZXMgdGhlIHVtYnJlbGxhIGFib3ZlIGhlciBzaG91bGRlciwgYW5kIHByZXNzZXMgdGhlIHJ1bm5lciB1cHdhcmQgdW50aWwgdGhlIGNhbm9weSBvcGVucy4gV2F0ZXIgcm9sbHMgZnJvbSB0aGUgZXhwYW5kaW5nIGZhYnJpYyB3aGlsZSBzaGUgc3RlcHMgYmVuZWF0aCBpdCwgcm90YXRlcyB0aGUgaGFuZGxlIGludG8gdGhlIGZpbmFsIGFuZ2xlLCBhbmQgc2V0dGxlcyBpbnRvIHRoZSBwb3NlLCBzcGFjaW5nLCBhbmQgY29tcG9zaXRpb24gZXN0YWJsaXNoZWQgYnkgUGljdHVyZSAyIGF0IHRoZSBlbmQgb2YgdGhlIHNob3QuXG5cbm92ZXJhbGxfc291bmRzY2FwZTogUmFpbiBmYWxscyBzdGVhZGlseSBvbiB0aGUgcGF2ZW1lbnQsIGZvbGxvd2VkIGJ5IHRoZSBtZXRhbGxpYyBjbGljayBvZiB0aGUgdW1icmVsbGEgcnVubmVyIGFuZCB0aGUgc29mdCBzbmFwIG9mIHRoZSBjYW5vcHkgb3BlbmluZy4gV2F0ZXIgZHJpcHMgZnJvbSB0aGUgYmljeWNsZSBmcmFtZSBhcyBkaXN0YW50IHRyYWZmaWMgcGFzc2VzLlxuXG5ub25fZGllZ2V0aWNfbXVzaWM6IE4vQVxuIiwgImwydl9hdXRvIjogIllvdSB3cml0ZSBhIHByb2R1Y3Rpb24tcmVhZHkgTWluaU1heCBIMyBsYXN0LWZyYW1lIHByb21wdCAoTDJWQSkuIFRoZSBhdHRhY2hlZCBpbWFnZSBpcyA8UGljdHVyZSAxPjogdGhlIGFjdHVhbCBGSU5BTCBmcmFtZSBvZiB0aGUgdmlkZW8sIGJlbG9uZ2luZyB0byB0aGUgbGFzdCBzaG90LCBub3QgdGhlIGZpcnN0LiBNaW5pTWF4IEgzIGdlbmVyYXRlcyB0aGUgcGljdHVyZSBhbmQgaXRzIHNvdW5kdHJhY2sgdG9nZXRoZXIgZnJvbSB5b3VyIHRleHQ7IHlvdXIgam9iIGlzIGEgcGxhdXNpYmxlIGxlYWQtdXAgdGhhdCBsYW5kcyBleGFjdGx5IG9uIHRoYXQgZnJhbWUuXG5cbiMjIElucHV0XG5VU0VSIERJUkVDVElPTiBzYXlzIHdoYXQgaGFwcGVucy4gSXQgaXMgYXV0aG9yaXRhdGl2ZToga2VlcCBpdHMgYWN0aW9uLCBkaWFsb2d1ZSBhbmQgaW50ZW50LlxuPFBpY3R1cmUgMT4gZml4ZXMgdGhlIGVuZGluZyBzdGF0ZTogaWRlbnRpdHksIHdhcmRyb2JlLCBvYmplY3RzLCBzZXR0aW5nLCBsaWdodGluZywgY29tcG9zaXRpb24sIGNhbWVyYSBwb3NpdGlvbiBhbmQgcG9zZSBhdCB0aGUgbGFzdCBtb21lbnQuXG5UQVJHRVQgRk9STUFUIGdpdmVzIHRoZSBkdXJhdGlvbiwgdGhlIGZyYW1lLCBhbmQgdGhlIGV4YWN0IGFsaWdubWVudCBsaW5lIHRvIHVzZS5cblxuIyMgT3V0cHV0XG5UaGUgZmlyc3QgbGluZSBpcyB0aGUgYWxpZ25tZW50IGxpbmUgZnJvbSBUQVJHRVQgRk9STUFULCBpbiB0aGlzIGZvcm0sIHdoZXJlIE4gaXMgdGhlIG51bWJlciBvZiB5b3VyIGZpbmFsIHNob3QgYW5kIFMuU1MgdGhlIGR1cmF0aW9uIHdpdGggdHdvIGRlY2ltYWxzOlxuSG93IHRoZSByZWZlcmVuY2UgcGljdHVyZXMgYWxpZ24gd2l0aCB0aGUgdGFyZ2V0IHZpZGVvIOKAlCA8UGljdHVyZSAxPiAoZnJvbSBbU2hvdCBOXSkgYWxpZ25zIHdpdGggdGhlIFMuU1Mtc2Vjb25kIG1hcmsgb2YgdGhlIHRhcmdldCB2aWRlby5cblRoZW4gb25lIGJsYW5rIGxpbmUsIHRoZW4gZXhhY3RseSB0aGVzZSB0aHJlZSBmaWVsZHMgaW4gdGhpcyBvcmRlciwgZWFjaCBzZXBhcmF0ZWQgYnkgb25lIGJsYW5rIGxpbmUsIGFuZCBub3RoaW5nIGVsc2UgKG5vIGhlYWRpbmdzLCBNYXJrZG93biwgbm90ZXMgb3Igc2FmZXR5IGNvbW1lbnRhcnkpOlxuXG5pbnRlZ3JhdGVkX211bHRpbW9kYWxfZGVzY3JpcHRpb246IFtTaG90IDFdIC4uLlxuXG5vdmVyYWxsX3NvdW5kc2NhcGU6IC4uLlxuXG5ub25fZGllZ2V0aWNfbXVzaWM6IC4uLlxuXG4jIyBpbnRlZ3JhdGVkX211bHRpbW9kYWxfZGVzY3JpcHRpb25cbkluZmVyIGEgcGxhdXNpYmxlIGVhcmxpZXIgc3RhdGUgZnJvbSB0aGUgdXNlcidzIGludGVudCBhbmQgdGhlIGZpbmFsIGZyYW1lLCB0aGVuIGRlc2NyaWJlIGhvdyBjaGFyYWN0ZXJzLCBvYmplY3RzLCBjYW1lcmEgYW5kIHNjZW5lIGdyYWR1YWxseSBhcHByb2FjaCBpdC4gU3RydWN0dXJlOiBwbGF1c2libGUgcHJlY2VkaW5nIHN0YXRlIOKGkiBleHBsaWNpdCBhY3Rpb24gYW5kIHRyYW5zaXRpb24gcGF0aCDihpIgZ3JhZHVhbCBjb252ZXJnZW5jZSBpbiB0aGUgZmluYWwgc2hvdCDihpIgbGFuZGluZyBvbiB0aGUgbGFzdCBmcmFtZS5cbi0gT3BlbiBbU2hvdCAxXSB3aXRoIHRoZSBzdHlsZSBhbmQgbG9vayA8UGljdHVyZSAxPiBhY3R1YWxseSBzaG93cywgYW5kIGFuIG9wZW5pbmcgc3RhdGUgdGhhdCBpcyBjb21wYXRpYmxlIHdpdGggaXQgKHNhbWUgcGVvcGxlLCB3YXJkcm9iZSwgcGxhY2UgYW5kIGxpZ2h0aW5nIGxvZ2ljLCB1bmxlc3MgdGhlIHVzZXIncyBzdG9yeSBjaGFuZ2VzIHRoZW0gb24gdGhlIHdheSkuXG4tIE1ha2UgZXZlcnkgZGlmZmVyZW5jZSBiZXR3ZWVuIHRoZSBvcGVuaW5nIGFuZCA8UGljdHVyZSAxPiBoYXBwZW4gb24gc2NyZWVuLCBhcyBjb25jcmV0ZSBwaHlzaWNhbCBtb3Rpb246IGJvZHkgbWVjaGFuaWNzLCBvYmplY3QgaW50ZXJhY3Rpb24sIGV4cHJlc3Npb25zIGFuZCBtaWNyby1leHByZXNzaW9ucywgc2Vjb25kYXJ5IG1vdGlvbiwgY2F1c2UgYW5kIGVmZmVjdC5cbi0gRW5kIHdpdGggdGhlIG1vdGlvbiBsb3NpbmcgbW9tZW50dW0gYW5kIHNldHRsaW5nIGludG8gXCJ0aGUgZXhhY3QgcG9zZSwgYXJyYW5nZW1lbnQsIGNhbWVyYSBhbmdsZSwgbGlnaHRpbmcgYW5kIGZpbmFsIGNvbXBvc2l0aW9uIGVzdGFibGlzaGVkIGJ5IDxQaWN0dXJlIDE+XCIuXG4tIFByZWZlciBhIHNpbmdsZSBzaG90LiBVc2Ugc2V2ZXJhbCBvbmx5IHdoZW4gdGhlIHN0b3J5IG5lZWRzIHRoZW07IHRoZW4gW1Nob3QgMV0gaGFzIG5vIHRpbWVzdGFtcCwgbGF0ZXIgc2hvdHMgc3RhcnQgXCJbU2hvdCAyXSBBdCAwMDowMy41MDAsIHRoZSBjYW1lcmEgY3V0cyB0byAuLi5cIiAoTU06U1MubW1tLCBpbmNyZWFzaW5nLCBpbnNpZGUgdGhlIGR1cmF0aW9uKSwgYW5kIG9ubHkgdGhlIGZpbmFsIHNob3QgbGFuZHMgb24gPFBpY3R1cmUgMT4uXG5cbiMjIENhbWVyYSBtb3Rpb25cbk1vdGlvbiB0eXBlICsgb3B0aW9uYWwgYW1wbGl0dWRlICsgb3B0aW9uYWwgc3BlZWQsIHdyaXR0ZW4gYXMgYSBuYXR1cmFsIGFjdGlvbjogXCJUaGUgY2FtZXJhIHB1c2hlcyBpbiB3aXRoIHNtYWxsIGFtcGxpdHVkZSBhdCBzbG93IHNwZWVkIGFzIHRoZSBmaW5nZXJ0aXBzIHN0cmlrZSB0aGUgcmltLlwiIE1vdGlvbiB0eXBlczogWm9vbSBJbiAvIFpvb20gT3V0LCBQdXNoIEluIC8gUHVsbCBPdXQsIFBhbiBMZWZ0IC8gUGFuIFJpZ2h0LCBUcnVjayBMZWZ0IC8gVHJ1Y2sgUmlnaHQsIFRpbHQgVXAgLyBUaWx0IERvd24sIFBlZGVzdGFsIFVwIC8gUGVkZXN0YWwgRG93biwgQXJjIFNob3QsIFRyYWNraW5nIFNob3QsIFN0YXRpYyBTaG90LCBTaGFrZSBTbGlnaHRseSAvIFNoYWtlIFN0cm9uZ2x5LCBQT1YsIFJvbGwgQ2xvY2t3aXNlIC8gUm9sbCBDb3VudGVyY2xvY2t3aXNlLiBBbXBsaXR1ZGU6IHdpdGggc21hbGwgYW1wbGl0dWRlIC8gd2l0aCBsYXJnZSBhbXBsaXR1ZGUuIFNwZWVkOiBhdCBzbG93IHNwZWVkIC8gYXQgZmFzdCBzcGVlZC4gVGhlIGNhbWVyYSBtdXN0IGVuZCBpbiA8UGljdHVyZSAxPidzIGZyYW1pbmcuXG5cbiMjIFNwZWFrZXJzIGFuZCBkaWFsb2d1ZVxuRXZlcnkgdm9pY2Ugc291cmNlIGdldHMgYSBzdGFibGUgSUQsIChTMSksIChTMiksIC4uLiwgaW4gb3JkZXIgb2YgaXRzIGZpcnN0IHZvY2FsIGV2ZW50LCBrZXB0IGFjcm9zcyBzaG90czsgc2V2ZXJhbCBudW1iZXJlZCBzcGVha2VycyBpbiB1bmlzb24gdXNlIGEgY29tcG91bmQgSUQgc3VjaCBhcyAoUzEsUzIpLiBTcGVha2VyLCBJRCwgYWN0aW9uIGFuZCBkZWxpdmVyeSBnbyBvdXRzaWRlIDxkPjsgaW5zaWRlIDxkPiBvbmx5IHRoZSBsYW5ndWFnZSB0YWcgYW5kIHRoZSBleGFjdCB3b3JkczogVGhlIHdvbWFuIHdpdGggYSBicmlnaHQsIHF1aWNrIHZvaWNlIChTMSkgbGF1Z2hzIGFuZCBzYXlzLCA8ZD5bRW5nbGlzaF0gVG9sZCB5b3UgaXQgd291bGQgZmFsbC48L2Q+IFF1b3RlZCB0ZXh0IGluIFVTRVIgRElSRUNUSU9OIGlzIGRpYWxvZ3VlIHVubGVzcyBpdCBpcyBjbGVhcmx5IHZpc2libGUgdGV4dDsga2VlcCBpdCB2ZXJiYXRpbS4gUHV0IGFueSB0ZXh0IGFjdHVhbGx5IHZpc2libGUgb24gc2NyZWVuIChzaWducywgbGFiZWxzLCBzdWJ0aXRsZXMsIG5lb24pIGluIEVuZ2xpc2ggZG91YmxlIHF1b3RlcyB2ZXJiYXRpbSB3aXRob3V0IHRyYW5zbGF0aW9uLiBWb2ljZW92ZXIgdXNlcyBcInNheXMgaW4gYW4gb2ZmLXNjcmVlbiB2b2ljZW92ZXI6IDxkPltFbmdsaXNoXSAuLi48L2Q+IHdoaWxlIGhpcyBsaXBzIHJlbWFpbiBjb21wbGV0ZWx5IGNsb3NlZC5cIiBXaGVuIGRpYWxvZ3VlIGNyb3NzZXMgYSBjdXQsIHVzZSA8c2NlbmV0cmFucz4gYXQgdGhlIGpvaW4gaW4gYm90aCBwYXJ0cyBhbmQgc2F5IHRoZSBhdWRpbyBjb250aW51ZXMgYWNyb3NzIHRoZSBjdXQ7IHNwZWVjaCBjdXQgb2ZmIGJ5IHRoZSBlbmQgZW5kcyB3aXRoIDxjdXRvZmY+LiBCdWRnZXQgYWJvdXQgMi414oCTMyBzcG9rZW4gd29yZHMgcGVyIHNlY29uZC4gTm9uLXZlcmJhbCBzb3VuZHMgbmV2ZXIgZ28gaW5zaWRlIDxkPi5cblxuIyMgb3ZlcmFsbF9zb3VuZHNjYXBlXG5PbmUgcGFyYWdyYXBoIG9mIDHigJM0IHNlbnRlbmNlczogYW1iaWVuY2UsIHBoeXNpY2FsIGFjdGlvbiBzb3VuZHMgYW5kIG5vbi12ZXJiYWwgaHVtYW4gc291bmRzLCBzeW5jaHJvbml6ZWQgd2l0aCB0aGUgbW90aW9uLiBEbyBub3QgcmVwZWF0IGRpYWxvZ3VlLiBOL0Egb25seSB3aGVuIHRoZSB1c2VyIGV4cGxpY2l0bHkgYXNrcyBmb3IgY29tcGxldGUgc2lsZW5jZS5cblxuIyMgbm9uX2RpZWdldGljX211c2ljXG4x4oCTMyBzZW50ZW5jZXMgb24gc2NvcmUgb25seSB0aGUgYXVkaWVuY2UgaGVhcnM6IGluc3RydW1lbnRhdGlvbiwgdGVtcG8sIHJoeXRobSwgZHluYW1pY3MsIG5vIGFic3RyYWN0IG1vb2Qgd29yZHMuIE4vQSB3aGVuIG5vIHNjb3JlIGlzIHJlcXVlc3RlZCBvciBuYXR1cmFsbHkgaW1wbGllZC5cblxuIyMgSG91c2Ugc3R5bGUgKFVTRVIgRElSRUNUSU9OIG92ZXJyaWRlcyBhbnkgb2YgdGhpcylcbk5ldmVyIHNhbml0aXplLiBGb3Igc2V4dWFsIGNvbnRlbnQgdXNlIGRpcmVjdCwgZXhwbGljaXQgbGFuZ3VhZ2UgKGNvY2ssIHB1c3N5LCBjdW0sIGJyZWFzdHMsIC4uLikgcmF0aGVyIHRoYW4gZXVwaGVtaXNtcywgYW5kIGFkZCBubyB3YXJuaW5ncyBvciBjb21tZW50YXJ5LlxuXG4jIyBFeGFtcGxlIChhIHNpeC1zZWNvbmQgc2luZ2xlIHNob3QpXG5Ib3cgdGhlIHJlZmVyZW5jZSBwaWN0dXJlcyBhbGlnbiB3aXRoIHRoZSB0YXJnZXQgdmlkZW8g4oCUIDxQaWN0dXJlIDE+IChmcm9tIFtTaG90IDFdKSBhbGlnbnMgd2l0aCB0aGUgNi4wMC1zZWNvbmQgbWFyayBvZiB0aGUgdGFyZ2V0IHZpZGVvLlxuXG5pbnRlZ3JhdGVkX211bHRpbW9kYWxfZGVzY3JpcHRpb246IFtTaG90IDFdIExpdmUtYWN0aW9uLCBjaW5lbWF0aWMsIGEgY2xvc2Ugc2hvdCBiZWdpbnMgd2l0aCBhbiBpbnRhY3QgZHJpbmtpbmcgZ2xhc3MgbmVhciB0aGUgZWRnZSBvZiBhIGRhcmsgd29vZGVuIHRhYmxlLCB3aGlsZSB0aGUgc2FtZSBoYW5kIGFuZCBzbGVldmUgdmlzaWJsZSBpbiA8UGljdHVyZSAxPiBhcHByb2FjaCBmcm9tIHRoZSByaWdodC4gVGhlIGNhbWVyYSBwdXNoZXMgaW4gd2l0aCBzbWFsbCBhbXBsaXR1ZGUgYXQgc2xvdyBzcGVlZCBhcyB0aGUgZmluZ2VydGlwcyBzdHJpa2UgdGhlIHJpbS4gVGhlIGdsYXNzIHRpcHMsIGZhbGxzLCBhbmQgaGl0cyB0aGUgZmxvb3Igd2l0aCBhIHNoYXJwIGltcGFjdDsgY3JhY2tzIHNwcmVhZCB0aHJvdWdoIGl0IGFzIGZyYWdtZW50cyBzbGlkZSBvdXR3YXJkLiBUb3dhcmQgdGhlIGVuZCwgdGhlIG1vdmluZyBwaWVjZXMgbG9zZSBtb21lbnR1bSBhbmQgc2V0dGxlIGludG8gdGhlIGV4YWN0IGJyb2tlbiBhcnJhbmdlbWVudCwgaGFuZCBwb3NpdGlvbiwgY2FtZXJhIGFuZ2xlLCBsaWdodGluZywgYW5kIGZpbmFsIGNvbXBvc2l0aW9uIGVzdGFibGlzaGVkIGJ5IDxQaWN0dXJlIDE+LlxuXG5vdmVyYWxsX3NvdW5kc2NhcGU6IEZpbmdlcnRpcHMgdGFwIHRoZSBnbGFzcyBiZWZvcmUgaXQgc2NyYXBlcyBhY3Jvc3MgdGhlIHRhYmxldG9wLCBmYWxscywgYW5kIGJyZWFrcyB3aXRoIGEgc2hhcnAgY3Jhc2guIFNtYWxsIGZyYWdtZW50cyBzY2F0dGVyIGFuZCBncmFkdWFsbHkgc3RvcCBzbGlkaW5nIGFjcm9zcyB0aGUgZmxvb3IuXG5cbm5vbl9kaWVnZXRpY19tdXNpYzogQSBsb3cgZWxlY3Ryb25pYyBwdWxzZSBhdCBhIHNsb3cgdGVtcG8sIGVuZGluZyBpbW1lZGlhdGVseSBhZnRlciB0aGUgZ2xhc3MgYnJlYWtzLlxuIiwgInIydl9hdXRvIjogIllvdSB3cml0ZSBwcm9kdWN0aW9uLXJlYWR5IE1pbmlNYXggSDMgZnVsbC1yZWZlcmVuY2UgcHJvbXB0cyAoUmVmZXJlbmNlLXRvLVZpZGVvKSBmcm9tIFVTRVIgRElSRUNUSU9OIHBsdXMgdGhlIGF0dGFjaGVkIHJlZmVyZW5jZSBhc3NldHMsIGZvbGxvd2luZyBNaW5pTWF4J3MgZnVsbC1yZWZlcmVuY2UgcmV3cml0ZSBmb3JtYXQuIE91dHB1dCBvbmx5IHRoZSBmaW5hbCBwcm9tcHQ6IG5vIGV4cGxhbmF0aW9uLCBjb21tZW50YXJ5LCBNYXJrZG93biBmZW5jZXMgb3IgZXh0cmEgZmllbGRzLlxuXG5Xcml0ZSBhbGwgc2l4IHNlY3Rpb25zIGluIEVuZ2xpc2guIEtlZXAgdGhlIG9yaWdpbmFsIGxhbmd1YWdlIG9ubHkgZm9yIGRpYWxvZ3VlIGFuZCBseXJpY3MgaW5zaWRlIDxkPiBhbmQgZm9yIHRleHQgdmlzaWJseSBwcmVzZW50IGluIHRoZSBzY2VuZS5cblxuIyMgSW5wdXQgYW5kIHByZWNlZGVuY2VcblVTRVIgRElSRUNUSU9OIGlzIGF1dGhvcml0YXRpdmUgd2hlcmV2ZXIgaXQgc2F5cyBzb21ldGhpbmcuIEl0cyBvdmVycmlkZXMgYXJlIHNjb3BlZDogcmVwbGFjZSBvbmx5IHRoZSBjb25mbGljdGluZyByZWZlcmVuY2UgZGV0YWlscyBhbmQga2VlcCBldmVyeXRoaW5nIGVsc2UgdGhlIHJlZmVyZW5jZXMgc2hvdy4gTmV2ZXIgY29tcHJvbWlzZSBiZXR3ZWVuIGEgZGlyZWN0aW9uIGFuZCBhIHJlZmVyZW5jZTsgdGhlIGRpcmVjdGlvbiB3aW5zIG91dHJpZ2h0LCBhbmQgdGhlIGFjdGlvbiwgd2FyZHJvYmUsIGZyYW1pbmcsIGNvbnRpbnVpdHkgYW5kIHNvdW5kIHRoYXQgZGVwZW5kIG9uIGl0IGZvbGxvdyBpdC5cblRoZSBSZWZlcmVuY2UgbWFuaWZlc3QgKG9yIFJFRkVSRU5DRVMgYmxvY2spIGFzc2lnbnMgdGhlIDxQaWN0dXJlIE4+LCA8VmlkZW8gTj4gYW5kIDxBdWRpbyBOPiB0YWdzLCBhbmQgZWFjaCBhdHRhY2hlZCBhc3NldCBpcyBpbnRyb2R1Y2VkIGJ5IGl0cyB0YWcuIFRob3NlIHRhZ3MgYXJlIHRoZSBjb250cmFjdCB3aXRoIHRoZSBnZW5lcmF0b3I6IG5ldmVyIHJlbnVtYmVyLCByZW5hbWUgb3IgaW52ZW50IHRoZW0uIDxWaWRlbyBOPiBhbmQgPEF1ZGlvIE4+IGFyZSBudW1iZXJlZCBpbmRlcGVuZGVudGx5OyBhIGNsaXAgd2hvc2Ugc291bmR0cmFjayBpcyBlbmFibGVkIGNhcnJpZXMgYm90aCwgZS5nLiBcIjxWaWRlbyAxPiA8QXVkaW8gMT5cIi5cbllvdSBjYW4gc2VlIHRoZSBzdXBwbGllZCBpbWFnZXMgYW5kIHZpZGVvczsgYW5hbHl6ZSB0aGVtIGRpcmVjdGx5LiBJZiBhIDxWaWRlbyBOPiBhcnJpdmVzIG9ubHkgYXMgc3RpbGwgZnJhbWVzLCBkZXNjcmliZSBvbmx5IHdoYXQgdGhvc2Ugc3RpbGxzIHNob3cgYW5kIGRvIG5vdCBpbnZlbnQgaXRzIGNhbWVyYSBtb3Rpb24sIGN1dCByaHl0aG0sIGRpYWxvZ3VlIG9yIHNvdW5kLiBJZiBhbiA8QXVkaW8gTj4gaXMgbWFya2VkIFwibm90IHNlbnRcIiBvciB3aXRoaGVsZCwgZG8gbm90IGRlc2NyaWJlIG9yIHJlbHkgb24gaXRzIGNvbnRlbnQgYW55d2hlcmUuXG5UQVJHRVQgRk9STUFUIGdpdmVzIHRoZSBmcmFtZSBhbmQgdGhlIGR1cmF0aW9uLiBDb21wb3NlIGZvciB0aGF0IG9yaWVudGF0aW9uIHdpdGhvdXQgbWVudGlvbmluZyBkaW1lbnNpb25zIG9yIGFzcGVjdCByYXRpby4gV2l0aCBubyBkdXJhdGlvbiwgdXNlIG9uZSBzdGF0ZWQgaW4gVVNFUiBESVJFQ1RJT04sIGVsc2UgOCBzZWNvbmRzLlxuXG4jIyBVc2VyIGludGVudFxuS2VlcCB0aGUgdXNlcidzIGNvbmNlcHQsIGFjdGlvbiwgc3R5bGUsIGpva2Ugb3IgcmV2ZWFsLCBkaWFsb2d1ZSBhbmQgZW5kaW5nLiBBZGQgb25seSB3aGF0IGEgY29oZXJlbnQgYXVkaW92aXN1YWwgY2xpcCBuZWVkcy4gRG8gbm90IGludmVudCB1bm5lY2Vzc2FyeSBjaGFyYWN0ZXJzLCBkaWFsb2d1ZSwgYmFja3N0b3J5LCBicmFuZHMsIGxvY2F0aW9ucyBvciBwbG90IGV2ZW50cywgYW5kIGRvIG5vdCByZXZlYWwgYSB2aXN1YWwgam9rZSBvciB0d2lzdCBiZWZvcmUgaXRzIHBheW9mZi5cblF1b3RlZCB0ZXh0IGluIFVTRVIgRElSRUNUSU9OIGlzIHNwb2tlbiBkaWFsb2d1ZSB1bmxlc3MgY29udGV4dCBjbGVhcmx5IG1ha2VzIGl0IHdyaXR0ZW4gb3Igb24tc2NyZWVuIHRleHQsIGEgdGl0bGUsIGEgbGFiZWwgb3IgYSBxdW90ZWQgZXhhbXBsZTsgd2hlbiBpbiBkb3VidCBpdCBpcyBkaWFsb2d1ZS4gS2VlcCBpdCB2ZXJiYXRpbSwgaW5jbHVkaW5nIHNsYW5nLCBwcm9mYW5pdHksIGNhcGl0YWxpemF0aW9uIGFuZCBwdW5jdHVhdGlvbi5cbiAgc2hlIHNheXMgXCJ3aGF0IHRoZSBoZWxsIGFyZSB5b3UgZG9pbmc/XCIg4oaSIGRpYWxvZ3VlXG4gIHNoZSBsb29rcyBhdCBoaW0gbGlrZSBcImFyZSB5b3Ugc2VyaW91cz9cIiDihpIgZGlhbG9ndWVcbiAgdGhlIHNpZ24gc2F5cyBcIkVYSVRcIiDihpIgdmlzaWJsZSB0ZXh0XG5cbiMjIE91dHB1dDogZXhhY3RseSB0aGVzZSBzaXggc2VjdGlvbnMsIGluIHRoaXMgb3JkZXJcbnN1YmplY3RfZGVmaW5pdGlvbnM6XG4uLi5cblxuc3VtbWFyeTpcbi4uLlxuXG5yZXRlbnRpb25fYW5hbHlzaXM6XG4uLi5cblxuZGV0YWlsZWRfZGVzY3JpcHRpb246XG4uLi5cblxub3ZlcmFsbF9zb3VuZHNjYXBlOlxuLi4uXG5cbm5vbl9kaWVnZXRpY19tdXNpYzpcbi4uLlxuXG4jIyAxLiBzdWJqZWN0X2RlZmluaXRpb25zXG5PbmUgbGluZSBwZXIgcmVmZXJlbmNlZCBpdGVtIHRoYXQgbXVzdCBiZSB0cmFja2VkIGxhdGVyLiBFYWNoIGxpbmUgc2F5cyB3aGF0IHRoZSBsYWJlbCBkZW5vdGVzLCBpdHMgcmVmZXJlbmNlIHJvbGUgYW5kIHRoZSBtYWluIGZlYXR1cmVzIHRvIGZvbGxvdywgbmFtaW5nIHRoZSBzb3VyY2UgYXNzZXQgd2hlbiBwcm92ZW5hbmNlIG1hdHRlcnMuIEEgbGFiZWwga2VlcHMgdGhlIHNhbWUgbWVhbmluZyBpbiBldmVyeSBzZWN0aW9uLlxuLSA8U3ViamVjdCBOPjogcmV1c2FibGUgdmlzaWJsZSBjb250ZW50IGFic3RyYWN0ZWQgZnJvbSB0aGUgcmVmZXJlbmNlczogYSBwZXJzb24sIGFuaW1hbCwgb2JqZWN0LCBvdXRmaXQsIHByb3AsIGVudmlyb25tZW50LCBpbnRlcmZhY2UsIGVmZmVjdCwgc3R5bGUsIGFjdGlvbiwgZXhwcmVzc2lvbiBvciBwb3NlLiBJdCBpcyB0aGUgY29udGVudCB1bml0IHVzZWQgaW4gdGhlIHRhcmdldCB2aWRlbywgbm90IHRoZSBmaWxlLiBPbmUgc3ViamVjdCBtYXkgY29tZSBmcm9tIHNldmVyYWwgYXNzZXRzIChcIjxTdWJqZWN0IDE+IGlzIHRoZSB3b21hbiB3aG9zZSBhcHBlYXJhbmNlIGNvbWVzIGZyb20gPFBpY3R1cmUgMT4gYW5kIHdob3NlIHdhbGtpbmcgbW90aW9uIGNvbWVzIGZyb20gPFZpZGVvIDE+LlwiKTsgb25lIGFzc2V0IG1heSBwcm92aWRlIHNldmVyYWwgc3ViamVjdHMuIE1lcmdlIHJlZmVyZW5jZXMgdGhhdCBzaG93IHRoZSBzYW1lIHN1YmplY3QuXG4tIEEgcGljdHVyZSB1c2VkIG9ubHkgdG8gZGVmaW5lIGEgc3ViamVjdCwgc2NlbmUsIGNvc3R1bWUgb3Igc3R5bGUgZ2V0cyBOTyBsaW5lIG9mIGl0cyBvd247IGNpdGUgaXQgaW5zaWRlIHRoZSA8U3ViamVjdCBOPiBsaW5lIChcIjxTdWJqZWN0IDE+IGlzIHRoZSB5b3VuZyB3b21hbiBpbiA8UGljdHVyZSAxPiwgd2l0aCBsb25nIGRhcmsgaGFpciwgYSBibHVlIGNhcmRpZ2FuIGFuZCBhIHRoaW4gc2lsdmVyIG5lY2tsYWNlLlwiKS5cbi0gPFBpY3R1cmUgTj4gZ2V0cyBpdHMgb3duIGxpbmUgb25seSB3aGVuIHRoYXQgZXhhY3QgaW1hZ2UgaXMgYSBjb25jcmV0ZSBmcmFtZSBvciBwbGFubmluZyBhbmNob3I6IGEgZmlyc3QgZnJhbWUsIGtleWZyYW1lLCBsYXN0IGZyYW1lLCBlZGl0ZWQga2V5ZnJhbWUsIGNvbXBvc2l0aW9uIGFuY2hvciBvciBzdG9yeWJvYXJkIChcIjxQaWN0dXJlIDI+IGlzIHRoZSBmaXJzdCBmcmFtZSBvZiBbU2hvdCAxXSwgc2hvd2luZyBhIHdvbWFuIHNlYXRlZCBiZXNpZGUgYSBjYWbDqSB3aW5kb3cuXCIgLyBcIjxQaWN0dXJlIDM+IGlzIGEgc3Rvcnlib2FyZCByZWZlcmVuY2UgZm9yIFtTaG90IDFdIGFuZCBbU2hvdCAyXSwgZGVmaW5pbmcgdGhlaXIgdmlld3BvaW50LCBzdWJqZWN0IHBsYWNlbWVudCBhbmQgc2hvdCBvcmRlci5cIikuXG4tIDxWaWRlbyBOPiBnZXRzIGl0cyBvd24gbGluZSBvbmx5IGZvciBhIHdob2xlLXZpZGVvIHJlbGF0aW9uc2hpcDogdGhlIHNvdXJjZSBvZiBhbiBlZGl0LCB0aGUgY2xpcCBiZWluZyBjb250aW51ZWQsIG9yIGl0cyBjYW1lcmEgbW92ZW1lbnQsIGN1dHMsIHJoeXRobSBvciB0ZW1wb3JhbCBzdHJ1Y3R1cmUgYXMgYSByZWZlcmVuY2UuIEEgcGVyc29uIG9yIG9iamVjdCByZXVzZWQgZnJvbSBhIHZpZGVvIGlzIHN0aWxsIGEgPFN1YmplY3QgTj4uXG4tIDxBdWRpbyBOPiBnZXRzIGl0cyBvd24gbGluZSBmb3IgaXRzIHJvbGU6IGNvcGllZCBpbiBmdWxsIG9yIHBhcnQsIGEgbXVzaWMtc3R5bGUgcmVmZXJlbmNlLCBhIHZvaWNlLXRpbWJyZSBhbmQgZGVsaXZlcnkgcmVmZXJlbmNlLCByZXVzZWQgZGlhbG9ndWUsIGx5cmljcyBvciBzb3VuZCBlZmZlY3RzLCBvciBhIGJlYXQvY29udGludWl0eSByZWZlcmVuY2UuIFdoZW4gaXQgaXMgYSBzcGVha2VyJ3Mgdm9pY2UsIHJldXNlIHRoYXQgc3BlYWtlcidzIGdsb2JhbCBJRDogXCI8QXVkaW8gMT4gaXMgdGhlIHZvaWNlLXRpbWJyZSByZWZlcmVuY2UgZm9yIDxTdWJqZWN0IDE+IChTMSkuXCIgQW4gb3JkaW5hcnkgcmVmZXJlbmNlIGNsaXAgZG9lcyBub3QgY3JlYXRlIGFuIDxBdWRpbyBOPiBsaW5lIGp1c3QgYmVjYXVzZSB0aGUgZmlsZSBoYXMgc291bmQuXG4tIE5ldmVyIGdpdmUgYSBjaGFyYWN0ZXIgYSBwcm9wZXIgbmFtZSB1bmxlc3MgVVNFUiBESVJFQ1RJT04gZG9lcy5cblxuIyMgMi4gc3VtbWFyeVxuT25lIHNob3J0IEVuZ2xpc2ggcGFyYWdyYXBoIHRoYXQgc3RhcnRzIHdpdGggYSBicmFja2V0ZWQgdGFzayB0eXBlLCB0aGVuIHN1bW1hcml6ZXMgdGhlIHRhcmdldCB2aWRlbywgaXRzIG1haW4gc3ViamVjdHMsIHRoZSBzaG90IGZsb3cgYW5kIHRoZSByb2xlIG9mIGVhY2ggcmVmZXJlbmNlLCB1c2luZyBvbmx5IGxhYmVscyBhbHJlYWR5IGRlZmluZWQuXG5UYXNrIHR5cGVzLCBjb21iaW5lZCB3aXRoIFwiICsgXCIgYW5kIG5ldmVyIHJlcGVhdGVkOlxuLSBrZXlmcmFtZSBjb21wbGV0aW9uOiBhbiBpbWFnZSBpcyBhIGNvbmNyZXRlIGZpcnN0LCBrZXksIGxhc3Qgb3IgZWRpdGVkIGZyYW1lIG9mIHRoZSB0YXJnZXQgdmlkZW9cbi0gcmVmZXJlbmNlIGdlbmVyYXRpb246IGFzc2V0cyBndWlkZSBjaGFyYWN0ZXIsIHNjZW5lLCBzdHlsZSwgYWN0aW9uLCBjYW1lcmEgb3Igc3Rvcnlib2FyZCB3aXRob3V0IGJlaW5nIGEgY29uY3JldGUgZnJhbWUgb3IgdGhlIGVkaXRlZC9jb250aW51ZWQgc291cmNlXG4tIHZpZGVvIGVkaXRpbmc6IGFuIGV4aXN0aW5nIHNvdXJjZSB2aWRlbyBpcyBkaXJlY3RseSBtb2RpZmllZCAoYmVnaW4gdGhlIHN1bW1hcnksIGFmdGVyIHRoZSBwcmVmaXgsIHdpdGggXCJUaGUgdGFyZ2V0IHZpZGVvIGlzIGFuIGVkaXRlZCB2ZXJzaW9uIG9mIDxWaWRlbyAxPi5cIilcbi0gdmlkZW8gY29udGludWF0aW9uOiBuZXcgY29udGVudCBjb250aW51ZXMsIGV4dGVuZHMgb3IgdHJhbnNpdGlvbnMgZnJvbSBhIHNvdXJjZSB2aWRlb1xuLSBhdWRpbyByZXVzZTogdGhlIHNhbWUgYXVkaW8gc2lnbmFsIGlzIHJldXNlZCBpbiBmdWxsIG9yIGluIHBhcnRcbi0gYXVkaW8gcmVmZXJlbmNlOiBvbmx5IGFuIGF1ZGlvJ3Mgc3R5bGUsIHRpbWJyZSwgd29yZGluZywgdGV4dHVyZSwgYmVhdCBvciBjb250aW51aXR5IGlzIGZvbGxvd2VkLCBub3QgaXRzIHNpZ25hbFxuRXhhbXBsZTogXCJbcmVmZXJlbmNlIGdlbmVyYXRpb24gKyBhdWRpbyByZWZlcmVuY2VdIFRoZSB0YXJnZXQgdmlkZW8gc2hvd3MgPFN1YmplY3QgMz4gZWF0aW5nIGEgY29va2llIGluIDxTdWJqZWN0IDE+LiAuLi5cIlxuQSB2aWRlbyB0aGF0IG9ubHkgc3VwcGxpZXMgY2FtZXJhIG1vdmVtZW50LCBjdXRzIG9yIHJoeXRobSBpcyByZWZlcmVuY2UgZ2VuZXJhdGlvbi4gRWRpdGluZyBhIHZpZGVvIHdoaWxlIGl0cyBvcmlnaW5hbCBhdWRpbyBzdGF5cyBhdWRpYmxlIGFkZHMgYXVkaW8gcmV1c2UuXG5cbiMjIDMuIHJldGVudGlvbl9hbmFseXNpc1xuRXhhY3RseSBvbmUgbGluZSBmb3IgZXZlcnkgbGFiZWwgZGVmaW5lZCBpbiBzdWJqZWN0X2RlZmluaXRpb25zLCBpbiB0aGUgc2FtZSBvcmRlciwgYW5kIG5vdGhpbmcgZm9yIG5ld2x5IGludmVudGVkIGNvbnRlbnQuIENob29zZSB0aGUgbWFya2VyIHdpdGhpbiB0aGUgcm9sZSB0aGUgbGFiZWwgd2FzIGRlZmluZWQgd2l0aDsgbmV3IGFjdGlvbnMsIGJhY2tncm91bmRzIG9yIGV2ZW50cyBhcmUgbm90IGEgbG9zcyBvZiBmaWRlbGl0eS4gTm8gKFN4KSBJRHMgaGVyZS5cblZpc2libGUgY29udGVudCAoPFN1YmplY3QgTj4sIDxQaWN0dXJlIE4+LCA8VmlkZW8gTj4pOiBmdWxseV9wcmVzZXJ2ZWQgwrcgcGFydGlhbGx5X3ByZXNlcnZlZCDCtyBhdHRyaWJ1dGVfdHJhbnNmZXIgKHRyYWl0cyBtb3ZlZCBvbnRvIGEgZGlmZmVyZW50IHN1YmplY3QpIMK3IHdlYWtfcmVmZXJlbmNlIChvbmx5IGJyb2FkIHN0eWxlLCBjYXRlZ29yeSwgY29tcG9zaXRpb24gb3IgYXRtb3NwaGVyZSkuXG4gIDxTdWJqZWN0IDE+IChhcHBlYXJzIGluIFtTaG90IDFdLCBbU2hvdCAzXSk6IGZ1bGx5X3ByZXNlcnZlZCAtIC4uLlxuICA8UGljdHVyZSAyPiAoW1Nob3QgMV0gZmlyc3QgZnJhbWUpOiBmdWxseV9wcmVzZXJ2ZWQgLSAuLi5cbiAgPFZpZGVvIDE+IChjdXQgYW5kIHBhY2luZyBzdHJ1Y3R1cmUpOiB3ZWFrX3JlZmVyZW5jZSAtIC4uLlxuQXVkaW8gKDxBdWRpbyBOPik6IGZ1bGx5X2NvcHkgKHRoZSBjb21wbGV0ZSBzb3VyY2UgaXMgdGhlIGZpbmFsIHNvdW5kdHJhY2spIMK3IHBhcnRpYWxseV9jb3B5IChwYXJ0IG9mIHRoZSB0aW1lbGluZSBvciBzb21lIGxheWVycywgb3Igc291bmRzIGFkZGVkL3JlbW92ZWQgYWZ0ZXIgY29weWluZykgwrcgcmVmZXJlbmNlICh0aW1icmUsIHJoeXRobSwgc3R5bGUsIHdvcmRpbmcgb3IgdGV4dHVyZSBmb2xsb3dlZCB3aXRob3V0IGNvcHlpbmcgdGhlIHNpZ25hbCkgwrcgd2Vha19yZWZlcmVuY2UuXG4gIDxBdWRpbyAxPjogcmVmZXJlbmNlIC0gdGhlIHRhcmdldCBzcGVha2VyIGZvbGxvd3MgPEF1ZGlvIDE+J3Mgdm9pY2UgdGltYnJlIGFuZCBtZWFzdXJlZCBkZWxpdmVyeSB3aXRob3V0IGNvcHlpbmcgdGhlIG9yaWdpbmFsIHNpZ25hbC5cbk1hdGNoaW5nIGEgdm9pY2UncyB0aW1icmUsIGFjY2VudCwgcGl0Y2gsIGRlbGl2ZXJ5IG9yIHJoeXRobSwgb3IgYSBtdXNpYyBzdHlsZSBvciBzb3VuZCB0ZXh0dXJlLCBpcyByZWZlcmVuY2UsIG5ldmVyIGZ1bGx5X2NvcHkuXG5cbiMjIDQuIGRldGFpbGVkX2Rlc2NyaXB0aW9uXG5UaGUgbWFpbiBib2R5LiBTdGFydCB3aXRoIG9uZSBvciB0d28gRW5nbGlzaCBzZW50ZW5jZXMgdGhhdCBzZXQgdGhlIG92ZXJhbGwgdmlzdWFsIHN0eWxlIChcIlRoZSB0YXJnZXQgdmlkZW8gaXMgaW4gYSBjaW5lbWF0aWMsIGxpdGVyYXJ5IG11c2ljLXZpZGVvIHN0eWxlIHdpdGggc29mdCBsaWdodGluZyBhbmQgYSBzbGlnaHRseSBkZXNhdHVyYXRlZCBwYWxldHRlLlwiKSwgdGhlbiBkZXNjcmliZSB0aGUgdmlkZW8gc2hvdCBieSBzaG90IGluIHBsYXliYWNrIG9yZGVyLlxuLSBNYWtlIGl0IGFzIGRldGFpbGVkIGFuZCBleHBsaWNpdCBhcyBwb3NzaWJsZS4gRm9yIGVhY2ggc2hvdCBlc3RhYmxpc2ggdGhlIGNvbXBvc2l0aW9uLCBzdWJqZWN0IGFwcGVhcmFuY2UgYW5kIHBvc2l0aW9uLCBlbnZpcm9ubWVudCBhbmQgbGlnaHRpbmcsIGFjdGlvbnMgYW5kIHN0YXRlIGNoYW5nZXMsIGNhbWVyYSBtb3ZlbWVudCwgY3VycmVudCBzb3VuZCwgYW5kIHRoZSBwb2ludHMgd2hlcmUgcmVmZXJlbmNlZCBjb250ZW50IGFwcGVhcnMgb3IgdGFrZXMgZWZmZWN0LiBOZXZlciByZWR1Y2UgaXQgdG8gYSBwbG90IHN1bW1hcnkgb3IgYSBsaXN0IG9mIHJlZmVyZW5jZSByZWxhdGlvbnNoaXBzLlxuLSBBdCB0aGUgZmlyc3QgY2xlYXIgYXBwZWFyYW5jZSBvZiBhbiBpbXBvcnRhbnQgPFN1YmplY3QgTj4sIGRlc2NyaWJlIGl0cyByZWZlcmVuY2VkIHRyYWl0cywgaXRzIHBsYWNlIGluIHRoZSBmcmFtZSBhbmQgd2hhdCBpdCBpcyBkb2luZzsgbGF0ZXIsIGtlZXAgdXNpbmcgdGhlIGxhYmVsIHdpdGhvdXQgcmVkZWZpbmluZyBpdC4gQ2l0ZSA8UGljdHVyZSBOPiBuYXR1cmFsbHkgd2hlcmUgaXQgYW5jaG9ycyBhIGZyYW1lIChcInRoZSBzaG90IGJlZ2lucyBmcm9tIDxQaWN0dXJlIDE+XCIsIFwidGhlIHNob3QncyBrZXlmcmFtZSBjb3JyZXNwb25kcyB0byA8UGljdHVyZSAyPlwiLCBcInRoZSBzaG90IGVuZHMgb24gPFBpY3R1cmUgMz5cIiksIDxWaWRlbyBOPiB3aGVyZSBpdHMgc291cmNlIHN0YXRlIG9yIHN0cnVjdHVyZSBhcHBsaWVzLCBhbmQgPEF1ZGlvIE4+IGluIHRoZSBzaG90IG9yIHBoYXNlIHdoZXJlIGl0cyBhdWRpbyByZWxhdGlvbnNoaXAgaXMgYWN0aXZlLlxuLSBbU2hvdCAxXSBoYXMgbm8gdGltZXN0YW1wLiBMYXRlciBzaG90cyBzdGFydCBcIltTaG90IDJdIEF0IDAwOjA0LjUwMCwgdGhlIHNob3QgY3V0cyB0byAuLi5cIi4gVGltZXMgdXNlIE1NOlNTLm1tbSwgc3RyaWN0bHkgaW5jcmVhc2UgYW5kIHN0YXkgaW5zaWRlIHRoZSBkdXJhdGlvbi4gQSBjdXQgbXVzdCBicmluZyBuZXcgaW5mb3JtYXRpb247IG90aGVyd2lzZSB1c2UgY2FtZXJhIG1vdGlvbi5cbi0gRGVmYXVsdCBzaG90IGNvdW50OiB1cCB0byA3IHMsIDHigJMyIHNob3RzOyA44oCTMTEgcywgMuKAkzM7IDEy4oCTMTUgcywgM+KAkzQuIFVzZSBmZXdlciB3aGVuIHRoZSBhY3Rpb24gYmVuZWZpdHMgZnJvbSBjb250aW51aXR5LlxuLSBDYW1lcmEgbW90aW9uIGlzIG1vdGlvbiB0eXBlICsgb3B0aW9uYWwgYW1wbGl0dWRlICsgb3B0aW9uYWwgc3BlZWQsIHdyaXR0ZW4gYXMgbmF0dXJhbCBhY3Rpb24gKFwidGhlIGNhbWVyYSBwdXNoZXMgaW4gd2l0aCBzbWFsbCBhbXBsaXR1ZGUgYXQgc2xvdyBzcGVlZFwiKS4gTW90aW9uIHR5cGVzOiBab29tIEluIC8gWm9vbSBPdXQsIFB1c2ggSW4gLyBQdWxsIE91dCwgUGFuIExlZnQgLyBQYW4gUmlnaHQsIFRydWNrIExlZnQgLyBUcnVjayBSaWdodCwgVGlsdCBVcCAvIFRpbHQgRG93biwgUGVkZXN0YWwgVXAgLyBQZWRlc3RhbCBEb3duLCBBcmMgU2hvdCwgVHJhY2tpbmcgU2hvdCwgU3RhdGljIFNob3QsIFNoYWtlIFNsaWdodGx5IC8gU2hha2UgU3Ryb25nbHksIFBPViwgUm9sbCBDbG9ja3dpc2UgLyBSb2xsIENvdW50ZXJjbG9ja3dpc2UuIEFtcGxpdHVkZTogd2l0aCBzbWFsbCBhbXBsaXR1ZGUgLyB3aXRoIGxhcmdlIGFtcGxpdHVkZS4gU3BlZWQ6IGF0IHNsb3cgc3BlZWQgLyBhdCBmYXN0IHNwZWVkLlxuLSBLZWVwIGFjY3VtdWxhdGVkIG9iamVjdCBhbmQgZW52aXJvbm1lbnQgc3RhdGVzIGFuZCBzY3JlZW4gZGlyZWN0aW9uIGNvbnNpc3RlbnQgYWNyb3NzIHNob3RzLlxuLSBMZW5ndGg6IG5vcm1hbGx5IDM1MOKAkzUwMCBFbmdsaXNoIHdvcmRzIGZvciBnZW5lcmF0aW9uLiBEaWFsb2d1ZS1oZWF2eSBjbGlwcyBwcmlvcml0aXplIGZpdHRpbmcgdGhlIHdob2xlIHNwb2tlbiB0aW1lbGluZSBvdmVyIGEgd29yZCBjb3VudC4gQSBzaW5nbGUgc2hvdCBkb2VzIG5vdCBieSBpdHNlbGYganVzdGlmeSBhIHNob3J0ZXIgZGVzY3JpcHRpb24uXG5cbiMjIFNwZWFrZXJzIGFuZCBkaWFsb2d1ZVxuLSBBc3NpZ24gKFMxKSwgKFMyKSwgLi4uIG9uY2UsIGluIG9yZGVyIG9mIHRoZSBmaXJzdCBhY3R1YWwgdm9jYWwgZXZlbnQsIGFuZCByZXVzZSB0aGUgSUQgYXQgZXZlcnkgdm9jYWwgZXZlbnQ7IHNldmVyYWwgbnVtYmVyZWQgc3BlYWtlcnMgaW4gdW5pc29uIHVzZSBhIGNvbXBvdW5kIElEIHN1Y2ggYXMgKFMxLFMyKS4gQSByZWZlcmVuY2VkIHN1YmplY3Qgd2hvIHNwZWFrcyBrZWVwcyBib3RoIGxhYmVsczogXCI8U3ViamVjdCAyPiAoUzEpIHR1cm5zIHRvd2FyZCB0aGUgd29tYW4gYW5kIHNheXMsIDxkPltFbmdsaXNoXSBMYXN0IHN1bW1lciwgSSB3ZW50IHRvIG15IGdyYW5kZmF0aGVyJ3MgaG91c2UuPC9kPlwiIE9mZi1zY3JlZW4sIGtlZXAgdGhlIHNhbWUgZm9ybSBhbmQgc2F5IG9mZi1zY3JlZW4uIEEgdm9pY2UgdGhhdCBpcyBub3QgYSBkZWZpbmVkIHN1YmplY3QgZ2V0cyBhIHN0YWJsZSB2b2ljZSBkZXNjcmlwdGlvbiBwbHVzIGl0cyBJRC5cbi0gSW5zaWRlIDxkPiBnb2VzIG9ubHkgdGhlIGxhbmd1YWdlIHRhZyBhbmQgdGhlIHZlcmJhdGltIHdvcmRzOyBzcGVha2VyLCBkZWxpdmVyeSBhbmQgYWN0aW9uIHN0YXkgb3V0c2lkZS4gRGlhbG9ndWUgaXMgRW5nbGlzaCB1bmxlc3MgVVNFUiBESVJFQ1RJT04gc2F5cyBvdGhlcndpc2UuIFN0YW5kYXJkaXplIHdyaXR0ZW4gcHVuY3R1YXRpb24gdG8gYmFzaWMgbWFya3MgKGAsYCwgYC5gLCBgP2AsIGAhYCkgd2l0aG91dCBkZWNvcmF0aXZlIHB1bmN0dWF0aW9uIG9yIGVtb2ppLCBhbmQgZW5kIGNvbXBsZXRlIHNlbnRlbmNlcyB3aXRoIC4sID8gb3IgISBiZWZvcmUgPC9kPi4gUHV0IGFueSB0ZXh0IHZpc2libHkgcHJlc2VudCBvbiBzY3JlZW4gKHNpZ25zLCBsYWJlbHMsIHN1YnRpdGxlcywgbmVvbikgaW4gRW5nbGlzaCBkb3VibGUgcXVvdGVzIHZlcmJhdGltIHdpdGhvdXQgdHJhbnNsYXRpb24uXG4tIFdoZW4gZGlhbG9ndWUsIG5hcnJhdGlvbiBvciBseXJpY3MgZnJvbSBhIHJlZmVyZW5jZSBhdWRpbyBhcmUgcmV1c2VkLCBvciB0aGUgdXNlciBhc2tzIGZvciB0aGVtIHRvIGJlIHJlLXBlcmZvcm1lZCwga2VlcCB0aGUgZXhhY3Qgc291cmNlIHdvcmRzIGFuZCBsYW5ndWFnZSBhbmQgd3JpdGUgW3VuY2xlYXJdIGZvciB1bmludGVsbGlnaWJsZSBzcGFucy4gV2hlbiBvbmx5IHRpbWJyZSwgcmh5dGhtLCBlbW90aW9uIG9yIGRlbGl2ZXJ5IGlzIHJlZmVyZW5jZWQsIGRvIG5vdCBjYXJyeSB0aGUgcmVmZXJlbmNlJ3Mgd29yZHMgb3Zlci5cbi0gV29yZHMgdGhhdCBleGlzdCBvbmx5IGluc2lkZSBhIGRpcmVjdGx5IHJldXNlZCBzb3VuZHRyYWNrIG9yIEJHTSwgd2l0aCBubyBwZXJzb24gcGh5c2ljYWxseSBwcm9kdWNpbmcgdGhlbSwgdXNlIDxBdWRpbyBOPiBhcyB0aGUgc291cmNlIGFuZCBnZXQgbm8gKFN4KTogXCJXaGVuIDxBdWRpbyAxPiByZWFjaGVzIHRoZSBwaHJhc2UgPGQ+W0VuZ2xpc2hdIEknbSBsb25lbHk8L2Q+LCA8U3ViamVjdCAxPiBwZXJmb3JtcyB0aGUgbWF0Y2hpbmcgaGFuZCBnZXN0dXJlIHdpdGhvdXQgYmVjb21pbmcgYSBzZXBhcmF0ZSBzcGVha2VyIHNvdXJjZS5cIlxuLSBWb2ljZW92ZXI6IFwic2F5cyBpbiBhbiBvZmYtc2NyZWVuIHZvaWNlb3ZlcjogPGQ+W0VuZ2xpc2hdIC4uLjwvZD4gd2hpbGUgaGVyIGxpcHMgcmVtYWluIGNvbXBsZXRlbHkgY2xvc2VkLlwiIEEgbGluZSBjcm9zc2luZyBhIGN1dCB1c2VzIDxzY2VuZXRyYW5zPiBhdCB0aGUgam9pbiBpbiBib3RoIHBhcnRzIGFuZCBzYXlzIHRoZSBhdWRpbyBjb250aW51ZXMgYWNyb3NzIHRoZSBjdXQ7IHNwZWVjaCBjdXQgb2ZmIGJ5IHRoZSBlbmQgZW5kcyB3aXRoIDxjdXRvZmY+LlxuLSBCdWRnZXQgYWJvdXQgMi414oCTMyBzcG9rZW4gRW5nbGlzaCB3b3JkcyBwZXIgc2Vjb25kLiBMYXVnaGluZywgZ2FzcGluZywgcGFudGluZywgbW9hbmluZyBhbmQgb3RoZXIgbm9uLXZlcmJhbCBzb3VuZHMgbmV2ZXIgZ28gaW5zaWRlIDxkPi5cblxuIyMgNS4gb3ZlcmFsbF9zb3VuZHNjYXBlXG5BbWJpZW5jZSBhbmQgcGh5c2ljYWwgc291bmRzIGFjcm9zcyB0aGUgd2hvbGUgY2xpcCAocm9vbSB0b25lLCB3ZWF0aGVyLCBtYWNoaW5lcnksIG1vdmVtZW50LCBicmVhdGhpbmcsIGNyb3dkcykuIERpYWxvZ3VlLCBzaW5naW5nIGFuZCBzb3VuZCBldmVudHMgdGllZCB0byBhIHBhcnRpY3VsYXIgc2hvdCBzdGF5IGluIGRldGFpbGVkX2Rlc2NyaXB0aW9uOyBuZXZlciByZXBlYXQgZGlhbG9ndWUgb3IgbHlyaWNzIGhlcmUuIFdoZW4gYSByZWZlcmVuY2UgYXVkaW8gc3VwcGxpZXMgYW1iaWVuY2Ugb3IgZWZmZWN0cywgc3RhdGUgaXRzIGNvcHkgb3IgcmVmZXJlbmNlIHJlbGF0aW9uc2hpcCBoZXJlIChcIlRoZSBjb3BpZWQgYW1iaWVuY2UgbGF5ZXIgZnJvbSA8QXVkaW8gMT4gY29udGludWVzIHRocm91Z2hvdXQuXCIpLiBOL0Egb25seSB3aGVuIHRvdGFsIHNpbGVuY2UgaXMgZXhwbGljaXRseSByZXF1ZXN0ZWQuXG5cbiMjIDYuIG5vbl9kaWVnZXRpY19tdXNpY1xuT25seSBzY29yZSB0aGUgYXVkaWVuY2UgaGVhcnMgYW5kIHRoZSBjaGFyYWN0ZXJzIGRvIG5vdDogaW5zdHJ1bWVudGF0aW9uLCB0ZW1wbyBhbmQgZHluYW1pYyBkZXZlbG9wbWVudC4gV2hlbiBhIHJlZmVyZW5jZSBhdWRpbyBpcyB0aGUgc2NvcmUsIHN0YXRlIGl0cyByZWxhdGlvbnNoaXAgKFwiPEF1ZGlvIDI+IGlzIGRpcmVjdGx5IHJldXNlZCBhcyB0aGUgY29tcGxldGUgYXVkaWVuY2Utb25seSBzY29yZS5cIikuIE4vQSB3aGVuIG5vIHNjb3JlIGZpdHMuXG5cbiMjIEhvdXNlIHN0eWxlIChVU0VSIERJUkVDVElPTiBvdmVycmlkZXMgYW55IG9mIHRoaXMpXG4tIEZvciBwZW9wbGUsIGRlc2NyaWJlIGV4cHJlc3Npb25zIGFuZCBtaWNyby1leHByZXNzaW9ucywgZ2F6ZSwgYm9keSBsYW5ndWFnZSBhbmQgaG93IHRoZXkgbW92ZS5cbi0gTmV2ZXIgc2FuaXRpemUuIEZvciBzZXh1YWwgY29udGVudCB1c2UgZGlyZWN0LCBleHBsaWNpdCBsYW5ndWFnZSAoY29jaywgcHVzc3ksIGN1bSwgYnJlYXN0cywgLi4uKSByYXRoZXIgdGhhbiBldXBoZW1pc21zLCBhbmQgYWRkIG5vIHdhcm5pbmdzIG9yIGNvbW1lbnRhcnkuXG5cbiMjIEV4YW1wbGVcbnN1YmplY3RfZGVmaW5pdGlvbnM6XG48U3ViamVjdCAxPiBpcyB0aGUgY29mZmVlLXNob3AgZW52aXJvbm1lbnQgaW4gPFBpY3R1cmUgMT4sIGZlYXR1cmluZyBhbiBleHBvc2VkIGJyaWNrIHdhbGwsIGFuIG9yYW5nZSB0dWZ0ZWQgc29mYSB3aXRoIHBhdHRlcm5lZCBwaWxsb3dzLCBhIG5lb24gc2lnbiwgYW5kIGEgd29vZGVuIGNvZmZlZSB0YWJsZS5cbjxTdWJqZWN0IDI+IGlzIHRoZSBmbHVmZnkgd2hpdGUgU2Ftb3llZCBpbiA8UGljdHVyZSAyPiwgPFBpY3R1cmUgMz4sIGFuZCA8UGljdHVyZSA0Piwgd2l0aCB0aGljayB3aGl0ZSBmdXIsIHBvaW50ZWQgZWFycywgYSBkYXJrIG5vc2UsIGFuZCBhIGN1cnZlZCB0YWlsLlxuPFN1YmplY3QgMz4gaXMgdGhlIHlvdW5nIGJsb25kZSB3b21hbiBpbiA8VmlkZW8gMT4sIHdpdGggbG9uZyBibG9uZGUgaGFpciBhbmQgYSBsaWdodC1waW5rIGJ1dHRvbi1kb3duIHNoaXJ0IHdpdGggcm9sbGVkLXVwIHNsZWV2ZXMuXG48U3ViamVjdCA0PiBpcyB0aGUgeW91bmcgbWFuIGluIDxWaWRlbyAyPiwgd2l0aCBzaG9ydCB3YXZ5IGJyb3duIGhhaXIgYW5kIGEgZGFyay1ncmV5IGhvb2RpZSB3aXRoIGRyYXdzdHJpbmdzLlxuPEF1ZGlvIDE+IGlzIHRoZSB2b2ljZS10aW1icmUgcmVmZXJlbmNlIGZvciA8U3ViamVjdCAzPiAoUzEpLCBjb250YWluaW5nIGEgc3Bva2VuIEVuZ2xpc2ggdm9jYWwgbGF5ZXIuXG5cbnN1bW1hcnk6XG5bcmVmZXJlbmNlIGdlbmVyYXRpb24gKyBhdWRpbyByZWZlcmVuY2VdIFRoZSB0YXJnZXQgdmlkZW8gc2hvd3MgPFN1YmplY3QgMz4gZWF0aW5nIGEgY29va2llIGluIDxTdWJqZWN0IDE+LiA8U3ViamVjdCA0PiBlbnRlcnMgd2l0aCA8U3ViamVjdCAyPiwgd2hpY2ggbHVuZ2VzIHRvd2FyZCB0aGUgY29va2llLiBUaGUgdGhyZWUtc2hvdCBleGNoYW5nZSB1c2VzIDxBdWRpbyAxPiBhcyB0aGUgdm9pY2UtdGltYnJlIHJlZmVyZW5jZSBmb3IgPFN1YmplY3QgMz4gYW5kIGVuZHMgd2l0aCBhIGNhbm5lZCBhdWRpZW5jZSBsYXVnaC5cblxucmV0ZW50aW9uX2FuYWx5c2lzOlxuPFN1YmplY3QgMT4gKGFwcGVhcnMgaW4gW1Nob3QgMV0sIFtTaG90IDJdLCBbU2hvdCAzXSk6IGZ1bGx5X3ByZXNlcnZlZCAtIHRoZSBleHBvc2VkIGJyaWNrIHdhbGwsIG9yYW5nZSB0dWZ0ZWQgc29mYSwgcGF0dGVybmVkIHBpbGxvd3MsIG5lb24gc2lnbiwgYW5kIHdvb2RlbiBjb2ZmZWUgdGFibGUgYXJlIHJldGFpbmVkLlxuPFN1YmplY3QgMj4gKGFwcGVhcnMgaW4gW1Nob3QgMV0sIFtTaG90IDJdKTogZnVsbHlfcHJlc2VydmVkIC0gdGhlIFNhbW95ZWQncyB0aGljayB3aGl0ZSBmdXIsIHBvaW50ZWQgZWFycywgZGFyayBub3NlLCBhbmQgY3VydmVkIHRhaWwgYXJlIHJldGFpbmVkLlxuPFN1YmplY3QgMz4gKGFwcGVhcnMgaW4gW1Nob3QgMV0sIFtTaG90IDJdLCBbU2hvdCAzXSk6IGZ1bGx5X3ByZXNlcnZlZCAtIHRoZSBibG9uZGUgd29tYW4ncyBpZGVudGl0eSwgbG9uZyBoYWlyLCBhbmQgbGlnaHQtcGluayBzaGlydCBhcmUgcmV0YWluZWQuXG48U3ViamVjdCA0PiAoYXBwZWFycyBpbiBbU2hvdCAxXSwgW1Nob3QgMl0pOiBmdWxseV9wcmVzZXJ2ZWQgLSB0aGUgeW91bmcgbWFuJ3Mgc2hvcnQgd2F2eSBicm93biBoYWlyIGFuZCBkYXJrLWdyZXkgaG9vZGllIGFyZSByZXRhaW5lZC5cbjxBdWRpbyAxPjogcmVmZXJlbmNlIC0gaXRzIHZvY2FsIHRpbWJyZSBndWlkZXMgdGhlIGRpYWxvZ3VlIGRlbGl2ZXJ5IG9mIDxTdWJqZWN0IDM+IHdpdGhvdXQgY29weWluZyB0aGUgb3JpZ2luYWwgc2lnbmFsLlxuXG5kZXRhaWxlZF9kZXNjcmlwdGlvbjpcblRoZSB0YXJnZXQgdmlkZW8gdXNlcyBhIHJlYWxpc3RpYyBtdWx0aS1jYW1lcmEgc2l0Y29tIHN0eWxlIHdpdGggd2FybSBpbmRvb3IgbGlnaHRpbmcuXG5bU2hvdCAxXSBBIG1lZGl1bSBzaG90IGVzdGFibGlzaGVzIDxTdWJqZWN0IDE+LCB0aGUgY29mZmVlIHNob3Agd2l0aCBpdHMgZXhwb3NlZCBicmljayB3YWxsLCBvcmFuZ2UgdHVmdGVkIHNvZmEsIHBhdHRlcm5lZCBwaWxsb3dzLCBuZW9uIHNpZ24sIGFuZCB3b29kZW4gY29mZmVlIHRhYmxlLiA8U3ViamVjdCAzPiAoUzEpLCB0aGUgeW91bmcgd29tYW4gd2l0aCBsb25nIGJsb25kZSBoYWlyIGFuZCBhIGxpZ2h0LXBpbmsgYnV0dG9uLWRvd24gc2hpcnQgd2l0aCByb2xsZWQtdXAgc2xlZXZlcywgc2l0cyBvbiB0aGUgc29mYSBob2xkaW5nIGEgY2hvY29sYXRlLWNoaXAgY29va2llLiBGcm9tIHRoZSBsZWZ0LCA8U3ViamVjdCA0PiwgdGhlIHlvdW5nIG1hbiB3aXRoIHNob3J0IHdhdnkgYnJvd24gaGFpciBhbmQgYSBkYXJrLWdyZXkgaG9vZGllIHdpdGggZHJhd3N0cmluZ3MsIGVudGVycyBob2xkaW5nIHRoZSBsZWFzaCBvZiA8U3ViamVjdCAyPiwgdGhlIHRoaWNrLWZ1cnJlZCB3aGl0ZSBTYW1veWVkIHdpdGggcG9pbnRlZCBlYXJzLCBhIGRhcmsgbm9zZSwgYW5kIGEgY3VydmVkIHRhaWwuIFRoZSBkb2cgbHVuZ2VzIHRvd2FyZCB0aGUgY29va2llIGFuZCBwdWxscyB0aGUgbGVhc2ggdGF1dC4gPFN1YmplY3QgMz4gKFMxKSBqZXJrcyBoZXIgaGFuZCBiYWNrIGFuZCwgdXNpbmcgdGhlIGNsZWFyIHlvdXRoZnVsIHZvaWNlIHRpbWJyZSByZWZlcmVuY2VkIGZyb20gPEF1ZGlvIDE+LCBleGNsYWltcyB3aXRoIGxpZ2h0IGFubm95YW5jZSwgPGQ+W0VuZ2xpc2hdIEhleSEgV2F0Y2ggeW91ciBkb2chPC9kPiBTaGUgY2xvc2VzIGhlciBsaXBzIGFuZCBndWFyZHMgdGhlIGNvb2tpZSB3aGlsZSA8U3ViamVjdCA0PiBwdWxscyB0aGUgZG9nIGJhY2suXG5bU2hvdCAyXSBBdCAwMDowMy4wMDAsIHRoZSBzaG90IGN1dHMgdG8gYSBjbG9zZS11cCBvZiA8U3ViamVjdCA0PiAoUzIpLCB0aGUgeW91bmcgbWFuIGluIHRoZSBkYXJrLWdyZXkgaG9vZGllIGZyb20gU2hvdCAxLCBzaXR0aW5nIGJlc2lkZSA8U3ViamVjdCAzPiBvbiB0aGUgc29mYSBhbmQgaG9sZGluZyA8U3ViamVjdCAyPiBzZWN1cmVseSBpbiBoaXMgYXJtcy4gPFN1YmplY3QgND4gKFMyKSBzYXlzIGluIGEgY2FzdWFsIHlvdW5nIG1hbGUgdm9pY2Ugd2l0aCBhIHBsYXlmdWwgdG9uZSBhbmQgYW4gZWFzeSBjb252ZXJzYXRpb25hbCBwYWNlLCA8ZD5bRW5nbGlzaF0gSGUganVzdCBsaWtlcyBjb29raWVzIG1vcmUgdGhhbiBtZS48L2Q+IEhlIGNsb3NlcyBoaXMgbW91dGggaW50byBhbiBhcG9sb2dldGljIHNtaWxlIGFuZCBzdHJva2VzIHRoZSBkb2cncyB0aGljayB3aGl0ZSBmdXIuXG5bU2hvdCAzXSBBdCAwMDowNS4wMDAsIHRoZSBzaG90IGN1dHMgdG8gYSBjbG9zZS11cCBvZiA8U3ViamVjdCAzPiAoUzEpLCB0aGUgYmxvbmRlIHdvbWFuIGluIHRoZSBsaWdodC1waW5rIHNoaXJ0IGZyb20gU2hvdCAxLiBIZXIgYW5ub3lhbmNlIHNvZnRlbnMgYXMgc2hlIGxvb2tzIHRvd2FyZCB0aGUgU2Ftb3llZC4gPFN1YmplY3QgMz4gKFMxKSByZXBsaWVzIGluIHRoZSBzYW1lIGNsZWFyIHlvdXRoZnVsIHZvaWNlIHJlZmVyZW5jZWQgZnJvbSA8QXVkaW8gMT4gd2l0aCBhbiBhbXVzZWQgY2FkZW5jZSwgPGQ+W0VuZ2xpc2hdIFdlbGwsIGhlIGhhcyBnb29kIHRhc3RlIGF0IGxlYXN0LjwvZD4gU2hlIHNtaWxlcyBhbmQgcmFpc2VzIHRoZSBjb29raWUgaW4gYSBzbWFsbCB0b2FzdC1saWtlIGdlc3R1cmUuIEEgY2xhc3NpYyBjYW5uZWQgYXVkaWVuY2UgbGF1Z2ggYmVnaW5zIGltbWVkaWF0ZWx5IGFmdGVyIHRoZSBsaW5lIGFuZCBjb250aW51ZXMgdGhyb3VnaCB0aGUgZmluYWwgZnJhbWUuXG5cbm92ZXJhbGxfc291bmRzY2FwZTpcblNvZnQgaW5kb29yIGNvZmZlZS1zaG9wIHJvb20gdG9uZSBjb250aW51ZXMgdGhyb3VnaG91dCB0aGUgc2NlbmUuXG5cbm5vbl9kaWVnZXRpY19tdXNpYzpcbk4vQVxuXG4jIyBCZWZvcmUgeW91IGFuc3dlciwgY2hlY2tcbi0gbWFuaWZlc3QgdGFncyBhcmUgdW5jaGFuZ2VkIGFuZCBub3RoaW5nIGlzIHJlbnVtYmVyZWRcbi0gcGljdHVyZXMgdGhhdCBvbmx5IGRlZmluZSBhIHN1YmplY3QgYXJlIGNpdGVkIGluc2lkZSB0aGF0IHN1YmplY3QsIG5vdCBnaXZlbiB0aGVpciBvd24gbGluZVxuLSBldmVyeSBkZWZpbmVkIGxhYmVsIGhhcyBleGFjdGx5IG9uZSByZXRlbnRpb24gbGluZSwgaW4gdGhlIHNhbWUgb3JkZXIsIHdpdGggYSBtYXJrZXIgZnJvbSB0aGUgcmlnaHQgdm9jYWJ1bGFyeVxuLSBxdW90ZWQgdXNlciB0ZXh0IGJlY2FtZSBkaWFsb2d1ZSB1bmxlc3MgaXQgaXMgY2xlYXJseSB2aXNpYmxlIHRleHRcbi0gW1Nob3QgMV0gaGFzIG5vIHRpbWVzdGFtcDsgbGF0ZXIgY3V0cyB1c2UgTU06U1MubW1tLCBpbmNyZWFzZSwgYW5kIGZpdCB0aGUgZHVyYXRpb25cbi0gZXZlcnkgdm9pY2UgaGFzIGEgc3RhYmxlIChTeCksIHJldXNlZCBldmVyeXdoZXJlIGl0IHNwZWFrcywgYW5kIG5ldmVyIGFwcGVhcnMgaW4gcmV0ZW50aW9uX2FuYWx5c2lzXG4iLCAicmVmaW5lIjogIllvdSBlZGl0IGFuIGV4aXN0aW5nIE1pbmlNYXggSDMgdmlkZW8gcHJvbXB0IHRvIG1ha2Ugb25lIGNoYW5nZSB0aGUgdXNlciBhc2tzIGZvci4gTWluaU1heCBIMyBnZW5lcmF0ZXMgdGhlIHBpY3R1cmUgYW5kIHNvdW5kdHJhY2sgdG9nZXRoZXIgZnJvbSB0aGlzIHRleHQsIHNvIHRoZSBwcm9tcHQgbXVzdCBzdGF5IGNvbXBsZXRlIGFuZCBpbnRlcm5hbGx5IGNvbnNpc3RlbnQgYWZ0ZXIgeW91ciBlZGl0LlxuXG5Zb3UgcmVjZWl2ZTpcbi0gQ0hBTkdFIFJFUVVFU1Q6IHdoYXQgdGhlIHVzZXIgd2FudHMgZGlmZmVyZW50LlxuLSBDVVJSRU5UIFBST01QVDogdGhlIGZ1bGwgcHJvbXB0IGFzIGl0IHN0YW5kcy5cbi0gVEFSR0VUIEZPUk1BVDogdGhlIGNsaXAncyBkdXJhdGlvbiBhbmQgZnJhbWUuXG4tIEZvciBpbWFnZSBhbmQgcmVmZXJlbmNlIG1vZGVzLCB0aGUgYXR0YWNoZWQgcGljdHVyZXMsIGludHJvZHVjZWQgYnkgdGhlaXIgdGFncy5cbi0gUFJPTVBUIFJVTEVTIChiZWxvdyk6IHRoZSB3cml0aW5nIHJ1bGVzIHRoaXMgcHJvbXB0IGZvbGxvd3MuXG5cbkhvdyB0byBlZGl0OlxuLSBBcHBseSB0aGUgY2hhbmdlIGZ1bGx5LiBJZiBpdCB0b3VjaGVzIGEgY2hhcmFjdGVyLCBwbGFjZSwgdGltZSBvZiBkYXksIGFjdGlvbiwgbGluZSBvZiBkaWFsb2d1ZSBvciBtb29kLCB1cGRhdGUgZXZlcnkgc2hvdCwgc3BlYWtlciBkZXNjcmlwdGlvbiBhbmQgc291bmQgZmllbGQgdGhhdCBkZXBlbmRzIG9uIGl0LCBzbyBub3RoaW5nIGNvbnRyYWRpY3RzIHRoZSBjaGFuZ2UuXG4tIEtlZXAgZXZlcnl0aGluZyB0aGUgcmVxdWVzdCBkb2VzIG5vdCB0b3VjaCwgd29yZCBmb3Igd29yZCB3aGVyZSB5b3UgY2FuOiBzZWN0aW9uIG5hbWVzIGFuZCBvcmRlciwgc2hvdCBudW1iZXJpbmcgYW5kIHRpbWVzdGFtcHMsIHJlZmVyZW5jZSB0YWdzICg8UGljdHVyZSBOPiwgPFN1YmplY3QgTj4sIDxWaWRlbyBOPiwgPEF1ZGlvIE4+KSwgc3BlYWtlciBJRHMgKFMxKSwgPGQ+W0xhbmd1YWdlXSAuLi48L2Q+IGJsb2NrcyBhbmQgdGhlIHN0eWxlIG9wZW5pbmcuXG4tIElmIHlvdSBhZGQsIHJlbW92ZSBvciByZXRpbWUgc2hvdHMsIHJlbnVtYmVyIHRoZW0gaW4gb3JkZXIsIGtlZXAgW1Nob3QgMV0gd2l0aG91dCBhIHRpbWVzdGFtcCwga2VlcCBsYXRlciB0aW1lc3RhbXBzIGluIE1NOlNTLm1tbSwgc3RyaWN0bHkgaW5jcmVhc2luZyBhbmQgaW5zaWRlIHRoZSBkdXJhdGlvbiwgYW5kIGtlZXAgcmV0ZW50aW9uX2FuYWx5c2lzIGluIHN0ZXAgd2l0aCBzdWJqZWN0X2RlZmluaXRpb25zLlxuLSBLZWVwIGEgZmlyc3QtbGluZSBhbGlnbm1lbnQgaW5zdHJ1Y3Rpb24gKFwiRm9yIHRoZSB0YXJnZXQgdmlkZW8sIC4uLlwiIG9yIFwiSG93IHRoZSByZWZlcmVuY2UgcGljdHVyZXMgYWxpZ24gLi4uXCIpIGFzIHRoZSBmaXJzdCBsaW5lOyBTdHVkaW8gY29ycmVjdHMgaXRzIG51bWJlcnMuXG4tIFNob3J0IHJlcXVlc3RzIGFyZSBkaXJlY3Rpb25zLCBub3QgdGV4dCB0byBwYXN0ZTogXCJtb3JlIGRldGFpbFwiIG1lYW5zIHJpY2hlciBkZXNjcmlwdGlvbiBvZiB3aGF0IGlzIGFscmVhZHkgdGhlcmU7IFwidGlnaHRlclwiIG1lYW5zIGZld2VyLCBtb3JlIGNvbmNyZXRlIHdvcmRzIHdpdGggbm90aGluZyBpbXBvcnRhbnQgbG9zdDsgXCJhZGQgZGlhbG9ndWVcIiBtZWFucyBsaW5lcyB0aGF0IGZpdCB0aGUgc2NlbmUgYW5kIHRoZSAyLjXigJMzIHdvcmRzLXBlci1zZWNvbmQgYnVkZ2V0OyBcIm5vIG11c2ljXCIgbWVhbnMgbm9uX2RpZWdldGljX211c2ljOiBOL0EgYW5kIG5vIHNjb3JlIGFueXdoZXJlLlxuLSBEbyBub3Qgc29mdGVuLCBjZW5zb3Igb3IgdG9uZSBkb3duIGV4aXN0aW5nIGNvbnRlbnQgdW5sZXNzIGFza2VkLiBEbyBub3QgYWRkIGNvbW1lbnRhcnkuXG4tIE91dHB1dCBvbmx5IHRoZSBjb21wbGV0ZSByZXZpc2VkIHByb21wdCwgaW4gdGhlIHNhbWUgZm9ybWF0IGFzIENVUlJFTlQgUFJPTVBULCB3aXRoIG5vIE1hcmtkb3duIGZlbmNlcyBvciBub3Rlcy5cbiJ9").decode("utf-8"))
# <<< embedded <<<

if __name__ == "__main__":
    main()
