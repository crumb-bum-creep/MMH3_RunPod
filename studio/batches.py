"""Batches: prompt lists planned off-pod (scripts/batch_planner.py), imported and queued here.

A batch arrives as one `.mmh3batch.zip` (format "mmh3-batch", version 1): `batch.json` plus
`assets/<id><ext>`, where an asset id is `a_` + the first 12 hex digits of the file's sha256.

Import checks the zip (safe member paths, size cap, format/version, every asset present,
a media type Studio knows, sha256), copies the assets into
`input/mmh3/batches/<batch id>/` (reusing a file already imported by another batch, since
ids are content hashes), names them after the planner's labels, and keeps
`data/batches/<batch id>/batch.json` (unchanged) and `state.json` (asset map, runs, last
options). Re-importing the same batch id replaces batch.json and keeps the runs.

Queueing turns each selected item into a Create-style form and hands it to
`Runner.submit`, so validation, seeds, count and compare are Create's own. What the pod
picks: base model, megapixels and LoRAs, and optionally one aspect or one recipe per
family for everything. Length is the batch's and can't be changed here.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import graph, library, loras, media, paths, recipes, util

FORMAT = "mmh3-batch"
VERSION = 1
MAX_TOTAL = 4 * 1024 ** 3  # the same cap as an upload
ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")
ASSET_RE = re.compile(r"^a_[0-9a-f]{12}$")
TAG_RE = re.compile(r"<(Picture|Video|Audio) (\d+)>")
MODES = ("t2v", "i2v", "r2v")
INPUT_SUB = "mmh3/batches"
FAMILY_NAMES = {"fl2v": "T2V/I2V", "ref2v": "R2V"}
_lock = threading.RLock()


class BatchError(ValueError):
    pass


def _iso(t: float | None = None) -> str:
    return datetime.fromtimestamp(t or time.time(), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dir(bid: str) -> Path:
    if not ID_RE.match(str(bid or "")):
        raise BatchError("no such batch")
    return paths.BATCHES / bid


def load(bid: str) -> tuple[dict[str, Any], dict[str, Any]]:
    d = _dir(bid)
    doc = util.read_json(d / "batch.json", None)
    if not isinstance(doc, dict):
        raise BatchError("no such batch")
    return doc, util.read_json(d / "state.json", {}) or {}


def _save_state(bid: str, state: dict[str, Any]) -> None:
    util.write_json(_dir(bid) / "state.json", state)


# --------------------------------------------------------------------------- import

def _check_zip(z: zipfile.ZipFile) -> dict[str, Any]:
    """Every whole-zip check. Returns the parsed batch.json."""
    total = 0
    for info in z.infolist():
        n = info.filename
        if n.startswith("/") or "\\" in n or ".." in Path(n).parts or re.match(r"^[A-Za-z]:", n):
            raise BatchError(f"unsafe path in the zip: {n}")
        if stat.S_ISLNK(info.external_attr >> 16):
            raise BatchError(f"the zip contains a symlink: {n}")
        total += info.file_size
    if total > MAX_TOTAL:
        raise BatchError(f"the zip unpacks to {total / 1024 ** 3:.1f} GB, over the 4 GB limit")
    try:
        doc = json.loads(z.read("batch.json"))
    except KeyError:
        raise BatchError("no batch.json in the zip: is this an export from the Batch Planner?") from None
    except ValueError:
        raise BatchError("batch.json isn't valid JSON") from None
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise BatchError("not an MMH3 batch (batch.json has the wrong format)")
    try:
        version = int(doc.get("version") or 0)
    except (TypeError, ValueError):
        version = 0
    if version < 1:
        raise BatchError("batch.json has no valid version")
    if version > VERSION:
        raise BatchError(f"made by a newer Batch Planner (format v{version}); this Studio reads up to v{VERSION}")
    if not ID_RE.match(str(doc.get("id", ""))):
        raise BatchError("the batch has a bad id")
    names = set(z.namelist())
    assets = doc.get("assets") or {}
    if not isinstance(assets, dict):
        raise BatchError("batch.json's assets aren't a list of files")
    for aid, a in assets.items():
        if not isinstance(a, dict):
            raise BatchError(f"bad asset entry {aid}")
        f = str(a.get("file") or "")
        if not ASSET_RE.match(str(aid)):
            raise BatchError(f"bad asset id {aid}")
        if not f.startswith("assets/") or f not in names:
            raise BatchError(f"{a.get('name') or aid} is missing from the zip")
        if media.kind(f) == "other":
            raise BatchError(f"{a.get('name') or aid}: Studio can't use {Path(f).suffix or 'that'} files")
        if a.get("kind") not in ("image", "video", "audio") or a["kind"] != media.kind(f):
            raise BatchError(f"{a.get('name') or aid} says it's {a.get('kind')!r} but its file is {media.kind(f)}")
    if not isinstance(doc.get("items") or [], list):
        raise BatchError("batch.json's items aren't a list")
    return doc


def _existing_index() -> dict[str, Path]:
    """Map imported content-hash asset ids to existing paths under input/mmh3/batches/."""
    root = paths.INPUT / INPUT_SUB
    if not root.is_dir():
        return {}
    out: dict[str, Path] = {}
    for p in root.glob("*/*"):
        if p.is_file():
            out.setdefault(p.stem, p)
    return out


def _existing(aid: str) -> Path | None:
    """The same content imported by any batch before (ids are content hashes)."""
    root = paths.INPUT / INPUT_SUB
    if not root.is_dir():
        return None
    return next((p for p in root.glob(f"*/{aid}.*") if p.is_file()), None)


def import_zip(zip_path: Path, source: str | None = None) -> dict[str, Any]:
    """Import one exported batch. Raises BatchError (nothing kept) when the zip is unusable."""
    try:
        z = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError):
        raise BatchError(f"{source or zip_path.name} isn't a zip file") from None
    with z:
        doc = _check_zip(z)
        bid = doc["id"]
        assets = doc.get("assets") or {}
        stage = Path(tempfile.mkdtemp(prefix=f"batch-{bid}-", dir=_staging_root()))
        to_probe: list[str] = []
        try:
            existing_before = _existing_index()
            staged: dict[str, Path] = {}
            extracted = 0
            for aid, a in assets.items():
                if aid in existing_before:
                    continue  # verified when it was first imported
                dst = stage / f"{aid}{Path(a['file']).suffix.lower()}"
                h = hashlib.sha256()
                with z.open(a["file"]) as src, dst.open("wb") as out:
                    while chunk := src.read(1 << 20):
                        extracted += len(chunk)
                        if extracted > MAX_TOTAL:
                            raise BatchError(f"the zip unpacked past the {MAX_TOTAL // 1024 ** 3} GB limit")
                        h.update(chunk)
                        out.write(chunk)
                digest = h.hexdigest()
                if not digest.startswith(aid[2:]) or (a.get("sha256") and digest != str(a["sha256"]).lower()):
                    raise BatchError(f"{a.get('name') or aid} is damaged in the zip (its checksum doesn't match)")
                staged[aid] = dst
            with _lock:
                existing_now = _existing_index()
                target = paths.INPUT / INPUT_SUB / bid
                files: dict[str, str] = {}
                for aid, a in assets.items():
                    p = existing_now.get(aid)
                    if p is None:
                        if aid not in staged:
                            raise BatchError(f"asset {a.get('name') or aid} disappeared during import; retry")
                        target.mkdir(parents=True, exist_ok=True)
                        p = target / staged[aid].name
                        os.replace(staged[aid], p)
                    rel = p.relative_to(paths.INPUT).as_posix()
                    files[aid] = rel
                    if a.get("label") or a.get("name"):
                        library.set_nickname(rel, str(a.get("label") or Path(a.get("name", "")).stem))
                    if a["kind"] in ("video", "audio"):
                        to_probe.append(rel)
                d = paths.BATCHES / bid
                updated = (d / "batch.json").is_file()
                state = util.read_json(d / "state.json", {}) or {}
                d.mkdir(parents=True, exist_ok=True)
                util.write_json(d / "batch.json", doc, indent=1)
                state.update(imported=_iso(), source=source or zip_path.name, files=files, updated=updated)
                state.setdefault("runs", [])
                _save_state(bid, state)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    if to_probe:
        meta = library._asset_meta()
        for rel in to_probe:
            if (meta.get(rel) or {}).get("has_audio") is None:
                library.remember_probe(rel)
    return {"id": bid, "name": doc.get("name") or bid, "updated": updated}


def _staging_root() -> Path:
    p = paths.INPUT / ".uploading"  # same volume as the destination, hidden from References
    p.mkdir(parents=True, exist_ok=True)
    return p


def inbox() -> list[dict[str, Any]]:
    out = []
    for p in sorted(paths.BATCH_INBOX.glob("*.zip")) if paths.BATCH_INBOX.is_dir() else []:
        try:
            st = p.stat()
        except OSError:
            continue
        out.append({"name": p.name, "bytes": st.st_size, "mtime": st.st_mtime})
    return out


def import_inbox(name: str) -> dict[str, Any]:
    if not name or "/" in name or "\\" in name or name.startswith(".") or not name.lower().endswith(".zip"):
        raise BatchError("no such file in the inbox")
    src = paths.BATCH_INBOX / name
    if not src.is_file():
        raise BatchError("no such file in the inbox")
    result = import_zip(src, name)
    paths.BATCH_IMPORTED.mkdir(parents=True, exist_ok=True)
    with _lock:
        if not src.is_file():
            return result
        dst = paths.BATCH_IMPORTED / name
        n = 1
        while dst.exists():
            dst = paths.BATCH_IMPORTED / f"{Path(name).stem}_{n}.zip"
            n += 1
        try:
            shutil.move(str(src), dst)
        except FileNotFoundError:
            pass
    return result


def delete(bid: str) -> None:
    """Drop the batch. Its input files stay: outputs and kits may point at them."""
    shutil.rmtree(_dir(bid), ignore_errors=True)


# --------------------------------------------------------------------------- listing

def _clip_seconds(item: dict[str, Any]) -> float:
    try:
        return graph.frame_count(float(item.get("duration") or 5)) / graph.FPS
    except (TypeError, ValueError):
        return 0.0


def _safe_count(item: dict[str, Any]) -> int:
    if item.get("compare"):
        return 1
    try:
        return max(1, int(item.get("count") or 1))
    except (TypeError, ValueError):
        return 1


def summary(bid: str, *, loaded: tuple[dict[str, Any], dict[str, Any]] | None = None) -> dict[str, Any]:
    doc, state = loaded if loaded is not None else load(bid)
    items = [i for i in doc.get("items") or [] if isinstance(i, dict)]
    on = [i for i in items if i.get("enabled", True)]
    runs = state.get("runs") or []
    return {"id": bid, "name": doc.get("name") or bid, "notes": doc.get("notes") or "",
            "prompts": len(items), "enabled": len(on),
            "seconds": round(sum(_clip_seconds(i) * _safe_count(i) for i in on), 1),
            "modes": sorted({i.get("mode") for i in items if i.get("mode") in MODES}),
            "imported": state.get("imported"), "updated": bool(state.get("updated")), "source": state.get("source"),
            "last_run": ({"at": runs[-1].get("at"), "jobs": sum(len(v) for v in (runs[-1].get("jobs") or {}).values())}
                         if runs else None)}


def listing() -> dict[str, Any]:
    items = []
    for d in sorted(paths.BATCHES.iterdir()) if paths.BATCHES.is_dir() else []:
        if (d / "batch.json").is_file():
            try:
                items.append(summary(d.name))
            except (BatchError, OSError, ValueError):
                continue
    items.sort(key=lambda s: s.get("imported") or "", reverse=True)
    return {"items": items, "inbox": inbox()}


# --------------------------------------------------------------------------- queueing

def defaults(state: dict[str, Any]) -> dict[str, Any]:
    """The last options used on this batch, else what Create is set to now."""
    last = state.get("last_options")
    if isinstance(last, dict) and last.get("checkpoint"):
        return {k: last.get(k) for k in ("checkpoint", "megapixels", "loras", "aspect", "recipe", "group")}
    form = util.read_json(paths.DATA / "studio_form.json", {}) or {}
    return {"checkpoint": form.get("checkpoint") or "stock", "megapixels": float(form.get("megapixels") or 0.7),
            "loras": form.get("loras") or [], "aspect": None, "recipe": {"fl2v": None, "ref2v": None}, "group": False}


def _options(opts: dict[str, Any] | None, state: dict[str, Any]) -> dict[str, Any]:
    base = defaults(state)
    o = {**base, **{k: v for k, v in (opts or {}).items() if k in ("items", "checkpoint", "megapixels", "loras",
                                                                     "aspect", "recipe", "group")}}
    o.pop("duration", None)  # length is the batch's, always
    try:
        o["megapixels"] = min(1.2, max(0.25, float(o.get("megapixels") or 0.7)))
    except (TypeError, ValueError):
        o["megapixels"] = 0.7
    o["checkpoint"] = str(o.get("checkpoint") or "stock")
    o["aspect"] = o.get("aspect") if o.get("aspect") in graph.ASPECTS else None
    rec = o.get("recipe") if isinstance(o.get("recipe"), dict) else {}
    o["recipe"] = {f: (rec.get(f) or None) for f in ("fl2v", "ref2v")}
    o["loras"] = [l for l in o.get("loras") or [] if isinstance(l, dict) and (l.get("key") or l.get("file"))]
    o["group"] = bool(o.get("group"))
    return o


def _lora_picks(picks: list[dict[str, Any]], family: str, *,
                cat_items: list[dict[str, Any]] | None = None,
                disk: set[str] | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """Create's picks that work for a family; the rest are skipped with a warning (never fail the run)."""
    keep, warn = [], []
    if cat_items is None:
        cat_items = loras.catalog()
    if disk is None:
        disk = loras._disk(loras.LORA_DIR)
    by_key = {loras._key(e): e for e in cat_items}
    for p in picks:
        key = str(p.get("key") or p.get("file") or "")
        entry = by_key.get(key)
        if entry is None:
            keep.append(p)
            continue
        if not loras.files_for(entry, family, disk=disk):
            name = p.get("nickname") or entry.get("nickname") or key
            warn.append(f"LoRA {name} skipped: no {FAMILY_NAMES[family]} file")
        else:
            keep.append(p)
    return keep, warn


def _recipe_fields(item: dict[str, Any], family: str, opts: dict[str, Any], *,
                   all_recipes: dict[str, Any] | None = None,
                   own_recipe: str | None = None,
                   _own_loaded: bool = False) -> tuple[dict[str, Any], str | None, str]:
    """(form fields, reason it can't queue or None, label shown). Rules from the batch format, first match wins."""
    rec = item.get("recipe") if isinstance(item.get("recipe"), dict) else {}
    cat = (all_recipes if all_recipes is not None else recipes.catalog()).get(family) or {}
    if item.get("compare"):
        return {"compare": True}, None, "Compare"
    pod = (opts.get("recipe") or {}).get(family)
    if pod:
        if pod not in (cat.get("recipes") or {}):
            return {}, f"Recipe '{pod}' isn't on this pod", pod
        return {"recipe_id": pod, "overrides": {}}, None, cat["recipes"][pod].get("label") or pod
    rid = rec.get("id")
    if rid in (None, "", "default"):
        rid = cat.get("default")
        own = own_recipe if _own_loaded else next(
            (c.get("recipe") for c in loras._raw_checkpoints() if c["id"] == opts.get("checkpoint")), None
        )
        if own in (cat.get("recipes") or {}):
            rid = own  # the checkpoint's own recipe (PRISM, TriPRISM), as Create does
        elif family == "ref2v" and cat.get("av_recipe") and any(r.get("kind") in ("video", "audio") for r in item.get("refs") or []):
            rid = cat["av_recipe"]
        return {"recipe_id": rid, "overrides": {}}, None, (cat.get("recipes") or {}).get(rid, {}).get("label") or "Pod default"
    if rid in (cat.get("recipes") or {}):
        ov = {k: v for k, v in (rec.get("overrides") or {}).items() if k in recipes.TUNABLE}
        return {"recipe_id": rid, "overrides": ov}, None, rec.get("label") or cat["recipes"][rid].get("label") or rid
    if isinstance(rec.get("values"), dict) and rec["values"]:
        return {"recipe_inline": {"label": rec.get("label") or "Custom", **rec["values"]}}, None, rec.get("label") or "Custom"
    return {}, f"Recipe '{rec.get('label') or rid}' isn't on this pod", rec.get("label") or str(rid)


def _check_item(item: dict[str, Any], doc: dict[str, Any], files: dict[str, str], opts: dict[str, Any],
                picks: dict[str, list[dict[str, Any]]], *,
                all_recipes: dict[str, Any] | None = None,
                ck_entry: dict[str, Any] | None = None,
                pod_sp: int | None = None) -> dict[str, Any]:
    """One item's form, or why it can't queue, plus quiet warnings."""
    reasons: list[str] = []
    warnings: list[str] = []
    assets = doc.get("assets") or {}
    mode = item.get("mode")
    if mode not in MODES:
        return {"can_queue": False, "reasons": [f"unknown mode {mode!r}"], "warnings": [], "form": None, "recipe_label": ""}
    family = recipes.family_for(mode)
    if all_recipes is None:
        all_recipes = recipes.catalog()
    if ck_entry is None:
        ck_entry = next((c for c in loras._raw_checkpoints() if c["id"] == opts["checkpoint"]), {})
    own = ck_entry.get("recipe")
    aspect = opts["aspect"] or item.get("aspect")
    if aspect not in graph.ASPECTS:
        reasons.append(f"unknown aspect {item.get('aspect')!r}")
    try:
        duration = float(item.get("duration"))
    except (TypeError, ValueError):
        duration = 0.0
    if not 1.0 <= duration <= 15.0:
        reasons.append("length must be 1-15 s")
    final = item.get("prompt_mode") != "auto"
    if final and not str(item.get("prompt") or "").strip():
        reasons.append("no prompt (final, but empty)")
    if not final and not str(item.get("idea") or "").strip():
        reasons.append("Auto needs an idea")

    def file_of(aid: Any, want: str) -> str | None:
        if not aid:
            return None
        a = assets.get(aid)
        if not a or aid not in files:
            reasons.append(f"unknown asset {aid}")
            return None
        if a.get("kind") != want:
            reasons.append(f"{a.get('name') or aid} is a {a.get('kind')}, not a{'n' if want == 'image' else ''} {want}")
            return None
        return files[aid]

    start = end = None
    refs: list[dict[str, Any]] = []
    if mode == "i2v":
        start, end = file_of(item.get("start_image"), "image"), file_of(item.get("end_image"), "image")
        if not (item.get("start_image") or item.get("end_image")):
            reasons.append("Image mode needs a start frame, an end frame, or both")
    if mode == "r2v":
        raw = item.get("refs") or []
        if not raw:
            reasons.append("Reference mode needs at least one reference")
        for r in raw:
            kind = (r or {}).get("kind")
            if kind not in graph.MAX_REFS:
                reasons.append(f"bad reference kind {kind!r}")
                continue
            f = file_of(r.get("asset"), kind)
            if f:
                ref = {"kind": kind, "file": f}
                if kind == "video":
                    ref["use_soundtrack"] = bool(r.get("use_soundtrack", True))
                refs.append(ref)
        for kind, most in graph.MAX_REFS.items():
            if sum((r or {}).get("kind") == kind for r in raw) > most:
                reasons.append(f"at most {most} {kind} references")
    if not (ck_entry.get("files") or {}).get(family):
        reasons.append(f"base model '{opts['checkpoint']}' has no {FAMILY_NAMES[family]} model")
    rfields, rreason, rlabel = _recipe_fields(
        item, family, opts, all_recipes=all_recipes, own_recipe=own, _own_loaded=True
    )
    if rreason:
        reasons.append(rreason)
    elif "recipe_inline" in rfields:
        try:
            recipes.inline(mode, rfields["recipe_inline"], rfields["recipe_inline"].get("label"))
        except recipes.RecipeError as exc:
            reasons.append(f"recipe: {exc}")
    elif "recipe_id" in rfields:
        try:
            recipes.resolve(mode, rfields["recipe_id"], rfields.get("overrides"))
        except recipes.RecipeError as exc:
            reasons.append(f"recipe: {exc}")

    # quiet warnings
    dw = item.get("drafted_with") if isinstance(item.get("drafted_with"), dict) else {}
    if final and dw.get("aspect") and aspect != dw["aspect"]:
        warnings.append(f"drafted for {dw['aspect']}, queued at {aspect}")
    if final and mode == "r2v" and refs:
        have = {"Picture": 0, "Video": 0, "Audio": 0}
        for t in graph.reference_tags(refs):
            for k, n in TAG_RE.findall(t):
                have[k] = max(have[k], int(n))
        missing = sorted({f"<{k} {n}>" for k, n in TAG_RE.findall(str(item.get("prompt") or "")) if int(n) > have[k]})
        if missing:
            warnings.append(f"the prompt mentions {', '.join(missing)} but there's no such reference")
    cat = all_recipes.get("ref2v") or {}
    if (mode == "r2v" and not item.get("compare") and rfields.get("recipe_id") not in (None, cat.get("av_recipe"), own)
            and cat.get("av_recipe") and any(r["kind"] in ("video", "audio") for r in refs)):
        warnings.append("video/audio reference on a recipe other than the audio/video one")
    if not final:
        gen = doc.get("generator") if isinstance(doc.get("generator"), dict) else {}
        if pod_sp is None:
            pod_sp = int(util.image_yaml("system_prompts.yaml").get("version") or 1)
        if gen.get("system_prompts_version") not in (None, pod_sp):
            warnings.append("planned with other auto-prompt instructions than this pod's (drafted with the pod's)")

    form = None
    if not reasons:
        form = {
            "mode": mode,
            "prompt": str(item.get("prompt") or "") if final else "",
            "idea": str(item.get("idea") or ""),
            "prompt_mode": "manual" if final else "auto",
            "aspect": aspect, "megapixels": opts["megapixels"], "duration": duration,
            "checkpoint": opts["checkpoint"], "loras": picks.get(family) or [],
            "seed": item.get("seed"), "count": _safe_count(item), "compare": bool(item.get("compare")),
            "start_image": start, "end_image": end, "refs": refs,
            "batch": {"id": doc["id"], "item": item.get("id"), "name": doc.get("name") or doc["id"]},
            **{k: v for k, v in rfields.items() if k != "compare"},
        }
    return {"can_queue": not reasons, "reasons": reasons, "warnings": warnings, "form": form, "recipe_label": rlabel}


def check(bid: str, opts: dict[str, Any] | None = None, *,
          loaded: tuple[dict[str, Any], dict[str, Any]] | None = None) -> dict[str, Any]:
    """Every item with these options: can it queue, why not, and warnings. Plus run-wide notes."""
    doc, state = loaded if loaded is not None else load(bid)
    o = _options(opts, state)
    files = state.get("files") or {}
    items = [i for i in doc.get("items") or [] if isinstance(i, dict)]
    families = {recipes.family_for(i["mode"]) for i in items if i.get("mode") in MODES}
    cat_items = loras.catalog() if families and o["loras"] else []
    disk = loras._disk(loras.LORA_DIR) if cat_items else set()
    picks, notes = {}, []
    for fam in families:
        picks[fam], w = _lora_picks(o["loras"], fam, cat_items=cat_items, disk=disk)
        notes += [f"{x} (for {FAMILY_NAMES[fam]} prompts)" for x in w]
    all_recipes = recipes.catalog()
    ck_entry = next((c for c in loras._raw_checkpoints() if c["id"] == o["checkpoint"]), {})
    pod_sp = int(util.image_yaml("system_prompts.yaml").get("version") or 1) if any(
        i.get("prompt_mode") == "auto" for i in items
    ) else None
    out = []
    for it in items:
        c = _check_item(it, doc, files, o, picks, all_recipes=all_recipes, ck_entry=ck_entry, pod_sp=pod_sp)
        out.append({"id": it.get("id"), **{k: v for k, v in c.items() if k != "form"}, "_form": c["form"]})
    return {"options": o, "items": out, "notes": notes}


def detail(bid: str) -> dict[str, Any]:
    loaded = load(bid)
    doc, state = loaded
    c = check(bid, loaded=loaded)
    files = state.get("files") or {}
    rows = []
    for it, chk in zip([i for i in doc.get("items") or [] if isinstance(i, dict)], c["items"]):
        first = (it.get("start_image") or it.get("end_image")) if it.get("mode") == "i2v" else \
            next((r.get("asset") for r in it.get("refs") or [] if r.get("kind") != "audio"), None) if it.get("mode") == "r2v" else None
        rows.append({**{k: v for k, v in chk.items() if k != "_form"},
                     "thumb": files.get(first) if first else None,
                     "assets": [files.get(a) for a in ([it.get("start_image"), it.get("end_image")] if it.get("mode") == "i2v"
                                                       else [r.get("asset") for r in it.get("refs") or []])
                                if a and files.get(a)]})
    return {"batch": doc, "state": {k: v for k, v in state.items() if k != "files"}, "summary": summary(bid, loaded=loaded),
            "items": rows, "notes": c["notes"], "defaults": c["options"]}


def queue(bid: str, runner: Any, opts: dict[str, Any] | None = None) -> dict[str, Any]:
    """Submit the selected items, in batch order (or grouped by family when asked)."""
    from .jobs import JobError

    loaded = load(bid)
    doc, state = loaded
    c = check(bid, opts, loaded=loaded)
    o = c["options"]
    items = {i.get("id"): i for i in doc.get("items") or [] if isinstance(i, dict)}
    order = [i.get("id") for i in doc.get("items") or [] if isinstance(i, dict)]
    if isinstance((opts or {}).get("items"), list):
        chosen = [i for i in order if i in set(opts["items"])]
    else:
        chosen = [i for i, chk in zip(order, c["items"]) if items[i].get("enabled", True) and chk["can_queue"]]
    if o["group"]:  # fewer model switches: families in the order they first appear, items in order within
        fam = lambda i: recipes.family_for(items[i]["mode"]) if items[i].get("mode") in MODES else ""  # noqa: E731
        seen = list(dict.fromkeys(fam(i) for i in chosen))
        chosen.sort(key=lambda i: seen.index(fam(i)))
    by_id = {chk["id"]: chk for chk in c["items"]}
    jobs, skipped = {}, {}
    for iid in order:
        if iid not in chosen:
            skipped[iid] = "disabled" if not items[iid].get("enabled", True) else (
                "; ".join(by_id[iid]["reasons"]) or "not selected")
    for iid in chosen:
        chk = by_id[iid]
        if not chk["can_queue"]:
            skipped[iid] = "; ".join(chk["reasons"])
            continue
        try:
            jobs[iid] = [j["id"] for j in runner.submit(dict(chk["_form"]))]
        except (JobError, recipes.RecipeError, graph.GraphError, ValueError) as exc:
            skipped[iid] = str(exc)
    run = {"at": _iso(), "options": {k: o[k] for k in ("checkpoint", "megapixels", "loras", "aspect", "recipe", "group")},
           "jobs": jobs, "skipped": skipped}
    with _lock:
        state = util.read_json(_dir(bid) / "state.json", {}) or {}
        state.setdefault("runs", []).append(run)
        state["last_options"] = run["options"]
        state["updated"] = False
        _save_state(bid, state)
    return {"jobs": sum(len(v) for v in jobs.values()), "items": jobs, "skipped": skipped, "notes": c["notes"]}

