"""Model provisioning: download what the manifest says is missing, with progress.

Run as its own process (`python -m studio.provision [--group core]`) so a slow
download can never stall the UI or ComfyUI. Progress is written to
/workspace/mmh3/state/provision.json, which the UI polls. A lock file makes
concurrent runs a no-op, so it is always safe to start another.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import paths, util

log = util.setup_logging("provision")
STATUS_FILE = paths.STATE / "provision.json"
LOCK_FILE = paths.STATE / "provision.lock"
DOWNLOAD_DIR = paths.MODELS / ".downloads"
MB = 1024 * 1024


def manifest() -> dict[str, Any]:
    return util.image_yaml("models.yaml")


def model_path(entry: dict[str, Any]) -> Path:
    return paths.MODELS / entry["file"]


def is_present(entry: dict[str, Any]) -> bool:
    p = model_path(entry)
    try:
        return p.is_file() and p.stat().st_size >= float(entry.get("min_mb", 1)) * MB
    except OSError:
        return False


def status() -> dict[str, Any]:
    """Current state of every manifest model, merged with live download progress."""
    live = util.read_json(STATUS_FILE, {}) or {}
    live_models = live.get("models") or {}
    out: dict[str, Any] = {}
    for mid, entry in (manifest().get("models") or {}).items():
        row = {
            "id": mid,
            "file": entry["file"],
            "group": entry.get("group", "core"),
            "used_by": entry.get("used_by") or [],
            "present": is_present(entry),
        }
        lm = live_models.get(mid) or {}
        if not row["present"] and lm.get("state") in ("downloading", "failed", "queued"):
            row.update({k: lm.get(k) for k in ("state", "done", "total", "error")})
        else:
            row["state"] = "ready" if row["present"] else "missing"
        out[mid] = row
    return {"models": out, "running": bool(live.get("running")) and _lock_held(),
            "updated_at": live.get("updated_at")}


def family_ready(family: str, checkpoint: str = "stock", turbo: str | None = None) -> tuple[bool, list[str]]:
    """Whether every file a family needs is on disk; returns what is missing.

    Of the turbo LoRAs only `turbo` (the recipe's) counts, so one that is still
    downloading never holds up recipes that don't use it."""
    from . import loras  # local import: loras pulls in the CivitAI client

    models = manifest().get("models") or {}
    # A checkpoint's diffusion model only counts when it's the chosen one (checked below), so a job
    # on PRISM never waits for the stock model to finish downloading.
    ck_models = {mid for ck in (manifest().get("checkpoints") or {}).values() for mid in (ck.get("files") or {}).values()}
    missing = [mid for mid, e in models.items()
               if family in (e.get("used_by") or []) and not is_present(e) and mid not in ck_models
               and (e.get("role") != "turbo" or mid == turbo)]
    rel = loras.checkpoint_file(checkpoint, family)
    if rel is None:
        missing.append(f"checkpoint '{checkpoint}' has no {family} model")
    else:
        mid = next((m for m, e in models.items() if e["file"] == rel), None)
        if mid is not None:
            if not is_present(models[mid]):
                missing.append(mid)
        else:
            p = paths.MODELS / rel
            try:
                ok = p.is_file() and p.stat().st_size > 0
            except OSError:
                ok = False
            if not ok:
                missing.append(rel.split("/")[-1])
    return (not missing, list(dict.fromkeys(missing)))


def _lock_held() -> bool:
    try:
        fd = os.open(LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return True
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)
    return False


class _Progress:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.models: dict[str, dict[str, Any]] = {}
        self.running = True

    def set(self, mid: str, **values: Any) -> None:
        with self.lock:
            self.models.setdefault(mid, {}).update(values)
            self.flush()

    def flush(self) -> None:
        util.write_json(STATUS_FILE, {"running": self.running, "models": self.models,
                                      "updated_at": time.time()})


def _incomplete_bytes(cache_root: Path) -> int:
    total = 0
    for p in cache_root.rglob("*.incomplete"):
        try:
            total += p.stat().st_size
        except OSError:
            pass
    return total


def _download(mid: str, entry: dict[str, Any], prog: _Progress, retries: int) -> None:
    from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

    token = os.environ.get("HF_TOKEN") or None
    dest = model_path(entry)
    if _arrived(dest, entry):
        prog.set(mid, state="ready", error=None)
        log.info("%s arrived on the volume by itself; not downloading it", mid)
        return
    work = DOWNLOAD_DIR / mid
    total = None
    try:
        total = get_hf_file_metadata(hf_hub_url(entry["hf"], entry["path"], revision=entry.get("revision")),
                                     token=token).size
    except Exception as exc:  # metadata is only for the progress bar
        log.warning("metadata for %s failed: %s", mid, exc)
    prog.set(mid, state="downloading", done=0, total=total, error=None)

    stop = threading.Event()

    def watch() -> None:
        last_done = 0
        while not stop.wait(2.0):
            cur = _incomplete_bytes(work)
            if cur != last_done:
                last_done = cur
                prog.set(mid, done=cur)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        last_exc: Exception | None = None
        min_bytes = int(float(entry.get("min_mb", 1)) * MB)
        for attempt in range(1, retries + 1):
            try:
                got = Path(hf_hub_download(repo_id=entry["hf"], filename=entry["path"], revision=entry.get("revision"),
                                           local_dir=work, token=token))
                size = got.stat().st_size
                if size < min_bytes or (total and size != total):
                    raise RuntimeError(
                        f"downloaded size mismatch for {mid}: got {size} bytes, expected {total or f'>={min_bytes}'}"
                    )
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(got, dest)
                shutil.rmtree(work, ignore_errors=True)
                prog.set(mid, state="ready", done=size, error=None)
                log.info("downloaded %s -> %s", mid, dest)
                return
            except Exception as exc:
                last_exc = exc
                log.warning("download %s attempt %d/%d failed: %s", mid, attempt, retries, exc)
                time.sleep(min(60, 5 * attempt))
        prog.set(mid, state="failed", error=str(last_exc)[:300])
    finally:
        stop.set()


def _arrived(dest: Path, entry: dict[str, Any], watch: float = 12.0) -> bool:
    """True when the file is (or turns out to be) on disk without us: present already,
    or growing because something else is writing it (a volume copy), in which case
    wait until it stops growing. Never downloads a second copy next to it."""
    if is_present(entry):
        return True
    try:
        size = dest.stat().st_size
    except OSError:
        return False
    deadline = time.time() + 6 * 3600
    while time.time() < deadline:
        time.sleep(watch)
        try:
            now = dest.stat().st_size
        except OSError:
            return False
        if now == size:
            break
        size = now
    return is_present(entry)


def run(groups: list[str]) -> int:
    paths.ensure_dirs()
    fd = os.open(LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        log.info("another provisioner is already running")
        return 0
    try:
        from . import bootgate

        if not bootgate.is_open():
            log.info("waiting: the volume may still be being copied in (%s)", bootgate.status().get("reason"))
            util.write_json(STATUS_FILE, {"running": True, "models": {}, "waiting": True, "updated_at": time.time()})
            bootgate.wait_open()
            log.info("volume check done (%s); checking models", bootgate.status().get("reason"))
        cfg = util.settings().get("provisioning") or {}
        prog = _Progress()
        todo = [(mid, e) for mid, e in (manifest().get("models") or {}).items()
                if e.get("group", "core") in groups and not is_present(e)]
        for mid, _ in todo:
            prog.set(mid, state="queued", done=0, total=None, error=None)
        if not todo:
            log.info("all %s models present", "+".join(groups))
        # Priority first (PRISM), then small files so previews/VAEs are usable while the big ones stream.
        todo.sort(key=lambda t: (-float(t[1].get("priority", 0)), float(t[1].get("min_mb", 0))))
        with ThreadPoolExecutor(max_workers=int(cfg.get("workers", 3))) as pool:
            futures = [(mid, pool.submit(_download, mid, entry, prog, int(cfg.get("retries", 4)))) for mid, entry in todo]
            for mid, fut in futures:
                try:
                    fut.result()
                except Exception as exc:
                    log.exception("unexpected error provisioning %s: %s", mid, exc)
                    prog.set(mid, state="failed", error=str(exc)[:300])
        prog.running = False
        prog.flush()
        failed = [m for m, v in prog.models.items() if v.get("state") == "failed"]
        return 1 if failed else 0
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", action="append", default=None,
                        help="manifest group(s) to fetch; default core")
    args = parser.parse_args()
    groups = args.group or ["core"]
    raise SystemExit(run(groups))


if __name__ == "__main__":
    main()
