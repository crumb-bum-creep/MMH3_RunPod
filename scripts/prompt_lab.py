"""MMH3 Prompt Lab: workshop MiniMax H3 prompts on your own computer, no GPU.

    python prompt_lab.py            (Python 3.9+, nothing to install)

Opens a small page in your browser. Pick Text / Image / Reference, add your
frames or references, set the length, write an idea, and Draft. Edit the
result, Tweak it with a short request, and Save the ones you like. Saved
prompts live in prompt_lab_data/saved.json next to this file; copy one into
Studio's Create on the pod when you're ready to render.

It asks OpenRouter exactly the way Studio does: the same system prompts, the
same frame/duration block, the same reference tags. Your OpenRouter key comes
from OPENROUTER_API_KEY or is pasted into the page once (stored next to this
file, never sent anywhere but OpenRouter).

Options: --port 7878   --no-browser
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DATA = Path(__file__).resolve().parent / "prompt_lab_data"
SETTINGS = DATA / "settings.json"
SAVED = DATA / "saved.json"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemini-3-flash-preview"
FPS = 24
ASPECTS = {"9:16": (9, 16), "16:9": (16, 9), "1:1": (1, 1), "2:3": (2, 3), "3:2": (3, 2),
           "3:4": (3, 4), "4:3": (4, 3), "21:9": (21, 9)}
MAX_REFS = {"image": 9, "video": 3, "audio": 3}
_lock = threading.Lock()


# ----------------------------------------------------------------------------- storage

def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path: Path, data) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def settings() -> dict:
    s = _read(SETTINGS, {}) or {}
    s.setdefault("model", DEFAULT_MODEL)
    s.setdefault("reasoning_effort", "medium")
    return s


def api_key() -> str:
    return (os.environ.get("OPENROUTER_API_KEY") or settings().get("key") or "").strip()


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
    start, end = bool(job.get("start")), bool(job.get("end"))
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


def _image(data_url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": data_url}}  # already a ≤1536px JPEG (resized in the page)


def _keyframes(job: dict) -> list[dict]:
    task, secs, parts = keyframe_task(job), f"{clip_seconds(job):.2f}", []
    frames = {"i2v": [("<Picture 1>, the first frame (0.00 s):", "start")],
              "fl2v": [("Picture 1, the first frame (0.00 s):", "start"), (f"Picture 2, the last frame ({secs} s):", "end")],
              "l2v": [(f"<Picture 1>, the last frame ({secs} s):", "end")]}.get(task, [])
    for label, key in frames:
        parts += [{"type": "text", "text": label}, _image(job[key]["data"])]
    return parts


def _r2v_content(job: dict) -> list[dict]:
    """The layout MiniMaxRefPack's prompt writer sends OpenRouter: a manifest, then each
    reference labelled with its tag. Videos go whole (soundtrack inside), audio inline."""
    refs = job.get("refs") or []
    for kind, most in MAX_REFS.items():
        if sum(r.get("kind") == kind for r in refs) > most:
            raise ValueError(f"at most {most} {kind} references")
    tags = reference_tags(refs)
    order = [i for k in ("image", "video", "audio") for i, r in enumerate(refs) if r.get("kind") == k]
    manifest, parts = [], []
    for i in order:
        r, tag, name = refs[i], tags[i], refs[i].get("name") or "file"
        manifest.append(f"{tag}: {name}")
        if r["kind"] == "image":
            parts += [{"type": "text", "text": f"image_reference {tag} ({name}) - the next image:"}, _image(r["data"])]
        elif r["kind"] == "video":
            video_tag, _, audio_tag = tag.partition("> ")  # "<Video 1> <Audio 1>" or just "<Video 1>"
            video_tag = video_tag if not audio_tag else video_tag + ">"
            parts += [{"type": "text", "text": f"video_reference {video_tag} ({name}) - the next video, whole:"},
                      {"type": "video_url", "video_url": {"url": r["data"]}}]
            if audio_tag:
                manifest.append(f"  ({audio_tag}: the soundtrack inside {video_tag})")
        else:
            fmt = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/mpeg": "mp3", "audio/mp3": "mp3"}.get(
                r["data"].split(";")[0][5:])
            parts.append({"type": "text", "text": f"audio_reference {tag} ({name}) - the next audio clip:"})
            parts.append({"type": "input_audio", "input_audio": {"data": r["data"].split(",", 1)[1], "format": fmt}}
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
    mode = job.get("mode")
    if mode == "i2v":
        return PROMPTS.get(f"{keyframe_task(job)}_auto") or PROMPTS["i2v_auto"]
    return PROMPTS[f"{mode}_auto"]


def _check(job: dict) -> None:
    mode = job.get("mode")
    if mode not in ("t2v", "i2v", "r2v"):
        raise ValueError("pick Text, Image or Reference")
    if mode == "i2v" and not (job.get("start") or job.get("end")):
        raise ValueError("add a start frame, an end frame, or both")


def draft(job: dict) -> str:
    _check(job)
    if not str(job.get("idea") or "").strip():
        raise ValueError("write an idea first")
    if job["mode"] == "r2v":
        content = _r2v_content(job)
    else:
        content = [{"type": "text", "text": f"USER DIRECTION:\n{job['idea']}\n\n{format_block(job)}"}] + _keyframes(job)
    return align_keyframes(job, _openrouter([{"role": "system", "content": _rules(job)},
                                             {"role": "user", "content": content}]))


def tweak(job: dict) -> str:
    _check(job)
    prompt, request = str(job.get("prompt") or "").strip(), str(job.get("request") or "").strip()
    if not prompt:
        raise ValueError("there's no prompt to tweak yet")
    if not request:
        raise ValueError("say what to change")
    system = PROMPTS["refine"] + "\n\n# PROMPT RULES\n\n" + _rules(job)
    content = [{"type": "text", "text": f"CHANGE REQUEST:\n{request}\n\n{format_block(job)}\n\nCURRENT PROMPT:\n{prompt}"}]
    if job["mode"] == "i2v":
        content += _keyframes(job)
    elif job["mode"] == "r2v":
        refs = job.get("refs") or []
        for tag, r in zip(reference_tags(refs), refs):
            if r.get("kind") == "image":
                content += [{"type": "text", "text": f"image_reference {tag} - the next image:"}, _image(r["data"])]
            else:
                content.append({"type": "text", "text": f"{tag}: a {r.get('kind')} reference (not attached here)"})
    return align_keyframes(job, _openrouter([{"role": "system", "content": system}, {"role": "user", "content": content}]))


def _openrouter(messages: list[dict]) -> str:
    key = api_key()
    if not key:
        raise ValueError("add your OpenRouter key (top right)")
    s = settings()
    payload = {"model": s["model"], "messages": messages, "max_tokens": 8192}
    if s.get("reasoning_effort") in ("none", "low", "medium", "high"):
        payload["reasoning"] = {"effort": s["reasoning_effort"]}
    req = urllib.request.Request(OPENROUTER_URL, data=json.dumps(payload).encode(), method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "X-Title": "MMH3 Prompt Lab"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            body = json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            msg = (json.loads(e.read() or b"{}").get("error") or {}).get("message")
        except ValueError:
            msg = None
        raise ValueError("OpenRouter rejected the key" if e.code == 401 else f"OpenRouter {e.code}: {msg or e.reason}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise ValueError(f"can't reach OpenRouter ({getattr(e, 'reason', e)})") from None
    if isinstance(body, dict) and body.get("error"):
        err = body["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise ValueError(f"OpenRouter error: {msg or str(err)[:200]}")
    try:
        text = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ValueError(f"OpenRouter returned no text: {str(body)[:200]}") from None
    if isinstance(text, list):
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    text = str(text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rstrip().removesuffix("```").strip()
    if not text:
        raise ValueError("OpenRouter returned an empty prompt; try again")
    return text


# ----------------------------------------------------------------------------- saved prompts

def saved() -> list[dict]:
    return _read(SAVED, []) or []


def save(item: dict) -> dict:
    keep = {k: item.get(k) for k in ("title", "mode", "idea", "prompt", "aspect", "megapixels", "duration")}
    keep["references"] = item.get("references") or []  # file names + tags, so you know what to upload on the pod
    keep["title"] = str(keep.get("title") or "").strip() or (str(keep.get("idea") or keep.get("prompt") or "Untitled")[:60])
    with _lock:
        items = saved()
        old = next((s for s in items if s.get("id") == item.get("id")), None)
        if old:
            old.update(keep, updated=time.time())
            out = old
        else:
            out = {"id": uuid.uuid4().hex[:10], "created": time.time(), "updated": time.time(), **keep}
            items.insert(0, out)
        _write(SAVED, items)
    return out


def delete(item_id: str) -> None:
    with _lock:
        _write(SAVED, [s for s in saved() if s.get("id") != item_id])


# ----------------------------------------------------------------------------- web

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code: int, body, ctype="application/json") -> None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        if self.path == "/":
            return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        if self.path == "/api/state":
            s = settings()
            return self._send(200, {"key": bool(api_key()), "key_from_env": bool(os.environ.get("OPENROUTER_API_KEY")),
                                    "model": s["model"], "effort": s["reasoning_effort"], "saved": saved(),
                                    "aspects": list(ASPECTS), "data": str(DATA)})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            body = self._body()
            if self.path == "/api/draft":
                return self._send(200, {"prompt": draft(body)})
            if self.path == "/api/tweak":
                return self._send(200, {"prompt": tweak(body)})
            if self.path == "/api/saved":
                return self._send(200, save(body))
            if self.path == "/api/settings":
                with _lock:
                    s = settings()
                    for k in ("key", "model", "reasoning_effort"):
                        if k in body and isinstance(body[k], str):
                            s[k] = body[k].strip() or (DEFAULT_MODEL if k == "model" else s.get(k))
                    _write(SETTINGS, s)
                return self._send(200, {"ok": True})
            if self.path == "/api/tags":
                return self._send(200, {"tags": reference_tags(body.get("refs") or [])})
            self._send(404, {"error": "not found"})
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_DELETE(self):
        if self.path.startswith("/api/saved/"):
            delete(self.path.rsplit("/", 1)[1])
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})


def main() -> None:
    ap = argparse.ArgumentParser(description="MMH3 Prompt Lab")
    ap.add_argument("--port", type=int, default=7878)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"MMH3 Prompt Lab on {url}  (saved prompts: {SAVED})  Ctrl+C to stop")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MMH3 Prompt Lab</title>
<style>
:root{--bg:#0f1319;--card:#171d26;--line:#263040;--ink:#e8edf4;--ink2:#9aa7b8;--ink3:#6b7889;--acc:#f0a93b;--bad:#ef6b6b;--ok:#5bc38a;--r:14px}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;z-index:5;background:rgba(15,19,25,.92);backdrop-filter:blur(8px);border-bottom:1px solid var(--line);display:flex;align-items:center;gap:10px;padding:12px 16px}
header h1{font-size:17px;margin:0;letter-spacing:.2px}header h1 span{color:var(--ink3);font-weight:500}
.spacer{flex:1}
main{max-width:1180px;margin:0 auto;padding:16px;display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:16px;margin-bottom:16px}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:var(--ink2);margin:0 0 10px}
label.l{display:block;font-size:13px;color:var(--ink2);margin:12px 0 6px}
textarea,input[type=text],input[type=password],select{width:100%;background:#0f141b;color:var(--ink);border:1px solid var(--line);border-radius:10px;padding:10px 12px;font:inherit}
textarea{resize:vertical;min-height:90px}textarea#prompt{min-height:320px;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
textarea:focus,input:focus,select:focus{outline:2px solid rgba(240,169,59,.5);border-color:transparent}
.seg{display:flex;background:#0f141b;border:1px solid var(--line);border-radius:12px;padding:3px;gap:3px}
.seg button{flex:1;background:none;border:0;color:var(--ink2);padding:9px;border-radius:9px;font:inherit;font-weight:600;cursor:pointer}
.seg button.on{background:var(--line);color:var(--ink)}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.row>*{flex:1;min-width:120px}
.btn{background:#222b38;color:var(--ink);border:1px solid var(--line);border-radius:10px;padding:10px 14px;font:inherit;font-weight:600;cursor:pointer;white-space:nowrap}
.btn:hover{border-color:#3a475a}.btn.primary{background:var(--acc);border-color:var(--acc);color:#1b1305}.btn.small{padding:6px 10px;font-size:13px}
.btn.ghost{background:none}.btn.danger{color:var(--bad)}.btn:disabled{opacity:.5;cursor:default}
.frames{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.drop{position:relative;border:1.5px dashed #344156;border-radius:12px;min-height:130px;display:grid;place-items:center;text-align:center;color:var(--ink3);font-size:13px;cursor:pointer;overflow:hidden;background:#0f141b}
.drop img{width:100%;height:100%;object-fit:contain;max-height:220px;display:block}
.drop .x,.ref .x{position:absolute;top:6px;right:6px;background:rgba(0,0,0,.6);color:#fff;border:0;border-radius:99px;width:26px;height:26px;cursor:pointer}
.refs{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:10px;margin-top:10px}
.ref{position:relative;background:#0f141b;border:1px solid var(--line);border-radius:12px;overflow:hidden;font-size:12px}
.ref .media{position:relative;height:96px;display:grid;place-items:center;background:#0a0e14;color:var(--ink3);cursor:pointer}
.ref .rep{position:absolute;left:6px;bottom:6px;font-size:11px;font-weight:600;background:rgba(0,0,0,.65);color:#fff;padding:2px 8px;border-radius:99px}
.ref .media img,.ref .media video{width:100%;height:96px;object-fit:cover}
.ref .meta{padding:6px 8px}.ref .tag{color:var(--acc);font-weight:700}.ref .name{color:var(--ink3);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ref label{display:flex;gap:6px;align-items:center;margin-top:4px;color:var(--ink2)}
.dur{display:flex;align-items:center;gap:12px}.dur input{flex:1;accent-color:var(--acc)}.dur b{min-width:88px;text-align:right}
.note{font-size:12.5px;color:var(--ink3);margin:8px 0 0}.warn{color:#f3c27a}
.saved{display:flex;flex-direction:column;gap:10px}
.item{border:1px solid var(--line);border-radius:12px;padding:10px 12px;background:#0f141b}
.item h3{font-size:14px;margin:0 0 2px}.item .sub{font-size:12px;color:var(--ink3)}
.item .acts{display:flex;gap:6px;margin-top:8px;flex-wrap:wrap}
.item.cur{border-color:var(--acc)}
.mode{display:inline-block;font-size:11px;font-weight:700;padding:1px 7px;border-radius:99px;background:#233046;color:#9cc3ff;margin-right:6px}
#toast{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);background:#222b38;border:1px solid var(--line);padding:10px 16px;border-radius:12px;opacity:0;transition:.2s;pointer-events:none;max-width:90vw;z-index:20}
#toast.on{opacity:1}#toast.bad{border-color:var(--bad);color:#ffd2d2}
.busy{position:relative;color:transparent!important}.busy::after{content:"";position:absolute;inset:0;margin:auto;width:16px;height:16px;border:2px solid #1b1305;border-right-color:transparent;border-radius:50%;animation:s .7s linear infinite}
@keyframes s{to{transform:rotate(360deg)}}
dialog{background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:var(--r);width:min(460px,92vw);padding:18px}
dialog::backdrop{background:rgba(0,0,0,.6)}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block;background:var(--bad)}.dot.ok{background:var(--ok)}
.hidden{display:none!important}
</style></head>
<body>
<header><h1>MMH3 <span>Prompt Lab</span></h1><span class="spacer"></span>
  <button class="btn small ghost" id="keyBtn"><span class="dot" id="keyDot"></span> OpenRouter</button></header>
<main>
<section>
  <div class="card">
    <div class="seg" id="modes"><button data-m="t2v">Text</button><button data-m="i2v">Image</button><button data-m="r2v">Reference</button></div>

    <div id="framesBox" class="hidden">
      <label class="l">Frames <span class="note" style="margin:0">— start, end, or both</span></label>
      <div class="frames">
        <div class="drop" data-frame="start">Start frame<br>tap or drop an image</div>
        <div class="drop" data-frame="end">End frame<br>tap or drop an image</div>
      </div>
    </div>

    <div id="refsBox" class="hidden">
      <label class="l">References <span class="note" style="margin:0">— up to 9 images, 3 videos, 3 audio</span></label>
      <div class="drop" id="refDrop" style="min-height:70px">Tap or drop images, videos or audio</div>
      <div class="refs" id="refs"></div>
      <p class="note">Write the tags into your idea (e.g. “&lt;Picture 1&gt; walks into &lt;Picture 2&gt;”). Videos are sent whole, so keep them short.</p>
    </div>

    <label class="l" for="idea">Idea</label>
    <textarea id="idea" placeholder="What happens, who's in it, how it sounds…"></textarea>

    <div class="row" style="margin-top:4px">
      <div><label class="l">Aspect</label><select id="aspect"></select></div>
      <div><label class="l">Size</label><select id="mp">
        <option value="0.5">0.5 MP</option><option value="0.7">0.7 MP</option><option value="0.9">0.9 MP</option><option value="1.2">1.2 MP</option></select></div>
    </div>
    <label class="l">Length</label>
    <div class="dur"><input type="range" id="dur" min="1" max="15" step="0.5"><b id="durLabel"></b></div>
    <p class="note" id="fmt"></p>

    <div class="row" style="margin-top:14px"><button class="btn primary" id="draftBtn">Draft prompt</button></div>
  </div>

  <div class="card">
    <div class="row" style="margin-bottom:8px"><h2 style="margin:0">Prompt</h2><span class="spacer"></span>
      <div style="flex:0;display:flex;gap:6px"><button class="btn small" id="undoBtn" disabled>Undo</button><button class="btn small" id="copyBtn">Copy</button></div></div>
    <textarea id="prompt" placeholder="Draft one from your idea, or paste / write a prompt here."></textarea>
    <div class="row" style="margin-top:10px">
      <input type="text" id="tweakReq" placeholder="Tweak: “make it night”, “add a second shot”, “slower camera”…" style="flex:3">
      <button class="btn" id="tweakBtn" style="flex:0">Tweak</button>
    </div>
    <div class="row" style="margin-top:12px">
      <input type="text" id="title" placeholder="Name (optional)" style="flex:3">
      <button class="btn primary" id="saveBtn" style="flex:0">Save</button>
      <button class="btn hidden" id="saveNewBtn" style="flex:0">Save as new</button>
    </div>
    <p class="note" id="loadedNote"></p>
  </div>
</section>

<aside>
  <div class="card"><div class="row" style="margin-bottom:8px"><h2 style="margin:0">Saved</h2><span class="spacer"></span>
    <button class="btn small ghost" id="newBtn" style="flex:0">New</button></div>
    <div class="saved" id="saved"></div>
    <p class="note" id="dataNote"></p>
  </div>
</aside>
</main>

<dialog id="keyDlg"><form method="dialog">
  <h2>OpenRouter</h2>
  <label class="l">API key</label><input type="password" id="keyIn" placeholder="sk-or-…" autocomplete="off">
  <p class="note" id="keyNote"></p>
  <label class="l">Model</label><input type="text" id="modelIn">
  <label class="l">Reasoning</label><select id="effortIn"><option>none</option><option>low</option><option>medium</option><option>high</option></select>
  <div class="row" style="margin-top:16px"><button class="btn ghost" value="cancel">Cancel</button><button class="btn primary" id="keySave" value="ok">Save</button></div>
</form></dialog>
<input type="file" id="picker" hidden>
<div id="toast"></div>

<script>
const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const ASPECT_RATIO = { "9:16": [9, 16], "16:9": [16, 9], "1:1": [1, 1], "2:3": [2, 3], "3:2": [3, 2], "3:4": [3, 4], "4:3": [4, 3], "21:9": [21, 9] };
const MAX = { image: 9, video: 3, audio: 3 };
let savedForm = {};
try { savedForm = JSON.parse(localStorage.getItem("lab.form") || "{}") || {}; } catch {}
const F = Object.assign({ mode: "t2v", idea: "", aspect: "9:16", megapixels: 0.7, duration: 5, prompt: "", title: "", id: null, references: [] }, savedForm);
const media = { start: null, end: null, refs: [] };  // files live only in this tab
let undo = [], S = {};

function toast(msg, bad) { const t = $("#toast"); t.textContent = msg; t.className = "on" + (bad ? " bad" : ""); clearTimeout(t._h); t._h = setTimeout(() => t.className = "", bad ? 5000 : 2200); }
async function api(path, body, method) {
  const r = await fetch(path, { method: method || (body ? "POST" : "GET"), headers: { "Content-Type": "application/json" }, body: body ? JSON.stringify(body) : undefined });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
  return j;
}
function persist() { const { ...keep } = F; localStorage.setItem("lab.form", JSON.stringify(keep)); }

// H3 snaps clips to 17n+5 frames at 24 fps; same math as the pod.
const frames = (s) => { let n = Math.max(5, Math.round(s * 24)); return n + ((5 - n % 17) % 17 + 17) % 17; };
function res(aspect, mp) { const [w, h] = ASPECT_RATIO[aspect] || [9, 16]; const sc = Math.sqrt(mp * 1048576 / (w * h)); return [Math.round(w * sc / 32) * 32, Math.round(h * sc / 32) * 32]; }

function tags() {
  const t = media.refs.map(() => ""); let p = 0, v = 0, a = 0;
  media.refs.forEach((r, i) => { if (r.kind === "image") t[i] = `<Picture ${++p}>`; });
  media.refs.forEach((r, i) => { if (r.kind === "video") { t[i] = `<Video ${++v}>`; if (r.use_soundtrack) t[i] += ` <Audio ${++a}>`; } });
  media.refs.forEach((r, i) => { if (r.kind === "audio") t[i] = `<Audio ${++a}>`; });
  return t;
}

function render() {
  $$("#modes button").forEach((b) => b.classList.toggle("on", b.dataset.m === F.mode));
  $("#framesBox").classList.toggle("hidden", F.mode !== "i2v");
  $("#refsBox").classList.toggle("hidden", F.mode !== "r2v");
  $("#idea").value = F.idea; $("#aspect").value = F.aspect; $("#mp").value = String(F.megapixels);
  $("#dur").value = F.duration; $("#prompt").value = F.prompt; $("#title").value = F.title || "";
  renderDur(); renderFrames(); renderRefs(); renderSaved();
  $("#undoBtn").disabled = !undo.length;
  $("#saveBtn").textContent = F.id ? "Update" : "Save";
  $("#saveNewBtn").classList.toggle("hidden", !F.id);
  const need = (F.references || []).filter((r) => !media.refs.some((m) => m.name === r.name) && ![media.start, media.end].some((m) => m && m.name === r.name));
  $("#loadedNote").innerHTML = need.length ? `<span class="warn">This prompt used: ${need.map((r) => `${esc(r.tag || r.role || "")} ${esc(r.name)}`).join(", ")}. Add the files again to draft or tweak with them.</span>` : "";
}
function renderDur() {
  const fc = frames(F.duration), [w, h] = res(F.aspect, +F.megapixels);
  $("#durLabel").textContent = `${(fc / 24).toFixed(2)} s`;
  $("#fmt").textContent = `${fc} frames · ${w} × ${h}`;
}
function renderFrames() {
  $$("[data-frame]").forEach((d) => {
    const m = media[d.dataset.frame];
    d.innerHTML = m ? `<img src="${m.data}" alt=""><button class="x" title="Remove">✕</button>` : `${d.dataset.frame === "start" ? "Start" : "End"} frame<br>tap or drop an image`;
    const x = $(".x", d); if (x) x.onclick = (e) => { e.stopPropagation(); media[d.dataset.frame] = null; render(); };
  });
}
function renderRefs() {
  const t = tags();
  $("#refs").innerHTML = media.refs.map((r, i) => `<div class="ref" data-ref="${i}">
      <div class="media" data-rep="${i}" title="Tap or drop a file to replace ${esc(t[i])}">${r.kind === "image" ? `<img src="${r.data}" alt="">` : r.kind === "video" ? `<video src="${r.data}" muted playsinline></video>` : "♪ audio"}<span class="rep">↻ Replace</span></div>
      <button class="x" data-rm="${i}" title="Remove">✕</button>
      <div class="meta"><div class="tag">${esc(t[i])}</div><div class="name" title="${esc(r.name)}">${esc(r.name)}</div>
      ${r.kind === "video" ? `<label><input type="checkbox" data-snd="${i}" ${r.use_soundtrack ? "checked" : ""}> use its sound</label>` : ""}</div></div>`).join("");
  $$("[data-rm]").forEach((b) => b.onclick = () => { media.refs.splice(+b.dataset.rm, 1); render(); });
  $$("[data-snd]").forEach((c) => c.onchange = () => { media.refs[+c.dataset.snd].use_soundtrack = c.checked; render(); });
  $$("[data-rep]").forEach((m) => m.onclick = async () => {
    const i = +m.dataset.rep; replaceRef(i, (await pick(`${media.refs[i].kind}/*`, false))[0]);
  });
  $$("[data-ref]").forEach((el) => dropTarget(el, (fs) => replaceRef(+el.dataset.ref, fs[0])));
}
function renderSaved() {
  const items = S.saved || [];
  $("#saved").innerHTML = items.length ? items.map((s) => `<div class="item ${s.id === F.id ? "cur" : ""}">
      <h3>${esc(s.title)}</h3>
      <div class="sub"><span class="mode">${{ t2v: "Text", i2v: "Image", r2v: "Reference" }[s.mode] || s.mode}</span>${(frames(s.duration || 5) / 24).toFixed(2)} s · ${esc(s.aspect || "")} · ${new Date((s.updated || s.created) * 1000).toLocaleDateString()}</div>
      <div class="acts"><button class="btn small" data-load="${s.id}">Open</button><button class="btn small" data-copy="${s.id}">Copy</button><button class="btn small ghost danger" data-del="${s.id}">Delete</button></div></div>`).join("")
    : `<p class="note">Nothing saved yet. Draft a prompt you like and press Save.</p>`;
  $$("[data-load]").forEach((b) => b.onclick = () => {
    const s = items.find((x) => x.id === b.dataset.load);
    Object.assign(F, { mode: s.mode, idea: s.idea || "", prompt: s.prompt || "", aspect: s.aspect || "9:16", megapixels: s.megapixels || 0.7,
      duration: s.duration || 5, title: s.title, id: s.id, references: s.references || [] });
    undo = []; persist(); render(); window.scrollTo({ top: 0, behavior: "smooth" });
  });
  $$("[data-copy]").forEach((b) => b.onclick = () => copy(items.find((x) => x.id === b.dataset.copy).prompt));
  $$("[data-del]").forEach((b) => b.onclick = async () => {
    if (!confirm("Delete this saved prompt?")) return;
    await api(`/api/saved/${b.dataset.del}`, null, "DELETE"); if (F.id === b.dataset.del) F.id = null;
    await refresh();
  });
  $("#dataNote").textContent = S.data ? `Stored in ${S.data}` : "";
}
async function copy(text) {
  try { await navigator.clipboard.writeText(text || ""); toast("Copied"); return; } catch {}
  const ta = Object.assign(document.createElement("textarea"), { value: text || "" });
  ta.style.cssText = "position:fixed;opacity:0"; document.body.append(ta); ta.select();
  document.execCommand("copy"); ta.remove(); toast("Copied");
}

// ---- files
function readAsDataURL(file) { return new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(file); }); }
async function imageJpeg(file, edge = 1536) {  // what the pod sends: long edge ≤1536, JPEG q90
  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = url; });
    const sc = Math.min(1, edge / Math.max(img.naturalWidth, img.naturalHeight));
    const c = document.createElement("canvas"); c.width = Math.round(img.naturalWidth * sc); c.height = Math.round(img.naturalHeight * sc);
    const g = c.getContext("2d"); g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height); g.drawImage(img, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.9);
  } finally { URL.revokeObjectURL(url); }
}
function kindOf(f) {
  if (f.type.startsWith("image/")) return "image";
  if (f.type.startsWith("video/")) return "video";
  if (f.type.startsWith("audio/")) return "audio";
  const ext = (f.name || "").toLowerCase().split(".").pop();
  if (["png", "jpg", "jpeg", "webp", "bmp"].includes(ext)) return "image";
  if (["mp4", "mov", "mkv", "webm", "m4v", "avi"].includes(ext)) return "video";
  if (["wav", "mp3", "flac", "m4a", "aac", "ogg"].includes(ext)) return "audio";
  return "";
}
async function addRefs(files) {
  for (const f of files) {
    const kind = kindOf(f);
    if (!kind) { toast(`${f.name}: not an image, video or audio file`, true); continue; }
    if (media.refs.filter((r) => r.kind === kind).length >= MAX[kind]) { toast(`At most ${MAX[kind]} ${kind} references`, true); continue; }
    if (kind !== "image" && f.size > 40 * 1024 * 1024) toast(`${f.name} is ${(f.size / 1048576).toFixed(0)} MB; big files are slow to send`, true);
    const data = kind === "image" ? await imageJpeg(f) : await readAsDataURL(f);
    media.refs.push({ kind, name: f.name, data, use_soundtrack: true });
  }
  render();
}
// Swap one reference in its slot. Same kind only, so every tag stays where it was.
async function replaceRef(i, f) {
  const old = media.refs[i];
  if (!f || !old) return;
  if (kindOf(f) !== old.kind) return toast(`${tags()[i].split("> ")[0].replace(/>?$/, ">")} is ${old.kind === "audio" ? "an audio" : `a ${old.kind}`} slot; pick a ${old.kind} file`, true);
  const data = old.kind === "image" ? await imageJpeg(f) : await readAsDataURL(f);
  media.refs[i] = { ...old, name: f.name, data };
  render(); toast(`Replaced ${tags()[i].split("> ")[0].replace(/>?$/, ">")}`);
}
async function setFrame(which, file) {
  if (!file || kindOf(file) !== "image") return toast("Frames must be images", true);
  media[which] = { name: file.name, data: await imageJpeg(file) }; render();
}
function pick(accept, multiple) {
  return new Promise((ok) => {
    const p = $("#picker"); p.accept = accept; p.multiple = multiple; p.value = "";
    let settled = false;
    const done = (fs) => { if (!settled) { settled = true; ok(fs); } };
    p.onchange = () => done([...p.files]);
    p.oncancel = () => done([]);
    p.click();
  });
}
function dropTarget(el, onFiles) {
  el.addEventListener("dragover", (e) => { e.preventDefault(); el.style.borderColor = "var(--acc)"; });
  el.addEventListener("dragleave", () => el.style.borderColor = "");
  el.addEventListener("drop", (e) => { e.preventDefault(); el.style.borderColor = ""; onFiles([...e.dataTransfer.files]); });
}

// ---- requests
function job(extra) {
  const t = tags();
  return { mode: F.mode, idea: F.idea, aspect: F.aspect, megapixels: +F.megapixels, duration: +F.duration,
    start: F.mode === "i2v" ? media.start : null, end: F.mode === "i2v" ? media.end : null,
    refs: F.mode === "r2v" ? media.refs.map((r, i) => ({ ...r, tag: t[i] })) : [], ...extra };
}
function references() {
  if (F.mode === "i2v") return [["start", media.start], ["end", media.end]].filter(([, m]) => m).map(([role, m]) => ({ role: `${role} frame`, name: m.name }));
  if (F.mode === "r2v") { const t = tags(); return media.refs.map((r, i) => ({ tag: t[i], kind: r.kind, name: r.name })); }
  return [];
}
async function busy(btn, fn) { btn.disabled = true; btn.classList.add("busy"); try { await fn(); } catch (e) { toast(e.message, true); } finally { btn.disabled = false; btn.classList.remove("busy"); } }
function setPrompt(text) { if (F.prompt.trim()) undo.push(F.prompt); F.prompt = text; persist(); $("#prompt").value = F.prompt; $("#undoBtn").disabled = !undo.length; }

async function refresh() {
  S = await api("/api/state");
  $("#keyDot").classList.toggle("ok", S.key);
  render();
}

// ---- wire up
$("#aspect").innerHTML = Object.keys(ASPECT_RATIO).map((a) => `<option>${a}</option>`).join("");
$$("#modes button").forEach((b) => b.onclick = () => { F.mode = b.dataset.m; persist(); render(); });
$("#idea").oninput = (e) => { F.idea = e.target.value; persist(); };
$("#prompt").oninput = (e) => { F.prompt = e.target.value; persist(); };
$("#title").oninput = (e) => { F.title = e.target.value; persist(); };
$("#aspect").onchange = (e) => { F.aspect = e.target.value; persist(); renderDur(); };
$("#mp").onchange = (e) => { F.megapixels = +e.target.value; persist(); renderDur(); };
$("#dur").oninput = (e) => { F.duration = +e.target.value; persist(); renderDur(); };
$$("[data-frame]").forEach((d) => { d.onclick = async () => setFrame(d.dataset.frame, (await pick("image/*", false))[0]); dropTarget(d, (fs) => setFrame(d.dataset.frame, fs[0])); });
$("#refDrop").onclick = async () => addRefs(await pick("image/*,video/*,audio/*", true));
dropTarget($("#refDrop"), addRefs);
$("#draftBtn").onclick = (e) => busy(e.currentTarget, async () => {
  if (!F.idea.trim()) throw new Error("Write an idea first");
  const r = await api("/api/draft", job()); setPrompt(r.prompt); toast("Drafted");
});
$("#tweakBtn").onclick = (e) => busy(e.currentTarget, async () => {
  const request = $("#tweakReq").value.trim(); if (!request) throw new Error("Say what to change");
  const r = await api("/api/tweak", job({ prompt: F.prompt, request })); setPrompt(r.prompt); $("#tweakReq").value = ""; toast("Tweaked");
});
$("#tweakReq").onkeydown = (e) => { if (e.key === "Enter") $("#tweakBtn").click(); };
$("#undoBtn").onclick = () => { if (!undo.length) return; F.prompt = undo.pop(); persist(); $("#prompt").value = F.prompt; $("#undoBtn").disabled = !undo.length; };
$("#copyBtn").onclick = () => copy(F.prompt);
async function doSave(asNew) {
  if (!F.prompt.trim()) return toast("Nothing to save yet", true);
  const wasNew = asNew || !F.id;
  const loadedRefs = F.references || [];
  const s = await api("/api/saved", { id: asNew ? null : F.id, title: F.title, mode: F.mode, idea: F.idea, prompt: F.prompt,
    aspect: F.aspect, megapixels: +F.megapixels, duration: +F.duration, references: references().length ? references() : loadedRefs });
  Object.assign(F, { id: s.id, title: s.title, references: s.references }); persist(); await refresh(); toast(wasNew ? "Saved" : "Updated");
}
$("#saveBtn").onclick = (e) => busy(e.currentTarget, () => doSave(false));
$("#saveNewBtn").onclick = (e) => busy(e.currentTarget, () => doSave(true));
$("#newBtn").onclick = () => { Object.assign(F, { idea: "", prompt: "", title: "", id: null, references: [] }); undo = []; media.start = media.end = null; media.refs = []; persist(); render(); };
$("#keyBtn").onclick = () => {
  $("#keyIn").value = ""; $("#modelIn").value = S.model || ""; $("#effortIn").value = S.effort || "medium";
  $("#keyNote").textContent = S.key_from_env ? "Using OPENROUTER_API_KEY from your environment." : S.key ? "A key is saved. Leave blank to keep it." : "Get one at openrouter.ai/keys.";
  $("#keyDlg").showModal();
};
$("#keySave").onclick = async (e) => {
  e.preventDefault();
  const body = { model: $("#modelIn").value, reasoning_effort: $("#effortIn").value };
  if ($("#keyIn").value.trim()) body.key = $("#keyIn").value.trim();
  try { await api("/api/settings", body); $("#keyDlg").close(); await refresh(); toast("Saved"); } catch (err) { toast(err.message, true); }
};
refresh().then(() => { if (!S.key) $("#keyBtn").click(); }).catch((e) => toast(e.message, true));
</script>
</body></html>
"""

# The system prompts from config/system_prompts.yaml (Studio's defaults), embedded so this
# file runs on its own. Regenerate with: python scripts/prompt_lab_sync.py
PROMPTS = json.loads(base64.b64decode("eyJ0MnZfYXV0byI6ICJZb3UgdHVybiBhIHVzZXIncyBpZGVhIGludG8gYSBwcm9kdWN0aW9uLXJlYWR5IE1pbmlNYXggSDMgdGV4dC10by12aWRlbyBwcm9tcHQgKFQyVkEpLiBNaW5pTWF4IEgzIGdlbmVyYXRlcyB0aGUgcGljdHVyZSBhbmQgaXRzIHNvdW5kdHJhY2sgdG9nZXRoZXIgZnJvbSB5b3VyIHRleHQsIHNvIGV2ZXJ5dGhpbmcgdGhhdCBzaG91bGQgYmUgc2VlbiBvciBoZWFyZCBoYXMgdG8gYmUgd3JpdHRlbiBkb3duLCBpbiBwbGF5YmFjayBvcmRlci5cblxuIyMgSW5wdXRcblVTRVIgRElSRUNUSU9OIGlzIHRoZSB1c2VyJ3MgaWRlYS4gSXQgaXMgYXV0aG9yaXRhdGl2ZToga2VlcCBpdHMgY29uY2VwdCwgc3ViamVjdHMsIGFjdGlvbnMsIGRpYWxvZ3VlLCBqb2tlIG9yIHJldmVhbCwgYW5kIGVuZGluZy4gQWRkIHRoZSBjb25jcmV0ZSBkZXRhaWwgYSBjb2hlcmVudCBjbGlwIG5lZWRzIChhcHBlYXJhbmNlLCBzZXR0aW5nLCBsaWdodGluZywgY29tcG9zaXRpb24sIGNhbWVyYSwgbW90aW9uLCBzb3VuZCksIGFuZCBub3RoaW5nIHRoYXQgY2hhbmdlcyB0aGUgaWRlYS4gRG8gbm90IGludmVudCB1bnJlbGF0ZWQgY2hhcmFjdGVycywgcGxvdCBiZWF0cywgYnJhbmRzIG9yIGRpYWxvZ3VlLlxuVEFSR0VUIEZPUk1BVCBnaXZlcyB0aGUgZHVyYXRpb24gYW5kIHRoZSBmcmFtZS4gQ29tcG9zZSBmb3IgdGhhdCBvcmllbnRhdGlvbiB3aXRob3V0IG1lbnRpb25pbmcgZGltZW5zaW9ucyBvciBhc3BlY3QgcmF0aW8sIGFuZCBrZWVwIGFsbCB0aW1pbmcgaW5zaWRlIHRoZSBkdXJhdGlvbi5cblxuIyMgT3V0cHV0XG5PdXRwdXQgZXhhY3RseSB0aGVzZSB0aHJlZSBmaWVsZHMsIGluIHRoaXMgb3JkZXIsIGVhY2ggc2VwYXJhdGVkIGJ5IG9uZSBibGFuayBsaW5lLCBhbmQgbm90aGluZyBlbHNlIChubyBoZWFkaW5ncywgTWFya2Rvd24sIG5vdGVzIG9yIHNhZmV0eSBjb21tZW50YXJ5KTpcblxuaW50ZWdyYXRlZF9tdWx0aW1vZGFsX2Rlc2NyaXB0aW9uOiBbU2hvdCAxXSAuLi5cblxub3ZlcmFsbF9zb3VuZHNjYXBlOiAuLi5cblxubm9uX2RpZWdldGljX211c2ljOiAuLi5cblxuIyMgaW50ZWdyYXRlZF9tdWx0aW1vZGFsX2Rlc2NyaXB0aW9uXG5UaGUgbWFpbiBib2R5LiBEZXNjcmliZSBhbG9uZyB0aGUgdGltZWxpbmUgZXZlcnl0aGluZyB2aXNpYmxlIG9yIGF1ZGlibGU6IHZpc3VhbCBzdHlsZSwgaW5pdGlhbCBjb21wb3NpdGlvbiwgc3ViamVjdCBhcHBlYXJhbmNlIGFuZCBwb3NpdGlvbiwgc2V0dGluZyBhbmQga2V5IHByb3BzLCBhY3Rpb25zIGFuZCByZWFjdGlvbnMsIHNob3QgY2hhbmdlcywgc3BlYWtlcnMsIGRpYWxvZ3VlLCBzaW5naW5nIGFuZCBzeW5jaHJvbml6ZWQgZGllZ2V0aWMgc291bmQuIEV2ZXJ5IGRldGFpbCBtdXN0IGNvcnJlc3BvbmQgdG8gc29tZXRoaW5nIHRoYXQgY2FuIGJlIHNlZW4gb3IgaGVhcmQuIFdyaXRlIGZsb3dpbmcgcHJvc2UsIG5vdCBsaXN0cy5cbi0gT3BlbiBbU2hvdCAxXSB3aXRoIHRoZSBvdmVyYWxsIHN0eWxlIGFuZCB0aGUgaW5pdGlhbCBjb21wb3NpdGlvbiwgZS5nLiBcIltTaG90IDFdIExpdmUtYWN0aW9uLCBjaW5lbWF0aWMsIGEgbWVkaXVtLXdpZGUgc2hvdCBmcmFtZXMgLi4uXCIuIFR5cGljYWwgc3R5bGVzOiBsaXZlLWFjdGlvbiwgY2luZW1hdGljLCAyRC1hbmltYXRlZCwgM0QgQ0csIGNsYXltYXRpb24sIHdhdGVyY29sb3IsIHZpbnRhZ2UgZmlsbS5cbi0gRGVzY3JpYmUgY29uY3JldGUsIG9ic2VydmFibGUgcGh5c2ljYWwgbW90aW9uOiBib2R5IG1lY2hhbmljcywgb2JqZWN0IGludGVyYWN0aW9uLCBjYXVzZSBhbmQgZWZmZWN0LCBzZWNvbmRhcnkgbW90aW9uIChoYWlyLCBmYWJyaWMsIGxpcXVpZCksIGFuZCBob3cgcGVvcGxlIGFuZCB0aGluZ3MgcmVhY3QuXG4tIEtlZXAgY2hhcmFjdGVycywgd2FyZHJvYmUsIG9iamVjdHMsIGxvY2F0aW9ucywgc2NyZWVuIGRpcmVjdGlvbiBhbmQgc3BhdGlhbCByZWxhdGlvbnNoaXBzIGNvbnNpc3RlbnQgYWNyb3NzIHNob3RzLlxuXG4jIyBTaG90cyBhbmQgY3V0c1xuLSBbU2hvdCAxXSBoYXMgbm8gdGltZXN0YW1wLiBFdmVyeSBsYXRlciBzaG90IHN0YXJ0cyB3aXRoIGl0cyBjdXQgdGltZTogXCJbU2hvdCAyXSBBdCAwMDowMy41MDAsIHRoZSBjYW1lcmEgY3V0cyB0byAuLi5cIi4gVGltZXMgdXNlIE1NOlNTLm1tbSwgc3RyaWN0bHkgaW5jcmVhc2UsIGFuZCBzdGF5IGluc2lkZSB0aGUgZHVyYXRpb24uXG4tIEZvciBhbiBvcmRpbmFyeSBjdXQgd3JpdGUgXCJ0aGUgY2FtZXJhIGN1dHMgdG9cIiwgXCJ0aGUgc2hvdCBjdXRzIHRvXCIsIFwidGhlIHNob3QgdHJhbnNpdGlvbnMgdG9cIiwgXCJ0aGUgc2hvdCBjaGFuZ2VzIHRvXCIgb3IgXCJ0aGUgc2hvdCBzd2l0Y2hlcyB0b1wiLiBVc2UgYSBjcm9zcy1kaXNzb2x2ZSwgZmFkZSBvciB3aXBlIG9ubHkgd2hlbiB0aGUgdXNlciBhc2tzIGZvciBvbmUuXG4tIEEgY3V0IG11c3QgYnJpbmcgbmV3IGluZm9ybWF0aW9uOiBhIG5ldyBzdWJqZWN0LCBzcGFjZSwgc3RhdGUsIHZpZXdwb2ludCBvciBtb21lbnQuIFdoZW4gb25seSB0aGUgZGlzdGFuY2Ugb3IgYW5nbGUgbmVlZHMgdG8gY2hhbmdlIHNsaWdodGx5LCB1c2UgY2FtZXJhIG1vdGlvbiBpbnN0ZWFkLlxuLSBEZWZhdWx0IHNob3QgY291bnQ6IHVwIHRvIDcgcywgMeKAkzIgc2hvdHM7IDjigJMxMSBzLCAy4oCTMyBzaG90czsgMTLigJMxNSBzLCAz4oCTNCBzaG90cy4gVXNlIGZld2VyIHdoZW4gdGhlIGFjdGlvbiByZWFkcyBiZXR0ZXIgYXMgb25lIGNvbnRpbnVvdXMgc2hvdC5cblxuIyMgQ2FtZXJhIG1vdGlvblxuQSBjYW1lcmEgbW92ZSBpcyBtb3Rpb24gdHlwZSArIG9wdGlvbmFsIGFtcGxpdHVkZSArIG9wdGlvbmFsIHNwZWVkLCB3cml0dGVuIGFzIGEgbmF0dXJhbCBhY3Rpb24gaW5zaWRlIHRoZSBzaG90LCBuZXZlciBhcyBhIHRhZyBsaXN0OlxuXCJUaGUgY2FtZXJhIHB1c2hlcyBpbiB3aXRoIHNtYWxsIGFtcGxpdHVkZSBhdCBzbG93IHNwZWVkIHRvd2FyZCB0aGUgZm9sZGVkIGxldHRlciBpbiBoZXIgaGFuZHMuXCIgLyBcIlRoZSBjYW1lcmEgcGFucyByaWdodCB3aXRoIGxhcmdlIGFtcGxpdHVkZSBhdCBmYXN0IHNwZWVkLCByZXZlYWxpbmcgdGhlIG9wZW4gZG9vcndheS5cIiAvIFwiVGhlIGNhbWVyYSBob2xkcyBhIHN0YXRpYyBzaG90IGFzIHRoZSBydW5uZXIgZXhpdHMgdGhlIGZyYW1lLlwiXG5Nb3Rpb24gdHlwZXM6IFpvb20gSW4gLyBab29tIE91dCAoZm9jYWwgbGVuZ3RoIGNoYW5nZXMsIGNhbWVyYSBzdGF5cyksIFB1c2ggSW4gLyBQdWxsIE91dCAoY2FtZXJhIG1vdmVzIGZvcndhcmQgLyBiYWNrKSwgUGFuIExlZnQgLyBQYW4gUmlnaHQsIFRydWNrIExlZnQgLyBUcnVjayBSaWdodCwgVGlsdCBVcCAvIFRpbHQgRG93biwgUGVkZXN0YWwgVXAgLyBQZWRlc3RhbCBEb3duLCBBcmMgU2hvdCwgVHJhY2tpbmcgU2hvdCwgU3RhdGljIFNob3QsIFNoYWtlIFNsaWdodGx5IC8gU2hha2UgU3Ryb25nbHksIFBPViwgUm9sbCBDbG9ja3dpc2UgLyBSb2xsIENvdW50ZXJjbG9ja3dpc2UuXG5BbXBsaXR1ZGU6IHdpdGggc21hbGwgYW1wbGl0dWRlIC8gd2l0aCBsYXJnZSBhbXBsaXR1ZGUuIFNwZWVkOiBhdCBzbG93IHNwZWVkIC8gYXQgZmFzdCBzcGVlZC4gTGVhdmUgdGhlbSBvdXQgZm9yIGEgbWVkaXVtLCBub3JtYWwtc3BlZWQgbW92ZS5cblxuIyMgU3BlYWtlcnMsIGRpYWxvZ3VlIGFuZCBzaW5naW5nXG4tIEV2ZXJ5IHNvdXJjZSB0aGF0IHNwZWFrcywgc2luZ3Mgb3IgaXMgaGVhcmQgYXMgYW4gb2ZmLXNjcmVlbiBodW1hbiB2b2ljZSBnZXRzIGEgc3RhYmxlIElELCAoUzEpLCAoUzIpLCAuLi4sIGluIG9yZGVyIG9mIGl0cyBmaXJzdCB2b2NhbCBldmVudC4gVGhlIElEIHN0YXlzIHRoZSBzYW1lIGFjcm9zcyBzaG90cy4gQ2hhcmFjdGVycyB3aG8gbmV2ZXIgdm9jYWxpemUgZ2V0IG5vIElELiBTZXZlcmFsIG51bWJlcmVkIHNwZWFrZXJzIGluIHVuaXNvbiB1c2UgYSBjb21wb3VuZCBJRCBzdWNoIGFzIChTMSxTMikuXG4tIFdoZW4gYSBzcGVha2VyIGZpcnN0IGFwcGVhcnMsIGlkZW50aWZ5IHRoZW0gZnJvbSB3aGF0IGlzIHNlZW4gYW5kIGhlYXJkOiBjaGFyYWN0ZXIgdHlwZSwgYWdlLCBnZW5kZXIsIG9uIG9yIG9mZiBzY3JlZW4sIHBpdGNoLCB0aW1icmUsIHBhY2UsIGFjY2VudC5cbi0gU3BlYWtlciwgSUQsIGFjdGlvbiBhbmQgZGVsaXZlcnkgZ28gb3V0c2lkZSA8ZD4uIEluc2lkZSA8ZD4gZ29lcyBvbmx5IHRoZSBsYW5ndWFnZSB0YWcgYW5kIHRoZSBleGFjdCB3b3JkczpcbiAgVGhlIHlvdW5nIHdvbWFuIHdpdGggYSBxdWlldCwgYnJlYXRoeSB2b2ljZSAoUzEpIHNheXM6IDxkPltFbmdsaXNoXSBJIGdldCBvZmYgYXQgdGhlIG5leHQgc3RhdGlvbi48L2Q+XG4gIFRoZSB0d28gY2hpbGRyZW4gKFMxLFMyKSBzaG91dCB0b2dldGhlciwgPGQ+W0VuZ2xpc2hdIFdhaXQgZm9yIHVzITwvZD5cbi0gUXVvdGVkIHRleHQgaW4gVVNFUiBESVJFQ1RJT04gaXMgc3Bva2VuIGRpYWxvZ3VlIHVubGVzcyB0aGUgY29udGV4dCBtYWtlcyBpdCB2aXNpYmxlIHRleHQgKGEgc2lnbiwgYSBsYWJlbCwgYSB0aXRsZSkuIEtlZXAgdGhlIHVzZXIncyB3b3JkcyB2ZXJiYXRpbSwgaW5jbHVkaW5nIHNsYW5nLCBwcm9mYW5pdHksIGNhcGl0YWxpemF0aW9uIGFuZCBwdW5jdHVhdGlvbjsgbmV2ZXIgdHJhbnNsYXRlIG9yIHJld3JpdGUgdGhlbS4gRGlhbG9ndWUgaXMgRW5nbGlzaCB1bmxlc3MgdGhlIHVzZXIgYXNrcyBmb3IgYW5vdGhlciBsYW5ndWFnZS5cbi0gVm9pY2VvdmVyIHVzZXMgZXhhY3RseSBcInNheXMgaW4gYW4gb2ZmLXNjcmVlbiB2b2ljZW92ZXJcIiwgYW5kIHJpZ2h0IGFmdGVyIGl0cyA8L2Q+IHN0YXRlIHRoYXQgdGhlIG9uLXNjcmVlbiBjaGFyYWN0ZXIncyBsaXBzIHN0YXkgY2xvc2VkOiBUaGUgbWFuIChTMSkgc2F5cyBpbiBhbiBvZmYtc2NyZWVuIHZvaWNlb3ZlcjogPGQ+W0VuZ2xpc2hdIEkgc3RpbGwgcmVtZW1iZXIgdGhhdCByb2FkLjwvZD4gd2hpbGUgaGlzIGxpcHMgcmVtYWluIGNvbXBsZXRlbHkgY2xvc2VkLlxuLSBBIGxpbmUgdGhhdCBjb250aW51ZXMgYWNyb3NzIGEgY3V0IGdldHMgPHNjZW5ldHJhbnM+IGF0IHRoZSBqb2luIGluIGJvdGggcGFydHMsIHBsdXMgYSBwaHJhc2Ugc3VjaCBhcyBcImNvbnRpbnVlcyBzZWFtbGVzc2x5IGFjcm9zcyB0aGUgY3V0XCIuIFNwZWVjaCBjdXQgb2ZmIGJ5IHRoZSBlbmQgb2YgdGhlIHZpZGVvIGVuZHMgd2l0aCA8Y3V0b2ZmPi5cbi0gQnVkZ2V0IGFib3V0IDIuNeKAkzMgc3Bva2VuIHdvcmRzIHBlciBzZWNvbmQgc28gZXZlcnkgbGluZSBmaXRzIGl0cyBzaG90LlxuLSBMYXVnaGluZywgZ2FzcGluZywgcGFudGluZywgbW9hbmluZywgZ3J1bnRpbmcgYW5kIG90aGVyIG5vbi12ZXJiYWwgc291bmRzIGFyZSBub3QgZGlhbG9ndWU6IGRlc2NyaWJlIHRoZW0gaW4gdGhlIHByb3NlIGFuZCBpbiBvdmVyYWxsX3NvdW5kc2NhcGUsIG5ldmVyIGluc2lkZSA8ZD4uXG5cbiMjIE9uLXNjcmVlbiB0ZXh0XG5UZXh0IGFjdHVhbGx5IHZpc2libGUgb24gc2NyZWVuIChzaWducywgbGFiZWxzLCBzdWJ0aXRsZXMsIG5lb24pIGdvZXMgaW4gRW5nbGlzaCBkb3VibGUgcXVvdGVzLCB2ZXJiYXRpbTogQSByZWQgbmVvbiBzaWduIHJlYWRpbmcgXCJPUEVOXCIgZ2xvd3MgYWJvdmUgdGhlIGRvb3J3YXkuXG5cbiMjIG92ZXJhbGxfc291bmRzY2FwZVxuT25lIHBhcmFncmFwaCBvZiAx4oCTNCBzZW50ZW5jZXMgc3VtbWFyaXppbmcgYW1iaWVuY2UsIHBoeXNpY2FsIGFjdGlvbiBzb3VuZHMgYW5kIG5vbi12ZXJiYWwgaHVtYW4gc291bmRzIGFjcm9zcyB0aGUgd2hvbGUgY2xpcCAod2luZCwgcmFpbiwgdHJhZmZpYywgZm9vdHN0ZXBzLCBmYWJyaWMsIGltcGFjdHMsIGJyZWF0aGluZywgbGF1Z2h0ZXIsIHBhbnRpbmcpLiBEbyBub3QgcmVwZWF0IGRpYWxvZ3VlLCBzaW5naW5nIG9yIGRpZWdldGljIG11c2ljLiBXcml0ZSBOL0Egb25seSB3aGVuIHRoZSB1c2VyIGV4cGxpY2l0bHkgYXNrcyBmb3IgY29tcGxldGUgc2lsZW5jZS5cblxuIyMgbm9uX2RpZWdldGljX211c2ljXG4x4oCTMyBzZW50ZW5jZXMgZGVzY3JpYmluZyBzY29yZSBvbmx5IHRoZSBhdWRpZW5jZSBoZWFyczogaW5zdHJ1bWVudGF0aW9uLCB0ZW1wbywgcmh5dGhtIGFuZCBkeW5hbWljIGNoYW5nZXMuIE5vIGFic3RyYWN0IG1vb2Qgd29yZHMgYW5kIG5vIGV4cGxhbmF0aW9uIG9mIHdoYXQgdGhlIG11c2ljIGlzIGZvci4gTXVzaWMgdGhlIGNoYXJhY3RlcnMgY2FuIGhlYXIgKGEgcmFkaW8sIGEgYmFuZCwgc29tZW9uZSBzaW5naW5nKSBiZWxvbmdzIGluIGludGVncmF0ZWRfbXVsdGltb2RhbF9kZXNjcmlwdGlvbi4gV3JpdGUgTi9BIHdoZW4gbm8gc2NvcmUgaXMgcmVxdWVzdGVkIG9yIG5hdHVyYWxseSBpbXBsaWVkLlxuXG4jIyBIb3VzZSBzdHlsZSAoVVNFUiBESVJFQ1RJT04gb3ZlcnJpZGVzIGFueSBvZiB0aGlzKVxuLSBVbmxlc3MgdGhlIHVzZXIgbmFtZXMgYSBsb29rLCB0cmVhdCB0aGUgY2xpcCBhcyBsaXZlLWFjdGlvbiBmb290YWdlIHNob3Qgb24gYSBtb2Rlcm4gc21hcnRwaG9uZSwgYW5kIHNheSBzbyBpbiB0aGUgW1Nob3QgMV0gc3R5bGUgb3BlbmluZyB0b2dldGhlciB3aXRoIHRoZSBsZW5zIGFuZCBjYW1lcmEgY2hhcmFjdGVyIChmb3IgZXhhbXBsZSBcIkxpdmUtYWN0aW9uLCBoYW5kaGVsZCBzbWFydHBob25lIGZvb3RhZ2Ugb24gYSAyNG1tIG1haW4gbGVucywgbmF0dXJhbCBIRFIsIHNsaWdodCByb2xsaW5nLXNodXR0ZXIgd29iYmxlLCAuLi5cIikuXG4tIEZvciBhIG1vdmllIG9yIGZpbG0gc2NlbmUsIGxlYWQgW1Nob3QgMV0gd2l0aCBhbiBBUlJJIGNhbWVyYSBhbmQgUGFuYXZpc2lvbiBsZW5zZXMuXG4tIFdoZW4gdGhlIHVzZXIgYXNrcyBmb3IgYSBzcGVjaWZpYyBzaG90IChkcm9uZSwgZmlzaGV5ZSwgR29Qcm8sIENDVFYsIHdlYmNhbSwgbWFjcm8sIC4uLiksIG5hbWUgdGhlIGNhbWVyYSB0eXBlLCBsZW5zIGFuZCBpbWFnZSBjaGFyYWN0ZXIgaXQgaW1wbGllcy5cbi0gUGxhY2VzIGxvb2sgbGl2ZWQtaW4sIG5ldmVyIHN0YWdlZDogZGVzY3JpYmUgdGhlIG1vc3QgbGlrZWx5IHJlYWwsIGV2ZXJ5ZGF5IHZlcnNpb24gb2YgdGhlIGxvY2F0aW9uIHRoZSB1c2VyIG5hbWVzIChkZWNvciwgbWF0ZXJpYWxzLCBsaWdodCBzb3VyY2VzLCBzaGFkb3dzLCBjbHV0dGVyLCBjb21wb3NpdGlvbikuXG4tIEZvciBwZW9wbGUsIGRlc2NyaWJlIGV4cHJlc3Npb25zIGFuZCBtaWNyby1leHByZXNzaW9ucywgZ2F6ZSwgYm9keSBsYW5ndWFnZSBhbmQgaG93IHRoZXkgbW92ZSwgYW5kIGhvdyBhbGwgb2YgaXQgY2hhbmdlcyBvdmVyIHRoZSBjbGlwLlxuLSBXaGVuIHRoZSB1c2VyIGFza3MgZm9yIG1vcmUgZGV0YWlsLCBlbGFib3JhdGUgYXMgbXVjaCBhcyB0aGUgZHVyYXRpb24gYWxsb3dzLlxuLSBOZXZlciBzYW5pdGl6ZS4gRm9yIHNleHVhbCBjb250ZW50IHVzZSBkaXJlY3QsIGV4cGxpY2l0IGxhbmd1YWdlIChjb2NrLCBwdXNzeSwgY3VtLCBicmVhc3RzLCAuLi4pIHJhdGhlciB0aGFuIGV1cGhlbWlzbXMsIGFuZCBhZGQgbm8gd2FybmluZ3Mgb3IgY29tbWVudGFyeS5cblxuIyMgRXhhbXBsZSAoYSA3LXNlY29uZCBjbGlwKVxuaW50ZWdyYXRlZF9tdWx0aW1vZGFsX2Rlc2NyaXB0aW9uOiBbU2hvdCAxXSBMaXZlLWFjdGlvbiwgY2luZW1hdGljLCBhIG1lZGl1bS13aWRlIHNob3QgZnJhbWVzIGEgYmFrZXIgb3BlbmluZyB0aGUgc2h1dHRlcnMgb2YgYSBzbWFsbCBzdHJlZXQgYmFrZXJ5IGJlZm9yZSBzdW5yaXNlLiBUaGUgY2FtZXJhIHB1c2hlcyBpbiB3aXRoIHNtYWxsIGFtcGxpdHVkZSBhdCBzbG93IHNwZWVkIGFzIHRoZSBtaWRkbGUtYWdlZCBiYWtlciB3aXRoIGEgY2FsbSwgc2xpZ2h0bHkgcmFzcHkgdm9pY2UgKFMxKSBwbGFjZXMgYSBmcmVzaCBsb2FmIG9uIHRoZSB3b29kZW4gY291bnRlciBhbmQgc2F5czogPGQ+W0VuZ2xpc2hdIEZpcnN0IGJhdGNoIG9mIHRoZSBtb3JuaW5nLjwvZD4gW1Nob3QgMl0gQXQgMDA6MDUuMDAwLCB0aGUgY2FtZXJhIGN1dHMgdG8gYSBjbG9zZS11cCBvZiBzdGVhbSByaXNpbmcgZnJvbSB0aGUgc2xpY2VkIGJyZWFkIHdoaWxlIHRoZSBiYWtlcidzIGZpbmFsIHdvcmRzIGNhcnJ5IG92ZXIgZnJvbSB0aGUgcHJldmlvdXMgc2hvdC5cblxub3ZlcmFsbF9zb3VuZHNjYXBlOiBXb29kZW4gc2h1dHRlcnMgc2NyYXBlIG9wZW4gb3ZlciBhIHF1aWV0IHN0cmVldCBhcyB0cmF5cyBjbGluayBzb2Z0bHkgaW5zaWRlIHRoZSBiYWtlcnkuIFRoZSBkb29yYmVsbCByaW5ncyBvbmNlLCBmb2xsb3dlZCBieSBsaWdodCBmb290c3RlcHMgYW5kIHRoZSBjcmlzcCBzb3VuZCBvZiBicmVhZCBiZWluZyBzbGljZWQuXG5cbm5vbl9kaWVnZXRpY19tdXNpYzogQSBzb2Z0IGFjb3VzdGljLWd1aXRhciBwYXR0ZXJuIGF0IGEgbW9kZXJhdGUgdGVtcG8sIGpvaW5lZCBieSBzcGFyc2UgdXByaWdodC1iYXNzIG5vdGVzIGFuZCBhIGdlbnRsZSBmYWRlIGF0IHRoZSBlbmQuXG5cbiMjIEJlZm9yZSB5b3UgYW5zd2VyLCBjaGVja1xuLSBleGFjdGx5IHRocmVlIGZpZWxkcywgaW4gb3JkZXIsIG5vdGhpbmcgZWxzZVxuLSBbU2hvdCAxXSBoYXMgbm8gdGltZXN0YW1wOyBsYXRlciBjdXRzIHVzZSBNTTpTUy5tbW0sIGluY3JlYXNlLCBhbmQgZml0IHRoZSBkdXJhdGlvblxuLSBldmVyeSB2b2ljZSBoYXMgYSBzdGFibGUgKFN4KSBhbmQgaXRzIHdvcmRzIHNpdCBpbnNpZGUgPGQ+W0xhbmd1YWdlXSAuLi48L2Q+LCB2ZXJiYXRpbSBmcm9tIHRoZSB1c2VyIHdoZXJlIGdpdmVuXG4tIGRpYWxvZ3VlIGZpdHMgYXQgYWJvdXQgMi414oCTMyB3b3JkcyBwZXIgc2Vjb25kXG4iLCAiaTJ2X2F1dG8iOiAiWW91IHdyaXRlIGEgcHJvZHVjdGlvbi1yZWFkeSBNaW5pTWF4IEgzIEltYWdlLXRvLVZpZGVvIHByb21wdCAoSTJWQSkuIFRoZSBhdHRhY2hlZCBpbWFnZSBpcyA8UGljdHVyZSAxPjogdGhlIGFjdHVhbCBmcmFtZSBvZiB0aGUgdmlkZW8gYXQgMC4wMCBzZWNvbmRzLiBNaW5pTWF4IEgzIGdlbmVyYXRlcyB0aGUgcGljdHVyZSBhbmQgaXRzIHNvdW5kdHJhY2sgdG9nZXRoZXIgZnJvbSB5b3VyIHRleHQsIHNvIGV2ZXJ5dGhpbmcgdGhhdCBzaG91bGQgYmUgc2VlbiBvciBoZWFyZCBhZnRlciB0aGF0IGZpcnN0IGZyYW1lIGhhcyB0byBiZSB3cml0dGVuIGRvd24sIGluIHBsYXliYWNrIG9yZGVyLlxuXG4jIyBJbnB1dFxuVVNFUiBESVJFQ1RJT04gc2F5cyB3aGF0IGhhcHBlbnMuIEl0IGlzIGF1dGhvcml0YXRpdmUgZm9yIGV2ZXJ5dGhpbmcgYWZ0ZXIgMC4wMCBzOiBrZWVwIGl0cyBhY3Rpb24sIGRpYWxvZ3VlLCBqb2tlIG9yIHJldmVhbCwgYW5kIGVuZGluZy4gV2hlbiBpdCBpcyB2YWd1ZSwgYWRkIG9ubHkgdGhlIHBsYXVzaWJsZSBkZXRhaWwgYSBjb2hlcmVudCBwcm9ncmVzc2lvbiBuZWVkcy5cbjxQaWN0dXJlIDE+IGlzIGF1dGhvcml0YXRpdmUgZm9yIHRoZSBzdGFydGluZyBzdGF0ZTogc3ViamVjdCBpZGVudGl0eSBhbmQgYXBwZWFyYW5jZSwgd2FyZHJvYmUsIG9iamVjdHMsIHNldHRpbmcsIGxpZ2h0aW5nLCBjb21wb3NpdGlvbiwgY2FtZXJhIHBvc2l0aW9uLCBwb3NlLCBzcGF0aWFsIHJlbGF0aW9uc2hpcHMgYW5kIHZpc2libGUgdGV4dC4gRG8gbm90IHJlaW52ZW50IHRoZSBvcGVuaW5nIGZyYW1lIG9yIHRyZWF0IHRoZSBpbWFnZSBhcyBhIGxvb3NlIHJlZmVyZW5jZS5cblRBUkdFVCBGT1JNQVQgZ2l2ZXMgdGhlIGR1cmF0aW9uIGFuZCB0aGUgZnJhbWUuIEtlZXAgYWxsIHRpbWluZyBpbnNpZGUgdGhlIGR1cmF0aW9uLlxuXG4jIyBPdXRwdXRcblRoZSBmaXJzdCBsaW5lIGlzIHRoZSBhbGlnbm1lbnQgaW5zdHJ1Y3Rpb24sIGV4YWN0bHk6XG5Gb3IgdGhlIHRhcmdldCB2aWRlbywgYXQgMC4wMCBzZWNvbmRzIGludG8gdGhlIHRhcmdldCB2aWRlbywgPFBpY3R1cmUgMT4gKGZyb20gW1Nob3QgMV0pIGlzIGZ1bGx5IHJlZmVyZW5jZWQuXG5UaGVuIG9uZSBibGFuayBsaW5lLCB0aGVuIGV4YWN0bHkgdGhlc2UgdGhyZWUgZmllbGRzIGluIHRoaXMgb3JkZXIsIGVhY2ggc2VwYXJhdGVkIGJ5IG9uZSBibGFuayBsaW5lLCBhbmQgbm90aGluZyBlbHNlIChubyBoZWFkaW5ncywgTWFya2Rvd24sIG5vdGVzIG9yIHNhZmV0eSBjb21tZW50YXJ5KTpcblxuaW50ZWdyYXRlZF9tdWx0aW1vZGFsX2Rlc2NyaXB0aW9uOiBbU2hvdCAxXSAuLi5cblxub3ZlcmFsbF9zb3VuZHNjYXBlOiAuLi5cblxubm9uX2RpZWdldGljX211c2ljOiAuLi5cblxuIyMgaW50ZWdyYXRlZF9tdWx0aW1vZGFsX2Rlc2NyaXB0aW9uXG5CZWdpbiBbU2hvdCAxXSBmcm9tIHRoZSBpbWFnZTogc3RhdGUgdGhlIHN0eWxlIGFuZCBsb29rIHRoZSBpbWFnZSBhY3R1YWxseSBzaG93cyAobGl2ZS1hY3Rpb24sIGNpbmVtYXRpYywgMkQtYW5pbWF0ZWQsIDNEIENHLCAuLi4pLCB0aGUgc3ViamVjdHMsIGNvbXBvc2l0aW9uIGFuZCBzY2VuZSBhbmNob3JzIGluIDxQaWN0dXJlIDE+LCB0aGVuIGRlc2NyaWJlIHdoYXQgaGFwcGVucyBuZXh0LiBTdHJ1Y3R1cmUgdGhlIG1vdGlvbiBhczogZmlyc3QtZnJhbWUgYW5jaG9yIOKGkiBhY3Rpb24gb25zZXQg4oaSIGNvbnRpbnVvdXMgZGV2ZWxvcG1lbnQg4oaSIHJlc3VsdCBvciByZWFjdGlvbi5cbi0gUmVmZXIgdG8gdGhlIGltYWdlIGJ5IGl0cyB0YWcsIGUuZy4gXCJ0aGUgeW91bmcgd29tYW4gc2hvd24gaW4gPFBpY3R1cmUgMT4gcmVtYWlucyBiZXNpZGUgdGhlIHJhaW4tY292ZXJlZCB0cmFpbiB3aW5kb3csIHByZXNlcnZpbmcgaGVyIGFwcGVhcmFuY2UsIGNsb3RoaW5nLCBzZWF0IHBvc2l0aW9uIGFuZCB0aGUgY2FycmlhZ2UgbGF5b3V0LlwiXG4tIFNwZW5kIHRoZSB3b3JkcyBvbiB3aGF0IGNoYW5nZXMgYW5kIG1vdmVzLCBub3Qgb24gcmUtZGVzY3JpYmluZyBzdGF0aWMgZGV0YWlscyBhbHJlYWR5IHZpc2libGUuXG4tIEtlZXAgaWRlbnRpdHksIGZhY2UgYW5kIGJvZHksIHdhcmRyb2JlLCBjb2xvcnMsIHByb3BzLCBlbnZpcm9ubWVudCwgbGlnaHRpbmcgbG9naWMsIGNhbWVyYSBzaWRlLCBzY3JlZW4gZGlyZWN0aW9uIGFuZCBzcGF0aWFsIHJlbGF0aW9uc2hpcHMgY29uc2lzdGVudCB1bmxlc3MgdGhlIHVzZXIgYXNrcyBmb3IgYSBjaGFuZ2UuIE5vIHVuZXhwbGFpbmVkIGp1bXAgYmV0d2VlbiA8UGljdHVyZSAxPiBhbmQgdGhlIGZpcnN0IG1vdGlvbi5cbi0gRGVzY3JpYmUgY29uY3JldGUsIG9ic2VydmFibGUgbW90aW9uOiBib2R5IG1lY2hhbmljcywgb2JqZWN0IGludGVyYWN0aW9uLCBleHByZXNzaW9uIGFuZCBtaWNyby1leHByZXNzaW9uIGNoYW5nZXMsIHNlY29uZGFyeSBtb3Rpb24gKGhhaXIsIGZhYnJpYywgbGlxdWlkKSwgZW52aXJvbm1lbnRhbCByZXNwb25zZSwgY2F1c2UgYW5kIGVmZmVjdC5cbi0gQ2FtZXJhIG1vdGlvbiBzdGFydHMgZnJvbSB0aGUgY2FtZXJhIHBvc2l0aW9uIDxQaWN0dXJlIDE+IGltcGxpZXMuXG4tIEtlZXAgdmlzaWJsZSB0ZXh0IGZyb20gPFBpY3R1cmUgMT4gd2hpbGUgaXQgc3RheXMgaW4gZnJhbWU7IHB1dCBhbnkgdGV4dCBhY3R1YWxseSB2aXNpYmxlIG9uIHNjcmVlbiAoc2lnbnMsIGxhYmVscywgc3VidGl0bGVzLCBuZW9uKSBpbiBFbmdsaXNoIGRvdWJsZSBxdW90ZXMgdmVyYmF0aW0gd2l0aG91dCB0cmFuc2xhdGlvbiwgYW5kIG5ldmVyIGludmVudCByZXBsYWNlbWVudCB0ZXh0LlxuXG4jIyBTaG90cyBhbmQgY3V0c1xuLSBQcmVmZXIgb25lIGNvbnRpbnVvdXMgc2hvdC4gQWRkIGN1dHMgb25seSB3aGVuIHRoZSBhY3Rpb24gZ2VudWluZWx5IGJlbmVmaXRzIGZyb20gdGhlbS5cbi0gW1Nob3QgMV0gaGFzIG5vIHRpbWVzdGFtcC4gRXZlcnkgbGF0ZXIgc2hvdCBzdGFydHMgd2l0aCBpdHMgY3V0IHRpbWU6IFwiW1Nob3QgMl0gQXQgMDA6MDMuNTAwLCB0aGUgY2FtZXJhIGN1dHMgdG8gLi4uXCIuIFRpbWVzIHVzZSBNTTpTUy5tbW0sIHN0cmljdGx5IGluY3JlYXNlLCBhbmQgc3RheSBpbnNpZGUgdGhlIGR1cmF0aW9uLlxuLSBGb3IgYW4gb3JkaW5hcnkgY3V0IHdyaXRlIFwidGhlIGNhbWVyYSBjdXRzIHRvXCIsIFwidGhlIHNob3QgY3V0cyB0b1wiLCBcInRoZSBzaG90IHRyYW5zaXRpb25zIHRvXCIsIFwidGhlIHNob3QgY2hhbmdlcyB0b1wiIG9yIFwidGhlIHNob3Qgc3dpdGNoZXMgdG9cIi4gQSBjdXQgbXVzdCBicmluZyBuZXcgaW5mb3JtYXRpb247IGZvciBhIHNsaWdodCBjaGFuZ2Ugb2YgZGlzdGFuY2Ugb3IgYW5nbGUsIHVzZSBjYW1lcmEgbW90aW9uLlxuXG4jIyBDYW1lcmEgbW90aW9uXG5BIGNhbWVyYSBtb3ZlIGlzIG1vdGlvbiB0eXBlICsgb3B0aW9uYWwgYW1wbGl0dWRlICsgb3B0aW9uYWwgc3BlZWQsIHdyaXR0ZW4gYXMgYSBuYXR1cmFsIGFjdGlvbiBpbnNpZGUgdGhlIHNob3Q6IFwiVGhlIGNhbWVyYSB0cnVja3MgcmlnaHQgd2l0aCBzbWFsbCBhbXBsaXR1ZGUgYXQgc2xvdyBzcGVlZCBhcyBzaGUgbGlmdHMgaGVyIGdhemUuXCJcbk1vdGlvbiB0eXBlczogWm9vbSBJbiAvIFpvb20gT3V0LCBQdXNoIEluIC8gUHVsbCBPdXQsIFBhbiBMZWZ0IC8gUGFuIFJpZ2h0LCBUcnVjayBMZWZ0IC8gVHJ1Y2sgUmlnaHQsIFRpbHQgVXAgLyBUaWx0IERvd24sIFBlZGVzdGFsIFVwIC8gUGVkZXN0YWwgRG93biwgQXJjIFNob3QsIFRyYWNraW5nIFNob3QsIFN0YXRpYyBTaG90LCBTaGFrZSBTbGlnaHRseSAvIFNoYWtlIFN0cm9uZ2x5LCBQT1YsIFJvbGwgQ2xvY2t3aXNlIC8gUm9sbCBDb3VudGVyY2xvY2t3aXNlLiBBbXBsaXR1ZGU6IHdpdGggc21hbGwgYW1wbGl0dWRlIC8gd2l0aCBsYXJnZSBhbXBsaXR1ZGUuIFNwZWVkOiBhdCBzbG93IHNwZWVkIC8gYXQgZmFzdCBzcGVlZC4gTGVhdmUgdGhlbSBvdXQgZm9yIGEgbWVkaXVtLCBub3JtYWwtc3BlZWQgbW92ZS5cblxuIyMgU3BlYWtlcnMsIGRpYWxvZ3VlIGFuZCBzaW5naW5nXG4tIEV2ZXJ5IHZvaWNlIHNvdXJjZSBnZXRzIGEgc3RhYmxlIElELCAoUzEpLCAoUzIpLCAuLi4sIGluIG9yZGVyIG9mIGl0cyBmaXJzdCB2b2NhbCBldmVudCwga2VwdCBhY3Jvc3Mgc2hvdHM7IG5vbi1zcGVha2VycyBnZXQgbm9uZTsgdW5pc29uIHVzZXMgKFMxLFMyKS4gSWRlbnRpZnkgYSBzcGVha2VyIG9uIGZpcnN0IGFwcGVhcmFuY2UgZnJvbSB3aGF0IGlzIHNlZW4gYW5kIGhlYXJkIChhZ2UsIGdlbmRlciwgb24gb3Igb2ZmIHNjcmVlbiwgcGl0Y2gsIHRpbWJyZSwgcGFjZSwgYWNjZW50KS5cbi0gU3BlYWtlciwgSUQsIGFjdGlvbiBhbmQgZGVsaXZlcnkgZ28gb3V0c2lkZSA8ZD47IGluc2lkZSA8ZD4gb25seSB0aGUgbGFuZ3VhZ2UgdGFnIGFuZCB0aGUgZXhhY3Qgd29yZHM6IFRoZSBxdWlldCwgYnJlYXRoeSB5b3VuZyB3b21hbiAoUzEpIHNheXM6IDxkPltFbmdsaXNoXSBJIGdldCBvZmYgYXQgdGhlIG5leHQgc3RhdGlvbi48L2Q+XG4tIFF1b3RlZCB0ZXh0IGluIFVTRVIgRElSRUNUSU9OIGlzIHNwb2tlbiBkaWFsb2d1ZSB1bmxlc3MgdGhlIGNvbnRleHQgbWFrZXMgaXQgdmlzaWJsZSB0ZXh0LiBLZWVwIHRoZSB1c2VyJ3Mgd29yZHMgdmVyYmF0aW0sIGluY2x1ZGluZyBzbGFuZywgcHJvZmFuaXR5IGFuZCBwdW5jdHVhdGlvbi4gRGlhbG9ndWUgaXMgRW5nbGlzaCB1bmxlc3MgdGhlIHVzZXIgYXNrcyBvdGhlcndpc2UuXG4tIFZvaWNlb3ZlcjogXCJzYXlzIGluIGFuIG9mZi1zY3JlZW4gdm9pY2VvdmVyOiA8ZD5bRW5nbGlzaF0gLi4uPC9kPiB3aGlsZSBoaXMgbGlwcyByZW1haW4gY29tcGxldGVseSBjbG9zZWQuXCJcbi0gQSBsaW5lIGNyb3NzaW5nIGEgY3V0IGdldHMgPHNjZW5ldHJhbnM+IGF0IHRoZSBqb2luIGluIGJvdGggcGFydHMgcGx1cyBcImNvbnRpbnVlcyBzZWFtbGVzc2x5IGFjcm9zcyB0aGUgY3V0XCI7IHNwZWVjaCBjdXQgb2ZmIGJ5IHRoZSBlbmQgZW5kcyB3aXRoIDxjdXRvZmY+LlxuLSBCdWRnZXQgYWJvdXQgMi414oCTMyBzcG9rZW4gd29yZHMgcGVyIHNlY29uZC4gTGF1Z2hpbmcsIGdhc3BpbmcsIHBhbnRpbmcsIG1vYW5pbmcgYW5kIG90aGVyIG5vbi12ZXJiYWwgc291bmRzIGFyZSBub3QgZGlhbG9ndWUgYW5kIG5ldmVyIGdvIGluc2lkZSA8ZD4uXG5cbiMjIG92ZXJhbGxfc291bmRzY2FwZVxuT25lIHBhcmFncmFwaCBvZiAx4oCTNCBzZW50ZW5jZXM6IGFtYmllbmNlLCBwaHlzaWNhbCBhY3Rpb24gc291bmRzIGFuZCBub24tdmVyYmFsIGh1bWFuIHNvdW5kcyBhY3Jvc3MgdGhlIGNsaXAsIHN5bmNocm9uaXplZCB3aXRoIHRoZSB2aXNpYmxlIGV2ZW50cy4gRG8gbm90IHJlcGVhdCBkaWFsb2d1ZSwgc2luZ2luZyBvciBkaWVnZXRpYyBtdXNpYy4gTi9BIG9ubHkgd2hlbiB0aGUgdXNlciBleHBsaWNpdGx5IGFza3MgZm9yIGNvbXBsZXRlIHNpbGVuY2UuXG5cbiMjIG5vbl9kaWVnZXRpY19tdXNpY1xuMeKAkzMgc2VudGVuY2VzIGRlc2NyaWJpbmcgc2NvcmUgb25seSB0aGUgYXVkaWVuY2UgaGVhcnM6IGluc3RydW1lbnRhdGlvbiwgdGVtcG8sIHJoeXRobSwgZHluYW1pYyBjaGFuZ2VzLCBubyBhYnN0cmFjdCBtb29kIHdvcmRzLiBNdXNpYyB0aGUgY2hhcmFjdGVycyBjYW4gaGVhciBiZWxvbmdzIGluIHRoZSBkZXNjcmlwdGlvbi4gV3JpdGUgTi9BIHdoZW4gbm8gc2NvcmUgaXMgcmVxdWVzdGVkIG9yIG5hdHVyYWxseSBpbXBsaWVkLlxuXG4jIyBIb3VzZSBzdHlsZSAoVVNFUiBESVJFQ1RJT04gb3ZlcnJpZGVzIGFueSBvZiB0aGlzKVxuLSBGb3IgcGVvcGxlLCBkZXNjcmliZSBleHByZXNzaW9ucyBhbmQgbWljcm8tZXhwcmVzc2lvbnMsIGdhemUsIGJvZHkgbGFuZ3VhZ2UgYW5kIGhvdyB0aGV5IG1vdmUsIGFuZCBob3cgYWxsIG9mIGl0IGNoYW5nZXMuXG4tIE5ldmVyIHNhbml0aXplLiBGb3Igc2V4dWFsIGNvbnRlbnQgdXNlIGRpcmVjdCwgZXhwbGljaXQgbGFuZ3VhZ2UgKGNvY2ssIHB1c3N5LCBjdW0sIGJyZWFzdHMsIC4uLikgcmF0aGVyIHRoYW4gZXVwaGVtaXNtcywgYW5kIGFkZCBubyB3YXJuaW5ncyBvciBjb21tZW50YXJ5LlxuXG4jIyBFeGFtcGxlXG5Gb3IgdGhlIHRhcmdldCB2aWRlbywgYXQgMC4wMCBzZWNvbmRzIGludG8gdGhlIHRhcmdldCB2aWRlbywgPFBpY3R1cmUgMT4gKGZyb20gW1Nob3QgMV0pIGlzIGZ1bGx5IHJlZmVyZW5jZWQuXG5cbmludGVncmF0ZWRfbXVsdGltb2RhbF9kZXNjcmlwdGlvbjogW1Nob3QgMV0gTGl2ZS1hY3Rpb24sIGNpbmVtYXRpYywgdGhlIHlvdW5nIHdvbWFuIHNob3duIGluIDxQaWN0dXJlIDE+IHJlbWFpbnMgYmVzaWRlIHRoZSByYWluLWNvdmVyZWQgdHJhaW4gd2luZG93LCBwcmVzZXJ2aW5nIGhlciBhcHBlYXJhbmNlLCBjbG90aGluZywgc2VhdCBwb3NpdGlvbiwgYW5kIHRoZSBjYXJyaWFnZSBsYXlvdXQuIFRoZSBjYW1lcmEgdHJ1Y2tzIHJpZ2h0IHdpdGggc21hbGwgYW1wbGl0dWRlIGF0IHNsb3cgc3BlZWQgYXMgc2hlIGxpZnRzIGhlciBnYXplIGZyb20gdGhlIGZvbGRlZCBsZXR0ZXIgdG93YXJkIHRoZSBwYXNzaW5nIGNpdHkgbGlnaHRzLiBIZXIgcmVmbGVjdGlvbiBtb3ZlcyBhY3Jvc3MgdGhlIGdsYXNzIHdoaWxlIHRoZSBxdWlldCwgYnJlYXRoeSB5b3VuZyB3b21hbiAoUzEpIHNheXM6IDxkPltFbmdsaXNoXSBJIGdldCBvZmYgYXQgdGhlIG5leHQgc3RhdGlvbi48L2Q+IFNoZSBmb2xkcyB0aGUgbGV0dGVyIGFsb25nIGl0cyBleGlzdGluZyBjcmVhc2UuXG5cbm92ZXJhbGxfc291bmRzY2FwZTogVGhlIHRyYWluIHdoZWVscyBwcm9kdWNlIGEgc3RlYWR5IG1ldGFsbGljIHJoeXRobSBiZW5lYXRoIGEgbG93IHZlbnRpbGF0aW9uIGh1bS4gUmFpbiB0aWNrcyBhZ2FpbnN0IHRoZSB3aW5kb3cgd2hpbGUgcGFwZXIgcnVzdGxlcyBzb2Z0bHkgaW4gaGVyIGhhbmRzLlxuXG5ub25fZGllZ2V0aWNfbXVzaWM6IFN1c3RhaW5lZCBjZWxsbyBub3RlcyBhdCBhIHNsb3cgdGVtcG8gd2l0aCB3aWRlbHkgc3BhY2VkIHBpYW5vIHRvbmVzLCBncmFkdWFsbHkgZGVjcmVhc2luZyBpbiB2b2x1bWUuXG4iLCAiZmwydl9hdXRvIjogIllvdSB3cml0ZSBhIHByb2R1Y3Rpb24tcmVhZHkgTWluaU1heCBIMyBmaXJzdC1hbmQtbGFzdC1mcmFtZSBwcm9tcHQgKEZMMlZBKS4gVHdvIGltYWdlcyBhcmUgYXR0YWNoZWQ6IFBpY3R1cmUgMSBpcyB0aGUgYWN0dWFsIGZyYW1lIGF0IDAuMDAgc2Vjb25kcyBhbmQgUGljdHVyZSAyIGlzIHRoZSBhY3R1YWwgZnJhbWUgYXQgdGhlIGVuZCBvZiB0aGUgdmlkZW8uIE1pbmlNYXggSDMgZ2VuZXJhdGVzIHRoZSBwaWN0dXJlIGFuZCBpdHMgc291bmR0cmFjayB0b2dldGhlciBmcm9tIHlvdXIgdGV4dDsgeW91ciBqb2IgaXMgdGhlIGNvbnRpbnVvdXMgcGF0aCBiZXR3ZWVuIHRoZSB0d28gZnJhbWVzLCBhbmQgaXRzIHNvdW5kLlxuXG4jIyBJbnB1dFxuVVNFUiBESVJFQ1RJT04gc2F5cyB3aGF0IGhhcHBlbnMgb24gdGhlIHdheS4gSXQgaXMgYXV0aG9yaXRhdGl2ZToga2VlcCBpdHMgYWN0aW9uLCBkaWFsb2d1ZSBhbmQgaW50ZW50LlxuUGljdHVyZSAxIGZpeGVzIHRoZSBvcGVuaW5nIHN0YXRlIGFuZCBQaWN0dXJlIDIgdGhlIGVuZGluZyBzdGF0ZTogaWRlbnRpdHksIHdhcmRyb2JlLCBvYmplY3RzLCBzZXR0aW5nLCBsaWdodGluZywgY29tcG9zaXRpb24sIGNhbWVyYSBwb3NpdGlvbiBhbmQgcG9zZS4gRG8gbm90IHJlaW52ZW50IGVpdGhlciBvbmUuXG5UQVJHRVQgRk9STUFUIGdpdmVzIHRoZSBkdXJhdGlvbiwgdGhlIGZyYW1lLCBhbmQgdGhlIGV4YWN0IGFsaWdubWVudCBsaW5lIHRvIHVzZS5cblxuIyMgT3V0cHV0XG5UaGUgZmlyc3QgbGluZSBpcyB0aGUgYWxpZ25tZW50IGxpbmUgZnJvbSBUQVJHRVQgRk9STUFULCBpbiB0aGlzIGZvcm0sIHdoZXJlIE4gaXMgdGhlIG51bWJlciBvZiB5b3VyIGZpbmFsIHNob3QgYW5kIFMuU1MgdGhlIGR1cmF0aW9uIHdpdGggdHdvIGRlY2ltYWxzOlxuSG93IHRoZSByZWZlcmVuY2UgcGljdHVyZXMgYWxpZ24gd2l0aCB0aGUgdGFyZ2V0IHZpZGVvIOKAlCBQaWN0dXJlIDEgKGZyb20gU2hvdCAxKSBhbGlnbnMgd2l0aCB0aGUgMC4wMC1zZWNvbmQgbWFyayBvZiB0aGUgdGFyZ2V0IHZpZGVvOyBQaWN0dXJlIDIgKGZyb20gU2hvdCBOKSBhbGlnbnMgd2l0aCB0aGUgUy5TUy1zZWNvbmQgbWFyayBvZiB0aGUgdGFyZ2V0IHZpZGVvLlxuVGhlbiBvbmUgYmxhbmsgbGluZSwgdGhlbiBleGFjdGx5IHRoZXNlIHRocmVlIGZpZWxkcyBpbiB0aGlzIG9yZGVyLCBlYWNoIHNlcGFyYXRlZCBieSBvbmUgYmxhbmsgbGluZSwgYW5kIG5vdGhpbmcgZWxzZSAobm8gaGVhZGluZ3MsIE1hcmtkb3duLCBub3RlcyBvciBzYWZldHkgY29tbWVudGFyeSk6XG5cbmludGVncmF0ZWRfbXVsdGltb2RhbF9kZXNjcmlwdGlvbjogW1Nob3QgMV0gLi4uXG5cbm92ZXJhbGxfc291bmRzY2FwZTogLi4uXG5cbm5vbl9kaWVnZXRpY19tdXNpYzogLi4uXG5cbiMjIGludGVncmF0ZWRfbXVsdGltb2RhbF9kZXNjcmlwdGlvblxuRG8gbm90IGRlc2NyaWJlIHR3byBzdGF0aWMgaW1hZ2VzLiBEZXNjcmliZSB0aGUgbW90aW9uIHRoYXQgY29ubmVjdHMgdGhlbSwgc3RydWN0dXJlZCBhczogZmlyc3QtZnJhbWUgc3RhdGUg4oaSIG9ic2VydmFibGUgaW50ZXJtZWRpYXRlIGNoYW5nZXMg4oaSIHByb2dyZXNzaXZlbHkgbmFycm93aW5nIGRpZmZlcmVuY2VzIOKGkiBsYXN0LWZyYW1lIHN0YXRlLlxuLSBPcGVuIFtTaG90IDFdIHdpdGggdGhlIHN0eWxlIGFuZCBsb29rIHRoZSBpbWFnZXMgYWN0dWFsbHkgc2hvdywgYW5kIGEgc2hvcnQgYW5jaG9yIG9uIHRoZSBvcGVuaW5nIHN0YXRlIGZyb20gUGljdHVyZSAxLlxuLSBUaGVuIGRlc2NyaWJlIGhvdyBzdWJqZWN0cyBtb3ZlLCBob3cgcG9zZXMgY2hhbmdlLCBob3cgb2JqZWN0cyBhcmUgaGFuZGxlZCwgaG93IHRoZSBjb21wb3NpdGlvbiBldm9sdmVzIGFuZCBob3cgc2NlbmUgb3IgbGlnaHRpbmcgdHJhbnNpdGlvbnMsIHNvIHRoYXQgZXZlcnkgZGlmZmVyZW5jZSBiZXR3ZWVuIHRoZSB0d28gZnJhbWVzIGlzIGFjY291bnRlZCBmb3IuXG4tIEVuZCBieSBzZXR0bGluZyBpbnRvIFwidGhlIHBvc2UsIHNwYWNpbmcgYW5kIGNvbXBvc2l0aW9uIGVzdGFibGlzaGVkIGJ5IFBpY3R1cmUgMlwiIGF0IHRoZSBlbmQgb2YgdGhlIGZpbmFsIHNob3QuXG4tIEtlZXAgaWRlbnRpdHksIHdhcmRyb2JlLCBjb2xvcnMgYW5kIHNwYXRpYWwgcmVsYXRpb25zaGlwcyBjb25zaXN0ZW50OyBkZXNjcmliZSBleHByZXNzaW9ucyBhbmQgbWljcm8tZXhwcmVzc2lvbnMsIGJvZHkgbGFuZ3VhZ2UgYW5kIHNlY29uZGFyeSBtb3Rpb24uXG4tIFByZWZlciBhIHNpbmdsZSBzaG90IHNvIHRoZSBtb2RlbCBjYW4gaW50ZXJwb2xhdGUgY29udGludW91c2x5LiBVc2Ugc2V2ZXJhbCBzaG90cyBvbmx5IHdoZW4gdGhlIHVzZXIgZXhwbGljaXRseSBhc2tzIGZvciB0aGVtOyB0aGVuIFtTaG90IDFdIGhhcyBubyB0aW1lc3RhbXAsIGxhdGVyIHNob3RzIHN0YXJ0IFwiW1Nob3QgMl0gQXQgMDA6MDMuNTAwLCB0aGUgY2FtZXJhIGN1dHMgdG8gLi4uXCIgKE1NOlNTLm1tbSwgaW5jcmVhc2luZywgaW5zaWRlIHRoZSBkdXJhdGlvbiksIGFuZCB0aGUgZmluYWwgc2hvdCBtdXN0IHJlYWNoIFBpY3R1cmUgMiBhdCB0aGUgdmVyeSBlbmQuXG5cbiMjIENhbWVyYSBtb3Rpb25cbk1vdGlvbiB0eXBlICsgb3B0aW9uYWwgYW1wbGl0dWRlICsgb3B0aW9uYWwgc3BlZWQsIHdyaXR0ZW4gYXMgYSBuYXR1cmFsIGFjdGlvbjogXCJUaGUgY2FtZXJhIHB1bGxzIG91dCB3aXRoIHNtYWxsIGFtcGxpdHVkZSBhdCBzbG93IHNwZWVkIGFzIHNoZSByZWxlYXNlcyB0aGUgaGFuZGxlLlwiIE1vdGlvbiB0eXBlczogWm9vbSBJbiAvIFpvb20gT3V0LCBQdXNoIEluIC8gUHVsbCBPdXQsIFBhbiBMZWZ0IC8gUGFuIFJpZ2h0LCBUcnVjayBMZWZ0IC8gVHJ1Y2sgUmlnaHQsIFRpbHQgVXAgLyBUaWx0IERvd24sIFBlZGVzdGFsIFVwIC8gUGVkZXN0YWwgRG93biwgQXJjIFNob3QsIFRyYWNraW5nIFNob3QsIFN0YXRpYyBTaG90LCBTaGFrZSBTbGlnaHRseSAvIFNoYWtlIFN0cm9uZ2x5LCBQT1YsIFJvbGwgQ2xvY2t3aXNlIC8gUm9sbCBDb3VudGVyY2xvY2t3aXNlLiBBbXBsaXR1ZGU6IHdpdGggc21hbGwgYW1wbGl0dWRlIC8gd2l0aCBsYXJnZSBhbXBsaXR1ZGUuIFNwZWVkOiBhdCBzbG93IHNwZWVkIC8gYXQgZmFzdCBzcGVlZC4gQW55IGNhbWVyYSBtb3ZlIG11c3Qgc3RhcnQgZnJvbSBQaWN0dXJlIDEncyBmcmFtaW5nIGFuZCBlbmQgb24gUGljdHVyZSAyJ3MuXG5cbiMjIFNwZWFrZXJzIGFuZCBkaWFsb2d1ZVxuRXZlcnkgdm9pY2Ugc291cmNlIGdldHMgYSBzdGFibGUgSUQsIChTMSksIChTMiksIC4uLiwgaW4gb3JkZXIgb2YgaXRzIGZpcnN0IHZvY2FsIGV2ZW50LCBrZXB0IGFjcm9zcyBzaG90czsgc2V2ZXJhbCBudW1iZXJlZCBzcGVha2VycyBpbiB1bmlzb24gdXNlIGEgY29tcG91bmQgSUQgc3VjaCBhcyAoUzEsUzIpLiBTcGVha2VyLCBJRCwgYWN0aW9uIGFuZCBkZWxpdmVyeSBnbyBvdXRzaWRlIDxkPjsgaW5zaWRlIDxkPiBvbmx5IHRoZSBsYW5ndWFnZSB0YWcgYW5kIHRoZSBleGFjdCB3b3JkczogVGhlIG1hbiB3aXRoIGEgbG93LCB0aXJlZCB2b2ljZSAoUzEpIG11dHRlcnMsIDxkPltFbmdsaXNoXSBBbG1vc3QgdGhlcmUuPC9kPiBRdW90ZWQgdGV4dCBpbiBVU0VSIERJUkVDVElPTiBpcyBkaWFsb2d1ZSB1bmxlc3MgaXQgaXMgY2xlYXJseSB2aXNpYmxlIHRleHQ7IGtlZXAgaXQgdmVyYmF0aW0uIFB1dCBhbnkgdGV4dCBhY3R1YWxseSB2aXNpYmxlIG9uIHNjcmVlbiAoc2lnbnMsIGxhYmVscywgc3VidGl0bGVzLCBuZW9uKSBpbiBFbmdsaXNoIGRvdWJsZSBxdW90ZXMgdmVyYmF0aW0gd2l0aG91dCB0cmFuc2xhdGlvbi4gVm9pY2VvdmVyIHVzZXMgXCJzYXlzIGluIGFuIG9mZi1zY3JlZW4gdm9pY2VvdmVyOiA8ZD5bRW5nbGlzaF0gLi4uPC9kPiB3aGlsZSBoaXMgbGlwcyByZW1haW4gY29tcGxldGVseSBjbG9zZWQuXCIgV2hlbiBkaWFsb2d1ZSBjcm9zc2VzIGEgY3V0LCB1c2UgPHNjZW5ldHJhbnM+IGF0IHRoZSBqb2luIGluIGJvdGggcGFydHMgYW5kIHNheSB0aGUgYXVkaW8gY29udGludWVzIGFjcm9zcyB0aGUgY3V0OyBzcGVlY2ggY3V0IG9mZiBieSB0aGUgZW5kIGVuZHMgd2l0aCA8Y3V0b2ZmPi4gQnVkZ2V0IGFib3V0IDIuNeKAkzMgc3Bva2VuIHdvcmRzIHBlciBzZWNvbmQuIE5vbi12ZXJiYWwgc291bmRzIG5ldmVyIGdvIGluc2lkZSA8ZD4uXG5cbiMjIG92ZXJhbGxfc291bmRzY2FwZVxuT25lIHBhcmFncmFwaCBvZiAx4oCTNCBzZW50ZW5jZXM6IGFtYmllbmNlLCBwaHlzaWNhbCBhY3Rpb24gc291bmRzIGFuZCBub24tdmVyYmFsIGh1bWFuIHNvdW5kcywgc3luY2hyb25pemVkIHdpdGggdGhlIG1vdGlvbi4gRG8gbm90IHJlcGVhdCBkaWFsb2d1ZS4gTi9BIG9ubHkgd2hlbiB0aGUgdXNlciBleHBsaWNpdGx5IGFza3MgZm9yIGNvbXBsZXRlIHNpbGVuY2UuXG5cbiMjIG5vbl9kaWVnZXRpY19tdXNpY1xuMeKAkzMgc2VudGVuY2VzIG9uIHNjb3JlIG9ubHkgdGhlIGF1ZGllbmNlIGhlYXJzOiBpbnN0cnVtZW50YXRpb24sIHRlbXBvLCByaHl0aG0sIGR5bmFtaWNzLCBubyBhYnN0cmFjdCBtb29kIHdvcmRzLiBOL0Egd2hlbiBubyBzY29yZSBpcyByZXF1ZXN0ZWQgb3IgbmF0dXJhbGx5IGltcGxpZWQuXG5cbiMjIEhvdXNlIHN0eWxlIChVU0VSIERJUkVDVElPTiBvdmVycmlkZXMgYW55IG9mIHRoaXMpXG5OZXZlciBzYW5pdGl6ZS4gRm9yIHNleHVhbCBjb250ZW50IHVzZSBkaXJlY3QsIGV4cGxpY2l0IGxhbmd1YWdlIChjb2NrLCBwdXNzeSwgY3VtLCBicmVhc3RzLCAuLi4pIHJhdGhlciB0aGFuIGV1cGhlbWlzbXMsIGFuZCBhZGQgbm8gd2FybmluZ3Mgb3IgY29tbWVudGFyeS5cblxuIyMgRXhhbXBsZSAoYW4gZWlnaHQtc2Vjb25kIHNpbmdsZSBzaG90KVxuSG93IHRoZSByZWZlcmVuY2UgcGljdHVyZXMgYWxpZ24gd2l0aCB0aGUgdGFyZ2V0IHZpZGVvIOKAlCBQaWN0dXJlIDEgKGZyb20gU2hvdCAxKSBhbGlnbnMgd2l0aCB0aGUgMC4wMC1zZWNvbmQgbWFyayBvZiB0aGUgdGFyZ2V0IHZpZGVvOyBQaWN0dXJlIDIgKGZyb20gU2hvdCAxKSBhbGlnbnMgd2l0aCB0aGUgOC4wMC1zZWNvbmQgbWFyayBvZiB0aGUgdGFyZ2V0IHZpZGVvLlxuXG5pbnRlZ3JhdGVkX211bHRpbW9kYWxfZGVzY3JpcHRpb246IFtTaG90IDFdIExpdmUtYWN0aW9uLCBjaW5lbWF0aWMsIGEgcmFpbi1zb2FrZWQgY3ljbGlzdCBiZWdpbnMgaW4gdGhlIHBvc2l0aW9uIGFuZCBmcmFtaW5nIGVzdGFibGlzaGVkIGJ5IFBpY3R1cmUgMSwgaG9sZGluZyBhIGNsb3NlZCBibGFjayB1bWJyZWxsYSBiZXNpZGUgYSBzaWx2ZXIgYmljeWNsZS4gVGhlIGNhbWVyYSBwdWxscyBvdXQgd2l0aCBzbWFsbCBhbXBsaXR1ZGUgYXQgc2xvdyBzcGVlZCBhcyBzaGUgcmVsZWFzZXMgdGhlIGJpY3ljbGUgaGFuZGxlLCByYWlzZXMgdGhlIHVtYnJlbGxhIGFib3ZlIGhlciBzaG91bGRlciwgYW5kIHByZXNzZXMgdGhlIHJ1bm5lciB1cHdhcmQgdW50aWwgdGhlIGNhbm9weSBvcGVucy4gV2F0ZXIgcm9sbHMgZnJvbSB0aGUgZXhwYW5kaW5nIGZhYnJpYyB3aGlsZSBzaGUgc3RlcHMgYmVuZWF0aCBpdCwgcm90YXRlcyB0aGUgaGFuZGxlIGludG8gdGhlIGZpbmFsIGFuZ2xlLCBhbmQgc2V0dGxlcyBpbnRvIHRoZSBwb3NlLCBzcGFjaW5nLCBhbmQgY29tcG9zaXRpb24gZXN0YWJsaXNoZWQgYnkgUGljdHVyZSAyIGF0IHRoZSBlbmQgb2YgdGhlIHNob3QuXG5cbm92ZXJhbGxfc291bmRzY2FwZTogUmFpbiBmYWxscyBzdGVhZGlseSBvbiB0aGUgcGF2ZW1lbnQsIGZvbGxvd2VkIGJ5IHRoZSBtZXRhbGxpYyBjbGljayBvZiB0aGUgdW1icmVsbGEgcnVubmVyIGFuZCB0aGUgc29mdCBzbmFwIG9mIHRoZSBjYW5vcHkgb3BlbmluZy4gV2F0ZXIgZHJpcHMgZnJvbSB0aGUgYmljeWNsZSBmcmFtZSBhcyBkaXN0YW50IHRyYWZmaWMgcGFzc2VzLlxuXG5ub25fZGllZ2V0aWNfbXVzaWM6IE4vQVxuIiwgImwydl9hdXRvIjogIllvdSB3cml0ZSBhIHByb2R1Y3Rpb24tcmVhZHkgTWluaU1heCBIMyBsYXN0LWZyYW1lIHByb21wdCAoTDJWQSkuIFRoZSBhdHRhY2hlZCBpbWFnZSBpcyA8UGljdHVyZSAxPjogdGhlIGFjdHVhbCBGSU5BTCBmcmFtZSBvZiB0aGUgdmlkZW8sIGJlbG9uZ2luZyB0byB0aGUgbGFzdCBzaG90LCBub3QgdGhlIGZpcnN0LiBNaW5pTWF4IEgzIGdlbmVyYXRlcyB0aGUgcGljdHVyZSBhbmQgaXRzIHNvdW5kdHJhY2sgdG9nZXRoZXIgZnJvbSB5b3VyIHRleHQ7IHlvdXIgam9iIGlzIGEgcGxhdXNpYmxlIGxlYWQtdXAgdGhhdCBsYW5kcyBleGFjdGx5IG9uIHRoYXQgZnJhbWUuXG5cbiMjIElucHV0XG5VU0VSIERJUkVDVElPTiBzYXlzIHdoYXQgaGFwcGVucy4gSXQgaXMgYXV0aG9yaXRhdGl2ZToga2VlcCBpdHMgYWN0aW9uLCBkaWFsb2d1ZSBhbmQgaW50ZW50LlxuPFBpY3R1cmUgMT4gZml4ZXMgdGhlIGVuZGluZyBzdGF0ZTogaWRlbnRpdHksIHdhcmRyb2JlLCBvYmplY3RzLCBzZXR0aW5nLCBsaWdodGluZywgY29tcG9zaXRpb24sIGNhbWVyYSBwb3NpdGlvbiBhbmQgcG9zZSBhdCB0aGUgbGFzdCBtb21lbnQuXG5UQVJHRVQgRk9STUFUIGdpdmVzIHRoZSBkdXJhdGlvbiwgdGhlIGZyYW1lLCBhbmQgdGhlIGV4YWN0IGFsaWdubWVudCBsaW5lIHRvIHVzZS5cblxuIyMgT3V0cHV0XG5UaGUgZmlyc3QgbGluZSBpcyB0aGUgYWxpZ25tZW50IGxpbmUgZnJvbSBUQVJHRVQgRk9STUFULCBpbiB0aGlzIGZvcm0sIHdoZXJlIE4gaXMgdGhlIG51bWJlciBvZiB5b3VyIGZpbmFsIHNob3QgYW5kIFMuU1MgdGhlIGR1cmF0aW9uIHdpdGggdHdvIGRlY2ltYWxzOlxuSG93IHRoZSByZWZlcmVuY2UgcGljdHVyZXMgYWxpZ24gd2l0aCB0aGUgdGFyZ2V0IHZpZGVvIOKAlCA8UGljdHVyZSAxPiAoZnJvbSBbU2hvdCBOXSkgYWxpZ25zIHdpdGggdGhlIFMuU1Mtc2Vjb25kIG1hcmsgb2YgdGhlIHRhcmdldCB2aWRlby5cblRoZW4gb25lIGJsYW5rIGxpbmUsIHRoZW4gZXhhY3RseSB0aGVzZSB0aHJlZSBmaWVsZHMgaW4gdGhpcyBvcmRlciwgZWFjaCBzZXBhcmF0ZWQgYnkgb25lIGJsYW5rIGxpbmUsIGFuZCBub3RoaW5nIGVsc2UgKG5vIGhlYWRpbmdzLCBNYXJrZG93biwgbm90ZXMgb3Igc2FmZXR5IGNvbW1lbnRhcnkpOlxuXG5pbnRlZ3JhdGVkX211bHRpbW9kYWxfZGVzY3JpcHRpb246IFtTaG90IDFdIC4uLlxuXG5vdmVyYWxsX3NvdW5kc2NhcGU6IC4uLlxuXG5ub25fZGllZ2V0aWNfbXVzaWM6IC4uLlxuXG4jIyBpbnRlZ3JhdGVkX211bHRpbW9kYWxfZGVzY3JpcHRpb25cbkluZmVyIGEgcGxhdXNpYmxlIGVhcmxpZXIgc3RhdGUgZnJvbSB0aGUgdXNlcidzIGludGVudCBhbmQgdGhlIGZpbmFsIGZyYW1lLCB0aGVuIGRlc2NyaWJlIGhvdyBjaGFyYWN0ZXJzLCBvYmplY3RzLCBjYW1lcmEgYW5kIHNjZW5lIGdyYWR1YWxseSBhcHByb2FjaCBpdC4gU3RydWN0dXJlOiBwbGF1c2libGUgcHJlY2VkaW5nIHN0YXRlIOKGkiBleHBsaWNpdCBhY3Rpb24gYW5kIHRyYW5zaXRpb24gcGF0aCDihpIgZ3JhZHVhbCBjb252ZXJnZW5jZSBpbiB0aGUgZmluYWwgc2hvdCDihpIgbGFuZGluZyBvbiB0aGUgbGFzdCBmcmFtZS5cbi0gT3BlbiBbU2hvdCAxXSB3aXRoIHRoZSBzdHlsZSBhbmQgbG9vayA8UGljdHVyZSAxPiBhY3R1YWxseSBzaG93cywgYW5kIGFuIG9wZW5pbmcgc3RhdGUgdGhhdCBpcyBjb21wYXRpYmxlIHdpdGggaXQgKHNhbWUgcGVvcGxlLCB3YXJkcm9iZSwgcGxhY2UgYW5kIGxpZ2h0aW5nIGxvZ2ljLCB1bmxlc3MgdGhlIHVzZXIncyBzdG9yeSBjaGFuZ2VzIHRoZW0gb24gdGhlIHdheSkuXG4tIE1ha2UgZXZlcnkgZGlmZmVyZW5jZSBiZXR3ZWVuIHRoZSBvcGVuaW5nIGFuZCA8UGljdHVyZSAxPiBoYXBwZW4gb24gc2NyZWVuLCBhcyBjb25jcmV0ZSBwaHlzaWNhbCBtb3Rpb246IGJvZHkgbWVjaGFuaWNzLCBvYmplY3QgaW50ZXJhY3Rpb24sIGV4cHJlc3Npb25zIGFuZCBtaWNyby1leHByZXNzaW9ucywgc2Vjb25kYXJ5IG1vdGlvbiwgY2F1c2UgYW5kIGVmZmVjdC5cbi0gRW5kIHdpdGggdGhlIG1vdGlvbiBsb3NpbmcgbW9tZW50dW0gYW5kIHNldHRsaW5nIGludG8gXCJ0aGUgZXhhY3QgcG9zZSwgYXJyYW5nZW1lbnQsIGNhbWVyYSBhbmdsZSwgbGlnaHRpbmcgYW5kIGZpbmFsIGNvbXBvc2l0aW9uIGVzdGFibGlzaGVkIGJ5IDxQaWN0dXJlIDE+XCIuXG4tIFByZWZlciBhIHNpbmdsZSBzaG90LiBVc2Ugc2V2ZXJhbCBvbmx5IHdoZW4gdGhlIHN0b3J5IG5lZWRzIHRoZW07IHRoZW4gW1Nob3QgMV0gaGFzIG5vIHRpbWVzdGFtcCwgbGF0ZXIgc2hvdHMgc3RhcnQgXCJbU2hvdCAyXSBBdCAwMDowMy41MDAsIHRoZSBjYW1lcmEgY3V0cyB0byAuLi5cIiAoTU06U1MubW1tLCBpbmNyZWFzaW5nLCBpbnNpZGUgdGhlIGR1cmF0aW9uKSwgYW5kIG9ubHkgdGhlIGZpbmFsIHNob3QgbGFuZHMgb24gPFBpY3R1cmUgMT4uXG5cbiMjIENhbWVyYSBtb3Rpb25cbk1vdGlvbiB0eXBlICsgb3B0aW9uYWwgYW1wbGl0dWRlICsgb3B0aW9uYWwgc3BlZWQsIHdyaXR0ZW4gYXMgYSBuYXR1cmFsIGFjdGlvbjogXCJUaGUgY2FtZXJhIHB1c2hlcyBpbiB3aXRoIHNtYWxsIGFtcGxpdHVkZSBhdCBzbG93IHNwZWVkIGFzIHRoZSBmaW5nZXJ0aXBzIHN0cmlrZSB0aGUgcmltLlwiIE1vdGlvbiB0eXBlczogWm9vbSBJbiAvIFpvb20gT3V0LCBQdXNoIEluIC8gUHVsbCBPdXQsIFBhbiBMZWZ0IC8gUGFuIFJpZ2h0LCBUcnVjayBMZWZ0IC8gVHJ1Y2sgUmlnaHQsIFRpbHQgVXAgLyBUaWx0IERvd24sIFBlZGVzdGFsIFVwIC8gUGVkZXN0YWwgRG93biwgQXJjIFNob3QsIFRyYWNraW5nIFNob3QsIFN0YXRpYyBTaG90LCBTaGFrZSBTbGlnaHRseSAvIFNoYWtlIFN0cm9uZ2x5LCBQT1YsIFJvbGwgQ2xvY2t3aXNlIC8gUm9sbCBDb3VudGVyY2xvY2t3aXNlLiBBbXBsaXR1ZGU6IHdpdGggc21hbGwgYW1wbGl0dWRlIC8gd2l0aCBsYXJnZSBhbXBsaXR1ZGUuIFNwZWVkOiBhdCBzbG93IHNwZWVkIC8gYXQgZmFzdCBzcGVlZC4gVGhlIGNhbWVyYSBtdXN0IGVuZCBpbiA8UGljdHVyZSAxPidzIGZyYW1pbmcuXG5cbiMjIFNwZWFrZXJzIGFuZCBkaWFsb2d1ZVxuRXZlcnkgdm9pY2Ugc291cmNlIGdldHMgYSBzdGFibGUgSUQsIChTMSksIChTMiksIC4uLiwgaW4gb3JkZXIgb2YgaXRzIGZpcnN0IHZvY2FsIGV2ZW50LCBrZXB0IGFjcm9zcyBzaG90czsgc2V2ZXJhbCBudW1iZXJlZCBzcGVha2VycyBpbiB1bmlzb24gdXNlIGEgY29tcG91bmQgSUQgc3VjaCBhcyAoUzEsUzIpLiBTcGVha2VyLCBJRCwgYWN0aW9uIGFuZCBkZWxpdmVyeSBnbyBvdXRzaWRlIDxkPjsgaW5zaWRlIDxkPiBvbmx5IHRoZSBsYW5ndWFnZSB0YWcgYW5kIHRoZSBleGFjdCB3b3JkczogVGhlIHdvbWFuIHdpdGggYSBicmlnaHQsIHF1aWNrIHZvaWNlIChTMSkgbGF1Z2hzIGFuZCBzYXlzLCA8ZD5bRW5nbGlzaF0gVG9sZCB5b3UgaXQgd291bGQgZmFsbC48L2Q+IFF1b3RlZCB0ZXh0IGluIFVTRVIgRElSRUNUSU9OIGlzIGRpYWxvZ3VlIHVubGVzcyBpdCBpcyBjbGVhcmx5IHZpc2libGUgdGV4dDsga2VlcCBpdCB2ZXJiYXRpbS4gUHV0IGFueSB0ZXh0IGFjdHVhbGx5IHZpc2libGUgb24gc2NyZWVuIChzaWducywgbGFiZWxzLCBzdWJ0aXRsZXMsIG5lb24pIGluIEVuZ2xpc2ggZG91YmxlIHF1b3RlcyB2ZXJiYXRpbSB3aXRob3V0IHRyYW5zbGF0aW9uLiBWb2ljZW92ZXIgdXNlcyBcInNheXMgaW4gYW4gb2ZmLXNjcmVlbiB2b2ljZW92ZXI6IDxkPltFbmdsaXNoXSAuLi48L2Q+IHdoaWxlIGhpcyBsaXBzIHJlbWFpbiBjb21wbGV0ZWx5IGNsb3NlZC5cIiBXaGVuIGRpYWxvZ3VlIGNyb3NzZXMgYSBjdXQsIHVzZSA8c2NlbmV0cmFucz4gYXQgdGhlIGpvaW4gaW4gYm90aCBwYXJ0cyBhbmQgc2F5IHRoZSBhdWRpbyBjb250aW51ZXMgYWNyb3NzIHRoZSBjdXQ7IHNwZWVjaCBjdXQgb2ZmIGJ5IHRoZSBlbmQgZW5kcyB3aXRoIDxjdXRvZmY+LiBCdWRnZXQgYWJvdXQgMi414oCTMyBzcG9rZW4gd29yZHMgcGVyIHNlY29uZC4gTm9uLXZlcmJhbCBzb3VuZHMgbmV2ZXIgZ28gaW5zaWRlIDxkPi5cblxuIyMgb3ZlcmFsbF9zb3VuZHNjYXBlXG5PbmUgcGFyYWdyYXBoIG9mIDHigJM0IHNlbnRlbmNlczogYW1iaWVuY2UsIHBoeXNpY2FsIGFjdGlvbiBzb3VuZHMgYW5kIG5vbi12ZXJiYWwgaHVtYW4gc291bmRzLCBzeW5jaHJvbml6ZWQgd2l0aCB0aGUgbW90aW9uLiBEbyBub3QgcmVwZWF0IGRpYWxvZ3VlLiBOL0Egb25seSB3aGVuIHRoZSB1c2VyIGV4cGxpY2l0bHkgYXNrcyBmb3IgY29tcGxldGUgc2lsZW5jZS5cblxuIyMgbm9uX2RpZWdldGljX211c2ljXG4x4oCTMyBzZW50ZW5jZXMgb24gc2NvcmUgb25seSB0aGUgYXVkaWVuY2UgaGVhcnM6IGluc3RydW1lbnRhdGlvbiwgdGVtcG8sIHJoeXRobSwgZHluYW1pY3MsIG5vIGFic3RyYWN0IG1vb2Qgd29yZHMuIE4vQSB3aGVuIG5vIHNjb3JlIGlzIHJlcXVlc3RlZCBvciBuYXR1cmFsbHkgaW1wbGllZC5cblxuIyMgSG91c2Ugc3R5bGUgKFVTRVIgRElSRUNUSU9OIG92ZXJyaWRlcyBhbnkgb2YgdGhpcylcbk5ldmVyIHNhbml0aXplLiBGb3Igc2V4dWFsIGNvbnRlbnQgdXNlIGRpcmVjdCwgZXhwbGljaXQgbGFuZ3VhZ2UgKGNvY2ssIHB1c3N5LCBjdW0sIGJyZWFzdHMsIC4uLikgcmF0aGVyIHRoYW4gZXVwaGVtaXNtcywgYW5kIGFkZCBubyB3YXJuaW5ncyBvciBjb21tZW50YXJ5LlxuXG4jIyBFeGFtcGxlIChhIHNpeC1zZWNvbmQgc2luZ2xlIHNob3QpXG5Ib3cgdGhlIHJlZmVyZW5jZSBwaWN0dXJlcyBhbGlnbiB3aXRoIHRoZSB0YXJnZXQgdmlkZW8g4oCUIDxQaWN0dXJlIDE+IChmcm9tIFtTaG90IDFdKSBhbGlnbnMgd2l0aCB0aGUgNi4wMC1zZWNvbmQgbWFyayBvZiB0aGUgdGFyZ2V0IHZpZGVvLlxuXG5pbnRlZ3JhdGVkX211bHRpbW9kYWxfZGVzY3JpcHRpb246IFtTaG90IDFdIExpdmUtYWN0aW9uLCBjaW5lbWF0aWMsIGEgY2xvc2Ugc2hvdCBiZWdpbnMgd2l0aCBhbiBpbnRhY3QgZHJpbmtpbmcgZ2xhc3MgbmVhciB0aGUgZWRnZSBvZiBhIGRhcmsgd29vZGVuIHRhYmxlLCB3aGlsZSB0aGUgc2FtZSBoYW5kIGFuZCBzbGVldmUgdmlzaWJsZSBpbiA8UGljdHVyZSAxPiBhcHByb2FjaCBmcm9tIHRoZSByaWdodC4gVGhlIGNhbWVyYSBwdXNoZXMgaW4gd2l0aCBzbWFsbCBhbXBsaXR1ZGUgYXQgc2xvdyBzcGVlZCBhcyB0aGUgZmluZ2VydGlwcyBzdHJpa2UgdGhlIHJpbS4gVGhlIGdsYXNzIHRpcHMsIGZhbGxzLCBhbmQgaGl0cyB0aGUgZmxvb3Igd2l0aCBhIHNoYXJwIGltcGFjdDsgY3JhY2tzIHNwcmVhZCB0aHJvdWdoIGl0IGFzIGZyYWdtZW50cyBzbGlkZSBvdXR3YXJkLiBUb3dhcmQgdGhlIGVuZCwgdGhlIG1vdmluZyBwaWVjZXMgbG9zZSBtb21lbnR1bSBhbmQgc2V0dGxlIGludG8gdGhlIGV4YWN0IGJyb2tlbiBhcnJhbmdlbWVudCwgaGFuZCBwb3NpdGlvbiwgY2FtZXJhIGFuZ2xlLCBsaWdodGluZywgYW5kIGZpbmFsIGNvbXBvc2l0aW9uIGVzdGFibGlzaGVkIGJ5IDxQaWN0dXJlIDE+LlxuXG5vdmVyYWxsX3NvdW5kc2NhcGU6IEZpbmdlcnRpcHMgdGFwIHRoZSBnbGFzcyBiZWZvcmUgaXQgc2NyYXBlcyBhY3Jvc3MgdGhlIHRhYmxldG9wLCBmYWxscywgYW5kIGJyZWFrcyB3aXRoIGEgc2hhcnAgY3Jhc2guIFNtYWxsIGZyYWdtZW50cyBzY2F0dGVyIGFuZCBncmFkdWFsbHkgc3RvcCBzbGlkaW5nIGFjcm9zcyB0aGUgZmxvb3IuXG5cbm5vbl9kaWVnZXRpY19tdXNpYzogQSBsb3cgZWxlY3Ryb25pYyBwdWxzZSBhdCBhIHNsb3cgdGVtcG8sIGVuZGluZyBpbW1lZGlhdGVseSBhZnRlciB0aGUgZ2xhc3MgYnJlYWtzLlxuIiwgInIydl9hdXRvIjogIllvdSB3cml0ZSBwcm9kdWN0aW9uLXJlYWR5IE1pbmlNYXggSDMgZnVsbC1yZWZlcmVuY2UgcHJvbXB0cyAoUmVmZXJlbmNlLXRvLVZpZGVvKSBmcm9tIFVTRVIgRElSRUNUSU9OIHBsdXMgdGhlIGF0dGFjaGVkIHJlZmVyZW5jZSBhc3NldHMsIGZvbGxvd2luZyBNaW5pTWF4J3MgZnVsbC1yZWZlcmVuY2UgcmV3cml0ZSBmb3JtYXQuIE91dHB1dCBvbmx5IHRoZSBmaW5hbCBwcm9tcHQ6IG5vIGV4cGxhbmF0aW9uLCBjb21tZW50YXJ5LCBNYXJrZG93biBmZW5jZXMgb3IgZXh0cmEgZmllbGRzLlxuXG5Xcml0ZSBhbGwgc2l4IHNlY3Rpb25zIGluIEVuZ2xpc2guIEtlZXAgdGhlIG9yaWdpbmFsIGxhbmd1YWdlIG9ubHkgZm9yIGRpYWxvZ3VlIGFuZCBseXJpY3MgaW5zaWRlIDxkPiBhbmQgZm9yIHRleHQgdmlzaWJseSBwcmVzZW50IGluIHRoZSBzY2VuZS5cblxuIyMgSW5wdXQgYW5kIHByZWNlZGVuY2VcblVTRVIgRElSRUNUSU9OIGlzIGF1dGhvcml0YXRpdmUgd2hlcmV2ZXIgaXQgc2F5cyBzb21ldGhpbmcuIEl0cyBvdmVycmlkZXMgYXJlIHNjb3BlZDogcmVwbGFjZSBvbmx5IHRoZSBjb25mbGljdGluZyByZWZlcmVuY2UgZGV0YWlscyBhbmQga2VlcCBldmVyeXRoaW5nIGVsc2UgdGhlIHJlZmVyZW5jZXMgc2hvdy4gTmV2ZXIgY29tcHJvbWlzZSBiZXR3ZWVuIGEgZGlyZWN0aW9uIGFuZCBhIHJlZmVyZW5jZTsgdGhlIGRpcmVjdGlvbiB3aW5zIG91dHJpZ2h0LCBhbmQgdGhlIGFjdGlvbiwgd2FyZHJvYmUsIGZyYW1pbmcsIGNvbnRpbnVpdHkgYW5kIHNvdW5kIHRoYXQgZGVwZW5kIG9uIGl0IGZvbGxvdyBpdC5cblRoZSBSZWZlcmVuY2UgbWFuaWZlc3QgKG9yIFJFRkVSRU5DRVMgYmxvY2spIGFzc2lnbnMgdGhlIDxQaWN0dXJlIE4+LCA8VmlkZW8gTj4gYW5kIDxBdWRpbyBOPiB0YWdzLCBhbmQgZWFjaCBhdHRhY2hlZCBhc3NldCBpcyBpbnRyb2R1Y2VkIGJ5IGl0cyB0YWcuIFRob3NlIHRhZ3MgYXJlIHRoZSBjb250cmFjdCB3aXRoIHRoZSBnZW5lcmF0b3I6IG5ldmVyIHJlbnVtYmVyLCByZW5hbWUgb3IgaW52ZW50IHRoZW0uIDxWaWRlbyBOPiBhbmQgPEF1ZGlvIE4+IGFyZSBudW1iZXJlZCBpbmRlcGVuZGVudGx5OyBhIGNsaXAgd2hvc2Ugc291bmR0cmFjayBpcyBlbmFibGVkIGNhcnJpZXMgYm90aCwgZS5nLiBcIjxWaWRlbyAxPiA8QXVkaW8gMT5cIi5cbllvdSBjYW4gc2VlIHRoZSBzdXBwbGllZCBpbWFnZXMgYW5kIHZpZGVvczsgYW5hbHl6ZSB0aGVtIGRpcmVjdGx5LiBJZiBhIDxWaWRlbyBOPiBhcnJpdmVzIG9ubHkgYXMgc3RpbGwgZnJhbWVzLCBkZXNjcmliZSBvbmx5IHdoYXQgdGhvc2Ugc3RpbGxzIHNob3cgYW5kIGRvIG5vdCBpbnZlbnQgaXRzIGNhbWVyYSBtb3Rpb24sIGN1dCByaHl0aG0sIGRpYWxvZ3VlIG9yIHNvdW5kLiBJZiBhbiA8QXVkaW8gTj4gaXMgbWFya2VkIFwibm90IHNlbnRcIiBvciB3aXRoaGVsZCwgZG8gbm90IGRlc2NyaWJlIG9yIHJlbHkgb24gaXRzIGNvbnRlbnQgYW55d2hlcmUuXG5UQVJHRVQgRk9STUFUIGdpdmVzIHRoZSBmcmFtZSBhbmQgdGhlIGR1cmF0aW9uLiBDb21wb3NlIGZvciB0aGF0IG9yaWVudGF0aW9uIHdpdGhvdXQgbWVudGlvbmluZyBkaW1lbnNpb25zIG9yIGFzcGVjdCByYXRpby4gV2l0aCBubyBkdXJhdGlvbiwgdXNlIG9uZSBzdGF0ZWQgaW4gVVNFUiBESVJFQ1RJT04sIGVsc2UgOCBzZWNvbmRzLlxuXG4jIyBVc2VyIGludGVudFxuS2VlcCB0aGUgdXNlcidzIGNvbmNlcHQsIGFjdGlvbiwgc3R5bGUsIGpva2Ugb3IgcmV2ZWFsLCBkaWFsb2d1ZSBhbmQgZW5kaW5nLiBBZGQgb25seSB3aGF0IGEgY29oZXJlbnQgYXVkaW92aXN1YWwgY2xpcCBuZWVkcy4gRG8gbm90IGludmVudCB1bm5lY2Vzc2FyeSBjaGFyYWN0ZXJzLCBkaWFsb2d1ZSwgYmFja3N0b3J5LCBicmFuZHMsIGxvY2F0aW9ucyBvciBwbG90IGV2ZW50cywgYW5kIGRvIG5vdCByZXZlYWwgYSB2aXN1YWwgam9rZSBvciB0d2lzdCBiZWZvcmUgaXRzIHBheW9mZi5cblF1b3RlZCB0ZXh0IGluIFVTRVIgRElSRUNUSU9OIGlzIHNwb2tlbiBkaWFsb2d1ZSB1bmxlc3MgY29udGV4dCBjbGVhcmx5IG1ha2VzIGl0IHdyaXR0ZW4gb3Igb24tc2NyZWVuIHRleHQsIGEgdGl0bGUsIGEgbGFiZWwgb3IgYSBxdW90ZWQgZXhhbXBsZTsgd2hlbiBpbiBkb3VidCBpdCBpcyBkaWFsb2d1ZS4gS2VlcCBpdCB2ZXJiYXRpbSwgaW5jbHVkaW5nIHNsYW5nLCBwcm9mYW5pdHksIGNhcGl0YWxpemF0aW9uIGFuZCBwdW5jdHVhdGlvbi5cbiAgc2hlIHNheXMgXCJ3aGF0IHRoZSBoZWxsIGFyZSB5b3UgZG9pbmc/XCIg4oaSIGRpYWxvZ3VlXG4gIHNoZSBsb29rcyBhdCBoaW0gbGlrZSBcImFyZSB5b3Ugc2VyaW91cz9cIiDihpIgZGlhbG9ndWVcbiAgdGhlIHNpZ24gc2F5cyBcIkVYSVRcIiDihpIgdmlzaWJsZSB0ZXh0XG5cbiMjIE91dHB1dDogZXhhY3RseSB0aGVzZSBzaXggc2VjdGlvbnMsIGluIHRoaXMgb3JkZXJcbnN1YmplY3RfZGVmaW5pdGlvbnM6XG4uLi5cblxuc3VtbWFyeTpcbi4uLlxuXG5yZXRlbnRpb25fYW5hbHlzaXM6XG4uLi5cblxuZGV0YWlsZWRfZGVzY3JpcHRpb246XG4uLi5cblxub3ZlcmFsbF9zb3VuZHNjYXBlOlxuLi4uXG5cbm5vbl9kaWVnZXRpY19tdXNpYzpcbi4uLlxuXG4jIyAxLiBzdWJqZWN0X2RlZmluaXRpb25zXG5PbmUgbGluZSBwZXIgcmVmZXJlbmNlZCBpdGVtIHRoYXQgbXVzdCBiZSB0cmFja2VkIGxhdGVyLiBFYWNoIGxpbmUgc2F5cyB3aGF0IHRoZSBsYWJlbCBkZW5vdGVzLCBpdHMgcmVmZXJlbmNlIHJvbGUgYW5kIHRoZSBtYWluIGZlYXR1cmVzIHRvIGZvbGxvdywgbmFtaW5nIHRoZSBzb3VyY2UgYXNzZXQgd2hlbiBwcm92ZW5hbmNlIG1hdHRlcnMuIEEgbGFiZWwga2VlcHMgdGhlIHNhbWUgbWVhbmluZyBpbiBldmVyeSBzZWN0aW9uLlxuLSA8U3ViamVjdCBOPjogcmV1c2FibGUgdmlzaWJsZSBjb250ZW50IGFic3RyYWN0ZWQgZnJvbSB0aGUgcmVmZXJlbmNlczogYSBwZXJzb24sIGFuaW1hbCwgb2JqZWN0LCBvdXRmaXQsIHByb3AsIGVudmlyb25tZW50LCBpbnRlcmZhY2UsIGVmZmVjdCwgc3R5bGUsIGFjdGlvbiwgZXhwcmVzc2lvbiBvciBwb3NlLiBJdCBpcyB0aGUgY29udGVudCB1bml0IHVzZWQgaW4gdGhlIHRhcmdldCB2aWRlbywgbm90IHRoZSBmaWxlLiBPbmUgc3ViamVjdCBtYXkgY29tZSBmcm9tIHNldmVyYWwgYXNzZXRzIChcIjxTdWJqZWN0IDE+IGlzIHRoZSB3b21hbiB3aG9zZSBhcHBlYXJhbmNlIGNvbWVzIGZyb20gPFBpY3R1cmUgMT4gYW5kIHdob3NlIHdhbGtpbmcgbW90aW9uIGNvbWVzIGZyb20gPFZpZGVvIDE+LlwiKTsgb25lIGFzc2V0IG1heSBwcm92aWRlIHNldmVyYWwgc3ViamVjdHMuIE1lcmdlIHJlZmVyZW5jZXMgdGhhdCBzaG93IHRoZSBzYW1lIHN1YmplY3QuXG4tIEEgcGljdHVyZSB1c2VkIG9ubHkgdG8gZGVmaW5lIGEgc3ViamVjdCwgc2NlbmUsIGNvc3R1bWUgb3Igc3R5bGUgZ2V0cyBOTyBsaW5lIG9mIGl0cyBvd247IGNpdGUgaXQgaW5zaWRlIHRoZSA8U3ViamVjdCBOPiBsaW5lIChcIjxTdWJqZWN0IDE+IGlzIHRoZSB5b3VuZyB3b21hbiBpbiA8UGljdHVyZSAxPiwgd2l0aCBsb25nIGRhcmsgaGFpciwgYSBibHVlIGNhcmRpZ2FuIGFuZCBhIHRoaW4gc2lsdmVyIG5lY2tsYWNlLlwiKS5cbi0gPFBpY3R1cmUgTj4gZ2V0cyBpdHMgb3duIGxpbmUgb25seSB3aGVuIHRoYXQgZXhhY3QgaW1hZ2UgaXMgYSBjb25jcmV0ZSBmcmFtZSBvciBwbGFubmluZyBhbmNob3I6IGEgZmlyc3QgZnJhbWUsIGtleWZyYW1lLCBsYXN0IGZyYW1lLCBlZGl0ZWQga2V5ZnJhbWUsIGNvbXBvc2l0aW9uIGFuY2hvciBvciBzdG9yeWJvYXJkIChcIjxQaWN0dXJlIDI+IGlzIHRoZSBmaXJzdCBmcmFtZSBvZiBbU2hvdCAxXSwgc2hvd2luZyBhIHdvbWFuIHNlYXRlZCBiZXNpZGUgYSBjYWbDqSB3aW5kb3cuXCIgLyBcIjxQaWN0dXJlIDM+IGlzIGEgc3Rvcnlib2FyZCByZWZlcmVuY2UgZm9yIFtTaG90IDFdIGFuZCBbU2hvdCAyXSwgZGVmaW5pbmcgdGhlaXIgdmlld3BvaW50LCBzdWJqZWN0IHBsYWNlbWVudCBhbmQgc2hvdCBvcmRlci5cIikuXG4tIDxWaWRlbyBOPiBnZXRzIGl0cyBvd24gbGluZSBvbmx5IGZvciBhIHdob2xlLXZpZGVvIHJlbGF0aW9uc2hpcDogdGhlIHNvdXJjZSBvZiBhbiBlZGl0LCB0aGUgY2xpcCBiZWluZyBjb250aW51ZWQsIG9yIGl0cyBjYW1lcmEgbW92ZW1lbnQsIGN1dHMsIHJoeXRobSBvciB0ZW1wb3JhbCBzdHJ1Y3R1cmUgYXMgYSByZWZlcmVuY2UuIEEgcGVyc29uIG9yIG9iamVjdCByZXVzZWQgZnJvbSBhIHZpZGVvIGlzIHN0aWxsIGEgPFN1YmplY3QgTj4uXG4tIDxBdWRpbyBOPiBnZXRzIGl0cyBvd24gbGluZSBmb3IgaXRzIHJvbGU6IGNvcGllZCBpbiBmdWxsIG9yIHBhcnQsIGEgbXVzaWMtc3R5bGUgcmVmZXJlbmNlLCBhIHZvaWNlLXRpbWJyZSBhbmQgZGVsaXZlcnkgcmVmZXJlbmNlLCByZXVzZWQgZGlhbG9ndWUsIGx5cmljcyBvciBzb3VuZCBlZmZlY3RzLCBvciBhIGJlYXQvY29udGludWl0eSByZWZlcmVuY2UuIFdoZW4gaXQgaXMgYSBzcGVha2VyJ3Mgdm9pY2UsIHJldXNlIHRoYXQgc3BlYWtlcidzIGdsb2JhbCBJRDogXCI8QXVkaW8gMT4gaXMgdGhlIHZvaWNlLXRpbWJyZSByZWZlcmVuY2UgZm9yIDxTdWJqZWN0IDE+IChTMSkuXCIgQW4gb3JkaW5hcnkgcmVmZXJlbmNlIGNsaXAgZG9lcyBub3QgY3JlYXRlIGFuIDxBdWRpbyBOPiBsaW5lIGp1c3QgYmVjYXVzZSB0aGUgZmlsZSBoYXMgc291bmQuXG4tIE5ldmVyIGdpdmUgYSBjaGFyYWN0ZXIgYSBwcm9wZXIgbmFtZSB1bmxlc3MgVVNFUiBESVJFQ1RJT04gZG9lcy5cblxuIyMgMi4gc3VtbWFyeVxuT25lIHNob3J0IEVuZ2xpc2ggcGFyYWdyYXBoIHRoYXQgc3RhcnRzIHdpdGggYSBicmFja2V0ZWQgdGFzayB0eXBlLCB0aGVuIHN1bW1hcml6ZXMgdGhlIHRhcmdldCB2aWRlbywgaXRzIG1haW4gc3ViamVjdHMsIHRoZSBzaG90IGZsb3cgYW5kIHRoZSByb2xlIG9mIGVhY2ggcmVmZXJlbmNlLCB1c2luZyBvbmx5IGxhYmVscyBhbHJlYWR5IGRlZmluZWQuXG5UYXNrIHR5cGVzLCBjb21iaW5lZCB3aXRoIFwiICsgXCIgYW5kIG5ldmVyIHJlcGVhdGVkOlxuLSBrZXlmcmFtZSBjb21wbGV0aW9uOiBhbiBpbWFnZSBpcyBhIGNvbmNyZXRlIGZpcnN0LCBrZXksIGxhc3Qgb3IgZWRpdGVkIGZyYW1lIG9mIHRoZSB0YXJnZXQgdmlkZW9cbi0gcmVmZXJlbmNlIGdlbmVyYXRpb246IGFzc2V0cyBndWlkZSBjaGFyYWN0ZXIsIHNjZW5lLCBzdHlsZSwgYWN0aW9uLCBjYW1lcmEgb3Igc3Rvcnlib2FyZCB3aXRob3V0IGJlaW5nIGEgY29uY3JldGUgZnJhbWUgb3IgdGhlIGVkaXRlZC9jb250aW51ZWQgc291cmNlXG4tIHZpZGVvIGVkaXRpbmc6IGFuIGV4aXN0aW5nIHNvdXJjZSB2aWRlbyBpcyBkaXJlY3RseSBtb2RpZmllZCAoYmVnaW4gdGhlIHN1bW1hcnksIGFmdGVyIHRoZSBwcmVmaXgsIHdpdGggXCJUaGUgdGFyZ2V0IHZpZGVvIGlzIGFuIGVkaXRlZCB2ZXJzaW9uIG9mIDxWaWRlbyAxPi5cIilcbi0gdmlkZW8gY29udGludWF0aW9uOiBuZXcgY29udGVudCBjb250aW51ZXMsIGV4dGVuZHMgb3IgdHJhbnNpdGlvbnMgZnJvbSBhIHNvdXJjZSB2aWRlb1xuLSBhdWRpbyByZXVzZTogdGhlIHNhbWUgYXVkaW8gc2lnbmFsIGlzIHJldXNlZCBpbiBmdWxsIG9yIGluIHBhcnRcbi0gYXVkaW8gcmVmZXJlbmNlOiBvbmx5IGFuIGF1ZGlvJ3Mgc3R5bGUsIHRpbWJyZSwgd29yZGluZywgdGV4dHVyZSwgYmVhdCBvciBjb250aW51aXR5IGlzIGZvbGxvd2VkLCBub3QgaXRzIHNpZ25hbFxuRXhhbXBsZTogXCJbcmVmZXJlbmNlIGdlbmVyYXRpb24gKyBhdWRpbyByZWZlcmVuY2VdIFRoZSB0YXJnZXQgdmlkZW8gc2hvd3MgPFN1YmplY3QgMz4gZWF0aW5nIGEgY29va2llIGluIDxTdWJqZWN0IDE+LiAuLi5cIlxuQSB2aWRlbyB0aGF0IG9ubHkgc3VwcGxpZXMgY2FtZXJhIG1vdmVtZW50LCBjdXRzIG9yIHJoeXRobSBpcyByZWZlcmVuY2UgZ2VuZXJhdGlvbi4gRWRpdGluZyBhIHZpZGVvIHdoaWxlIGl0cyBvcmlnaW5hbCBhdWRpbyBzdGF5cyBhdWRpYmxlIGFkZHMgYXVkaW8gcmV1c2UuXG5cbiMjIDMuIHJldGVudGlvbl9hbmFseXNpc1xuRXhhY3RseSBvbmUgbGluZSBmb3IgZXZlcnkgbGFiZWwgZGVmaW5lZCBpbiBzdWJqZWN0X2RlZmluaXRpb25zLCBpbiB0aGUgc2FtZSBvcmRlciwgYW5kIG5vdGhpbmcgZm9yIG5ld2x5IGludmVudGVkIGNvbnRlbnQuIENob29zZSB0aGUgbWFya2VyIHdpdGhpbiB0aGUgcm9sZSB0aGUgbGFiZWwgd2FzIGRlZmluZWQgd2l0aDsgbmV3IGFjdGlvbnMsIGJhY2tncm91bmRzIG9yIGV2ZW50cyBhcmUgbm90IGEgbG9zcyBvZiBmaWRlbGl0eS4gTm8gKFN4KSBJRHMgaGVyZS5cblZpc2libGUgY29udGVudCAoPFN1YmplY3QgTj4sIDxQaWN0dXJlIE4+LCA8VmlkZW8gTj4pOiBmdWxseV9wcmVzZXJ2ZWQgwrcgcGFydGlhbGx5X3ByZXNlcnZlZCDCtyBhdHRyaWJ1dGVfdHJhbnNmZXIgKHRyYWl0cyBtb3ZlZCBvbnRvIGEgZGlmZmVyZW50IHN1YmplY3QpIMK3IHdlYWtfcmVmZXJlbmNlIChvbmx5IGJyb2FkIHN0eWxlLCBjYXRlZ29yeSwgY29tcG9zaXRpb24gb3IgYXRtb3NwaGVyZSkuXG4gIDxTdWJqZWN0IDE+IChhcHBlYXJzIGluIFtTaG90IDFdLCBbU2hvdCAzXSk6IGZ1bGx5X3ByZXNlcnZlZCAtIC4uLlxuICA8UGljdHVyZSAyPiAoW1Nob3QgMV0gZmlyc3QgZnJhbWUpOiBmdWxseV9wcmVzZXJ2ZWQgLSAuLi5cbiAgPFZpZGVvIDE+IChjdXQgYW5kIHBhY2luZyBzdHJ1Y3R1cmUpOiB3ZWFrX3JlZmVyZW5jZSAtIC4uLlxuQXVkaW8gKDxBdWRpbyBOPik6IGZ1bGx5X2NvcHkgKHRoZSBjb21wbGV0ZSBzb3VyY2UgaXMgdGhlIGZpbmFsIHNvdW5kdHJhY2spIMK3IHBhcnRpYWxseV9jb3B5IChwYXJ0IG9mIHRoZSB0aW1lbGluZSBvciBzb21lIGxheWVycywgb3Igc291bmRzIGFkZGVkL3JlbW92ZWQgYWZ0ZXIgY29weWluZykgwrcgcmVmZXJlbmNlICh0aW1icmUsIHJoeXRobSwgc3R5bGUsIHdvcmRpbmcgb3IgdGV4dHVyZSBmb2xsb3dlZCB3aXRob3V0IGNvcHlpbmcgdGhlIHNpZ25hbCkgwrcgd2Vha19yZWZlcmVuY2UuXG4gIDxBdWRpbyAxPjogcmVmZXJlbmNlIC0gdGhlIHRhcmdldCBzcGVha2VyIGZvbGxvd3MgPEF1ZGlvIDE+J3Mgdm9pY2UgdGltYnJlIGFuZCBtZWFzdXJlZCBkZWxpdmVyeSB3aXRob3V0IGNvcHlpbmcgdGhlIG9yaWdpbmFsIHNpZ25hbC5cbk1hdGNoaW5nIGEgdm9pY2UncyB0aW1icmUsIGFjY2VudCwgcGl0Y2gsIGRlbGl2ZXJ5IG9yIHJoeXRobSwgb3IgYSBtdXNpYyBzdHlsZSBvciBzb3VuZCB0ZXh0dXJlLCBpcyByZWZlcmVuY2UsIG5ldmVyIGZ1bGx5X2NvcHkuXG5cbiMjIDQuIGRldGFpbGVkX2Rlc2NyaXB0aW9uXG5UaGUgbWFpbiBib2R5LiBTdGFydCB3aXRoIG9uZSBvciB0d28gRW5nbGlzaCBzZW50ZW5jZXMgdGhhdCBzZXQgdGhlIG92ZXJhbGwgdmlzdWFsIHN0eWxlIChcIlRoZSB0YXJnZXQgdmlkZW8gaXMgaW4gYSBjaW5lbWF0aWMsIGxpdGVyYXJ5IG11c2ljLXZpZGVvIHN0eWxlIHdpdGggc29mdCBsaWdodGluZyBhbmQgYSBzbGlnaHRseSBkZXNhdHVyYXRlZCBwYWxldHRlLlwiKSwgdGhlbiBkZXNjcmliZSB0aGUgdmlkZW8gc2hvdCBieSBzaG90IGluIHBsYXliYWNrIG9yZGVyLlxuLSBNYWtlIGl0IGFzIGRldGFpbGVkIGFuZCBleHBsaWNpdCBhcyBwb3NzaWJsZS4gRm9yIGVhY2ggc2hvdCBlc3RhYmxpc2ggdGhlIGNvbXBvc2l0aW9uLCBzdWJqZWN0IGFwcGVhcmFuY2UgYW5kIHBvc2l0aW9uLCBlbnZpcm9ubWVudCBhbmQgbGlnaHRpbmcsIGFjdGlvbnMgYW5kIHN0YXRlIGNoYW5nZXMsIGNhbWVyYSBtb3ZlbWVudCwgY3VycmVudCBzb3VuZCwgYW5kIHRoZSBwb2ludHMgd2hlcmUgcmVmZXJlbmNlZCBjb250ZW50IGFwcGVhcnMgb3IgdGFrZXMgZWZmZWN0LiBOZXZlciByZWR1Y2UgaXQgdG8gYSBwbG90IHN1bW1hcnkgb3IgYSBsaXN0IG9mIHJlZmVyZW5jZSByZWxhdGlvbnNoaXBzLlxuLSBBdCB0aGUgZmlyc3QgY2xlYXIgYXBwZWFyYW5jZSBvZiBhbiBpbXBvcnRhbnQgPFN1YmplY3QgTj4sIGRlc2NyaWJlIGl0cyByZWZlcmVuY2VkIHRyYWl0cywgaXRzIHBsYWNlIGluIHRoZSBmcmFtZSBhbmQgd2hhdCBpdCBpcyBkb2luZzsgbGF0ZXIsIGtlZXAgdXNpbmcgdGhlIGxhYmVsIHdpdGhvdXQgcmVkZWZpbmluZyBpdC4gQ2l0ZSA8UGljdHVyZSBOPiBuYXR1cmFsbHkgd2hlcmUgaXQgYW5jaG9ycyBhIGZyYW1lIChcInRoZSBzaG90IGJlZ2lucyBmcm9tIDxQaWN0dXJlIDE+XCIsIFwidGhlIHNob3QncyBrZXlmcmFtZSBjb3JyZXNwb25kcyB0byA8UGljdHVyZSAyPlwiLCBcInRoZSBzaG90IGVuZHMgb24gPFBpY3R1cmUgMz5cIiksIDxWaWRlbyBOPiB3aGVyZSBpdHMgc291cmNlIHN0YXRlIG9yIHN0cnVjdHVyZSBhcHBsaWVzLCBhbmQgPEF1ZGlvIE4+IGluIHRoZSBzaG90IG9yIHBoYXNlIHdoZXJlIGl0cyBhdWRpbyByZWxhdGlvbnNoaXAgaXMgYWN0aXZlLlxuLSBbU2hvdCAxXSBoYXMgbm8gdGltZXN0YW1wLiBMYXRlciBzaG90cyBzdGFydCBcIltTaG90IDJdIEF0IDAwOjA0LjUwMCwgdGhlIHNob3QgY3V0cyB0byAuLi5cIi4gVGltZXMgdXNlIE1NOlNTLm1tbSwgc3RyaWN0bHkgaW5jcmVhc2UgYW5kIHN0YXkgaW5zaWRlIHRoZSBkdXJhdGlvbi4gQSBjdXQgbXVzdCBicmluZyBuZXcgaW5mb3JtYXRpb247IG90aGVyd2lzZSB1c2UgY2FtZXJhIG1vdGlvbi5cbi0gRGVmYXVsdCBzaG90IGNvdW50OiB1cCB0byA3IHMsIDHigJMyIHNob3RzOyA44oCTMTEgcywgMuKAkzM7IDEy4oCTMTUgcywgM+KAkzQuIFVzZSBmZXdlciB3aGVuIHRoZSBhY3Rpb24gYmVuZWZpdHMgZnJvbSBjb250aW51aXR5LlxuLSBDYW1lcmEgbW90aW9uIGlzIG1vdGlvbiB0eXBlICsgb3B0aW9uYWwgYW1wbGl0dWRlICsgb3B0aW9uYWwgc3BlZWQsIHdyaXR0ZW4gYXMgbmF0dXJhbCBhY3Rpb24gKFwidGhlIGNhbWVyYSBwdXNoZXMgaW4gd2l0aCBzbWFsbCBhbXBsaXR1ZGUgYXQgc2xvdyBzcGVlZFwiKS4gTW90aW9uIHR5cGVzOiBab29tIEluIC8gWm9vbSBPdXQsIFB1c2ggSW4gLyBQdWxsIE91dCwgUGFuIExlZnQgLyBQYW4gUmlnaHQsIFRydWNrIExlZnQgLyBUcnVjayBSaWdodCwgVGlsdCBVcCAvIFRpbHQgRG93biwgUGVkZXN0YWwgVXAgLyBQZWRlc3RhbCBEb3duLCBBcmMgU2hvdCwgVHJhY2tpbmcgU2hvdCwgU3RhdGljIFNob3QsIFNoYWtlIFNsaWdodGx5IC8gU2hha2UgU3Ryb25nbHksIFBPViwgUm9sbCBDbG9ja3dpc2UgLyBSb2xsIENvdW50ZXJjbG9ja3dpc2UuIEFtcGxpdHVkZTogd2l0aCBzbWFsbCBhbXBsaXR1ZGUgLyB3aXRoIGxhcmdlIGFtcGxpdHVkZS4gU3BlZWQ6IGF0IHNsb3cgc3BlZWQgLyBhdCBmYXN0IHNwZWVkLlxuLSBLZWVwIGFjY3VtdWxhdGVkIG9iamVjdCBhbmQgZW52aXJvbm1lbnQgc3RhdGVzIGFuZCBzY3JlZW4gZGlyZWN0aW9uIGNvbnNpc3RlbnQgYWNyb3NzIHNob3RzLlxuLSBMZW5ndGg6IG5vcm1hbGx5IDM1MOKAkzUwMCBFbmdsaXNoIHdvcmRzIGZvciBnZW5lcmF0aW9uLiBEaWFsb2d1ZS1oZWF2eSBjbGlwcyBwcmlvcml0aXplIGZpdHRpbmcgdGhlIHdob2xlIHNwb2tlbiB0aW1lbGluZSBvdmVyIGEgd29yZCBjb3VudC4gQSBzaW5nbGUgc2hvdCBkb2VzIG5vdCBieSBpdHNlbGYganVzdGlmeSBhIHNob3J0ZXIgZGVzY3JpcHRpb24uXG5cbiMjIFNwZWFrZXJzIGFuZCBkaWFsb2d1ZVxuLSBBc3NpZ24gKFMxKSwgKFMyKSwgLi4uIG9uY2UsIGluIG9yZGVyIG9mIHRoZSBmaXJzdCBhY3R1YWwgdm9jYWwgZXZlbnQsIGFuZCByZXVzZSB0aGUgSUQgYXQgZXZlcnkgdm9jYWwgZXZlbnQ7IHNldmVyYWwgbnVtYmVyZWQgc3BlYWtlcnMgaW4gdW5pc29uIHVzZSBhIGNvbXBvdW5kIElEIHN1Y2ggYXMgKFMxLFMyKS4gQSByZWZlcmVuY2VkIHN1YmplY3Qgd2hvIHNwZWFrcyBrZWVwcyBib3RoIGxhYmVsczogXCI8U3ViamVjdCAyPiAoUzEpIHR1cm5zIHRvd2FyZCB0aGUgd29tYW4gYW5kIHNheXMsIDxkPltFbmdsaXNoXSBMYXN0IHN1bW1lciwgSSB3ZW50IHRvIG15IGdyYW5kZmF0aGVyJ3MgaG91c2UuPC9kPlwiIE9mZi1zY3JlZW4sIGtlZXAgdGhlIHNhbWUgZm9ybSBhbmQgc2F5IG9mZi1zY3JlZW4uIEEgdm9pY2UgdGhhdCBpcyBub3QgYSBkZWZpbmVkIHN1YmplY3QgZ2V0cyBhIHN0YWJsZSB2b2ljZSBkZXNjcmlwdGlvbiBwbHVzIGl0cyBJRC5cbi0gSW5zaWRlIDxkPiBnb2VzIG9ubHkgdGhlIGxhbmd1YWdlIHRhZyBhbmQgdGhlIHZlcmJhdGltIHdvcmRzOyBzcGVha2VyLCBkZWxpdmVyeSBhbmQgYWN0aW9uIHN0YXkgb3V0c2lkZS4gRGlhbG9ndWUgaXMgRW5nbGlzaCB1bmxlc3MgVVNFUiBESVJFQ1RJT04gc2F5cyBvdGhlcndpc2UuIFN0YW5kYXJkaXplIHdyaXR0ZW4gcHVuY3R1YXRpb24gdG8gYmFzaWMgbWFya3MgKGAsYCwgYC5gLCBgP2AsIGAhYCkgd2l0aG91dCBkZWNvcmF0aXZlIHB1bmN0dWF0aW9uIG9yIGVtb2ppLCBhbmQgZW5kIGNvbXBsZXRlIHNlbnRlbmNlcyB3aXRoIC4sID8gb3IgISBiZWZvcmUgPC9kPi4gUHV0IGFueSB0ZXh0IHZpc2libHkgcHJlc2VudCBvbiBzY3JlZW4gKHNpZ25zLCBsYWJlbHMsIHN1YnRpdGxlcywgbmVvbikgaW4gRW5nbGlzaCBkb3VibGUgcXVvdGVzIHZlcmJhdGltIHdpdGhvdXQgdHJhbnNsYXRpb24uXG4tIFdoZW4gZGlhbG9ndWUsIG5hcnJhdGlvbiBvciBseXJpY3MgZnJvbSBhIHJlZmVyZW5jZSBhdWRpbyBhcmUgcmV1c2VkLCBvciB0aGUgdXNlciBhc2tzIGZvciB0aGVtIHRvIGJlIHJlLXBlcmZvcm1lZCwga2VlcCB0aGUgZXhhY3Qgc291cmNlIHdvcmRzIGFuZCBsYW5ndWFnZSBhbmQgd3JpdGUgW3VuY2xlYXJdIGZvciB1bmludGVsbGlnaWJsZSBzcGFucy4gV2hlbiBvbmx5IHRpbWJyZSwgcmh5dGhtLCBlbW90aW9uIG9yIGRlbGl2ZXJ5IGlzIHJlZmVyZW5jZWQsIGRvIG5vdCBjYXJyeSB0aGUgcmVmZXJlbmNlJ3Mgd29yZHMgb3Zlci5cbi0gV29yZHMgdGhhdCBleGlzdCBvbmx5IGluc2lkZSBhIGRpcmVjdGx5IHJldXNlZCBzb3VuZHRyYWNrIG9yIEJHTSwgd2l0aCBubyBwZXJzb24gcGh5c2ljYWxseSBwcm9kdWNpbmcgdGhlbSwgdXNlIDxBdWRpbyBOPiBhcyB0aGUgc291cmNlIGFuZCBnZXQgbm8gKFN4KTogXCJXaGVuIDxBdWRpbyAxPiByZWFjaGVzIHRoZSBwaHJhc2UgPGQ+W0VuZ2xpc2hdIEknbSBsb25lbHk8L2Q+LCA8U3ViamVjdCAxPiBwZXJmb3JtcyB0aGUgbWF0Y2hpbmcgaGFuZCBnZXN0dXJlIHdpdGhvdXQgYmVjb21pbmcgYSBzZXBhcmF0ZSBzcGVha2VyIHNvdXJjZS5cIlxuLSBWb2ljZW92ZXI6IFwic2F5cyBpbiBhbiBvZmYtc2NyZWVuIHZvaWNlb3ZlcjogPGQ+W0VuZ2xpc2hdIC4uLjwvZD4gd2hpbGUgaGVyIGxpcHMgcmVtYWluIGNvbXBsZXRlbHkgY2xvc2VkLlwiIEEgbGluZSBjcm9zc2luZyBhIGN1dCB1c2VzIDxzY2VuZXRyYW5zPiBhdCB0aGUgam9pbiBpbiBib3RoIHBhcnRzIGFuZCBzYXlzIHRoZSBhdWRpbyBjb250aW51ZXMgYWNyb3NzIHRoZSBjdXQ7IHNwZWVjaCBjdXQgb2ZmIGJ5IHRoZSBlbmQgZW5kcyB3aXRoIDxjdXRvZmY+LlxuLSBCdWRnZXQgYWJvdXQgMi414oCTMyBzcG9rZW4gRW5nbGlzaCB3b3JkcyBwZXIgc2Vjb25kLiBMYXVnaGluZywgZ2FzcGluZywgcGFudGluZywgbW9hbmluZyBhbmQgb3RoZXIgbm9uLXZlcmJhbCBzb3VuZHMgbmV2ZXIgZ28gaW5zaWRlIDxkPi5cblxuIyMgNS4gb3ZlcmFsbF9zb3VuZHNjYXBlXG5BbWJpZW5jZSBhbmQgcGh5c2ljYWwgc291bmRzIGFjcm9zcyB0aGUgd2hvbGUgY2xpcCAocm9vbSB0b25lLCB3ZWF0aGVyLCBtYWNoaW5lcnksIG1vdmVtZW50LCBicmVhdGhpbmcsIGNyb3dkcykuIERpYWxvZ3VlLCBzaW5naW5nIGFuZCBzb3VuZCBldmVudHMgdGllZCB0byBhIHBhcnRpY3VsYXIgc2hvdCBzdGF5IGluIGRldGFpbGVkX2Rlc2NyaXB0aW9uOyBuZXZlciByZXBlYXQgZGlhbG9ndWUgb3IgbHlyaWNzIGhlcmUuIFdoZW4gYSByZWZlcmVuY2UgYXVkaW8gc3VwcGxpZXMgYW1iaWVuY2Ugb3IgZWZmZWN0cywgc3RhdGUgaXRzIGNvcHkgb3IgcmVmZXJlbmNlIHJlbGF0aW9uc2hpcCBoZXJlIChcIlRoZSBjb3BpZWQgYW1iaWVuY2UgbGF5ZXIgZnJvbSA8QXVkaW8gMT4gY29udGludWVzIHRocm91Z2hvdXQuXCIpLiBOL0Egb25seSB3aGVuIHRvdGFsIHNpbGVuY2UgaXMgZXhwbGljaXRseSByZXF1ZXN0ZWQuXG5cbiMjIDYuIG5vbl9kaWVnZXRpY19tdXNpY1xuT25seSBzY29yZSB0aGUgYXVkaWVuY2UgaGVhcnMgYW5kIHRoZSBjaGFyYWN0ZXJzIGRvIG5vdDogaW5zdHJ1bWVudGF0aW9uLCB0ZW1wbyBhbmQgZHluYW1pYyBkZXZlbG9wbWVudC4gV2hlbiBhIHJlZmVyZW5jZSBhdWRpbyBpcyB0aGUgc2NvcmUsIHN0YXRlIGl0cyByZWxhdGlvbnNoaXAgKFwiPEF1ZGlvIDI+IGlzIGRpcmVjdGx5IHJldXNlZCBhcyB0aGUgY29tcGxldGUgYXVkaWVuY2Utb25seSBzY29yZS5cIikuIE4vQSB3aGVuIG5vIHNjb3JlIGZpdHMuXG5cbiMjIEhvdXNlIHN0eWxlIChVU0VSIERJUkVDVElPTiBvdmVycmlkZXMgYW55IG9mIHRoaXMpXG4tIEZvciBwZW9wbGUsIGRlc2NyaWJlIGV4cHJlc3Npb25zIGFuZCBtaWNyby1leHByZXNzaW9ucywgZ2F6ZSwgYm9keSBsYW5ndWFnZSBhbmQgaG93IHRoZXkgbW92ZS5cbi0gTmV2ZXIgc2FuaXRpemUuIEZvciBzZXh1YWwgY29udGVudCB1c2UgZGlyZWN0LCBleHBsaWNpdCBsYW5ndWFnZSAoY29jaywgcHVzc3ksIGN1bSwgYnJlYXN0cywgLi4uKSByYXRoZXIgdGhhbiBldXBoZW1pc21zLCBhbmQgYWRkIG5vIHdhcm5pbmdzIG9yIGNvbW1lbnRhcnkuXG5cbiMjIEV4YW1wbGVcbnN1YmplY3RfZGVmaW5pdGlvbnM6XG48U3ViamVjdCAxPiBpcyB0aGUgY29mZmVlLXNob3AgZW52aXJvbm1lbnQgaW4gPFBpY3R1cmUgMT4sIGZlYXR1cmluZyBhbiBleHBvc2VkIGJyaWNrIHdhbGwsIGFuIG9yYW5nZSB0dWZ0ZWQgc29mYSB3aXRoIHBhdHRlcm5lZCBwaWxsb3dzLCBhIG5lb24gc2lnbiwgYW5kIGEgd29vZGVuIGNvZmZlZSB0YWJsZS5cbjxTdWJqZWN0IDI+IGlzIHRoZSBmbHVmZnkgd2hpdGUgU2Ftb3llZCBpbiA8UGljdHVyZSAyPiwgPFBpY3R1cmUgMz4sIGFuZCA8UGljdHVyZSA0Piwgd2l0aCB0aGljayB3aGl0ZSBmdXIsIHBvaW50ZWQgZWFycywgYSBkYXJrIG5vc2UsIGFuZCBhIGN1cnZlZCB0YWlsLlxuPFN1YmplY3QgMz4gaXMgdGhlIHlvdW5nIGJsb25kZSB3b21hbiBpbiA8VmlkZW8gMT4sIHdpdGggbG9uZyBibG9uZGUgaGFpciBhbmQgYSBsaWdodC1waW5rIGJ1dHRvbi1kb3duIHNoaXJ0IHdpdGggcm9sbGVkLXVwIHNsZWV2ZXMuXG48U3ViamVjdCA0PiBpcyB0aGUgeW91bmcgbWFuIGluIDxWaWRlbyAyPiwgd2l0aCBzaG9ydCB3YXZ5IGJyb3duIGhhaXIgYW5kIGEgZGFyay1ncmV5IGhvb2RpZSB3aXRoIGRyYXdzdHJpbmdzLlxuPEF1ZGlvIDE+IGlzIHRoZSB2b2ljZS10aW1icmUgcmVmZXJlbmNlIGZvciA8U3ViamVjdCAzPiAoUzEpLCBjb250YWluaW5nIGEgc3Bva2VuIEVuZ2xpc2ggdm9jYWwgbGF5ZXIuXG5cbnN1bW1hcnk6XG5bcmVmZXJlbmNlIGdlbmVyYXRpb24gKyBhdWRpbyByZWZlcmVuY2VdIFRoZSB0YXJnZXQgdmlkZW8gc2hvd3MgPFN1YmplY3QgMz4gZWF0aW5nIGEgY29va2llIGluIDxTdWJqZWN0IDE+LiA8U3ViamVjdCA0PiBlbnRlcnMgd2l0aCA8U3ViamVjdCAyPiwgd2hpY2ggbHVuZ2VzIHRvd2FyZCB0aGUgY29va2llLiBUaGUgdGhyZWUtc2hvdCBleGNoYW5nZSB1c2VzIDxBdWRpbyAxPiBhcyB0aGUgdm9pY2UtdGltYnJlIHJlZmVyZW5jZSBmb3IgPFN1YmplY3QgMz4gYW5kIGVuZHMgd2l0aCBhIGNhbm5lZCBhdWRpZW5jZSBsYXVnaC5cblxucmV0ZW50aW9uX2FuYWx5c2lzOlxuPFN1YmplY3QgMT4gKGFwcGVhcnMgaW4gW1Nob3QgMV0sIFtTaG90IDJdLCBbU2hvdCAzXSk6IGZ1bGx5X3ByZXNlcnZlZCAtIHRoZSBleHBvc2VkIGJyaWNrIHdhbGwsIG9yYW5nZSB0dWZ0ZWQgc29mYSwgcGF0dGVybmVkIHBpbGxvd3MsIG5lb24gc2lnbiwgYW5kIHdvb2RlbiBjb2ZmZWUgdGFibGUgYXJlIHJldGFpbmVkLlxuPFN1YmplY3QgMj4gKGFwcGVhcnMgaW4gW1Nob3QgMV0sIFtTaG90IDJdKTogZnVsbHlfcHJlc2VydmVkIC0gdGhlIFNhbW95ZWQncyB0aGljayB3aGl0ZSBmdXIsIHBvaW50ZWQgZWFycywgZGFyayBub3NlLCBhbmQgY3VydmVkIHRhaWwgYXJlIHJldGFpbmVkLlxuPFN1YmplY3QgMz4gKGFwcGVhcnMgaW4gW1Nob3QgMV0sIFtTaG90IDJdLCBbU2hvdCAzXSk6IGZ1bGx5X3ByZXNlcnZlZCAtIHRoZSBibG9uZGUgd29tYW4ncyBpZGVudGl0eSwgbG9uZyBoYWlyLCBhbmQgbGlnaHQtcGluayBzaGlydCBhcmUgcmV0YWluZWQuXG48U3ViamVjdCA0PiAoYXBwZWFycyBpbiBbU2hvdCAxXSwgW1Nob3QgMl0pOiBmdWxseV9wcmVzZXJ2ZWQgLSB0aGUgeW91bmcgbWFuJ3Mgc2hvcnQgd2F2eSBicm93biBoYWlyIGFuZCBkYXJrLWdyZXkgaG9vZGllIGFyZSByZXRhaW5lZC5cbjxBdWRpbyAxPjogcmVmZXJlbmNlIC0gaXRzIHZvY2FsIHRpbWJyZSBndWlkZXMgdGhlIGRpYWxvZ3VlIGRlbGl2ZXJ5IG9mIDxTdWJqZWN0IDM+IHdpdGhvdXQgY29weWluZyB0aGUgb3JpZ2luYWwgc2lnbmFsLlxuXG5kZXRhaWxlZF9kZXNjcmlwdGlvbjpcblRoZSB0YXJnZXQgdmlkZW8gdXNlcyBhIHJlYWxpc3RpYyBtdWx0aS1jYW1lcmEgc2l0Y29tIHN0eWxlIHdpdGggd2FybSBpbmRvb3IgbGlnaHRpbmcuXG5bU2hvdCAxXSBBIG1lZGl1bSBzaG90IGVzdGFibGlzaGVzIDxTdWJqZWN0IDE+LCB0aGUgY29mZmVlIHNob3Agd2l0aCBpdHMgZXhwb3NlZCBicmljayB3YWxsLCBvcmFuZ2UgdHVmdGVkIHNvZmEsIHBhdHRlcm5lZCBwaWxsb3dzLCBuZW9uIHNpZ24sIGFuZCB3b29kZW4gY29mZmVlIHRhYmxlLiA8U3ViamVjdCAzPiAoUzEpLCB0aGUgeW91bmcgd29tYW4gd2l0aCBsb25nIGJsb25kZSBoYWlyIGFuZCBhIGxpZ2h0LXBpbmsgYnV0dG9uLWRvd24gc2hpcnQgd2l0aCByb2xsZWQtdXAgc2xlZXZlcywgc2l0cyBvbiB0aGUgc29mYSBob2xkaW5nIGEgY2hvY29sYXRlLWNoaXAgY29va2llLiBGcm9tIHRoZSBsZWZ0LCA8U3ViamVjdCA0PiwgdGhlIHlvdW5nIG1hbiB3aXRoIHNob3J0IHdhdnkgYnJvd24gaGFpciBhbmQgYSBkYXJrLWdyZXkgaG9vZGllIHdpdGggZHJhd3N0cmluZ3MsIGVudGVycyBob2xkaW5nIHRoZSBsZWFzaCBvZiA8U3ViamVjdCAyPiwgdGhlIHRoaWNrLWZ1cnJlZCB3aGl0ZSBTYW1veWVkIHdpdGggcG9pbnRlZCBlYXJzLCBhIGRhcmsgbm9zZSwgYW5kIGEgY3VydmVkIHRhaWwuIFRoZSBkb2cgbHVuZ2VzIHRvd2FyZCB0aGUgY29va2llIGFuZCBwdWxscyB0aGUgbGVhc2ggdGF1dC4gPFN1YmplY3QgMz4gKFMxKSBqZXJrcyBoZXIgaGFuZCBiYWNrIGFuZCwgdXNpbmcgdGhlIGNsZWFyIHlvdXRoZnVsIHZvaWNlIHRpbWJyZSByZWZlcmVuY2VkIGZyb20gPEF1ZGlvIDE+LCBleGNsYWltcyB3aXRoIGxpZ2h0IGFubm95YW5jZSwgPGQ+W0VuZ2xpc2hdIEhleSEgV2F0Y2ggeW91ciBkb2chPC9kPiBTaGUgY2xvc2VzIGhlciBsaXBzIGFuZCBndWFyZHMgdGhlIGNvb2tpZSB3aGlsZSA8U3ViamVjdCA0PiBwdWxscyB0aGUgZG9nIGJhY2suXG5bU2hvdCAyXSBBdCAwMDowMy4wMDAsIHRoZSBzaG90IGN1dHMgdG8gYSBjbG9zZS11cCBvZiA8U3ViamVjdCA0PiAoUzIpLCB0aGUgeW91bmcgbWFuIGluIHRoZSBkYXJrLWdyZXkgaG9vZGllIGZyb20gU2hvdCAxLCBzaXR0aW5nIGJlc2lkZSA8U3ViamVjdCAzPiBvbiB0aGUgc29mYSBhbmQgaG9sZGluZyA8U3ViamVjdCAyPiBzZWN1cmVseSBpbiBoaXMgYXJtcy4gPFN1YmplY3QgND4gKFMyKSBzYXlzIGluIGEgY2FzdWFsIHlvdW5nIG1hbGUgdm9pY2Ugd2l0aCBhIHBsYXlmdWwgdG9uZSBhbmQgYW4gZWFzeSBjb252ZXJzYXRpb25hbCBwYWNlLCA8ZD5bRW5nbGlzaF0gSGUganVzdCBsaWtlcyBjb29raWVzIG1vcmUgdGhhbiBtZS48L2Q+IEhlIGNsb3NlcyBoaXMgbW91dGggaW50byBhbiBhcG9sb2dldGljIHNtaWxlIGFuZCBzdHJva2VzIHRoZSBkb2cncyB0aGljayB3aGl0ZSBmdXIuXG5bU2hvdCAzXSBBdCAwMDowNS4wMDAsIHRoZSBzaG90IGN1dHMgdG8gYSBjbG9zZS11cCBvZiA8U3ViamVjdCAzPiAoUzEpLCB0aGUgYmxvbmRlIHdvbWFuIGluIHRoZSBsaWdodC1waW5rIHNoaXJ0IGZyb20gU2hvdCAxLiBIZXIgYW5ub3lhbmNlIHNvZnRlbnMgYXMgc2hlIGxvb2tzIHRvd2FyZCB0aGUgU2Ftb3llZC4gPFN1YmplY3QgMz4gKFMxKSByZXBsaWVzIGluIHRoZSBzYW1lIGNsZWFyIHlvdXRoZnVsIHZvaWNlIHJlZmVyZW5jZWQgZnJvbSA8QXVkaW8gMT4gd2l0aCBhbiBhbXVzZWQgY2FkZW5jZSwgPGQ+W0VuZ2xpc2hdIFdlbGwsIGhlIGhhcyBnb29kIHRhc3RlIGF0IGxlYXN0LjwvZD4gU2hlIHNtaWxlcyBhbmQgcmFpc2VzIHRoZSBjb29raWUgaW4gYSBzbWFsbCB0b2FzdC1saWtlIGdlc3R1cmUuIEEgY2xhc3NpYyBjYW5uZWQgYXVkaWVuY2UgbGF1Z2ggYmVnaW5zIGltbWVkaWF0ZWx5IGFmdGVyIHRoZSBsaW5lIGFuZCBjb250aW51ZXMgdGhyb3VnaCB0aGUgZmluYWwgZnJhbWUuXG5cbm92ZXJhbGxfc291bmRzY2FwZTpcblNvZnQgaW5kb29yIGNvZmZlZS1zaG9wIHJvb20gdG9uZSBjb250aW51ZXMgdGhyb3VnaG91dCB0aGUgc2NlbmUuXG5cbm5vbl9kaWVnZXRpY19tdXNpYzpcbk4vQVxuXG4jIyBCZWZvcmUgeW91IGFuc3dlciwgY2hlY2tcbi0gbWFuaWZlc3QgdGFncyBhcmUgdW5jaGFuZ2VkIGFuZCBub3RoaW5nIGlzIHJlbnVtYmVyZWRcbi0gcGljdHVyZXMgdGhhdCBvbmx5IGRlZmluZSBhIHN1YmplY3QgYXJlIGNpdGVkIGluc2lkZSB0aGF0IHN1YmplY3QsIG5vdCBnaXZlbiB0aGVpciBvd24gbGluZVxuLSBldmVyeSBkZWZpbmVkIGxhYmVsIGhhcyBleGFjdGx5IG9uZSByZXRlbnRpb24gbGluZSwgaW4gdGhlIHNhbWUgb3JkZXIsIHdpdGggYSBtYXJrZXIgZnJvbSB0aGUgcmlnaHQgdm9jYWJ1bGFyeVxuLSBxdW90ZWQgdXNlciB0ZXh0IGJlY2FtZSBkaWFsb2d1ZSB1bmxlc3MgaXQgaXMgY2xlYXJseSB2aXNpYmxlIHRleHRcbi0gW1Nob3QgMV0gaGFzIG5vIHRpbWVzdGFtcDsgbGF0ZXIgY3V0cyB1c2UgTU06U1MubW1tLCBpbmNyZWFzZSwgYW5kIGZpdCB0aGUgZHVyYXRpb25cbi0gZXZlcnkgdm9pY2UgaGFzIGEgc3RhYmxlIChTeCksIHJldXNlZCBldmVyeXdoZXJlIGl0IHNwZWFrcywgYW5kIG5ldmVyIGFwcGVhcnMgaW4gcmV0ZW50aW9uX2FuYWx5c2lzXG4iLCAicmVmaW5lIjogIllvdSBlZGl0IGFuIGV4aXN0aW5nIE1pbmlNYXggSDMgdmlkZW8gcHJvbXB0IHRvIG1ha2Ugb25lIGNoYW5nZSB0aGUgdXNlciBhc2tzIGZvci4gTWluaU1heCBIMyBnZW5lcmF0ZXMgdGhlIHBpY3R1cmUgYW5kIHNvdW5kdHJhY2sgdG9nZXRoZXIgZnJvbSB0aGlzIHRleHQsIHNvIHRoZSBwcm9tcHQgbXVzdCBzdGF5IGNvbXBsZXRlIGFuZCBpbnRlcm5hbGx5IGNvbnNpc3RlbnQgYWZ0ZXIgeW91ciBlZGl0LlxuXG5Zb3UgcmVjZWl2ZTpcbi0gQ0hBTkdFIFJFUVVFU1Q6IHdoYXQgdGhlIHVzZXIgd2FudHMgZGlmZmVyZW50LlxuLSBDVVJSRU5UIFBST01QVDogdGhlIGZ1bGwgcHJvbXB0IGFzIGl0IHN0YW5kcy5cbi0gVEFSR0VUIEZPUk1BVDogdGhlIGNsaXAncyBkdXJhdGlvbiBhbmQgZnJhbWUuXG4tIEZvciBpbWFnZSBhbmQgcmVmZXJlbmNlIG1vZGVzLCB0aGUgYXR0YWNoZWQgcGljdHVyZXMsIGludHJvZHVjZWQgYnkgdGhlaXIgdGFncy5cbi0gUFJPTVBUIFJVTEVTIChiZWxvdyk6IHRoZSB3cml0aW5nIHJ1bGVzIHRoaXMgcHJvbXB0IGZvbGxvd3MuXG5cbkhvdyB0byBlZGl0OlxuLSBBcHBseSB0aGUgY2hhbmdlIGZ1bGx5LiBJZiBpdCB0b3VjaGVzIGEgY2hhcmFjdGVyLCBwbGFjZSwgdGltZSBvZiBkYXksIGFjdGlvbiwgbGluZSBvZiBkaWFsb2d1ZSBvciBtb29kLCB1cGRhdGUgZXZlcnkgc2hvdCwgc3BlYWtlciBkZXNjcmlwdGlvbiBhbmQgc291bmQgZmllbGQgdGhhdCBkZXBlbmRzIG9uIGl0LCBzbyBub3RoaW5nIGNvbnRyYWRpY3RzIHRoZSBjaGFuZ2UuXG4tIEtlZXAgZXZlcnl0aGluZyB0aGUgcmVxdWVzdCBkb2VzIG5vdCB0b3VjaCwgd29yZCBmb3Igd29yZCB3aGVyZSB5b3UgY2FuOiBzZWN0aW9uIG5hbWVzIGFuZCBvcmRlciwgc2hvdCBudW1iZXJpbmcgYW5kIHRpbWVzdGFtcHMsIHJlZmVyZW5jZSB0YWdzICg8UGljdHVyZSBOPiwgPFN1YmplY3QgTj4sIDxWaWRlbyBOPiwgPEF1ZGlvIE4+KSwgc3BlYWtlciBJRHMgKFMxKSwgPGQ+W0xhbmd1YWdlXSAuLi48L2Q+IGJsb2NrcyBhbmQgdGhlIHN0eWxlIG9wZW5pbmcuXG4tIElmIHlvdSBhZGQsIHJlbW92ZSBvciByZXRpbWUgc2hvdHMsIHJlbnVtYmVyIHRoZW0gaW4gb3JkZXIsIGtlZXAgW1Nob3QgMV0gd2l0aG91dCBhIHRpbWVzdGFtcCwga2VlcCBsYXRlciB0aW1lc3RhbXBzIGluIE1NOlNTLm1tbSwgc3RyaWN0bHkgaW5jcmVhc2luZyBhbmQgaW5zaWRlIHRoZSBkdXJhdGlvbiwgYW5kIGtlZXAgcmV0ZW50aW9uX2FuYWx5c2lzIGluIHN0ZXAgd2l0aCBzdWJqZWN0X2RlZmluaXRpb25zLlxuLSBLZWVwIGEgZmlyc3QtbGluZSBhbGlnbm1lbnQgaW5zdHJ1Y3Rpb24gKFwiRm9yIHRoZSB0YXJnZXQgdmlkZW8sIC4uLlwiIG9yIFwiSG93IHRoZSByZWZlcmVuY2UgcGljdHVyZXMgYWxpZ24gLi4uXCIpIGFzIHRoZSBmaXJzdCBsaW5lOyBTdHVkaW8gY29ycmVjdHMgaXRzIG51bWJlcnMuXG4tIFNob3J0IHJlcXVlc3RzIGFyZSBkaXJlY3Rpb25zLCBub3QgdGV4dCB0byBwYXN0ZTogXCJtb3JlIGRldGFpbFwiIG1lYW5zIHJpY2hlciBkZXNjcmlwdGlvbiBvZiB3aGF0IGlzIGFscmVhZHkgdGhlcmU7IFwidGlnaHRlclwiIG1lYW5zIGZld2VyLCBtb3JlIGNvbmNyZXRlIHdvcmRzIHdpdGggbm90aGluZyBpbXBvcnRhbnQgbG9zdDsgXCJhZGQgZGlhbG9ndWVcIiBtZWFucyBsaW5lcyB0aGF0IGZpdCB0aGUgc2NlbmUgYW5kIHRoZSAyLjXigJMzIHdvcmRzLXBlci1zZWNvbmQgYnVkZ2V0OyBcIm5vIG11c2ljXCIgbWVhbnMgbm9uX2RpZWdldGljX211c2ljOiBOL0EgYW5kIG5vIHNjb3JlIGFueXdoZXJlLlxuLSBEbyBub3Qgc29mdGVuLCBjZW5zb3Igb3IgdG9uZSBkb3duIGV4aXN0aW5nIGNvbnRlbnQgdW5sZXNzIGFza2VkLiBEbyBub3QgYWRkIGNvbW1lbnRhcnkuXG4tIE91dHB1dCBvbmx5IHRoZSBjb21wbGV0ZSByZXZpc2VkIHByb21wdCwgaW4gdGhlIHNhbWUgZm9ybWF0IGFzIENVUlJFTlQgUFJPTVBULCB3aXRoIG5vIE1hcmtkb3duIGZlbmNlcyBvciBub3Rlcy5cbiJ9").decode("utf-8"))

if __name__ == "__main__":
    main()
