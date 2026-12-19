"""Brew fast lyric timing - the small helper that runs on this PC.

Brew (the Windows app or cukees.com in a browser) hands a song and its lyrics to this helper over
http://127.0.0.1:47811, it times every word on the graphics card and hands the timings back.
Nothing leaves the PC. It starts with Windows, stays idle until Brew asks, and lets go of the
models again after ten quiet minutes.

On the owner's PC it also does what "web_runner.py" did (the Lyric Aligner queue on the website),
once the PC is connected from the Lyric Aligner page.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "1.0"
PORT = int(os.environ.get("BREW_FAST_PORT") or 47811)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("BREW_FAST_DATA") or os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "Brew", "FastLyrics")
PACK = os.environ.get("BREW_FAST_PACK") or os.path.join(DATA, "pack")
MAX_AUDIO = 400 * 1024 * 1024
IDLE_UNLOAD = 600          # seconds without a job before the models are let go
KEEP_DONE = 1800           # finished jobs are forgotten after this long

os.makedirs(DATA, exist_ok=True)
os.environ.setdefault("BREW_RUNNER_CONFIG", os.path.join(DATA, "runner.json"))
os.environ["BREW_RUNNER_NO_SWITCH"] = "1"
if os.path.isdir(os.path.join(PACK, "models")):    # the pack brings its models: never download at run time
    os.environ.setdefault("HF_HOME", os.path.join(PACK, "models", "hf"))
    os.environ.setdefault("TORCH_HOME", os.path.join(PACK, "models", "torch"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTHONUTF8", "1")
if HERE not in sys.path:
    sys.path.insert(0, HERE)

LOG = os.path.join(DATA, "log.txt")


class _Log:
    """pythonw has no window: everything printed goes to log.txt (kept under 1 MB)."""

    def __init__(self):
        self.lock = threading.Lock()

    def write(self, s):
        if not s:
            return 0
        with self.lock:
            try:
                if os.path.exists(LOG) and os.path.getsize(LOG) > 1_000_000:
                    os.replace(LOG, LOG + ".old")
                with open(LOG, "a", encoding="utf-8", errors="replace") as f:
                    f.write(s)
            except OSError:
                pass
        return len(s)

    def flush(self):
        pass

    def isatty(self):
        return False


if not os.environ.get("BREW_FAST_CONSOLE"):
    sys.stdout = sys.stderr = _Log()


def say(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


ORIGINS = re.compile(r"^https://(www\.)?cukees\.com$|^https://cukees-staging\.[a-z0-9-]+\.workers\.dev$")


def origin_ok(origin: str | None, strict: bool = False) -> bool:
    """Who may talk to the helper: Brew's own pages. 'null' is the Windows app playing local files
    (a page opened from disk); it may time songs but not change how this PC is connected."""
    if origin is None:
        return True                      # not a web page at all (a tool on this PC)
    if origin == "null":
        return not strict
    return bool(ORIGINS.match(origin))


# ---------------------------------------------------------------- the graphics card
_gpu = {"at": 0.0, "name": ""}


def gpu_name() -> str:
    if time.time() - _gpu["at"] > 300:
        _gpu["at"] = time.time()
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                                 timeout=8, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
            _gpu["name"] = out.strip().splitlines()[0].strip() if out.strip() else ""
        except Exception:
            _gpu["name"] = ""
    return _gpu["name"]


# ---------------------------------------------------------------- jobs
GPU = threading.Lock()                   # one song at a time on the card (local jobs and the website queue share it)
JOBS: dict[str, dict] = {}
QUEUE: list[str] = []
WAKE = threading.Condition()
STATE = {"last": time.time(), "loaded": False, "device": "", "runner": "off", "runnerMsg": ""}
_wr = None


def runner_mod():
    """web_runner.py holds the timing + the 'are the words really sung' check; it is used as it is."""
    global _wr
    if _wr is None:
        import web_runner as wr
        wr.OUT_DIR = os.path.join(DATA, "outputs")
        wr.say = say
        _orig = wr.align_checked

        def locked(*a, **k):
            with GPU:
                STATE["last"] = time.time()
                try:
                    return _orig(*a, **k)
                finally:
                    STATE["last"], STATE["loaded"] = time.time(), True
                    try:
                        from aligner.pipeline import get_char_model
                        STATE["device"] = str(get_char_model(log=lambda *_: None).device)
                    except Exception:
                        pass

        wr.align_checked = locked
        _wr = wr
    return _wr


def public(job: dict) -> dict:
    out = {k: job.get(k) for k in ("id", "status", "msg", "progress", "error", "took", "name")}
    out["ahead"] = QUEUE.index(job["id"]) if job["id"] in QUEUE else 0
    if job["status"] == "done":
        out["result"] = job.get("result")
    return out


def run_job(job: dict) -> None:
    wr = runner_mod()
    from aligner.export import build_json, build_lrc
    o = job["opts"]
    started = time.time()

    def log(msg: str) -> None:
        if job.get("cancel"):
            raise wr.Cancelled()
        low = msg.lower()
        p = next((v for k, v in wr.STEPS if low.startswith(k)), None)
        job["msg"] = msg
        if p is not None:
            job["progress"] = p
        say("  " + msg)

    label = f"{o.get('artist', '')} - {o.get('title', '')}".strip(" -") or job.get("name") or "song"
    say(f"Timing: {label}")
    res, chk = wr.align_checked(job["path"], o["lyrics"], isolate=o.get("isolate", True), skip_parentheses=bool(o.get("skipParens")),
                                log=log, check_opts=wr.load_cfg().get("check"))
    data = build_json(res.lines, include_sections=bool(o.get("sections")))
    job["took"] = round(time.time() - started, 1)
    lines = [{"text": ln.text, "words": [{"text": w.text, "start": round(w.start, 3), "end": round(w.end, 3), "score": round(float(w.score), 3)}
                                         for w in ln.words]} for ln in res.lines if ln.words]
    job["result"] = {"json": data, "lrc": build_lrc(res.lines, label), "lines": lines, "warnings": res.warnings, "check": chk,
                     "device": STATE["device"], "took": job["took"]}
    say(f"  Done in {job['took']:.0f} s - {len(data['words'])} words, {round(chk['heard'] * 100)}% heard -> {chk['grade'].upper()}")


def worker() -> None:
    while True:
        with WAKE:
            while not QUEUE:
                WAKE.wait(30)
                tidy()
            jid = QUEUE.pop(0)
        job = JOBS.get(jid)
        if not job or job.get("cancel"):
            drop_file(job)
            continue
        job.update(status="run", msg="Starting…", progress=.01)
        try:
            run_job(job)
            job.update(status="done", progress=1, msg="Done")
        except Exception as e:
            if e.__class__.__name__ == "Cancelled":
                job.update(status="cancelled", msg="Cancelled")
            else:
                traceback.print_exc()
                job.update(status="error", error=friendly(e))
        finally:
            job["finished"] = time.time()
            drop_file(job)


def friendly(e: Exception) -> str:
    s = str(e) or e.__class__.__name__
    if "out of memory" in s.lower():
        return "The graphics card ran out of memory. Close games or other heavy programs and try again."
    if isinstance(e, ImportError):
        return "Fast lyric timing isn't fully installed on this PC. Run 'Add fast lyric timing' from the Start menu again."
    return s[:300]


def drop_file(job: dict | None) -> None:
    if job and job.get("path"):
        try:
            os.remove(job["path"])
        except OSError:
            pass
        job["path"] = None


def tidy() -> None:
    now = time.time()
    for jid, j in list(JOBS.items()):
        if j.get("finished") and now - j["finished"] > KEEP_DONE:
            JOBS.pop(jid, None)
        elif j["status"] == "new" and now - j["created"] > 600:     # the song never arrived
            JOBS.pop(jid, None)
    if STATE["loaded"] and now - STATE["last"] > IDLE_UNLOAD and not QUEUE and GPU.acquire(blocking=False):
        try:                                                          # give the memory back to games
            import aligner.audio as au
            import aligner.pipeline as pl
            pl._char_model = None
            au._demucs = None
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            STATE["loaded"] = False
            say("Idle for ten minutes: models unloaded.")
        except Exception:
            traceback.print_exc()
        finally:
            GPU.release()


# ---------------------------------------------------------------- the owner's website queue (what web_runner.py did)
class _Stop(Exception):
    pass


def site_runner() -> None:
    wr = runner_mod()

    def no_terminal(cfg):
        STATE.update(runner="off", runnerMsg="The website no longer accepts this PC's code. Connect it again from the Lyric Aligner page.")
        try:
            cfg = wr.load_cfg()
            cfg.pop("token", None)
            wr.save_cfg(cfg)
        except Exception:
            pass
        raise _Stop()

    wr.ask_code = no_terminal
    wr.input = lambda *a, **k: (_ for _ in ()).throw(_Stop())      # nothing can be typed here
    wr.print = lambda *a, **k: say(" ".join(str(x) for x in a)) if a else None
    STATE.update(runner="on", runnerMsg="")
    say("Website queue: connected.")
    try:
        wr.main()
    except _Stop:
        pass
    except Exception:
        traceback.print_exc()
        STATE.update(runner="off", runnerMsg="The website queue stopped. It starts again with Windows.")
    else:
        STATE["runner"] = "off"


_runner_thread: threading.Thread | None = None


def start_site_runner() -> bool:
    global _runner_thread
    try:
        with open(os.environ["BREW_RUNNER_CONFIG"], encoding="utf-8") as f:
            if not json.load(f).get("token"):
                return False
    except (OSError, ValueError):
        return False
    if _runner_thread and _runner_thread.is_alive():
        return True
    _runner_thread = threading.Thread(target=site_runner, daemon=True)
    _runner_thread.start()
    return True


# ---------------------------------------------------------------- http
class H(BaseHTTPRequestHandler):
    server_version = "BrewFast/" + VERSION
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _cors(self):
        o = self.headers.get("Origin")
        if o is not None and origin_ok(o):
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Vary", "Origin")

    def send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def guard(self, strict: bool = False) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost"):                   # only ever reached as this PC
            self.send(403, {"error": "Not allowed"})
            return False
        if not origin_ok(self.headers.get("Origin"), strict):
            self.send(403, {"error": "Not allowed from this page"})
            return False
        return True

    def body(self, limit: int) -> bytes | None:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > limit:
            self.send(413 if n > limit else 400, {"error": "Too large" if n > limit else "Empty"})
            return None
        return self.rfile.read(n)

    def do_OPTIONS(self):
        self.send_response(204)
        o = self.headers.get("Origin")
        if o is not None and origin_ok(o):
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "content-type")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Vary", "Origin")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if not self.guard():
            return
        p = self.path.split("?")[0]
        if p == "/status":
            running = next((j for j in JOBS.values() if j["status"] == "run"), None)
            return self.send(200, {"app": "brew-fast", "version": VERSION, "gpu": gpu_name(), "device": STATE["device"],
                                   "loaded": STATE["loaded"], "busy": bool(running), "waiting": len(QUEUE),
                                   "runner": STATE["runner"], "runnerMsg": STATE["runnerMsg"], "pack": pack_info()})
        m = re.fullmatch(r"/jobs/([0-9a-f]{32})", p)
        if m and m.group(1) in JOBS:
            return self.send(200, public(JOBS[m.group(1)]))
        self.send(404, {"error": "Not found"})

    def do_POST(self):
        p = self.path.split("?")[0]
        if p == "/quit":                                             # the uninstaller, from this PC (never a web page)
            if self.headers.get("Origin") is not None or not self.guard():
                return self.send(403, {"error": "Not allowed"})
            self.send(200, {"ok": True})
            threading.Thread(target=lambda: (time.sleep(.3), os._exit(0)), daemon=True).start()
            return
        if p == "/connect":                                          # owner: the Lyric Aligner page connects this PC
            if not self.guard(strict=True) or self.headers.get("Origin") is None:
                return
            raw = self.body(4096)
            if raw is None:
                return
            try:
                b = json.loads(raw)
            except ValueError:
                return self.send(400, {"error": "Bad request"})
            code, site = str(b.get("code") or ""), self.headers.get("Origin")
            if not re.fullmatch(r"[A-Za-z0-9]{20,80}", code):
                return self.send(400, {"error": "That code doesn't look right"})
            wr = runner_mod()
            cfg = wr.load_cfg()
            cfg.update(token=code, site=site)
            wr.save_cfg(cfg)
            return self.send(200, {"ok": start_site_runner()})
        if p == "/jobs":
            if not self.guard():
                return
            raw = self.body(2_000_000)
            if raw is None:
                return
            try:
                b = json.loads(raw)
            except ValueError:
                return self.send(400, {"error": "Bad request"})
            lyrics = str(b.get("lyrics") or "")
            if len(re.findall(r"[A-Za-z']+", lyrics)) < 3:
                return self.send(400, {"error": "This song has no lyrics to time yet. Add the words first."})
            if len(JOBS) > 400:
                return self.send(429, {"error": "Too many songs waiting. Let these finish first."})
            jid = uuid.uuid4().hex
            name = re.sub(r"[^\w .\-()]+", "_", str(b.get("name") or "song"))[:120]
            JOBS[jid] = {"id": jid, "status": "new", "msg": "Waiting for the song…", "progress": 0, "created": time.time(), "name": name,
                         "opts": {"lyrics": lyrics, "isolate": b.get("isolate", True) is not False, "skipParens": bool(b.get("skipParens")),
                                  "sections": bool(b.get("sections")), "title": str(b.get("title") or "")[:200], "artist": str(b.get("artist") or "")[:200]}}
            return self.send(200, {"id": jid})
        self.send(404, {"error": "Not found"})

    def do_PUT(self):
        if not self.guard():
            return
        m = re.fullmatch(r"/jobs/([0-9a-f]{32})/audio", self.path.split("?")[0])
        job = JOBS.get(m.group(1)) if m else None
        if not job or job["status"] != "new":
            return self.send(404, {"error": "Not found"})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_AUDIO:
            return self.send(413 if n > MAX_AUDIO else 400, {"error": "This file is too large to time." if n > MAX_AUDIO else "Empty"})
        ext = os.path.splitext(job["name"])[1].lower()
        ext = ext if re.fullmatch(r"\.[a-z0-9]{2,5}", ext or "") else ".mp3"
        fd, path = tempfile.mkstemp(prefix="brew_fast_", suffix=ext)
        try:
            with os.fdopen(fd, "wb") as f:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        raise OSError("cut off")
                    f.write(chunk)
                    left -= len(chunk)
        except OSError:
            try:
                os.remove(path)
            except OSError:
                pass
            return self.send(400, {"error": "The song didn't arrive completely. Try again."})
        job.update(path=path, status="wait", msg="Waiting…")
        with WAKE:
            QUEUE.append(job["id"])
            WAKE.notify()
        self.send(200, public(job))

    def do_DELETE(self):
        if not self.guard():
            return
        m = re.fullmatch(r"/jobs/([0-9a-f]{32})", self.path.split("?")[0])
        job = JOBS.get(m.group(1)) if m else None
        if not job:
            return self.send(404, {"error": "Not found"})
        job["cancel"] = True
        if job["id"] in QUEUE:
            QUEUE.remove(job["id"])
            job.update(status="cancelled", msg="Cancelled", finished=time.time())
            drop_file(job)
        elif job["status"] == "new":
            JOBS.pop(job["id"], None)
        self.send(200, {"ok": True})


_pack = None


def pack_info() -> str:
    global _pack
    if _pack is None:
        try:
            with open(os.path.join(PACK, "pack.json"), encoding="utf-8-sig") as f:
                _pack = str(json.load(f).get("pack") or "")
        except (OSError, ValueError):
            _pack = ""
    return _pack


def main() -> None:
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    except OSError:
        return                                                       # already running
    srv.daemon_threads = True
    say(f"Brew fast lyric timing {VERSION} is ready on this PC (pack {pack_info() or '?'}).")
    threading.Thread(target=worker, daemon=True).start()
    start_site_runner()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
