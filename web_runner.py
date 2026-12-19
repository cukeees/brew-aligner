"""Brew web runner: aligns the songs that are queued on cukees.com (Brew -> Lyric Aligner) on this PC.

The website can't run the AI models, so it keeps a queue. This script asks the website for the next job every
20 seconds, runs the normal Lyric Aligner pipeline on this PC's GPU (Demucs vocals -> wav2vec2 -> CTC alignment)
and sends the word timings back. When there's nothing to align, it finds covers on Genius for songs uploaded
without one, makes light 720p / 30 fps copies of music videos for phones and small "bass maps" for the phone's
glowing lyrics edge (with the ffmpeg that setup.bat installed).

Start it with "Start web runner.bat". Close the window (or press Ctrl+C) to stop it.
The first time it asks for the code from cukees.com -> Brew -> Lyric Aligner -> "Connect your PC".
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback

# Started with the wrong Python (e.g. web_runner.py double-clicked)? Switch to the LyricAligner's own one in .venv,
# which has numpy, torch and the rest. Without this, every job failed with "No module named 'numpy'".
def _own_python():
    here = os.path.dirname(os.path.abspath(__file__))
    for rel in (os.path.join(".venv", "Scripts", "python.exe"), os.path.join(".venv", "bin", "python")):
        exe = os.path.join(here, rel)
        if os.path.exists(exe):
            return exe
    return None


if __name__ == "__main__" and not os.environ.get("BREW_RUNNER_NO_SWITCH"):
    _exe = _own_python()
    if _exe and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(os.path.abspath(_exe)):
        print("Switching to the Lyric Aligner's own Python (.venv)...", flush=True)
        sys.exit(subprocess.call([_exe, os.path.abspath(__file__)] + sys.argv[1:]))

try:
    import requests
    import numpy  # noqa: F401  (the aligner needs it - check now instead of failing every song)
except ImportError as _e:
    print()
    print(f"  Missing Python package: {_e.name}")
    print("  This has to run with the Lyric Aligner's own Python. Put web_runner.py and 'Start web runner.bat'")
    print("  in your LyricAligner folder (next to run_app.bat) and start the .bat. If that's already the case,")
    print("  run setup.bat once more.")
    print()
    input("  Press Enter to close.")
    sys.exit(1)

VERSION = "1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.environ.get("BREW_RUNNER_CONFIG") or os.path.join(HERE, "runner.json")
OUT_DIR = os.path.join(HERE, "outputs")
POLL, POLL_IDLE = 20, 45          # seconds between checks (slower after half an hour without work)
UA = f"BrewWebRunner/{VERSION}"


class Cancelled(Exception):
    pass


class SignedOut(Exception):
    pass


class NoLyrics(Exception):
    pass


def say(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def load_cfg() -> dict:
    try:
        with open(CONFIG, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_cfg(cfg: dict) -> None:
    with open(CONFIG, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def ask_code(cfg: dict) -> dict:
    print()
    print("  To connect this PC: open cukees.com -> Brew -> Lyric Aligner -> 'Connect your PC',")
    print("  copy the code it shows and paste it here (right-click pastes in this window).")
    print()
    while True:
        code = input("  Code: ").strip()
        if re.fullmatch(r"[A-Za-z0-9]{20,80}", code):
            break
        print("  That doesn't look like the code - it's one long line of letters and numbers.")
    cfg["token"] = code
    cfg.setdefault("site", "https://cukees.com")
    save_cfg(cfg)
    return cfg


class Site:
    def __init__(self, cfg: dict):
        self.base = str(cfg.get("site") or "https://cukees.com").rstrip("/")
        self.s = requests.Session()
        self.s.headers.update({"authorization": "Bearer " + cfg["token"], "user-agent": UA})

    def _check(self, r: requests.Response) -> requests.Response:
        if r.status_code in (401, 403):
            raise SignedOut()
        if r.status_code >= 400:
            try:
                msg = r.json().get("error")
            except ValueError:
                msg = None
            raise RuntimeError(msg or f"The website answered {r.status_code}")
        return r

    def get(self, path: str) -> dict:
        return self._check(self.s.get(self.base + path, timeout=30)).json()

    def post(self, path: str, obj: dict) -> dict:
        return self._check(self.s.post(self.base + path, json=obj, timeout=60)).json()

    def put_file(self, path: str, file_path: str, ctype: str) -> dict:
        with open(file_path, "rb") as f:
            r = self.s.put(self.base + path, data=f, timeout=600,
                           headers={"content-type": ctype, "content-length": str(os.path.getsize(file_path))})
        return self._check(r).json()

    def download(self, path: str, dest: str) -> None:
        with self.s.get(self.base + path, stream=True, timeout=60) as r:
            self._check(r)
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)


def safe_name(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", s).strip()[:150] or "song"


# ---------------------------------------------------------------- the "is it really sung?" check
# Forced alignment always places every word somewhere, even when the lyrics are wrong. So after aligning, every word
# is checked against the audio in three ways:
#   1. voice:    how loud the (isolated) vocals are at that word, against the song's loud vocal parts
#   2. presence: how sure the speech model is that SOMETHING is being said there (1 - "nothing" probability)
#   3. heard:    the model's own transcription of those frames (it doesn't see the lyrics) vs. the word's letters
# Thresholds can be changed in runner.json -> "check": {...}.
CHECK = {"silent_db": -30.0, "presence": 0.15, "heard": 0.5, "red_heard": 0.30, "green_heard": 0.55,
         "red_silent": 0.35, "yellow_silent": 0.12}


def check_sung(lines, flat, owner, starts, ends, lp, frame_dur, wav, cm, opts=None):
    import difflib
    import numpy as np
    c = dict(CHECK, **(opts or {}))
    lp = np.asarray(lp, dtype=np.float32)
    T = lp.shape[0]
    inv = {v: k for k, v in cm.vocab.items()}
    best = lp.argmax(axis=1)                                        # what the model hears, frame by frame
    nothing = np.exp(lp[:, cm.blank])                               # chance that nothing is said in that frame
    # vocal loudness per 20 ms frame, in dB against the song's loud vocal parts
    hop = max(1, int(round(frame_dur * 16000)))
    n = min(T, len(wav) // hop)
    rms = np.sqrt(np.mean(np.asarray(wav[: n * hop], dtype=np.float32).reshape(n, hop) ** 2, axis=1) + 1e-10) if n else np.zeros(1)
    loud = np.percentile(20 * np.log10(rms), 95) if n else 0.0
    owner = np.asarray(owner)

    def heard_text(f0, f1):
        out, prev = [], -1
        for k in best[max(0, f0):min(T, f1)]:
            if k != prev and k != cm.blank and k != cm.sep:
                out.append(inv.get(int(k), ""))
            prev = k
        return "".join(out)

    per = []
    for wi, w in enumerate(flat):
        idx = np.nonzero(owner == wi)[0]
        letters = "".join(ch for ch in w.spoken if ch in cm.vocab and ch not in (" ", "|"))
        if not len(idx) or not letters:
            per.append(None)
            continue
        f0, f1 = int(starts[idx[0]]), int(ends[idx[-1]])
        f1 = max(f1, f0 + 1)
        voice = 20 * np.log10(np.mean(rms[max(0, min(f0, n - 1)):max(1, min(f1, n))]) + 1e-10) - loud if n else 0.0
        pres = float(1 - np.mean(nothing[f0:f1]))
        got = heard_text(f0 - 4, f1 + 4)
        m = difflib.SequenceMatcher(None, letters, got)
        match = sum(b.size for b in m.get_matching_blocks()) / len(letters)
        silent = voice < c["silent_db"] or pres < c["presence"]
        per.append({"heard": match >= c["heard"], "silent": bool(silent), "len": len(letters), "match": match, "line": w.line})
    real = [p for p in per if p]
    counted = [p for p in real if p["len"] >= 3]                   # 1-2 letter words match by chance too often
    heard = sum(p["heard"] for p in counted) / max(1, len(counted))
    silent = sum(p["silent"] for p in real) / max(1, len(real))
    # lines that look wrong
    issues = []
    for li, ln in enumerate(lines):
        ws = [(w, per[i]) for i, w in enumerate(flat) if per[i] and w.line == li]
        if len(ws) < 3:
            continue
        cw = [p for w, p in ws if p["len"] >= 3]
        sil = sum(p["silent"] for w, p in ws) / len(ws)
        hf = sum(p["heard"] for p in cw) / len(cw) if cw else 1
        at = ws[0][0].start
        if sil > 0.6:
            issues.append({"t": round(at, 2), "text": ln.text, "why": "nothing is sung here"})
        elif len(cw) >= 2 and hf < 0.25:
            issues.append({"t": round(at, 2), "text": ln.text, "why": "these words aren't heard"})
    if heard < c["red_heard"] or silent > c["red_silent"]:
        grade = "red"
    elif heard < c["green_heard"] or silent > c["yellow_silent"] or issues:
        grade = "yellow"
    else:
        grade = "green"
    return {"grade": grade, "heard": round(heard, 3), "silent": round(silent, 3), "words": len(real), "issues": issues[:60]}


def align_checked(path, text, isolate, skip_parentheses, log, check_opts=None):
    """Like aligner.pipeline.align_song, plus the sung check (it needs the model output, so it's done here)."""
    from aligner.audio import isolate_vocals, load_audio, to_16k
    from aligner.ctc import forced_align
    from aligner.pipeline import Result, assign_times, build_tokens, find_warnings, get_char_model
    from aligner.text import parse_lyrics

    lines = parse_lyrics(text, skip_parentheses=skip_parentheses)
    cm = get_char_model(log=log)
    if isolate:
        vocals, sr = isolate_vocals(path, cm.device, log=log)
        wav = to_16k(vocals, sr)
    else:
        wav = load_audio(path, sr=16000, mono=True)
    duration = len(wav) / 16000
    log("Reading the vocals...")
    lp, frame_dur = cm.log_probs(wav)
    tokens, owner, flat = build_tokens(lines, cm.vocab, cm.sep)
    log(f"Aligning {len(flat)} words...")
    starts, ends, scores = forced_align(lp, tokens, blank=cm.blank)
    assign_times(flat, owner, starts, ends, scores, frame_dur, duration)
    log("Checking the words are really sung...")
    chk = check_sung(lines, flat, owner, starts, ends, lp, frame_dur, wav, cm, check_opts)
    return Result(lines=lines, duration=duration, warnings=find_warnings(flat)), chk


# ---------------------------------------------------------------- lyrics for "align everything" (strict matching)
_JUNK = re.compile(r"\b(lyrics?|official|audio|video|visuali[sz]er|remaster(ed)?|dev master|master|mastered|session|sessions|"
                   r"unreleased|leak(ed)?|snippet|og|cdq|hq|v\d+)\b", re.I)


def _words(s: str) -> set:
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    return set(re.findall(r"[a-z0-9]+", s))


def clean_title(t: str) -> str:
    t = re.sub(r"[\(\[][^\)\]]*[\)\]]", " ", str(t or ""))
    t = re.sub(r"\s(feat|ft)\.?\s.*$", " ", t, flags=re.I)
    return " ".join(_JUNK.sub(" ", re.sub(r"[_\-–—]+", " ", t)).split())


def main_artist(a: str) -> str:
    a = re.split(r"\s*(?:,|&|;|\sx\s|\bfeat\.?|\bft\.?|\bwith\b)\s*", str(a or ""), flags=re.I)[0].strip()
    return "" if re.search(r"unknown artist", a, re.I) else a


def strict_match(title_w: set, artist_w: set, got_title: str, got_artist: str) -> bool:
    """Every word of the (cleaned) title AND every word of the main artist must be there."""
    return bool(title_w) and bool(artist_w) and title_w <= _words(got_title) and artist_w <= _words(got_artist)


BROWSER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"}


def genius_song(title: str, artist: str):
    """The Genius song whose title AND main artist clearly match, or None."""
    t, a = clean_title(title), main_artist(artist)
    if not t or not a:
        return None
    tw, aw = _words(t), _words(a)
    try:
        r = requests.get("https://genius.com/api/search/song", params={"q": f"{t} {a}", "per_page": 5}, headers=BROWSER, timeout=20)
        if not r.ok:
            return None
        for sec in (r.json().get("response") or {}).get("sections") or []:
            for h in sec.get("hits") or []:
                x = h.get("result") or {}
                if x.get("url") and strict_match(tw, aw, x.get("title", ""), (x.get("primary_artist") or {}).get("name", "") + " " + x.get("artist_names", "")):
                    return x
    except Exception:
        pass
    return None


def find_lyrics(title: str, artist: str):
    """-> (text, source, url) or (None, reason, None). Genius first (from this PC it's rarely blocked), LRCLIB second."""
    t, a = clean_title(title), main_artist(artist)
    if not t or not a:
        return None, "the song needs a title and an artist to look its lyrics up", None
    tw, aw = _words(t), _words(a)
    x = genius_song(title, artist)
    if x and not x.get("instrumental"):
        try:
            from aligner.genius import fetch_genius
            _, text = fetch_genius(x["url"])
            if text.strip():
                return text, "Genius", x["url"]
        except Exception:
            pass
    try:
        r = requests.get("https://lrclib.net/api/search", params={"q": f"{t} {a}"}, headers={"User-Agent": UA}, timeout=20)
        for x in (r.json() if r.ok else []) or []:
            if not x.get("instrumental") and (x.get("plainLyrics") or "").strip() and strict_match(tw, aw, x.get("trackName", ""), x.get("artistName", "")):
                return x["plainLyrics"].strip(), "LRCLIB", "https://lrclib.net/"
    except Exception:
        pass
    return None, f"no lyrics found that clearly belong to \"{t}\" by {a}", None


# ---------------------------------------------------------------- covers from Genius (songs uploaded without one)
def cover_candidates(x: dict) -> list:
    """Every cover image Genius has for the song (song art, custom art, the album's cover), biggest size first."""
    urls = [x.get("song_art_image_url"), x.get("custom_song_art_image_url")]
    try:  # the full song record also has the album cover
        r = requests.get(f"https://genius.com/api/songs/{x['id']}", headers=BROWSER, timeout=20)
        if r.ok:
            song = (r.json().get("response") or {}).get("song") or {}
            urls += [song.get("song_art_image_url"), song.get("custom_song_art_image_url"), (song.get("album") or {}).get("cover_art_url")]
    except Exception:
        pass
    out = []
    for u in urls:
        if not u or re.search(r"default_cover|default_avatar|placeholder", u, re.I):
            continue
        # Genius links a resized copy ("…abc.300x300x1.jpg"); the copy without the size suffix is the original upload
        bare = re.sub(r"\.\d+x\d+x\d+(\.\w+)$", r"\1", u)
        for v in (bare, u):
            if v not in out:
                out.append(v)
    return out


def image_size(exe: str, path: str):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    p = subprocess.run([exe, "-hide_banner", "-i", path], capture_output=True, text=True, errors="ignore", creationflags=flags)
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", p.stderr)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def run_cover(site: Site, job: dict) -> None:
    """Cover art from Genius, as big as Genius has it: the original upload when there is one, kept untouched if it's
    a JPEG (otherwise a JPEG at the best quality). Only square-ish images (album covers), at least 300 px."""
    x = genius_song(job.get("title", ""), job.get("artist", ""))
    exe = ffmpeg_exe()
    if not x or not exe:
        site.post("/api/runner/cover", {"track": job["track"], "none": True})
        return
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with tempfile.TemporaryDirectory(prefix="brew_cover_") as tmp:
        best = None
        for i, u in enumerate(cover_candidates(x)):
            try:
                r = requests.get(u, headers=BROWSER, timeout=30)
                if not r.ok or len(r.content) < 2000:
                    continue
                path = os.path.join(tmp, f"c{i}")
                with open(path, "wb") as f:
                    f.write(r.content)
                w, h = image_size(exe, path)
                if min(w, h) < 300 or abs(w - h) > 0.1 * max(w, h):
                    continue
                if not best or w * h > best[1] * best[2]:
                    best = (path, w, h, r.content[:3] == b"\xff\xd8\xff", u)
            except Exception:
                continue
        if not best:
            site.post("/api/runner/cover", {"track": job["track"], "none": True})
            return
        src, w, h, is_jpeg, url = best
        full, thumb = os.path.join(tmp, "full.jpg"), os.path.join(tmp, "thumb.jpg")
        if is_jpeg and w <= 3000 and os.path.getsize(src) < 5.5e6:
            full = src  # the original file, not re-compressed
        else:
            vf = "scale='min(3000,iw)':-2:flags=lanczos"
            p = subprocess.run([exe, "-y", "-v", "error", "-i", src, "-vf", vf, "-frames:v", "1", "-q:v", "1", full], capture_output=True, creationflags=flags)
            if p.returncode != 0:
                raise RuntimeError("ffmpeg couldn't read the cover image")
        p = subprocess.run([exe, "-y", "-v", "error", "-i", src, "-vf", "scale=400:400:force_original_aspect_ratio=increase:flags=lanczos,crop=400:400",
                            "-frames:v", "1", "-q:v", "2", thumb], capture_output=True, creationflags=flags)
        if p.returncode != 0:
            raise RuntimeError("ffmpeg couldn't make the thumbnail")
        p = subprocess.run([exe, "-v", "error", "-i", src, "-vf", "scale=1:1:flags=area", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           capture_output=True, creationflags=flags)
        color = list(p.stdout[:3]) if len(p.stdout) >= 3 else None
        site.put_file(f"/api/runner/cover/{job['cover']}", full, "image/jpeg")
        site.put_file(f"/api/runner/cover/{job['cover']}.t", thumb, "image/jpeg")
    site.post("/api/runner/cover", {"track": job["track"], "cover": job["cover"], "color": color, "src": x.get("url", "")})
    say(f"Cover from Genius ({w}x{h}): {job.get('artist', '')} - {job.get('title', '')}")


# ---------------------------------------------------------------- align
STEPS = [("loading english speech model", .04), ("loading vocal separation", .08), ("isolating vocals", .12),
         ("reading the vocals", .55), ("aligning", .8), ("checking the words", .93)]


def run_align(site: Site, job: dict) -> None:
    from aligner.export import build_json, build_lrc, save_json

    t, o = job["track"], job.get("opts") or {}
    label = f"{t.get('artist', '')} - {t.get('title', '')}".strip(" -")
    say(f"Aligning: {label}")
    started = time.time()
    last = [0.0]

    def progress(msg: str, p: float, force: bool = False) -> None:
        if not force and time.time() - last[0] < 2:
            return
        last[0] = time.time()
        if site.post("/api/runner/progress", {"id": job["id"], "msg": msg, "progress": p}).get("cancelled"):
            raise Cancelled()

    def log(msg: str) -> None:
        say("  " + msg)
        low = msg.lower()
        p = next((v for k, v in STEPS if low.startswith(k)), None)
        progress(msg, p if p is not None else .1, force=p is not None)

    lyrics, src, src_url = o.get("lyrics", ""), "", ""
    if o.get("auto") and not lyrics.strip():  # "align everything": look the lyrics up, strictly
        progress("Looking for the lyrics…", .01, force=True)
        lyrics, src, src_url = find_lyrics(t.get("title", ""), t.get("artist", ""))
        if not lyrics:
            raise NoLyrics("No lyrics: " + src + " - paste them and align again")
        say(f"  Lyrics from {src}")
    ext = os.path.splitext(t.get("fileName") or "")[1].lower() or ".mp3"
    with tempfile.TemporaryDirectory(prefix="brew_align_") as tmp:
        path = os.path.join(tmp, "song" + (ext if len(ext) <= 6 else ".mp3"))
        progress("Downloading the song…", .02, force=True)
        site.download(job["url"], path)
        res, chk = align_checked(path, lyrics, isolate=o.get("isolate", True),
                                 skip_parentheses=bool(o.get("skipParens")), log=log, check_opts=load_cfg().get("check"))
    data = build_json(res.lines, include_sections=bool(o.get("sections")))
    lrc = build_lrc(res.lines, label)
    try:  # a copy on this PC too, like the local app
        os.makedirs(OUT_DIR, exist_ok=True)
        save_json(data, os.path.join(OUT_DIR, safe_name(label) + "-lyrics.json"))
    except OSError:
        pass
    took = time.time() - started
    site.post("/api/runner/done", {"id": job["id"], "json": data, "lrc": lrc, "warnings": res.warnings, "took": took,
                                   "check": chk, "lyrics": lyrics if o.get("auto") else "", "src": src, "srcUrl": src_url})
    say(f"  Done in {took:.0f} s - {len(data['words'])} words, {round(chk['heard'] * 100)}% heard, "
        f"{round(chk['silent'] * 100)}% in silence -> {chk['grade'].upper()}")


# ---------------------------------------------------------------- phone videos
def ffmpeg_exe() -> str | None:
    try:
        from aligner.audio import _ffmpeg_exe
        return _ffmpeg_exe()
    except Exception:
        import shutil
        return shutil.which("ffmpeg")


def video_info(exe: str, path: str) -> tuple[int, int, float, bool]:
    """width, height, fps, and whether every iPhone can play it as it is (H.264, 8-bit 4:2:0, in an MP4/MOV)."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    p = subprocess.run([exe, "-hide_banner", "-i", path], capture_output=True, text=True, errors="ignore", creationflags=flags)
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", p.stderr)
    f = re.search(r"([\d.]+) fps", p.stderr)
    v = re.search(r"Video: ([^\n]*)", p.stderr)
    line = v.group(1) if v else ""
    phone_ok = bool(re.search(r"Input #0, mov,mp4", p.stderr)) and line.startswith("h264") and re.search(r"\byuvj?420p(?!1)", line) is not None \
        and not re.search(r"\((High 4:4:4|High 10|High 4:2:2)", line)
    return (int(m.group(1)), int(m.group(2)), float(f.group(1)) if f else 30.0, phone_ok) if m else (0, 0, 0.0, False)


def run_video(site: Site, job: dict) -> None:
    exe = ffmpeg_exe()
    if not exe:
        site.post("/api/runner/done", {"id": job["id"], "error": "ffmpeg is missing - run setup.bat again"})
        return
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with tempfile.TemporaryDirectory(prefix="brew_video_") as tmp:
        src, out = os.path.join(tmp, "in.mp4"), os.path.join(tmp, "out.mp4")
        site.download(job["url"], src)
        w, h, fps, phone_ok = video_info(exe, src)
        size = os.path.getsize(src)
        if w and min(w, h) <= 720 and fps <= 31 and size < 60e6 and phone_ok:  # (a WebM / HEVC / 10-bit video gets a copy anyway)
            site.post("/api/runner/done", {"id": job["id"], "skip": True})
            say(f"Phone video: the original is light already ({w}x{h}, {fps:g} fps)")
            return
        say(f"Phone video: {w}x{h} {fps:g} fps, {size / 1e6:.0f} MB -> 720p 30 fps")
        for crf in (26, 30, 34):
            cmd = [exe, "-y", "-v", "error", "-i", src, "-an",
                   "-vf", "scale=w='min(1280,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,fps=30",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-maxrate", "2500k", "-bufsize", "5000k",
                   "-pix_fmt", "yuv420p", "-profile:v", "main", "-movflags", "+faststart", out]
            p = subprocess.run(cmd, capture_output=True, text=True, errors="ignore", creationflags=flags)
            if p.returncode != 0:
                raise RuntimeError("ffmpeg couldn't convert the video: " + (p.stderr.strip().splitlines() or ["?"])[-1])
            if os.path.getsize(out) < 95e6:
                break
        r = site.put_file(f"/api/runner/video/{job['video']}", out, "video/mp4")
        site.post("/api/runner/done", {"id": job["id"], "size": r.get("size", 0)})
        say(f"  Phone video ready: {os.path.getsize(out) / 1e6:.1f} MB")


# ---------------------------------------------------------------- bass maps (the phone's glowing edge on the lyrics)
def bass_map(samples, sr: int = 4000) -> bytes:
    """How hard the deep bass (under ~100 Hz) hits, 20 values per second, 0-255.
    Loudness is measured against the song's own loudest bass hits, so quiet and loud songs both light up."""
    import numpy as np
    x = np.asarray(samples, dtype=np.float32)
    if len(x) < sr:
        return b""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    spec[(f < 20) | (f > 100)] = 0                       # keep only 20-100 Hz
    low = np.fft.irfft(spec, len(x))
    hop = sr // 20
    n = len(low) // hop
    rms = np.sqrt(np.mean(low[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    top = np.percentile(db, 97)
    lvl = np.clip((db - (top - 9)) / 9, 0, 1)
    return (lvl * 255).round().astype(np.uint8).tobytes()


def run_bass(site: Site, job: dict) -> None:
    import base64
    import numpy as np
    exe = ffmpeg_exe()
    data = b""
    if exe:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        ext = os.path.splitext(job.get("fileName") or "")[1].lower() or ".mp3"
        with tempfile.TemporaryDirectory(prefix="brew_bass_") as tmp:
            path = os.path.join(tmp, "song" + (ext if len(ext) <= 6 else ".mp3"))
            site.download(job["url"], path)
            p = subprocess.run([exe, "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "1", "-ar", "4000", "-f", "f32le", "-"],
                               capture_output=True, creationflags=flags)
            if p.returncode == 0 and p.stdout:
                data = bass_map(np.frombuffer(p.stdout, dtype=np.float32))
    site.post("/api/runner/bass", {"track": job["track"], "d": base64.b64encode(data).decode()})


# ---------------------------------------------------------------- main loop
def main() -> None:
    once = "--once" in sys.argv          # tests: handle one job, then stop
    print(f"Brew web runner {VERSION} - aligns the songs queued on your website, on this PC.")
    cfg = load_cfg()
    if not cfg.get("token"):
        cfg = ask_code(cfg)
    site = Site(cfg)
    say(f"Connected to {site.base}. Waiting for songs... (close this window to stop)")
    idle_since, offline = time.time(), False
    while True:
        job = None
        try:
            vids = "1" if cfg.get("videos", True) else "0"
            job = site.get("/api/runner/next?videos=" + vids + "&bass=" + ("1" if cfg.get("bass", True) else "0") + "&covers=" + ("1" if cfg.get("covers", True) else "0")).get("job")
            if offline:
                say("Back online.")
                offline = False
            if not job:
                if once:
                    return
                time.sleep(POLL if time.time() - idle_since < 1800 else POLL_IDLE)
                continue
            idle_since = time.time()
            {"align": run_align, "video": run_video, "bass": run_bass, "cover": run_cover}[job["kind"]](site, job)
        except SignedOut:
            say("The website doesn't accept this PC's code anymore (it was replaced or removed).")
            cfg = ask_code(load_cfg())
            site = Site(cfg)
            continue
        except Cancelled:
            say("  Cancelled on the website.")
        except KeyboardInterrupt:
            if job and job.get("id"):
                try:
                    site.post("/api/runner/done", {"id": job["id"], "error": "Stopped on the PC - press Align again"})
                except Exception:
                    pass
            say("Stopped.")
            return
        except requests.RequestException:
            if not offline:
                say("Can't reach the website right now - trying again in a minute.")
                offline = True
            time.sleep(60)
            continue
        except ImportError as e:  # a problem on this PC, not with the song: put the job back and stop
            if job and job.get("id") and job.get("kind") == "align":
                try:
                    site.post("/api/runner/done", {"id": job["id"], "error": "retry:" + str(e)})
                except Exception:
                    pass
            say(f"Problem on this PC: {e}")
            say("The song goes back in the queue. Fix it (run setup.bat again?), then start the runner again.")
            input("Press Enter to close.")
            return
        except Exception as e:  # the job failed: tell the website, keep going
            if isinstance(e, NoLyrics):
                say("  " + str(e))
            else:
                traceback.print_exc()
            try:
                if job and job.get("id"):
                    site.post("/api/runner/done", {"id": job["id"], "error": str(e) or e.__class__.__name__})
                elif job and job.get("kind") == "bass":  # don't try this song again and again
                    site.post("/api/runner/bass", {"track": job["track"], "d": ""})
                elif job and job.get("kind") == "cover":
                    site.post("/api/runner/cover", {"track": job["track"], "none": True})
            except Exception:
                pass
        if once:
            return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
