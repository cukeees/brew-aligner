"""Fetch lyrics from a Genius song page you give it."""
from __future__ import annotations

import re
import time

import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
}


class GeniusError(Exception):
    pass


def parse_genius_html(html: str) -> tuple[str, str]:
    """Return (title, lyrics_text) from a Genius song page's HTML."""
    soup = BeautifulSoup(html, "html.parser")
    containers = soup.select('div[data-lyrics-container="true"]')
    if not containers:
        raise GeniusError("Couldn't find lyrics on that page. Paste them in instead.")
    parts = []
    for c in containers:
        for junk in c.select('[data-exclude-from-selection="true"]'):
            junk.decompose()
        for br in c.find_all("br"):
            br.replace_with("\n")
        parts.append(c.get_text())
    text = "\n".join(parts)
    lines = [ln.strip() for ln in text.split("\n")]
    # Older page layouts put "N Contributors ... Lyrics" on the first line
    while lines and (not lines[0] or re.search(r"Contributors?.*Lyrics$", lines[0])):
        lines.pop(0)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    text = re.sub(r"\d*Embed$", "", text).strip()

    title = ""
    og = soup.find("meta", attrs={"property": "og:title"})
    if og and og.get("content"):
        title = og["content"]
    elif soup.title:
        title = soup.title.get_text()
    title = re.sub(r"\s*(Lyrics)?\s*\|\s*Genius.*$", "", title).strip()
    return title, text


class GeniusBlocked(GeniusError):
    pass


def fetch_genius(url: str) -> tuple[str, str]:
    url = url.strip()
    if not re.match(r"^https?://(www\.)?genius\.com/", url):
        raise GeniusError("That doesn't look like a genius.com song link.")
    r = None
    for attempt in range(2):                      # one retry: 429 is often a short rate limit
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
        except requests.RequestException as e:
            raise GeniusError(f"Couldn't reach Genius: {e}") from e
        if r.status_code != 429:
            break
        time.sleep(3)
    if r.status_code in (403, 429):
        raise GeniusBlocked("Genius blocked the request right now.")
    if r.status_code != 200:
        raise GeniusError(f"Genius returned HTTP {r.status_code}.")
    return parse_genius_html(r.text)


# ---- backup source: LRCLIB (free, open lyrics database with a public API) ----

LRCLIB_HEADERS = {"User-Agent": "LyricAligner/1.0 (personal lyric alignment tool)"}
_JUNK = re.compile(r"\b(lyrics?|official|audio|video|visuali[sz]er|remaster(ed)?|dev master|"
                   r"master|mastered|session|sessions|unreleased|leak(ed)?|v\d+)\b", re.I)


def query_from_genius_url(url: str) -> str:
    """'https://genius.com/Juice-wrld-lucid-dreams-lyrics' -> 'Juice wrld lucid dreams'."""
    slug = url.rstrip("/").rsplit("/", 1)[-1]
    slug = re.sub(r"-lyrics$", "", slug, flags=re.I)
    return slug.replace("-", " ").strip()


def query_from_filename(name: str) -> str:
    """'Believe (Dev Master) - Juice WRLD.wav' -> 'Believe Juice WRLD'."""
    name = re.sub(r"\.(mp3|wav|flac|m4a|ogg)$", "", name, flags=re.I)
    name = re.sub(r"[\(\[][^\)\]]*[\)\]]", " ", name)        # drop (Dev Master), [Remaster]...
    name = re.sub(r"[_\-–—]+", " ", name)
    name = _JUNK.sub(" ", name)
    return " ".join(name.split())


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def fetch_lrclib(query: str) -> tuple[str, str]:
    """Search LRCLIB and return (title, plain lyrics) of the best match."""
    if not query.strip():
        raise GeniusError("Nothing to search for.")
    try:
        r = requests.get("https://lrclib.net/api/search", params={"q": query},
                         headers=LRCLIB_HEADERS, timeout=20)
    except requests.RequestException as e:
        raise GeniusError(f"Couldn't reach the backup lyrics site: {e}") from e
    if r.status_code != 200:
        raise GeniusError(f"Backup lyrics site returned HTTP {r.status_code}.")
    try:
        results = r.json()
    except ValueError:
        raise GeniusError("Backup lyrics site sent something unexpected.")
    want = _words(query)
    best, best_score = None, 0.0
    for item in results if isinstance(results, list) else []:
        text = item.get("plainLyrics") or ""
        if item.get("instrumental") or not text.strip():
            continue
        have = _words(f"{item.get('artistName', '')} {item.get('trackName', '')}")
        score = len(want & have) / max(len(want), 1)
        if score > best_score:
            best, best_score = item, score
    if best is None or best_score < 0.5:
        raise GeniusError(f"No lyrics found for “{query}”.")
    title = f"{best.get('artistName', '')} – {best.get('trackName', '')}".strip(" –")
    return title, best["plainLyrics"].strip()


def fetch_lyrics(url: str = "", audio_name: str = "") -> tuple[str, str, str]:
    """Try Genius first, then LRCLIB. Returns (title, lyrics, source_note)."""
    url = (url or "").strip()
    reason = ""
    if url:
        try:
            title, text = fetch_genius(url)
            return title, text, "Genius"
        except GeniusBlocked:
            reason = "Genius blocked the request"
        # any other Genius error (bad link, page changed) is shown as-is
    queries = []
    if url:
        queries.append(query_from_genius_url(url))
    if audio_name:
        queries.append(query_from_filename(audio_name))
    last = None
    for q in dict.fromkeys(q for q in queries if q):
        try:
            title, text = fetch_lrclib(q)
            note = f"{reason}, so these came from LRCLIB" if reason else "From LRCLIB"
            return title, text, note + ". Check they match the song."
        except GeniusError as e:
            last = e
    if reason:
        raise GeniusError(f"{reason} and the backup site had no match. Paste the lyrics in instead.")
    raise last or GeniusError("Paste a Genius link or load a song first.")
