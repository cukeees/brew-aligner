"""Write the aligned lyrics as jwv-lyrics JSON (and optional enhanced LRC)."""
from __future__ import annotations

import json

from .text import Line


def ts(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec - 60 * m
    return f"{m:02d}:{s:05.2f}"


def build_json(lines: list[Line], include_sections: bool = True) -> dict:
    words_out = []
    lyric_lines = []
    for line in lines:
        if not line.words:
            continue
        first = line.words[0]
        if include_sections and line.section:
            words_out.append({"text": line.section, "start": round(first.start, 2),
                              "end": round(first.start, 2), "score": 0})
        for w in line.words:
            words_out.append({"text": w.text, "start": round(w.start, 2),
                              "end": round(w.end, 2), "score": round(float(w.score), 3)})
        lyric_lines.append(f"[{ts(first.start)}]{line.text}")
    return {"format": "jwv-lyrics", "version": 1,
            "lyrics": "\n".join(lyric_lines), "words": words_out}


def build_lrc(lines: list[Line], title: str = "") -> str:
    out = []
    if title:
        out.append(f"[ti:{title}]")
    for line in lines:
        if not line.words:
            continue
        parts = [f"[{ts(line.words[0].start)}]"]
        for w in line.words:
            parts.append(f"<{ts(w.start)}>{w.text} ")
        parts.append(f"<{ts(line.words[-1].end)}>")
        out.append("".join(parts).rstrip())
    return "\n".join(out) + "\n"


def save_json(obj: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
