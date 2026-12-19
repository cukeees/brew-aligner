"""Audio + lyrics -> word timings."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ctc import forced_align
from .text import Line, parse_lyrics

_char_model = None


def get_char_model(log=print):
    global _char_model
    if _char_model is None:
        from .model import CharModel
        _char_model = CharModel(log=log)
    return _char_model


@dataclass
class Result:
    lines: list[Line]
    duration: float
    warnings: list[str]


def build_tokens(lines: list[Line], vocab: dict, sep: int | None):
    """Flatten words into model tokens. Returns (tokens, owner) where owner[i] is
    the index of the word token i belongs to (-1 for word separators)."""
    tokens, owner = [], []
    flat = [w for ln in lines for w in ln.words]
    for wi, w in enumerate(flat):
        chars = []
        for c in w.spoken:
            if c == " ":
                if sep is not None and chars:
                    chars.append(sep)
            elif c in vocab:
                chars.append(vocab[c])
        if not chars:
            continue
        if tokens and sep is not None:
            tokens.append(sep)
            owner.append(-1)
        tokens.extend(chars)
        owner.extend([wi] * len(chars))
    return tokens, owner, flat


def assign_times(flat, owner, starts, ends, scores, frame_dur: float, duration: float):
    owner = np.asarray(owner)
    n = len(flat)
    has = np.zeros(n, dtype=bool)
    for wi in range(n):
        idx = np.nonzero(owner == wi)[0]
        if len(idx) == 0:
            continue
        has[wi] = True
        w = flat[wi]
        w.start = starts[idx[0]] * frame_dur
        w.end = ends[idx[-1]] * frame_dur
        w.score = float(np.mean(scores[idx]))
    # words with no letters (like "-") borrow the previous word's end
    for wi in range(n):
        if not has[wi]:
            prev = flat[wi - 1].end if wi > 0 else 0.0
            flat[wi].start = flat[wi].end = prev
            flat[wi].score = 0.0
    # CTC marks only the onset of each letter, so word ends come out clipped.
    # Close small gaps so highlighting flows; let held notes run a bit longer.
    for wi, w in enumerate(flat):
        nxt = flat[wi + 1].start if wi + 1 < n else duration
        w.end = max(w.end, w.start + 0.08)
        gap = nxt - w.end
        if gap < 0.35:
            w.end = nxt
        else:
            w.end = min(w.end + 0.25, nxt)
        w.end = min(max(w.end, w.start), duration)


def find_warnings(flat) -> list[str]:
    out = []
    for w in flat:
        if not w.spoken:
            continue
        if w.end - w.start > 5.0:
            out.append(f"{w.start:7.2f}s  '{w.text}' lasts {w.end - w.start:.1f}s (possible stall)")
    return out


def align_song(audio_path: str, lyrics_text: str, isolate: bool = True,
               skip_parentheses: bool = False, log=print) -> Result:
    from .audio import isolate_vocals, load_audio, to_16k

    lines = parse_lyrics(lyrics_text, skip_parentheses=skip_parentheses)
    cm = get_char_model(log=log)
    if isolate:
        vocals, sr = isolate_vocals(audio_path, cm.device, log=log)
        wav = to_16k(vocals, sr)
    else:
        wav = load_audio(audio_path, sr=16000, mono=True)
    duration = len(wav) / 16000
    log("Reading the vocals...")
    lp, frame_dur = cm.log_probs(wav)
    tokens, owner, flat = build_tokens(lines, cm.vocab, cm.sep)
    log(f"Aligning {len(flat)} words...")
    starts, ends, scores = forced_align(lp, tokens, blank=cm.blank)
    assign_times(flat, owner, starts, ends, scores, frame_dur, duration)
    return Result(lines=lines, duration=duration, warnings=find_warnings(flat))
