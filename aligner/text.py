"""Turn raw lyrics text into lines, words and section tags."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

try:
    from unidecode import unidecode
except ImportError:  # fallback: strip accents only
    import unicodedata

    def unidecode(s: str) -> str:
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()

SECTION_RE = re.compile(r"^\s*\[[^\]]*\]\s*$")
PARENS_RE = re.compile(r"\([^)]*\)")

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_to_words(n: int) -> str:
    try:
        from num2words import num2words
        return num2words(n)
    except Exception:
        pass
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + number_to_words(rest))
    return " ".join(_ONES[int(d)] for d in str(n))


@dataclass
class Word:
    text: str           # what gets displayed (original spelling/punctuation)
    spoken: str         # letters used for alignment, e.g. "DONT" or "TWENTY ONE"
    line: int
    start: float = 0.0
    end: float = 0.0
    score: float = 0.0


@dataclass
class Line:
    text: str
    section: str | None          # section tag that starts right before this line
    words: list[Word] = field(default_factory=list)


def spoken_form(word: str) -> str:
    """Letters (A-Z and ') a speech model can match, uppercase."""
    w = unidecode(word)
    w = w.replace("&", " and ").replace("%", " percent ").replace("@", " at ")
    w = re.sub(r"\d+", lambda m: " " + number_to_words(int(m.group())) + " ", w)
    w = w.upper().replace("-", " ")
    w = re.sub(r"[^A-Z' ]", "", w)
    w = re.sub(r"(?<![A-Z])'|'(?![A-Z])", "", w)   # drop quote marks, keep don't / 'cause
    return " ".join(w.split())


def parse_lyrics(raw: str, skip_parentheses: bool = False) -> list[Line]:
    raw = raw.replace("\r\n", "\n").replace(" ", " ").replace(" ", " ")
    raw = raw.replace("’", "'").replace("‘", "'")
    lines: list[Line] = []
    pending_section = None
    for rawline in raw.split("\n"):
        s = rawline.strip()
        if not s:
            continue
        if SECTION_RE.match(s):
            pending_section = s
            continue
        # drop LRC timestamps if someone pastes an LRC
        s = re.sub(r"^(\[\d+:\d+(?:[.:]\d+)?\])+", "", s).strip()
        if skip_parentheses:
            s = " ".join(PARENS_RE.sub(" ", s).split())
        if not s:
            continue
        line = Line(text=s, section=pending_section)
        pending_section = None
        idx = len(lines)
        for tok in s.split():
            line.words.append(Word(text=tok, spoken=spoken_form(tok), line=idx))
        lines.append(line)
    if not lines:
        raise ValueError("The lyrics are empty.")
    return lines
