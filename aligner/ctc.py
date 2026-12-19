"""CTC forced alignment (Viterbi) in plain NumPy.

Given per-frame log-probabilities from a CTC model and the token sequence of
the lyrics, find the single most likely way the tokens line up with the
frames. Returns, for every token, the first/last frame it occupies and an
average confidence.
"""
from __future__ import annotations

import numpy as np

NEG = -1e30


def forced_align(log_probs: np.ndarray, tokens: list[int], blank: int = 0):
    """Align `tokens` to `log_probs` (shape T x V).

    Returns (starts, ends, scores): arrays of length len(tokens).
    `starts[i]` is the first frame of token i, `ends[i]` is one past its last
    frame, `scores[i]` is its mean probability (0..1).
    """
    log_probs = np.asarray(log_probs, dtype=np.float32)
    T = log_probs.shape[0]
    L = len(tokens)
    if L == 0:
        raise ValueError("No alignable text in the lyrics.")
    tok = np.asarray(tokens, dtype=np.int64)
    repeats = int(np.sum(tok[1:] == tok[:-1])) if L > 1 else 0
    if T < L + repeats:
        raise ValueError(
            f"The audio is too short for these lyrics ({T} frames for {L} characters). "
            "Check that the lyrics belong to this song."
        )

    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = tok
    # Skipping a blank (s-2 -> s) is allowed only between two different tokens.
    allow2 = np.zeros(S, dtype=bool)
    if L > 1:
        allow2[3::2] = ext[3::2] != ext[1:-2:2]

    dp = np.full(S, NEG, dtype=np.float64)
    dp[0] = log_probs[0, blank]
    dp[1] = log_probs[0, ext[1]]
    bp = np.zeros((T, S), dtype=np.int8)

    c1 = np.full(S, NEG, dtype=np.float64)
    c2 = np.full(S, NEG, dtype=np.float64)
    for t in range(1, T):
        c1[1:] = dp[:-1]
        c2[2:] = np.where(allow2[2:], dp[:-2], NEG)
        best = dp.copy()
        choice = np.zeros(S, dtype=np.int8)
        m = c1 > best
        best[m] = c1[m]
        choice[m] = 1
        m = c2 > best
        best[m] = c2[m]
        choice[m] = 2
        dp = best + log_probs[t, ext]
        bp[t] = choice

    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(bp[t, s])

    frames = np.nonzero(path % 2 == 1)[0]
    tok_idx = (path[frames] - 1) // 2
    starts = np.full(L, -1, dtype=np.int64)
    ends = np.full(L, -1, dtype=np.int64)
    # path is monotonic, so first/last occurrence give the span
    uniq, first = np.unique(tok_idx, return_index=True)
    starts[uniq] = frames[first]
    rev_first = np.unique(tok_idx[::-1], return_index=True)[1]
    ends[uniq] = frames[::-1][rev_first] + 1

    probs = np.exp(log_probs[frames, tok[tok_idx]])
    counts = np.bincount(tok_idx, minlength=L)
    sums = np.bincount(tok_idx, weights=probs, minlength=L)
    scores = np.divide(sums, counts, out=np.zeros(L), where=counts > 0)
    return starts, ends, scores
