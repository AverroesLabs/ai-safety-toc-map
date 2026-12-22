"""Locate a model-copied passage in the source text and return the source's own span.

locate(passage, source) -> {"start", "end", "text", "score"} or None.
Matching ignores case, whitespace, markdown emphasis/link syntax and quote-mark styles, so small
copying slips do not lose a passage, but the returned text is always the source's exact span.
A passage is accepted when at least 90% of its words are found in order in one place.
"""
import difflib
import re

_TOKEN = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")


def _tokens(text):
    """Word tokens with their character offsets in the original text."""
    out = []
    for m in _TOKEN.finditer(text):
        out.append((m.group(0).lower().replace("’", "'"), m.start(), m.end()))
    return out


def locate(passage, source, min_score=0.9):
    p = [t[0] for t in _tokens(passage)]
    s_tok = _tokens(source)
    s = [t[0] for t in s_tok]
    if len(p) < 4 or not s:
        return None
    # exact token-sequence match first
    n = len(p)
    first = p[0]
    for i in range(len(s) - n + 1):
        if s[i] == first and s[i:i + n] == p:
            st, en = s_tok[i][1], s_tok[i + n - 1][2]
            return {"start": st, "end": _extend(source, en), "text": source[st:_extend(source, en)], "score": 1.0}
    # fuzzy: anchor on the longest common block, then align a window around it
    sm = difflib.SequenceMatcher(None, s, p, autojunk=False)
    a, b, size = sm.find_longest_match(0, len(s), 0, len(p))
    if size < 4:
        return None
    lo = max(0, a - b - 5)
    hi = min(len(s), a - b + n + 5)
    win = difflib.SequenceMatcher(None, s[lo:hi], p, autojunk=False)
    blocks = [blk for blk in win.get_matching_blocks() if blk.size]
    matched = sum(blk.size for blk in blocks)
    score = matched / n
    if score < min_score:
        return None
    i0 = lo + blocks[0].a
    i1 = lo + blocks[-1].a + blocks[-1].size - 1
    st, en = s_tok[i0][1], _extend(source, s_tok[i1][2])
    return {"start": st, "end": en, "text": source[st:en], "score": round(score, 3)}


def _extend(source, end):
    """Include closing punctuation directly after the last word (period, quote, bracket)."""
    while end < len(source) and source[end] in ".!?\"'’”)*_]:;,":
        end += 1
    return end
