"""Sentence boundaries from punctuation, corroborated by acoustics.

Two independent signals decide where a caption may end before the ASR endpoint
fires:

* semantic -- a sentence-final mark inside the draft. Kroko's streaming model
  returns case and punctuation itself, so by default no second model is needed
  (``semantic_source="asr"``); with ``--punct-model`` a restorer can supply the
  marks instead (``semantic_source="model"``).
* acoustic -- the pause after the candidate word, taken from word timestamps.

Fusion policy: a candidate followed by a real pause (>= ``semantic_agree_pause_ms``)
is committed on the first sighting, because both layers agree. Without such a
pause the same character offset must be seen ``semantic_confirm`` times, so a
mark the recognizer later rewrites never cuts a caption. Guards: enough words
must remain after the mark (lookahead), the draft must be long enough,
abbreviations and initials are not sentence ends, and -- for ASR-supplied text
-- the next word must start with a capital.

The ASR stream is never reset; a cut only moves the boundary between
"committed" and "draft".
"""
from __future__ import annotations

import re
from typing import Optional

from .config import BLineConfig

_TERMINAL = ".!?"
_CLOSERS = "\"'”’»)]}）】」』"
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "inc", "corp", "co",
    "ltd", "vs", "etc", "e.g", "i.e", "no", "fig", "eq", "ref", "al", "gen",
    "gov", "sen", "rep", "lt", "col", "sgt", "capt", "rev", "hon", "pres",
    "dept", "est", "approx", "min", "max", "sec", "vol", "pp", "cf",
}
_INITIAL = re.compile(r"^[A-Za-z]$")
_ACRONYM = re.compile(r"^(?:[A-Za-z]\.)+[A-Za-z]?$")


class SemanticCutter:
    def __init__(self, punct, cfg: BLineConfig):
        self.punct = punct
        self.cfg = cfg
        self.source = self._resolve_source()
        # "auto" prefers the recognizer's own marks whenever the draft has any
        # and only falls back to the restorer; "asr"/"model" pin one source.
        self._prefer_asr = getattr(cfg, "semantic_source", "auto") == "auto"
        # Case only means anything when the marks come straight from the
        # recognizer; a restorer may return lower case and is not second-guessed.
        self.require_uppercase = bool(
            getattr(cfg, "semantic_require_uppercase", True))
        self._require_upper_now = False
        self.abbrev_guard = bool(getattr(cfg, "semantic_abbrev_guard", True))
        self.last_cut_acoustic = False
        self._warned = False
        self._warned_no_punct = False
        self.reset()

    def _resolve_source(self) -> str:
        src = getattr(self.cfg, "semantic_source", "auto")
        if src not in ("auto", "asr", "model"):
            src = "auto"
        if src == "auto":
            return "model" if self.punct is not None else "asr"
        if src == "model" and self.punct is None:
            return "asr"
        return src

    def describe(self) -> str:
        source = "auto" if self._prefer_asr else self.source
        return (f"source={source}, lookahead={self.cfg.semantic_lookahead_words} "
                f"words, confirm={self.cfg.semantic_confirm}, "
                f"min={self.cfg.semantic_min_chars} chars, "
                f"agree_pause={self.cfg.semantic_agree_pause_ms:.0f} ms")

    def reset(self) -> None:
        self._pending: Optional[int] = None
        self._hits = 0
        self._last_len = -1
        self._last_run: Optional[float] = None
        self.last_cut_acoustic = False

    def feed(self, draft: str, now: float, words=None) -> int:
        """Return how many characters of ``draft`` may be committed (0 = none).

        ``draft`` is the raw tail of the ASR text; it may start with the space
        that followed the previous cut, and the returned offset counts it.
        ``words`` is the matching [(word, end_time_sec), ...] slice when the
        backend supplies timings; the gaps between consecutive end times are
        the acoustic corroboration.
        """
        stripped = draft.strip()
        self.last_cut_acoustic = False
        if len(stripped) < max(1, int(self.cfg.semantic_min_chars)):
            self._pending, self._hits = None, 0
            return 0
        if not self._due(len(stripped), now):
            return 0
        self._last_len, self._last_run = len(stripped), now

        raw_words = stripped.split()
        marked = self._marked_words(stripped, raw_words)
        if marked is None:
            self._pending, self._hits = None, 0
            return 0
        out_words, from_asr = marked
        self._require_upper_now = self.require_uppercase and from_asr

        lookahead = max(0, int(self.cfg.semantic_lookahead_words))
        n = len(raw_words)
        gaps = self._gaps(words)
        ends = []
        for i in range(n):
            if n - 1 - i < lookahead:
                break
            nxt = out_words[i + 1] if i + 1 < n else ""
            if not self._is_sentence_end(out_words[i], nxt):
                continue
            gap = gaps[i] if gaps is not None and i < len(gaps) else None
            ends.append((i, gap))
        if not ends:
            self._pending, self._hits = None, 0
            return 0

        # Rightmost sentence end that still leaves the required lookahead.
        index, gap = ends[-1]
        cut = self._offset_after_word(stripped, raw_words, index)
        if cut is None or cut < self.cfg.semantic_min_chars:
            self._pending, self._hits = None, 0
            return 0
        lead = len(draft) - len(draft.lstrip())

        # Both layers agree: a real pause after the sentence-final word makes
        # one sighting enough, even if the recognizer might still rewrite the
        # mark on the next update.
        agree_ms = max(0.0, float(self.cfg.semantic_agree_pause_ms))
        if (gap is not None and 0.0 <= gap <= 5.0
                and gap * 1000.0 >= agree_ms):
            self._pending, self._hits = None, 0
            self.last_cut_acoustic = True
            return lead + cut

        if cut == self._pending:
            self._hits += 1
        else:
            self._pending, self._hits = cut, 1
        if self._hits < max(1, int(self.cfg.semantic_confirm)):
            return 0

        self._pending, self._hits = None, 0
        return lead + cut

    def _marked_words(self, stripped: str, raw_words):
        """(word sequence to inspect, marks came from the ASR) or None."""
        has_marks = any(ch in stripped for ch in _TERMINAL)
        use_asr = self.source == "asr" or (self._prefer_asr and has_marks)
        if use_asr or self.punct is None:
            if (not self._warned_no_punct and len(stripped) >= 80
                    and not has_marks):
                # A long draft with no mark at all means the recognizer strips
                # punctuation (the old 2023 model), not that this sentence is
                # still young. Short early drafts are not evidence.
                self._warned_no_punct = True
                print("[semantic] the ASR text carries no punctuation; "
                      "semantic cuts have nothing to work with "
                      "(use --semantic-source model with --punct-model)")
            return raw_words, True
        try:
            punctuated = self.punct.apply(stripped)
        except Exception as exc:
            # A punctuation failure may not take the pipeline down; semantic
            # cuts are an enhancement, not the only way to end a caption.
            if not self._warned:
                print(f"[semantic] punctuation failed, cuts disabled for now: {exc}")
                self._warned = True
            return None
        out_words = punctuated.split()
        # The model may only add marks and change case; a different word count
        # means the spacing repair failed, and no offset can be trusted.
        if not raw_words or len(raw_words) != len(out_words):
            return None
        return out_words, False

    def _is_sentence_end(self, word: str, next_word: str) -> bool:
        core = word.rstrip(_CLOSERS)
        if not core or core[-1] not in _TERMINAL:
            return False
        if core[-1] == ".":
            bare = core[:-1]
            if self.abbrev_guard:
                low = bare.lower()
                if low in _ABBREVIATIONS:
                    return False
                if _INITIAL.match(bare) or _ACRONYM.match(bare):
                    return False
            if self._require_upper_now:
                nxt = next_word.lstrip(_CLOSERS).lstrip("([{").strip()
                if not nxt or not nxt[0].isupper():
                    return False
        return True

    @staticmethod
    def _gaps(words):
        """Pause in seconds after each word, or None when timings are absent."""
        if not words or len(words) < 2:
            return None
        gaps = []
        for i in range(len(words) - 1):
            t0, t1 = words[i][1], words[i + 1][1]
            if t0 is None or t1 is None:
                return None
            gaps.append(float(t1) - float(t0))
        return gaps

    def _due(self, length: int, now: float) -> bool:
        if self._last_run is None:
            return True
        if length - self._last_len >= max(1, int(self.cfg.semantic_step_chars)):
            return True
        return now - self._last_run >= max(0.0, float(self.cfg.semantic_step_sec))

    @staticmethod
    def _offset_after_word(text: str, words, index: int) -> Optional[int]:
        """Character offset just past word ``index`` in ``text``."""
        pos = 0
        for k, word in enumerate(words):
            found = text.find(word, pos)
            if found < 0:
                return None
            pos = found + len(word)
            if k == index:
                return pos
        return None
