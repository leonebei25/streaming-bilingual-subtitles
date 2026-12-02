"""Terminal caption output: one timestamped block per finalized sentence.

The Jetson has no X server, so the cv2 transcript window cannot exist there
(and the Qt build aborts the whole process when it tries). A terminal needs
nothing but stdout: this module prints the recognizer's finished sentences as
ordinary lines, with the time range they cover and the Chinese translation
underneath, wrapped to the terminal's width.

There is deliberately no typewriter effect and no in-place redraw: text is
printed once, when the sentence is final, so it stays in the scrollback, in
tmux, in `tee` logs and in `--save` files exactly as it was shown.

Only the standard library is used, so this module is unit-testable without
OpenCV, PIL or an actual terminal.
"""
from __future__ import annotations

import shutil
import sys
import unicodedata
from typing import List

_WIDE = ("W", "F")

# Closing punctuation must not start a line (Chinese line-breaking rule). When
# a break lands just before one of these, the previous line hands over its last
# character so the mark stays with the text before it.
_NO_LINE_START = set("，。、；：！？）》」』】”’,.;:!?)]}%‰…")


def _keep_closing_marks_attached(lines: List[str]) -> List[str]:
    for i in range(1, len(lines)):
        if lines[i] and lines[i][0] in _NO_LINE_START and lines[i - 1]:
            # One character is enough (and keeps the line inside the width
            # budget reserved above); "，。" at a break is vanishingly rare.
            lines[i] = lines[i - 1][-1] + lines[i]
            lines[i - 1] = lines[i - 1][:-1]
    return lines


def cell_width(ch: str) -> int:
    """Columns a character occupies in a terminal (CJK counts as two)."""
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in _WIDE else 1


def text_width(s: str) -> int:
    return sum(cell_width(ch) for ch in s)


def truncate_cells(s: str, width: int) -> str:
    """Longest prefix of 's' that fits in 'width' terminal columns."""
    if text_width(s) <= width:
        return s
    out, used = [], 0
    for ch in s:
        w = cell_width(ch)
        if used + w > width:
            break
        out.append(ch)
        used += w
    return "".join(out)


def _wrap_plain(text: str, width: int) -> List[str]:
    """Wrap 'text' to 'width' columns, breaking at the last space if possible."""
    width = max(4, int(width))
    # CJK needs two spare columns: a closing mark pulled back onto the previous
    # line (see below) must still leave every line within 'width'.
    if any(cell_width(ch) == 2 for ch in text):
        width = max(4, width - 2)
    lines: List[str] = []
    cur = ""
    cur_w = 0
    for ch in text:
        w = cell_width(ch)
        if cur_w + w > width:
            cut = cur.rfind(" ")
            if cut > 0:
                lines.append(cur[:cut].rstrip())
                cur = cur[cut + 1:]
            else:
                # One unbreakable run (a long word, a run of CJK): hard split.
                lines.append(cur.rstrip())
                cur = ""
            cur_w = text_width(cur)
        cur += ch
        cur_w += w
    lines.append(cur.rstrip())
    return _keep_closing_marks_attached(lines)


def wrap_cells(text: str, width: int, indent: str = "") -> List[str]:
    """Wrap by display columns, breaking at spaces when there is one.

    Chinese text has no spaces, so it is broken anywhere; either way every
    returned line fits in 'width' columns. 'indent' is prefixed to every line
    after the first, and counts against 'width', which keeps a wrapped
    sentence under its timestamp.
    """
    width = max(4, int(width))
    indent = indent or ""
    if not text:
        return [indent.rstrip()] if indent else [""]
    lines = _wrap_plain(text, max(4, width - text_width(indent)))
    if not indent:
        return lines
    return [lines[0]] + [indent + line if line else "" for line in lines[1:]]


def stamp(t: float) -> str:
    """A wall-clock stamp for audio time 't': ``mm:ss.cc`` (``h:mm:ss.cc``)."""
    cs = max(0, int(round(float(t) * 100)))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, frac = divmod(rem, 100)
    if h:
        return f"{h}:{m:02d}:{s:02d}.{frac:02d}"
    return f"{m:02d}:{s:02d}.{frac:02d}"


class LinePrinter:
    """Append finalized captions to a normal terminal as timestamped blocks.

    One block per sentence (shown wrapped at 60 columns)::

        00:12.34-00:15.80  Call that a win because the Nasdaq was
                           down more than four percent, and the
                           Federal Reserve held rates steady
                           through the summer.
                           这叫胜利，因为纳斯达克下跌了超过百分之
                           四，而且美联储维持利率不变。

    The English sentence is wrapped at the terminal width and continuation
    lines are indented under it, so a long segment never runs off the right
    edge. Chinese is wrapped the same way (by columns, since it has no spaces).
    """

    def __init__(self, width: int = 0, out=None):
        self.width = int(width or 0)
        self._out = out

    def _columns(self) -> int:
        w = self.width
        if w <= 0:
            try:
                w = shutil.get_terminal_size((100, 24)).columns
            except OSError:
                w = 100
        return max(20, int(w))

    def format_event(self, t_start: float, t_end: float, text_en: str,
                     text_zh: str = "") -> str:
        """The complete block for one caption, ending with a newline."""
        en = (text_en or "").strip()
        zh = (text_zh or "").strip()
        if not (en or zh):
            return ""
        width = self._columns()
        prefix = f"{stamp(t_start)}-{stamp(t_end)}  "
        indent = " " * text_width(prefix)

        lines: List[str] = []
        if en:
            en_lines = wrap_cells(en, width, indent)
            lines.append(prefix + en_lines[0])
            lines.extend(en_lines[1:])
        if zh:
            zh_lines = wrap_cells(zh, width, indent)
            if en:
                # Sit the Chinese under the English text, not under the stamp.
                lines.append(indent + zh_lines[0])
                lines.extend(zh_lines[1:])
            else:
                # Nothing above it: the Chinese starts on the prefix line.
                lines.append(prefix + zh_lines[0])
                lines.extend(zh_lines[1:])
        return "\n".join(lines) + "\n"

    def write_event(self, t_start: float, t_end: float, text_en: str,
                    text_zh: str = "") -> str:
        """Format and print one caption; returns what was written."""
        chunk = self.format_event(t_start, t_end, text_en, text_zh)
        if not chunk:
            return ""
        stream = self._out or sys.stdout
        stream.write(chunk)
        stream.flush()
        return chunk
