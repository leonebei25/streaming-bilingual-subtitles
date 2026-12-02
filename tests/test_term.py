"""Tests for the terminal caption printer (no terminal, no OpenCV needed)."""
from __future__ import annotations

import io

from b_line.term import (LinePrinter, cell_width, stamp, text_width,
                        truncate_cells, wrap_cells)


def test_cell_width_counts_cjk_as_two():
    assert cell_width("a") == 1
    assert cell_width("中") == 2
    assert cell_width("́") == 0            # combining accent
    assert text_width("ab中") == 4


def test_wrap_breaks_at_spaces_and_fits():
    lines = wrap_cells("the quick brown fox jumps over the lazy dog", 20)
    assert all(text_width(line) <= 20 for line in lines)
    assert " ".join(lines).replace("  ", " ") == \
        "the quick brown fox jumps over the lazy dog"


def test_wrap_cjk_breaks_anywhere_and_fits():
    text = "这是一个很长的中文句子用来测试换行是否按显示宽度计算而不是字符数"
    lines = wrap_cells(text, 12)
    assert all(text_width(line) <= 12 for line in lines)
    assert "".join(lines) == text


def test_wrap_indent_applies_to_continuation_lines():
    lines = wrap_cells("alpha beta gamma delta epsilon", 14, indent="    ")
    assert not lines[0].startswith(" ")
    assert all(line.startswith("    ") for line in lines[1:])


def test_wrap_overlong_word_never_exceeds_width():
    lines = wrap_cells("x" * 50, 10)
    assert all(len(line) <= 10 for line in lines)
    assert "".join(lines) == "x" * 50


def test_truncate_cells_stops_before_a_wide_char_overflows():
    assert truncate_cells("abcdef", 3) == "abc"
    assert truncate_cells("ab中", 3) == "ab"     # 中 needs two columns
    assert truncate_cells("ab", 9) == "ab"


# -- timestamps -------------------------------------------------------------

def test_stamp_is_mm_ss_centiseconds():
    assert stamp(0) == "00:00.00"
    assert stamp(5.5) == "00:05.50"
    assert stamp(65.25) == "01:05.25"


def test_stamp_grows_an_hours_field_only_when_needed():
    assert stamp(3725.5) == "1:02:05.50"


# -- LinePrinter ------------------------------------------------------------

def test_event_block_has_both_timestamps_and_both_languages():
    printer = LinePrinter(width=80)
    block = printer.format_event(12.34, 15.8, "Call that a win.",
                                 "这叫胜利。")
    lines = block.rstrip("\n").split("\n")
    assert lines[0].startswith("00:12.34-00:15.80  Call that a win.")
    assert lines[1].strip() == "这叫胜利。"
    assert block.endswith("\n")


def test_long_english_wraps_and_continuation_lines_align_under_it():
    printer = LinePrinter(width=44)
    sentence = ("call that a win because the nasdaq was down more than "
                "four percent")
    lines = printer.format_event(1.0, 4.0, sentence).rstrip("\n").split("\n")
    assert len(lines) > 1
    assert all(text_width(line) <= 44 for line in lines)
    prefix = "00:01.00-00:04.00  "
    assert lines[0].startswith(prefix)
    assert all(line.startswith(" " * text_width(prefix)) for line in lines[1:])


def test_chinese_wraps_by_columns_under_the_english_line():
    printer = LinePrinter(width=40)
    zh = "这是一个很长的中文翻译句子用来测试换行是否按显示宽度计算而不是字符数"
    lines = printer.format_event(0, 2, "hi", zh).rstrip("\n").split("\n")
    assert all(text_width(line) <= 40 for line in lines)
    assert lines[1].lstrip().startswith("这是")
    assert "".join(line.strip() for line in lines[1:]) == zh


def test_chinese_only_caption_uses_the_timestamp_line():
    printer = LinePrinter(width=60)
    lines = printer.format_event(0, 2, "", "只有中文").rstrip("\n").split("\n")
    assert lines[0] == "00:00.00-00:02.00  只有中文"


def test_chinese_sits_under_the_english_not_under_the_stamp():
    lines = LinePrinter(60).format_event(0, 2, "hi", "你好").rstrip("\n").split("\n")
    assert lines[1] == " " * len("00:00.00-00:02.00  ") + "你好"


def test_closing_punctuation_never_starts_a_chinese_line():
    zh = "这是一个很长的中文句子用来测试换行时标点是否会跑到行首的情况。"
    for width in range(30, 61, 3):
        lines = wrap_cells(zh, width)
        assert all(text_width(line) <= width for line in lines)
        assert all(line[0] not in "。，、" for line in lines if line)
        assert "".join(lines) == zh


def test_empty_event_prints_nothing():
    printer = LinePrinter(width=60)
    assert printer.format_event(0, 1, "", "  ") == ""
    buf = io.StringIO()
    printer._out = buf
    assert printer.write_event(0, 1, " ") == ""
    assert buf.getvalue() == ""


def test_write_event_prints_to_the_stream_and_flushes():
    buf = io.StringIO()
    printer = LinePrinter(width=60, out=buf)
    written = printer.write_event(3.0, 4.0, "hello world", "你好")
    assert written in buf.getvalue()
    assert "00:03.00-00:04.00  hello world" in buf.getvalue()
    assert "你好" in buf.getvalue()
