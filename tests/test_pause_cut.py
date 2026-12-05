"""Pause-cut placement and caption timestamps.

These cover the defects seen on the Jetson on 2026-12-02/05:

  * a long draft was cut at the *latest* qualifying pause, splitting
    "watching the | brief." and leaving "Brief." as a caption of its own;
  * the tail of a cut could be stamped 0.05 s long because the VAD onset
    (t_start) arrived after the word's own end time;
  * a music bed under a headline montage held the VAD on for seconds before
    the first real word, so a ~10 s sentence was shown as a 23 s caption.
"""
import unittest

from b_line.config import BLineConfig
from b_line.mt import IdentityMT
from b_line.pipeline import SubtitlePipeline
from b_line.segmenter import StablePrefixSegmenter
from b_line.types import ASRUpdate

WORDS = ["welcome", "to", "our", "viewers", "joining", "us", "from", "all",
         "around", "the", "world", "and", "you", "are", "watching", "the",
         "brief"]


def _upd(times, text=None, words=WORDS):
    text = text if text is not None else " ".join(words)
    return ASRUpdate(text=text, stable_chars=0, confidence=1.0,
                     words=list(zip(words, times)))


class _SilentASR:
    def reset(self):
        pass

    def finalize(self):
        return None

    def force_finalize(self):
        return None


def _pipe(**cfg_kwargs):
    cfg = BLineConfig(max_seg_seconds=8.0, force_pause_ms=600.0,
                      force_min_chars=20, **cfg_kwargs)
    return SubtitlePipeline(cfg, _SilentASR(), IdentityMT())


class TestPauseCutPlacement(unittest.TestCase):
    def _run_cut(self, times):
        pipe = _pipe()
        upd = _upd(times)
        pipe.segmenter.update(upd, 8.0)
        pipe._last_update = upd
        return pipe, pipe._pause_cut(8.0)

    def test_longest_pause_wins_over_latest(self):
        # A 1.2 s breath after "world", a shallower 0.7 s gap before "brief":
        # the old code took the latter and produced "watching the" + "brief.".
        times = [0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4,
                 5.6, 6.0, 6.4, 6.8, 7.2, 7.9]
        pipe, cut = self._run_cut(times)
        self.assertTrue(cut)
        # _pause_cut commits and emits, so the caption is already an event.
        ev = pipe.events[0]
        self.assertEqual(ev.text_en,
                         "welcome to our viewers joining us from all around the world")
        self.assertAlmostEqual(ev.t_end, 4.4)
        self.assertTrue(pipe.segmenter.partial.startswith("and you are watching"))

    def test_a_one_word_tail_is_never_stranded(self):
        # The deepest pause is the one before "brief"; cutting there would leave
        # a 5-character caption, so the next-longest pause after "world" is used.
        times = [0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4,
                 5.1, 5.5, 5.9, 6.3, 6.7, 8.2]
        pipe, cut = self._run_cut(times)
        self.assertTrue(cut)
        self.assertAlmostEqual(pipe.events[0].t_end, 4.4)
        self.assertIn("brief", pipe.segmenter.partial)

    def test_no_usable_pause_falls_back_to_the_hard_cut(self):
        # Every gap is inside the draft except the one that would strand
        # "brief."; the caller must be told to force_finalize instead.
        times = [0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4,
                 4.8, 5.2, 5.6, 6.0, 6.4, 8.0]
        pipe, cut = self._run_cut(times)
        self.assertFalse(cut)
        self.assertEqual(pipe.pause_cut_count, 0)


class TestCaptionTimestamps(unittest.TestCase):
    def test_music_bed_does_not_stretch_a_caption(self):
        seg = StablePrefixSegmenter(BLineConfig())
        seg.note_speech(True, 2.75, 2.75)          # VAD fooled by the music bed
        words = [("headlines", 16.0), ("tonight", 16.6)]
        seg.update(ASRUpdate(text="headlines tonight",
                             stable_chars=len("headlines tonight"),
                             confidence=1.0, words=words), 17.0)
        out = seg.pop()[0]
        self.assertGreater(out.t_start, 15.0,
                           "t_start must follow the first word, not the music")
        self.assertAlmostEqual(out.t_end, 16.6)

    def test_a_word_never_becomes_a_005s_caption(self):
        seg = StablePrefixSegmenter(BLineConfig())
        seg.note_speech(True, 24.13, 24.13)        # onset arrives late
        seg.update(ASRUpdate(text="brief", stable_chars=5, confidence=1.0,
                             words=[("brief", 24.18)]), 24.2)
        out = seg.pop()[0]
        self.assertGreaterEqual(out.t_end - out.t_start, 0.2)


if __name__ == "__main__":
    unittest.main()
