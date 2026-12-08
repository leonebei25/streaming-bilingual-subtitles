"""Semantic cut policy: confirmation, lookahead, and draft offsets."""
import unittest

from b_line.config import BLineConfig
from b_line.mt import IdentityMT
from b_line.pipeline import SubtitlePipeline
from b_line.segmenter import StablePrefixSegmenter
from b_line.semantic import SemanticCutter
from b_line.types import ASRUpdate

DRAFT = ("so now we sample the signal and reconstruct it the fourier "
         "transform tells us which frequencies")


class _PunctAfterWord:
    """Punctuate by appending '.' after one chosen word (case-insensitive)."""

    def __init__(self, word, drop_space=False):
        self.word = word.lower()
        self.drop_space = drop_space
        self.calls = 0

    def apply(self, text):
        self.calls += 1
        out = []
        for i, w in enumerate(text.split()):
            if self.drop_space and i == 1:
                out[-1] = out[-1] + w          # glue words 1 and 2 together
            else:
                mark = ("." if w.lower() == self.word and not w.endswith(".")
                        else "")
                out.append(w + mark)
        return " ".join(out)

    restore = apply


def _cfg(**kw):
    base = dict(semantic_cuts=True, semantic_min_chars=10,
                semantic_lookahead_words=4, semantic_confirm=2,
                semantic_step_chars=1, semantic_step_sec=0.0)
    base.update(kw)
    return BLineConfig(**base)


class TestSemanticCutter(unittest.TestCase):
    def test_cut_needs_two_confirmations(self):
        cutter = SemanticCutter(_PunctAfterWord("it"), _cfg())
        self.assertEqual(cutter.feed(DRAFT, 1.0), 0)
        cut = cutter.feed(DRAFT, 1.1)
        self.assertGreater(cut, 0)
        self.assertTrue(DRAFT[:cut].endswith("it"))

    def test_confirm_one_cuts_immediately(self):
        cutter = SemanticCutter(_PunctAfterWord("it"), _cfg(semantic_confirm=1))
        self.assertGreater(cutter.feed(DRAFT, 1.0), 0)

    def test_period_at_the_live_edge_is_ignored(self):
        cutter = SemanticCutter(_PunctAfterWord("frequencies"), _cfg())
        self.assertEqual(cutter.feed(DRAFT, 1.0), 0)
        self.assertEqual(cutter.feed(DRAFT, 1.1), 0)

    def test_lookahead_blocks_a_too_late_cut(self):
        cutter = SemanticCutter(
            _PunctAfterWord("it"), _cfg(semantic_lookahead_words=10))
        self.assertEqual(cutter.feed(DRAFT, 1.0), 0)
        self.assertEqual(cutter.feed(DRAFT, 1.1), 0)

    def test_offset_counts_the_leading_space(self):
        draft = " " + DRAFT
        cutter = SemanticCutter(_PunctAfterWord("it"), _cfg())
        cutter.feed(draft, 1.0)
        cut = cutter.feed(draft, 1.1)
        self.assertGreater(cut, 0)
        self.assertTrue(draft[:cut].endswith("it"))

    def test_word_count_mismatch_gives_no_cut(self):
        cutter = SemanticCutter(
            _PunctAfterWord("it", drop_space=True), _cfg())
        self.assertEqual(cutter.feed(DRAFT, 1.0), 0)
        self.assertEqual(cutter.feed(DRAFT, 1.1), 0)

    def test_model_failure_does_not_crash_the_pipeline(self):
        class Boom:
            def apply(self, text):
                raise RuntimeError("boom")

        cutter = SemanticCutter(Boom(), _cfg())
        self.assertEqual(cutter.feed(DRAFT, 1.0), 0)
        self.assertEqual(cutter.feed(DRAFT, 1.1), 0)

    def test_cadence_waits_for_growth_or_time(self):
        punct = _PunctAfterWord("it")
        cutter = SemanticCutter(
            punct, _cfg(semantic_step_chars=100, semantic_step_sec=10.0))
        cutter.feed(DRAFT, 1.0)
        self.assertEqual(punct.calls, 1)
        cutter.feed(DRAFT, 1.1)               # not enough time or growth
        self.assertEqual(punct.calls, 1)
        cutter.feed(DRAFT, 30.0)              # time has passed
        self.assertEqual(punct.calls, 2)


class TestASRTextCuts(unittest.TestCase):
    """The default source: marks come straight from the recognizer text."""

    TEXT = ("we sample the signal at forty eight kilohertz. The fourier "
            "transform shows which frequencies are present and how much "
            "energy each one carries")

    def test_two_confirmations_cut_after_the_period(self):
        cutter = SemanticCutter(None, _cfg(semantic_source="asr",
                                           semantic_lookahead_words=4))
        self.assertEqual(cutter.feed(self.TEXT, 1.0), 0)
        cut = cutter.feed(self.TEXT, 1.4)
        self.assertGreater(cut, 0)
        self.assertTrue(self.TEXT[:cut].endswith("kilohertz."))
        self.assertFalse(cutter.last_cut_acoustic)

    def test_lowercase_next_word_is_not_a_sentence_end(self):
        text = self.TEXT.replace("The fourier", "the fourier")
        cutter = SemanticCutter(None, _cfg(semantic_source="asr",
                                           semantic_lookahead_words=4))
        self.assertEqual(cutter.feed(text, 1.0), 0)
        self.assertEqual(cutter.feed(text, 1.4), 0)

    def test_abbreviations_are_not_sentence_ends(self):
        text = ("The committee met Dr. Smith early this morning and then "
                "everyone at the hotel")
        guarded = SemanticCutter(None, _cfg(
            semantic_source="asr", semantic_confirm=1,
            semantic_lookahead_words=3, semantic_abbrev_guard=True))
        self.assertEqual(guarded.feed(text, 1.0), 0)

        unguarded = SemanticCutter(None, _cfg(
            semantic_source="asr", semantic_confirm=1,
            semantic_lookahead_words=3, semantic_abbrev_guard=False))
        self.assertGreater(unguarded.feed(text, 1.0), 0)

    def test_a_pause_after_the_period_cuts_on_the_first_sighting(self):
        text = "we sample the signal. The fourier transform shows which frequencies"
        words = []
        t = 0.0
        for w in text.split():
            if words:
                t += 0.5 if words[-1][0] == "signal." else 0.05
            words.append((w, t))
        cutter = SemanticCutter(None, _cfg(
            semantic_source="asr", semantic_confirm=2,
            semantic_lookahead_words=3, semantic_agree_pause_ms=120.0))
        cut = cutter.feed(text, 1.0, words=words)
        self.assertGreater(cut, 0)
        self.assertTrue(text[:cut].endswith("signal."))
        self.assertTrue(cutter.last_cut_acoustic)

    def test_without_a_pause_the_confirm_wait_still_applies(self):
        text = "we sample the signal. The fourier transform shows which frequencies"
        words = []
        t = 0.0
        for i, w in enumerate(text.split()):
            if i:
                t += 0.2
            words.append((w, t))
        cutter = SemanticCutter(None, _cfg(
            semantic_source="asr", semantic_confirm=2,
            semantic_lookahead_words=3, semantic_agree_pause_ms=600.0))
        self.assertEqual(cutter.feed(text, 1.0, words=words), 0)
        self.assertGreater(cutter.feed(text, 1.4, words=words), 0)


    def test_auto_uses_asr_marks_as_candidates_behind_the_model(self):
        class _NoopPunct:
            def apply(self, text):
                return text

        text = "we sample the signal. The fourier transform shows which frequencies"
        # Verify on (default): the no-op model does not stand behind the ASR
        # mark, so the candidate is dropped.
        cutter = SemanticCutter(_NoopPunct(), _cfg(
            semantic_confirm=1, semantic_lookahead_words=3))
        self.assertEqual(cutter.feed(text, 1.0), 0)

        # Verify off: the ASR's own mark is trusted again, as before.
        cutter = SemanticCutter(_NoopPunct(), _cfg(
            semantic_confirm=1, semantic_lookahead_words=3,
            semantic_verify=False))
        cut = cutter.feed(text, 1.0)
        self.assertGreater(cut, 0)
        self.assertTrue(text[:cut].endswith("signal."))


class TestSegmenterCutSupport(unittest.TestCase):
    def test_word_clock_behind_stretches_forward(self):
        seg = StablePrefixSegmenter(BLineConfig())
        seg.update(ASRUpdate(text="one two three four",
                             stable_chars=len("one two three four"),
                             confidence=1.0), 5.0)
        seg.pop()
        # The next commit carries a word clock that is behind the previous
        # caption's end; the caption must stretch forward, not back-date.
        seg.update(ASRUpdate(text="one two three four five six",
                             stable_chars=len("one two three four five six"),
                             confidence=1.0), 6.0, end_sec=1.0)
        second = seg.pop()[0]
        self.assertGreaterEqual(second.t_start, 5.0)
        self.assertGreaterEqual(second.t_end - second.t_start, 0.44)

    def test_end_hint_places_the_boundary(self):
        seg = StablePrefixSegmenter(BLineConfig())
        seg.note_speech(True, 0.0, 0.0)
        text = "one two three"
        seg.update(ASRUpdate(text=text, stable_chars=len(text), confidence=1.0),
                   5.0, end_sec=2.0)
        segs = seg.pop()
        self.assertEqual(len(segs), 1)
        self.assertAlmostEqual(segs[0].t_end, 2.0)

    def test_last_word_time_sets_t_end(self):
        seg = StablePrefixSegmenter(BLineConfig())
        seg.note_speech(True, 0.0, 0.0)
        words = [("ONE", 0.4), ("TWO", 1.7)]
        seg.update(ASRUpdate(text="ONE TWO", stable_chars=7, confidence=1.0,
                             words=words), 3.0)
        self.assertAlmostEqual(seg.pop()[0].t_end, 1.7,
                               msg="t_end must come from the last word, not the commit")

    def test_consecutive_captions_never_overlap(self):
        seg = StablePrefixSegmenter(BLineConfig())
        seg.note_speech(True, 0.0, 0.0)
        seg.update(ASRUpdate(text="ONE TWO", stable_chars=7, confidence=1.0,
                             words=[("ONE", 0.4), ("TWO", 1.7)]), 3.0)
        first = seg.pop()[0]
        # A VAD onset from before the first caption ended must not be reused.
        seg.note_speech(True, 1.2, 1.2)
        seg.update(ASRUpdate(text="ONE TWO THREE", stable_chars=13,
                             confidence=1.0,
                             words=[("ONE", 0.4), ("TWO", 1.7),
                                    ("THREE", 2.6)]), 4.0)
        second = seg.pop()[0]
        self.assertGreaterEqual(second.t_start, first.t_end)
        self.assertAlmostEqual(second.t_end, 2.6)

    def test_semantic_prefix_is_not_replayed_as_draft(self):
        seg = StablePrefixSegmenter(BLineConfig())
        seg.update(ASRUpdate(text="ONE TWO THREE FOUR", stable_chars=7,
                             confidence=1.0), 2.0)
        self.assertEqual(seg.partial, "THREE FOUR")
        self.assertEqual(len(seg.pop()), 1)

        # The recognizer still reports stable_chars=0; that must not undo the
        # cut or commit the same text twice.
        seg.update(ASRUpdate(text="ONE TWO THREE FOUR FIVE", stable_chars=0,
                             confidence=1.0), 3.0)
        self.assertEqual(seg.pop(), [])
        self.assertEqual(seg.partial, "THREE FOUR FIVE")


class _NoEndpointASR:
    def reset(self):
        pass

    def stream(self, samples, start_sec, end_sec):
        return ASRUpdate(text="", stable_chars=0, confidence=1.0)


class _ForceASR(_NoEndpointASR):
    def __init__(self, text="one two"):
        self.text = text
        self.forced = 0

    def force_finalize(self):
        self.forced += 1
        return ASRUpdate(text=self.text, stable_chars=len(self.text),
                         confidence=1.0, finalized=True)


class TestPipelineSemanticCut(unittest.TestCase):
    def test_confirmed_cut_emits_before_the_draft_ends(self):
        cfg = _cfg(semantic_lookahead_words=3)
        pipe = SubtitlePipeline(cfg, _NoEndpointASR(), IdentityMT(),
                                punct=_PunctAfterWord("it"))
        update = ASRUpdate(text=DRAFT, stable_chars=0, confidence=1.0)

        def feed(now):
            # Mirrors SubtitlePipeline._flush_chunk: update, then pop + emit.
            pipe._feed_segmenter(update, now)
            for seg in pipe.segmenter.pop():
                pipe._emit(seg)

        feed(5.0)
        self.assertEqual(pipe.events, [], "one sighting is not a cut")
        self.assertEqual(pipe.segmenter.partial, DRAFT)

        feed(5.2)
        self.assertEqual(len(pipe.events), 1)
        event = pipe.events[0]
        plain = event.text_en.lower().rstrip(".,!?")
        self.assertTrue(plain.startswith("so now we sample"))
        self.assertTrue(plain.endswith("reconstruct it"))
        self.assertLess(event.t_end, 5.2, "t_end must be the cut, not the commit")
        self.assertEqual(pipe.segmenter.partial.lower(),
                         "the fourier transform tells us which frequencies")

    def test_semantic_cut_uses_the_word_time(self):
        cfg = _cfg(semantic_lookahead_words=3)
        pipe = SubtitlePipeline(cfg, _NoEndpointASR(), IdentityMT(),
                                punct=_PunctAfterWord("it"))
        words = [(w, 0.3 * i) for i, w in enumerate(DRAFT.split())]
        update = ASRUpdate(text=DRAFT, stable_chars=0, confidence=1.0,
                           words=words)
        for now in (5.0, 5.2):
            pipe._feed_segmenter(update, now)
            for seg in pipe.segmenter.pop():
                pipe._emit(seg)
        it = [w for w, _ in words].index("it")
        self.assertAlmostEqual(pipe.events[0].t_end, words[it][1])

    def test_forced_commit_backs_off_to_a_pause(self):
        cfg = BLineConfig(max_seg_seconds=10.0, force_pause_ms=400,
                          force_min_chars=5)
        asr = _ForceASR()
        pipe = SubtitlePipeline(cfg, asr, IdentityMT())
        text = "one two three four five six"
        words = [("one", 0.5), ("two", 0.9), ("three", 1.4), ("four", 2.0),
                 ("five", 2.4), ("six", 2.8)]
        pipe._last_update = ASRUpdate(text=text, stable_chars=0,
                                      confidence=1.0, words=words)
        pipe.segmenter.partial = text
        pipe.segmenter._draft_since = 0.0
        pipe._maybe_force_finalize(10.1)

        self.assertEqual(asr.forced, 0, "a pause cut is not a hard finalize")
        self.assertEqual(pipe.pause_cut_count, 1)
        self.assertEqual(len(pipe.events), 1)
        # The 0.6 s breath after "three" wins over the 0.4 s gaps later on, and
        # the shallow gap before "six" is refused because it would leave a
        # three-character caption ("six") of its own.
        self.assertAlmostEqual(pipe.events[0].t_end, 1.4)
        self.assertEqual(pipe.segmenter.partial, "four five six")

    def test_no_pause_falls_back_to_the_hard_cut(self):
        cfg = BLineConfig(max_seg_seconds=10.0, force_pause_ms=400)
        asr = _ForceASR(text="one two")
        pipe = SubtitlePipeline(cfg, asr, IdentityMT())
        pipe._last_update = ASRUpdate(
            text="one two", stable_chars=0, confidence=1.0,
            words=[("one", 0.5), ("two", 0.6)])
        pipe.segmenter.partial = "one two"
        pipe.segmenter._draft_since = 0.0
        pipe._maybe_force_finalize(10.1)

        self.assertEqual(asr.forced, 1)
        self.assertEqual(pipe.pause_cut_count, 0)
        self.assertEqual(len(pipe.events), 1)

    def test_semantic_cuts_use_asr_text_without_a_model(self):
        cfg = BLineConfig(semantic_cuts=True)
        pipe = SubtitlePipeline(cfg, _NoEndpointASR(), IdentityMT(), punct=None)
        self.assertIsNotNone(pipe.semantic)
        self.assertEqual(pipe.semantic.source, "asr")

    def test_period_plus_pause_emits_with_one_feed(self):
        cfg = _cfg(semantic_source="asr", semantic_lookahead_words=3)
        text = "we sample the signal. The fourier transform shows which frequencies"
        words = []
        t = 0.0
        for w in text.split():
            if words:
                t += 0.5 if words[-1][0] == "signal." else 0.05
            words.append((w, t))
        pipe = SubtitlePipeline(cfg, _NoEndpointASR(), IdentityMT(), punct=None)
        pipe._feed_segmenter(
            ASRUpdate(text=text, stable_chars=0, confidence=1.0, words=words),
            5.0)
        for seg in pipe.segmenter.pop():
            pipe._emit(seg)
        # The semantic cut commits only the prefix; the remainder stays a draft.
        self.assertEqual(len(pipe.events), 1)
        self.assertTrue(pipe.events[0].text_en.rstrip(". ").endswith("signal"))
        self.assertEqual(pipe.semantic_acoustic_cut_count, 1)


class _MarkAfter:
    """Punctuate from clean text: '.' after each given word, nothing else.

    Records every input so a test can assert the ASR's own marks were
    stripped before the restorer ran.
    """

    def __init__(self, *words):
        self.words = {w.lower() for w in words}
        self.inputs = []

    def apply(self, text):
        self.inputs.append(text)
        out = []
        for w in text.split():
            mark = "." if w.lower() in self.words else ""
            out.append(w + mark)
        return " ".join(out)

    restore = apply


FOSSIL = ("we moved away from fossil. Fuels and then the program "
          "ended here today")


class TestSemanticVerify(unittest.TestCase):
    """An ASR mark is a hypothesis; the restorer gets the final say."""

    def _words(self, text, pause_after=None, pause=0.5):
        words, t = [], 0.0
        for w in text.split():
            if words:
                t += pause if words[-1][0] == pause_after else 0.05
            words.append((w, t))
        return words

    def test_model_source_strips_asr_marks_before_repunctuating(self):
        punct = _MarkAfter("fuels")
        cutter = SemanticCutter(punct, _cfg(semantic_source="model",
                                            semantic_lookahead_words=4))
        cutter.feed(FOSSIL, 1.0)
        self.assertIn("fossil", punct.inputs[0])
        self.assertNotIn("fossil.", punct.inputs[0],
                         "the recognizer's premature period must be stripped")

    def test_model_source_cuts_where_the_model_agrees_not_the_asr(self):
        punct = _MarkAfter("fuels")
        cutter = SemanticCutter(punct, _cfg(semantic_source="model",
                                            semantic_confirm=1,
                                            semantic_lookahead_words=4))
        cut = cutter.feed(FOSSIL, 1.0)
        self.assertGreater(cut, 0)
        self.assertTrue(FOSSIL[:cut].lower().rstrip().endswith("fuels"),
                        "cut must follow the model's mark, not Kroko's")

    def test_verify_drops_an_asr_mark_the_model_disagrees_with(self):
        punct = _MarkAfter("today")          # model sees no end at "fossil"
        cutter = SemanticCutter(punct, _cfg(semantic_source="asr",
                                            semantic_lookahead_words=4,
                                            semantic_agree_pause_ms=120.0))
        words = self._words(FOSSIL, pause_after="fossil.")
        self.assertEqual(cutter.feed(FOSSIL, 1.0, words=words), 0)
        self.assertEqual(cutter.feed(FOSSIL, 1.5, words=words), 0)

    def test_verify_accepts_a_mark_the_model_still_places(self):
        punct = _MarkAfter("fossil", "today")
        cutter = SemanticCutter(punct, _cfg(semantic_source="asr",
                                            semantic_lookahead_words=4,
                                            semantic_agree_pause_ms=120.0))
        words = self._words(FOSSIL, pause_after="fossil.")
        cut = cutter.feed(FOSSIL, 1.0, words=words)
        self.assertGreater(cut, 0)
        self.assertTrue(FOSSIL[:cut].rstrip().endswith("fossil."))

    def test_without_verification_the_asr_mark_still_cuts(self):
        punct = _MarkAfter("today")
        cutter = SemanticCutter(punct, _cfg(semantic_source="asr",
                                            semantic_lookahead_words=4,
                                            semantic_verify=False,
                                            semantic_agree_pause_ms=120.0))
        words = self._words(FOSSIL, pause_after="fossil.")
        self.assertGreater(cutter.feed(FOSSIL, 1.0, words=words), 0)

    def test_verify_failure_to_repunctuate_holds_the_cut(self):
        class Boom:
            def apply(self, text):
                raise RuntimeError("boom")

        cutter = SemanticCutter(Boom(), _cfg(semantic_source="asr",
                                             semantic_lookahead_words=4))
        self.assertEqual(cutter.feed(FOSSIL, 1.0), 0)
        self.assertEqual(cutter.feed(FOSSIL, 1.5), 0)


class TestDisplayRemark(unittest.TestCase):
    def test_emit_repunctuates_from_clean_text(self):
        from b_line.types import Segment
        pipe = SubtitlePipeline(_cfg(), _NoEndpointASR(), IdentityMT(),
                                punct=_MarkAfter("there"))
        seg = Segment(0, 0.0, 3.0,
                      "moved away from fossil. fuels and ended there.", 1.0)
        pipe._emit(seg)
        text = pipe.events[0].text_en
        self.assertNotIn("fossil.", text,
                         "a premature period must not survive to the screen")
        self.assertTrue(text.endswith("there."))
        self.assertNotIn("..", text)


class TestSentenceUnits(unittest.TestCase):
    """Emit-time splitting: one sentence per caption."""

    def test_split_at_marks_only(self):
        from b_line.sentence import split_sentence_units
        parts = split_sentence_units(
            "the board met today. it approved the budget. nobody objected")
        self.assertEqual(parts, [
            "the board met today.",
            "it approved the budget.",
            "nobody objected",
        ])

    def test_no_marks_is_one_piece(self):
        from b_line.sentence import split_sentence_units
        self.assertEqual(split_sentence_units("no marks in here at all"),
                         ["no marks in here at all"])

    def test_single_word_piece_is_merged_with_neighbour(self):
        from b_line.sentence import split_sentence_units
        parts = split_sentence_units(
            "he agreed. yes. nvidia said nothing at all.")
        self.assertEqual(parts, [
            "he agreed. yes.",
            "nvidia said nothing at all.",
        ])

    def test_emit_splits_a_multi_sentence_commit(self):
        from b_line.types import Segment
        pipe = SubtitlePipeline(_cfg(), _NoEndpointASR(), IdentityMT(),
                                punct=None)
        seg = Segment(0, 10.0, 16.0,
                      "we begin now. the board reinstated him. shares jumped.",
                      1.0)
        pipe._emit(seg)
        self.assertEqual([e.text_en for e in pipe.events], [
            "we begin now.", "the board reinstated him.", "shares jumped.",
        ])
        t0s = [e.t_start for e in pipe.events]
        t1s = [e.t_end for e in pipe.events]
        self.assertEqual(t0s[0], 10.0)
        self.assertAlmostEqual(t1s[-1], 16.0)
        self.assertLessEqual(t0s[1], t1s[0] + 1e-9)
        self.assertLessEqual(t0s[2], t1s[1] + 1e-9)

    def test_tail_guard_refuses_a_function_word_end(self):
        text = ("nvidia's board has reinstated the chief executive less than "
                "a week after the talks with the lawyers")
        punct = _MarkAfter("has")
        cutter = SemanticCutter(punct, _cfg(semantic_source="model",
                                            semantic_confirm=1,
                                            semantic_lookahead_words=4))
        self.assertEqual(cutter.feed(text, 1.0), 0)

    def test_tail_guard_can_be_disabled(self):
        text = ("nvidia's board has reinstated the chief executive less than "
                "a week after the talks with the lawyers")
        punct = _MarkAfter("has")
        cutter = SemanticCutter(punct, _cfg(semantic_source="model",
                                            semantic_confirm=1,
                                            semantic_lookahead_words=4,
                                            semantic_tail_guard=False))
        self.assertGreater(cutter.feed(text, 1.0), 0)


class TestCutSpacing(unittest.TestCase):
    """Two caption ends closer than the gap are one boundary, not two."""

    TEXT = ("we sample the signal. The fourier transform shows which "
            "frequencies are present and how much energy")

    @staticmethod
    def _words(signal_end):
        words, t = [], 0.0
        for w in TestCutSpacing.TEXT.split():
            t += 0.3
            words.append([w, t])
        idx = [w for w, _ in words].index("signal.")
        words[idx][1] = signal_end
        return [tuple(w) for w in words]

    def _feed(self, pipe, signal_end):
        pipe._feed_segmenter(
            ASRUpdate(text=self.TEXT, stable_chars=0, confidence=1.0,
                      words=self._words(signal_end)),
            signal_end + 0.2)
        for seg in pipe.segmenter.pop():
            pipe._emit(seg)
        return pipe.events

    def test_cut_within_the_gap_is_held(self):
        cfg = _cfg(semantic_lookahead_words=3, semantic_confirm=1)
        pipe = SubtitlePipeline(cfg, _NoEndpointASR(), IdentityMT(),
                                punct=_PunctAfterWord("signal"))
        pipe.segmenter._last_end = 10.0
        self.assertEqual(self._feed(pipe, 10.2), [])

    def test_cut_beyond_the_gap_goes_through(self):
        cfg = _cfg(semantic_lookahead_words=3, semantic_confirm=1)
        pipe = SubtitlePipeline(cfg, _NoEndpointASR(), IdentityMT(),
                                punct=_PunctAfterWord("signal"))
        pipe.segmenter._last_end = 9.0
        events = self._feed(pipe, 10.2)
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0].text_en.rstrip(". ").endswith("signal"))

    def test_mid_word_offset_snaps_back(self):
        draft = "we met Empl oyees today"
        self.assertEqual(SubtitlePipeline._snap_to_word(draft, 9), 7)

    def test_offset_after_a_mark_is_kept(self):
        draft = "we met. Empl oyees today"
        self.assertEqual(SubtitlePipeline._snap_to_word(draft, 7), 7)


if __name__ == "__main__":
    unittest.main()
