"""Offline check of the semantic + acoustic sentence cuts.

No model, no audio device: a scripted recognizer reveals two utterances and a
push source feeds silence. The first case keeps Kroko-style punctuation (the
semantic layer must cut each sentence out of the longer draft); the second
strips it (the acoustic endpoint/force path must still produce captions).

Run from the project root:

    python tools/verify_semantic.py
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, ".")

from b_line.asr import ScriptedASR                      # noqa: E402
from b_line.config import BLineConfig                   # noqa: E402
from b_line.mt import IdentityMT                        # noqa: E402
from b_line.pipeline import SubtitlePipeline            # noqa: E402
from b_line.sources import StreamingFrameSource         # noqa: E402

SCRIPT = [
    (0.2, 4.0, "Good morning everyone. Today we look at sampling "
               "and the Fourier transform.", 0.95),
    (4.5, 8.0, "The signal is sampled at forty eight kilohertz. "
               "It is then filtered and downsampled.", 0.95),
]


def run(script, seconds, **cfg_kw):
    cfg = BLineConfig(semantic_source="asr", semantic_lookahead_words=3,
                      semantic_min_chars=10, semantic_confirm=2,
                      semantic_step_chars=1, semantic_step_sec=0.0,
                      stability_delay_ms=120.0, **cfg_kw)
    src = StreamingFrameSource(cfg, max_buffer_sec=20.0)
    for _ in range(int(seconds * 100)):
        src.push(np.zeros(cfg.hop_len, dtype=np.float32), channels=1)
    src.finish()
    pipe = SubtitlePipeline(cfg, ScriptedASR(script, cfg), IdentityMT())
    return pipe, pipe.run(src)


def main() -> int:
    failures = []

    pipe, events = run(SCRIPT, 8.0)
    print("case 1 -- punctuation kept (Kroko-style):")
    for e in events:
        print(f"  [{e.t_start:5.2f}-{e.t_end:5.2f}] {e.text_en}")
    print(f"  semantic cuts={pipe.semantic_cut_count} "
          f"acoustic={pipe.semantic_acoustic_cut_count} "
          f"pause={pipe.pause_cut_count}")
    if pipe.semantic_cut_count < 1:
        failures.append("semantic layer never cut a clearly punctuated draft")
    if len(events) < 4:
        failures.append("expected four sentence captions, got "
                        f"{len(events)}")
    for e in events:
        text = e.text_en.strip()
        if not text:
            failures.append("empty caption emitted")
        elif not (text[0].isupper() and text[-1] in ".!?"):
            failures.append(f"caption is not a sentence: {text!r}")

    plain = [(t0, t1, text.replace(".", "").replace("!", "")
              .replace("?", "").upper(), conf)
             for t0, t1, text, conf in SCRIPT]
    pipe2, events2 = run(plain, 9.0, max_seg_seconds=3.0)
    print("case 2 -- punctuation stripped (old-model behaviour):")
    for e in events2:
        print(f"  [{e.t_start:5.2f}-{e.t_end:5.2f}] {e.text_en}")
    print(f"  semantic cuts={pipe2.semantic_cut_count} "
          f"acoustic={pipe2.semantic_acoustic_cut_count} "
          f"pause={pipe2.pause_cut_count}")
    if pipe2.semantic_cut_count != 0:
        failures.append("semantic layer cut text that has no punctuation")
    if not events2:
        failures.append("acoustic fallback produced no captions")

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  -", f)
        return 1
    print("\nPASS: semantic cuts fire on marked text; unmarked text still "
          "yields captions through the acoustic path.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
