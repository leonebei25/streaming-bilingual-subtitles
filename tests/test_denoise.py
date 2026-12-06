"""Sherpa denoiser wiring behind the Enhancer API, without sherpa-onnx.

The fake denoiser mimics the two behaviours that matter: the first frame
produces no audio, and every later frame echoes one frame shift of samples
(halved, so the data path is observable).
"""
import sys
import types
import unittest

import numpy as np

from a_line.enhance.denoise import SherpaDenoiser, guess_kind
from a_line.enhance.source import EnhancedFrameSource


class _FakeDenoisedAudio:
    def __init__(self, samples):
        self.samples = samples


class _FakeDenoiser:
    last = None

    def __init__(self, cfg):
        self.cfg = cfg
        self.frame_shift_in_samples = 160
        self.sample_rate = 16000
        self.calls = 0
        self.reset_calls = 0
        self.flush_calls = 0
        _FakeDenoiser.last = self

    def run(self, samples, sample_rate):
        self.calls += 1
        if self.calls == 1:
            return _FakeDenoisedAudio(np.zeros(0, dtype=np.float32))
        return _FakeDenoisedAudio(np.asarray(samples, dtype=np.float32) * 0.5)

    def reset(self):
        self.reset_calls += 1

    def flush(self):
        self.flush_calls += 1
        return _FakeDenoisedAudio(np.zeros(0, dtype=np.float32))


def _install_fake_sherpa():
    module = types.ModuleType("sherpa_onnx")

    class _Sub:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _ModelConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    module.OfflineSpeechDenoiserGtcrnModelConfig = _Sub
    module.OfflineSpeechDenoiserDpdfNetModelConfig = _Sub
    module.OfflineSpeechDenoiserVoxLockModelConfig = _Sub
    module.OfflineSpeechDenoiserModelConfig = _ModelConfig
    module.OnlineSpeechDenoiserConfig = _ModelConfig
    module.OnlineSpeechDenoiser = _FakeDenoiser
    sys.modules["sherpa_onnx"] = module


class TestDenoiser(unittest.TestCase):
    def setUp(self):
        self._saved = sys.modules.get("sherpa_onnx")
        _install_fake_sherpa()
        self.addCleanup(self._restore)

    def _restore(self):
        if self._saved is None:
            sys.modules.pop("sherpa_onnx", None)
        else:
            sys.modules["sherpa_onnx"] = self._saved

    def _make(self, **kw):
        return SherpaDenoiser("models/denoise/dpdfnet2.onnx", **kw)

    def test_kind_from_filename(self):
        self.assertEqual(guess_kind("gtcrn_simple.onnx"), "gtcrn")
        self.assertEqual(guess_kind("dpdfnet2.onnx"), "dpdfnet")
        self.assertEqual(guess_kind("voxlock.onnx"), "voxlock")
        self.assertEqual(guess_kind("mystery.onnx", kind="gtcrn"), "gtcrn")

    def test_unknown_kind_raises(self):
        with self.assertRaises(SystemExit):
            guess_kind("mystery.onnx")

    def test_rate_mismatch_raises(self):
        with self.assertRaises(SystemExit):
            self._make(sample_rate=8000)

    def test_same_length_and_single_leading_silence(self):
        dn = self._make()
        self.assertAlmostEqual(dn.algorithmic_delay_ms, 10.0)
        x = np.full(480, 0.5, dtype=np.float32)
        y1 = dn.process(x)
        y2 = dn.process(x)
        self.assertEqual(len(y1), 480)
        self.assertEqual(len(y2), 480)
        self.assertEqual(int(np.sum(np.abs(y1) < 1e-9)), 160)  # one shift
        self.assertEqual(int(np.sum(np.abs(y2) < 1e-9)), 0)
        self.assertTrue(np.allclose(y2, 0.25))  # fake denoiser halves

    def test_reset_repays_delay_and_clears_buffers(self):
        dn = self._make()
        dn.process(np.full(480, 0.5, dtype=np.float32))
        dn.reset()
        self.assertEqual(_FakeDenoiser.last.reset_calls, 1)
        y = dn.process(np.full(480, 0.5, dtype=np.float32))
        self.assertEqual(int(np.sum(np.abs(y) < 1e-9)), 160)

    def test_close_flushes_once_and_is_idempotent(self):
        dn = self._make()
        dn.close()
        dn.close()
        self.assertEqual(_FakeDenoiser.last.flush_calls, 1)

    def test_enhanced_source_aligns_block_to_frame_shift(self):
        class Src:
            released_sec = 1.0
            realtime = True
            duration_sec = 1.0

            def take(self, max_items=512):
                return []

            def ended(self):
                return True

        efs = EnhancedFrameSource(Src(), self._make(), 16000, block_ms=32)
        self.assertEqual(efs.block_len, 480)  # 512 rounded down to 3 frames


if __name__ == "__main__":
    unittest.main()
