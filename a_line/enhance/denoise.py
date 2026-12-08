"""C chain: pretrained causal speech enhancement behind the Enhancer API.

`sherpa_onnx.OnlineSpeechDenoiser` runs GTCRN / DPDFNet / VoxLock models that are
causal and streaming, but it consumes fixed-size frames. For the 16 kHz models
`frame_shift_in_samples` is 160 samples (10 ms), and the very first frame
produces no audio while the model fills its context. This class owns that
framing, so the rest of the pipeline can keep handing it arbitrary blocks.

Contract kept on purpose:

* `process()` returns exactly len(samples) samples, so `EnhancedFrameSource`
  can re-slice the block back onto the original frames.
* the model's one-frame delay is paid once, as silence at the start; after that
  the stream is sample-aligned with the input. The delay is exposed through
  `algorithmic_delay_ms` and must be reported separately from network and
  buffering delay in the A/B/C comparison.
* `reset()` drops both the model state and the framing buffers, which is what a
  packet gap should do.
"""
from __future__ import annotations

import os

import numpy as np

from .base import Enhancer

_KINDS = ("gtcrn", "dpdfnet", "voxlock")


def default_model_path(root: str = "models/denoise") -> str:
    """First denoiser found under models/denoise; GTCRN preferred."""
    for name in ("gtcrn_simple.onnx", "dpdfnet2.onnx", "voxlock.onnx"):
        path = os.path.join(root, name)
        if os.path.exists(path):
            return path
    raise SystemExit(
        "no denoiser model under %s; pass --denoise-model or download "
        "gtcrn_simple.onnx / dpdfnet2.onnx from the sherpa-onnx "
        "'speech-enhancement-models' release" % root)


def guess_kind(model_path: str, kind: str = "auto") -> str:
    if kind != "auto":
        if kind not in _KINDS:
            raise SystemExit("unknown denoiser kind %r (expected auto/%s)"
                             % (kind, "/".join(_KINDS)))
        return kind
    base = os.path.basename(model_path).lower()
    for name in _KINDS:
        if name in base:
            return name
    raise SystemExit(
        "cannot tell the denoiser kind from %r; pass --denoise-kind %s"
        % (os.path.basename(model_path), "/".join(_KINDS)))


class SherpaDenoiser(Enhancer):
    name = "denoise"

    def __init__(self, model_path: str, kind: str = "auto", num_threads: int = 2,
                 provider: str = "cpu", sample_rate: int = 16000):
        import sherpa_onnx as so  # local: the A and B chains must not need it

        self.kind = guess_kind(model_path, kind)
        self.model_path = model_path
        self.num_threads = int(num_threads)
        self.provider = provider

        sub = {
            "gtcrn": so.OfflineSpeechDenoiserGtcrnModelConfig,
            "dpdfnet": so.OfflineSpeechDenoiserDpdfNetModelConfig,
            "voxlock": so.OfflineSpeechDenoiserVoxLockModelConfig,
        }[self.kind](model=model_path)
        cfg = so.OnlineSpeechDenoiserConfig(
            model=so.OfflineSpeechDenoiserModelConfig(
                **{self.kind: sub},
                num_threads=self.num_threads,
                provider=provider,
            )
        )
        self._den = so.OnlineSpeechDenoiser(cfg)

        self.frame_shift = int(self._den.frame_shift_in_samples)
        self.model_rate = int(self._den.sample_rate)
        if int(sample_rate) != self.model_rate:
            raise SystemExit(
                "denoiser %s runs at %d Hz but the pipeline is at %d Hz"
                % (os.path.basename(model_path), self.model_rate, sample_rate))

        self.algorithmic_delay_ms = 1000.0 * self.frame_shift / self.model_rate
        self._in = np.zeros(0, dtype=np.float32)       # samples not yet framed
        self._pending = np.zeros(0, dtype=np.float32)  # denoised, not yet emitted
        self._silence = self.frame_shift               # model delay, paid once
        self.frames = 0

    def describe(self) -> dict:
        return {
            "model": os.path.basename(self.model_path),
            "kind": self.kind,
            "frame_shift": self.frame_shift,
            "delay_ms": self.algorithmic_delay_ms,
            "threads": self.num_threads,
        }

    def reset(self) -> None:
        self._den.reset()
        self._in = np.zeros(0, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        self._silence = self.frame_shift

    def process(self, samples: np.ndarray) -> np.ndarray:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = len(x)
        if n == 0:
            return x

        self._in = np.concatenate((self._in, x)) if self._in.size else x.copy()
        while self._in.size >= self.frame_shift:
            frame = self._in[: self.frame_shift]
            self._in = self._in[self.frame_shift:]
            y = np.asarray(
                self._den.run(frame, self.model_rate).samples, dtype=np.float32
            ).reshape(-1)
            if y.size:
                self._pending = (np.concatenate((self._pending, y))
                                 if self._pending.size else y)
            self.frames += 1

        out = np.zeros(n, dtype=np.float32)
        pos = min(self._silence, n)
        self._silence -= pos
        take = min(self._pending.size, n - pos)
        if take:
            out[pos:pos + take] = self._pending[:take]
            self._pending = self._pending[take:]
        return out

    def close(self) -> None:
        den = getattr(self, "_den", None)
        if den is None:
            return
        try:
            den.flush()
        except Exception:
            pass
        self._den = None
