"""Stream a 16-bit PCM WAV into live_demo --pcm-stdin at real time.

The Jetson has no ffmpeg, so this replaces

    ffmpeg -re -i file.wav -f s16le -ar 16000 -ac 1 - | live_demo --pcm-stdin

with the Python standard library. The file must be 16-bit PCM; stereo is
downmixed to mono; the sample rate must already match (convert once,
upstream: ffmpeg -ac 1 -ar 16000). Pacing is wall-clock based, so the reader
sees the file arrive at speaking speed, exactly like a live source.

Usage:
    .venv/bin/python tools/stream_wav.py runs/clip_16k.wav \
        | .venv/bin/python scripts/live_demo.py --pcm-stdin ...
"""
from __future__ import annotations

import argparse
import array
import os
import sys
import time
import wave


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("wav", help="16-bit PCM wav file")
    ap.add_argument("--rate", type=int, default=16000,
                    help="expected sample rate (default 16000)")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="playback speed multiplier (default 1.0 = real time)")
    ap.add_argument("--chunk-ms", type=int, default=20,
                    help="write size in milliseconds (default 20)")
    args = ap.parse_args(argv)
    if args.speed <= 0:
        raise SystemExit("--speed must be positive")
    try:
        return _stream(args)
    except BrokenPipeError:
        # The reader exited first (Ctrl-C or --max-seconds): not an error.
        # Point stdout at /dev/null so the interpreter's final flush stays quiet.
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except OSError:
            pass
        return 0


def _stream(args) -> int:
    with wave.open(args.wav, "rb") as w:
        if w.getsampwidth() != 2:
            raise SystemExit("only 16-bit PCM wav is supported")
        rate = w.getframerate()
        if rate != args.rate:
            raise SystemExit(
                f"{args.wav} is {rate} Hz; convert it to {args.rate} Hz first")
        channels = w.getnchannels()
        if channels not in (1, 2):
            raise SystemExit(f"{channels} channels; need mono or stereo")

        per_chunk = max(1, int(rate * args.chunk_ms / 1000))
        out = sys.stdout.buffer
        t0 = time.monotonic()
        sent = 0
        while True:
            data = w.readframes(per_chunk)
            if not data:
                break
            if channels == 2:
                a = array.array("h", data)
                mixed = array.array(
                    "h", ((a[i] + a[i + 1]) // 2
                          for i in range(0, len(a) - 1, 2)))
                data = mixed.tobytes()
            out.write(data)
            out.flush()
            sent += per_chunk
            delay = t0 + sent / (rate * args.speed) - time.monotonic()
            if delay > 0:
                time.sleep(delay)
    # Give the reader a moment to drain the last hops.
    time.sleep(0.3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
