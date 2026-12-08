#!/usr/bin/env python3
"""Load the MT backend, report the real device, and time a few sentences.

Two backends are covered:

  ct2   CTranslate2 (int8 on CPU, int8_float16 on CUDA). This is the Jetson
        deployment path: no torch at inference time, only ctranslate2 plus the
        Marian tokenizer. The model must be converted once with
        scripts/convert_mt_ct2.py.
  opus  torch + transformers MarianMT. The desktop baseline, and the
        reference the ct2 numbers are compared against.

``--backend auto`` (default) picks ct2 when models/opus-mt-en-zh-ct2 exists,
otherwise opus. ``--device auto`` (default) picks cuda when the CTranslate2
build reports a CUDA device. It answers four questions at once: does the model
directory load, which device is actually used, how many milliseconds per
sentence does that cost, and -- with ``--compare`` -- what the GPU buys over
the CPU for the same sentences on the same model.

Examples:
  python scripts/check_mt.py                              # auto on this machine
  python scripts/check_mt.py --backend ct2 --threads 6    # Jetson, 6 CPU cores
  python scripts/check_mt.py --backend ct2 --device cuda --beams 4
  python scripts/check_mt.py --backend ct2 --compare      # cpu int8 vs cuda
  python scripts/check_mt.py --backend ct2 --compute-type int8_float16
  python scripts/check_mt.py --backend opus --device cuda --beams 1
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SENTENCES = [
    "Welcome to digital signal processing.",
    "Today we study streaming speech recognition.",
    "Please mind the packet loss gaps.",
    "The instructor will now derive the Wiener filter step by step.",
]


def _default_model(backend: str) -> str:
    if backend == "ct2":
        return str(ROOT / "models" / "opus-mt-en-zh-ct2")
    return str(ROOT / "models" / "opus-mt-en-zh")


def _resolve_backend(choice: str) -> str:
    if choice != "auto":
        return choice
    if Path(_default_model("ct2")).is_dir():
        return "ct2"
    return "opus"


def _stats(times):
    ordered = sorted(times)
    mean = sum(ordered) / len(ordered)
    index = max(0, min(len(ordered) - 1, int(round(0.95 * len(ordered))) - 1))
    return mean, ordered[index], ordered[-1]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--backend", choices=["auto", "ct2", "opus"], default="auto")
    ap.add_argument("--model", default=None,
                    help="model directory (default: models/opus-mt-en-zh-ct2 "
                         "for ct2, models/opus-mt-en-zh for opus)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="auto (default) uses cuda when this CTranslate2 build "
                         "has a CUDA device")
    ap.add_argument("--compute-type", default="auto",
                    help="ct2 only: auto (default; int8 on cpu, int8_float16 "
                         "on cuda), int8, int8_float16, float16, float32, ...")
    ap.add_argument("--threads", type=int, default=0,
                    help="ct2 only: intra-op threads (0 = let CTranslate2 "
                         "decide; use the physical core count on the Jetson)")
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=1,
                    help="run the sentence list this many times; the backend is "
                         "warmed up once before timing starts")
    ap.add_argument("--compare", action="store_true",
                    help="ct2 only: time the same sentences on cpu (int8) and "
                         "cuda (auto compute type) and report the speedup")
    ap.add_argument("--sentence", action="append",
                    help="use this sentence instead of the built-in list "
                         "(repeatable)")
    args = ap.parse_args(argv)

    backend = _resolve_backend(args.backend)
    model = args.model or _default_model(backend)
    sentences = args.sentence or SENTENCES

    if backend == "ct2":
        try:
            import ctranslate2
        except ImportError as exc:
            raise SystemExit(
                f"ctranslate2 is not installed: {exc}\n"
                "  pip install ctranslate2 transformers sentencepiece"
            )
        from b_line.mt import CT2MT, cuda_device_name

        try:
            cuda_count = int(ctranslate2.get_cuda_device_count())
        except Exception:
            cuda_count = 0
        print(f"ctranslate2 {ctranslate2.__version__}  cuda_devices={cuda_count}"
              + (f"  gpu={cuda_device_name()}" if cuda_count else ""))

        def build_mt(device, compute_type):
            return CT2MT(
                model_dir=model,
                device=device,
                compute_type=compute_type,
                beam_size=args.beams,
                max_decoding_length=args.max_length,
                intra_threads=args.threads,
            )

        def bench(mt, verbose=False):
            times, outputs = [], []
            for _ in range(max(1, args.repeat)):
                for sentence in sentences:
                    t0 = time.perf_counter()
                    zh, conf = mt.translate(sentence)
                    dt = time.perf_counter() - t0
                    times.append(dt)
                    outputs.append(zh)
                    if verbose:
                        print(f"{dt * 1000:7.0f} ms  conf={conf:.3f}")
                        print(f"     en: {sentence}")
                        print(f"     zh: {zh or '<empty>'}")
            return times, outputs

        def time_one(device, compute_type, verbose):
            t0 = time.perf_counter()
            try:
                mt = build_mt(device, compute_type)
            except Exception as exc:
                raise SystemExit(f"cannot build CT2MT on {device}: {exc}")
            load_s = time.perf_counter() - t0
            try:
                warm_s = mt.warmup()
            except Exception as exc:
                raise SystemExit(f"CT2MT warm-up failed on {device}: {exc}")
            print(mt.describe()
                  + (f"  gpu={mt.cuda_name}" if mt.cuda_name else ""))
            print(f"model loaded in {load_s:.2f}s  warmup {warm_s * 1000:.0f} ms"
                  f"  dir={model}")
            times, outputs = bench(mt, verbose=verbose)
            mean, p95, worst = _stats(times)
            print(f"mean {mean * 1000:.0f} ms  p95 {p95 * 1000:.0f} ms  "
                  f"max {worst * 1000:.0f} ms over {len(times)} sentences")
            return mt, times, outputs

        if args.compare:
            results = {}
            for label, device, ctype in (("cpu", "cpu", "int8"),
                                         ("cuda", "cuda", "auto")):
                print(f"\n=== {label} ===")
                try:
                    results[label] = time_one(device, ctype, verbose=False)
                except SystemExit as exc:
                    print(f"{label}: unavailable -- {exc}")
            if "cpu" in results and "cuda" in results:
                cpu_mean = _stats(results["cpu"][1])[0]
                gpu_mean = _stats(results["cuda"][1])[0]
                speedup = cpu_mean / gpu_mean if gpu_mean > 0 else float("inf")
                same = sum(1 for a, b in zip(results["cpu"][2],
                                             results["cuda"][2]) if a == b)
                total = len(results["cpu"][2])
                print(f"\nspeedup cpu/cuda = {speedup:.2f}x (mean); "
                      f"identical translations {same}/{total}")
                print("record: device, compute_type, beam, threads, mean/p95 "
                      "ms, and the identical-translation count")
            return 0

        time_one(args.device, args.compute_type, verbose=True)
        return 0

    # opus backend
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(f"torch is not installed: {exc}")
    print(f"torch {torch.__version__}  "
          f"cuda_available={torch.cuda.is_available()}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "this torch build has no CUDA (the version above ends in +cpu, "
            "or the driver is missing).\n"
            "On the Jetson use NVIDIA's wheel, e.g.:\n"
            "  pip install torch --index-url "
            "https://pypi.jetson-ai-lab.io/jp6/cu126\n"
            "Or use the ct2 backend, which needs no torch at all."
        )
    if torch.cuda.is_available():
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    from b_line.mt import OpusMT

    device = None if args.device == "auto" else args.device
    t0 = time.perf_counter()
    try:
        mt = OpusMT(
            model_name=model,
            device=device,
            max_length=args.max_length,
            num_beams=args.beams,
        )
    except Exception as exc:
        raise SystemExit(f"cannot build OpusMT: {exc}")
    load_s = time.perf_counter() - t0
    try:
        warm_s = mt.warmup()
    except Exception as exc:
        raise SystemExit(f"OpusMT warm-up failed: {exc}")
    print(f"model loaded in {load_s:.2f}s  device={mt._device}  "
          f"beams={mt.num_beams}  dir={model}  warmup {warm_s * 1000:.0f} ms")

    times = []
    for r in range(max(1, args.repeat)):
        for sentence in sentences:
            t = time.perf_counter()
            zh, conf = mt.translate(sentence)
            dt = time.perf_counter() - t
            times.append(dt)
            if r == 0 or args.repeat == 1:
                print(f"{dt * 1000:7.0f} ms  conf={conf:.3f}")
                print(f"     en: {sentence}")
                print(f"     zh: {zh or '<empty>'}")
            else:
                print(f"{dt * 1000:7.0f} ms  {zh}")

    if times:
        mean, p95, worst = _stats(times)
        print(f"\nmean {mean * 1000:.0f} ms  p95 {p95 * 1000:.0f} ms  "
              f"max {worst * 1000:.0f} ms over {len(times)} sentences")
        if mean > 0.5:
            print("WARNING: over 500 ms per sentence -- on-device this eats the "
                  "latency budget; try --beams 1 or a smaller/quantized model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
