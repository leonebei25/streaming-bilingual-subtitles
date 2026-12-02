#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_mic.sh - live microphone subtitle demo on Linux / Jetson.
#
# The bash counterpart of run_mic.bat. Speech from the microphone (or a
# PulseAudio monitor source, i.e. the sound the machine is playing) becomes
# English + Chinese captions printed in this terminal. Each finished sentence
# is one block: the time range it covers, the English text, and the Chinese
# translation underneath, wrapped to the terminal width.
#
# Usage:
#   ./run_mic.sh                        mic -> timestamped captions on stdout
#   ./run_mic.sh mic                    the microphone: PulseAudio's default
#                                       input source (override: PCM_SOURCE=...)
#   ./run_mic.sh devices                list input devices, then exit
#   ./run_mic.sh monitor                capture what the machine plays
#                                       (PulseAudio/PipeWire loopback)
#   ./run_mic.sh --video x.mp4          also play the video in a window
#   ./run_mic.sh --max-seconds 60       stop after 60 s
#   ./run_mic.sh --headless             do not open a window (the Jetson path;
#                                       captions are the same either way)
#   ./run_mic.sh monitor --save out.txt captions on screen + the same blocks
#                                       appended to out.txt
#
# Any argument that is not one of the commands above is passed straight
# through to scripts/live_demo.py.
#
# Environment:
#   MT=ct2|opus|auto   translation backend (default: auto -- CTranslate2 when
#                      models/opus-mt-en-zh-ct2 exists, else opus)
#   PYTHON=...         interpreter to use (default: .venv, then python3)
#   PCM_SOURCE=...     monitor source name for the "monitor" command
# ---------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"

# Never pick up ~/.local packages: on the Jetson those are a stale mix built
# against numpy 1.x (transformers/torch/sklearn) and they break the venv.
export PYTHONNOUSERSITE=1

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
    if [ -x ".venv/bin/python" ]; then
        PY=".venv/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        PY="python3"
        echo "[run_mic] no .venv/bin/python found; using $(command -v python3)" >&2
    else
        echo "[run_mic] no python3 and no .venv; create one with:" >&2
        echo "  python3 -m venv .venv" >&2
        exit 1
    fi
fi

DEMO="scripts/live_demo.py"
MT_MODE="${MT:-auto}"

CMD="${1:-}"
case "$CMD" in
    devices|monitor|mic) shift ;;
esac

# The typewriter / full-screen panel modes were removed. Drop their flags so
# an old command line (or an old alias) keeps working instead of failing in
# argparse with "unrecognized arguments".
ARGS=()
dropped=0
while [ $# -gt 0 ]; do
    case "$1" in
        --stream|--tui) dropped=1 ;;
        --tui-cps|--tui-catchup) dropped=1; shift ;;
        *) ARGS+=("$1") ;;
    esac
    shift
done
if [ "$dropped" -eq 1 ]; then
    echo "[run_mic] --stream/--tui were removed: every finished sentence is now" >&2
    echo "           printed as one timestamped block (no animation)" >&2
fi

# Feed one PulseAudio source into the pipeline through the PCM-stdin path.
# Same streaming contract as --mic, no PortAudio in between; pipefail makes
# the pipeline status reflect either end, errexit is paused so we can report it.
run_pcm() {
    local src="$1"
    if ! command -v parec >/dev/null 2>&1; then
        echo "[run_mic] parec not found. Install pulseaudio-utils:" >&2
        echo "  sudo apt install pulseaudio-utils" >&2
        exit 1
    fi
    set +e
    parec --device="$src" --format=s16le --rate=16000 --channels=1 \
         --latency-msec=40 \
        | "$PY" "$DEMO" --pcm-stdin --mt "$MT_MODE" ${ARGS[@]+"${ARGS[@]}"}
    rc=$?
    set -e
    exit "$rc"
}

# The microphone: PCM_SOURCE wins, else PulseAudio's default source, else the
# first real input source. On this Jetson the default is the UGREEN USB
# adapter's input, named "...mono-fallback" because the card reports no input
# port -- it still captures its microphone jack.
resolve_mic() {
    local src="${PCM_SOURCE:-}"
    if [ -z "$src" ] && command -v pactl >/dev/null 2>&1; then
        src="$(pactl get-default-source 2>/dev/null || true)"
    fi
    if [ -z "$src" ] && command -v pactl >/dev/null 2>&1; then
        src="$(pactl list short sources 2>/dev/null \
               | awk '$2 ~ /^alsa_input\./ {print $2; exit}')"
    fi
    printf '%s' "$src"
}

case "$CMD" in
    devices)
        # sounddevice enumerates PortAudio devices; on PulseAudio that may not
        # include monitor sources, hence the hint below. Without libportaudio2
        # --mic cannot work at all, and the parec path below is the answer.
        if ldconfig -p 2>/dev/null | grep -q 'libportaudio'; then
            "$PY" "$DEMO" --mic-list || true
        else
            echo "PortAudio (libportaudio2) is not installed: --mic is unavailable."
            echo "Use the parec paths instead: $0 mic  or  $0 monitor"
        fi
        echo
        echo "PulseAudio / PipeWire sources (the '.monitor' one is system audio):"
        if command -v pactl >/dev/null 2>&1; then
            pactl list short sources || true
        else
            echo "  pactl not found; try: arecord -l" >&2
        fi
        exit 0
        ;;
    monitor)
        SRC="${PCM_SOURCE:-}"
        if [ -z "$SRC" ]; then
            # First monitor source that is not a ".monitor" of a null sink.
            SRC="$(pactl list short sources 2>/dev/null \
                   | awk '$2 ~ /\.monitor$/ {print $2; exit}')"
        fi
        if [ -z "$SRC" ]; then
            echo "[run_mic] no monitor source found. Use a microphone instead" >&2
            echo "           (./run_mic.sh mic) or list sources: ./run_mic.sh devices" >&2
            exit 1
        fi
        echo "[run_mic] capturing system audio from $SRC"
        run_pcm "$SRC"
        ;;
    mic)
        SRC="$(resolve_mic)"
        if [ -z "$SRC" ]; then
            echo "[run_mic] no microphone source found. List them with:" >&2
            echo "  $0 devices" >&2
            exit 1
        fi
        echo "[run_mic] capturing microphone from $SRC" >&2
        echo "           (override with PCM_SOURCE=<source>; unmute with" >&2
        echo "            pactl set-source-mute \"$SRC\" 0)" >&2
        run_pcm "$SRC"
        ;;
esac

if ! ldconfig -p 2>/dev/null | grep -q 'libportaudio'; then
    # No PortAudio (the Jetson): take the microphone through parec/PulseAudio
    # instead of failing. Same result, one less dependency.
    SRC="$(resolve_mic)"
    if [ -z "$SRC" ]; then
        echo "[run_mic] PortAudio is not installed and no microphone source" >&2
        echo "          was found. List sources with: $0 devices" >&2
        exit 1
    fi
    echo "[run_mic] PortAudio not installed: using the PulseAudio input" >&2
    echo "[run_mic] capturing microphone from $SRC" >&2
    run_pcm "$SRC"
fi

exec "$PY" "$DEMO" --mic --mt "$MT_MODE" ${ARGS[@]+"${ARGS[@]}"}
