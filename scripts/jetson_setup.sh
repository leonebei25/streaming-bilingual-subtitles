#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# jetson_setup.sh - one-shot setup / verification for running the bilingual
# subtitle demo on a Jetson (Linux for Tegra, aarch64).
#
# Usage (from the project root on the Jetson):
#   ./scripts/jetson_setup.sh info          # what system is this? (no changes)
#   ./scripts/jetson_setup.sh deps-offline  # venv + wheels from vendor/wheels (NO network)
#   ./scripts/jetson_setup.sh deps          # ONLINE: apt + pip from the internet
#   ./scripts/jetson_setup.sh check         # imports, model dirs, devices, assets
#   ./scripts/jetson_setup.sh               # info + deps + check
#
# Design notes:
#  * Offline is the normal path: the deployment tarball carries aarch64 wheels
#    in vendor/wheels (built by pack_wheels.ps1 on Windows), so `deps-offline`
#    installs with `pip install --no-index` and never touches the network. That
#    includes opencv-python, which does ship manylinux aarch64 wheels.
#  * `deps` (online) is only a fallback; it uses apt python3-opencv and pins
#    numpy<2 because that cv2 is built against numpy 1.x.
#  * The venv is created with --system-site-packages so JetPack packages (and
#    an apt cv2, if present) stay visible.
#  * torch is NOT installed: the demo uses the CTranslate2 MT backend
#    (models/opus-mt-en-zh-ct2), which needs only ctranslate2 + transformers
#    + sentencepiece. NVIDIA's torch wheel is a separate, much bigger install.
# ---------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."
ROOT="$PWD"

PY="${PYTHON:-}"
if [ -z "$PY" ] && [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
fi
if [ -z "$PY" ]; then
    PY="python3"
fi

say() { printf '\n=== %s ===\n' "$*"; }

do_info() {
    say "system"
    if [ -r /etc/nv_tegra_release ]; then
        head -1 /etc/nv_tegra_release
    else
        echo "not a Jetson / no /etc/nv_tegra_release"
    fi
    . /etc/os-release 2>/dev/null && echo "$PRETTY_NAME"
    echo "kernel : $(uname -r)"
    echo "arch   : $(uname -m)"
    echo "python3: $(python3 -V 2>&1)"
    echo "cores  : $(nproc)"
    free -h | head -2
    df -h "$ROOT" | tail -1

    say "network"
    if ping -c1 -W2 192.168.55.100 >/dev/null 2>&1 || \
       getent hosts archive.ubuntu.com >/dev/null 2>&1; then
        echo "internet/DNS: looks OK"
    else
        echo "WARNING: no DNS/internet. pip and apt will fail."
        echo "         Configure WiFi first (README-wifi):"
        echo "           sudo nmcli device wifi connect 'SSID' password 'PASS'"
    fi
}

do_deps() {
    say "apt packages"
    sudo apt-get update
    sudo apt-get install -y \
        python3-venv python3-pip python3-opencv \
        libportaudio2 libgl1 libglib2.0-0 \
        ffmpeg fonts-noto-cjk pulseaudio-utils

    say "virtualenv"
    if [ ! -x ".venv/bin/python" ]; then
        python3 -m venv --system-site-packages .venv
    else
        echo ".venv already exists"
    fi
    PY=".venv/bin/python"
    "$PY" -m pip install --upgrade pip setuptools wheel

    say "pip packages"
    # numpy<2: apt cv2 is built against numpy 1.x (see header note).
    "$PY" -m pip install "numpy<2" "scipy>=1.10" "pillow>=9.5" \
        "sounddevice>=0.5" "sherpa-onnx>=1.10,<3" \
        "transformers>=4.40" "sentencepiece>=0.1.99" "sacremoses>=0.1.1"

    # CTranslate2 4.x needs Python >= 3.9; JetPack 5 (Ubuntu 20.04) has 3.8.
    if "$PY" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,9) else 1)'; then
        "$PY" -m pip install "ctranslate2>=4.0"
    else
        echo "python < 3.9: installing ctranslate2 3.x"
        "$PY" -m pip install "ctranslate2>=3.24,<4"
    fi
}

# --- offline install: everything comes from vendor/ -------------------------

make_venv() {
    if [ -x ".venv/bin/python" ]; then
        echo ".venv already exists"
        return 0
    fi
    # NO --system-site-packages on purpose. JetPack images carry a torch and
    # sklearn built against numpy 1.x plus a distro scipy pinned to numpy<1.25
    # in the system directories; with system site-packages visible, importing
    # transformers drags them in and dies with "_ARRAY_API not found". The
    # wheels in vendor/ are a self-contained set, so isolate the venv.
    if python3 -m venv .venv >/dev/null 2>&1; then
        echo "created .venv with python3 -m venv (isolated)"
        return 0
    fi
    rm -rf .venv
    if compgen -G "vendor/wheels/virtualenv-*.whl" >/dev/null; then
        echo "python3 -m venv unavailable; falling back to the bundled virtualenv"
        python3 -m pip install --user --no-index --find-links vendor/wheels virtualenv
        python3 -m virtualenv .venv
        return 0
    fi
    echo "cannot create .venv: python3-venv is missing and no virtualenv wheel is bundled" >&2
    return 1
}

ensure_pip() {
    local py="$1" whl
    if "$py" -m pip --version >/dev/null 2>&1; then
        return 0
    fi
    whl="$(ls vendor/wheels/pip-*.whl 2>/dev/null | head -1 || true)"
    if [ -n "$whl" ]; then
        # run pip straight out of the wheel, then install it into the venv
        "$py" "$whl/pip" install --no-index --find-links vendor/wheels pip
        return 0
    fi
    echo "no pip inside $py and no pip wheel bundled" >&2
    return 1
}

do_deps_offline() {
    local wheels="vendor/wheels" req="requirements-jetson.txt"
    if ! compgen -G "$wheels/*.whl" >/dev/null; then
        echo "vendor/wheels is empty - the tarball was built without it." >&2
        echo "On Windows: .\\pack_wheels.ps1, then .\\deploy_to_jetson.ps1" >&2
        exit 1
    fi

    say "local deb packages"
    if compgen -G "vendor/debs/*.deb" >/dev/null; then
        sudo dpkg -i vendor/debs/*.deb
    else
        echo "none bundled (fine: the wheels are self-contained)"
    fi

    say "virtualenv"
    make_venv
    PY=".venv/bin/python"
    ensure_pip "$PY"

    say "pip packages (offline, from $wheels)"
    if ! compgen -G "$wheels/opencv_python-*.whl" >/dev/null; then
        echo "opencv-python is NOT in $wheels, and the venv is isolated from the"
        echo "system directories, so cv2 will simply be unavailable."
        echo "Fix: run pack_wheels.ps1 on Windows (it downloads the aarch64 wheel),"
        echo "     copy that .whl into vendor/wheels, then rerun deps-offline."
        req="$(mktemp)"
        grep -v -i '^opencv-python' requirements-jetson.txt > "$req"
    fi
    # --upgrade matters: the venv sees system dist-packages, so without it pip
    # reports "Requirement already satisfied" for a stale system copy (that is
    # exactly how /usr/local/cv2 4.12 shadowed the bundled 5.x wheel).
    "$PY" -m pip install --upgrade --no-index --find-links "$wheels" -r "$req"
    "$PY" -m pip check || true

    # cv2 must resolve to .venv, not to a stale /usr/local copy compiled
    # against numpy 1.x. Force the bundled wheel in if it does not.
    local cv2whl
    cv2whl="$(ls "$wheels"/opencv_python-*.whl 2>/dev/null | sort -V | tail -1 || true)"
    if [ -n "$cv2whl" ] &&
       ! "$PY" -c 'import cv2, sys; sys.exit(0 if ".venv" in cv2.__file__ else 1)' 2>/dev/null; then
        echo "cv2 does not resolve to .venv - force-installing $(basename "$cv2whl")"
        "$PY" -m pip install --no-index --no-deps --force-reinstall "$cv2whl"
    fi

    say "verify imports"
    # A venv cv2 shadows one in /usr/local/lib/python3.10/dist-packages. If the
    # opencv wheel is missing, the system cv2 (built against numpy 1.x) leaks
    # through and explodes on numpy 2 with "_ARRAY_API not found".
    "$PY" - <<'PYEOF'
import importlib
bad = []
for name in ("numpy", "scipy", "cv2", "PIL", "sounddevice", "sherpa_onnx",
             "ctranslate2", "transformers", "sentencepiece"):
    try:
        mod = importlib.import_module(name)
        print(f"  ok   {name:14s} {str(getattr(mod, '__version__', '')):12s} "
              f"{getattr(mod, '__file__', '')}")
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        if name == "sounddevice" and (isinstance(e, OSError) or "PortAudio" in msg):
            # PortAudio is optional: audio input also works through parec /
            # --pcm-stdin (see run_mic.sh monitor), so this is not fatal.
            print(f"  warn {name:14s} {type(e).__name__}: {msg}")
            print("       (no libportaudio2 - use ./run_mic.sh monitor instead of --mic)")
            continue
        bad.append(name)
        print(f"  FAIL {name:14s} {type(e).__name__}: {msg}")
if "cv2" in bad:
    print("\ncv2 is unavailable. Either the venv has no opencv-python wheel, or")
    print("(older venvs built with --system-site-packages) the system cv2 built")
    print("against numpy 1.x is winning. Fix:")
    print("  .venv/bin/python -m pip install --no-index --find-links vendor/wheels \\")
    print("      --no-deps --force-reinstall opencv-python")
    print("Still failing? Rebuild the isolated venv: mv .venv .venv.old && \\")
    print("  ./scripts/jetson_setup.sh deps-offline")
raise SystemExit(1 if bad else 0)
PYEOF

    say "done"
    echo "next: ./scripts/jetson_setup.sh check"
}

do_check() {
    local import_rc=0
    [ -x ".venv/bin/python" ] && PY=".venv/bin/python"
    say "imports ($PY)"
    # Do not abort here: the sections below still help when one module fails.
    set +e
    "$PY" - <<'EOF'
import importlib, sys
mods = ["numpy", "scipy", "cv2", "PIL", "sounddevice",
        "sherpa_onnx", "ctranslate2", "transformers", "sentencepiece"]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  ok   {m:16s} {getattr(mod, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        bad.append(m)
        print(f"  FAIL {m:16s} {type(e).__name__}: {e}")
print("python:", sys.version.split()[0])
try:
    import cv2
    print("cv2 file:", cv2.__file__)
    if "/usr/local/lib" in cv2.__file__ or "/usr/lib/" in cv2.__file__:
        print("  note: cv2 is the SYSTEM copy, not one installed in .venv")
except Exception:
    pass
raise SystemExit(1 if bad else 0)
EOF
    import_rc=$?
    set -e

    say "model directories"
    "$PY" - <<'EOF'
from pathlib import Path
need = {
    "models/sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06": ["encoder", "decoder", "joiner", "tokens"],
    "models/opus-mt-en-zh-ct2": ["model.bin", "source.spm", "target.spm", "vocab.json"],
    "models/sherpa-onnx-online-punct-en-2024-08-06": ["model", "bpe.vocab"],
}
missing = 0
for d, pats in need.items():
    p = Path(d)
    if not p.is_dir():
        print(f"  MISSING dir  {d}")
        missing += 1
        continue
    for pat in pats:
        hits = list(p.glob(pat + "*"))
        if not hits:
            print(f"  MISSING file {d}/{pat}*")
            missing += 1
    if missing == 0:
        print(f"  ok           {d}")
raise SystemExit(1 if missing else 0)
EOF

    say "audio devices"
    "$PY" scripts/live_demo.py --mic-list || true
    if command -v pactl >/dev/null 2>&1; then
        echo
        pactl list short sources || true
    fi

    say "MT timing"
    "$PY" scripts/check_mt.py --backend ct2 --threads "$(nproc)" || true

    say "system assets"
    if command -v parec >/dev/null 2>&1; then
        echo "  ok   parec (./run_mic.sh monitor, or a mic source via PCM_SOURCE)"
    else
        echo "  WARN parec missing (pulseaudio-utils): only --mic works, and that needs libportaudio2"
    fi
    if command -v fc-list >/dev/null 2>&1 && fc-list :lang=zh | grep -q .; then
        echo "  ok   CJK font present"
    else
        echo "  WARN no CJK font: Chinese captions need --font <file>;"
        echo "       put a .ttf/.ttc under vendor/fonts and pass --font vendor/fonts/<file>"
    fi
    if ldconfig -p 2>/dev/null | grep -q 'libGL\.so\.1'; then
        echo "  ok   libGL.so.1 (needed by the opencv-python wheel for imshow)"
    else
        echo "  WARN libGL.so.1 missing: cv2.imshow will fail (apt install libgl1)"
    fi

    say "next"
    echo "  ./run_mic.sh devices     # pick a device"
    echo "  ./run_mic.sh             # mic -> subtitles (needs a desktop session)"
    return "$import_rc"
}

case "${1:-all}" in
    info)         do_info ;;
    deps-offline) do_deps_offline ;;
    deps)         do_deps ;;
    check)        do_check ;;
    all)
        do_info
        # Offline is the default whenever the bundle shipped wheels.
        if compgen -G "vendor/wheels/*.whl" >/dev/null; then
            do_deps_offline
        else
            do_deps
        fi
        do_check
        ;;
    *) echo "usage: $0 [info|deps-offline|deps|check]" >&2; exit 2 ;;
esac
