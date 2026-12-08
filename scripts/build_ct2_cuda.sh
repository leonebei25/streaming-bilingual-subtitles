#!/usr/bin/env bash
# Build CTranslate2 with CUDA on a Jetson (Orin Nano/NX, JetPack 6.x).
#
# Why this exists: the aarch64 wheel on PyPI is CPU-only, so
#   ctranslate2.get_cuda_device_count() == 0
# even on a board with a working GPU. GPU translation therefore needs a source
# build against JetPack's CUDA toolkit and cuDNN. Everything this script needs
# (cmake, g++, nvcc, libcudnn) already ships with JetPack; nothing is
# downloaded except the CTranslate2 source itself, which you can also copy over
# from the desktop with -CT2_SRC.
#
# Usage:
#   scripts/build_ct2_cuda.sh
#   CT2_SRC=~/CTranslate2 scripts/build_ct2_cuda.sh     # offline / pre-fetched
#   JOBS=3 scripts/build_ct2_cuda.sh                    # 8 GB Orin Nano: keep <=3
#
# Environment:
#   PYTHON   interpreter that gets the wheel (default: .venv/bin/python)
#   CT2_VERSION  git tag to clone (default: v4.9.1)
#   CT2_SRC  existing source tree; skips the clone
#   BUILD_DIR  scratch/build directory (default: build/ctranslate2-cuda)
#   JOBS     parallel compile jobs (default: 2)
#   CMAKE_CUDA_ARCHITECTURES  87 = Orin (default), 72 = Xavier
#
# Afterwards:
#   export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
#   python scripts/check_mt.py --backend ct2 --compare
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY="python3"
VERSION="${CT2_VERSION:-v4.9.1}"
SRC="${CT2_SRC:-}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/ctranslate2-cuda}"
JOBS="${JOBS:-2}"
ARCH="${CMAKE_CUDA_ARCHITECTURES:-87}"

say() { printf '\n=== %s ===\n' "$*"; }

say "toolchain"
for tool in g++ git; do
    command -v "$tool" >/dev/null 2>&1 || {
        echo "$tool is missing: sudo apt install $tool" >&2
        exit 1
    }
done

# CMake: JetPack ships 3.22, CT2 needs >= 3.24. The aarch64 wheel for cmake is
# a plain pip package, so an offline copy can be installed into the venv.
CMAKE_MIN="3.24"
CMAKE_BIN=""
if [ -x "$ROOT/.venv/bin/cmake" ]; then
    CMAKE_BIN="$ROOT/.venv/bin/cmake"
elif command -v cmake >/dev/null 2>&1; then
    CMAKE_BIN="$(command -v cmake)"
fi
cmake_too_old() {
    [ -z "$CMAKE_BIN" ] && return 0
    local ver
    ver="$("$CMAKE_BIN" --version | head -1 | awk '{print $3}')"
    [ "$(printf '%s\n%s\n' "$CMAKE_MIN" "$ver" | sort -V | head -1)" != "$CMAKE_MIN" ]
}
if cmake_too_old; then
    WHEEL="$(ls "$ROOT"/build/cmake-*aarch64*.whl 2>/dev/null | head -1 || true)"
    if [ -z "$WHEEL" ]; then
        WHEEL="$(ls "$ROOT"/cmake-*aarch64*.whl 2>/dev/null | head -1 || true)"
    fi
    if [ -n "$WHEEL" ]; then
        echo "cmake too old or missing; installing $WHEEL into the venv"
        "$PY" -m pip install -q --no-index "$WHEEL"
        CMAKE_BIN="$ROOT/.venv/bin/cmake"
    fi
fi
if cmake_too_old || [ -z "$CMAKE_BIN" ]; then
    echo "need cmake >= $CMAKE_MIN. Copy the aarch64 wheel next to this project" >&2
    echo "and rerun, or: $PY -m pip install --no-index ./cmake-3.31.10-*.whl" >&2
    exit 1
fi
echo "cmake: $("$CMAKE_BIN" --version | head -1)"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
if [ ! -x "$NVCC" ]; then
    echo "no nvcc at $NVCC -- install the CUDA toolkit that matches JetPack" >&2
    exit 1
fi
"$NVCC" --version | tail -2
echo "python: $PY ($("$PY" -V 2>&1))"
echo "jobs  : $JOBS   arch: sm_$ARCH"
if ! ls /usr/lib/aarch64-linux-gnu/libcudnn* >/dev/null 2>&1; then
    echo "WARNING: no libcudnn found under /usr/lib/aarch64-linux-gnu;" >&2
    echo "         -DWITH_CUDNN=ON may fail. Install the JetPack cuDNN package." >&2
fi

if [ -z "$SRC" ]; then
    SRC="$BUILD_DIR/src"
    say "source ($VERSION)"
    if [ ! -d "$SRC/.git" ]; then
        mkdir -p "$BUILD_DIR"
        git clone --depth 1 --branch "$VERSION" \
            https://github.com/OpenNMT/CTranslate2.git "$SRC"
    else
        echo "reusing $SRC"
    fi
fi
[ -d "$SRC" ] || { echo "no CTranslate2 source at $SRC" >&2; exit 1; }

say "configure"
"$CMAKE_BIN" -S "$SRC" -B "$BUILD_DIR/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DWITH_CUDA=ON \
    -DWITH_CUDNN=ON \
    -DWITH_MKL=OFF \
    -DOPENMP_RUNTIME=COMP \
    -DCMAKE_CUDA_ARCHITECTURES="$ARCH"

say "build (about 30-40 min at -j$JOBS on an Orin Nano)"
"$CMAKE_BIN" --build "$BUILD_DIR/build" -j "$JOBS"

# python/setup.py only looks for headers and the shared library through
# CTRANSLATE2_ROOT (include/ and lib/ under one prefix), so stage an install
# tree and point it there. The extension's rpath points into this tree, so
# keep the build directory around after the wheel is installed.
INSTALL_DIR="$BUILD_DIR/install"
say "install prefix -> $INSTALL_DIR"
"$CMAKE_BIN" --install "$BUILD_DIR/build" --prefix "$INSTALL_DIR" >/dev/null
test -f "$INSTALL_DIR/include/ctranslate2/types.h"

say "python wheel"
WHEELHOUSE="$SRC/vendor_wheels"
if [ -d "$WHEELHOUSE" ]; then
    # The Jetson is offline: pybind11 travels inside the source tarball.
    "$PY" -m pip install -q --no-index --find-links "$WHEELHOUSE" pybind11
    "$PY" -m pip install -q --no-index --find-links "$WHEELHOUSE" \
        wheel setuptools 2>/dev/null || true
else
    "$PY" -m pip install -q pybind11 wheel
fi
if [ -f "$SRC/python/requirements.txt" ]; then
    "$PY" -m pip install -q -r "$SRC/python/requirements.txt" || true
fi
( cd "$SRC/python" && \
  CTRANSLATE2_ROOT="$INSTALL_DIR" "$PY" setup.py bdist_wheel >/dev/null )
WHL="$(ls -t "$SRC"/python/dist/ctranslate2-*.whl | head -1)"
echo "wheel: $WHL"
"$PY" -m pip install --force-reinstall --no-deps "$WHL"

say "verify"
"$PY" - <<'PYEOF'
import ctranslate2
print("ctranslate2", ctranslate2.__version__)
count = ctranslate2.get_cuda_device_count()
print("cuda devices", count)
if count <= 0:
    raise SystemExit(
        "still no CUDA device: check LD_LIBRARY_PATH=/usr/local/cuda/lib64 and "
        "that no pip nvidia-* wheel is shadowing JetPack's cuBLAS/cuDNN"
    )
print("cuda compute types", sorted(ctranslate2.get_supported_compute_types("cuda")))
PYEOF

say "done"
cat <<'EOF'
Next:
  export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
  python scripts/check_mt.py --backend ct2 --compare
  ./run_mic.sh mic --mt-device cuda --mt-beams 4 --mt-threads 4
Record: compute type, beam, mean/p95 ms per sentence, speedup, and whether
the CPU and GPU translations are identical. If the GPU loses at beam 1, that
is a valid measured result -- write it down instead of hiding it.
EOF
