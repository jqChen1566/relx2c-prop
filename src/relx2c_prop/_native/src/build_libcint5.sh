#!/usr/bin/env bash
# Build libcint v6.1.3 with fifth-order rinv derivative integrals.
# The pre-generated deriv5.c in this directory is copied into src/autocode/.
# Usage: bash build_libcint5.sh /path/to/libcint-6.1.3 /path/to/output/libcint-custom.so
set -euo pipefail
SRC=${1:?libcint source dir}
OUT=${2:?output shared library}
THIS_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SRC"
cp "$THIS_DIR/auto_intor.cl" scripts/auto_intor.cl
cp "$THIS_DIR/deriv5.c" src/autocode/deriv5.c
python3 - <<'PY'
from pathlib import Path
p = Path("CMakeLists.txt")
t = p.read_text()
old = "src/autocode/deriv4.c src/autocode/lresc.c)"
new = "src/autocode/deriv4.c src/autocode/deriv5.c src/autocode/lresc.c)"
if "deriv5.c" not in t:
    assert old in t, "source list pattern not found"
    p.write_text(t.replace(old, new))
PY
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=1 -DENABLE_TEST=0 .. >/dev/null
make -j"${JOBS:-8}" >/dev/null
cp libcint.so.6.1.3 "$OUT"
if command -v patchelf >/dev/null 2>&1; then
  patchelf --set-soname libcint.so "$OUT"
else
  echo "patchelf not found; set SONAME to libcint.so manually before LD_PRELOAD" >&2
  exit 1
fi
echo "built $OUT"
