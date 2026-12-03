#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Locate IREE runtime C headers
IREE_HEADERS_DIR="${IREE_HEADERS_DIR:-}"
if [[ -z "$IREE_HEADERS_DIR" ]]; then
  for cand in \
    "$ROOT_DIR/hrx-headers/runtime/src" \
    "$ROOT_DIR/../xdna-engine/hrx-headers/runtime/src" \
    "/usr/local/include/iree" \
    "/usr/include/iree"; do
    if [[ -d "$cand/iree/hal" ]]; then
      IREE_HEADERS_DIR="$cand"
      break
    fi
  done
fi

if [[ -z "$IREE_HEADERS_DIR" || ! -d "$IREE_HEADERS_DIR/iree/hal" ]]; then
  echo "ERROR: Could not find IREE runtime C headers (iree/hal/api.h)." >&2
  echo "Clone IREE runtime headers or set IREE_HEADERS_DIR=/path/to/iree/runtime/src" >&2
  exit 1
fi

# Locate libiree.so (bundled with hrx-loom / IREE XDNA runtime)
LIBIREE_PATH="${LIBIREE_PATH:-}"
if [[ -z "$LIBIREE_PATH" ]]; then
  for cand in \
    "$ROOT_DIR/.venv/bin/libiree.so" \
    "$ROOT_DIR/.venv/lib/libiree.so" \
    "$ROOT_DIR/../xdna-engine/.venv/bin/libiree.so" \
    "/usr/local/lib/libiree.so" \
    "/usr/lib/libiree.so"; do
    if [[ -f "$cand" ]]; then
      LIBIREE_PATH="$cand"
      break
    fi
  done
fi

if [[ -z "$LIBIREE_PATH" ]]; then
  LIBIREE_PATH="$(python3 - <<'PYEOF' 2>/dev/null || true
import os, sys, pathlib
for p in [pathlib.Path(sys.executable).resolve().parent / "libiree.so"]:
    if p.exists():
        print(p); break
PYEOF
)"
fi

if [[ -z "$LIBIREE_PATH" || ! -f "$LIBIREE_PATH" ]]; then
  echo "ERROR: Could not find libiree.so (from hrx-loom / IREE XDNA driver)." >&2
  echo "Install hrx-loom in your venv or set LIBIREE_PATH=/path/to/libiree.so" >&2
  exit 1
fi

LIBIREE_DIR="$(cd "$(dirname "$LIBIREE_PATH")" && pwd)"
echo "Building libxdna_hal.so..."
echo "  IREE_HEADERS_DIR = $IREE_HEADERS_DIR"
echo "  LIBIREE_PATH     = $LIBIREE_PATH"

gcc -O3 -march=native -fopenmp -shared -fPIC -Wall \
  -DIREE_ALLOCATOR_SYSTEM_CTL=iree_allocator_libc_ctl \
  -I"$IREE_HEADERS_DIR" \
  -I"$ROOT_DIR/src" \
  -o "$ROOT_DIR/libxdna_hal.so" \
  "$ROOT_DIR/src/xdna_combined.c" \
  "$LIBIREE_PATH" \
  -Wl,-rpath,"$LIBIREE_DIR" \
  -Wl,-rpath,'$ORIGIN/.venv/bin' \
  -lm -lpthread

echo "Built: $ROOT_DIR/libxdna_hal.so ($(du -h "$ROOT_DIR/libxdna_hal.so" | awk '{print $1}'))"
