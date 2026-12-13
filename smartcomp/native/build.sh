#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
mkdir -p "$ROOT/bin"
nasm -f elf64 "$DIR/fast_vision.asm" -o "$DIR/fast_vision.o"
gcc -O3 -mavx2 -mfma -pthread -Wall -Wextra -fPIC -shared \
    "$DIR/fast_vision.o" "$DIR/sc_core.c" \
    -o "$DIR/libsmartcomp_fast.so" \
    -lX11 -lXext -lXtst -ldl -lm
gcc -O3 -Wall -Wextra "$DIR/sc_cli.c" -o "$ROOT/bin/sc"
ls -lh "$DIR/libsmartcomp_fast.so" "$ROOT/bin/sc"
