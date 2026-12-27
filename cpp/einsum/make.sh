#!/usr/bin/env bash
# Build the Sunway SW native einsum shared library.
# Compile host and slave translation units separately, then link with -mdynamic
# so the library can be loaded by SWPython (Python 3.10) through ctypes.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
BUILD_DIR=${PYQSW_EINSUM_BUILD_DIR:-"$SCRIPT_DIR/build"}
OUT_LIB="$SCRIPT_DIR/libpyqswdeinsum_sw.so"
CC=${SWCC:-swgcc}
mkdir -p "$BUILD_DIR"

CXX=${SWCXX:-swg++}
"$CC" -O3 -mhost -fPIC -I"$SCRIPT_DIR/include" -I"$SCRIPT_DIR/src" \
    -c "$SCRIPT_DIR/src/sw_host.c" -o "$BUILD_DIR/sw_host.o"
"$CXX" -O3 -mhost -fPIC -std=c++17 -I"$SCRIPT_DIR/include" -I"$SCRIPT_DIR/src" \
    -c "$SCRIPT_DIR/src/plan_core.cpp" -o "$BUILD_DIR/plan_core.o"
"$CXX" -O3 -mhost -fPIC -std=c++17 -I"$SCRIPT_DIR/include" -I"$SCRIPT_DIR/src" \
    -c "$SCRIPT_DIR/src/sw_plan.cpp" -o "$BUILD_DIR/sw_plan.o"
"$CC" -O3 -mieee -msimd -mslave -fPIC -I"$SCRIPT_DIR/include" -I"$SCRIPT_DIR/src" \
    -c "$SCRIPT_DIR/src/sw_slave.c" -o "$BUILD_DIR/sw_slave.o"
"$CXX" -mdynamic -shared -fPIC "$BUILD_DIR/sw_host.o" "$BUILD_DIR/plan_core.o" \
    "$BUILD_DIR/sw_plan.o" "$BUILD_DIR/sw_slave.o" -o "$OUT_LIB"

echo "built: $OUT_LIB"
