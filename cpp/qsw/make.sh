#!/usr/bin/env bash
# Build the Sunway SW qsw daughter library (single-rank + MPI multi-rank).
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
BUILD_DIR=${PYQSW_QSW_BUILD_DIR:-"$SCRIPT_DIR/build"}
OUT_LIB="$SCRIPT_DIR/libpyqsw_qsw.so"
CC=${SWCC:-swgcc}
MPI_ROOT=${QSW_MPI_ROOT:-/usr/sw/mpi/mpi_current}
mkdir -p "$BUILD_DIR"

HOST_EXTRA=""
LINK_EXTRA="-lm"
if [ -f "$(swgcc -print-file-name=libm_slave.a 2>/dev/null || true)" ]; then
    LINK_EXTRA="$LINK_EXTRA -lm_slave"
fi
if [ -d "$MPI_ROOT/include" ]; then
    # Bind libmpi.so.0 dynamically with dlopen at runtime; linking libmpi into
    # the SW hybrid shared library corrupts the slave section layout.
    HOST_EXTRA="-DQSW_WITH_MPI -I$MPI_ROOT/include"
    LINK_EXTRA="$LINK_EXTRA -ldl"
fi

# Build from the source directory with short relative paths.  qsw_hop_span.c is
# a separate slave TU with short exported names (qsw_hsp128/qsw_hsp64): swgcc
# 7.1 corrupts/drops slave identifiers around ~27 characters
# (hop_ldm_span_c128_* hit this), causing implicit-declaration/unresolved
# symbols.  Keep new slave helper names short.
cd "$SCRIPT_DIR"
"$CC" -O3 -mhost -fPIC $HOST_EXTRA -Iinclude -Isrc \
    -c src/qsw_host.c -o build/qsw_host.o
# Compile from build/ via a copy: swgcc 7.1's slave front-end mis-parses
# declarations in qsw_hop_ldm_span.h when the huge slave TU is compiled in
# place under src/ (implicit-declaration warnings -> unresolved slave symbol);
# building an identical copy outside the header directory avoids the bug.
"$CC" -O3 -funroll-loops -mieee -msimd -mslave -fPIC -Iinclude -Isrc \
    -c src/qsw_slave.c -o build/qsw_slave.o
"$CC" -O3 -funroll-loops -mieee -msimd -mslave -fPIC -Iinclude -Isrc \
    -c src/qsw_hop_span.c -o build/qsw_hop_span.o
"$CC" -mdynamic -shared -fPIC build/qsw_host.o build/qsw_slave.o \
    build/qsw_hop_span.o $LINK_EXTRA -o libpyqsw_qsw.so

echo "built: $OUT_LIB"
