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
LINK_EXTRA=""
if [ -d "$MPI_ROOT/include" ]; then
    # Bind libmpi.so.0 dynamically with dlopen at runtime; linking libmpi into
    # the SW hybrid shared library corrupts the slave section layout.
    HOST_EXTRA="-DQSW_WITH_MPI -I$MPI_ROOT/include"
    LINK_EXTRA="-ldl"
fi

"$CC" -O3 -mhost -fPIC $HOST_EXTRA -I"$SCRIPT_DIR/include" -I"$SCRIPT_DIR/src" \
    -c "$SCRIPT_DIR/src/qsw_host.c" -o "$BUILD_DIR/qsw_host.o"
"$CC" -O3 -mieee -msimd -mslave -fPIC -I"$SCRIPT_DIR/include" -I"$SCRIPT_DIR/src" \
    -c "$SCRIPT_DIR/src/qsw_slave.c" -o "$BUILD_DIR/qsw_slave.o"
"$CC" -mdynamic -shared -fPIC "$BUILD_DIR/qsw_host.o" "$BUILD_DIR/qsw_slave.o" \
    $LINK_EXTRA -o "$OUT_LIB"

echo "built: $OUT_LIB"
