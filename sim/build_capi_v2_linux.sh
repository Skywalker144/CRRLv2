#!/usr/bin/env sh
# Build script for C++17 CRSim V2 C-ABI shared library (`sim/build/libcrsim_v2.so`) on Linux (TPU VM / WSL2).
# Objects go to `sim/build/obj_linux_v2_pic/`.
# Strict flags: g++ -std=c++17 -O3 -march=x86-64-v3 -fno-semantic-interposition -flto=4 -Wall -Wextra -Werror -ffp-contract=off -shared -fPIC -pthread
set -eu

SIM_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
INC_DIR="$SIM_ROOT/include"
SRC_DIR="$SIM_ROOT/src"
BUILD_DIR="$SIM_ROOT/build"
OBJ_DIR="$BUILD_DIR/obj_linux_v2_pic"

mkdir -p "$BUILD_DIR" "$OBJ_DIR"

CXX="${CXX:-g++}"
CXXFLAGS="-std=c++17 -O3 -march=x86-64-v3 -fno-semantic-interposition -flto=4 -Wall -Wextra -Werror -ffp-contract=off -fPIC -pthread -I$INC_DIR"

CORE_MODULES="
expr_filter
data_tables
pathfinding_grid
pathfinding_move
combat_target
match_deploy
projectile_area
actions_batch_a
actions_batch_b
parity_trace
official_replay
battle_world
"

OBJS=""
for mod in $CORE_MODULES; do
    src="$SRC_DIR/$mod.cpp"
    obj="$OBJ_DIR/$mod.o"
    # The command tracker and other state layouts live in shared headers.
    # A stale object from a different header revision is not ABI-compatible.
    dirty=0
    if [ "$0" -nt "$obj" ]; then dirty=1; fi
    for header in "$INC_DIR"/crsim/*.hpp "$INC_DIR"/crsim/*.h; do
        if [ "$header" -nt "$obj" ]; then dirty=1; break; fi
    done
    if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ] || [ "$dirty" = 1 ]; then
        echo "[CC-V2] $mod.cpp -> $obj"
        # shellcheck disable=SC2086
        "$CXX" $CXXFLAGS -c "$src" -o "$obj"
    fi
    OBJS="$OBJS $obj"
done

CAPI_OBJ="$OBJ_DIR/sim_capi_v2.o"
# The private V4 headers are part of the C API translation unit. Compile
# it every time; it shares the existing V2 thread pool and requires no OMP.
echo "[CC-V2 + OBS-4.2] sim_capi_v2.cpp -> $CAPI_OBJ"
# shellcheck disable=SC2086
"$CXX" $CXXFLAGS -DCRSIM_V2_BUILD_DLL=1 -c "$SRC_DIR/sim_capi_v2.cpp" -o "$CAPI_OBJ"
OBJS="$OBJS $CAPI_OBJ"

SO_OUT="$BUILD_DIR/libcrsim_v2.so"
SO_TMP="$SO_OUT.$$.new"
trap 'rm -f "$SO_TMP"' EXIT
printf '%s\n' '{ global: crsim_v2_*; local: *; };' > "$OBJ_DIR/exports.map"
echo "[LD-V2] -> $SO_OUT"
# shellcheck disable=SC2086
"$CXX" -std=c++17 -O3 -march=x86-64-v3 -fno-semantic-interposition -flto=4 -Wall -Wextra -Werror -ffp-contract=off -shared -fPIC -pthread $OBJS "-Wl,--version-script=$OBJ_DIR/exports.map" -Wl,-z,defs -o "$SO_TMP"
sed -n 's/^CRSIM_V2_API .* \(crsim_v2_[a-z0-9_]*\)(.*/\1/p' "$INC_DIR/crsim/sim_capi_v2.h" | LC_ALL=C sort > "$OBJ_DIR/expected.txt"
"${NM:-nm}" -D --defined-only "$SO_TMP" | awk '$NF ~ /^crsim_v2_/ { print $NF }' | LC_ALL=C sort > "$OBJ_DIR/actual.txt"
test "$(wc -l < "$OBJ_DIR/expected.txt")" -eq 46
diff -u "$OBJ_DIR/expected.txt" "$OBJ_DIR/actual.txt"
mv -f "$SO_TMP" "$SO_OUT"
echo "[OK] Built $SO_OUT (39 legacy + 7 Schema 4.2 exports)"
