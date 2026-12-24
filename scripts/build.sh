#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --force ) ]]; then
    echo 'Usage: bash scripts/build.sh [--force]' >&2
    exit 2
fi
build=$PWD/sim/build
mkdir -p "$build"/{web,tmp}
export TMPDIR=$build/tmp
exec 9>"$build/build.lock"
flock 9
prefix=$(conda info --base)/envs/pytorch
for candidate in "$prefix"/bin/{x86_64-conda-linux-gnu-g++,g++} "${CXX:-g++}" g++-15; do
    if cxx=$(command -v "$candidate") && version=$("$cxx" -dumpfullversion -dumpversion) &&
       [[ ${version%%.*} -ge 15 ]] && ! "$cxx" --version | grep -qi clang; then
        break
    fi
    cxx=
done
[[ -n "$cxx" ]] || { echo 'GCC >= 15 required. Install gxx_linux-64=15 in Conda pytorch.' >&2; exit 1; }
flags=(-std=c++17 -O3 -march=x86-64-v3 -fno-semantic-interposition -flto=4 -Wall -Wextra -Werror -ffp-contract=off -fPIC -pthread -Isim/include -Isim/src)
key=$({
    echo "$cxx ${flags[*]}"
    "$cxx" --version
    sha256sum scripts/build.sh sim/abi.txt sim/web_snapshot.cpp sim/src/* sim/include/crsim/*
} | sha256sum)
check() {
    diff -u <({ cat sim/abi.txt; if [[ $1 == *web/* ]]; then echo crsim_web_snapshot; fi
 }) \
            <(nm -D --defined-only "$1" | awk '{print $NF}' | sort)
}
main=sim/build/libcrsim_v2.so
web=sim/build/web/libcrsim_v2.so
[[ $(wc -l < sim/abi.txt) == 46 ]]
if [[ $# == 0 && -f $build/key && $(cat "$build/key") == "$key" && -f $main && -f $web ]] &&
    check "$main" && check "$web"; then
    echo "GCC $version cache hit (46 + 47)"
    exit
fi
echo "$cxx $version"
objs=()
for src in sim/src/*.cpp; do
    [[ $src != sim/src/sim_capi_v2.cpp ]] || continue
    obj="$build/$(basename "$src" .cpp).o"
    "$cxx" "${flags[@]}" -c "$src" -o "$obj"
    objs+=("$obj")
done
link() {
    echo "Building $2"
    echo "{ global: crsim_v2_*; $3 local: *; };" > "$build/exports.map"
    "$cxx" "${flags[@]}" -DCRSIM_V2_BUILD_DLL=1 -shared "${objs[@]}" "$1" \
        "-Wl,--version-script=$build/exports.map" -Wl,-z,defs -o "$2.new"
    check "$2.new"
}
link sim/src/sim_capi_v2.cpp "$main" ''
cat sim/src/sim_capi_v2.cpp sim/web_snapshot.cpp > "$build/web/web.cpp"
link "$build/web/web.cpp" "$web" 'crsim_web_snapshot;'
mv "$main.new" "$main"
mv "$web.new" "$web"
echo "$key" > "$build/key"
echo "Verified 46 + 47 exports"
