#!/bin/zsh
# Builds and runs the tests for the externals. Max isn't needed.
#
#   src/test/run.sh                  all tests
#   src/test/run.sh -R '^encode'     only the nn.terrain.encode tests (any ctest option works)
#
# Uses the same libtorch as the externals' build folder. Set TORCH=<folder> to use another.
set -euo pipefail

root=${0:A:h:h:h}
build=$root/build-test

libtorch_of() { sed -n 's/^CMAKE_PREFIX_PATH:[A-Z]*=//p' "$1/CMakeCache.txt" 2> /dev/null || true }

torch=${TORCH:-}
[[ -n $torch ]] || torch=$(libtorch_of "$root/build")
if [[ ! -d $torch ]]; then
    print -u2 "libtorch not found at '$torch'. Run this again with TORCH=<libtorch folder>."
    exit 1
fi
if [[ ! -f $build/Makefile || $(libtorch_of "$build") != $torch ]]; then
    cmake --fresh -S "$root/src/test" -B "$build" -G "Unix Makefiles" -DCMAKE_PREFIX_PATH="$torch" -DCMAKE_POLICY_VERSION_MINIMUM=3.5
fi
cmake --build "$build" -j 6
ctest --test-dir "$build" -j 4 --output-on-failure "$@"
