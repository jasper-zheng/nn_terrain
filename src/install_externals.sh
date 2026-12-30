#!/bin/zsh
# Builds externals in Release and installs them where Max loads them, in this package's externals folder.
#
#   src/install_externals.sh                          all five externals
#   src/install_externals.sh nn.terrain~ mc.nn.terrain~   only these
set -euo pipefail

root=${0:A:h:h}
build=$root/build
names=("$@")
(( $# )) || names=(nn.terrain~ mc.nn.terrain~ mcs.nn.terrain~ nn.terrain.encode nn.terrain.record)
targets=(${names//\~/_tilde})

torch=
[[ -f $build/CMakeCache.txt ]] && torch=$(sed -n 's/^CMAKE_PREFIX_PATH:[A-Z]*=//p' "$build/CMakeCache.txt")
if [[ ! -d $torch ]]; then
    print -u2 "The build folder isn't set up, or its libtorch folder ('$torch') is gone. Configure it with:"
    print -u2 "  cmake --fresh -S '$root/src' -B '$build' -G Xcode -DCMAKE_PREFIX_PATH=<libtorch folder> -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_POLICY_VERSION_MINIMUM=3.5"
    exit 1
fi

for name target in ${names:^targets}; do
    if [[ ! -d $root/src/frontend/maxmsp/$target ]]; then
        print -u2 "Unknown external: $name"
        exit 1
    fi
    installed=$root/externals/$name.mxo/Contents/MacOS/$name
    if [[ -e $installed ]] && lsof -t -- "$installed" > /dev/null; then
        print -u2 "$name is loaded in Max. Quit Max and run this again."
        exit 1
    fi
done

# Xcode doesn't notice added or removed source files by itself.
cmake "$build" > /dev/null
cmake --build "$build" --config Release --target $targets -- -quiet

mkdir -p "$root/externals"
for name in $names; do
    # Copying onto an existing bundle would nest the new one inside it.
    rm -rf -- "$root/externals/$name.mxo"
    ditto "$root/src/externals/$name.mxo" "$root/externals/$name.mxo"
    codesign --verify --strict "$root/externals/$name.mxo"
    print "Installed $name"
done
