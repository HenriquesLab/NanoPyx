#!/usr/bin/env bash
# Build libomp from source so it matches MACOSX_DEPLOYMENT_TARGET.
# Homebrew's libomp is built for the host macOS version, which breaks
# delocate when building wheels for older macOS targets.
# setup.py picks up build_tools/libs_build automatically when it exists.
set -euo pipefail

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
build_dir="${DIR}/libs_build"

if [ -f "${build_dir}/lib/libomp.dylib" ]; then
  echo "libomp already built in ${build_dir}"
  exit 0
fi

command -v cmake >/dev/null || brew install cmake

LLVM_VER=19.1.7
tmp=$(mktemp -d)
cd "$tmp"
for p in openmp cmake; do
  curl -sSfL "https://github.com/llvm/llvm-project/releases/download/llvmorg-${LLVM_VER}/${p}-${LLVM_VER}.src.tar.xz" | tar xJ
  mv "${p}-${LLVM_VER}.src" "$p"
done

cmake -S openmp -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}" \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_INSTALL_PREFIX="${build_dir}" \
  -DCMAKE_INSTALL_NAME_DIR="${build_dir}/lib" \
  -DLIBOMP_INSTALL_ALIASES=OFF
cmake --build build -j
cmake --install build

cd /
rm -rf "$tmp"
