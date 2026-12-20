#!/usr/bin/env bash
# Sync /home/yyf/magnon -> tc:/home/tc/magnon and natively compile C++20/CUDA13.2 + Rust release binaries
set -euo pipefail

SRC="/home/yyf/magnon/"
DST="tc:/home/tc/magnon/"

echo "=== [1/3] Rsync source to tc ==="
rsync -az --delete \
  --exclude '/target/' \
  --exclude '/build/' \
  --exclude '.git/' \
  "$SRC" "$DST"

echo "=== [2/3] Configure & build libmagnon_engine.so (CUDA 13.2, SM89) on tc ==="
ssh -o BatchMode=yes tc '
  set -euo pipefail
  export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
  cd /home/tc/magnon
  cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DMAGNON_CUDA_ARCHS=89 \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
  cmake --build build -j24
  echo "=== [3/3] Build Rust workspace (release) on tc ==="
  MAGNON_ENGINE_BUILD_DIR=/home/tc/magnon/build cargo build --release --workspace
  ls -lh build/libmagnon_engine.so target/release/magnon
'
