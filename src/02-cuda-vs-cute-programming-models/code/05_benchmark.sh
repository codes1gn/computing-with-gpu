#!/usr/bin/env bash
set -euo pipefail

# Example 5 (skeleton): Benchmark harness for Ch02 examples
# Usage: ./05_benchmark.sh [build_dir]

BUILD_DIR=${1:-build_ch02}

echo "[Ch02] benchmark skeleton - expected to run compiled binaries later"
echo "Build dir: ${BUILD_DIR}"
# TODO: compile (cmake/ninja), then run binaries with matrix sizes, collect timing/bandwidth/FLOPs

