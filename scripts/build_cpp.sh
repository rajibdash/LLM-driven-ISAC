#!/usr/bin/env bash
# Author: Rajib Dash
# Compiles the C++ PHY engine, the isac_physical Python module and the C++ unit tests.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v "$PYTHON")"
cmake --build build --config Release --parallel "${JOBS:-4}"
