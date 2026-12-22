#!/usr/bin/env bash
# Author: Rajib Dash
# Runs the C++ (CTest) and Python (Pytest) suites. Build first with scripts/build_cpp.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

ctest --test-dir build --output-on-failure
"${PYTHON:-python3}" -m pytest "$@"
