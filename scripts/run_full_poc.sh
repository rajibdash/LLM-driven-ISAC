#!/usr/bin/env bash
# Author: Rajib Dash
# End-to-end pipeline: build -> train -> evaluate -> plot, for each waveform.
#
#   scripts/run_full_poc.sh                                   # OFDM and OTFS
#   WAVEFORMS=ofdm scripts/run_full_poc.sh                    # one waveform
#   scripts/run_full_poc.sh --train configs/train_smoke.yaml  # quick offline check
#
# Extra arguments go to `llm-isac run-all`.
set -euo pipefail
cd "$(dirname "$0")/.."

scripts/build_cpp.sh
export PYTHONPATH="build:.${PYTHONPATH:+:$PYTHONPATH}"
for waveform in ${WAVEFORMS:-ofdm otfs}; do
  "${PYTHON:-python3}" -m aimlops run-all --waveform "$waveform" "$@"
done
