#!/usr/bin/env bash
# Doctor Zhong Shijie 开发 · Clear Edition
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."

SRC=${SRC_CASE:-out/coupled_v1}
CASE=${CASE_DIR:-out/cavitation_v1}
T=${TIME:-500}
STEPS=${STEPS:-500}
WI=${WRITE_INTERVAL:-50}
NP=${NPROCS:-1}
P0=${P0_PA:-101325}

echo "== 1/2 build cavitation case from the single-phase field (SchnerrSauer, start=${T}, steps=${STEPS})"
python3 design/cavitation_case.py build \
  --src-case "$SRC" --case-dir "$CASE" \
  --time "$T" --steps "$STEPS" --write-interval "$WI" \
  --p0-pa "$P0" --nprocs "$NP"

echo "== 2/2 interPhaseChangeMRF (LTS, nprocs=${NP})"
python3 design/cavitation_case.py solve --case-dir "$CASE" --nprocs "$NP"

echo "done: $CASE"
