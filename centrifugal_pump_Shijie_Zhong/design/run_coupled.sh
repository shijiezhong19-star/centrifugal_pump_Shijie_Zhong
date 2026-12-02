#!/usr/bin/env bash
# Doctor Zhong Shijie 开发 · Clear Edition
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."

CASE=${CASE_DIR:-out/coupled_v1}
END=${END_TIME:-500}
WI=${WRITE_INTERVAL:-50}

echo "== 1/4 mesh assembly (undo impeller pinch + align volute STL seam + snappy + mergeMeshes + cyclicAMI + split tongue-gap wall)"
python3 design/coupled_case.py mesh --case-dir "$CASE"

echo "== 2/4 fields and dictionaries (inlet total pressure 101325 Pa, outlet volume flow 0.0144444 m3/s, MRF, k-omega SST)"
python3 design/coupled_case.py field --case-dir "$CASE" --end-time "$END" --write-interval "$WI"

echo "== 3/4 simpleFoam (endTime=${END}, writeInterval=${WI})"
python3 design/coupled_case.py solve --case-dir "$CASE"

echo "== 4/4 post readout (H, efficiency, AMI flux balance)"
python3 design/coupled_post.py --case-dir "$CASE"
