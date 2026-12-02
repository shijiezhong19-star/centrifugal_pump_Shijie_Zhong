#!/usr/bin/env bash
# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
export PYTHONUNBUFFERED=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."

OUT=${OUT_DIR:-out}
COUPLED=${CASE_DIR:-out/coupled_v1}
CAV=${CAV_DIR:-out/cavitation_v1}
END=${END_TIME:-500}
WI=${WRITE_INTERVAL:-50}
STEPS=${CAV_STEPS:-500}
NP=${NPROCS:-1}
T=${TIME:-$END}

echo "== 1 geometry (Dh=d_hub, le_frac=0.4, t_max=7.5 mm, t_te=5 mm, no beta1 back-solve)"
python3 design/build_geometry.py "$OUT/inputs"
python3 figures/design_principle_figs.py

echo "== 2 impeller fluid domain"
python3 design/design_impeller.py "$OUT/inputs" "$OUT/impeller"

echo "== 3 volute"
python3 design/design_volute.py "$OUT/inputs" "$OUT/volute"

echo "== 4 coupled mesh"
python3 design/coupled_case.py mesh --case-dir "$COUPLED"

echo "== 5 single-phase fields"
python3 design/coupled_case.py field --case-dir "$COUPLED" --end-time "$END" --write-interval "$WI"

echo "== 6 single-phase solve"
python3 design/coupled_case.py solve --case-dir "$COUPLED"

echo "== 7 single-phase readout"
python3 design/coupled_post.py --case-dir "$COUPLED"

echo "== 8 cavitation case (auto)"
python3 design/cavitation_case.py build \
  --src-case "$COUPLED" --case-dir "$CAV" \
  --time "$T" --steps "$STEPS" --write-interval "$WI" \
  --p0-pa 101325 --nprocs "$NP"

echo "== 9 cavitation solve"
python3 design/cavitation_case.py solve --case-dir "$CAV" --nprocs "$NP"

echo "== 10 post figures"
openfoam2606 -c "cd '$CAV/openfoam' && postProcess -func writeCellCentres -latestTime" || true
python3 figures/final_figs.py

echo "done: $COUPLED + $CAV"
