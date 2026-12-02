#!/usr/bin/env bash
# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
export PYTHONUNBUFFERED=1
set -euxo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OF="$ROOT/out/coupled_v1/openfoam"
cd "$OF"
python3 - <<'PY'
from pathlib import Path
import re
p = Path("system/controlDict")
t = p.read_text()
t = re.sub(r"startFrom\s+\w+;", "startFrom       latestTime;", t)
t = re.sub(r"endTime\s+[^;]+;", "endTime         500;", t)
t = re.sub(r"writeInterval\s+[^;]+;", "writeInterval   50;", t)
p.write_text(t)
print("controlDict:", [l for l in t.splitlines() if "startFrom" in l or l.strip().startswith("endTime") or l.strip().startswith("writeInterval")])
PY
openfoam2606 -c "simpleFoam -case $OF" >> log/simpleFoam.log 2>&1
echo "SIMPLE_RC=$? $(date)" | tee -a log/simpleFoam.log
cd "$ROOT"
python3 -u design/coupled_post.py --case-dir out/coupled_v1
python3 -u design/cavitation_case.py build --src-case out/coupled_v1 --case-dir out/cavitation_v1 --time 500 --steps 500 --write-interval 50 --p0-pa 101325 --nprocs 1
python3 -u design/cavitation_case.py solve --case-dir out/cavitation_v1 --nprocs 1
openfoam2606 -c "cd $ROOT/out/cavitation_v1/openfoam && postProcess -func writeCellCentres -latestTime"
python3 -u figures/final_figs.py
echo "ALL_DONE $(date)"
