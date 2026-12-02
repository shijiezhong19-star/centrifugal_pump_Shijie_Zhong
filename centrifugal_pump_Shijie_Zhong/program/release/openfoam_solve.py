# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import math
import os
import re
from pathlib import Path
OPENFOAM_WRAPPER = os.environ.get('OPENFOAM_WRAPPER', 'openfoam2606')
DEFAULT_SOLVER_LOCK = Path(os.environ.get('OPENFOAM_SOLVER_LOCK', str(Path(__file__).resolve().parents[1] / 'logs' / 'SOLVER.lock')))
_TIME_RE = re.compile('^\\s*Time\\s*=\\s*([0-9.eE+-]+)\\s*$')
_SOLVER_RE = re.compile('^\\s*(?P<solver>[^:]+):\\s+Solving for\\s+(?P<eq>[^,]+),\\s*Initial residual\\s*=\\s*(?P<initial>[^,]+),\\s*Final residual\\s*=\\s*(?P<final>[^,]+)(?:,\\s*No Iterations\\s+(?P<iterations>\\d+))?')
_CONTINUITY_RE = re.compile('time step continuity errors\\s*:\\s*sum local\\s*=\\s*(?P<sum_local>[^,]+),\\s*global\\s*=\\s*(?P<global>[^,]+),\\s*cumulative\\s*=\\s*(?P<cumulative>[^,\\s]+)')
_EXEC_TIME_RE = re.compile('ExecutionTime\\s*=\\s*([0-9.eE+-]+)\\s*s\\s+ClockTime\\s*=\\s*([0-9.eE+-]+)\\s*s')
_END_RE = re.compile('^\\s*End\\s*$', re.M)
_FATAL_RE = re.compile('FOAM FATAL|FOAM exiting|Floating point exception(?!\\s+trapping)|Segmentation fault|MPI_ABORT|sig(?:Fpe|Segv)::sigHandler', re.I)

def _to_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None
