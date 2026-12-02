# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
try:
    import pumpython as _kernel
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import pumpython as _kernel
LABEL_R2 = 'CFD measurement, r2 equivalent (|work|/u2)'
LABEL_STATION = 'CFD measurement at the extension station'
LABEL_1D = '1-D closure (step 6 not calibrated, or readiness gate not passed)'

def _positive_finite(value, source: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'volute needs a positive finite exit tangential speed V_θ2 (source: {source}), got {value!r}') from exc
    if not np.isfinite(out) or out <= 0.0:
        raise ValueError(f'volute needs a positive finite exit tangential speed V_θ2 (source: {source}), got {value!r}')
    return out

def _readiness_ok(measured: dict) -> bool:
    readiness = measured.get('readiness')
    return isinstance(readiness, dict) and bool(readiness.get('ok', False))

def select_volute_vt2(measured: dict | None, exit_1d: dict) -> tuple[float, str]:
    m = measured if isinstance(measured, dict) else {}
    readiness_ok = _readiness_ok(m)
    if readiness_ok and m.get('vt2_r2') is not None:
        return (_positive_finite(m['vt2_r2'], LABEL_R2), LABEL_R2)
    if readiness_ok and m.get('vt2') is not None:
        return (_positive_finite(m['vt2'], LABEL_STATION), LABEL_STATION)
    fallback = exit_1d.get('vt2') if isinstance(exit_1d, dict) else None
    if fallback is None:
        raise ValueError("fallback 1-D closure requires exit_1d['vt2'], gotmissingoris None")
    return (_positive_finite(fallback, LABEL_1D), LABEL_1D)

def _raw_payload(raw) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise TypeError('raw must be dict or None')
    nested = raw.get('measured')
    if isinstance(nested, dict) and (not any((key in raw for key in ('vt2_r2', 'vt2', 'vt2_r2_ms', 'vt2_ms')))):
        return nested
    return raw

def _u2_from_context(raw: dict, task, exit_sol) -> float | None:
    if raw.get('u2_ms') is not None:
        return _positive_finite(raw['u2_ms'], "raw['u2_ms']")
    omega = task.get('omega') if isinstance(task, dict) else None
    r2_m = raw.get('r2_m')
    if r2_m is None and isinstance(exit_sol, dict):
        r2_m = exit_sol.get('r2_m')
        if r2_m is None and exit_sol.get('R2_mm') is not None:
            r2_m = float(exit_sol['R2_mm']) * 0.001
    if omega is None or r2_m is None:
        return None
    return abs(float(omega)) * _positive_finite(r2_m, 'r2_m')

def measured_from_raw(raw, *, task=None, exit_sol=None) -> dict:
    source = _raw_payload(raw)
    if 'vt2_r2' in source:
        vt2_r2 = source.get('vt2_r2')
    else:
        vt2_r2 = source.get('vt2_r2_ms')
    vt2 = source.get('vt2') if 'vt2' in source else source.get('vt2_ms')
    if vt2_r2 is None and source.get('work_j_kg') is not None:
        u2 = _u2_from_context(source, task, exit_sol)
        if u2 is not None:
            work = float(source['work_j_kg'])
            if not np.isfinite(work):
                raise ValueError("raw['work_j_kg'] must be a finite number")
            vt2_r2 = abs(work) / u2
    return {'vt2_r2': vt2_r2, 'vt2': vt2, 'readiness': source.get('readiness')}

def volute_from_raw(task: dict, exit_sol: dict, raw, **step7_kwargs) -> dict:
    measured = measured_from_raw(raw, task=task, exit_sol=exit_sol)
    (vt2, source) = select_volute_vt2(measured, exit_sol)
    if source == LABEL_R2:
        selected = {'vt2_r2': vt2, 'vt2': measured.get('vt2'), 'readiness': measured.get('readiness')}
    elif source == LABEL_STATION:
        selected = {'vt2_r2': None, 'vt2': vt2, 'readiness': measured.get('readiness')}
    else:
        selected = {'vt2_r2': None, 'vt2': None, 'readiness': measured.get('readiness')}
    volute = _kernel.step7_volute(task, exit_sol, selected, **step7_kwargs)
    if not isinstance(volute, dict):
        raise TypeError('pumpython.step7_volute must return dict, got %s' % type(volute).__name__)
    volute['vt2_source'] = source
    return volute
