# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import math
import re
from typing import Sequence
import numpy as np
_WRITE_CONTROLS = ('timeStep', 'writeTime', 'runTime', 'adjustableRunTime', 'clockTime', 'cpuTime')
_TIME_RE = re.compile('^\\s*Time\\s*=\\s*([0-9.eE+-]+)\\s*$')
_BLOCK_RE = re.compile('^\\s*(?P<name>\\S+)\\s+forces\\s+(?:execute|write)\\s*:')
_SECTION_FORCE_RE = re.compile('^\\s*sum of forces\\s*:')
_SECTION_MOMENT_RE = re.compile('^\\s*sum of moments\\s*:')
_COMPONENT_RE = re.compile('^\\s*(?P<kind>pressure|viscous|porous|total)\\s*:\\s*\\((?P<vec>[^)]*)\\)')

def _to_float(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out
from release.fo_text import fmt_number as _fmt_number
from release.fo_text import fmt_vector as _fmt_vector

def _check_vector3(values, label: str) -> list[float]:
    try:
        items = list(values)
    except TypeError as exc:
        raise ValueError(f'{label} must be 3 sequence of reals') from exc
    if len(items) != 3:
        raise ValueError(f'{label} must contain exactly 3 components, got {len(items)}  ')
    out = []
    for item in items:
        number = _to_float(item)
        if number is None:
            raise ValueError(f'{label} contains a non-finite number: {item!r}')
        out.append(number)
    return out

def make_forces_function(patches: Sequence[str], rho_inf: float, cofr: Sequence[float], name: str='forces', write_control: str='timeStep', write_interval: int=1, log: bool=True) -> str:
    try:
        patch_list = list(patches)
    except TypeError as exc:
        raise ValueError('patches must be a non-empty sequence of patch names') from exc
    if not patch_list:
        raise ValueError('patches must not be empty: force patches must be given explicitly by the caller')
    word_re = re.compile('^[A-Za-z_][A-Za-z0-9_.*\\"-]*$')
    for patch in patch_list:
        if not isinstance(patch, str) or not word_re.match(patch):
            raise ValueError(f'invalid face-patch name: {patch!r}')
    if not isinstance(name, str) or not re.match('^[A-Za-z_]\\w*$', name):
        raise ValueError(f'invalid functionObject name: {name!r}')
    rho_value = _to_float(rho_inf)
    if rho_value is None or rho_value <= 0.0:
        raise ValueError(f'rhoInf must be a finite positive number, got {rho_inf!r}')
    cofr_vec = _check_vector3(cofr, 'CofR')
    if write_control not in _WRITE_CONTROLS:
        raise ValueError(f'writeControl must be {_WRITE_CONTROLS} one of')
    if not isinstance(write_interval, int) or isinstance(write_interval, bool) or write_interval < 1:
        raise ValueError('writeInterval must be an integer >= 1')
    lines = [f'{name}', '{', '    type            forces;', '    libs            (forces);', f"    patches         ({' '.join(patch_list)});", '    rho             rhoInf;', f'    rhoInf          {_fmt_number(rho_value)};', f'    CofR            {_fmt_vector(cofr_vec)};', f"    log             {('true' if log else 'false')};", f'    writeControl    {write_control};', f'    writeInterval   {write_interval};', '}']
    return '\n'.join(lines) + '\n'

def _parse_vector(text: str) -> list[float] | None:
    parts = text.split()
    if len(parts) != 3:
        return None
    out = []
    for part in parts:
        number = _to_float(part)
        if number is None:
            return None
        out.append(number)
    return out

def parse_forces_log(text: str | None) -> list[dict]:
    if not text:
        return []
    records: list[dict] = []
    current_time: float | None = None
    record: dict | None = None
    section: str | None = None
    for line in text.splitlines():
        time_match = _TIME_RE.match(line)
        if time_match:
            current_time = _to_float(time_match.group(1))
            continue
        block_match = _BLOCK_RE.match(line)
        if block_match:
            record = {'name': block_match.group('name'), 'time': current_time, 'force': {}, 'moment': {}}
            records.append(record)
            section = None
            continue
        if record is None:
            continue
        if _SECTION_FORCE_RE.match(line):
            section = 'force'
            continue
        if _SECTION_MOMENT_RE.match(line):
            section = 'moment'
            continue
        component_match = _COMPONENT_RE.match(line)
        if component_match and section is not None:
            vector = _parse_vector(component_match.group('vec'))
            if vector is not None:
                record[section][component_match.group('kind')] = vector
    for record in records:
        for section in ('force', 'moment'):
            components = record[section]
            if 'total' in components:
                continue
            if 'pressure' in components and 'viscous' in components:
                total = np.asarray(components['pressure'], dtype=float)
                total = total + np.asarray(components['viscous'], dtype=float)
                if 'porous' in components:
                    total = total + np.asarray(components['porous'], dtype=float)
                components['total'] = [float(v) for v in total]
            else:
                components['total'] = None
    return records

def parse_forces(text: str | None) -> dict:
    columns: list[str] = []
    rows: list[tuple[float, list[float]]] = []
    if not text:
        return {'columns': columns, 'rows': rows}
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith('# Time'):
            columns = stripped[len('# Time'):].strip().split()
            continue
        if not stripped or stripped.startswith('#'):
            continue
        parts = stripped.split()
        if len(parts) < 2:
            continue
        values = [_to_float(part) for part in parts]
        if any((value is None for value in values)):
            continue
        rows.append((values[0], values[1:]))
    return {'columns': columns, 'rows': rows}

def latest_total(parsed: dict | None) -> tuple[float, list[float]] | None:
    if not parsed:
        return None
    rows = parsed.get('rows') or []
    if not rows:
        return None
    (time_value, values) = rows[-1]
    if len(values) < 3:
        return None
    return (time_value, [float(v) for v in values[:3]])

def project_on_axis(vector: Sequence[float], axis: Sequence[float]) -> float | None:
    try:
        vec = np.asarray(list(vector), dtype=float)
        axis_vec = np.asarray(list(axis), dtype=float)
    except (TypeError, ValueError):
        return None
    if vec.shape != (3,) or axis_vec.shape != (3,):
        return None
    if not (np.all(np.isfinite(vec)) and np.all(np.isfinite(axis_vec))):
        return None
    norm = float(np.linalg.norm(axis_vec))
    if norm == 0.0:
        return None
    return float(np.dot(vec, axis_vec) / norm)
