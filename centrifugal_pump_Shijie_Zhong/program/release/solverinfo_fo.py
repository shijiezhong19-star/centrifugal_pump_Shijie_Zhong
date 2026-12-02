# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import re
from typing import Sequence
_DEFAULT_FIELDS = ('U', 'p', 'k', 'omega')
_VECTOR_COMPONENTS = ('x', 'y', 'z')
_WORD_RE = re.compile('^[A-Za-z_][A-Za-z0-9_]*$')
_FIELD_PATTERN_RE = re.compile('^[A-Za-z0-9_.*?\\-]+$')
_WRITE_CONTROLS = ('timeStep', 'writeTime', 'runTime', 'adjustableRunTime', 'clockTime', 'cpuTime')
_FLOAT_RE = re.compile('^[+-]?(?:\\d+\\.?\\d*|\\.\\d+)(?:[eE][+-]?\\d+)?$')

def _field_token(field_name: str) -> str:
    if not isinstance(field_name, str) or not _FIELD_PATTERN_RE.match(field_name):
        raise ValueError(f'invalid field name: {field_name!r}')
    if _WORD_RE.match(field_name):
        return field_name
    return f'"{field_name}"'

def render_solver_info_block(entry_name: str='solverInfo', *, fields: Sequence[str]=_DEFAULT_FIELDS, write_control: str='timeStep', write_interval: int=1, write_residual_fields: bool=False, log: bool=True) -> str:
    if not isinstance(entry_name, str) or not _WORD_RE.match(entry_name):
        raise ValueError(f'invalid function object entry name: {entry_name!r}')
    field_list = list(fields)
    if not field_list:
        raise ValueError('fields must not be empty: residual monitoring needs at least one equation field')
    field_tokens = [_field_token(field) for field in field_list]
    if write_control not in _WRITE_CONTROLS:
        raise ValueError(f'writeControl must be {_WRITE_CONTROLS} one of')
    if not isinstance(write_interval, int) or isinstance(write_interval, bool) or write_interval < 1:
        raise ValueError('writeInterval must be an integer >= 1')
    lines = [f'{entry_name}', '{', '    type            solverInfo;', '    libs            (utilityFunctionObjects);', f"    fields          ({' '.join(field_tokens)});", f"    writeResidualFields {('yes' if write_residual_fields else 'no')};", f"    log             {('true' if log else 'false')};", f'    writeControl    {write_control};', f'    writeInterval   {write_interval};', '}']
    return '\n'.join(lines) + '\n'

def parse_solver_info_dat(text: str | None) -> dict:
    columns: list[str] = []
    times: list[float] = []
    rows: list[tuple[str, ...]] = []
    if text:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith('#'):
                tokens = line.lstrip('#').split()
                if tokens and tokens[0] == 'Time':
                    columns = tokens[1:]
                continue
            tokens = line.split()
            if len(tokens) < 2 or not _FLOAT_RE.match(tokens[0]):
                continue
            if columns and len(tokens) != len(columns) + 1:
                continue
            times.append(float(tokens[0]))
            rows.append(tuple(tokens[1:]))
    return {'columns': tuple(columns), 'times': tuple(times), 'rows': tuple(rows)}

def latest_initial_residuals(text: str | None, fields: Sequence[str]=_DEFAULT_FIELDS) -> dict:
    field_list = list(fields)
    if not field_list:
        raise ValueError('fields must not be empty: give at least one equation-field name')
    for field in field_list:
        if not isinstance(field, str) or not _WORD_RE.match(field):
            raise ValueError(f'invalid equation field name: {field!r}')
    result: dict[str, float | None] = {field: None for field in field_list}
    parsed = parse_solver_info_dat(text)
    if not parsed['columns'] or not parsed['rows']:
        return result
    last_row = dict(zip(parsed['columns'], parsed['rows'][-1]))
    for field in field_list:
        candidates = [f'{field}_initial']
        candidates.extend((f'{field}{cmpt}_initial' for cmpt in _VECTOR_COMPONENTS))
        tokens = [last_row[name] for name in candidates if name in last_row]
        if not tokens or not all((_FLOAT_RE.match(token) for token in tokens)):
            continue
        result[field] = max((float(token) for token in tokens))
    return result
