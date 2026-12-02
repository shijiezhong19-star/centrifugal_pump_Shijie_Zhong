# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import re
from typing import Sequence
_WORD_RE = re.compile('^[A-Za-z_][A-Za-z0-9_]*$')
_PATCH_PATTERN_RE = re.compile('^[A-Za-z0-9_.*?\\-]+$')
_FLOAT_RE = re.compile('^[+-]?(?:\\d+\\.?\\d*|\\.\\d+)(?:[eE][+-]?\\d+)?$')

def _validate_entry_name(entry_name: str) -> str:
    if not isinstance(entry_name, str) or not _WORD_RE.match(entry_name):
        raise ValueError(f'invalid function object entry name: {entry_name!r}')
    return entry_name

def _patch_token(patch_name: str) -> str:
    if not isinstance(patch_name, str) or not _PATCH_PATTERN_RE.match(patch_name):
        raise ValueError(f'invalid patch name: {patch_name!r}')
    if _WORD_RE.match(patch_name):
        return patch_name
    return f'"{patch_name}"'

def render_flow_rate_block(entry_name: str, patch_name: str, *, write_control: str='timeStep', write_interval: int=1, fields: Sequence[str]=('phi',)) -> str:
    _validate_entry_name(entry_name)
    patch_token = _patch_token(patch_name)
    if not isinstance(write_control, str) or not _WORD_RE.match(write_control):
        raise ValueError(f'invalid writeControl: {write_control!r}')
    if not isinstance(write_interval, int) or write_interval < 1:
        raise ValueError(f'invalid writeInterval: {write_interval!r}')
    field_tokens = [_validate_entry_name(field) for field in fields]
    if not field_tokens:
        raise ValueError('fields must not be empty: flow monitoring needs at least phi')
    lines = [f'{entry_name}', '{', '    type            surfaceFieldValue;', '    libs            (fieldFunctionObjects);', '    regionType      patch;', f'    name            {patch_token};', '    operation       sum;', f"    fields          ({' '.join(field_tokens)});", f'    writeControl    {write_control};', f'    writeInterval   {write_interval};', '    writeFields     false;', '    log             true;', '}']
    return '\n'.join(lines) + '\n'
