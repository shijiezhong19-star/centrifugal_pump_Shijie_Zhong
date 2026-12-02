# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import re
import math
from typing import Mapping, Sequence
from release.fo_text import fmt_number as _fmt_number
_WORD_RE = re.compile('^[A-Za-z_][A-Za-z0-9_]*$')
_FIELD_RE = re.compile('^[A-Za-z_][A-Za-z0-9_]*(?:\\([A-Za-z_][A-Za-z0-9_]*\\))?$')
_PATCH_PATTERN_RE = re.compile('^[A-Za-z0-9_.*?\\-]+$')
PRESSURE_MODES = ('static', 'total')
PRESSURE_FIELDS = ('static(p)', 'total(p)', 'p')
THETA_FIELDS = ('Utheta', 'rVtheta')
RELATIVE_THETA_FIELDS = ('Wtheta', 'rWtheta')
VELOCITY_FIELDS = ('Utheta', 'rVtheta', 'Wtheta', 'rWtheta', 'Uz', 'Urad')
ABS_OPERATION = 'absWeightedAreaAverage'
FLUX_OPERATION = 'weightedAreaAverage'
OPERATIONS = (ABS_OPERATION, FLUX_OPERATION)
_U_THETA_EXPRESSION = '(-U.x()*pos().y() + U.y()*pos().x())/hypot(pos().x(), pos().y())'
_R_V_THETA_EXPRESSION = '(-U.x()*pos().y() + U.y()*pos().x())'
_U_Z_EXPRESSION = 'U.z()'
_U_RAD_EXPRESSION = '(U.x()*pos().x() + U.y()*pos().y())/hypot(pos().x(), pos().y())'
OMEGA_FIELD_DIMENSIONS = '[0 0 -1 0 0 0 0]'

def omega_field_name(prefix: str='readback') -> str:
    return f'{prefix}Omega'

def w_theta_expression(theta_field: str, omega_field: str) -> str:
    return f'{theta_field} - {omega_field}*hypot(pos().x(), pos().y())'

def r_w_theta_expression(rvtheta_field: str, omega_field: str) -> str:
    return f'{rvtheta_field} - {omega_field}*hypot(pos().x(), pos().y())*hypot(pos().x(), pos().y())'

def omega_field_expression(omega: float) -> str:
    return _fmt_number(float(omega))

def _validate_entry_name(entry_name: str) -> str:
    if not isinstance(entry_name, str) or not _WORD_RE.match(entry_name):
        raise ValueError(f'invalid function object entry name: {entry_name!r}')
    return entry_name

def _validate_field_name(field: str) -> str:
    if not isinstance(field, str) or not _FIELD_RE.match(field):
        raise ValueError(f'invalid field name: {field!r}')
    return field

def _patch_token(patch_name: str) -> str:
    if not isinstance(patch_name, str) or not _PATCH_PATTERN_RE.match(patch_name):
        raise ValueError(f'invalid patch name: {patch_name!r}')
    if _WORD_RE.match(patch_name):
        return patch_name
    return f'"{patch_name}"'

def render_pressure_block(entry_name: str, *, mode: str, rho_inf: float, field: str='p', u_field: str='U', write_control: str='timeStep', write_interval: int=1) -> str:
    _validate_entry_name(entry_name)
    _validate_field_name(field)
    if mode not in PRESSURE_MODES:
        raise ValueError(f'mode allows only {PRESSURE_MODES}, got {mode!r}')
    if not isinstance(rho_inf, (int, float)) or not float(rho_inf) > 0.0:
        raise ValueError(f'rho_inf must be a positive finite real, got {rho_inf!r}')
    if not _WORD_RE.match(u_field):
        raise ValueError(f'invalid velocity field name: {u_field!r}')
    lines = [f'{entry_name}', '{', '    type            pressure;', '    libs            (fieldFunctionObjects);', f'    mode            {mode};', f'    field           {field};', f'    U               {u_field};', '    rho             rhoInf;', f'    rhoInf          {_fmt_number(rho_inf)};', f'    executeControl  {write_control};', f'    executeInterval {write_interval};', '    writeControl    none;', f'    writeInterval   {write_interval};', '}']
    return '\n'.join(lines) + '\n'

def render_theta_field_block(entry_name: str, *, field: str, expression: str, dimensions: str, u_field: str='U', write_control: str='timeStep', write_interval: int=1) -> str:
    _validate_entry_name(entry_name)
    _validate_field_name(field)
    if not _WORD_RE.match(u_field):
        raise ValueError(f'invalid velocity field name: {u_field!r}')
    if not re.fullmatch('\\[\\s*\\d+(?:\\s+-?\\d+){6}\\s*\\]', dimensions.strip()):
        raise ValueError(f'invalid dimensions: {dimensions!r}')
    lines = [f'{entry_name}', '{', '    type            exprField;', '    libs            (fieldFunctionObjects);', f'    field           {field};', '    action          new;', '    store           true;', '    useNamePrefix   false;', f'    expression      "{expression}";', f'    dimensions      {dimensions.strip()};', f'    executeControl  {write_control};', f'    executeInterval {write_interval};', '    writeControl    none;', f'    writeInterval   {write_interval};', '}']
    return '\n'.join(lines) + '\n'

def render_surface_block(entry_name: str, *, patch_name: str, operation: str, fields: Sequence[str], weight_field: str='phi', write_control: str='timeStep', write_interval: int=1) -> str:
    _validate_entry_name(entry_name)
    patch_token = _patch_token(patch_name)
    if operation not in OPERATIONS:
        raise ValueError(f'operation allows only {OPERATIONS}, got {operation!r}')
    field_tokens = [_validate_field_name(field) for field in fields]
    if not field_tokens:
        raise ValueError('fields must not be empty: monitoring needs at least one field')
    if len(set(field_tokens)) != len(field_tokens):
        raise ValueError(f'fields has duplicate field names: {field_tokens}')
    if not _WORD_RE.match(weight_field):
        raise ValueError(f'invalid weight field name: {weight_field!r}')
    lines = [f'{entry_name}', '{', '    type            surfaceFieldValue;', '    libs            (fieldFunctionObjects);', '    regionType      patch;', f'    name            {patch_token};', f'    operation       {operation};', f"    fields          ({' '.join(field_tokens)});", f'    weightField     {weight_field};', f'    executeControl  {write_control};', f'    executeInterval {write_interval};', f'    writeControl    {write_control};', f'    writeInterval   {write_interval};', '    writeFields     false;', '    log             true;', '}']
    return '\n'.join(lines) + '\n'
R2_OPERATIONS = ('areaAverage', 'areaNormalIntegrate', ABS_OPERATION, FLUX_OPERATION)

def _r2_section_numbers(r2: Mapping[str, float]) -> tuple[float, ...]:
    try:
        radius = float(r2['radius_m'])
        z_min = float(r2['z_min_m'])
        z_max = float(r2['z_max_m'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('r2 must contain finite radius_m/z_min_m/z_max_m') from exc
    if not all((math.isfinite(v) for v in (radius, z_min, z_max))):
        raise ValueError('r2 section coordinates must be finite reals')
    if radius <= 0.0 or not z_max > z_min:
        raise ValueError('r2 section requires radius_m>0 and z_max_m>z_min_m')
    pad = max(10.0 * radius, 10.0 * (z_max - z_min))
    return (radius, z_min, z_max, z_min - pad, z_max + pad, 2.0 * radius)

def render_r2_surface_block(entry_name: str, *, r2: Mapping[str, float], operation: str, fields: Sequence[str], weight_field: str='U', write_control: str='timeStep', write_interval: int=1) -> str:
    _validate_entry_name(entry_name)
    if operation not in R2_OPERATIONS:
        raise ValueError(f'R2 operation allows only {R2_OPERATIONS}')
    field_tokens = [_validate_field_name(field) for field in fields]
    if not field_tokens or len(set(field_tokens)) != len(field_tokens):
        raise ValueError('R2 fields must be non-empty and unique')
    if not _WORD_RE.match(weight_field):
        raise ValueError(f'invalid R2 weight-field name: {weight_field!r}')
    (radius, z_min, z_max, z_low, z_high, xy) = _r2_section_numbers(r2)
    lines = [entry_name, '{', '    type            surfaceFieldValue;', '    libs            (fieldFunctionObjects);', '    regionType      sampledSurface;', '    name            r2Wet;', '    sampledSurfaceDict', '    {', '        type        distanceSurface;', '        distance    0;', '        signed      true;', '        interpolate true;', '        surfaceType searchableCylinder;', f'        point1      (0 0 {_fmt_number(z_low)});', f'        point2      (0 0 {_fmt_number(z_high)});', f'        radius      {_fmt_number(radius)};', f'        bounds      (-{_fmt_number(xy)} -{_fmt_number(xy)} {_fmt_number(z_min)}) ({_fmt_number(xy)} {_fmt_number(xy)} {_fmt_number(z_max)});', '    }', f'    operation       {operation};', f"    fields          ({' '.join(field_tokens)});", f'    weightField     {weight_field};', f'    executeControl  {write_control};', f'    executeInterval {write_interval};', f'    writeControl    {write_control};', f'    writeInterval   {write_interval};', '    writeFields     false;', '    log             true;', '}']
    return '\n'.join(lines) + '\n'

def render_r2_blocks(*, r2: Mapping[str, float], prefix: str='readback', write_control: str='timeStep', write_interval: int=1) -> list[str]:
    _r2_section_numbers(r2)
    specs = (('R2UradPos', 'r2UradPos', '0.5*(Urad+mag(Urad))/max(mag(Urad),1e-30)*U', '[0 1 -1 0 0 0 0]'), ('R2UradNeg', 'r2UradNeg', '0.5*(Urad-mag(Urad))/max(mag(Urad),1e-30)*U', '[0 1 -1 0 0 0 0]'), ('R2BackflowField', 'r2Backflow', '0.5*(mag(Urad)-Urad)/max(mag(Urad),1e-30)', '[0 0 0 0 0 0 0]'), ('R2UradFluxField', 'r2UradFlux', 'Urad*U', '[0 2 -2 0 0 0 0]'), ('R2UradAbsFluxField', 'r2UradAbsFlux', 'mag(Urad)*U', '[0 2 -2 0 0 0 0]'))
    blocks = [render_theta_field_block(f'{prefix}{tag}', field=field, expression=expression, dimensions=dimensions, write_control=write_control, write_interval=write_interval) for (tag, field, expression, dimensions) in specs]
    for (tag, operation, fields) in (('R2Area', 'areaAverage', ('Urad', 'r2Backflow')), ('R2FluxComponents', 'areaNormalIntegrate', ('U', 'r2UradPos', 'r2UradNeg', 'r2UradFlux', 'r2UradAbsFlux')), ('R2FluxMean', FLUX_OPERATION, ('Urad',)), ('R2AbsFluxMean', ABS_OPERATION, ('Urad',))):
        blocks.append(render_r2_surface_block(f'{prefix}{tag}', r2=r2, operation=operation, fields=fields, weight_field='U', write_control=write_control, write_interval=write_interval))
    return blocks

def render_readback_blocks(*, inlet_patch: str, outlet_patch: str, rho_inf: float, omega: float=0.0, prefix: str='readback', write_control: str='timeStep', write_interval: int=1) -> list[str]:
    _validate_entry_name(prefix)
    if not isinstance(rho_inf, (int, float)) or not float(rho_inf) > 0.0:
        raise ValueError(f'rho_inf must be a positive finite real, got {rho_inf!r}')
    if not isinstance(omega, (int, float)) or not math.isfinite(float(omega)):
        raise ValueError(f'omega must be a finite real, got {omega!r}')
    if inlet_patch == outlet_patch:
        raise ValueError('inlet/outlet patch name must differ from the inlet, or the monitor dictionary keys collide')
    blocks: list[str] = []
    blocks.append(render_pressure_block(f'{prefix}Static', mode='static', rho_inf=rho_inf, write_control=write_control, write_interval=write_interval))
    blocks.append(render_pressure_block(f'{prefix}Total', mode='total', rho_inf=rho_inf, write_control=write_control, write_interval=write_interval))
    blocks.append(render_theta_field_block(f'{prefix}Utheta', field='Utheta', expression=_U_THETA_EXPRESSION, dimensions='[0 1 -1 0 0 0 0]', write_control=write_control, write_interval=write_interval))
    blocks.append(render_theta_field_block(f'{prefix}RVtheta', field='rVtheta', expression=_R_V_THETA_EXPRESSION, dimensions='[0 2 -1 0 0 0 0]', write_control=write_control, write_interval=write_interval))
    omega_name = omega_field_name(prefix)
    blocks.append(render_theta_field_block(f'{prefix}Omega', field=omega_name, expression=omega_field_expression(omega), dimensions=OMEGA_FIELD_DIMENSIONS, write_control=write_control, write_interval=write_interval))
    blocks.append(render_theta_field_block(f'{prefix}Wtheta', field='Wtheta', expression=w_theta_expression('Utheta', omega_name), dimensions='[0 1 -1 0 0 0 0]', write_control=write_control, write_interval=write_interval))
    blocks.append(render_theta_field_block(f'{prefix}RWtheta', field='rWtheta', expression=r_w_theta_expression('rVtheta', omega_name), dimensions='[0 2 -1 0 0 0 0]', write_control=write_control, write_interval=write_interval))
    blocks.append(render_theta_field_block(f'{prefix}Uz', field='Uz', expression=_U_Z_EXPRESSION, dimensions='[0 1 -1 0 0 0 0]', write_control=write_control, write_interval=write_interval))
    blocks.append(render_theta_field_block(f'{prefix}Urad', field='Urad', expression=_U_RAD_EXPRESSION, dimensions='[0 1 -1 0 0 0 0]', write_control=write_control, write_interval=write_interval))
    sides = (('In', inlet_patch), ('Out', outlet_patch))
    for (side, patch) in sides:
        for operation in OPERATIONS:
            tag = 'Abs' if operation == ABS_OPERATION else 'Flux'
            blocks.append(render_surface_block(f'{prefix}Press{side}{tag}', patch_name=patch, operation=operation, fields=PRESSURE_FIELDS, write_control=write_control, write_interval=write_interval))
            blocks.append(render_surface_block(f'{prefix}Vel{side}{tag}', patch_name=patch, operation=operation, fields=VELOCITY_FIELDS, write_control=write_control, write_interval=write_interval))
    return blocks

def describe_readback(*, inlet_patch: str, outlet_patch: str, rho_inf: float, omega: float=0.0, prefix: str='readback', r2: Mapping[str, float] | None=None) -> Mapping[str, object]:
    blocks = render_readback_blocks(inlet_patch=inlet_patch, outlet_patch=outlet_patch, rho_inf=rho_inf, omega=omega, prefix=prefix)
    if r2 is not None:
        blocks.extend(render_r2_blocks(r2=r2, prefix=prefix))
    entries = []
    for block in blocks:
        lines = block.splitlines()
        entry_name = lines[0]
        body = '\n'.join(lines)
        if 'type            pressure;' in body:
            kind = 'pressure'
        elif 'type            exprField;' in body:
            kind = 'exprField'
        else:
            kind = 'surfaceFieldValue'
        entries.append({'name': entry_name, 'type': kind})
    return {'inlet_patch': inlet_patch, 'outlet_patch': outlet_patch, 'rho_inf': float(rho_inf), 'omega': float(omega), 'entries': entries, 'pressure_fields': list(PRESSURE_FIELDS), 'theta_fields': list(THETA_FIELDS), 'relative_theta_fields': list(RELATIVE_THETA_FIELDS), 'velocity_fields': list(VELOCITY_FIELDS), 'omega_field': omega_field_name(prefix), 'omega_dimensions': OMEGA_FIELD_DIMENSIONS, 'operations': list(OPERATIONS), 'r2': None if r2 is None else {'radius_m': float(r2['radius_m']), 'z_min_m': float(r2['z_min_m']), 'z_max_m': float(r2['z_max_m']), 'region_type': 'sampledSurface(distanceSurface/searchableCylinder)', 'weight_field': 'U', 'source': 'cfd-r2-flux'}, 'r2_operations': list(R2_OPERATIONS)}
