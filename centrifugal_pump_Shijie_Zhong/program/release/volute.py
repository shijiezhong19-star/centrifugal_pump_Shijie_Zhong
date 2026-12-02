# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import inspect
import json
import math
import sys
from pathlib import Path
import numpy as np
try:
    import pumpython as _kernel
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import pumpython as _kernel
try:
    from release import volute_cfd as _volute_cfd
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from release import volute_cfd as _volute_cfd
MANIFEST_NAME = 'volute_manifest.json'
MANIFEST_SCHEMA = 'pumpython-volute-manifest'
MANIFEST_VERSION = 1
VOLUTE_DIR = 'volute'
_STEP7_FROM_PARAMS = {'c_v': 'volute_c_v', 'gap_ratio': 'volute_gap_ratio', 'wrap_deg': 'volute_wrap_deg', 'shape': 'volute_shape', 'ratio': 'volute_ratio', 'tongue_mm': 'volute_tongue_mm', 'diffuser': 'volute_diffuser', 'diffuser_area_ratio': 'volute_area_ratio', 'diffuser_half_angle_deg': 'volute_half_angle_deg', 'diffuser_offset_mm': 'volute_offset_mm', 'n_theta': 'volute_n_theta'}
_DIRECT_KEYS = ('r2_mm', 'b2_mm', 'Q_m3s', 'Vu2_ms')
_SUMMARY_KEYS = ('r2_mm', 'R2_mm', 'b2_mm', 'r3_mm', 'b3_mm', 'section_shape', 'section_label', 'section_ratio', 'section_side_deg', 'A_throat_mm2', 'h_throat_mm', 'b_throat_mm', 'r_outer_max_mm', 'r_envelope_mm', 'K_2pi', 'vt2_ms', 'vt2_source', 'z_mid_mm', 'z_mid_source', 'tongue', 'diffuser', 'checks', 'repair', 'manifold')

def _quiet(message):
    pass

def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'manifest contains a non-serializable object: {type(value).__name__}')

def _json_finite(value):
    if isinstance(value, (float, np.floating)):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_finite(item) for (key, item) in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(item) for item in value]
    return value

def _keyword_defaults(func):
    return {name: param.default for (name, param) in inspect.signature(func).parameters.items() if param.default is not inspect.Parameter.empty}

def _check_options(options, allowed, func_name):
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise TypeError('options must be dict or None')
    unknown = sorted(set(options) - set(allowed))
    if unknown:
        raise ValueError(f'options containing {func_name} unrecognised keys: {unknown}, allowed: {sorted(allowed)}')
    return dict(options)

def _require_positive(mapping, keys, label):
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ValueError(f'{label} missing required keys: {missing}')
    for key in keys:
        value = mapping[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(value)) or (value <= 0.0):
            raise ValueError(f'{label}.{key} must be a positive finite real, got {value!r}')

def _step7_params(design, options):
    params = _keyword_defaults(_kernel.step7_volute)
    recorded = design.get('params') or {}
    for (kwarg, pkey) in _STEP7_FROM_PARAMS.items():
        if pkey in recorded:
            params[kwarg] = recorded[pkey]
    geometry = design.get('geometry') or {}
    if 'z_mid_mm' not in options and 'z_axial_mm' in geometry:
        params['z_mid_mm'] = float(geometry['z_axial_mm'])
    params.update(options)
    return params

def _design_volute(design, options, measured=None):
    if not isinstance(design, dict) or not design:
        raise ValueError('design must be non-empty dict')
    if measured is not None and (not isinstance(measured, dict)):
        raise TypeError('measured must be dict or None')
    if 'task' in design:
        exit_sol = design.get('exit_sol', design.get('exit'))
        if not isinstance(exit_sol, dict):
            raise ValueError('reusing a design requires exit_sol (or exit)dict')
        echo = {'source': 'design_result', 'input_data': None, 'pipeline': None}
    elif 'volute' in design:
        if measured is not None:
            raise ValueError('giving only a finished volute cannot be recomputed for a new measured recompute; also pass task+exit_sol')
        if options:
            raise ValueError('giving only a finished volute cannot override the design parameters;; to change parameters also pass task+exit_sol or pass the parameters directly')
        volute = design['volute']
        if not isinstance(volute, dict):
            raise ValueError("design['volute'] must be dict")
        return (volute, {'source': 'volute_result'}, None)
    elif set(_DIRECT_KEYS) <= set(design):
        if measured is not None:
            raise ValueError('direct r2/b2/Q/Vu2 path does not use measured; to inject measurements, use task+exit_sol')
        _require_positive(design, _DIRECT_KEYS, 'design')
        defaults = _keyword_defaults(_kernel.design_spiral_volute)
        opts = _check_options(options, defaults, 'design_spiral_volute')
        params = {key: design[key] for key in _DIRECT_KEYS}
        params.update(opts)
        volute = _kernel.design_spiral_volute(**params)
        return (volute, {'source': 'direct_parameters'}, params)
    else:
        raise ValueError('the volute interface accepts only task+exit_sol, an already finished volute, or supply directly r2_mm, b2_mm, Q_m3s, Vu2_ms')
    _require_positive(design['task'], ('Q_m3s',), 'task')
    _require_positive(exit_sol, ('R2_mm', 'b2_mm'), 'exit_sol')
    if measured is not None:
        opts = _check_options(options, _keyword_defaults(_kernel.step7_volute), 'step7_volute')
        params = _step7_params(design, opts)
        volute = _volute_cfd.volute_from_raw(design['task'], exit_sol, measured, **params)
        echo['volute_source'] = 'step7_volute(measured)'
        echo['measured'] = _volute_cfd.measured_from_raw(measured, task=design['task'], exit_sol=exit_sol)
    elif not options and isinstance(design.get('volute'), dict):
        volute = design['volute']
        params = None
        echo['volute_source'] = 'reused'
    else:
        opts = _check_options(options, _keyword_defaults(_kernel.step7_volute), 'step7_volute')
        params = _step7_params(design, opts)
        volute = _kernel.step7_volute(design['task'], exit_sol, design.get('measured') or {}, **params)
        echo['volute_source'] = 'step7_volute'
    echo['task'] = design['task']
    echo['exit_sol'] = exit_sol
    if measured is None:
        echo['measured'] = design.get('measured')
    echo['z_axial_mm'] = (design.get('geometry') or {}).get('z_axial_mm')
    return (volute, echo, params)

def build_volute(design: dict, case_dir, *, options: dict | None=None, r_in_mm: float | None=None, h_in_mm: float | None=None, measured: dict | None=None, logger=None) -> dict:
    (volute, echo, params) = _design_volute(design, options, measured=measured)
    root = Path(case_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    outdir = root / VOLUTE_DIR
    info = _kernel.export_volute_domain(volute, outdir, r_in_mm=r_in_mm, h_in_mm=h_in_mm, logger=logger if logger is not None else _quiet)

    def _rel(path):
        return str(Path(path).resolve().relative_to(root))
    summary = {key: volute[key] for key in _SUMMARY_KEYS if key in volute}
    manifest = {'schema': MANIFEST_SCHEMA, 'version': MANIFEST_VERSION, 'interface': 'volute', 'backend': 'none', 'case_dir': str(root), 'design': echo, 'volute_params': params, 'volute': summary, 'domain': info, 'files': {'manifest': MANIFEST_NAME, 'domain_stl': _rel(info['path']), 'domain_json': _rel(outdir / 'volute_fluid.json'), 'groups': {name: _rel(group['path']) for (name, group) in info['groups'].items()}}}
    manifest = _json_finite(manifest)
    text = json.dumps(manifest, ensure_ascii=False, indent=2, default=_json_default, allow_nan=False)
    (root / MANIFEST_NAME).write_text(text + '\n', encoding='utf-8')
    return manifest
