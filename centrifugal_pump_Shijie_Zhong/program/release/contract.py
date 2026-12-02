# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import json
import math
import os
import tempfile
INTERFACES = ('mesh', 'openfoam', 'post')
STAGES = {'mesh': ('generate', 'write_fluent', 'write_openfoam', 'check'), 'openfoam': ('setup', 'check_mesh', 'run', 'read'), 'post': ('readback', 'report')}
BACKEND_OPENFOAM = 'OpenFOAM'
BACKEND_FLUENT = 'Fluent'
BACKEND_NONE = 'none'
BACKEND_UNKNOWN = 'unknown'
BACKENDS = (BACKEND_OPENFOAM, BACKEND_FLUENT, BACKEND_NONE, BACKEND_UNKNOWN)
STATUSES = ('pending', 'running', 'ok', 'failed', 'skipped')
STRICT_MAX_NONORTHO_DEG = 65.0
MANIFEST_NAME = 'manifest.json'
CASE_DIRS = ('inputs', 'mesh', 'openfoam', 'post')
CASE_FILES = {'manifest': MANIFEST_NAME, 'task': 'inputs/task.json', 'geometry': 'inputs/geometry.json', 'fluent_mesh': 'mesh/pump.msh', 'mesh_check': 'mesh/mesh_check.json', 'checkmesh_log': 'openfoam/log.checkMesh', 'readback': 'post/readback.json', 'readback_md': 'post/readback.md'}
POLYMESH_DIR = 'openfoam/constant/polyMesh'
REQUIRED_KEYS = ('interface', 'stage', 'case_dir', 'backend', 'status')
_MESH_CHECK_BOOL_KEYS = ('mesh_ok', 'strict_gate_passed')
_MESH_CHECK_COUNT_KEYS = ('failed_checks', 'n_points', 'n_cells')
_MESH_CHECK_FLOAT_KEYS = ('max_non_orthogonality_deg', 'avg_non_orthogonality_deg', 'max_skewness')

def _is_number(value):
    return isinstance(value, (int, float)) and (not isinstance(value, bool)) and math.isfinite(value)

def _is_nonempty_str(value):
    return isinstance(value, str) and bool(value.strip())

def manifest_path(case_dir):
    return os.path.join(os.fspath(case_dir), MANIFEST_NAME)

def case_paths(case_dir):
    base = os.fspath(case_dir)
    paths = {name: os.path.join(base, rel) for (name, rel) in CASE_FILES.items()}
    paths['polymesh'] = os.path.join(base, POLYMESH_DIR)
    return paths

def ensure_case_layout(case_dir):
    base = os.fspath(case_dir)
    for name in CASE_DIRS:
        os.makedirs(os.path.join(base, name), exist_ok=True)
    return case_paths(base)

def _validate_mesh_check(summary, errors):
    if summary is None:
        return
    if not isinstance(summary, dict):
        errors.append('mesh_check must be dict or None')
        return
    for key in _MESH_CHECK_BOOL_KEYS:
        if key in summary and summary[key] is not None:
            if not isinstance(summary[key], bool):
                errors.append('mesh_check.%s must be bool or None' % key)
    for key in _MESH_CHECK_COUNT_KEYS:
        if key in summary and summary[key] is not None:
            value = summary[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                errors.append('mesh_check.%s must be a non-negative integer or None' % key)
    for key in _MESH_CHECK_FLOAT_KEYS:
        if key in summary and summary[key] is not None:
            value = summary[key]
            if not _is_number(value) or value < 0:
                errors.append('mesh_check.%s must be a non-negative finite real or None' % key)
    failed = summary.get('failed_checks')
    if summary.get('mesh_ok') is True and isinstance(failed, int) and (failed > 0):
        errors.append('mesh_check is self-contradictory: failed_checks>0 but it is marked mesh_ok=True')
    peak = summary.get('max_non_orthogonality_deg')
    if summary.get('strict_gate_passed') is True and _is_number(peak) and (peak >= STRICT_MAX_NONORTHO_DEG):
        errors.append('mesh_check is self-contradictory: maximum non-orthogonality %g° failed the official <65° strict gate, must not be flagged strict_gate_passed=True' % peak)

def validate_manifest(manifest):
    errors = []
    if not isinstance(manifest, dict):
        return ['manifest must be dict']
    for key in REQUIRED_KEYS:
        if key not in manifest:
            errors.append('missing required keys %s' % key)
    interface = manifest.get('interface')
    if 'interface' in manifest and interface not in INTERFACES:
        errors.append('interface must be %s one of' % (INTERFACES,))
    if 'stage' in manifest and (not _is_nonempty_str(manifest.get('stage'))):
        errors.append('stage must be a non-empty string')
    if 'case_dir' in manifest and (not _is_nonempty_str(manifest.get('case_dir'))):
        errors.append('case_dir must be a non-empty path string')
    if 'backend' in manifest and manifest.get('backend') not in BACKENDS:
        errors.append('backend must be %s one of' % (BACKENDS,))
    if 'status' in manifest and manifest.get('status') not in STATUSES:
        errors.append('status must be %s one of' % (STATUSES,))
    if 'torque_nm' in manifest:
        torque = manifest.get('torque_nm')
        if torque is not None and (not _is_number(torque)):
            errors.append('torque_nm must be a finite real or None (do not fabricate readings)')
    if 'mesh_check' in manifest:
        _validate_mesh_check(manifest.get('mesh_check'), errors)
    return errors

def read_manifest(case_dir):
    target = os.fspath(case_dir)
    if os.path.isdir(target):
        target = manifest_path(target)
    with open(target, 'r', encoding='utf-8') as handle:
        return json.load(handle)

def _atomic_write_json(path, data):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    (fd, tmp_path) = tempfile.mkstemp(prefix='.manifest-', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def write_manifest(manifest, case_dir=None):
    errors = validate_manifest(manifest)
    if errors:
        raise ValueError('manifest validation failed: ' + '; '.join(errors))
    base = os.fspath(case_dir) if case_dir is not None else manifest['case_dir']
    target = manifest_path(base)
    _atomic_write_json(target, manifest)
    return target

def update_manifest(case_dir, **fields):
    target = os.fspath(case_dir)
    path = manifest_path(target)
    current = read_manifest(path) if os.path.isfile(path) else {}
    merged = dict(current)
    merged.update(fields)
    write_manifest(merged, case_dir=target)
    return merged
