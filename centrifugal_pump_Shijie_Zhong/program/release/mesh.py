# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import json
import sys
from dataclasses import fields as dataclass_fields
from pathlib import Path
import numpy as np
try:
    import pumpython as _kernel
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import pumpython as _kernel
MANIFEST_NAME = 'mesh_manifest.json'
MANIFEST_SCHEMA = 'pumpython-mesh-manifest'
MANIFEST_VERSION = 1
_GEOMETRY_KEYS = ('z_main', 'split', 'm_cut1', 'm_cut2', 'k_split')

def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'manifest contains a non-serializable object: {type(value).__name__}')

def _make_spec(mesh_spec):
    if mesh_spec is None:
        return _kernel.MeshSpec()
    if isinstance(mesh_spec, _kernel.MeshSpec):
        return mesh_spec
    if not isinstance(mesh_spec, dict):
        raise TypeError('mesh_spec must be dict, MeshSpec or None')
    known = {f.name for f in dataclass_fields(_kernel.MeshSpec)}
    unknown = sorted(set(mesh_spec) - known)
    if unknown:
        raise ValueError(f'mesh_spec contains unknown fields: {unknown}, allowed: {sorted(known)}')
    return _kernel.MeshSpec(**mesh_spec)

def _resolve_design(design: dict) -> tuple[dict, dict, dict]:
    if not isinstance(design, dict) or not design:
        raise ValueError('design must be non-empty dict (step-1 input or task/geometry)')
    if 'task' in design or 'geometry' in design:
        if not {'task', 'geometry'} <= set(design):
            raise ValueError('when reusing a design, task and geometry must be given together')
        (task, geometry) = (design['task'], design['geometry'])
        if not isinstance(task, dict) or not isinstance(geometry, dict):
            raise ValueError('task and geometry must both be dict')
        echo = {'source': 'task_geometry', 'input_data': None, 'pipeline': None}
    else:
        raise ValueError('the mesh interface accepts only an already assembled task and geometry; run design/build_geometry.py')
    missing = [key for key in _GEOMETRY_KEYS if key not in geometry]
    if missing:
        raise ValueError(f'geometry missing DesignCase required keys: {missing}')
    return (task, geometry, echo)

def build_mesh(design: dict, case_dir, *, mesh_spec=None, with_fluent: bool=False, with_quality: bool=False, patch_types: dict | None=None, title: str='pumpython hex mesh', n_passage: int=1) -> dict:
    (task, geometry, echo) = _resolve_design(design)
    spec = _make_spec(mesh_spec)
    root = Path(case_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    case = _kernel.DesignCase(_kernel.throughflow_input(task, geometry), int(geometry['z_main']), int(geometry['split']), float(geometry['m_cut1']), float(geometry['m_cut2']), float(geometry['k_split']), float(geometry.get('le_frac', 0.0) or 0.0))
    passage = _kernel.passage_build(case, spec, verbose=False)
    mesh = _kernel.hexmesh_build(passage, spec, n_passage=int(n_passage))
    check = mesh.check(passage)
    summary = _kernel.write_openfoam_polymesh(mesh, root, title=title, patch_types=patch_types)
    fluent = None
    if with_fluent:
        msh_path = _kernel.write_fluent_msh(root / 'passage.msh', mesh)
        fluent = {'msh_path': str(msh_path)}
    quality = None
    if with_quality:
        quality = _kernel.mesh_quality(mesh)
    echo['task'] = task
    echo['geometry'] = {'z_main': int(geometry['z_main']), 'split': int(geometry['split']), 'm_cut1': float(geometry['m_cut1']), 'm_cut2': float(geometry['m_cut2']), 'k_split': float(geometry['k_split']), 'le_frac': float(geometry.get('le_frac', 0.0) or 0.0)}
    manifest = {'schema': MANIFEST_SCHEMA, 'version': MANIFEST_VERSION, 'interface': 'mesh', 'backend': 'openfoam', 'case_dir': str(root), 'design': echo, 'mesh_spec': spec.report(), 'n_passage': int(n_passage), 'periodic': {'dtheta_rad': float(passage.dtheta), 'pitch_deg': 360.0 / float(geometry['z_main'])}, 'openfoam': summary, 'check': check, 'fluent': fluent, 'quality': quality, 'files': {'polymesh_dir': 'constant/polyMesh', 'manifest': MANIFEST_NAME, 'fluent_msh': 'passage.msh' if with_fluent else None}}
    text = json.dumps(manifest, ensure_ascii=False, indent=2, default=_json_default)
    (root / MANIFEST_NAME).write_text(text + '\n', encoding='utf-8')
    return manifest
