# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

def read_json(path: str | Path) -> dict:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f'input file not found:: {source}')
    value = json.loads(source.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'JSON top level must be an object: {source}')
    return value

def restore_geometry_arrays(geometry: dict) -> dict:
    if not isinstance(geometry, dict):
        raise TypeError('geometry must be dict')
    restored = dict(geometry)
    walls = restored.get('walls')
    if isinstance(walls, dict):
        restored['walls'] = {name: np.asarray(points, float) if isinstance(points, (list, tuple)) else points for (name, points) in walls.items()}
    for key in ('hub', 'shroud', 'thick_profile_mm'):
        value = restored.get(key)
        if isinstance(value, (list, tuple)):
            restored[key] = np.asarray(value, float)
    return restored

def load_case_inputs(inputs_dir: str | Path) -> tuple[dict, dict]:
    root = Path(inputs_dir).expanduser().resolve()
    task = read_json(root / 'task.json')
    geometry = restore_geometry_arrays(read_json(root / 'geometry.json'))
    missing_task = sorted({'Q_m3s', 'omega', 'rho'} - set(task))
    missing_geometry = sorted({'d2_mm', 'b2_mm', 'beta2_deg', 'hub', 'shroud'} - set(geometry))
    if missing_task or missing_geometry:
        details = []
        if missing_task:
            details.append(f'task missing {missing_task}')
        if missing_geometry:
            details.append(f'geometry missing {missing_geometry}')
        raise ValueError('input contract is incomplete: ' + '; '.join(details))
    return (task, geometry)
