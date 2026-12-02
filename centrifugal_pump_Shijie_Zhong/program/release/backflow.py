# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
try:
    from . import post as post_api
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from release import post as post_api

def outlet_backflow_fraction(phi_faces, face_areas) -> float | None:
    phi = np.asarray(phi_faces, dtype=float).ravel()
    areas = np.asarray(face_areas, dtype=float).ravel()
    if phi.size != areas.size:
        raise ValueError(f'phi face count ({phi.size})and the face-area count ({areas.size})do not agree')
    if phi.size == 0:
        return None
    if not (np.all(np.isfinite(phi)) and np.all(np.isfinite(areas))):
        return None
    if np.any(areas < 0.0):
        return None
    total_area = float(areas.sum())
    if total_area <= 0.0:
        return None
    backflow_area = float(areas[phi < 0.0].sum())
    return backflow_area / total_area

def read_outlet_backflow_fraction(case_dir, outlet_patch='outlet') -> float | None:
    case = Path(case_dir)
    of_root = case
    if not (case / 'constant').is_dir() and (case / 'openfoam').is_dir():
        of_root = case / 'openfoam'
    time_dir = post_api._latest_time_dir(of_root)
    if time_dir is None:
        return None
    phi_path = time_dir / 'phi'
    if not phi_path.is_file():
        return None
    (_dims, patches) = post_api.parse_scalar_field(phi_path)
    values = patches.get(outlet_patch)
    if values is None or values.size == 0:
        return None
    areas = post_api.patch_areas(of_root).get(outlet_patch)
    if areas is None or areas.size != values.size:
        return None
    return outlet_backflow_fraction(values, areas)
