# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import re
import sys
from pathlib import Path
import numpy as np
_ROOT = Path(__file__).resolve().parent.parent
_PROGRAM = _ROOT / 'program'
if str(_PROGRAM) not in sys.path:
    sys.path.insert(0, str(_PROGRAM))
from release import volute_mesh as VM
GROUPS = (('vol_inlet', 'INLET'), ('vol_wall', 'WALL'), ('vol_outlet', 'OUTLET'))

def mirror_tris(tris: np.ndarray) -> np.ndarray:
    out = np.array(tris, dtype=float, copy=True)
    out[:, :, 1] *= -1.0
    return out[:, [0, 2, 1], :]

def write_binary_stl(path: Path, tris: np.ndarray) -> Path:
    tris = np.asarray(tris, dtype=np.float32)
    n = int(tris.shape[0])
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        handle.write(b'binary STL mirrored volute group surface'.ljust(80, b'\x00'))
        handle.write(np.uint32(n).tobytes())
        for i in range(n):
            handle.write(normals[i].tobytes())
            handle.write(tris[i].tobytes())
            handle.write(b'\x00\x00')
    return path

def build_mesh(case_dir: Path, volute_dir: Path, *, margin: float=0.12, levels: int | str='2,3', included_angle: float=150.0, timeout: float=1800.0, n_layers: int=0, n_cells_between_levels: int=4, implicit_snap: bool=False, mirror_y: bool=True) -> dict:
    groups_dir = volute_dir / 'groups'
    full_stl = volute_dir / 'volute_fluid.stl'
    for (name, _patch) in GROUPS:
        if not (groups_dir / f'{name}.stl').is_file():
            raise FileNotFoundError(groups_dir / f'{name}.stl')
    if not full_stl.is_file():
        raise FileNotFoundError(full_stl)
    tris_m = VM.read_binary_stl(full_stl) * VM.DEFAULT_SCALE
    audit = VM.tri_manifold_report(tris_m)
    if audit['boundary'] or audit['nonmanifold'] or audit['winding']:
        raise ValueError(f'volute STL failed the watertight/winding check: {audit}')
    if audit['signed_volume_m3'] <= 0.0:
        raise ValueError('volute STL oriented volume is not positive')
    if mirror_y:
        tris_m = mirror_tris(tris_m)
    box = VM.background_box(tris_m, margin_fraction=margin)
    location = VM.locate_inside_point(tris_m)
    stl_names = [f'{patch}.stl' for (_name, patch) in GROUPS]
    system_dir = case_dir / 'system'
    tri_dir = case_dir / 'constant' / 'triSurface'
    system_dir.mkdir(parents=True, exist_ok=True)
    tri_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / 'log').mkdir(exist_ok=True)
    VM._write_text(system_dir / 'blockMeshDict', VM.render_block_mesh_dict(box, box['cells']))
    VM._write_text(system_dir / 'surfaceFeatureExtractDict', VM.render_surface_feature_extract_dict(stl_names, included_angle))
    if isinstance(levels, str):
        level_spec = tuple((int(x) for x in levels.split(',')))
    else:
        level_spec = int(levels)
    snap_text = VM.render_snappy_hex_mesh_dict(stl_names, location, levels=level_spec, n_layers=n_layers)
    snap_text = re.sub('nCellsBetweenLevels\\s+\\d+;', f'nCellsBetweenLevels {int(n_cells_between_levels)};', snap_text, count=1)
    snap_text = re.sub('implicitFeatureSnap\\s+(true|false);', 'implicitFeatureSnap %s;' % ('true' if implicit_snap else 'false'), snap_text, count=1)
    snap_text = re.sub('explicitFeatureSnap\\s+(true|false);', 'explicitFeatureSnap %s;' % ('false' if implicit_snap else 'true'), snap_text, count=1)
    snap_text = re.sub('maxConcave\\s+\\d+;', 'maxConcave 70;', snap_text, count=1)
    VM._write_text(system_dir / 'snappyHexMeshDict', snap_text)
    VM._write_text(system_dir / 'controlDict', VM.render_control_dict())
    VM._write_text(system_dir / 'fvSchemes', VM.render_fv_schemes_dict())
    VM._write_text(system_dir / 'fvSolution', VM.render_fv_solution_dict())
    scale_text = '(' + ' '.join((VM._fmt(VM.DEFAULT_SCALE) for _ in range(3))) + ')'
    src_dir = case_dir / 'constant' / 'triSurface_src'
    steps = []
    for (name, patch) in GROUPS:
        tris = VM.read_binary_stl(groups_dir / f'{name}.stl')
        if mirror_y:
            tris = mirror_tris(tris)
        src = write_binary_stl(src_dir / f'{patch}.stl', tris).resolve()
        steps.append((f"surfaceTransformPoints -scale '{scale_text}' '{src}' 'constant/triSurface/{patch}.stl'", f'log/surfaceTransformPoints.{patch}.log'))
    steps.append(('blockMesh', 'log/blockMesh.log'))
    steps.append(('surfaceFeatureExtract', 'log/surfaceFeatureExtract.log'))
    steps.append(('snappyHexMesh -overwrite', 'log/snappyHexMesh.log'))
    steps.append(('checkMesh -allGeometry -allTopology', 'log/checkMesh.log'))
    runs = []
    for (inner, log_name) in steps:
        result = VM._run_tool(case_dir, inner, case_dir / log_name, timeout)
        runs.append({'inner': inner, 'returncode': result['returncode'], 'log': log_name})
        print(f"[mesh] {inner.split()[0]:24s} rc={result['returncode']}")
        if result['returncode'] != 0 and (not inner.startswith('checkMesh')):
            raise RuntimeError(f"{inner} failed (rc={result['returncode']}); see {log_name}")
    check_text = (case_dir / 'log/checkMesh.log').read_text(encoding='utf-8', errors='replace')
    check = VM.parse_check_mesh(check_text)
    return {'audit': audit, 'background': box, 'location_in_mesh_m': list(location), 'levels': level_spec, 'n_layers': n_layers, 'runs': runs, 'mirror_y': bool(mirror_y), 'check_mesh': check}
