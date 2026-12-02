# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import math
import os
import re
import shlex
import struct
import subprocess
from pathlib import Path
from typing import Sequence
import numpy as np
OPENFOAM_WRAPPER = os.environ.get('OPENFOAM_WRAPPER', 'openfoam2606')

def _wrapper_env() -> dict:
    env = dict(os.environ)
    env.setdefault('LC_ALL', 'C')
    env.setdefault('LANG', 'C')
    return env
DEFAULT_SCALE = 0.001
DEFAULT_INCLUDED_ANGLE = 150.0
DEFAULT_LEVELS = (1, 2)
DEFAULT_N_LAYERS = 0
_STL_NAME_RE = re.compile('^[A-Za-z_][A-Za-z0-9_]*\\.stl$')
_RAY_DIRECTION = np.array([0.123, 0.271, 1.0], dtype=float)
_RAY_DIRECTION /= np.linalg.norm(_RAY_DIRECTION)

def _finite_float(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f'{name} must be numeric, got {value!r}')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f'{name} must be a finite number, got {value!r}')
    return result

def _positive_float(value, name: str) -> float:
    result = _finite_float(value, name)
    if result <= 0.0:
        raise ValueError(f'{name} must be greater than 0, got {value!r}')
    return result

def _nonneg_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an integer >= 0, got {value!r}')
    result = int(value)
    if result < 0:
        raise ValueError(f'{name} must >=0, got {value!r}')
    return result

def _points3(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f'{name} must be (N, 3), got {array.shape}')
    if not np.all(np.isfinite(array)):
        raise ValueError(f'{name} containing NaN/Inf')
    if array.shape[0] == 0:
        raise ValueError(f'{name} must not be empty')
    return array

def _tris(values, name: str='tris') -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 3 or array.shape[1:] != (3, 3):
        raise ValueError(f'{name} must be (n, 3, 3), got {array.shape}')
    if not np.all(np.isfinite(array)):
        raise ValueError(f'{name} containing NaN/Inf')
    if array.shape[0] == 0:
        raise ValueError(f'{name} must not be empty')
    return array

def _vector3(value, name: str) -> tuple[float, float, float]:
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.shape != (3,):
        raise ValueError(f'{name} must be three numbers, got {value!r}')
    if not np.all(np.isfinite(array)):
        raise ValueError(f'{name} containing NaN/Inf')
    return tuple((float(item) for item in array))

def _fmt(value: float) -> str:
    number = _finite_float(value, 'value')
    return str(int(number)) if number.is_integer() else repr(number)

def _foam_header(object_name: str) -> str:
    return f'FoamFile\n{{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      {object_name};\n}}\n'

def _signed_volume(tris: np.ndarray) -> float:
    return float(np.einsum('ij,ij->i', tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6.0)

def tri_manifold_report(tris, *, merge_decimals: int=9) -> dict:
    array = _tris(tris)
    if isinstance(merge_decimals, bool) or not isinstance(merge_decimals, (int, np.integer)) or int(merge_decimals) < 0:
        raise ValueError('merge_decimals must be an integer >= 0')
    quantized = np.round(array.reshape(-1, 3), int(merge_decimals))
    (unique_points, inverse) = np.unique(quantized, axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    lo = np.minimum(directed[:, 0], directed[:, 1])
    hi = np.maximum(directed[:, 0], directed[:, 1])
    undirected = np.stack([lo, hi], axis=1)
    (unique_edges, edge_inverse, counts) = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
    signs = np.where(directed[:, 0] < directed[:, 1], 1.0, -1.0)
    net = np.bincount(edge_inverse, weights=signs, minlength=len(unique_edges))
    winding = int(np.count_nonzero((counts == 2) & (np.abs(net) > 0.5)))
    bbox = array.reshape(-1, 3)
    return {'verts': int(len(unique_points)), 'edges': int(len(unique_edges)), 'faces': int(len(array)), 'boundary': int(np.count_nonzero(counts == 1)), 'nonmanifold': int(np.count_nonzero(counts > 2)), 'winding': winding, 'euler': int(len(unique_points) - len(unique_edges) + len(array)), 'signed_volume_m3': _signed_volume(array), 'volume_m3': abs(_signed_volume(array)), 'bbox_m': [float(x) for x in bbox.min(axis=0).tolist() + bbox.max(axis=0).tolist()]}

def point_inside_mesh(point, tris, *, ray_direction=(0.123, 0.271, 1.0), eps: float=1e-12) -> bool:
    p = np.asarray(point, dtype=float).reshape(-1)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError('point must be three finite numbers')
    array = _tris(tris)
    direction = np.asarray(ray_direction, dtype=float).reshape(-1)
    if direction.shape != (3,) or not np.all(np.isfinite(direction)):
        raise ValueError('ray_direction must be three finite numbers')
    norm = float(np.linalg.norm(direction))
    if norm <= 0.0:
        raise ValueError('ray_direction must not be the zero vector')
    direction = direction / norm
    scale = max(1.0, float(np.max(np.abs(array))))
    tolerance = _positive_float(eps, 'eps') * scale
    v0 = array[:, 0]
    edge1 = array[:, 1] - v0
    edge2 = array[:, 2] - v0
    pvec = np.cross(direction, edge2)
    det = np.einsum('ij,ij->i', edge1, pvec)
    valid = np.abs(det) > tolerance
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]
    tvec = p[None, :] - v0
    u = inv_det * np.einsum('ij,ij->i', tvec, pvec)
    qvec = np.cross(tvec, edge1)
    v = inv_det * np.einsum('ij,ij->i', direction[None, :] + 0.0 * qvec, qvec)
    distance = inv_det * np.einsum('ij,ij->i', edge2, qvec)
    hit = valid & (u >= -1e-12) & (u <= 1.0 + 1e-12) & (v >= -1e-12) & (u + v <= 1.0 + 1e-12) & (distance > tolerance)
    return bool(np.count_nonzero(hit) % 2)

def locate_inside_point(tris, *, axis_xy=(0.0, 0.0), n_angles: int=24, n_radii: int=7) -> tuple[float, float, float]:
    array = _tris(tris)
    center = np.asarray(axis_xy, dtype=float).reshape(-1)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError('axis_xy must be two finite numbers')
    angles = _nonneg_int(n_angles, 'n_angles')
    radii = _nonneg_int(n_radii, 'n_radii')
    if angles < 4 or radii < 2:
        raise ValueError('n_angles >=4 and n_radii >=2')
    points = array.reshape(-1, 3)
    bbox_lo = points.min(axis=0)
    bbox_hi = points.max(axis=0)
    z_mid = 0.5 * (bbox_lo[2] + bbox_hi[2])
    z_half = 0.5 * (bbox_hi[2] - bbox_lo[2])
    radial = np.hypot(points[:, 0] - center[0], points[:, 1] - center[1])
    radial_min = float(radial.min())
    radial_max = float(radial.max())
    centroids = array.mean(axis=1)
    candidates: list[np.ndarray] = []
    if radial_max > radial_min:
        for z_fraction in (-0.2, 0.0, 0.2):
            z = z_mid + z_fraction * z_half
            for radius_fraction in np.linspace(0.1, 0.85, radii):
                radius = radial_min + float(radius_fraction) * (radial_max - radial_min)
                for angle in np.linspace(0.0, 2.0 * math.pi, angles, endpoint=False):
                    candidates.append(np.array([center[0] + radius * math.cos(float(angle)), center[1] + radius * math.sin(float(angle)), z]))
    x_values = np.linspace(bbox_lo[0], bbox_hi[0], 5)
    y_values = np.linspace(bbox_lo[1], bbox_hi[1], 5)
    z_values = np.linspace(bbox_lo[2], bbox_hi[2], 3)
    for x in x_values:
        for y in y_values:
            for z in z_values:
                candidates.append(np.array([float(x), float(y), float(z)]))
    best = None
    best_score = -math.inf
    for candidate in candidates:
        if not point_inside_mesh(candidate, array):
            continue
        distances = np.linalg.norm(centroids - candidate[None, :], axis=1)
        score = float(distances.min()) if len(distances) else 0.0
        if score > best_score:
            (best, best_score) = (candidate, score)
    if best is None:
        raise ValueError('no point was found inside the closed volute fluid for locationInMesh points')
    return tuple((float(item) for item in best))

def background_box(points_m, *, margin_fraction: float=0.08, cells: Sequence[int] | None=None, cells_across_min_extent: int=10) -> dict:
    raw_points = np.asarray(points_m, dtype=float)
    if raw_points.ndim == 3 and raw_points.shape[1:] == (3, 3):
        raw_points = raw_points.reshape(-1, 3)
    points = _points3(raw_points, 'points_m')
    margin = _finite_float(margin_fraction, 'margin_fraction')
    if margin < 0.0:
        raise ValueError('margin_fraction must not be negative')
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    extent = hi - lo
    if np.any(extent <= 0.0):
        raise ValueError('bounding box has zero thickness on one axis')
    box_lo = lo - margin * extent
    box_hi = hi + margin * extent
    full_extent = box_hi - box_lo
    if cells is None:
        across = _nonneg_int(cells_across_min_extent, 'cells_across_min_extent')
        if across < 2:
            raise ValueError('cells_across_min_extent must >=2')
        target = float(np.min(full_extent)) / float(across)
        counts = np.ceil(full_extent / target).astype(int)
        counts = np.clip(counts, 4, 96)
    else:
        try:
            items = list(cells)
        except TypeError as exc:
            raise ValueError('cells must be three positive integers') from exc
        if len(items) != 3:
            raise ValueError('cells must be exactly three positive integers')
        counts = np.asarray([_nonneg_int(item, 'cells') for item in items], dtype=int)
        if np.any(counts <= 0):
            raise ValueError('cells every component must be >=1')
    return {'min_m': [float(item) for item in box_lo], 'max_m': [float(item) for item in box_hi], 'extent_m': [float(item) for item in full_extent], 'cells': [int(item) for item in counts], 'cell_size_m': [float(item) for item in full_extent / counts]}

def render_block_mesh_dict(bounds: dict, cells: Sequence[int] | None=None) -> str:
    if not isinstance(bounds, dict):
        raise TypeError('bounds must be background_box returned dict')
    lo = _vector3(bounds.get('min_m'), "bounds['min_m']")
    hi = _vector3(bounds.get('max_m'), "bounds['max_m']")
    if any((high <= low for (low, high) in zip(lo, hi))):
        raise ValueError('bounds of max must be greater, component by component, than min')
    count_values = bounds.get('cells') if cells is None else cells
    try:
        counts = list(count_values)
    except TypeError as exc:
        raise ValueError('cells must be three positive integers') from exc
    if len(counts) != 3:
        raise ValueError('cells must be exactly three positive integers')
    (nx, ny, nz) = (_nonneg_int(item, 'cells') for item in counts)
    if min(nx, ny, nz) <= 0:
        raise ValueError('cells every component must be >=1')
    vertices = [(lo[0], lo[1], lo[2]), (hi[0], lo[1], lo[2]), (hi[0], hi[1], lo[2]), (lo[0], hi[1], lo[2]), (lo[0], lo[1], hi[2]), (hi[0], lo[1], hi[2]), (hi[0], hi[1], hi[2]), (lo[0], hi[1], hi[2])]
    vertex_text = '\n'.join(('    (' + ' '.join((_fmt(item) for item in vertex)) + ')' for vertex in vertices))
    return '// volute snappyHexMesh background mesh\n' + _foam_header('blockMeshDict') + '\nscale 1;\n\nvertices\n(\n' + vertex_text + f'\n);\n\nblocks\n(\n    hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1)\n);\n\nedges\n(\n);\n\nboundary\n(\n    background\n    {{\n        type patch;\n        faces\n        (\n            (0 3 2 1)\n            (4 5 6 7)\n            (0 1 5 4)\n            (1 2 6 5)\n            (2 3 7 6)\n            (3 0 4 7)\n        );\n    }}\n);\n'

def _stl_names(stl_names: Sequence[str]) -> list[str]:
    if isinstance(stl_names, (str, bytes)):
        raise ValueError('stl_names must be a sequence of filenames, and cannot be a single string')
    try:
        names = list(stl_names)
    except TypeError as exc:
        raise ValueError('stl_names must be an iterable sequence of filenames') from exc
    if not names:
        raise ValueError('stl_names must not be empty')
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not _STL_NAME_RE.match(name):
            raise ValueError(f'STL illegal file name: {name!r} (must be a path-free <word>.stl)')
        if name in seen:
            raise ValueError(f'STL duplicate file name: {name!r}')
        seen.add(name)
    return names

def _patch_name(stl_name: str) -> str:
    return stl_name[:-len('.stl')]

def _is_wall(patch_name: str) -> bool:
    return 'wall' in patch_name.lower()

def render_surface_feature_extract_dict(stl_names: Sequence[str], included_angle: float=DEFAULT_INCLUDED_ANGLE) -> str:
    names = _stl_names(stl_names)
    angle = _finite_float(included_angle, 'included_angle')
    if not 0.0 < angle <= 180.0:
        raise ValueError('included_angle must be in (0, 180] deg')
    body = ''
    for name in names:
        body += f'{name}\n{{\n    extractionMethod    extractFromSurface;\n    includedAngle       {_fmt(angle)};\n    subsetFeatures\n    {{\n        nonManifoldEdges no;\n        openEdges        yes;\n    }}\n    writeObj            no;\n}}\n\n'
    return _foam_header('surfaceFeatureExtractDict') + '\n' + body

def render_snappy_hex_mesh_dict(stl_names: Sequence[str], location_in_mesh, levels: int | Sequence[int]=DEFAULT_LEVELS, n_layers: int=DEFAULT_N_LAYERS, *, max_local_cells: int=500000, max_global_cells: int=1000000) -> str:
    names = _stl_names(stl_names)
    location = _vector3(location_in_mesh, 'location_in_mesh')
    if isinstance(levels, (int, np.integer)) and (not isinstance(levels, bool)):
        level_min = level_max = _nonneg_int(levels, 'levels')
    else:
        try:
            level_values = list(levels)
        except TypeError as exc:
            raise ValueError('levels must be an integer or two integers') from exc
        if len(level_values) != 2:
            raise ValueError('levels must be an integer or (min, max)')
        level_min = _nonneg_int(level_values[0], 'levels[0]')
        level_max = _nonneg_int(level_values[1], 'levels[1]')
        if level_min > level_max:
            raise ValueError('levels must satisfy min <= max')
    layer_count = _nonneg_int(n_layers, 'n_layers')
    local_limit = _nonneg_int(max_local_cells, 'max_local_cells')
    global_limit = _nonneg_int(max_global_cells, 'max_global_cells')
    if local_limit <= 0 or global_limit <= 0:
        raise ValueError('maxLocalCells/maxGlobalCells must be positive')
    patches = [_patch_name(name) for name in names]
    geometry_text = ''
    feature_text = ''
    surface_text = ''
    layer_text = ''
    for (name, patch) in zip(names, patches):
        geometry_text += f'    {name}\n    {{\n        type triSurfaceMesh;\n        name {patch};\n    }}\n'
        feature_text += f'        {{\n            file "{patch}.eMesh";\n            level {level_min};\n        }}\n'
        surface_text += f"        {patch}\n        {{\n            level ({level_min} {level_max});\n            patchInfo\n            {{\n                type {('wall' if _is_wall(patch) else 'patch')};\n            }}\n        }}\n"
        if _is_wall(patch):
            layer_text += f'        {patch}\n        {{\n            nSurfaceLayers {layer_count};\n        }}\n'
    add_layers = 'true' if layer_count > 0 else 'false'
    location_text = '(' + ' '.join((_fmt(item) for item in location)) + ')'
    return '// volute: three face groups become vol_inlet / vol_wall / vol_outlet patches\n' + _foam_header('snappyHexMeshDict') + '\ncastellatedMesh true;\nsnap            true;\n' + f'addLayers       {add_layers};\n\n' + 'geometry\n{\n' + geometry_text + '}\n\n' + 'castellatedMeshControls\n{\n' + f'    maxLocalCells       {local_limit};\n' + f'    maxGlobalCells      {global_limit};\n' + '    minRefinementCells  10;\n' + '    maxLoadUnbalance    0.10;\n' + '    nCellsBetweenLevels 2;\n\n' + '    features\n    (\n' + feature_text + '    );\n\n' + '    refinementSurfaces\n    {\n' + surface_text + '    }\n\n' + '    resolveFeatureAngle 30;\n\n' + '    refinementRegions\n    {\n    }\n\n' + f'    locationInMesh {location_text};\n\n' + '    allowFreeStandingZoneFaces true;\n}\n\n' + 'snapControls\n{\n' + '    nSmoothPatch        3;\n' + '    tolerance           2.0;\n' + '    nSolveIter          30;\n' + '    nRelaxIter          5;\n' + '    nFeatureSnapIter    10;\n' + '    implicitFeatureSnap false;\n' + '    explicitFeatureSnap true;\n' + '    multiRegionFeatureSnap false;\n}\n\n' + 'addLayersControls\n{\n' + '    relativeSizes true;\n\n' + '    layers\n    {\n' + layer_text + '    }\n\n' + '    expansionRatio          1.2;\n' + '    finalLayerThickness     0.3;\n' + '    minThickness            0.1;\n' + '    nGrow                   0;\n' + '    featureAngle            60;\n' + '    slipFeatureAngle        30;\n' + '    nRelaxIter              5;\n' + '    nSmoothSurfaceNormals   1;\n' + '    nSmoothNormals          3;\n' + '    nSmoothThickness        10;\n' + '    maxFaceThicknessRatio   0.5;\n' + '    maxThicknessToMedialRatio 0.3;\n' + '    minMedialAxisAngle      90;\n' + '    nBufferCellsNoExtrude   0;\n' + '    nLayerIter              50;\n}\n\n' + '// snappy mesh-quality controls; not the impeller official <65 deg gate, and not a pass claim\n' + 'meshQualityControls\n{\n' + '    maxNonOrtho         65;\n' + '    maxBoundarySkewness 20;\n' + '    maxInternalSkewness 4;\n' + '    maxConcave          80;\n' + '    minVol              1e-13;\n' + '    minTetQuality       1e-15;\n' + '    minArea             -1;\n' + '    minTwist            0.02;\n' + '    minDeterminant      0.001;\n' + '    minFaceWeight       0.05;\n' + '    minVolRatio         0.01;\n' + '    minTriangleTwist    -1;\n' + '    nSmoothScale        4;\n' + '    errorReduction      0.75;\n}\n\n' + 'debug 0;\nmergeTolerance 1e-6;\n'

def render_control_dict() -> str:
    return _foam_header('controlDict') + '\napplication     simpleFoam;\nstartFrom       startTime;\nstartTime       0;\nstopAt          endTime;\nendTime         1;\ndeltaT          1;\nwriteControl    timeStep;\nwriteInterval   1;\npurgeWrite      0;\nwriteFormat     ascii;\nwritePrecision  12;\nwriteCompression off;\ntimeFormat      general;\ntimePrecision   6;\nrunTimeModifiable false;\n'

def render_fv_schemes_dict() -> str:
    return _foam_header('fvSchemes') + '\nddtSchemes { default steadyState; }\ngradSchemes { default Gauss linear; }\ndivSchemes { default none; }\nlaplacianSchemes { default Gauss linear corrected; }\ninterpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n'

def render_fv_solution_dict() -> str:
    return _foam_header('fvSolution') + '\nsolvers {}\n'

def read_binary_stl(path) -> np.ndarray:
    source = Path(path)
    data = source.read_bytes()
    if len(data) < 84:
        raise ValueError(f'STL file is too short: {source}')
    count = struct.unpack('<I', data[80:84])[0]
    expected = 84 + 50 * count
    if len(data) == expected:
        record = np.dtype([('normal', '<3f4'), ('vertices', '<9f4'), ('attribute', '<u2')])
        payload = np.frombuffer(data, dtype=record, count=count, offset=84)
        return payload['vertices'].reshape(-1, 3, 3).astype(float)
    if data.lstrip().lower().startswith(b'solid'):
        try:
            text = data.decode('ascii')
        except UnicodeDecodeError as exc:
            raise ValueError(f'ASCII STL contains non-ASCII ASCII characters: {source}') from exc
        values = re.findall('vertex\\s+([0-9.eE+-]+)\\s+([0-9.eE+-]+)\\s+([0-9.eE+-]+)', text)
        if not values:
            raise ValueError(f'ASCII STL has no vertex record: {source}')
        vertices = np.asarray(values, dtype=float)
        if vertices.shape[0] % 3:
            raise ValueError(f'ASCII STL vertex count is not 3 a multiple of: {source}')
        return vertices.reshape(-1, 3, 3)
    raise ValueError(f'unrecognised STL format: {source} (binary form expects {expected} bytes, got {len(data)} bytes)')

def parse_check_mesh(log_text: str) -> dict:
    if not isinstance(log_text, str):
        raise TypeError('log_text must be a string')

    def _first_int(pattern: str):
        matches = re.findall(pattern, log_text, flags=re.MULTILINE)
        return int(matches[-1]) if matches else None
    nonortho = re.findall('Mesh non-orthogonality Max:\\s*([0-9.eE+-]+)\\s+average:\\s*([0-9.eE+-]+)', log_text)
    skewness = re.findall('Max skewness\\s*=\\s*([0-9.eE+-]+)', log_text)
    volume = re.findall('Total volume\\s*=\\s*([0-9.eE+-]+)', log_text)
    failed = re.findall('Failed\\s+(\\d+)\\s+mesh checks', log_text)
    concave = re.findall('Concave cells .*?number of cells:\\s*(\\d+)', log_text)
    small_det = re.findall('small determinant.*?number of cells:\\s*(\\d+)', log_text, flags=re.IGNORECASE)
    patches: list[dict] = []
    marker = 'Checking patch topology for multiply connected surfaces...'
    if marker in log_text:
        section = log_text.split(marker, 1)[1]
        for line in section.splitlines():
            if not line.strip():
                if patches:
                    break
                continue
            matched = re.match('^\\s{4,}("?[^"\\s]+"?)\\s+(\\d+)\\s+(\\d+)\\s+', line)
            if matched is None:
                continue
            name = matched.group(1).strip('"')
            if name in ('Patch', '.*'):
                continue
            patches.append({'name': name, 'faces': int(matched.group(2)), 'points': int(matched.group(3))})
    if not patches:
        patch_names = re.findall('^\\s{4,}(vol_[A-Za-z0-9_]+)\\s+\\d+\\s+\\d+\\s+', log_text, flags=re.MULTILINE)
        patches = [{'name': name} for name in dict.fromkeys(patch_names)]
    return {'points': _first_int('^\\s*points:\\s+(\\d+)'), 'faces': _first_int('^\\s*faces:\\s+(\\d+)'), 'internal_faces': _first_int('^\\s*internal faces:\\s+(\\d+)'), 'cells': _first_int('^\\s*cells:\\s+(\\d+)'), 'boundary_patches': _first_int('boundary patches:\\s*(\\d+)'), 'regions': _first_int('Number of regions:\\s*(\\d+)'), 'nonortho_max_deg': float(nonortho[-1][0]) if nonortho else None, 'nonortho_avg_deg': float(nonortho[-1][1]) if nonortho else None, 'max_skewness': float(skewness[-1]) if skewness else None, 'total_volume_m3': float(volume[-1].rstrip('.')) if volume else None, 'concave_cells': int(concave[-1]) if concave else None, 'small_determinant_cells': int(small_det[-1]) if small_det else None, 'failed_checks': int(failed[-1]) if failed else 0 if re.search('^\\s*Mesh OK\\.', log_text, flags=re.MULTILINE) else None, 'mesh_ok': bool(re.search('^\\s*Mesh OK\\.', log_text, flags=re.MULTILINE)), 'patches': patches}

def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')

def _run_tool(case_dir: Path, inner: str, log_path: Path, timeout: float | None) -> dict:
    command = [OPENFOAM_WRAPPER, '-c', f'cd {shlex.quote(str(case_dir))} && {inner}']
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', encoding='utf-8') as stream:
        completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, text=True, timeout=timeout, check=False, env=_wrapper_env())
    return {'command': ' '.join((shlex.quote(item) for item in command)), 'inner': inner, 'returncode': int(completed.returncode), 'log': str(log_path)}
