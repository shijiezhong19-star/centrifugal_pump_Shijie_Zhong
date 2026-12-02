# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import json
import math
import re
import sys
from pathlib import Path
import numpy as np
try:
    from . import backflow as backflow_fo
    from . import conv_gate, forces_fo, solverinfo_fo
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from release import backflow as backflow_fo
    from release import conv_gate, forces_fo, solverinfo_fo
G = 9.80665
MANIFEST_FILENAME = 'manifest.json'
STRICT_MAX_NONORTHO_DEG = 65.0
LOG_CANDIDATES = ('log.pimpleFoam', 'log.simpleFoam', 'pimpleFoam.log', 'simpleFoam.log', 'log.openfoam', 'solver.log')

def _text(path):
    return Path(path).read_text(encoding='utf-8', errors='replace')

def _latest_time_dir(base):
    base = Path(base)
    if not base.is_dir():
        return None
    best = None
    for entry in base.iterdir():
        if not entry.is_dir():
            continue
        try:
            value = float(entry.name)
        except ValueError:
            continue
        if best is None or value > best[0]:
            best = (value, entry)
    return best[1] if best else None

def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def _latest_row(parsed):
    return parsed['rows'][-1] if parsed['rows'] else (None, [])

def parse_surface_field_value(path):
    info = {'path': str(path), 'region': None, 'faces': None, 'area': None, 'weight': None, 'columns': [], 'rows': []}
    for line in _text(path).splitlines():
        stripped = line.strip()
        if stripped.startswith('# Region type'):
            info['region'] = stripped.split(':', 1)[1].strip()
        elif stripped.startswith('# Faces'):
            info['faces'] = int(float(stripped.split(':', 1)[1]))
        elif stripped.startswith('# Area'):
            info['area'] = float(stripped.split(':', 1)[1])
        elif stripped.startswith('# Weight field'):
            info['weight'] = stripped.split(':', 1)[1].strip()
        elif stripped.startswith('# Time'):
            rest = stripped[len('# Time'):].strip()
            columns = [c for c in re.split('\\t+| {2,}', rest) if c]
            info['columns'] = columns or rest.split()
        elif stripped and (not stripped.startswith('#')):
            parts = stripped.split()
            if len(parts) >= 2:
                try:
                    info['rows'].append((float(parts[0]), [float(v) for v in parts[1:]]))
                except ValueError:
                    pass
    return info

def _parse_tabular_text(text, path):
    (columns, rows) = ([], [])
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith('# Time'):
            columns = stripped[len('# Time'):].strip().split()
        elif stripped and (not stripped.startswith('#')):
            parts = stripped.split()
            if len(parts) >= 2:
                try:
                    rows.append((float(parts[0]), parts[1:]))
                except ValueError:
                    pass
    return {'columns': columns, 'rows': rows, 'path': str(path)}

def _parse_tabular(path):
    return _parse_tabular_text(_text(path), path)

def parse_forces(path):
    parsed = forces_fo.parse_forces(_text(path))
    parsed['path'] = str(path)
    return parsed

def parse_yplus(path):
    parsed = _parse_tabular(path)
    rows = []
    for (t, vals) in parsed['rows']:
        if not vals:
            continue
        rows.append((t, vals[0], [float(v) for v in vals[1:]]))
    parsed['rows'] = rows
    return parsed

def parse_log(path):
    if not path or not Path(path).is_file():
        return {'available': False}
    txt = _text(path)
    out = {'available': True, 'path': str(path)}
    cont = re.findall('time step continuity errors : sum local = ([\\d.eE+-]+), global = ([\\d.eE+-]+), cumulative = ([\\d.eE+-]+)', txt)
    if cont:
        out['continuity'] = {'sum_local': float(cont[-1][0]), 'global': float(cont[-1][1]), 'cumulative': float(cont[-1][2])}
    out['pimple_not_converged'] = len(re.findall('PIMPLE: not converged', txt))
    courant = re.findall('Courant Number mean: ([\\d.]+) max: ([\\d.]+)', txt)
    if courant:
        out['courant'] = {'mean': float(courant[-1][0]), 'max': float(courant[-1][1])}
    execution = re.findall('ExecutionTime = ([\\d.]+) s', txt)
    if execution:
        out['execution_time_s'] = float(execution[-1])
    times = re.findall('(?m)^Time\\s*=\\s*([\\d.]+)', txt)
    if times:
        out['last_time'] = float(times[-1])
    residuals = {}
    for match in re.finditer('Solving for (\\w+), Initial residual = ([\\d.eE+-]+), Final residual = ([\\d.eE+-]+), No Iterations (\\d+)', txt):
        residuals[match.group(1)] = {'initial': float(match.group(2)), 'final': float(match.group(3)), 'no_iterations': int(match.group(4))}
    if residuals:
        out['residuals'] = residuals
    forces_records = forces_fo.parse_forces_log(txt)
    if forces_records:
        out['forces'] = forces_records
    return out

def parse_rotation(case, at_time=None):
    path = Path(case) / 'constant' / 'dynamicMeshDict'
    if not path.is_file():
        return None
    txt = _text(path)
    axis = None
    match = re.search('axis\\s+\\(([^)]+)\\)', txt)
    if match:
        axis = [float(x) for x in match.group(1).split()]
    table = []
    omega_match = re.search('omega\\s+table\\s*\\((.*?)\\)\\s*;', txt, re.S)
    if omega_match:
        for pair in re.findall('\\(([^)]+)\\)', omega_match.group(1)):
            vals = [float(x) for x in pair.split()]
            if len(vals) >= 2:
                table.append((vals[0], vals[1]))
        table.sort()
    omega = None
    if table and at_time is not None:
        if at_time <= table[0][0]:
            omega = table[0][1]
        elif at_time >= table[-1][0]:
            omega = table[-1][1]
        else:
            for ((t0, w0), (t1, w1)) in zip(table, table[1:]):
                if t0 <= at_time <= t1:
                    omega = w0 + (w1 - w0) * (at_time - t0) / (t1 - t0)
                    break
    return {'axis': axis, 'omega_table': table, 'omega_at_time': omega}

def parse_boundary(case):
    path = Path(case) / 'constant' / 'polyMesh' / 'boundary'
    if not path.is_file():
        return {}
    txt = _text(path)
    out = {}
    for match in re.finditer('("[^"]*"|\\w+)\\s*\\{(.*?)\\n\\s*\\}', txt, re.S):
        name = match.group(1).strip('"')
        block = match.group(2)
        n_faces = re.search('nFaces\\s+(\\d+)', block)
        start = re.search('startFace\\s+(\\d+)', block)
        ptype = re.search('type\\s+(\\w+)', block)
        if n_faces and start:
            out[name] = {'nFaces': int(n_faces.group(1)), 'startFace': int(start.group(1)), 'type': ptype.group(1) if ptype else None}
    return out

def parse_faces_and_points(case):
    base = Path(case) / 'constant' / 'polyMesh'
    (faces_path, points_path) = (base / 'faces', base / 'points')
    if not faces_path.is_file() or not points_path.is_file():
        return (None, None)
    faces = []
    for line in _text(faces_path).splitlines():
        match = re.match('\\s*(\\d+)\\(([^)]*)\\)', line)
        if match:
            faces.append([int(x) for x in match.group(2).split()])
    points = []
    for line in _text(points_path).splitlines():
        match = re.match('\\s*\\(([^)]*)\\)', line)
        if match:
            vals = [float(x) for x in match.group(1).split()]
            if len(vals) == 3:
                points.append(vals)
    return (faces, np.asarray(points, float))

def _face_area(face, points):
    if len(face) < 3:
        return 0.0
    v0 = points[face[0]]
    area = 0.0
    for index in range(1, len(face) - 1):
        area += 0.5 * float(np.linalg.norm(np.cross(points[face[index]] - v0, points[face[index + 1]] - v0)))
    return area

def patch_areas(case):
    boundary = parse_boundary(case)
    (faces, points) = parse_faces_and_points(case)
    if faces is None:
        return {}
    out = {}
    for (name, meta) in boundary.items():
        (start, count) = (meta['startFace'], meta['nFaces'])
        if start + count > len(faces):
            continue
        out[name] = np.asarray([_face_area(faces[i], points) for i in range(start, start + count)], float)
    return out

def parse_scalar_field(path):
    txt = _text(path)
    dims_match = re.search('dimensions\\s+\\[([^\\]]+)\\]', txt)
    dims = dims_match.group(1).strip() if dims_match else None
    patches = {}
    if 'boundaryField' in txt:
        boundary = txt.split('boundaryField', 1)[1]
        for match in re.finditer('("[^"]*"|\\w+)\\s*\\{(.*?)\\n\\s*\\}', boundary, re.S):
            name = match.group(1).strip('"')
            block = match.group(2)
            uniform = re.search('value\\s+uniform\\s+([-\\d.eE+]+)', block)
            if uniform:
                patches[name] = np.asarray([float(uniform.group(1))], float)
                continue
            nonuniform = re.search('value\\s+nonuniform\\s+List<scalar>\\s+(\\d+)\\s*\\((.*?)\\)\\s*;', block, re.S)
            if nonuniform:
                vals = [float(x) for x in nonuniform.group(2).split()]
                patches[name] = np.asarray(vals, float)
    return (dims, patches)

def patch_average_from_field(case, time, field):
    path = Path(case) / str(time) / field
    if not path.is_file():
        return (None, None)
    (dims, patches) = parse_scalar_field(path)
    areas = patch_areas(case)
    out = {}
    for (name, vals) in patches.items():
        if name not in areas:
            continue
        area = areas[name]
        if area.size != vals.size:
            continue
        out[name] = {'area': float(area.sum()), 'area_average': float((area * vals).sum() / max(area.sum(), 1e-30)), 'dimensions': dims}
    return (dims, out)

def read_manifest_info(case_dir):
    path = Path(case_dir) / MANIFEST_FILENAME
    info = {'available': False, 'path': str(path), 'data': None, 'error': None}
    if not path.is_file():
        info['error'] = 'manifest.json does not exist'
        return info
    try:
        data = json.loads(_text(path))
    except (OSError, json.JSONDecodeError) as exc:
        info['error'] = f'manifest.json parse failed: {exc}'
        return info
    if not isinstance(data, dict):
        info['error'] = 'manifest.json top level is not a JSON object'
        return info
    info['available'] = True
    info['data'] = data
    return info

def read_case(case_dir, log_path=None):
    case = Path(case_dir)
    of_root = case
    if not (case / 'constant').is_dir() and (not (case / 'postProcessing').is_dir()) and (case / 'openfoam').is_dir():
        of_root = case / 'openfoam'
    res = {'case': str(case), 'source': 'openfoam', 'function_objects': {}}
    res['manifest'] = read_manifest_info(case)
    post = of_root / 'postProcessing'
    times = []
    if post.is_dir():
        for directory in post.iterdir():
            time_dir = _latest_time_dir(directory)
            if time_dir is not None:
                times.append(float(time_dir.name))
    res['time'] = max(times) if times else None
    flow_rate = {}
    if post.is_dir():
        for directory in post.glob('flowRatePatch*'):
            time_dir = _latest_time_dir(directory)
            files = list(time_dir.glob('surfaceFieldValue*.dat')) if time_dir else []
            newest = max(files, key=lambda p: p.stat().st_mtime) if files else None
            if not newest:
                continue
            info = parse_surface_field_value(newest)
            region = info.get('region') or ''
            name = region.split()[-1] if region else directory.name
            (t, vals) = _latest_row(info)
            flow_rate[name] = {'time': t, 'column': info['columns'][0] if info['columns'] else None, 'value': vals[0] if vals else None, 'area': info['area'], 'faces': info['faces'], 'path': str(newest)}
    res['function_objects']['flowRatePatch'] = flow_rate
    surface = []
    if post.is_dir():
        for directory in post.iterdir():
            if not directory.is_dir():
                continue
            time_dir = _latest_time_dir(directory)
            if time_dir is None:
                continue
            files = list(time_dir.glob('surfaceFieldValue*.dat'))
            if not files:
                continue
            info = parse_surface_field_value(max(files, key=lambda p: p.stat().st_mtime))
            info['fo'] = directory.name
            surface.append(info)
    res['function_objects']['surfaceFieldValue'] = surface
    forces = {}
    forces_dir = post / 'forces'
    time_dir = _latest_time_dir(forces_dir)
    if time_dir is not None:
        for name in ('force', 'moment'):
            candidates = sorted(time_dir.glob(name + '*.dat'))
            if candidates:
                forces[name] = parse_forces(candidates[0])
    res['function_objects']['forces'] = forces
    yplus = []
    if post.is_dir():
        for directory in post.glob('yPlus*'):
            time_dir = _latest_time_dir(directory)
            if time_dir is None:
                continue
            for path in sorted(time_dir.glob('yPlus*.dat')):
                yplus.append(parse_yplus(path))
    res['function_objects']['yPlus'] = yplus
    solver_info = []
    if post.is_dir():
        for directory in post.glob('solverInfo*'):
            time_dir = _latest_time_dir(directory)
            if time_dir is None:
                continue
            for path in sorted(time_dir.glob('solverInfo*.dat')):
                text = _text(path)
                parsed = _parse_tabular_text(text, path)
                parsed['initial_residuals'] = solverinfo_fo.latest_initial_residuals(text)
                solver_info.append(parsed)
    res['function_objects']['solverInfo'] = solver_info
    if log_path is None:
        found = []
        for base in (case, of_root):
            found.extend((base / name for name in LOG_CANDIDATES if (base / name).is_file()))
        if found:
            log_path = str(max(found, key=lambda p: p.stat().st_mtime))
    res['log'] = parse_log(log_path)
    row_times = []
    for info in flow_rate.values():
        if info.get('time') is not None:
            row_times.append(info['time'])
    for info in surface:
        (t, _) = _latest_row(info)
        if t is not None:
            row_times.append(t)
    for parsed in forces.values():
        (t, _) = _latest_row(parsed)
        if t is not None:
            row_times.append(t)
    if not any((parsed.get('rows') for parsed in forces.values())):
        log_forces = res['log'].get('forces') or []
        if log_forces and log_forces[-1].get('time') is not None:
            row_times.append(log_forces[-1]['time'])
    for parsed in yplus + solver_info:
        if parsed['rows']:
            row_times.append(parsed['rows'][-1][0])
    if row_times:
        res['time'] = max(row_times)
    res['rotation'] = parse_rotation(of_root, at_time=res['time'])
    res['field_averages'] = {}
    field_time_dir = _latest_time_dir(of_root)
    if field_time_dir is not None:
        for field in ('total(p)', 'p'):
            (dims, averages) = patch_average_from_field(of_root, field_time_dir.name, field)
            if averages:
                res['field_averages'][field] = {'dimensions': dims, 'patches': averages}
    outlet_patch = next((str(name) for name in flow_rate if str(name).lower() == 'outlet'), None)
    if outlet_patch is None:
        outlet_patch = next((name for name in parse_boundary(of_root) if str(name).lower() == 'outlet'), None)
    backflow_fraction = backflow_fo.read_outlet_backflow_fraction(str(of_root), outlet_patch=outlet_patch) if outlet_patch is not None else None
    res['outlet_backflow'] = {'patch': outlet_patch, 'time': float(field_time_dir.name) if field_time_dir is not None else None, 'fraction': backflow_fraction}
    boundary = parse_boundary(of_root)
    res['boundary_patches'] = {name: meta.get('type') for (name, meta) in boundary.items()}
    res['single_passage'] = any((str(meta.get('type') or '').lower() in ('cyclic', 'cyclicacmi') for meta in boundary.values()))
    return res

def _find_key(mapping, name):
    if name in mapping:
        return mapping[name]
    lowered = str(name).lower()
    for (key, value) in mapping.items():
        if str(key).lower() == lowered:
            return value
    return None

def _sf_map(surface_list):
    out = {}
    for info in surface_list:
        region = (info.get('region') or '').split()[-1].lower()
        (_, vals) = _latest_row(info)
        for (column, value) in zip(info['columns'], vals):
            match = re.match('^(\\w+)\\((.*)\\)$', column)
            if not match:
                continue
            out[region, match.group(1), match.group(2)] = value
    return out

def r2_flux_from_surface(surface_list, u2):
    sf = _sf_map(surface_list)
    u2_value = _num(u2)
    u2_value = u2_value if u2_value is not None else 0.0
    infos = {str(info.get('fo', '')).lower(): info for info in surface_list}
    required_fos = ('readbackr2area', 'readbackr2fluxcomponents', 'readbackr2fluxmean', 'readbackr2absfluxmean')
    base = {'r2_q_net_m3s': None, 'r2_q_pos_m3s': None, 'r2_q_neg_m3s': None, 'r2_wet_area_m2': None, 'r2_backflow_area_fraction': None, 'r2_backflow_flux_fraction': None, 'vm2_r2_flux_ms': None, 'vm2_r2_abs_flux_ms': None, 'phi_r2_flux': None, 'r2_flux_numerator_m4s2': None, 'r2_abs_flux_numerator_m4s2': None, 'r2_of_weighted_vm2_ms': None, 'r2_of_abs_weighted_vm2_ms': None, 'r2_faces': None, 'r2_flux_closure_error': None, 'r2_weighted_mean_crosscheck_error': None, 'r2_abs_weighted_mean_crosscheck_error': None, 'r2_ok': False, 'phi_source': 'unavailable'}
    missing = [name for name in required_fos if name not in infos]
    if missing:
        base['r2_reasons'] = [f'R2 independent section FO missing: {missing}']
        return base

    def value(operation, field):
        return sf.get(('r2wet', operation, field))
    names = {'r2_q_net_m3s': ('areaNormalIntegrate', 'U'), 'r2_q_pos_m3s': ('areaNormalIntegrate', 'r2UradPos'), 'r2_q_neg_m3s': ('areaNormalIntegrate', 'r2UradNeg'), 'r2_flux_numerator_m4s2': ('areaNormalIntegrate', 'r2UradFlux'), 'r2_abs_flux_numerator_m4s2': ('areaNormalIntegrate', 'r2UradAbsFlux'), 'r2_backflow_area_fraction': ('areaAverage', 'r2Backflow'), 'r2_of_weighted_vm2_ms': ('weightedAreaAverage', 'Urad'), 'r2_of_abs_weighted_vm2_ms': ('absWeightedAreaAverage', 'Urad')}
    missing_fields = []
    for (key, (operation, field)) in names.items():
        base[key] = value(operation, field)
        if base[key] is None:
            missing_fields.append(f'{operation}({field})')
    info = infos['readbackr2area']
    base['r2_wet_area_m2'] = info.get('area')
    base['r2_faces'] = info.get('faces')
    if missing_fields:
        base['r2_reasons'] = [f'R2 raw integral is missing columns: {missing_fields}']
        return base
    q_net = float(base['r2_q_net_m3s'])
    q_pos = float(base['r2_q_pos_m3s'])
    q_neg = -float(base['r2_q_neg_m3s'])
    q_abs = q_pos - q_neg
    base['r2_q_neg_m3s'] = q_neg
    numerator = float(base['r2_flux_numerator_m4s2'])
    numerator_abs = float(base['r2_abs_flux_numerator_m4s2'])
    net_ok = abs(q_net) > 1e-12 * max(q_abs, 1e-30)
    vm = numerator / q_net if net_ok else None
    vm_abs = numerator_abs / q_abs if q_abs > 1e-30 else None
    closure = abs(q_pos + q_neg - q_net) / max(q_abs, 1e-30)
    vendor = float(base['r2_of_weighted_vm2_ms'])
    vendor_abs = float(base['r2_of_abs_weighted_vm2_ms'])
    crosscheck = abs(vm - vendor) / max(abs(vendor), 1e-30) if vm is not None else None
    abs_crosscheck = abs(vm_abs - vendor_abs) / max(abs(vendor_abs), 1e-30) if vm_abs is not None else None
    base.update({'vm2_r2_flux_ms': vm, 'vm2_r2_abs_flux_ms': vm_abs, 'phi_r2_flux': vm / u2_value if vm is not None and abs(u2_value) > 1e-30 else None, 'r2_backflow_flux_fraction': abs(q_neg) / q_abs if q_abs > 1e-30 else None, 'r2_flux_closure_error': closure, 'r2_weighted_mean_crosscheck_error': crosscheck, 'r2_abs_weighted_mean_crosscheck_error': abs_crosscheck})
    reasons = []
    if not base['r2_wet_area_m2'] or not base['r2_faces']:
        reasons.append('R2 section has no wetted faces')
    if not net_ok:
        reasons.append('R2 net flux is near zero')
    if vm is None or base['phi_r2_flux'] is None:
        reasons.append('R2 flux-weighted velocity or phi invalid')
    if closure > 1e-06:
        reasons.append(f'R2 positive/negative flux does not close with the net flux: {closure:.3e}')
    if crosscheck is None or crosscheck > 1e-08:
        reasons.append(f'R2 independent integral disagrees with the OF weighted average: {crosscheck}')
    base['r2_reasons'] = reasons
    base['r2_ok'] = not reasons
    base['phi_source'] = 'cfd-r2-flux' if not reasons else 'unavailable'
    return base

def _first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None

def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for (key, item) in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and (not math.isfinite(value)):
        return None
    return value

def _axial_torque_series(moment_vectors, axis):
    vectors = list(moment_vectors)
    if not vectors:
        return None
    values = []
    for vector in vectors:
        projected = forces_fo.project_on_axis(vector, axis)
        values.append(np.nan if projected is None else projected)
    return np.asarray(values, float)

def compute(res, task, geometry, residual_target=0.0001):
    task = task or {}
    geometry = geometry or {}
    diagnostics = []
    rho = float(task.get('rho', 1000.0))
    if 'rho' not in task:
        diagnostics.append('task was not supplied explicitly; rho, using the prototype default 1000.0 kg/m³ (current prototype value, not a measurement; a formal contract should state it explicitly).')
    case = res.get('case')
    t = res.get('time')
    fo = res.get('function_objects') or {}
    flow_rate = fo.get('flowRatePatch', {})
    sf = _sf_map(fo.get('surfaceFieldValue', []))
    if t is None:
        diagnostics.append('no function-object output: postProcessing missing or has no time directory/data rows, all measured keys are null.')
    inlet = _find_key(flow_rate, 'Inlet') or {}
    outlet = _find_key(flow_rate, 'Outlet') or {}
    phi_in = inlet.get('value')
    phi_out = outlet.get('value')
    mdot_in = rho * float(phi_in) if phi_in is not None else None
    mdot_out = rho * float(phi_out) if phi_out is not None else None
    area_in = inlet.get('area')
    area_out = outlet.get('area')
    pressure = {}
    for side in ('inlet', 'outlet'):
        for field in ('pTotalRel', 'total(p)', 'static(p)', 'p'):
            v_abs = sf.get((side, 'absWeightedAreaAverage', field))
            v_flux = sf.get((side, 'weightedAreaAverage', field))
            if v_abs is not None or v_flux is not None:
                pressure.setdefault(side, {})[field] = {'abs': v_abs, 'flux': v_flux, 'source': 'surfaceFieldValue'}
    field_averages = res.get('field_averages') or {}
    avg_total = (field_averages.get('total(p)') or {}).get('patches') or {}
    avg_static = (field_averages.get('p)') or {}).get('patches') or {}
    fallback_fields = {field: info.get('dimensions') for (field, info) in field_averages.items() if info.get('patches')}

    def pget(side, field, kind):
        node = pressure.get(side, {}).get(field)
        return node.get(kind) if node else None
    pt_in_abs = _first_not_none(pget('inlet', 'pTotalRel', 'abs'), pget('inlet', 'total(p)', 'abs'))
    pt_out_abs = _first_not_none(pget('outlet', 'pTotalRel', 'abs'), pget('outlet', 'total(p)', 'abs'))
    pt_in_flux = _first_not_none(pget('inlet', 'pTotalRel', 'flux'), pget('inlet', 'total(p)', 'flux'))
    pt_out_flux = _first_not_none(pget('outlet', 'pTotalRel', 'flux'), pget('outlet', 'total(p)', 'flux'))
    ps_in_abs = _first_not_none(pget('inlet', 'static(p)', 'abs'), pget('inlet', 'p', 'abs'))
    ps_out_abs = _first_not_none(pget('outlet', 'static(p)', 'abs'), pget('outlet', 'p', 'abs'))
    ps_in_flux = _first_not_none(pget('inlet', 'static(p)', 'flux'), pget('inlet', 'p', 'flux'))
    ps_out_flux = _first_not_none(pget('outlet', 'static(p)', 'flux'), pget('outlet', 'p', 'flux'))
    at_in = _find_key(avg_total, 'Inlet')
    at_out = _find_key(avg_total, 'Outlet')
    ap_in = _find_key(avg_static, 'Inlet')
    ap_out = _find_key(avg_static, 'Outlet')

    def _diff(out_value, in_value):
        if out_value is None or in_value is None:
            return None
        return out_value - in_value
    dp_total = _diff(pt_out_flux, pt_in_flux)
    dp_static = _diff(ps_out_flux, ps_in_flux)
    dp_total_stated = _diff(pt_out_abs, pt_in_abs)
    dp_total_area = None
    if at_in and at_out:
        dp_total_area = at_out['area_average'] - at_in['area_average']
    dp_static_area = None
    if ap_in and ap_out:
        dp_static_area = rho * (ap_out['area_average'] - ap_in['area_average'])
    z_main = int(geometry.get('z_main', task.get('z_main', 1)) or 1)
    r2 = geometry.get('r2_m')
    single = bool(geometry.get('single_passage', task.get('single_passage', res.get('single_passage', False))))
    vm2 = None
    if phi_out is not None and area_out:
        vm2 = abs(float(phi_out)) / float(area_out)
    vm2_station = vm2
    a2_design = None
    vm2_r2_design = None
    if geometry.get('A2_mm2') is not None and mdot_out is not None:
        a2_full = float(geometry['A2_mm2']) * 1e-06
        a2_design = a2_full / z_main if single else a2_full
        vm2_r2_design = abs(float(mdot_out)) / max(rho * a2_design, 1e-30)
    vt2_abs_state = sf.get(('outlet', 'absWeightedAreaAverage', 'Utheta'))
    vt2_rel_state = sf.get(('outlet', 'absWeightedAreaAverage', 'Wtheta'))
    vt2_abs_flux = sf.get(('outlet', 'weightedAreaAverage', 'Utheta'))
    vt2_rel_flux = sf.get(('outlet', 'weightedAreaAverage', 'Wtheta'))
    rvth_abs_in = sf.get(('inlet', 'weightedAreaAverage', 'rVtheta'))
    rvth_abs_out = sf.get(('outlet', 'weightedAreaAverage', 'rVtheta'))
    rvth_rel_in = sf.get(('inlet', 'weightedAreaAverage', 'rWtheta'))
    rvth_rel_out = sf.get(('outlet', 'weightedAreaAverage', 'rWtheta'))
    vz_in = _first_not_none(sf.get(('inlet', 'absWeightedAreaAverage', 'Uz')), sf.get(('inlet', 'weightedAreaAverage', 'Uz')))
    vz_out = _first_not_none(sf.get(('outlet', 'absWeightedAreaAverage', 'Uz')), sf.get(('outlet', 'weightedAreaAverage', 'Uz')))
    vr_in = _first_not_none(sf.get(('inlet', 'absWeightedAreaAverage', 'Urad')), sf.get(('inlet', 'weightedAreaAverage', 'Urad')))
    vr_out = _first_not_none(sf.get(('outlet', 'absWeightedAreaAverage', 'Urad')), sf.get(('outlet', 'weightedAreaAverage', 'Urad')))
    vt2_state = vt2_rel_state
    vt2_state_src = 'surfaceFieldValue Wtheta(|dm|)' if vt2_state is not None else 'missing Wtheta: readback has no relative-tangential-speed monitor (do not substitute Utheta)'
    vt2_flux = vt2_rel_flux
    rvth_in = rvth_rel_in
    rvth_out = rvth_rel_out
    dr_vth = _diff(rvth_out, rvth_in)
    dr_vth_abs = _diff(rvth_abs_out, rvth_abs_in)
    moment = None
    force = None
    forces_source = None
    forces_time = None
    forces_path = None
    forces = fo.get('forces', {})
    log_info = res.get('log') or {}
    if any((parsed.get('rows') for parsed in forces.values())):
        forces_source = 'postProcessing/forces .dat (total vector, copied as printed)'
        moment_latest = forces_fo.latest_total(forces.get('moment'))
        if moment_latest is not None:
            (forces_time, moment) = moment_latest
        force_latest = forces_fo.latest_total(forces.get('force'))
        if force_latest is not None:
            force = force_latest[1]
            if forces_time is None:
                forces_time = force_latest[0]
        forces_path = (forces.get('moment') or {}).get('path') or (forces.get('force') or {}).get('path')
    else:
        log_forces = log_info.get('forces') or []
        if log_forces:
            record = log_forces[-1]
            moment = record['moment'].get('total')
            force = record['force'].get('total')
            forces_time = record.get('time')
            forces_source = 'solver log forces block (total vector, copied as printed)'
            forces_path = log_info.get('path')
            if moment is not None or force is not None:
                diagnostics.append('forces has no .dat rows; force and moment are taken from the solver-log forces block (copied as printed). Units are N and N*m only when rho is rhoInf and rhoInf is set.')
    rotation = res.get('rotation') or {}
    axis = np.asarray(rotation.get('axis') or [0.0, 0.0, 1.0], float)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm > 0.0:
        axis = axis / axis_norm
    torque_wall = forces_fo.project_on_axis(moment, axis) if moment is not None else None
    if torque_wall is None:
        if moment is None:
            diagnostics.append('wall torque is missing: forces FO is not configured, or there is no moment row, or the log block total is incomplete. torque_wall_nm/moment_nm stay null; no other definition is substituted.')
        else:
            diagnostics.append('wall torque is missing: the moment vector exists but the rotation axis is invalid (zero length or non-finite), so the axis projection is null. No value is invented.')
    omega_design = float(task['omega']) if task.get('omega') is not None else None
    omega_sign = float(task.get('omega_sign', -1.0))
    omega_instant = rotation.get('omega_at_time')
    omega_instant = float(omega_instant) if omega_instant is not None else None
    omega_design_signed = omega_sign * omega_design if omega_design is not None else None
    omega = omega_instant if omega_instant is not None else omega_design_signed
    omega_rot = abs(omega) if omega is not None else None
    u2 = omega_rot * float(r2) if omega_rot is not None and r2 else None
    u2_design = abs(omega_design) * float(r2) if omega_design is not None and r2 else None
    u2_instant = abs(omega_instant) * float(r2) if omega_instant is not None and r2 else None
    r2_data = r2_flux_from_surface(fo.get('surfaceFieldValue', []), u2)
    vm2_r2 = r2_data['vm2_r2_flux_ms']
    if not r2_data['r2_ok']:
        diagnostics.extend(r2_data['r2_reasons'])
    resinfo = {}
    si_best = None
    for parsed in fo.get('solverInfo', []):
        if parsed['rows'] and (si_best is None or len(parsed['columns']) > len(si_best['columns'])):
            si_best = parsed
    if si_best is not None:
        (_, vals) = _latest_row(si_best)
        for (index, column) in enumerate(si_best['columns']):
            if index < len(vals):
                resinfo[column] = vals[index]
    final_res = {key: float(value) for (key, value) in resinfo.items() if key.endswith('_final') and _num(value) is not None}
    conv_flags = {key: str(value).lower() == 'true' for (key, value) in resinfo.items() if key.endswith('_converged')}
    res_known = bool(final_res)
    res_ok = res_known and all((v <= residual_target for v in final_res.values()))
    conv_ok = bool(conv_flags) and all(conv_flags.values())
    if not res_known:
        diagnostics.append('solverInfo is missing or has no data rows: residuals={}, residual gate unknown, not a pass. Log residual lines, if any, are copied only under log.residuals.')
    mass_imb = None
    mass_asym = None
    if mdot_in and mdot_out is not None:
        mass_asym = abs(mdot_out) / max(abs(mdot_in), 1e-30) - 1.0
    mdot_imposed = None
    if task.get('Q_m3s') is not None:
        q_scale = float(task.get('q_scale', 1.0))
        denom = z_main if single else 1
        mdot_imposed = rho * float(task['Q_m3s']) / denom * q_scale
        if mdot_out is not None:
            mass_imb = abs(mdot_out) / max(mdot_imposed, 1e-30) - 1.0
    if mass_imb is None:
        mass_imb = mass_asym
    mass_ok = mass_imb is not None and abs(mass_imb) <= 0.005
    r2_mass_imb = None
    r2_baseline = mdot_imposed if mdot_imposed is not None else abs(mdot_out) if mdot_out is not None else None
    if r2_data['r2_q_net_m3s'] is not None and r2_baseline:
        r2_mass_imb = rho * float(r2_data['r2_q_net_m3s']) / max(abs(r2_baseline), 1e-30) - 1.0
    r2_mass_ok = r2_mass_imb is not None and abs(r2_mass_imb) <= 0.005
    r2_section_ok = bool(r2_data['r2_ok'] and r2_mass_ok)
    log_available = bool(log_info.get('available'))
    pimple_count = log_info.get('pimple_not_converged')
    pimple_known = log_available and pimple_count is not None
    pimple_ok = bool(pimple_known and pimple_count == 0)
    continuity = log_info.get('continuity')
    continuity_known = bool(continuity)
    continuity_ok = continuity_known
    if not log_available:
        diagnostics.append('solver log is missing: log.available=false, pimple/continuity gate item known=false, does not count as a pass.')
    backflow = None
    backflow_known = False
    backflow_ok = True
    reasons = []
    if not mass_ok:
        reasons.append('mass-imbalance gate failed or is unknown (|imbalance|<=0.005, current prototype value)')
    if not res_ok:
        reasons.append('residual gate failed or is unknown (solverInfo *_final <= %g)' % residual_target)
    if not conv_ok:
        reasons.append('convergence-flag gate failed or is unknown (solverInfo *_converged)')
    if not pimple_ok:
        reasons.append('PIMPLE convergence gate failed or is unknown (a missing log does not count as a pass)')
    if not continuity_ok:
        reasons.append('continuity reading is unknown (log missing or without continuity row)')
    if not r2_data['r2_ok']:
        reasons.extend(r2_data['r2_reasons'])
    if not r2_mass_ok:
        reasons.append('R2 section vs inlet/outlet mass-imbalance gate failed or is unknown (<=0.005)')
    readiness = {'ok': bool(mass_ok and res_ok and conv_ok and pimple_ok and continuity_ok and backflow_ok and r2_section_ok), 'reasons': reasons, 'mass_balance': {'value': mass_imb, 'limit': 0.005, 'ok': mass_ok, 'baseline': 'imposed' if mdot_imposed is not None else 'inlet-read', 'asymmetry_read': mass_asym}, 'residuals': {'final': final_res, 'target': residual_target, 'known': res_known, 'ok': res_ok}, 'converged_flags': {'values': conv_flags, 'ok': conv_ok}, 'pimple': {'not_converged_count': pimple_count, 'known': bool(pimple_known), 'ok': pimple_ok}, 'continuity': {'values': continuity, 'known': continuity_known, 'ok': continuity_ok}, 'backflow': {'value': backflow, 'known': backflow_known, 'ok': backflow_ok}, 'r2_section': {'ok': r2_section_ok, 'integral_ok': r2_data['r2_ok'], 'mass_imbalance': r2_mass_imb, 'mass_limit': 0.005, 'mass_ok': r2_mass_ok, 'q_net_m3s': r2_data['r2_q_net_m3s'], 'q_pos_m3s': r2_data['r2_q_pos_m3s'], 'q_neg_m3s': r2_data['r2_q_neg_m3s'], 'wet_area_m2': r2_data['r2_wet_area_m2'], 'faces': r2_data['r2_faces'], 'backflow_area_fraction': r2_data['r2_backflow_area_fraction'], 'backflow_flux_fraction': r2_data['r2_backflow_flux_fraction'], 'reasons': r2_data['r2_reasons'], 'source': r2_data['phi_source']}}
    vt2 = vt2_state
    vt2_source = vt2_state_src if vt2 is not None else None
    if vt2 is None and torque_wall is not None and r2 and mdot_out:
        denom = abs(float(mdot_out)) * float(r2)
        if single:
            denom *= z_main
            vt2_source = 'forces wall torque /(z_main ṁ r2) (single-passage diagnostic)'
        else:
            vt2_source = 'forces wall torque /(ṁ r2) (diagnostic, not an independent momentum flux)'
        vt2 = torque_wall / denom
    work = omega * dr_vth if omega is not None and dr_vth is not None else None
    work_design = omega_design_signed * dr_vth if omega_design_signed is not None and dr_vth is not None else None
    vt2_r2 = abs(work) / u2 if work is not None and u2 else None
    H_source = None
    if dp_total is not None:
        H_m = dp_total / (rho * G)
        H_source = 'flux-weighted(surfaceFieldValue)'
    elif dp_total_area is not None:
        H_m = dp_total_area / (rho * G)
        H_source = 'area-average-fallback(field)'
    else:
        H_m = None
    H_static = None
    if dp_static is not None:
        H_static = dp_static / (rho * G)
    elif dp_static_area is not None:
        H_static = dp_static_area / (rho * G)
    eta_h = None
    if H_m is not None and torque_wall and omega and mdot_out:
        power_shaft = abs(omega) * abs(torque_wall)
        if power_shaft > 1e-12:
            eta_h = G * abs(H_m) * abs(mdot_out) / power_shaft
    torque_momentum = None
    torque_source = None
    if mdot_in and r2 and (vt2_state is not None):
        torque_momentum = abs(mdot_in) * float(r2) * abs(vt2_state)
        if single:
            torque_momentum *= z_main
        torque_source = 'momentum-flux: z_main·|ṁ_in|·R2·|V_θ2|; V_θ2 source: %s' % vt2_state_src
    if vt2_source and vt2_source.startswith('forces'):
        diagnostics.append('V_θ2 from forces back-calculated from the wall-integral torque, is not an independent momentum flux, diagnostic only, and must not be treated as an independent value.')
    if omega_instant is not None and omega_design is not None and (abs(omega_instant) < 0.05 * abs(omega_design)):
        diagnostics.append(f'omega_mrf (sample time)={omega_instant:+.3f} rad/s is far below design omega={omega_design:+.3f} rad/s: speed is still ramping. work_j_kg uses the same frame as the FO W (sample-time omega); work_design_j_kg is the design-omega value.')
    if vm2_r2 is not None and vm2_station and (abs(vm2_r2 - vm2_station) / max(abs(vm2_station), 1e-30) > 0.25):
        diagnostics.append('V_m2 was scaled back to r2 with the design exit area; the station value and the r2 value differ by more than 25%.')
    if fallback_fields and dp_total is None:
        diagnostics.append('Pressure is the area-weighted average of <time>/total(p) boundary values (field-file fallback), not the mass-weighted surfaceFieldValue. Smoke reference only.')
    if torque_wall is not None and torque_momentum is not None and (abs(torque_wall) > 1e-09):
        ratio = abs(torque_momentum) / abs(torque_wall)
        if ratio < 0.5 or ratio > 2.0:
            diagnostics.append(f'wall torque {torque_wall:+.4g} N*m and momentum-flux torque {torque_momentum:+.4g} N*m differ by {1.0 / max(ratio, 1e-12):.3g}x: the solution has not converged, or the forces patches/axis do not match the sampled faces.')
    if not readiness['ok']:
        diagnostics.append('readout gate did not pass: this cannot be treated as pump performance.')
    manifest_info = res.get('manifest') or {'available': False, 'path': None, 'data': None, 'error': 'read_case did not supply manifest info'}
    manifest_data = manifest_info.get('data') or {}
    if not manifest_info.get('available'):
        diagnostics.append('manifest missing or unparseable: %s (readout still proceeds, contract status unknown).' % (manifest_info.get('error') or 'reason not recorded'))
    mesh_check = manifest_data.get('mesh_check')
    if isinstance(mesh_check, dict):
        peak = mesh_check.get('max_non_orthogonality_deg')
        if isinstance(peak, (int, float)) and (not isinstance(peak, bool)) and math.isfinite(peak) and (peak >= STRICT_MAX_NONORTHO_DEG):
            diagnostics.append(f'max mesh non-orthogonality {peak:g} deg: the official <65 deg strict gate did not pass. post passes the value through and does not re-judge or change the threshold.')
            if mesh_check.get('strict_gate_passed') is True:
                diagnostics.append('manifest contradicts itself: max non-orthogonality is >=65 deg but strict_gate_passed is True. post does not rewrite it; it only reports the contradiction.')
    gate_residuals = None
    gate_residuals_path = None
    if si_best is not None and isinstance(si_best.get('initial_residuals'), dict):
        gate_residuals = si_best['initial_residuals']
        gate_residuals_path = si_best.get('path')
    torque_series = None
    torque_series_source = None
    if any((parsed.get('rows') for parsed in forces.values())):
        moment_rows = (forces.get('moment') or {}).get('rows') or []
        torque_series = _axial_torque_series((vals[:3] for (_time, vals) in moment_rows), axis)
        if torque_series is not None:
            torque_series_source = 'postProcessing/forces moment .dat (total axis projection)'
    else:
        log_forces = log_info.get('forces') or []
        torque_series = _axial_torque_series(((record.get('moment') or {}).get('total') for record in log_forces), axis)
        if torque_series is not None:
            torque_series_source = 'solver log forces block (total axis projection)'
    backflow_info = res.get('outlet_backflow') or {}
    convergence_gate = conv_gate.evaluate_convergence_gate(gate_residuals, mdot_in, mdot_out, backflow_info.get('fraction'), torque_series)
    convergence_gate['inputs'] = {'residuals_source': 'solverInfo final-step initial residual (release.solverinfo_fo)' if gate_residuals is not None else None, 'residuals_path': gate_residuals_path, 'mdot_in_kg_s': mdot_in, 'mdot_out_kg_s': mdot_out, 'backflow_patch': backflow_info.get('patch'), 'backflow_time': backflow_info.get('time'), 'torque_series_source': torque_series_source, 'torque_series_samples': int(torque_series.size) if torque_series is not None else 0}
    if not convergence_gate['ok']:
        detail = '; '.join((f"{name}={item['status']}" for (name, item) in convergence_gate['checks'].items()))
        diagnostics.append(f'composite convergence gate did not pass (P0 production RAS basis, plan §2.2): {detail}; unknown does not count as a pass, missing readings are not invented.')
    out = {'source': 'openfoam', 'case': case, 'time': t, 'rho': rho, 'mdot_in_kg_s': mdot_in, 'mdot_out_kg_s': mdot_out, 'mdot_imposed_kg_s': mdot_imposed, 'mass_imbalance': mass_imb, 'mass_asymmetry_read': mass_asym, 'area_in_m2': area_in, 'area_out_m2': area_out, 'dp_total_pa': dp_total, 'dp_static_pa': dp_static, 'dp_total_pa_stated': dp_total_stated, 'dp_total_pa_area_average': dp_total_area, 'dp_static_pa_area_average': dp_static_area, 'vm2_ms': vm2, 'vm2_station_ms': vm2_station, 'vm2_r2_ms': vm2_r2, 'vm2_r2_design_ms': vm2_r2_design, **r2_data, 'a2_design_m2': a2_design, 'vt2_ms': vt2, 'vt2_source': vt2_source, 'vt2_flux_ms': vt2_flux, 'dr_vth_m2_s': dr_vth, 'vt2_abs_ms': vt2_abs_state, 'vt2_abs_flux_ms': vt2_abs_flux, 'vt2_rel_ms': vt2_rel_state, 'vt2_rel_flux_ms': vt2_rel_flux, 'rvth_abs_in_m2_s': rvth_abs_in, 'rvth_abs_out_m2_s': rvth_abs_out, 'rvth_rel_in_m2_s': rvth_rel_in, 'rvth_rel_out_m2_s': rvth_rel_out, 'dr_vth_abs_m2_s': dr_vth_abs, 'vz_in_ms': vz_in, 'vz_out_ms': vz_out, 'vr_in_ms': vr_in, 'vr_out_ms': vr_out, 'work_j_kg': work, 'work_design_j_kg': work_design, 'torque_wall_nm': torque_wall, 'torque_momentum_nm': torque_momentum, 'torque_source': torque_source, 'force_n': force, 'moment_nm': moment, 'forces_source': forces_source, 'forces_time': forces_time, 'forces_path': forces_path, 'omega_mrf': omega, 'omega_mrf_instant': omega_instant, 'omega_mrf_design': omega_design_signed, 'omega_rot': omega_rot, 'rotation_axis': axis.tolist(), 'u2_ms': u2, 'u2_design_ms': u2_design, 'u2_instant_ms': u2_instant, 'H_m': H_m, 'H_source': H_source, 'H_static_m': H_static, 'eta_hydraulic': eta_h, 'readiness': readiness, 'convergence_gate': convergence_gate, 'usable': readiness['ok'], 'performance_valid': readiness['ok'], 'diagnostics': diagnostics, 'field_fallback': fallback_fields, 'residuals': resinfo, 'log': log_info, 'manifest': manifest_info}
    return _json_safe(out)
