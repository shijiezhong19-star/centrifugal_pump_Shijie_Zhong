# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import math
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
try:
    from . import case_io as case_io_api
    from . import flowrate_fo as flowrate_fo_api
    from . import forces_fo as forces_fo_api
    from . import openfoam as openfoam_api
    from . import openfoam_solve as openfoam_solve_api
    from . import post as post_api
    from . import pressure_fo as pressure_fo_api
    from . import ras_inlet as ras_inlet_api
    from . import solverinfo_fo as solverinfo_fo_api
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from release import case_io as case_io_api
    from release import flowrate_fo as flowrate_fo_api
    from release import forces_fo as forces_fo_api
    from release import openfoam as openfoam_api
    from release import openfoam_solve as openfoam_solve_api
    from release import post as post_api
    from release import pressure_fo as pressure_fo_api
    from release import ras_inlet as ras_inlet_api
    from release import solverinfo_fo as solverinfo_fo_api
SOLVERS = ('simpleFoam', 'pimpleFoam')
MRF_ZONE = 'impeller'
DEFAULT_END_TIME = 3000
_SMOKE_NOTE = 'Short runs are only a pipeline smoke test: laminar flow, first-order upwind, MRF covering the whole single passage including extensions. endTime is a run length, not a convergence criterion. Residuals and continuity errors are raw solver-log values, or null if unparsed. No torque is written. This is not a performance or convergence result.'
_FO_NOTE = 'Short runs are only a pipeline smoke test: laminar flow, first-order upwind, MRF covering the whole single passage including extensions. endTime is a run length, not a convergence criterion. Residuals and continuity errors are raw solver-log values, or null if unparsed. Force and flow monitors use the caller arguments. Raw force, moment, and flow are written by solver function objects under postProcessing. This layer does not parse or convert torque, does not invent missing output, and is not a performance or convergence result.'
_GATE_NOTE = 'The official <65 deg strict gate is mesh_check.strict_gate_passed. This orchestration does not change the mesh or the gate, and it does not report a failure as a pass.'
_RAS_NOTE = 'Production RAS kOmegaSST case (MRF, single passage): 0/k, 0/omega, and 0/nut are derived from the real duty (inlet area is the sum of polyMesh INLET faces; hydraulic diameter source is turbulence_inlet.d_hyd_source; formulas and engineering assumptions are recorded on turbulence_inlet, not a measured calibration). forces, inlet/outlet flowRate, and solverInfo monitors are attached. forces defaults to every wall patch, CofR defaults to the MRF origin (same convention as MRFProperties), rhoInf defaults to task.rho, and flowRate defaults to INLET/OUTLET. Explicit caller arguments win. Raw force, moment, flow, and residuals are written by solver function objects under postProcessing. This layer does not parse torque and does not invent readings; missing products stay missing. endTime is only a run-time cap, not a convergence criterion. Convergence is the release.conv_gate composite gate (residuals, mass balance, outlet backflow, torque window) judged on the real readings.' + _GATE_NOTE
_RAS_STABILIZED_NOTE = "Stabilized RAS preset (ras_numerics='stabilized'): laplacian/snGrad limited corrected 0.33 and nNonOrthogonalCorrectors>=1; div(phi,U) bounded Gauss linearUpwind grad(U); div(phi,k/omega) bounded Gauss upwind; under-relaxation p=0.2, U=0.5, k/omega=0.5 (report 83 found no production setting that beat the current A on both the residual and the torque window, so A is kept; first-order upwind E is diagnostic only, not the default; the composite convergence gate is still not passed); SIMPLE consistent no; inlet k/omega fixedValue matches the initial field. Values follow common OpenFOAM tutorial/user-guide practice and the measured comparison in report 83 of this repo (no geometry parameters from this repo, and no unverified literature)."
_RAS_SEARCH_NOTE = "Outer-loop search preset (ras_numerics='search'): div(phi,U) and div(phi,k/omega) both use bounded Gauss upwind (first order); under-relaxation p=0.3, U=0.5, k/omega=0.5; SIMPLE consistent no and nNonOrthogonalCorrectors 2. This is search accuracy, not production accuracy: first-order upwind diffusion biases torque and efficiency low (report 83 measured about +8.76% on the mean torque of the last 100 steps). It only lets each outer-loop pass start. Do not claim the composite convergence gate from it; a production rerun must use stabilized or legacy."

def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def parse_solver_log(log_text: str) -> dict:
    text = str(log_text)
    equations: dict[str, dict] = {}
    last_time = None
    for line in text.splitlines():
        solver_match = openfoam_solve_api._SOLVER_RE.match(line)
        if solver_match:
            iterations = solver_match.group('iterations')
            equations[solver_match.group('eq').strip()] = {'initial': openfoam_solve_api._to_float(solver_match.group('initial')), 'final': openfoam_solve_api._to_float(solver_match.group('final')), 'iterations': int(iterations) if iterations is not None else None}
            continue
        time_match = openfoam_solve_api._TIME_RE.match(line)
        if time_match:
            last_time = openfoam_solve_api._to_float(time_match.group(1))
    continuity = None
    for match in openfoam_solve_api._CONTINUITY_RE.finditer(text):
        continuity = {'sum_local': openfoam_solve_api._to_float(match.group('sum_local')), 'global': openfoam_solve_api._to_float(match.group('global')), 'cumulative': openfoam_solve_api._to_float(match.group('cumulative'))}
    execution_time_s = None
    for match in openfoam_solve_api._EXEC_TIME_RE.finditer(text):
        execution_time_s = openfoam_solve_api._to_float(match.group(1))
    fatal_lines = [line.strip() for line in text.splitlines() if openfoam_solve_api._FATAL_RE.search(line)]
    return {'equations': equations, 'last_time': last_time, 'continuity': continuity, 'execution_time_s': execution_time_s, 'finished': bool(openfoam_solve_api._END_RE.search(text)), 'fatal_lines': fatal_lines}

def _foam_header(cls: str, obj: str, location: str) -> str:
    return f'FoamFile\n{{\n    version     2.0;\n    format      ascii;\n    class       {cls};\n    location    "{location}";\n    object      {obj};\n}}\n\n'

def _patch_kind(name: str) -> str:
    if name in ('INLET', 'OUTLET'):
        return name.lower()
    if name in ('HUB_EXT', 'SHROUD_EXT'):
        return 'symmetry'
    if name.startswith('PERIODIC_'):
        return 'cyclic'
    return 'wall'

def _field_boundaries(patches, kinds, entries: dict) -> str:
    lines = ['boundaryField\n{']
    for name in patches:
        lines.append(f'    {name}\n    {{')
        for line in entries[kinds[name]]:
            lines.append(f'        {line}')
        lines.append('    }')
    lines.append('}')
    return '\n'.join(lines) + '\n'

def _patch_area_perimeter(faces, points, start_face: int, n_faces: int):
    edge_counts: dict[tuple[int, int], int] = {}
    area = 0.0
    for face_index in range(start_face, start_face + n_faces):
        face = faces[face_index]
        if any((vertex < 0 or vertex >= len(points) for vertex in face)):
            raise ValueError('patch face vertex index is out of range: polyMesh data are not trusted,, do not invent a default')
        area += post_api._face_area(face, points)
        n_verts = len(face)
        for edge_index in range(n_verts):
            vertex_a = int(face[edge_index])
            vertex_b = int(face[(edge_index + 1) % n_verts])
            edge = (min(vertex_a, vertex_b), max(vertex_a, vertex_b))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    perimeter = 0.0
    for ((vertex_a, vertex_b), count) in edge_counts.items():
        if count == 1:
            perimeter += float(np.linalg.norm(points[vertex_b] - points[vertex_a]))
    return (float(area), float(perimeter))

def _ras_inlet_turbulence(root: Path, task: dict, geometry: dict, q_passage: float) -> dict:
    boundary = post_api.parse_boundary(root)
    if 'INLET' not in boundary:
        raise ValueError('polyMesh/boundary missing INLET patch, cannot sum the true inlet area')
    (faces, points) = post_api.parse_faces_and_points(root)
    if faces is None or points is None:
        raise FileNotFoundError(f'missing polyMesh faces/points: {root}; cannot sum the true inlet area')
    if not faces or points.ndim != 2 or points.shape[1] != 3 or (len(points) == 0):
        raise ValueError('polyMesh faces/points cannot be parsed (supports only ascii basis), cannot sum the true inlet area; do not invent a default')
    start_face = int(boundary['INLET']['startFace'])
    n_faces = int(boundary['INLET']['nFaces'])
    if n_faces < 1 or start_face < 0 or start_face + n_faces > len(faces):
        raise ValueError(f'INLET patch face range is out of bounds: startFace={start_face}, nFaces={n_faces}, total face count={len(faces)}')
    (area, perimeter) = _patch_area_perimeter(faces, points, start_face, n_faces)
    if not math.isfinite(area) or area <= 0.0:
        raise ValueError(f'INLET patch summed area is invalid: {area!r}; do not invent a default')
    d1_mm = geometry.get('d1_mm')
    if d1_mm is not None:
        if isinstance(d1_mm, bool) or not isinstance(d1_mm, (int, float)) or (not math.isfinite(d1_mm)) or (d1_mm <= 0.0):
            raise ValueError(f'geometry.d1_mm must be a finite positive number (mm), got {d1_mm!r}; do not invent a default')
        d_hyd = float(d1_mm) * 0.001
        d_hyd_source = 'geometry.d1_mm (impeller inlet diameter, mm to m)'
    else:
        if not math.isfinite(perimeter) or perimeter <= 0.0:
            raise ValueError(f'INLET patch boundary perimeter is invalid: {perimeter!r}; cannot apply 4A/P to form the hydraulic diameter')
        d_hyd = ras_inlet_api.hydraulic_diameter(area, perimeter)
        d_hyd_source = '4A/P (INLET patch boundary perimeter, release.ras_inlet.hydraulic_diameter)'
    estimate = ras_inlet_api.estimate_inlet_turbulence(q_passage, area, float(task['nu']), d_hyd)
    setup = dict(estimate)
    setup.update({'q_passage_m3s': float(q_passage), 'nu_m2s': float(task['nu']), 'n_inlet_faces': n_faces, 'area_in_m2': area, 'area_source': 'polyMesh INLET patch area summed face by face (triangle fan, release.post convention)', 'perimeter_m': perimeter, 'd_hyd_m': float(d_hyd), 'd_hyd_source': d_hyd_source})
    return setup

def r2_section_from_geometry(geometry: dict) -> dict[str, float]:
    channel = geometry.get('channel') or {}
    hub = geometry.get('hub')
    shroud = geometry.get('shroud')
    if hub is None:
        hub = channel.get('hub')
    if shroud is None:
        shroud = channel.get('shroud')
    if hub is None or shroud is None or len(hub) == 0 or (len(shroud) == 0) or ('r2_m' not in geometry):
        raise ValueError('R2 readback needs geometry.r2_m and channel.hub/shroud')
    radius = float(geometry['r2_m'])
    z_hub = float(hub[-1][0]) * 0.001
    z_shroud = float(shroud[-1][0]) * 0.001
    for (name, point) in (('hub', hub[-1]), ('shroud', shroud[-1])):
        if abs(float(point[1]) * 0.001 - radius) > 1e-08 * max(radius, 1.0):
            raise ValueError(f'channel.{name} tip radius does not equal geometry.r2_m')
    (z_min, z_max) = sorted((z_hub, z_shroud))
    if not all((math.isfinite(v) for v in (radius, z_min, z_max))):
        raise ValueError('R2 section coordinates must be finite reals')
    if radius <= 0.0 or z_max <= z_min:
        raise ValueError('R2 section requires radius>0 and the exit axial width>0')
    return {'radius_m': radius, 'z_min_m': z_min, 'z_max_m': z_max}

def prepare_solver_case(of_dir, task: dict, geometry: dict, mesh_manifest: dict, *, solver: str='simpleFoam', end_time: int=DEFAULT_END_TIME, omega_sign: float=-1.0, delta_t: float | None=None, force_patches: list[str] | None=None, force_cofr: list[float] | None=None, rho_inf: float | None=None, flowrate_patches: dict[str, str] | None=None, bc_mode: str='standard', mode: str='ras', ras_numerics: str='stabilized', readback: bool=False, readback_patches: tuple[str, str] | None=None, readback_prefix: str='readback') -> dict:
    if solver not in SOLVERS:
        raise ValueError(f'solver supports only solvers present on this machine, {SOLVERS}, got {solver!r}')
    if mode not in ('laminar', 'ras'):
        raise ValueError(f"mode supports only 'laminar'/'ras', got {mode!r}")
    if bc_mode not in ('standard', 'pump'):
        raise ValueError(f"bc_mode supports only 'standard'/'pump', got {bc_mode!r}")
    if ras_numerics not in ('legacy', 'stabilized', 'search'):
        raise ValueError(f"ras_numerics supports only 'legacy'/'stabilized'/'search', got {ras_numerics!r}")
    end_time = int(end_time)
    if end_time < 1:
        raise ValueError('end_time must ≥1')
    if float(omega_sign) not in (-1.0, 1.0):
        raise ValueError('omega_sign allows only ±1 (sign convention is in run_passage_cfd)')
    for key in ('Q_m3s', 'rho', 'nu', 'omega', 'dp_pa'):
        value = task.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(value)):
            raise ValueError(f'task is missing a finite real {key}, cannot assemble the solver case; do not invent a default')
    z_main = int(geometry['z_main'])
    n_passage = int(mesh_manifest['n_passage'])
    summary = mesh_manifest['openfoam']
    patches = list(summary['patches'])
    kinds = {name: _patch_kind(name) for name in patches}
    if 'INLET' not in patches or 'OUTLET' not in patches:
        raise ValueError(f'polyMesh missing INLET/OUTLET patch: {patches}')
    non_rotating_patches = [name for name in patches if kinds[name] in ('inlet', 'outlet')]
    if mode == 'ras':
        if force_patches is None:
            force_patches = [name for name in patches if kinds[name] == 'wall']
            if not force_patches:
                raise ValueError('ras default forces need a wall patch in the real patch list patch: real patch patch list contains no wall, do not invent patches')
        if force_cofr is None:
            force_cofr = [0.0, 0.0, 0.0]
        if flowrate_patches is None:
            flowrate_patches = {'flowRatePatchInlet': 'INLET', 'flowRatePatchOutlet': 'OUTLET'}
    forces_setup = None
    flowrate_setup = None
    functions_text = ''
    if force_patches is not None:
        force_patch_names = list(force_patches)
        if force_cofr is None:
            raise ValueError('setup force_patches an explicit value is required force_cofr (moment reference centre, m); do not invent default geometry')
        rho_value = float(task['rho']) if rho_inf is None else float(rho_inf)
        forces_text = forces_fo_api.make_forces_function(force_patch_names, rho_value, force_cofr)
        forces_setup = {'patches': force_patch_names, 'rho_inf': rho_value, 'cofr': [float(value) for value in force_cofr]}
    if flowrate_patches is not None:
        if not flowrate_patches:
            raise ValueError('flowrate_patches must not be empty: the monitored objects must be given explicitly by the caller')
        flowrate_setup = dict(flowrate_patches)
        if forces_setup is not None and 'forces' in flowrate_setup:
            raise ValueError('flowrate_patches entry name must not match forces functionObject the same name as')
    solverinfo_setup = None
    if mode == 'ras':
        if flowrate_setup is not None and 'solverInfo' in flowrate_setup:
            raise ValueError('flowrate_patches entry name must not match solverInfo functionObject the same name as')
        solverinfo_text = solverinfo_fo_api.render_solver_info_block('solverInfo')
        solverinfo_setup = {'fields': ['U', 'p', 'k', 'omega'], 'write_control': 'timeStep', 'write_interval': 1}
    readback_blocks = []
    readback_setup = None
    if readback:
        if readback_patches is not None:
            if len(readback_patches) != 2:
                raise ValueError('readback_patches must be (inlet patch, outlet patch) two elements')
            (inlet_patch, outlet_patch) = (str(readback_patches[0]), str(readback_patches[1]))
        elif flowrate_setup is not None:
            by_side = {}
            for (entry_name, patch_name) in flowrate_setup.items():
                lowered = entry_name.lower()
                if 'inlet' in lowered:
                    by_side.setdefault('inlet', []).append(patch_name)
                if 'outlet' in lowered:
                    by_side.setdefault('outlet', []).append(patch_name)
            if len(by_side.get('inlet', [])) != 1 or len(by_side.get('outlet', [])) != 1:
                raise ValueError('readback=True and readback_patches was omitted, readback_patches when, flowrate_patches must each have an entry name containing Inlet/Outlet to identify the inlet and outlet patches uniquely; do not invent patch names')
            inlet_patch = by_side['inlet'][0]
            outlet_patch = by_side['outlet'][0]
        else:
            raise ValueError('readback=True must be given readback_patches=(inlet, outlet), or configure flowrate_patches; do not invent patch names')
        if inlet_patch == outlet_patch:
            raise ValueError('readback inlet and outlet patch names must differ')
        readback_rho = float(task['rho']) if rho_inf is None else float(rho_inf)
        readback_omega = float(omega_sign) * float(task['omega'])
        r2_section = r2_section_from_geometry(geometry)
        readback_desc = pressure_fo_api.describe_readback(inlet_patch=inlet_patch, outlet_patch=outlet_patch, rho_inf=readback_rho, omega=readback_omega, prefix=readback_prefix, r2=r2_section)
        readback_setup = dict(readback_desc)
        readback_blocks = pressure_fo_api.render_readback_blocks(inlet_patch=inlet_patch, outlet_patch=outlet_patch, rho_inf=readback_rho, omega=readback_omega, prefix=readback_prefix)
        readback_blocks.extend(pressure_fo_api.render_r2_blocks(r2=r2_section, prefix=readback_prefix))
    if forces_setup is not None or flowrate_setup is not None or solverinfo_setup is not None or readback_blocks:
        blocks = []
        if forces_setup is not None:
            blocks.append(forces_text)
        if flowrate_setup is not None:
            for (entry_name, patch_name) in flowrate_setup.items():
                blocks.append(flowrate_fo_api.render_flow_rate_block(entry_name, patch_name))
        if solverinfo_setup is not None:
            blocks.append(solverinfo_text)
        if readback_blocks:
            existing_names = set()
            if forces_setup is not None:
                existing_names.add('forces')
            if flowrate_setup is not None:
                existing_names.update(flowrate_setup)
            if solverinfo_setup is not None:
                existing_names.add('solverInfo')
            readback_names = {block.splitlines()[0] for block in readback_blocks}
            clash = sorted(existing_names & readback_names)
            if clash:
                raise ValueError(f'readback monitor name collides with an existing functionObject a name clash: {clash}')
            blocks.extend(readback_blocks)
        functions_text = 'functions\n{\n' + '\n'.join((''.join((f'    {line}\n' for line in block.splitlines())) for block in blocks)) + '}\n'
    q_passage = float(task['Q_m3s']) * n_passage / z_main
    p_outlet = float(task['dp_pa']) / float(task['rho'])
    if bc_mode == 'pump':
        _p_in = task.get('p_in_pa')
        if isinstance(_p_in, bool) or not isinstance(_p_in, (int, float)) or (not math.isfinite(_p_in)) or (_p_in <= 0.0):
            raise ValueError(f"bc_mode='pump' needs a finite positive number task.p_in_pa (Pa), got {_p_in!r}; do not invent a default")
        p_inlet_kin = float(_p_in) / float(task['rho'])
    else:
        p_inlet_kin = 0.0
    omega_mrf = float(omega_sign) * float(task['omega'])
    if solver == 'simpleFoam':
        delta_t_value = 1.0
        end_time_value = float(end_time)
    else:
        delta_t_value = float(delta_t) if delta_t is not None else math.pi / 180.0 / float(task['omega'])
        if delta_t_value <= 0.0 or not math.isfinite(delta_t_value):
            raise ValueError('delta_t must be a positive finite real')
        end_time_value = end_time * delta_t_value
    root = Path(of_dir).expanduser().resolve()
    if not (root / 'constant' / 'polyMesh' / 'boundary').is_file():
        raise FileNotFoundError(f'missing constant/polyMesh: {root}')
    turbulence_setup = None
    if mode == 'ras':
        turbulence_setup = _ras_inlet_turbulence(root, task, geometry, q_passage)
    files = []

    def _write(rel, cls, obj, body):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        location = str(Path(rel).parent)
        path.write_text(_foam_header(cls, obj, location) + body, encoding='ascii')
        files.append(rel)
    if bc_mode == 'pump':
        u_entries = {'inlet': ['type            pressureInletOutletVelocity;', 'value           uniform (0 0 0);'], 'outlet': ['type            flowRateOutletVelocity;', f'volumetricFlowRate {q_passage:.16e};', 'value           uniform (0 0 0);'], 'cyclic': ['type            cyclic;'], 'symmetry': ['type            symmetry;'], 'wall': ['type            noSlip;']}
        p_entries = {'inlet': ['type            totalPressure;', 'phi             phi;', f'p0              uniform {p_inlet_kin:.16e};', f'value           uniform {p_inlet_kin:.16e};'], 'outlet': ['type            zeroGradient;'], 'cyclic': ['type            cyclic;'], 'symmetry': ['type            symmetry;'], 'wall': ['type            zeroGradient;']}
    else:
        u_entries = {'inlet': ['type            flowRateInletVelocity;', f'volumetricFlowRate {q_passage:.16e};', 'value           uniform (0 0 0);'], 'outlet': ['type            pressureInletOutletVelocity;', 'value           uniform (0 0 0);'], 'cyclic': ['type            cyclic;'], 'symmetry': ['type            symmetry;'], 'wall': ['type            noSlip;']}
        p_entries = {'inlet': ['type            zeroGradient;'], 'outlet': ['type            fixedValue;', f'value           uniform {p_outlet:.16e};'], 'cyclic': ['type            cyclic;'], 'symmetry': ['type            symmetry;'], 'wall': ['type            zeroGradient;']}
    _write('0/U', 'volVectorField', 'U', 'dimensions      [0 1 -1 0 0 0 0];\n\ninternalField   uniform (0 0 0);\n\n' + _field_boundaries(patches, kinds, u_entries))
    _write('0/p', 'volScalarField', 'p', 'dimensions      [0 2 -2 0 0 0 0];\n\ninternalField   uniform 0;\n\n' + _field_boundaries(patches, kinds, p_entries))
    if mode == 'ras':
        k_in = turbulence_setup['k_m2s2']
        omega_in = turbulence_setup['omega_1s']
        nut_in = turbulence_setup['nut_m2s']
        if ras_numerics == 'stabilized':
            k_inlet = ['type            fixedValue;', f'value           uniform {k_in:.16e};']
            omega_inlet = ['type            fixedValue;', f'value           uniform {omega_in:.16e};']
        else:
            k_inlet = ['type            turbulentIntensityKineticEnergyInlet;', f"intensity       {turbulence_setup['intensity']:.16e};", f'value           uniform {k_in:.16e};']
            omega_inlet = ['type            turbulentMixingLengthFrequencyInlet;', f"mixingLength    {turbulence_setup['length_scale_m']:.16e};", f'value           uniform {omega_in:.16e};']
        k_entries = {'inlet': k_inlet, 'outlet': ['type            inletOutlet;', f'inletValue      uniform {k_in:.16e};', f'value           uniform {k_in:.16e};'], 'cyclic': ['type            cyclic;'], 'symmetry': ['type            symmetry;'], 'wall': ['type            kqRWallFunction;', 'value           uniform 0;']}
        omega_entries = {'inlet': omega_inlet, 'outlet': ['type            inletOutlet;', f'inletValue      uniform {omega_in:.16e};', f'value           uniform {omega_in:.16e};'], 'cyclic': ['type            cyclic;'], 'symmetry': ['type            symmetry;'], 'wall': ['type            omegaWallFunction;', f'value           uniform {omega_in:.16e};']}
        nut_entries = {'inlet': ['type            calculated;', f'value           uniform {nut_in:.16e};'], 'outlet': ['type            calculated;', f'value           uniform {nut_in:.16e};'], 'cyclic': ['type            cyclic;'], 'symmetry': ['type            symmetry;'], 'wall': ['type            nutkWallFunction;', 'value           uniform 0;']}
        _write('0/k', 'volScalarField', 'k', f'dimensions      [0 2 -2 0 0 0 0];\n\ninternalField   uniform {k_in:.16e};\n\n' + _field_boundaries(patches, kinds, k_entries))
        _write('0/omega', 'volScalarField', 'omega', f'dimensions      [0 0 -1 0 0 0 0];\n\ninternalField   uniform {omega_in:.16e};\n\n' + _field_boundaries(patches, kinds, omega_entries))
        _write('0/nut', 'volScalarField', 'nut', f'dimensions      [0 2 -1 0 0 0 0];\n\ninternalField   uniform {nut_in:.16e};\n\n' + _field_boundaries(patches, kinds, nut_entries))
    _write('constant/transportProperties', 'dictionary', 'transportProperties', f"transportModel  Newtonian;\n\nnu              {float(task['nu']):.16e};\n")
    if mode == 'ras':
        turbulence_body = 'simulationType  RAS;\n\nRAS\n{\n    model           kOmegaSST;\n    turbulence      on;\n    printCoeffs     on;\n}\n'
    else:
        turbulence_body = 'simulationType  laminar;\n'
    _write('constant/turbulenceProperties', 'dictionary', 'turbulenceProperties', turbulence_body)
    _write('constant/MRFProperties', 'dictionary', 'MRFProperties', f"MRF1\n{{\n    cellZone    {MRF_ZONE};\n    active      yes;\n\n    nonRotatingPatches ({' '.join(non_rotating_patches)});\n\n    origin      (0 0 0);\n    axis        (0 0 1);\n    omega       {omega_mrf:.16e};\n}}\n")
    n_cells = int(summary['n_cells'])
    labels = []
    for start in range(0, n_cells, 100):
        labels.append(' '.join((str(idx) for idx in range(start, min(start + 100, n_cells)))))
    _write('constant/polyMesh/cellZones', 'regIOobject', 'cellZones', f'1\n(\n    {MRF_ZONE}\n    {{\n        type cellZone;\n        cellLabels {n_cells}\n(\n' + '\n'.join(labels) + '\n)\n;\n    }\n)\n')
    control_body = f'application     {solver};\n\nstartFrom       startTime;\n\nstartTime       0;\n\nstopAt          endTime;\n\nendTime         {end_time_value:.16e};\n\ndeltaT          {delta_t_value:.16e};\n\nwriteControl    timeStep;\n\nwriteInterval   {end_time};\n\npurgeWrite      0;\n\nwriteFormat     ascii;\n\nwritePrecision  16;\n\nwriteCompression off;\n\ntimeFormat      general;\n\ntimePrecision   6;\n\nrunTimeModifiable false;\n'
    if functions_text:
        control_body += '\n' + functions_text
    _write('system/controlDict', 'dictionary', 'controlDict', control_body)
    if solver == 'simpleFoam':
        ddt = 'steadyState'
        div_u = 'bounded Gauss upwind'
    else:
        ddt = 'Euler'
        div_u = 'Gauss upwind'
    if mode == 'ras':
        if ras_numerics == 'stabilized':
            div_u = 'bounded Gauss linearUpwind grad(U)'
            div_turb = 'bounded Gauss upwind'
            grad_extra = '    grad(U)         Gauss linear;\n'
        elif ras_numerics == 'search':
            div_u = 'bounded Gauss upwind'
            div_turb = 'bounded Gauss upwind'
            grad_extra = '    grad(U)         Gauss linear;\n'
        elif solver == 'simpleFoam':
            div_u = 'bounded Gauss limitedLinearV 1'
            div_turb = 'bounded Gauss limitedLinear 1'
            grad_extra = '    grad(U)         cellLimited Gauss linear 1;\n'
        else:
            div_u = 'Gauss limitedLinearV 1'
            div_turb = 'Gauss limitedLinear 1'
            grad_extra = '    grad(U)         cellLimited Gauss linear 1;\n'
        turb_div = f'    div(phi,k)      {div_turb};\n    div(phi,omega)  {div_turb};\n\n'
        wall_dist = '\nwallDist\n{\n    method          meshWave;\n}\n'
    else:
        grad_extra = ''
        turb_div = ''
        wall_dist = ''
    _write('system/fvSchemes', 'dictionary', 'fvSchemes', f'ddtSchemes\n{{\n    default         {ddt};\n}}\n\ngradSchemes\n{{\n    default         Gauss linear;\n' + grad_extra + f'}}\n\ndivSchemes\n{{\n    default         none;\n\n    div(phi,U)      {div_u};\n\n' + turb_div + '    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n}\n\nlaplacianSchemes\n{\n    default         Gauss linear limited corrected 0.33;\n}\n\ninterpolationSchemes\n{\n    default         linear;\n}\n\nsnGradSchemes\n{\n    default         limited corrected 0.33;\n}\n' + wall_dist)
    if mode == 'ras' and solver == 'simpleFoam':
        if ras_numerics == 'stabilized':
            solvers = '// T149 sweep baseline (inactive, for traceability): fields { p 0.3; } equations { U 0.7; }\nsolvers\n{\n    p\n    {\n        solver          GAMG;\n        smoother        GaussSeidel;\n        tolerance       1e-06;\n        relTol          0.1;\n    }\n\n    "(U|k|omega)"\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n        tolerance       1e-05;\n        relTol          0.1;\n    }\n}\n\nSIMPLE\n{\n    nNonOrthogonalCorrectors 2;\n    consistent      no;\n\n    residualControl\n    {\n        p               1e-4;\n        U               1e-4;\n        "(k|omega)"     1e-4;\n    }\n}\n\nrelaxationFactors\n{\n    fields\n    {\n        p               0.2;\n    }\n    equations\n    {\n        U               0.5;\n        "(k|omega)"     0.5;\n    }\n}\n'
        elif ras_numerics == 'search':
            solvers = 'solvers\n{\n    p\n    {\n        solver          GAMG;\n        smoother        GaussSeidel;\n        tolerance       1e-06;\n        relTol          0.1;\n    }\n\n    "(U|k|omega)"\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n        tolerance       1e-05;\n        relTol          0.1;\n    }\n}\n\nSIMPLE\n{\n    nNonOrthogonalCorrectors 2;\n    consistent      no;\n\n    residualControl\n    {\n        p               1e-4;\n        U               1e-4;\n        "(k|omega)"     1e-4;\n    }\n}\n\nrelaxationFactors\n{\n    fields\n    {\n        p               0.3;\n    }\n    equations\n    {\n        U               0.5;\n        "(k|omega)"     0.5;\n    }\n}\n'
        else:
            solvers = 'solvers\n{\n    p\n    {\n        solver          GAMG;\n        smoother        GaussSeidel;\n        tolerance       1e-06;\n        relTol          0.1;\n    }\n\n    "(U|k|omega)"\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n        tolerance       1e-05;\n        relTol          0.1;\n    }\n}\n\nSIMPLE\n{\n    nNonOrthogonalCorrectors 2;\n    consistent      yes;\n\n    residualControl\n    {\n        p               1e-4;\n        U               1e-4;\n        "(k|omega)"     1e-4;\n    }\n}\n\nrelaxationFactors\n{\n    fields\n    {\n        p               1;\n    }\n    equations\n    {\n        U               0.9;\n        "(k|omega)"     0.7;\n    }\n}\n'
    elif mode == 'ras':
        if ras_numerics == 'stabilized':
            solvers = 'solvers\n{\n    p\n    {\n        solver          GAMG;\n        tolerance       1e-08;\n        relTol          0.01;\n        smoother        GaussSeidel;\n    }\n\n    pFinal\n    {\n        $p;\n        relTol          0;\n    }\n\n    "(U|k|omega)"\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n        nSweeps         2;\n        tolerance       1e-07;\n        relTol          0.01;\n    }\n\n    "(U|k|omega)Final"\n    {\n        $U;\n        relTol          0;\n    }\n}\n\nPIMPLE\n{\n    nOuterCorrectors 2;\n    nCorrectors     1;\n    nNonOrthogonalCorrectors 1;\n}\n\nrelaxationFactors\n{\n    fields\n    {\n        p               0.3;\n    }\n    equations\n    {\n        U               0.7;\n        "(k|omega)"     0.5;\n    }\n}\n'
        else:
            solvers = 'solvers\n{\n    p\n    {\n        solver          GAMG;\n        tolerance       1e-08;\n        relTol          0.01;\n        smoother        GaussSeidel;\n    }\n\n    pFinal\n    {\n        $p;\n        relTol          0;\n    }\n\n    "(U|k|omega)"\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n        nSweeps         2;\n        tolerance       1e-07;\n        relTol          0.01;\n    }\n\n    "(U|k|omega)Final"\n    {\n        $U;\n        relTol          0;\n    }\n}\n\nPIMPLE\n{\n    nOuterCorrectors 2;\n    nCorrectors     1;\n    nNonOrthogonalCorrectors 1;\n}\n'
    elif solver == 'simpleFoam':
        solvers = 'solvers\n{\n    p\n    {\n        solver          GAMG;\n        tolerance       1e-08;\n        relTol          0.05;\n        smoother        GaussSeidel;\n    }\n\n    U\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n        nSweeps         2;\n        tolerance       1e-07;\n        relTol          0.1;\n    }\n}\n\nSIMPLE\n{\n    nNonOrthogonalCorrectors 1;\n}\n\nrelaxationFactors\n{\n    fields\n    {\n        p               0.3;\n    }\n    equations\n    {\n        U               0.5;\n    }\n}\n'
    else:
        solvers = 'solvers\n{\n    p\n    {\n        solver          GAMG;\n        tolerance       1e-08;\n        relTol          0.01;\n        smoother        GaussSeidel;\n    }\n\n    pFinal\n    {\n        $p;\n        relTol          0;\n    }\n\n    U\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n        nSweeps         2;\n        tolerance       1e-07;\n        relTol          0.01;\n    }\n\n    UFinal\n    {\n        $U;\n        relTol          0;\n    }\n}\n\nPIMPLE\n{\n    nOuterCorrectors 2;\n    nCorrectors     1;\n    nNonOrthogonalCorrectors 1;\n}\n'
    _write('system/fvSolution', 'dictionary', 'fvSolution', solvers)
    setup = {'solver': solver, 'bc_mode': bc_mode, 'end_time_steps': end_time, 'end_time_value': end_time_value, 'delta_t': delta_t_value, 'zone': MRF_ZONE, 'zone_n_cells': n_cells, 'omega_mrf_rad_s': omega_mrf, 'omega_sign': float(omega_sign), 'mrf_non_rotating_patches': list(non_rotating_patches), 'q_passage_m3s': q_passage, 'p_outlet_kinematic_m2s2': p_outlet, 'p_inlet_kinematic_m2s2': p_inlet_kin, 'nu_m2s': float(task['nu']), 'simulation_type': 'laminar', 'patches': kinds, 'function_objects': {'forces': forces_setup, 'flow_rate': flowrate_setup}, 'files': files, 'note': _FO_NOTE if functions_text else _SMOKE_NOTE}
    if readback_setup is not None:
        setup['function_objects']['readback'] = readback_setup
    if mode == 'ras':
        setup['simulation_type'] = 'RAS'
        setup['ras_model'] = 'kOmegaSST'
        setup['ras_numerics'] = ras_numerics
        setup['turbulence_inlet'] = turbulence_setup
        setup['function_objects']['solver_info'] = solverinfo_setup
        if ras_numerics == 'stabilized':
            setup['note'] = _RAS_NOTE + ' ' + _RAS_STABILIZED_NOTE
        elif ras_numerics == 'search':
            setup['note'] = _RAS_NOTE + ' ' + _RAS_SEARCH_NOTE
        else:
            setup['note'] = _RAS_NOTE
    return setup

def _wrapper_env() -> dict:
    env = dict(os.environ)
    env.setdefault('LC_ALL', 'C')
    env.setdefault('LANG', 'C')
    return env

def solver_runner(of_dir: Path, manifest: dict, options: dict) -> dict:
    solver = options['solver']
    if solver not in SOLVERS:
        raise ValueError(f'solver supports only {SOLVERS}, got {solver!r}')
    setup = options.get('setup') or {}
    function_objects = setup.get('function_objects') or {}
    fo_enabled = bool(function_objects.get('forces') or function_objects.get('flow_rate') or function_objects.get('solver_info'))
    timeout = options.get('timeout')
    wrapper = openfoam_api.OPENFOAM_WRAPPER
    if shutil.which(wrapper) is None:
        raise openfoam_api.OpenFOAMError(f'cannot find OpenFOAM wrapper {wrapper!r}; allows only openfoam2606 -c invoke, not source bashrc, and do not invoke the binary directly')
    root = Path(of_dir).resolve()
    log = root / f'log.{solver}'
    cmd = f'{solver} -case {shlex.quote(str(root))}'
    started = _utc_now()
    returncode = None
    timed_out = False
    with open(log, 'w', encoding='utf-8', errors='replace') as log_file:
        try:
            proc = subprocess.run([wrapper, '-c', cmd], cwd=str(root), stdout=log_file, stderr=subprocess.STDOUT, timeout=timeout, env=_wrapper_env())
            returncode = int(proc.returncode)
        except subprocess.TimeoutExpired:
            timed_out = True
    parsed = parse_solver_log(log.read_text(encoding='utf-8', errors='replace'))
    ok = returncode == 0 and (not timed_out) and parsed['finished'] and (not parsed['fatal_lines'])
    if timed_out:
        error = f'{solver} timed out (timeout={timeout}), process was killed'
    elif returncode != 0:
        error = f'{solver} non-zero exit code: {returncode} (see the log)'
    elif parsed['fatal_lines']:
        error = f'{solver} log contains fatal row (trust the log text)'
    elif not parsed['finished']:
        error = f'{solver} log is missing a normal closing End row'
    else:
        error = None
    if setup.get('simulation_type') == 'RAS':
        note = _RAS_NOTE
    else:
        note = _FO_NOTE if fo_enabled else _SMOKE_NOTE
    return {'backend': openfoam_api.BACKEND_NAME, 'source': 'release.pipeline', 'solver': solver, 'status': 'ok' if ok else 'failed', 'command': cmd, 'wrapper': wrapper, 'case_dir': str(root), 'log': log.name, 'returncode': returncode, 'timed_out': timed_out, 'started_utc': started, 'finished_utc': _utc_now(), 'error': error, 'last_time': parsed['last_time'], 'equations': parsed['equations'], 'continuity': parsed['continuity'], 'execution_time_s': parsed['execution_time_s'], 'fatal_lines': parsed['fatal_lines'], 'setup': options.get('setup'), 'note': note}

def restore_geometry_arrays(geometry: dict) -> dict:
    return case_io_api.restore_geometry_arrays(geometry)
_solver_runner = solver_runner
_restore_geometry_arrays = restore_geometry_arrays
