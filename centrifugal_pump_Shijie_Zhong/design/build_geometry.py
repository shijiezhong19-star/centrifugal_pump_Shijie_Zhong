# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_PROGRAM = _ROOT / 'program'
if str(_PROGRAM) not in sys.path:
    sys.path.insert(0, str(_PROGRAM))
import pumpython as K
Z_AXIAL_OVER_D2 = 0.26666666666666666
N_BETA_SAMPLES = 25

def build_meridional(hub_inlet_mm: float, d1_mm: float, d2_mm: float, b2_mm: float, *, n_turn: int=48) -> tuple[list[list[float]], list[list[float]], float]:
    r_hub_in = float(hub_inlet_mm)
    r_shr_in = 0.5 * float(d1_mm)
    r2 = 0.5 * float(d2_mm)
    b2 = float(b2_mm)
    z_axial = Z_AXIAL_OVER_D2 * float(d2_mm)
    z_hub_out = z_axial + 0.5 * b2
    z_shr_out = z_axial - 0.5 * b2

    def _turn(z0: float, z1: float, r0: float, r1: float) -> list[list[float]]:
        a = z1 - z0
        b = r1 - r0
        pts = []
        for i in range(1, n_turn):
            t = 0.5 * math.pi * i / n_turn
            pts.append([z0 + a * math.sin(t), r0 + b * (1.0 - math.cos(t))])
        pts.append([float(z1), float(r1)])
        return pts
    z_shr_straight = 0.2 * z_axial
    shr = [[0.0, r_shr_in], [z_shr_straight, r_shr_in]]
    shr += _turn(z_shr_straight, z_shr_out, r_shr_in, r2)
    z_hub_straight = 0.3 * z_axial
    hub = [[0.0, r_hub_in], [z_hub_straight, r_hub_in]]
    hub += _turn(z_hub_straight, z_hub_out, r_hub_in, r2)
    for (_name, _line, _r_end) in (('hub', hub, r2), ('shroud', shr, r2)):
        for _i in range(1, len(_line)):
            _d = math.hypot(_line[_i][0] - _line[_i - 1][0], _line[_i][1] - _line[_i - 1][1])
            if _d <= 0.0:
                raise ValueError(f'{_name} polyline segment {_i} has zero length: {_line[_i - 1]} -> {_line[_i]}')
        if abs(_line[-1][1] - _r_end) > 1e-09 or abs(_line[0][1] - (r_hub_in if _name == 'hub' else r_shr_in)) > 1e-09:
            raise ValueError(f'{_name} polyline ends are off the impeller diameter: {_line[0]} ... {_line[-1]}')
    return (hub, shr, z_axial)

def beta_profile_table(beta1_deg: float, beta2_deg: float, *, n: int=N_BETA_SAMPLES) -> list[float]:
    s = np.linspace(0.0, 1.0, int(n))
    h = s * s * (3.0 - 2.0 * s)
    return (float(beta1_deg) + (float(beta2_deg) - float(beta1_deg)) * h).tolist()

def _meridian_arc(poly: np.ndarray) -> np.ndarray:
    d = np.hypot(np.diff(poly[:, 0]), np.diff(poly[:, 1]))
    return np.concatenate([[0.0], np.cumsum(d)])

def _r_at_frac(poly: list, frac: float) -> float:
    p = np.asarray(poly, float)
    m = _meridian_arc(p)
    return float(np.interp(float(frac) * m[-1], m, p[:, 1]))

def wrap_angle_deg(hub: list[list[float]], shroud: list[list[float]], beta_s_deg: list[float], *, m_lo: float=0.0) -> float:
    """Blade wrap from the angle table. The table is mapped on [m_lo, 1], not used as a target."""
    h = np.asarray(hub, float)
    s = np.asarray(shroud, float)
    mid = 0.5 * (h + s)
    m = _meridian_arc(mid)
    r = np.maximum(mid[:, 1], 1e-09)
    beta = np.deg2rad(np.asarray(beta_s_deg, float))
    s_norm = m / m[-1]
    u = np.clip((s_norm - float(m_lo)) / max(1.0 - float(m_lo), 1e-09), 0.0, 1.0)
    beta_at = np.interp(u, np.linspace(0.0, 1.0, beta.size), beta)
    integrand = 1.0 / (r * np.tan(beta_at))
    use = s_norm >= float(m_lo) - 1e-12
    trapezoid = getattr(np, 'trapezoid', None) or np.trapz
    return float(math.degrees(float(trapezoid(integrand[use], m[use]))))

def assemble_geometry(lit: dict, task: dict, *, hub_inlet_mm: float | None=None) -> dict:
    g = lit['impeller_geometry']
    op = lit['operating']
    d2 = float(g['D2_mm']['value'])
    b2 = float(g['b2_mm']['value'])
    beta2 = float(g['beta2_deg']['value'])
    d1 = float(g['d1_mm']['value'])
    beta1 = float(g['beta1_deg']['value'])
    n_blades = int(g['n_blades']['value'])
    t_max = float(g['t_max_mm']['value'])
    d_hub = float(g['d_hub_mm']['value'])
    omega = float(task['omega'])
    r_shroud_m = 0.5 * d1 * 0.001
    if hub_inlet_mm is not None:
        r_hub_in_m = float(hub_inlet_mm) * 0.001
        hub_source = 'given'
    else:
        r_hub_in_m = 0.5 * d_hub * 0.001
        hub_source = 'd_hub'
    hub_inlet_mm = 1000.0 * r_hub_in_m
    (hub, shroud, z_axial) = build_meridional(hub_inlet_mm, d1, d2, b2)
    # Inlet metal angle the user asked to keep: hub 22.1°, shroud 15.5°.
    # One camber line, so the mean-line angle follows tan(β)·r.
    # Exit metal angle is the literature B5. Wrap is the integral, not a constraint.
    le_frac = 0.4
    r_h = _r_at_frac(hub, le_frac)
    r_s = _r_at_frac(shroud, le_frac)
    r_m = 0.5 * (r_h + r_s)
    tan_r = 0.5 * (math.tan(math.radians(22.1)) * r_h + math.tan(math.radians(15.5)) * r_s)
    beta_le_mid = math.degrees(math.atan(tan_r / r_m))
    beta_prof = beta_profile_table(beta_le_mid, beta2)
    theta = wrap_angle_deg(hub, shroud, beta_prof, m_lo=le_frac)
    r2_m = 0.5 * d2 * 0.001
    b2_m = b2 * 0.001
    r2_mm = 0.5 * d2
    A2_mm2 = math.pi * d2 * b2
    u2 = omega * r2_m
    A1_m2 = math.pi * (r_shroud_m ** 2 - r_hub_in_m ** 2)
    vm1 = float(task['Q_m3s']) / A1_m2
    beta1_tip = float(g['beta1_tip_deg']['value'])
    s_t = float(g['s_t']['value'])
    t_te_ratio = float(g['t_te_ratio']['value'])
    geometry = {'iteration': 1, 'd2_mm': d2, 'b2_mm': b2, 'beta2_deg': beta2, 'r2_m': r2_m, 'b2_m': b2_m, 'r2_mm': r2_mm, 'd1_mm': d1, 'd_hub_mm': d_hub, 'A2_mm2': A2_mm2, 'u2': u2, 'z_axial_mm': z_axial, 'hub': hub, 'shroud': shroud, 'walls': None, 'area': None, 'beta1_deg': beta1, 'beta_le_mid_deg': beta_le_mid, 'theta_deg': theta, 'dist_law': 0, 'twist': bool(g['twist']['value']), 'beta1_tip_deg': beta1_tip, 'beta_profile_deg': beta_prof, 'wrap_mode': 'free', 'd_beta_deg': float(g['d_beta_deg']['value']), 'chord_mm': None, 'le_frac': le_frac, 'incidence_deg': 0.0, 'vm1_ms': vm1, 'n_blades': n_blades, 'z_main': n_blades, 'split': int(g['split']['value']), 'm_cut1': float(g['m_cut1']['value']), 'm_cut2': float(g['m_cut2']['value']), 'k_split': float(g['k_split']['value']), 't_max_mm': t_max, 's_t': s_t, 't_te_ratio': t_te_ratio, 'blockage_out': None, 'thick_profile_mm': None}
    geometry['thick_profile_mm'] = K.thickness_profile_mm(t_max_mm=t_max, s_t=s_t, t_te_ratio=t_te_ratio)
    hub_arr = np.asarray(hub, float)
    shr_arr = np.asarray(shroud, float)
    n_wall = 129
    hub_s = _meridian_arc(hub_arr)
    shr_s = _meridian_arc(shr_arr)
    hub_z = np.interp(np.linspace(0, hub_s[-1], n_wall), hub_s, hub_arr[:, 0])
    hub_r = np.interp(np.linspace(0, hub_s[-1], n_wall), hub_s, hub_arr[:, 1])
    shr_z = np.interp(np.linspace(0, shr_s[-1], n_wall), shr_s, shr_arr[:, 0])
    shr_r = np.interp(np.linspace(0, shr_s[-1], n_wall), shr_s, shr_arr[:, 1])
    geometry['walls'] = {'t': np.linspace(0.0, 1.0, n_wall).tolist(), 'hub': np.column_stack([hub_z, hub_r]).tolist(), 'shroud': np.column_stack([shr_z, shr_r]).tolist()}
    mid = 0.5 * (hub_arr + shr_arr)
    geometry['chord_mm'] = float(_meridian_arc(mid)[-1])
    t_te = float(np.asarray(geometry['thick_profile_mm'])[-1])
    t2_axial = t_te / math.sin(math.radians(beta2)) if math.sin(math.radians(beta2)) > 0 else t_te
    geometry['blockage_out'] = float(1.0 - n_blades * t2_axial / (math.pi * d2))
    mid_s = _meridian_arc(mid)
    width = np.hypot(hub_arr[:, 0] - shr_arr[:, 0], hub_arr[:, 1] - shr_arr[:, 1])
    r_mid = np.maximum(mid[:, 1], 1e-09)
    area_mm2 = 2.0 * math.pi * r_mid * width
    geometry['area'] = {'m_mm': mid_s.tolist(), 'A_mm2': area_mm2.tolist()}
    return geometry

def build_task(lit: dict) -> dict:
    op = lit['operating']
    medium = str(op['medium']['value'])
    T_C = float(op['T_C']['value'])
    prop = K.medium_properties(medium, T_C)
    Q_m3s = float(op['Q_m3s']['value'])
    m_kgh = Q_m3s * 3600.0 * float(prop['rho'])
    p_in = float(lit['boundary_conditions']['p_in_pa']['value'])
    H_design = float(lit['reference_head_curve']['H_design_m']['value'])
    g = float(op['g_ms2']['value'])
    p_out = p_in + float(prop['rho']) * g * H_design
    raw = {'p_in_mpa': p_in * 1e-06, 'p_out_mpa': p_out * 1e-06, 'm_kgh': m_kgh, 'rpm': float(op['n_rpm']['value']), 'medium': medium, 'T_C': T_C}
    task = K.step1_normalize(raw)
    task['_prep'] = {'Q_m3h': float(op['Q_m3h']['value']), 'rho_input': float(op['rho_paper']['value']), 'rho_kernel': float(prop['rho']), 'H_design_m': H_design, 'p_out_pa_constructed': p_out}
    return task

def main(argv: list[str] | None=None) -> int:
    parser = argparse.ArgumentParser(description='Assemble centrifugal-pump duty and geometry from sourced literature inputs')
    parser.add_argument('output_dir', nargs='?', default=str(_ROOT / 'out' / 'inputs'), help='output directory (default: clear/out/inputs)')
    parser.add_argument('--hub-inlet-mm', type=float, default=None, metavar='R_MM', help='inlet hub radius in mm; default is d_hub/2')
    args = parser.parse_args(argv)
    hub_inlet_mm = args.hub_inlet_mm
    if hub_inlet_mm is not None and hub_inlet_mm <= 0.0:
        parser.error('--hub-inlet-mm must be > 0 mm')
    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    lit = json.loads((_HERE / 'literature_pump.json').read_text(encoding='utf-8'))
    task = build_task(lit)
    geometry = assemble_geometry(lit, task, hub_inlet_mm=hub_inlet_mm)
    (out_dir / 'task.json').write_text(json.dumps(task, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'geometry.json').write_text(json.dumps(geometry, ensure_ascii=False, indent=2), encoding='utf-8')
    r_sh_m = 0.5 * float(geometry['d1_mm']) * 0.001
    r_hub_m = float(geometry['hub'][0][1]) * 0.001
    A1 = math.pi * (r_sh_m ** 2 - r_hub_m ** 2)
    vm1 = float(task['Q_m3s']) / A1
    u1_mid = float(task['omega']) * (r_sh_m + r_hub_m) / 2.0
    beta1_chk = math.degrees(math.atan(vm1 / u1_mid))
    hub_arg = args.hub_inlet_mm
    prov = {
        'hub_radius_source': 'given(--hub-inlet-mm)' if hub_arg is not None else 'd_hub_mm (Daxis/2, no beta1 back-solve)',
        'purpose': 'inlet hub radius is Dh=d_hub; blade LE uses le_frac=0.4',
        'fixed_geometry': {
            'D4_mm': geometry['d1_mm'], 'D5_mm': geometry['d2_mm'], 'b5_mm': geometry['b2_mm'],
            'Dh_mm': geometry['d_hub_mm'], 'B4_deg': geometry['beta1_deg'], 'B5_deg': geometry['beta2_deg'],
            'Z': geometry['n_blades'], 'le_frac': geometry['le_frac'],
        },
        'r_hub_inlet_mm': 1000.0 * r_hub_m,
        'r_shroud_inlet_mm': 1000.0 * r_sh_m,
        'A1_mm2': A1 * 1000000.0,
        'A2_mm2': geometry['A2_mm2'],
        'A2_over_A1': geometry['A2_mm2'] / (A1 * 1000000.0),
        'Vm1_ms': vm1,
        'u1_mid_ms': u1_mid,
        'beta1_check_deg': beta1_chk,
        'vm2_ms': float(task['Q_m3s']) / (geometry['A2_mm2'] * 1e-06),
        'W1_ms': math.hypot(vm1, u1_mid),
        'W2_ms': float(task['Q_m3s']) / (geometry['A2_mm2'] * 1e-06) / math.sin(math.radians(geometry['beta2_deg'])),
        'W1_over_W2': math.hypot(vm1, u1_mid) / (float(task['Q_m3s']) / (geometry['A2_mm2'] * 1e-06) / math.sin(math.radians(geometry['beta2_deg']))),
    }
    (out_dir / 'inlet_provenance.json').write_text(json.dumps(prov, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[build_geometry] blueprint written ->', out_dir)
    print(f"  D2={geometry['d2_mm']} mm  b2={geometry['b2_mm']} mm  beta2={geometry['beta2_deg']} deg")
    print(f"  d1={geometry['d1_mm']} mm  beta1_table={geometry['beta1_deg']} deg  Z={geometry['n_blades']}")
    print(f"  blade metal: LE mid={geometry['beta_le_mid_deg']:.2f} deg (hub 22.1 / shroud 15.5)  TE={geometry['beta2_deg']:.2f} deg")
    print(f"  wrap (free) = {geometry['theta_deg']:.3f} deg  z_axial={geometry['z_axial_mm']:.3f} mm")
    print(f"  hub_inlet_r={prov['r_hub_inlet_mm']:.4f} mm  A1={prov['A1_mm2']:.2f} mm^2  A2/A1={prov['A2_over_A1']:.3f}  Vm1={prov['Vm1_ms']:.4f} m/s  u1_mid={prov['u1_mid_ms']:.4f} m/s  beta1_chk={prov['beta1_check_deg']:.4f} deg")
    print(f"  u2={geometry['u2']:.4f} m/s  A2={geometry['A2_mm2']:.2f} mm^2  vm1={geometry['vm1_ms']:.4f} m/s")
    print(f"  rho={task['rho']} kg/m^3  Q={task['Q_m3s']:.9f} m^3/s  omega={task['omega']:.6f} rad/s")
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
