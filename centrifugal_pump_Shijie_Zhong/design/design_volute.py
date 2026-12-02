# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_PROGRAM = _ROOT / 'program'
if str(_PROGRAM) not in sys.path:
    sys.path.insert(0, str(_PROGRAM))
import pumpython as K
from release import case_io

def _input_value(section: dict, key: str):
    item = section[key]
    return item['value'] if isinstance(item, dict) and 'value' in item else item

def exit_velocity_triangle(task: dict, geometry: dict) -> dict:
    u2 = float(geometry['u2'])
    A2_m2 = float(geometry['A2_mm2']) * 1e-06
    cm2 = float(task['Q_m3s']) / A2_m2
    beta2 = math.radians(float(geometry['beta2_deg']))
    return {'u2_ms': u2, 'cm2_ms': cm2, 'vu2_ms': u2 - cm2 / math.tan(beta2), 'A2_m2': A2_m2, 'beta2_deg': float(geometry['beta2_deg'])}

def build_exit_sol(task: dict, geometry: dict) -> dict:
    tri = exit_velocity_triangle(task, geometry)
    return {'vt2': tri['vu2_ms'], 'R2_mm': float(geometry['r2_mm']), 'b2_mm': float(geometry['b2_mm']), 'd2_mm': float(geometry['d2_mm']), 'beta2_deg': float(geometry['beta2_deg']), 'r2_m': float(geometry['r2_m']), 'b2_m': float(geometry['b2_m']), 'A2_mm2': float(geometry['A2_mm2']), 'u2': float(geometry['u2'])}

def main(argv: list[str] | None=None) -> int:
    parser = argparse.ArgumentParser(description='Design the volute from the impeller-exit velocity triangle and export the fluid domain')
    parser.add_argument('inputs_dir', nargs='?', default=str(_ROOT / 'out' / 'inputs'), help='directory containing task.json and geometry.json')
    parser.add_argument('output_dir', nargs='?', default=str(_ROOT / 'out' / 'volute'), help='output directory for the volute STL and the design report')
    args = parser.parse_args(argv)
    inputs_dir = Path(args.inputs_dir).expanduser()
    out_dir = Path(args.output_dir).expanduser()
    (task, geometry) = case_io.load_case_inputs(inputs_dir)
    literature = json.loads((_HERE / 'literature_pump.json').read_text(encoding='utf-8'))
    volute_input = literature['volute_geometry']
    c_v = float(_input_value(volute_input, 'c_v'))
    gap_ratio = float(_input_value(volute_input, 'gap_ratio'))
    wrap_deg = float(_input_value(volute_input, 'wrap_deg'))
    shape = str(_input_value(volute_input, 'shape'))
    exit_sol = build_exit_sol(task, geometry)
    z_mid = float(geometry['z_axial_mm'])
    print('[design_volute] area-law volute design ...')
    print(f"  R2={exit_sol['R2_mm']} mm  b2={exit_sol['b2_mm']} mm  Q={task['Q_m3s']:.6f} m3/s  Vu2={exit_sol['vt2']:.4f} m/s")
    print(f'  c_v={c_v}  gap_ratio={gap_ratio}  wrap={wrap_deg} deg  shape={shape}')
    print(f'  z_mid={z_mid:.3f} mm (= z_axial_mm)')
    v = K.step7_volute(task, exit_sol, {}, c_v=c_v, gap_ratio=gap_ratio, wrap_deg=wrap_deg, shape=shape, z_mid_mm=z_mid)
    # Volute fluid inlet at impeller exit R2 (AMI face). Base circle r3 stays for tongue/spiral.
    r3_mm = float(v.get('r3_mm', gap_ratio * exit_sol['R2_mm']))
    r_in_mm = float(exit_sol['R2_mm'])
    man = K.export_volute_domain(v, out_dir, r_in_mm=r_in_mm, h_in_mm=exit_sol['b2_mm'])
    vt2_source = v.get('vt2_source', '1-D closure (step 6 not calibrated)')
    (out_dir / 'volute_design.json').write_text(json.dumps({'stage': 'volute', 'backend': 'none', 'simulate': False, 'designed_by_code': True, 'params': {'c_v': c_v, 'gap_ratio': gap_ratio, 'wrap_deg': wrap_deg, 'shape': shape, 'z_mid_mm': z_mid, 'r_in_mm': r_in_mm, 'r3_mm': r3_mm}, 'vt2_ms': exit_sol['vt2'], 'vt2_source': vt2_source, 'volute': v}, ensure_ascii=False, indent=2, default=_jsonable), encoding='utf-8')
    checks = v.get('checks', {})
    print(f"  inlet at R2={r_in_mm:.3f} mm (spiral base r3={r3_mm:.3f} mm, gap_ratio={gap_ratio})")
    print(f"  K(2pi)={v.get('K_2pi', checks.get('K_2pi'))}  throat area={v.get('A_throat_mm2')} mm2  max outer radius={v.get('r_outer_max_mm')} mm")
    print(f"  tongue gap={checks.get('tongue_gap_mm')} mm  wrap={checks.get('wrap_deg')} deg")
    print(f'  vt2_source = {vt2_source}')
    print(f"  [volute] tris={man['tris']}  V={man['volume_mm3']:.1f} mm3  boundary={man['audit']['boundary']} nonmanifold={man['audit']['nonmanifold']} winding={man['audit']['winding']}")
    print('[design_volute] done ->', out_dir)
    return 0

def _jsonable(o):
    import numpy as np
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f'not JSON-serializable: {type(o)}')
if __name__ == '__main__':
    raise SystemExit(main())
