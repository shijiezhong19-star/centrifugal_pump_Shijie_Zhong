# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import argparse
import json
import math
import struct
import sys
from pathlib import Path
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_PROGRAM = _ROOT / 'program'
if str(_PROGRAM) not in sys.path:
    sys.path.insert(0, str(_PROGRAM))
import pumpython as K
from release import case_io

def load_inputs(inputs_dir: Path) -> tuple[dict, dict]:
    return case_io.load_case_inputs(inputs_dir)


def _stl_rmax_mm(path: Path) -> float:
    """Impeller STLs are exported in millimetres."""
    raw = path.read_bytes()
    if len(raw) < 84:
        return float('nan')
    n = struct.unpack_from('<I', raw, 80)[0]
    if n <= 0 or 84 + n * 50 > len(raw):
        return float('nan')
    rmax = 0.0
    off = 84
    for _ in range(n):
        # normal(3) + 3 verts(9) float32
        vals = struct.unpack_from('<9f', raw, off + 12)
        for i in range(0, 9, 3):
            rmax = max(rmax, math.hypot(vals[i], vals[i + 1]))
        off += 50
    return rmax


def exit_velocity_triangle(task: dict, geometry: dict) -> dict:
    u2 = float(geometry['u2'])
    A2_m2 = float(geometry['A2_mm2']) * 1e-06
    cm2 = float(task['Q_m3s']) / A2_m2
    beta2 = math.radians(float(geometry['beta2_deg']))
    vu2 = u2 - cm2 / math.tan(beta2)
    h_euler_m = u2 * vu2 / 9.80665
    return {'u2_ms': u2, 'cm2_ms': cm2, 'vu2_ms': vu2, 'A2_m2': A2_m2, 'beta2_deg': float(geometry['beta2_deg']), 'h_euler_m': h_euler_m}

def main(argv: list[str] | None=None) -> int:
    parser = argparse.ArgumentParser(description='Build single-passage and 360 deg impeller fluid domains from the inputs blueprint')
    parser.add_argument('inputs_dir', nargs='?', default=str(_ROOT / 'out' / 'inputs'), help='directory containing task.json and geometry.json')
    parser.add_argument('output_dir', nargs='?', default=str(_ROOT / 'out' / 'impeller'), help='output directory for STL, groups, and the audit report')
    args = parser.parse_args(argv)
    inputs_dir = Path(args.inputs_dir).expanduser()
    out_dir = Path(args.output_dir).expanduser()
    (task, geometry) = load_inputs(inputs_dir)
    tri = exit_velocity_triangle(task, geometry)
    print('[design_impeller] building impeller fluid domain ...')
    print(f"  D2={geometry['d2_mm']} mm  b2={geometry['b2_mm']} mm  beta2={geometry['beta2_deg']} deg (all taken from the literature)")
    print(f"  u2={tri['u2_ms']:.4f} m/s  cm2={tri['cm2_ms']:.4f} m/s  Vu2={tri['vu2_ms']:.4f} m/s  H_euler={tri['h_euler_m']:.3f} m")
    # Extend impeller outlet to the volute inlet (AMI at R2). Kernel default
    # ext_out=3.5*b2 (~53 mm → r≈170 mm) would fill the volute — do not use it.
    r2_mm = float(geometry['r2_mm'])
    ext_out_m = 0.0  # stop at R2; kernel still keeps a tiny 1.5*dm floor
    spec = K.MeshSpec(ext_out=ext_out_m, n_ext_out=1, ext_in=None)
    print(f'  mesh: ext_out={ext_out_m*1e3:.3f} mm → meet volute inlet at R2={r2_mm:.3f} mm')
    man = K.export_impeller_domain(task, geometry, out_dir, spec=spec)
    for stl_name in ('impeller_fluid_single.stl', 'impeller_fluid_wheel.stl'):
        stl = out_dir / stl_name
        if not stl.exists():
            continue
        rmax_mm = _stl_rmax_mm(stl)
        print(f'  [{stl_name}] rmax={rmax_mm:.3f} mm  (volute inlet R2={r2_mm:.3f} mm)')
        if rmax_mm > r2_mm + 3.0:
            raise SystemExit(
                f'[design_impeller] {stl_name} rmax={rmax_mm:.3f} mm exceeds volute inlet '
                f'R2+3 ({r2_mm + 3.0:.3f} mm) — would invade the volute'
            )
    (out_dir / 'exit_velocity_triangle.json').write_text(json.dumps(tri, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'manifest.json').write_text(json.dumps({
        'stage': 'impeller', 'backend': 'none', 'simulate': False, 'literature_geometry': True,
        'exit_velocity_triangle': tri, 'ext_out_m': ext_out_m, 'r_volute_in_mm': r2_mm,
        'impeller': man,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    for (tag, info) in man.items():
        a = info['audit']
        print(f"  [{tag}] tris={info['tris']}  V={info['volume_mm3']:.1f} mm3  boundary={a['boundary']} nonmanifold={a['nonmanifold']} winding={a['winding']} euler={a['euler']}")
    print('[design_impeller] done ->', out_dir)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
