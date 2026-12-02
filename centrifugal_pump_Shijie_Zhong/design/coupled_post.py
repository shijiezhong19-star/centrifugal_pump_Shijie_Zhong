# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
import numpy as np
LITE = Path(__file__).resolve().parents[1]
RHO = 996.9
G = 9.81

def strip_comments(s: str) -> str:
    s = re.sub('/\\*.*?\\*/', '', s, flags=re.S)
    s = re.sub('//[^\\n]*', '', s)
    return re.sub('#include\\s*"[^"]*";', '', s)

def block_at(s: str, start: int) -> str:
    i = s.index('{', start)
    (depth, j) = (0, i)
    while True:
        if s[j] == '{':
            depth += 1
        elif s[j] == '}':
            depth -= 1
            if depth == 0:
                return s[i + 1:j]
        j += 1

def read_points(pm: Path) -> np.ndarray:
    s = strip_comments((pm / 'points').read_text())
    (head, blk) = s.split('\n(', 1)
    n = int(head.strip().split()[-1])
    v = np.array(re.findall('[-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?', blk)[:3 * n], float)
    return v.reshape(n, 3)

def read_faces(pm: Path) -> list[list[int]]:
    s = strip_comments((pm / 'faces').read_text())
    (head, blk) = s.split('\n(', 1)
    n = int(head.strip().split()[-1])
    (faces, cur) = ([], None)
    for tok in re.findall('\\d+\\(|\\d+|\\)', blk):
        if tok.endswith('('):
            cur = []
        elif tok == ')':
            faces.append(cur)
            cur = None
        elif cur is not None:
            cur.append(int(tok))
        if len(faces) >= n:
            break
    return faces

def read_boundary(pm: Path) -> dict[str, tuple[int, int]]:
    s = strip_comments((pm / 'boundary').read_text())
    out = {}
    for m in re.finditer('(\\w+)\\s*\\{([^{}]*)\\}', s):
        nf = re.search('nFaces\\s+(\\d+);', m.group(2))
        sf = re.search('startFace\\s+(\\d+);', m.group(2))
        if nf and sf:
            out[m.group(1)] = (int(nf.group(1)), int(sf.group(1)))
    return out

def read_patch_value(td: Path, field: str, patch: str, ncomp: int) -> np.ndarray:
    s = strip_comments((td / field).read_text())
    body = block_at(s, s.index('boundaryField'))
    m = re.search('\\b' + patch + '\\s*\\{', body)
    if not m:
        raise SystemExit(f'{patch} is missing from {field}')
    pb = block_at(body, m.start())
    mm = re.search('value\\s+(?:uniform\\s+)?', pb)
    if not mm:
        raise SystemExit(f'{patch} has no value')
    rest = pb[mm.end():]
    rest = rest[rest.index('(') + 1:]
    rest = rest[:rest.rindex(')')]
    vals = np.array(re.findall('[-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?', rest), float)
    if ncomp > 1:
        return vals[:len(vals) // ncomp * ncomp].reshape(-1, ncomp)
    return vals

def read_patch_value_opt(td: Path, field: str, patch: str, ncomp: int):
    try:
        return read_patch_value(td, field, patch, ncomp)
    except SystemExit:
        return None

def read_owner(pm: Path) -> np.ndarray:
    s = strip_comments((pm / 'owner').read_text())
    start = s.index('\n(\n')
    end = s.rindex(')')
    return np.array(s[start + 3:end].split(), dtype=np.int64)

def read_cell_field(td: Path, field: str) -> np.ndarray:
    s = strip_comments((td / field).read_text())
    rest = s[s.index('internalField'):]
    rest = rest[rest.index('(') + 1:]
    rest = rest[:rest.index(')')]
    return np.array(rest.split(), dtype=float)

def patch_area_and_flux(pts, faces, bd, td, patch):
    (nf, sf) = bd[patch]
    U = read_patch_value(td, 'U', patch, 3)
    area = 0.0
    acc = 0.0
    for k in range(nf):
        P = pts[faces[sf + k]]
        Sk = np.cross(P[1:-1] - P[0], P[2:] - P[1:-1]).sum(axis=0) * 0.5
        area += float(np.linalg.norm(Sk))
        acc += float(np.dot(U[k], Sk))
    return (area, abs(acc))

def patch_phi_values(td: Path, patch: str):
    f = td / 'phi'
    if not f.exists():
        return None
    s = strip_comments(f.read_text())
    body = block_at(s, s.index('boundaryField'))
    m = re.search('\\b' + patch + '\\s*\\{', body)
    if not m:
        return None
    pb = block_at(body, m.start())
    if re.search('value\\s+uniform\\s+[-+0-9.eE]+\\s*;', pb) or 'nonuniform' not in pb:
        return None
    rest = pb[pb.index('nonuniform'):]
    rest = rest[rest.index('(') + 1:]
    rest = rest[:rest.rindex(')')]
    return np.array(re.findall('[-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?', rest), float)

def patch_phi_flux(td: Path, patch: str):
    f = td / 'phi'
    if not f.exists():
        return None
    s = strip_comments(f.read_text())
    body = block_at(s, s.index('boundaryField'))
    m = re.search('\\b' + patch + '\\s*\\{', body)
    if not m:
        return None
    pb = block_at(body, m.start())
    mu = re.search('value\\s+uniform\\s+([-+0-9.eE]+)\\s*;', pb)
    if mu:
        return float(mu.group(1))
    vals = patch_phi_values(td, patch)
    return float(vals.sum()) if vals is not None and vals.size else None

def patch_mass_weighted_pt(td: Path, patch: str, bd=None, owner=None, p_cell=None):
    U = read_patch_value_opt(td, 'U', patch, 3)
    p = read_patch_value_opt(td, 'p', patch, 1)
    if p is None and bd is not None and (owner is not None) and (p_cell is not None):
        (nf, sf) = bd[patch]
        p = p_cell[owner[sf:sf + nf]]
    phi = patch_phi_values(td, patch)
    if U is None or p is None or phi is None:
        return None
    if not len(phi) == len(p) == len(U):
        return None
    w = np.abs(phi)
    tot = float(w.sum())
    if tot <= 0.0:
        return None
    pt = p + 0.5 * np.sum(U ** 2, axis=1)
    return float((w * pt).sum() / tot)

def patch_pavg(pts, faces, bd, td, patch):
    (nf, sf) = bd[patch]
    p = read_patch_value(td, 'p', patch, 1)
    area = acc = 0.0
    for k in range(nf):
        P = pts[faces[sf + k]]
        Sk = np.cross(P[1:-1] - P[0], P[2:] - P[1:-1]).sum(axis=0) * 0.5
        a = float(np.linalg.norm(Sk))
        area += a
        acc += a * p[k]
    return acc / area

def parse_log(log: Path, target=None) -> dict:
    txt = log.read_text(errors='ignore')
    times = [int(t) for t in re.findall('^Time = (\\d+)', txt, flags=re.M)]
    out = {'n_steps': len(times), 'last_time': times[-1] if times else None}
    if not times:
        return out
    tail = txt[txt.rindex(f'Time = {times[-1]}'):]
    m = re.search('continuity errors\\s*:\\s*sum local = ([-0-9.eE+]+),\\s*global = ([-0-9.eE+]+)', tail)
    if m:
        out['continuity_local'] = float(m.group(1))
        out['continuity_global'] = float(m.group(2))
    for name in ('Ux', 'Uy', 'Uz', 'p'):
        mm = re.findall('Solving for ' + name + ', Initial residual = ([-0-9.eE+]+)', tail)
        acc = re.findall('Solving for ' + name + '.*Final residual = ([-0-9.eE+]+)', tail)
        if mm:
            out[f'res_{name}_init'] = float(mm[-1])
        if acc:
            out[f'res_{name}_final'] = float(acc[-1])
    mom = re.findall('Sum of moments\\s*\\n\\s*Total\\s*:\\s*\\(([^)]*)\\)', txt)
    if mom:
        v = [float(x) for x in mom[-1].split()]
        out['moment_z'] = v[2]
    marks = [(int(mm.group(1)), mm.start()) for mm in re.finditer('^Time = (\\d+)', txt, flags=re.M)]

    def time_at(pos: int) -> int:
        best = -1
        for (tu, po) in marks:
            if po <= pos:
                best = tu
        return best

    def latest(tag: str, name: str, cutoff: int):
        pat = 'weightedAreaAverage\\(' + tag + '\\) of ' + re.escape(name) + ' = ([-0-9.eE+]+)'
        hit = None
        for mm in re.finditer(pat, txt):
            tu = time_at(mm.start())
            if tu <= cutoff:
                hit = float(mm.group(1))
        return hit
    cutoff = times[-1] if target is None else int(target)
    for (key, tag) in (('in', 'IMP_INLET'), ('out', 'VOL_OUTLET')):
        for (kind, name) in (('total', 'total(p)'), ('static', 'static(p)')):
            val = latest(tag, name, cutoff)
            if val is not None:
                out[f'p_{key}_{kind}_pa'] = val
    for tag in ('IMP_INLET', 'AMI_IMP', 'AMI_VOL', 'VOL_OUTLET'):
        pat = 'sum\\(' + tag + '\\) of phi = ([-0-9.eE+]+)'
        hit = None
        for mm in re.finditer(pat, txt):
            if time_at(mm.start()) <= cutoff:
                hit = float(mm.group(1))
        if hit is not None:
            out[f'phi_{tag}_m3s'] = hit
    return out

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='coupled_post', formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--case-dir', default='out/coupled_v2')
    ap.add_argument('--log', default=None, help='auto-detect log/coupled1600.log, log/coupled300.log, or log/simpleFoam.log')
    ap.add_argument('--time', default=None, help='default: last time step in the log')
    ap.add_argument('--omega', type=float, default=-2 * np.pi * 25.0)
    args = ap.parse_args(argv)
    root = (LITE / args.case_dir).resolve()
    of = root / 'openfoam'
    pm = of / 'constant/polyMesh'
    log = None
    if args.log:
        p = Path(args.log)
        if not p.is_absolute():
            p = of / p if (of / p).exists() else p
        if not p.exists():
            raise SystemExit(f'log not found: {p}')
        log = p
    else:
        for cand in ('log/coupled1600.log', 'log/coupled300.log', 'log/simpleFoam.log'):
            if (of / cand).exists():
                log = of / cand
                break
    info = parse_log(log, args.time) if log else {}
    t = str(args.time or info.get('last_time'))
    td = of / t
    (pts, faces, bd) = (read_points(pm), read_faces(pm), read_boundary(pm))
    res = {'case': str(root), 'log': str(log), 'time': t, 'n_cells': None}
    for patch in ('AMI_IMP', 'AMI_VOL', 'IMP_INLET', 'VOL_OUTLET'):
        if patch not in bd:
            continue
        (area, flux) = patch_area_and_flux(pts, faces, bd, td, patch)
        res[f'{patch}_area_m2'] = area
        res[f'{patch}_flux_m3s'] = flux
        ph = patch_phi_flux(td, patch)
        if ph is not None:
            res[f'{patch}_phi_m3s'] = ph
    for patch in ('AMI_IMP', 'AMI_VOL'):
        if patch in bd:
            res[f'{patch}_p_avg_kin'] = patch_pavg(pts, faces, bd, td, patch)
    owner = p_cell = None
    for patch in ('IMP_INLET', 'AMI_IMP', 'AMI_VOL', 'VOL_OUTLET'):
        if patch in bd:
            if owner is None:
                owner = read_owner(pm)
                p_cell = read_cell_field(td, 'p')
            pt = patch_mass_weighted_pt(td, patch, bd=bd, owner=owner, p_cell=p_cell)
            if pt is not None:
                res[f'{patch}_pt_massavg_kin'] = pt
    pt_in = res.get('IMP_INLET_pt_massavg_kin')
    pt_mid = res.get('AMI_VOL_pt_massavg_kin')
    pt_out = res.get('VOL_OUTLET_pt_massavg_kin')
    if None not in (pt_in, pt_mid, pt_out):
        res['head_impeller_m'] = (pt_mid - pt_in) / G
        res['head_volute_m'] = (pt_out - pt_mid) / G
        res['H_massflux_m'] = (pt_out - pt_in) / G

    def flux_of(patch):
        v = res.get(f'{patch}_phi_m3s')
        return abs(v) if v is not None else abs(res.get(f'{patch}_flux_m3s') or 0.0)
    (q_in, q_out) = (flux_of('IMP_INLET'), flux_of('VOL_OUTLET'))
    (q_a, q_b) = (flux_of('AMI_IMP'), flux_of('AMI_VOL'))
    res['mass_balance_source'] = 'phi' if f'IMP_INLET_phi_m3s' in res else 'U·n'
    if q_out:
        if q_in:
            res['inlet_vs_outlet_pct'] = abs(q_in - q_out) / q_out * 100
        if q_a and q_b:
            res['ami_two_sides_pct'] = abs(q_a - q_b) / max(q_a, q_b) * 100
    if 'p_in_total_pa' in info and 'p_out_total_pa' in info:
        q = q_out
        res['Q_m3s'] = q
        res['H_m'] = (info['p_out_total_pa'] - info['p_in_total_pa']) / (RHO * G)
        if 'moment_z' in info:
            res['moment_z_Nm'] = info['moment_z']
            res['P_shaft_W'] = info['moment_z'] * abs(args.omega)
            res['P_hyd_W'] = RHO * G * q * res['H_m']
            res['eta'] = res['P_hyd_W'] / res['P_shaft_W'] if res['P_shaft_W'] else None
    res.update({k: v for (k, v) in info.items()})
    if res.get('H_massflux_m') and res.get('P_shaft_W') and res.get('Q_m3s'):
        res['P_hyd_massflux_W'] = RHO * G * res['Q_m3s'] * res['H_massflux_m']
        res['eta_massflux'] = res['P_hyd_massflux_W'] / res['P_shaft_W']
    (root / 'readout.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"case {root}  time {t}  steps {info.get('n_steps')}")
    if 'continuity_local' in res:
        print(f"  continuity sum local = {res['continuity_local']:.3e} global = {res.get('continuity_global', float('nan')):.3e}")
    for patch in ('IMP_INLET', 'AMI_IMP', 'AMI_VOL', 'VOL_OUTLET'):
        if f'{patch}_flux_m3s' in res:
            ph = res.get(f'{patch}_phi_m3s')
            phs = f'  Σφ = {ph:+.6e} m3/s' if ph is not None else ''
            print(f"  {patch:12s} ∫U·n dA = {res[f'{patch}_flux_m3s']:+.6e} m3/s   A = {res[f'{patch}_area_m2']:.6e} m2{phs}")
    if res.get('head_impeller_m') is not None:
        print(f"  stations (mass-flux-weighted total pressure): inlet {res['IMP_INLET_pt_massavg_kin']:.2f} -> interface {res['AMI_VOL_pt_massavg_kin']:.2f} -> outlet {res['VOL_OUTLET_pt_massavg_kin']:.2f} m2/s2")
        print(f"  -> impeller {res['head_impeller_m']:+.3f} m, volute {res['head_volute_m']:+.3f} m (sum {res['head_impeller_m'] + res['head_volute_m']:.3f} m)")
    if 'AMI_IMP_p_avg_kin' in res:
        print(f"  interface static pressure: impeller {res['AMI_IMP_p_avg_kin']:.3f} / volute {res['AMI_VOL_p_avg_kin']:.3f} m2/s2")
    if 'H_m' in res:
        print(f"  p_in,total = {res['p_in_total_pa']:.1f} Pa  p_out,total = {res['p_out_total_pa']:.1f} Pa  -> H (area-weighted, log) = {res['H_m']:.3f} m")
    if res.get('H_massflux_m'):
        d = f", {abs(res['H_massflux_m'] / res['H_m'] - 1) * 100:.2f}% off the area-weighted value" if res.get('H_m') else ''
        print(f"  -> H (|phi|-weighted, consistent) = {res['H_massflux_m']:.3f} m{d}")
    if res.get('eta'):
        e = f" (|phi|-weighted eta = {res['eta_massflux']:.3f})" if res.get('eta_massflux') else ''
        print(f"  Q = {res['Q_m3s']:.6e} m3/s  M_z = {res['moment_z_Nm']:.3f} N·m  P_shaft = {res['P_shaft_W']:.0f} W  eta (area-weighted) = {res['eta']:.3f}{e}")
    print(f"readout written: {root / 'readout.json'}")
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
