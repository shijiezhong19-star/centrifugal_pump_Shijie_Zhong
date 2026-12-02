# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import surface as _surface

TONGUE_GAP_MIN_MM = 0.5
VOLUTE_WRAP_MIN_DEG = 330.0
VOLUTE_RATIO_DEFAULT = 1.35
VOLUTE_BETA_MAX_DEG = 3.5

write_stl = _surface.write_stl
tri_area = _surface.tri_area
surface_audit = _surface.surface_audit
_signed_volume = _surface._signed_volume

BETA_MAX_DEG = 3.5

TONGUE_T_RATIO = 0.015

SHAPES = (("circle", "circle"), ("ellipse", "ellipse"),
          ("trapezoid", "trapezoid"), ("rectangle", "rectangle"))

SHAPE_KEYS = tuple(_k for _k, _v in SHAPES)

SHAPE_LABELS = dict(SHAPES)

DEFAULT_RATIO = 1.35

DEFAULT_SIDE_DEG = 15.0

INNER_MIN_RATIO = 0.35

CORNER_R_RATIO = 0.16

FILLET_MIN_PTS = 48

def _poly_loop(corners, n_sect: int) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(corners, float)
    m = len(p)
    n = max(int(n_sect), 2 * m)
    if n % m == 0:
        per = n // m
        out = np.empty((n, 2), float)
        for i in range(m):
            a, b = p[i], p[(i + 1) % m]
            t = np.arange(per)[:, None] / float(per)
            out[i * per:(i + 1) * per] = a + (b - a) * t
        return out[:, 0], out[:, 1]
    closed = np.vstack([p, p[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])

def _loop_area(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1))
                           - np.dot(y, np.roll(x, -1))))

def _fillet_loop(corners, radius_mm: float, n_out: int,
                 n_arc: int = 6) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(corners, float)
    m = len(p)
    half, tan_half, lengths = [], [], []
    for i in range(m):
        e_prev = p[(i - 1) % m] - p[i]
        e_next = p[(i + 1) % m] - p[i]
        l1, l2 = float(np.hypot(*e_prev)), float(np.hypot(*e_next))
        u1, u2 = e_prev / max(l1, 1e-12), e_next / max(l2, 1e-12)
        ang = math.acos(max(-1.0, min(1.0, float(np.dot(u1, u2)))))
        half.append(0.5 * ang)
        tan_half.append(max(math.tan(0.5 * ang), 1e-9))
        lengths.append((l1, l2))
    r = float(radius_mm)
    for i in range(m):
        for l in lengths[i]:
            r = min(r, 0.45 * l * tan_half[i])
    r = max(r, 1e-6)
    chunks = []
    for i in range(m):
        v = p[i]
        e_prev = p[(i - 1) % m] - v
        e_next = p[(i + 1) % m] - v
        u1 = e_prev / max(float(np.hypot(*e_prev)), 1e-12)
        u2 = e_next / max(float(np.hypot(*e_next)), 1e-12)
        d = r / tan_half[i]
        t1, t2 = v + d * u1, v + d * u2
        bis = u1 + u2
        bis = bis / max(float(np.hypot(*bis)), 1e-12)
        c = v + (r / max(math.sin(half[i]), 1e-9)) * bis
        span = math.pi - 2.0 * half[i]
        a1 = math.atan2(t1[1] - c[1], t1[0] - c[0])
        best = None
        for sgn in (1.0, -1.0):
            am = a1 + sgn * 0.5 * span
            mid = c + r * np.array([math.cos(am), math.sin(am)])
            dd = float(np.hypot(*(mid - v)))
            if best is None or dd < best[0]:
                best = (dd, sgn)
        sgn = best[1]
        s = a1 + sgn * np.linspace(0.0, span, max(int(n_arc), 3))
        chunks.append(np.column_stack([c[0] + r * np.cos(s),
                                      c[1] + r * np.sin(s)]))
    path = np.vstack(chunks)
    closed = np.vstack([path, path[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, cum[-1], max(int(n_out), m + 4), endpoint=False)
    return np.interp(t, cum, closed[:, 0]), np.interp(t, cum, closed[:, 1])

def section_profile(shape: str, A_mm2: float, ratio: float = DEFAULT_RATIO,
                    side_deg: float = DEFAULT_SIDE_DEG,
                    n_sect: int = 32) -> dict:
    n = max(int(n_sect), 8)
    A = max(float(A_mm2), 1e-9)
    shape = str(shape or "circle").lower()
    if shape not in SHAPE_LABELS:
        raise ValueError(f"unknown section shape {shape!r}; choices: {SHAPE_KEYS}")
    k = min(max(float(ratio), 0.3), 5.0)
    beta = math.radians(min(max(float(side_deg), 0.0), 45.0))
    rho_eq = math.sqrt(A / math.pi)
    if shape == "ellipse":
        a = math.sqrt(A / (math.pi * k))
        b = k * a
        phi = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        dr = a + a * np.cos(phi)
        dz = b * np.sin(phi)
        h, w, b_in, rc = 2.0 * a, 2.0 * b, 2.0 * b, a
        r_corner = 0.0
    elif shape in ("rectangle", "trapezoid"):
        r_corner = 0.0
        if shape == "rectangle":
            h = math.sqrt(A / k)
            w, b_in = k * h, k * h
            dr, dz = _poly_loop([(0.0, -b_in / 2.0), (h, -w / 2.0),
                                 (h, w / 2.0), (0.0, b_in / 2.0)], n)
        else:
            tb = math.tan(beta)
            if k - 2.0 * tb >= INNER_MIN_RATIO * k:
                h = math.sqrt(A / max(k - tb, 1e-6))
            else:
                h = math.sqrt(A / (0.5 * k * (1.0 + INNER_MIN_RATIO)))
            w = k * h
            b_in = max(INNER_MIN_RATIO * w, w - 2.0 * h * tb)
            r_corner = CORNER_R_RATIO * min(h, w)
            dr, dz = _fillet_loop([(0.0, -b_in / 2.0), (h, -w / 2.0),
                                   (h, w / 2.0), (0.0, b_in / 2.0)],
                                  r_corner, max(n, FILLET_MIN_PTS))
            f = math.sqrt(A / max(_loop_area(dr, dz), 1e-12))
            dr, dz = dr * f, dz * f
            h, w, b_in = h * f, w * f, b_in * f
            r_corner *= f
        rc = h * (2.0 * w + b_in) / max(3.0 * (w + b_in), 1e-12)
    else:
        phi = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        dr = rho_eq + rho_eq * np.cos(phi)
        dz = rho_eq * np.sin(phi)
        h = w = b_in = 2.0 * rho_eq
        rc = rho_eq
        r_corner = 0.0
    return dict(dr=np.asarray(dr, float), dz=np.asarray(dz, float),
                h_mm=float(h), b_mm=float(w), b_in_mm=float(b_in),
                r_mm=float(rc), rho_eq_mm=float(rho_eq),
                corner_r_mm=float(r_corner))

def _densify(ring: np.ndarray, per_edge: int = 6) -> np.ndarray:
    a = np.asarray(ring, float)
    b = np.roll(a, -1, axis=0)
    t = (np.arange(max(int(per_edge), 1)) / float(max(int(per_edge), 1))
         )[None, :, None]
    return (a[:, None, :] * (1.0 - t) + b[:, None, :] * t).reshape(-1, 3)

def _face_samples(ring: np.ndarray, levels: int = 3) -> np.ndarray:
    a = np.asarray(ring, float)
    c = a.mean(axis=0)
    b = np.roll(a, -1, axis=0)
    L = max(1, int(levels))
    out = [c[None, :]]
    for p, q in zip(a, b):
        for i in range(L + 1):
            for j in range(L + 1 - i):
                if i == 0 and j == 0:
                    continue
                u, v = i / float(L), j / float(L)
                out.append(((1.0 - u - v) * c + u * p + v * q)[None, :])
    return np.vstack(out)

def _duct_ring(xc_mm: float, y_mm: float, z_mm: float, rho_mm: float,
               n_sect: int) -> np.ndarray:
    phi = np.linspace(0.0, 2.0 * math.pi, int(n_sect), endpoint=False)
    x = xc_mm + rho_mm * np.cos(phi)
    z = z_mm + rho_mm * np.sin(phi)
    return np.column_stack([x, np.full(x.size, float(y_mm)), z])

def _cap_fan(ring: np.ndarray, flip: bool = False) -> np.ndarray:
    c = ring.mean(axis=0, keepdims=True)
    a = ring
    b = np.roll(ring, -1, axis=0)
    tris = np.empty((len(ring), 3, 3), float)
    tris[:, 0, :] = c
    tris[:, 1, :] = b if flip else a
    tris[:, 2, :] = a if flip else b
    return tris

def _tube_tris(rings: list[np.ndarray]) -> np.ndarray:
    out = []
    for r0, r1 in zip(rings[:-1], rings[1:]):
        a0, a1 = r0, np.roll(r0, -1, axis=0)
        b0, b1 = r1, np.roll(r1, -1, axis=0)
        out.append(np.stack([a0, b0, b1], axis=1))
        out.append(np.stack([a0, b1, a1], axis=1))
    return np.concatenate(out, axis=0) if out else np.empty((0, 3, 3))

def _circle_dist(pts: np.ndarray, center, normal, radius: float) -> np.ndarray:
    d = np.asarray(pts, float) - np.asarray(center, float)
    n = np.asarray(normal, float)
    s = np.dot(d, n)
    q = np.linalg.norm(d - np.outer(s, n), axis=1)
    return np.hypot(q - float(radius), s)

def _disc_dist(pts: np.ndarray, center, normal, radius: float) -> np.ndarray:
    d = np.asarray(pts, float) - np.asarray(center, float)
    n = np.asarray(normal, float)
    s = np.abs(np.dot(d, n))
    q = np.linalg.norm(d - np.outer(np.dot(d, n), n), axis=1)
    return np.where(q <= float(radius), s, np.hypot(q - float(radius), s))

def _ring_circle(ring: np.ndarray, z_mid: float) -> tuple:
    c = np.asarray(ring, float).mean(axis=0)
    theta = math.atan2(float(c[1]), float(c[0]))
    n = (-math.sin(theta), math.cos(theta), 0.0)
    a = float(np.max(np.hypot(np.asarray(ring, float)[:, 0] - c[0],
                              np.asarray(ring, float)[:, 2] - z_mid)))
    return (float(c[0]), float(c[1]), float(z_mid)), n, a

def _volute_volume(tris: np.ndarray) -> float:
    t = np.asarray(tris, float)
    if t.size == 0:
        return 0.0
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0))

def volute_manifold_report(tris: np.ndarray, tol: int = 6) -> dict:
    tris = np.asarray(tris, float)
    key = np.round(tris.reshape(-1, 3), tol)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    f = inv.reshape(-1, 3)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    e = np.sort(e, axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return dict(verts=int(len(uniq)), edges=int(len(cnt)),
                boundary=int(np.sum(cnt == 1)),
                nonmanifold=int(np.sum(cnt > 2)))

def design_spiral_volute(r2_mm: float, b2_mm: float, Q_m3s: float,
                         Vu2_ms: float, c_v: float = 0.92,
                         gap_ratio: float = 1.06, n_theta: int = 73,
                         n_sect: int = 32, z_mid_mm: float | None = None,
                         diffuser: bool = False,
                         diffuser_area_ratio: float = 1.6,
                         diffuser_half_angle_deg: float = BETA_MAX_DEG,
                         diffuser_offset_mm: float = 0.0,
                         diffuser_stations: int = 14,
                         tongue_thickness_mm: float | None = None,
                         wrap_deg: float | None = None,
                         section_shape: str = "circle",
                         section_ratio: float = DEFAULT_RATIO,
                         section_side_deg: float = DEFAULT_SIDE_DEG) -> dict:
    shape = str(section_shape or "circle").lower()
    if shape not in SHAPE_LABELS:
        raise ValueError(f"unknown section shape {shape!r}; choices: {SHAPE_KEYS}")
    n_ring = max(int(n_sect), FILLET_MIN_PTS) if shape == "trapezoid" else int(n_sect)
    ratio = float(section_ratio)
    side_deg = float(section_side_deg)
    r2_m = float(r2_mm) * 1e-3
    b2_m = float(b2_mm) * 1e-3
    r3_m = float(gap_ratio) * r2_m
    r3_mm = r3_m * 1e3
    b3_mm = max(float(b2_mm) + 2.0, 1.25 * float(b2_mm))
    z_mid = (0.0 if z_mid_mm is None else float(z_mid_mm))
    vu = max(float(Vu2_ms), 1e-9)
    K_2pi = float(Q_m3s) / max(2.0 * math.pi * float(c_v) * r2_m * vu, 1e-12)
    K_2pi_legacy = K_2pi / (2.0 * math.pi)
    small = 1e-9

    def _rho(th: float) -> float:
        K = max(K_2pi * th / (2.0 * math.pi), small)
        return K + math.sqrt(2.0 * r3_m * K)

    rho_th_mm = _rho(2.0 * math.pi) * 1e3

    div = dict(on=bool(diffuser),
               area_ratio=float(max(diffuser_area_ratio, 1.0)),
               length_mm=0.0, half_angle_deg=0.0, offset_mm=0.0,
               axis_deg=90.0, stations=0, outlet_y_mm=0.0,
               inlet_d_mm=2.0 * rho_th_mm, outlet_d_mm=2.0 * rho_th_mm,
               outline=dict(inner=[], outer=[]))
    duct: list[np.ndarray] = []
    dR = float(max(diffuser_offset_mm, 0.0))
    if diffuser:
        ar = max(float(diffuser_area_ratio), 1.0)
        beta = min(max(float(diffuser_half_angle_deg), 0.5), 8.0)
        L_mm = (((math.sqrt(ar) - 1.0) * rho_th_mm
                 / math.tan(math.radians(beta))) if ar > 1.0 + 1e-9
                else 2.5 * rho_th_mm)
        L_mm = max(L_mm, 2.5 * rho_th_mm)
        beta_eff = math.degrees(math.atan(
            max(math.sqrt(ar) - 1.0, 0.0) * rho_th_mm / L_mm))
        n_st = int(diffuser_stations)
        for i in range(n_st + 1):
            s = L_mm * i / n_st
            rho_i = rho_th_mm * math.sqrt(1.0 + (ar - 1.0) * s / L_mm)
            duct.append(_duct_ring(r3_mm + dR + rho_i, s, z_mid, rho_i,
                                   n_ring))
        div.update(on=True, area_ratio=float(ar), length_mm=float(L_mm),
                   half_angle_deg=float(beta_eff), offset_mm=float(dR),
                   axis_deg=90.0, stations=n_st, outlet_y_mm=float(L_mm),
                   inlet_d_mm=2.0 * rho_th_mm,
                   outlet_d_mm=2.0 * rho_th_mm * math.sqrt(ar),
                   outline=dict(
                       inner=[[float(r3_mm + dR), float(L_mm * i / 24.0)]
                              for i in range(25)],
                       outer=[[float(r3_mm + dR + 2.0 * rho_th_mm * math.sqrt(
                           1.0 + (ar - 1.0) * (L_mm * i / 24.0) / L_mm)),
                           float(L_mm * i / 24.0)] for i in range(25)]))

    duct_circles = [((float(r0.mean(axis=0)[0]), float(r0[0, 1]), float(z_mid)),
                     (0.0, 1.0, 0.0),
                     float(np.hypot(r0[0, 0] - r0.mean(axis=0)[0],
                                    r0[0, 2] - z_mid)))
                    for r0 in duct]

    clear_mm = max(0.25, 0.004 * r3_mm)

    def _profile(th: float) -> dict:
        a_mm2 = math.pi * (_rho(th) * 1e3) ** 2
        return section_profile(shape, a_mm2, ratio, side_deg, n_ring)

    def _ring(th: float, prof: dict | None = None) -> np.ndarray:
        p = prof if prof is not None else _profile(th)
        r = r3_mm + p["dr"]
        return np.column_stack([r * math.cos(th), r * math.sin(th),
                                np.full(r.size, float(z_mid)) + p["dz"]])

    def _scroll(th0_deg: float) -> tuple[np.ndarray, list[np.ndarray], list[dict]]:
        ths = np.linspace(math.radians(th0_deg), 2.0 * math.pi, int(n_theta))
        profs = [_profile(float(t)) for t in ths]
        return (ths, [_ring(float(t), p) for t, p in zip(ths, profs)], profs)

    def _gap(th0_deg: float) -> float:
        if not diffuser:
            return float("inf")
        rings_ = _scroll(th0_deg)[1]
        if shape != "circle":
            return _gap_poly(rings_)
        lim = div["length_mm"] + 2.0 * rho_th_mm + 2.0
        circ = [_ring_circle(r, z_mid) for r in rings_[:-1]
                if abs(float(np.mean(r[:, 1]))) <= lim]
        if not circ:
            return float("inf")
        face_c, face_n, face_r = _ring_circle(rings_[0], z_mid)
        dp = np.vstack(duct)
        d = min((float(_circle_dist(dp, c, n, a).min()) for c, n, a in circ),
                default=float("inf"))
        d = min(d, float(_disc_dist(dp, face_c, face_n, face_r).min()))
        sp = np.vstack([r for r in rings_[:-1]
                        if abs(float(np.mean(r[:, 1]))) <= lim])
        for c, n, a in duct_circles:
            d = min(d, float(_circle_dist(sp, c, n, a).min()))
        return float(d)

    def _gap_poly(rings_: list[np.ndarray]) -> float:
        if not diffuser:
            return float("inf")
        lim = div["length_mm"] + 2.0 * rho_th_mm + 2.0
        near = [r for r in rings_[:-1]
                if abs(float(np.mean(r[:, 1]))) <= lim]
        pts = [_densify(r) for r in near]
        pts.append(_face_samples(rings_[0]))
        cloud = np.vstack(pts) if pts else _face_samples(rings_[0])
        return float(min((_circle_dist(cloud, c, n, a).min()
                          for c, n, a in duct_circles),
                         default=float("inf")))

    if wrap_deg is not None:
        th0 = 360.0 - min(max(float(wrap_deg), 90.0), 360.0)
    elif not diffuser:
        th0 = 20.0
    else:
        t_t = (max(0.8, TONGUE_T_RATIO * r3_mm) if tongue_thickness_mm is None
               else max(float(tongue_thickness_mm), 0.05))
        lo, hi = 0.2, 45.0
        if _gap(hi) < t_t:
            th0 = hi
        else:
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                if _gap(mid) >= t_t:
                    hi = mid
                else:
                    lo = mid
                if hi - lo < 0.02:
                    break
            th0 = hi
    wrap = 360.0 - float(th0)

    ths, rings, profs = _scroll(th0)
    tongue_c, tongue_n, rho0_mm = _ring_circle(rings[0], z_mid)
    scroll_circles = [_ring_circle(r, z_mid) for r in rings]

    tris = [_tube_tris(rings), _cap_fan(rings[0])]
    checks = dict(wrap_deg=float(wrap), spiral_start_deg=float(th0),
                  tongue_gap_mm=float("inf"), tongue_target_mm=None,
                  duct_y_extent_mm=0.0, volume_mm3=0.0, clear_mm=float(clear_mm),
                  degenerate=False, ok=True, warnings=[],
                  section_shape=shape,
                  h_throat_mm=float(profs[-1]["h_mm"]),
                  b_throat_mm=float(profs[-1]["b_mm"]))
    if diffuser:
        tris.append(_tube_tris([rings[-1], *duct[1:]]))
        tris.append(_cap_fan(duct[-1], flip=True))
        if shape == "circle":
            dp = np.vstack(duct)
            sp = np.vstack(rings[:-1])
            gap = min((float(_circle_dist(dp, c, n, a).min())
                       for c, n, a in scroll_circles[:-1]),
                      default=float("inf"))
            gap = min(gap, float(_disc_dist(dp, tongue_c, tongue_n,
                                            rho0_mm).min()))
            for c, n, a in duct_circles:
                gap = min(gap, float(_circle_dist(sp, c, n, a).min()))
        else:
            gap = _gap_poly(rings)
        checks["tongue_gap_mm"] = float(gap)
        checks["duct_y_extent_mm"] = float(np.ptp(np.vstack(duct)[:, 1]))
        checks["degenerate"] = bool(checks["duct_y_extent_mm"]
                                    < 0.5 * rho_th_mm)
    else:
        tris.append(_cap_fan(rings[-1], flip=True))

    all_tris = np.concatenate(tris, axis=0)
    checks["volume_mm3"] = _volute_volume(all_tris)

    _R = np.asarray(rings, float)
    _d = np.linalg.norm(_R[0][:, None, :] - _R[-1][None, :, :], axis=2)
    _inner = np.array([float(np.linalg.norm(r_[:, :2], axis=1).min())
                       for r_ in _R])
    checks["tongue_geom"] = dict(
        first_last_mm=float(_d.min()),
        first_center_mm=[float(x) for x in _R[0].mean(axis=0)],
        last_center_mm=[float(x) for x in _R[-1].mean(axis=0)],
        points_per_section=int(_R.shape[1]),
        inner_r_first_mm=float(_inner[0]),
        inner_r_last_mm=float(_inner[-1]),
        inner_monotone_steps=int(np.count_nonzero(np.diff(_inner) < -1e-6)),
        note="minimum distance between the end sections is the self-closure test of a one-way sweep;"
             "zero non-monotonic steps means the inner wall strictly expands and the duct does not fold back")

    t_t = (max(0.8, TONGUE_T_RATIO * r3_mm) if tongue_thickness_mm is None
           else max(float(tongue_thickness_mm), 0.05))
    checks["tongue_target_mm"] = float(t_t)
    if wrap < VOLUTE_WRAP_MIN_DEG:
        checks["warnings"].append(
            f"wrap {wrap:.1f} deg < {VOLUTE_WRAP_MIN_DEG:.0f} deg: the cutwater cannot be formed"
            "(CFturbo minimum wrap limit)")
    if diffuser:
        if checks["degenerate"]:
            checks["warnings"].append(
                "diffuser has no y-extent (zero-volume sheet): the exit must be tangential")
        if checks["tongue_gap_mm"] < 0.0:
            checks["warnings"].append(
                f"tongue is swallowed: volute intersects the diffuser by {checks['tongue_gap_mm']:.2f} mm")
        elif checks["tongue_gap_mm"] < t_t:
            checks["warnings"].append(
                f"tongue is too thin: gap {checks['tongue_gap_mm']:.2f} mm"
                f" < target {t_t:.2f} mm")
        if div["half_angle_deg"] > 4.0:
            checks["warnings"].append(
                f"diffuser cone angle {2 * div['half_angle_deg']:.1f} deg > 8 deg: the boundary layer may separate")
        checks["ok"] = bool(not checks["degenerate"]
                            and checks["tongue_gap_mm"] >= 0.0
                            and checks["tongue_gap_mm"] >= TONGUE_GAP_MIN_MM)
        if checks["tongue_gap_mm"] < TONGUE_GAP_MIN_MM:
            checks["warnings"].append(
                f"tongue gap {checks['tongue_gap_mm']:.2f} mm"
                f" < manufacturable floor {TONGUE_GAP_MIN_MM:.2f} mm:"
                f"ok=False (same number and same threshold as the assembly check tongue_gap)")

    sections = []
    for k in range(1, 9):
        th = 2.0 * math.pi * k / 8.0
        rhoi = _rho(th)
        A_mm2 = math.pi * (rhoi * 1e3) ** 2
        p = section_profile(shape, A_mm2, ratio, side_deg, n_ring)
        sections.append(dict(theta_deg=math.degrees(th),
                             rho_mm=rhoi * 1e3,
                             Rc_mm=r3_mm + p["r_mm"],
                             A_mm2=A_mm2,
                             h_mm=p["h_mm"], b_mm=p["b_mm"],
                             b_in_mm=p["b_in_mm"]))
    areas = np.array([s["A_mm2"] for s in sections])
    h_last = float(profs[-1]["h_mm"])
    r_outer = float(r3_mm + h_last)
    r_env = float(r_outer)
    if diffuser:
        r_env = max([r_env] + [math.hypot(x, y) for x, y in
                               div["outline"]["outer"]])
    tongue = dict(clearance_mm=float((r3_m - r2_m) * 1e3),
                  tip_r_mm=float(rho0_mm),
                  tip_pt_mm=[float(r3_mm * math.cos(math.radians(th0))),
                             float(r3_mm * math.sin(math.radians(th0))),
                             float(z_mid)],
                  thickness_mm=float(checks["tongue_gap_mm"]),
                  wrap_deg=float(wrap), start_deg=float(th0))
    centerline = [[float((r3_mm + p["r_mm"]) * math.cos(float(t))),
                   float((r3_mm + p["r_mm"]) * math.sin(float(t))),
                   float(z_mid)]
                  for t, p in zip(ths, profs)]
    wall_xy = [[float((r3_mm + p["h_mm"]) * math.cos(float(t))),
                float((r3_mm + p["h_mm"]) * math.sin(float(t)))]
               for t, p in zip(ths, profs)]
    return dict(r2_mm=float(r2_mm), R2_mm=float(r2_mm),
                b2_mm=float(b2_mm),
                r3_mm=r3_mm, b3_mm=b3_mm,
                section_shape=shape,
                section_label=SHAPE_LABELS.get(shape, shape),
                section_ratio=float(min(max(ratio, 0.3), 5.0)),
                section_side_deg=float(min(max(side_deg, 0.0), 45.0)),
                alpha_tongue_deg=math.degrees(math.atan2(
                    float(Q_m3s) / max(2 * math.pi * r2_m * b2_m, 1e-12), vu)) + 2.0,
                sections_8=sections,
                A_throat_mm2=float(areas[-1]),
                h_throat_mm=float(h_last),
                b_throat_mm=float(profs[-1]["b_mm"]),
                r_outer_max_mm=float(r_outer),
                r_envelope_mm=float(r_env),
                K_2pi=float(K_2pi), K_2pi_legacy=float(K_2pi_legacy),
                tongue=tongue, diffuser=div, checks=checks,
                centerline=centerline, wall_xy=wall_xy,
                rings=[np.asarray(r, float) for r in rings],
                ths=[float(t) for t in ths], profs=list(profs),
                tris=all_tris, manifold=volute_manifold_report(all_tris))

VOLUTE_DR_ATT_MM = 0.5
VOLUTE_N_CONTOUR = 64
VOLUTE_N_NECK = 3
VOLUTE_N_INLET = 11

def _vp_clip_chain(loop: np.ndarray, dr_att: float) -> np.ndarray:
    p = np.asarray(loop, float)
    n = len(p)
    keep = p[:, 0] >= dr_att
    if not keep.any():
        raise ValueError("contour has no point with dr >= %r" % (dr_att,))
    if keep.all():
        raise ValueError("the whole contour is outside dr >= %r (dr_att is too small)" % (dr_att,))
    starts = [i for i in range(n) if keep[i] and not keep[i - 1]]
    if len(starts) != 1:
        raise ValueError("kept region is not contiguous (%d pieces); contour shape is unsupported" % len(starts))
    i0 = starts[0]
    idx = [(i0 + k) % n for k in range(n)]
    run = []
    for i in idx:
        if not keep[i]:
            break
        run.append(p[i])
    if len(run) < 2:
        raise ValueError("kept region has fewer than 2 points")
    a_prev = p[(i0 - 1) % n]
    b_next = p[(i0 + len(run)) % n]

    def _at(pa, pb):
        fa, fb = pa[0] - dr_att, pb[0] - dr_att
        t = fa / (fa - fb) if abs(fa - fb) > 0 else 0.0
        return pa + t * (pb - pa)

    head = _at(run[0], a_prev)
    tail = _at(run[-1], b_next)
    chain = np.vstack([head[None, :], np.asarray(run), tail[None, :]])
    chain[0, 0] = dr_att
    chain[-1, 0] = dr_att
    if chain[0, 1] < chain[-1, 1]:
        chain = chain[::-1].copy()
    return chain

def _vp_resample(chain: np.ndarray, n: int) -> np.ndarray:
    p = np.asarray(chain, float)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, cum[-1], int(n))
    return np.column_stack([np.interp(t, cum, p[:, 0]),
                            np.interp(t, cum, p[:, 1])])

def _vp_edge_points(p0, p1, n_extra: int) -> np.ndarray:
    if n_extra <= 0:
        return np.empty((0, 2))
    t = np.arange(1, int(n_extra) + 1) / float(int(n_extra) + 1)
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    return p0[None, :] + t[:, None] * (p1 - p0)[None, :]

def volute_keyhole(loop: np.ndarray, *, dr_in: float, h: float | None,
                   dr_att: float = VOLUTE_DR_ATT_MM,
                   n_ct: int = VOLUTE_N_CONTOUR,
                   n_nk: int = VOLUTE_N_NECK,
                   n_in: int = VOLUTE_N_INLET) -> np.ndarray:
    chain = _vp_resample(_vp_clip_chain(loop, dr_att), int(n_ct))
    hi, lo = chain[0], chain[-1]
    if h is None:
        h = 2.0 * float(min(abs(hi[1]), abs(lo[1])))
    top = np.array([dr_in, +0.5 * h])
    bot = np.array([dr_in, -0.5 * h])
    inlet = np.column_stack([np.full(int(n_in), float(dr_in)),
                             np.linspace(-0.5 * h, +0.5 * h, int(n_in))])
    parts = [inlet,
             _vp_edge_points(top, hi, int(n_nk) - 1),
             chain,
             _vp_edge_points(lo, bot, int(n_nk) - 1)]
    return np.vstack(parts)

def _vp_triangulate(poly: np.ndarray) -> list[tuple[int, int, int]]:
    p = np.asarray(poly, float)[:, :2]
    n = len(p)
    area = 0.5 * float(np.dot(p[:, 0], np.roll(p[:, 1], -1))
                       - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    if area == 0:
        raise ValueError("section polygon has zero area")

    def cross(o, a, b):
        return ((p[a, 0] - p[o, 0]) * (p[b, 1] - p[o, 1])
                - (p[a, 1] - p[o, 1]) * (p[b, 0] - p[o, 0]))

    def inside(q, a, b, c):
        d1 = ((p[b, 0] - p[a, 0]) * (p[q, 1] - p[a, 1])
              - (p[b, 1] - p[a, 1]) * (p[q, 0] - p[a, 0]))
        d2 = ((p[c, 0] - p[b, 0]) * (p[q, 1] - p[b, 1])
              - (p[c, 1] - p[b, 1]) * (p[q, 0] - p[b, 0]))
        d3 = ((p[a, 0] - p[c, 0]) * (p[q, 1] - p[c, 1])
              - (p[a, 1] - p[c, 1]) * (p[q, 0] - p[c, 0]))
        return d1 >= 0 and d2 >= 0 and d3 >= 0

    out: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        m = len(idx)
        clipped = False
        for k in range(m):
            a, b, c = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            if cross(a, b, c) <= 1e-14:
                continue
            if any(inside(q, a, b, c) for q in idx if q not in (a, b, c)):
                continue
            out.append((a, b, c))
            idx.pop(k)
            clipped = True
            break
        if not clipped:
            out.append((idx[0], idx[1], idx[2]))
            idx.pop(1)
    if len(idx) == 3:
        out.append((idx[0], idx[1], idx[2]))
    return out

def volute_domain_sections(v: dict, r_in_mm: float, h_in_mm: float,
                           dr_att: float = VOLUTE_DR_ATT_MM,
                           n_ct: int = VOLUTE_N_CONTOUR,
                           n_nk: int = VOLUTE_N_NECK,
                           n_in: int = VOLUTE_N_INLET) -> dict:
    r3 = float(v["r3_mm"])
    z_mid = float(np.mean(np.asarray(v["rings"][0], float)[:, 2]))
    dr_in_spiral = float(r_in_mm) - r3
    H = float(h_in_mm)
    if not (dr_in_spiral < 0.0):
        raise ValueError("r_in(%.3f) must lie inside the base circle r3(%.3f)" % (r_in_mm, r3))
    secs, meta = [], []
    for th, pr in zip([float(t) for t in v["ths"]], v["profs"]):
        loop = np.column_stack([np.asarray(pr["dr"], float),
                                np.asarray(pr["dz"], float)])
        poly = volute_keyhole(loop, dr_in=dr_in_spiral, h=H, dr_att=dr_att,
                              n_ct=n_ct, n_nk=n_nk, n_in=n_in)
        secs.append(poly)
        meta.append(dict(station="spiral", theta_deg=math.degrees(th), h_mm=H))
    div = v.get("diffuser") or {}
    if div.get("on"):
        rho_th = float(v["profs"][-1]["rho_eq_mm"])
        ar = float(div["area_ratio"])
        L = float(div["length_mm"])
        dR = float(div["offset_mm"])
        n_st = int(div["stations"])
        for i in range(1, n_st + 1):
            s = L * i / n_st
            rho = rho_th * math.sqrt(1.0 + (ar - 1.0) * s / L)
            phi = np.linspace(0.0, 2.0 * math.pi,
                              len(v["profs"][-1]["dr"]), endpoint=False)
            loop = np.column_stack([dR + rho * (1.0 + np.cos(phi)),
                                    rho * np.sin(phi)])
            chain = _vp_resample(_vp_clip_chain(loop, dr_att), int(n_ct))
            h_ch = 2.0 * float(min(abs(chain[0, 1]), abs(chain[-1, 1])))
            poly = volute_keyhole(loop, dr_in=dr_att - 0.05, h=h_ch,
                                  dr_att=dr_att, n_ct=n_ct, n_nk=n_nk,
                                  n_in=n_in)
            secs.append(poly)
            meta.append(dict(station="diffuser", y_mm=float(s),
                             rho_mm=float(rho),
                             h_mm=float(abs(poly[0, 1]) * 2.0)))
    out = []
    for sec, m in zip(secs, meta):
        r = (r3 + sec[:, 0]) * 1e-3
        z = (z_mid + sec[:, 1]) * 1e-3
        if m["station"] == "spiral":
            th = math.radians(m["theta_deg"])
            out.append(np.column_stack([r * math.cos(th), r * math.sin(th), z]))
        else:
            out.append(np.column_stack([r, np.full(r.size, m["y_mm"] * 1e-3),
                                        z]))
    return dict(sections=out, rz=secs, meta=meta, r3_mm=r3,
                b3_mm=float(v["b3_mm"]), r_in_mm=float(r_in_mm),
                h_in_mm=H, dr_in_mm=dr_in_spiral, z_mid_mm=z_mid,
                n_in=int(n_in), n_ct=int(n_ct), n_nk=int(n_nk))

def volute_domain_surface(v: dict, *, r_in_mm: float | None = None,
                          h_in_mm: float | None = None,
                          dr_att: float = VOLUTE_DR_ATT_MM) -> dict:
    r_in = float(r_in_mm if r_in_mm is not None else
                 v.get("R2_mm") or v.get("r2_mm") or 0.0)
    h = float(h_in_mm if h_in_mm is not None else
              v.get("b2_mm") or v.get("b3_mm") or 0.0)
    if not (r_in > 0.0 and h > 0.0):
        raise ValueError("r_in/h not given (need impeller exit radius r2 and b2)")
    sec = volute_domain_sections(v, r_in, h, dr_att=dr_att)
    secs, meta = sec["sections"], sec["meta"]
    N = len(secs[0])
    nodes_m = np.vstack(secs)
    tris: list[tuple[int, int, int]] = []
    grp: list[str] = []

    def _add(a, b, c, name):
        tris.append((a, b, c))
        grp.append(name)

    for k in range(len(secs) - 1):
        o0, o1 = k * N, (k + 1) * N
        st0, st1 = meta[k], meta[k + 1]
        for i in range(N):
            j = (i + 1) % N
            on_inlet = i < sec["n_in"] - 1
            name = ("vol_inlet" if (on_inlet and st0["station"] == "spiral"
                                    and st1["station"] == "spiral")
                    else "vol_wall")
            _add(o0 + i, o0 + j, o1 + j, name)
            _add(o0 + i, o1 + j, o1 + i, name)
    for k, name, fwd in ((0, "vol_wall", True),
                         (len(secs) - 1, "vol_outlet", False)):
        o = k * N
        for (i, j, m) in _vp_triangulate(sec["rz"][k]):
            if fwd:
                _add(o + i, o + j, o + m, name)
            else:
                _add(o + i, o + m, o + j, name)
    T = np.asarray(tris, int)
    nodes = nodes_m * 1e3
    if _signed_volume(nodes[T]) < 0.0:
        T = T[:, ::-1].copy()
    audit = surface_audit(nodes, T)
    groups: dict = {}
    garr = np.asarray(grp)
    for g in ("vol_inlet", "vol_wall", "vol_outlet"):
        sel = garr == g
        if np.any(sel):
            groups[g] = sel
    return dict(pts=nodes[T], tris_idx=T, groups=groups, audit=audit,
                section=sec, r_in_mm=r_in, h_in_mm=h)

def export_volute_domain(v: dict, outdir, *, r_in_mm: float | None = None,
                         h_in_mm: float | None = None,
                         logger=print) -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    s = volute_domain_surface(v, r_in_mm=r_in_mm, h_in_mm=h_in_mm)
    a = s["audit"]
    if a["boundary"] or a["nonmanifold"] or a["winding"]:
        raise ValueError("volute fluid domain failed the closure check %r; not writing" % (a,))
    f = write_stl(out / "volute_fluid.stl", s["pts"], name="volute fluid domain")
    info = dict(path=f["path"], tris=f["tris"], bytes=f["bytes"],
                volume_mm3=f["volume_mm3"], audit=a,
                r_in_mm=float(s["r_in_mm"]), h_in_mm=float(s["h_in_mm"]),
                groups={})
    gdir = out / "groups"
    gdir.mkdir(exist_ok=True)
    for nm, sel in s["groups"].items():
        g = write_stl(gdir / (nm + ".stl"), s["pts"][sel], name="group " + nm)
        info["groups"][nm] = dict(tris=g["tris"],
                                  area_mm2=tri_area(s["pts"][sel]),
                                  path=g["path"])
    if "vol_inlet" in s["groups"]:
        p = s["pts"][s["groups"]["vol_inlet"]].reshape(-1, 3)
        rr = np.hypot(p[:, 0], p[:, 1])
        info["vol_inlet"] = dict(r_min_mm=float(rr.min()),
                                 r_max_mm=float(rr.max()),
                                 z_min_mm=float(p[:, 2].min()),
                                 z_max_mm=float(p[:, 2].max()),
                                 area_mm2=tri_area(s["pts"][s["groups"]["vol_inlet"]]))
    logger("  volute fluid: %d faces boundary=%d nonmanifold=%d winding=%d "
           "V=%.1f mm3 r_in=%.3f h=%.3f"
           % (a["faces"], a["boundary"], a["nonmanifold"], a["winding"],
              a["volume_mm3"], info["r_in_mm"], info["h_in_mm"]))
    (out / "volute_fluid.json").write_text(
        json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    return info

def export_volute_geometry(volute: dict, outdir, *, stem: str = "volute",
                           logger=print) -> dict:
    from pathlib import Path

    import json

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    tris = np.asarray(volute["tris"], float)
    stl_info = write_stl(out / f"{stem}.stl", tris, name="spiral volute")
    stl = Path(stl_info["path"])
    payload = {k: volute[k] for k in
               ("r3_mm", "b3_mm", "section_shape", "section_label",
                "section_ratio", "alpha_tongue_deg", "A_throat_mm2",
                "h_throat_mm", "b_throat_mm", "r_outer_max_mm",
                "K_2pi", "sections_8", "checks", "manifold")
               if k in volute}
    for k in ("vt2_ms", "vt2_source", "z_mid_mm", "z_mid_source"):
        if k in volute:
            payload[k] = volute[k]
    if "repair" in volute:
        payload["repair"] = volute["repair"]
    payload["tris_count"] = int(tris.shape[0])
    js = out / f"{stem}.json"
    js.write_text(json.dumps(payload, indent=1, ensure_ascii=False),
                  encoding="utf-8")
    logger(f"  volute geometry: {stl} ({tris.shape[0]} faces) + {js.name}")
    return dict(stl=str(stl), json=str(js), manifold=volute["manifold"])

def step7_volute(task: dict, exit_sol: dict, measured: dict, *,
                 c_v: float = 0.92, gap_ratio: float = 1.06,
                 wrap_deg: float | None = 340.0, shape: str = "circle",
                 ratio: float = VOLUTE_RATIO_DEFAULT, n_theta: int = 73,
                 n_sect: int = 32, z_mid_mm: float | None = None,
                 tongue_mm: float | None = None, diffuser: bool = True,
                 diffuser_area_ratio: float = 1.6,
                 diffuser_half_angle_deg: float = VOLUTE_BETA_MAX_DEG,
                 diffuser_offset_mm: float = 0.0,
                 auto_repair: bool = True,
                 repair_offsets=(0.0, -1.0, 1.0, -2.0, 2.0, -3.0, 3.0,
                                 -5.0, 5.0, -8.0, -12.0, -16.0, -20.0)) -> dict:
    vt2_meas = None
    if measured:
        vt2_meas = measured.get("vt2_r2")
        if vt2_meas is not None and np.isfinite(float(vt2_meas)) \
                and float(vt2_meas) > 0.0:
            source = "Fluent measurement (r2 equivalent, |work|/u2)"
        else:
            vt2_meas = measured.get("vt2")
            source = "Fluent measurement (local value at the extension station)"
    if vt2_meas is not None and np.isfinite(float(vt2_meas)) \
            and float(vt2_meas) > 0.0:
        vt2 = float(vt2_meas)
    else:
        vt2 = float(exit_sol["vt2"])
        source = "1-D closure (step 6 not calibrated)"
    if not np.isfinite(vt2) or vt2 <= 0.0:
        raise ValueError("volute needs a positive exit tangential speed V_theta2")

    def _build(wrap):
        return design_spiral_volute(
            float(exit_sol["R2_mm"]), float(exit_sol["b2_mm"]),
            float(task["Q_m3s"]), vt2, c_v=float(c_v),
            gap_ratio=float(gap_ratio), n_theta=int(n_theta),
            n_sect=int(n_sect), z_mid_mm=z_mid_mm, diffuser=bool(diffuser),
            diffuser_area_ratio=float(diffuser_area_ratio),
            diffuser_half_angle_deg=float(diffuser_half_angle_deg),
            diffuser_offset_mm=float(diffuser_offset_mm),
            tongue_thickness_mm=tongue_mm,
            wrap_deg=None if wrap is None else float(wrap),
            section_shape=str(shape), section_ratio=float(ratio))

    out = _build(wrap_deg)
    target = max(TONGUE_GAP_MIN_MM,
                 float(out["checks"].get("tongue_target_mm") or 0.0))
    gap0 = float(out["checks"].get("tongue_gap_mm", float("inf")))
    wrap0 = float(out["checks"].get("wrap_deg", float("nan")))
    repair = dict(applied=False, target_mm=float(target),
                  requested_wrap_deg=None if wrap_deg is None else float(wrap_deg),
                  chosen_wrap_deg=wrap0, gap_before_mm=gap0,
                  gap_after_mm=gap0, tried=[], reason="gap is already thick enough; no repair")
    if not auto_repair and gap0 < target:
        repair["reason"] = (f"auto_repair=False (disabled by caller): gap {gap0:.3f}"
                            f" < target {target:.3f} mm, not repaired")
    if auto_repair and wrap_deg is not None and gap0 < target:
        best, tried = None, []
        for off in repair_offsets:
            if off == 0.0:
                continue
            w = float(wrap_deg) + float(off)
            if not (VOLUTE_WRAP_MIN_DEG - 1e-9 <= w <= 360.0 + 1e-9):
                tried.append(dict(wrap_deg=w, gap_mm=None, ok=False,
                                  note="outside the feasible wrap range"))
                continue
            cand = _build(w)
            g = float(cand["checks"].get("tongue_gap_mm", -1.0))
            ok = bool(g >= target)
            tried.append(dict(wrap_deg=w, gap_mm=g, ok=ok))
            if ok:
                best = cand
                break
        repair["tried"] = tried
        if best is None:
            span = [float(w) for w in np.arange(VOLUTE_WRAP_MIN_DEG, 360.0 + 1e-9, 2.0)]
            span.sort(key=lambda w: abs(w - float(wrap_deg)))
            for w in span:
                if best is not None:
                    break
                cand = _build(w)
                g = float(cand["checks"].get("tongue_gap_mm", -1.0))
                ok = bool(g >= target)
                tried.append(dict(wrap_deg=w, gap_mm=g, ok=ok, note="coarse-scan fallback"))
                if ok:
                    best = cand
            repair["tried"] = tried
        if best is not None:
            repair.update(applied=True, chosen_wrap_deg=float(
                best["checks"]["wrap_deg"]),
                gap_after_mm=float(best["checks"]["tongue_gap_mm"]),
                reason=(f"tongue gap {gap0:.3f} < target {target:.3f} mm:"
                        f"wrap {float(wrap_deg):.0f} deg ->"
                        f"{float(best['checks']['wrap_deg']):.0f}°"
                        f" (throat area and outer radius unchanged)"))
            out = best
        else:
            repair.update(reason=(f"tongue gap {gap0:.3f} < target {target:.3f} mm, "
                                  f"and none of {len(tried)} candidate wrap angles is feasible:"
                                  f"change gap_ratio or the throat area; wrap cannot fix this"))
    out["vt2_ms"] = vt2
    out["vt2_source"] = source
    out["repair"] = repair
    out["z_mid_mm"] = 0.0 if z_mid_mm is None else float(z_mid_mm)
    out["z_mid_source"] = ("caller-supplied" if z_mid_mm is not None
                           else "default 0.0 (not centred; the caller must supply it)")
    return out
