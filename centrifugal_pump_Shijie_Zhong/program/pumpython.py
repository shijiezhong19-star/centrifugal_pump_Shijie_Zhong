# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import sys
M = sys.modules[__name__]
P = sys.modules[__name__]
T = sys.modules[__name__]
from collections import defaultdict
from dataclasses import dataclass, field
from dataclasses import fields as dc_fields
from pathlib import Path
import json
import math
import numpy as np
import os
import struct
from pumpython_core import fluids as _fluids
_ROOT = Path(__file__).resolve().parent
G = 9.80665
TWO_PI = 2.0 * math.pi
A_SOUND_FUEL = 1300.0
Z_FACTOR = 1.2
Z_FACTOR_MIN_MM = 6.0
Z_FACTOR_MAX_MM = 200.0
MIN_WIDTH_MM = 0.2
EXT_TOL = 0.01
ROUGH_TOL = 0.02
SOFTPLUS_K = 20.0
SLOPE_MIN = 0.001
Z_STEP_MIN = 0.02
OUTLET_AREA_TOL = 0.02
NACA_A = (0.2969, -0.126, -0.3516, 0.2843, -0.1036)
NACA_S_T = 0.3
(S_T_MIN, S_T_MAX) = (0.15, 0.7)
T_TE_RATIO_MAX = 0.85
THICK_TOL_L = 0.1
(Z_MIN, Z_MAX) = (3, 60)
SPLIT_MAX = 2
CUT_GAP = 0.05
K_SPLIT_DEFAULT = 0.8
BLOCK_MIN = 0.85
GAP_MIN_MM = 0.5
TONGUE_GAP_MIN_MM = 0.5
CRITERIA = {'beta2_deg': dict(name='exit blade angle beta2 (from tangential)', unit='deg', axis='tangential', kind='empirical', lo=10.0, hi=60.0, ref=(10.0, 60.0), source='engineering', grade='E3', gate='report', reason='The angle datum must be stated: beta is measured from the tangential (tanB=Wm/Wt); a meridional datum differs by 90 deg'), 'mach_th': dict(name='throat relative Mach number M_th', unit='-', kind='empirical', lo=0.0, hi=0.3, ref=(0.0, 0.3), source='M03', grade='E1', gate='report', reason='Ma<0.3 is required for incompressibility (about 4.5% density change); 0.85 is a compressor near-choke limit and contradicts the incompressible closure used here'), 'hub_ratio': dict(name='hub ratio h = d_hub/d1', unit='-', kind='empirical', lo=0.2, hi=0.5, ref=None, source='GUL', grade='E3', gate='report', reason='Inlet d1a/d1i is the main geometric driver of recirculation (qualitative); 0.20/0.50 are engineering bounds with no cited table'), 'area_extrema': dict(name='no local extrema in area', unit='-', kind='identity', lo=0.0, hi=0.0, ref=None, source='algebra', grade='E1', gate='report', reason='Catches sawteeth: two accelerations mean two adverse gradients'), 'area_smooth': dict(name='area smoothness max|d2A|/A', unit='-', kind='empirical', lo=0.0, hi=ROUGH_TOL, ref=None, source='engineering', grade='E3', gate='report', reason='Catches kinks; the numeric cap has no literature source and is an engineering choice'), 'area_gain': dict(name='area growth A_out/A_in-1', unit='-', kind='empirical', lo=0.05, hi=None, ref=None, source='engineering', grade='E3', gate='report', reason='Catches a narrowing passage; the 0.05 floor is chosen here'), 'min_width': dict(name='minimum passage width', unit='mm', kind='manufacturing', lo=MIN_WIDTH_MM, hi=None, ref=None, source='process', grade='E3', gate='report', reason='Manufacturing/mesh floor (quasi-orthogonal chord), not a hydraulic criterion'), 'centerline': dict(name='centreline radius does not reverse', unit='mm', kind='identity', lo=None, hi=None, ref=None, source='algebra', grade='E1', gate='report', reason='A reversal is reverse flow in the meridional plane'), 'outlet_area': dict(name='exit area = 2*pi*R2*b2', unit='-', kind='identity', lo=-OUTLET_AREA_TOL, hi=OUTLET_AREA_TOL, ref=None, source='algebra', grade='E1', gate='report', reason='The two area definitions must agree: area is integrated, and the exit value must be the solved one'), 'wrap_band': dict(name='blade wrap angle', unit='deg', kind='empirical', lo=100.0, hi=400.0, ref=(122.0, 130.0), source='HAN', grade='E3', gate='report', reason='Published data for this pump class only span 122-130 deg; 100-400 deg is a common engineering band, not a sharp limit'), 'n_blades': dict(name='blade count Z (main blades)', unit='-', kind='empirical', lo=float(Z_MIN), hi=12.0, ref=(3.0, 7.0), source='CF-BP', grade='E3', gate='report', reason='Handbook: pumps use 3-7 (compressors take 12/16/20 from beta2); the cap is 12 so dense low-specific-speed rows still fit'), 'blockage': dict(name='minimum metal blockage b', unit='-', kind='empirical', lo=BLOCK_MIN, hi=None, ref=None, source='engineering', grade='E3', gate='report', reason="b = 1 - t_total/(tau_main*sinB); 0.85 is a can-pass-flow floor. Literature treats blockage as a model parameter (0.9-0.95), not a criterion"), 'gap': dict(name='minimum normal gap', unit='mm', kind='manufacturing', lo=GAP_MIN_MM, hi=None, ref=None, source='process', grade='E3', gate='report', reason='Casting/machining minimum wall-thickness scale; not a hydraulic criterion'), 't_max': dict(name='maximum normal thickness / chord', unit='-', kind='empirical', lo=0.0, hi=THICK_TOL_L, ref=(0.04, 0.08), source='CF-MD', grade='E3', gate='report', reason='Impeller t/c is often 4-8%; 10% is a cap (thicker is no longer an aerofoil)'), 'cut_order': dict(name='splitter stations increase and stay spaced', unit='-', kind='empirical', lo=CUT_GAP, hi=None, ref=None, source='CF-BP', grade='E3', gate='report', reason='A splitter is a shortened main blade between two main blades; the 0.05 minimum spacing is a chosen number'), 'gap_geom': dict(name='measured minimum surface gap between two solids', unit='mm', kind='manufacturing', lo=1.5, hi=None, ref=None, source='process', grade='E3', gate='report', reason='Measured from the two triangle sets with no formula. Vertex/centroid sampling is an upper bound (a finer mesh approaches the truth). The floor matches the radial gap at 1.5 mm'), 'clear_axial_asym': dict(name='one-sided axial clearance (including offset axes)', unit='mm', kind='empirical', lo=1.0, hi=None, ref=None, source='process', grade='E3', gate='report', reason='c_axial assumes side symmetry, which holds only on one mid-plane. The real one-sided gap is (b3-b2)/2 - |dz|, with dz the offset between the volute mid-plane and the impeller-exit mid-plane. Offset axes make this negative, a failure the formula form cannot see'), 'tongue_gap': dict(name='tongue gap (diffuser wall to spiral start section)', unit='mm', kind='manufacturing', lo=TONGUE_GAP_MIN_MM, hi=None, ref=None, source='process', grade='E3', gate='report', reason='With a tangential exit, the sliver between the diffuser inner wall and the spiral start section is the tongue; the floor is the castable thickness (window8::GAP_MIN[tongue] = 0.5)'), 'sections_open': dict(name='end sections do not meet (one-way sweep)', unit='mm', kind='identity', lo=TONGUE_GAP_MIN_MM, hi=None, ref=None, source='algebra', grade='E1', gate='report', reason='The volute fluid domain is a one-way duct swept from section 1 to section 8; the end sections are not merged. Distance near 0 means self-closure and the tongue is lost. The inner radius must also strictly increase (a decrease means the duct folds into itself)'), 'interference': dict(name='triangle sets of two solids do not intersect', unit='-', kind='identity', lo=0.0, hi=0.0, ref=None, source='algebra', grade='E1', gate='report', reason='Solid-angle winding test: a vertex of one body inside the other is interference. Both bodies are closed and watertight, so the winding number is defined. This is vertex sampling, not exact triangle-triangle intersection: reliable on a dense mesh, and it can miss on a very coarse mesh')}
LE_THICKNESS_RATIO = 0.1
LE_THICKNESS_MIN_MM = 0.06
LE_RAMP_FRACTION = 0.08
VOLUTE_WRAP_MIN_DEG = 330.0
VOLUTE_RATIO_DEFAULT = 1.35
VOLUTE_BETA_MAX_DEG = 3.5
BETA_MAX_DEG = 3.5
MEDIA_LIBRARY = _fluids.MEDIA_LIBRARY
DEFAULT_INPUT_DATA = _fluids.DEFAULT_INPUT_DATA
medium_properties = _fluids.medium_properties
step1_normalize = _fluids.normalize_operating_point
TAU = 2.0 * math.pi
HEX_FACES = np.asarray(((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)), dtype=np.intp)
HEX_FLIP = np.asarray((0, 3, 2, 1, 4, 7, 6, 5), dtype=np.intp)

def _positive_float(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f'{name} must be a finite positive number')
    return value

def friction_coefficient(Re, correlation='schlichting'):
    Re = _positive_float(Re, 'Re')
    if callable(correlation):
        cf = float(correlation(Re))
    else:
        key = str(correlation).strip().lower().replace(' ', '_')
        if key in ('schlichting', '1/7', '1_7', 'power'):
            cf = 0.026 * Re ** (-1.0 / 7.0)
        elif key in ('white', 'log', 'logarithmic'):
            denom = 2.0 * np.log10(Re) - 0.65
            if denom <= 0.0:
                raise ValueError('White log-law friction correlation requires 2*log10(Re)>0.65')
            cf = denom ** (-2.3)
        else:
            raise ValueError(f'unknown cf_correlation: {correlation!r}')
    if not np.isfinite(cf) or cf <= 0.0:
        raise ValueError('friction coefficient must be a finite positive number')
    return float(cf)

def first_cell_height(y_plus, U_ref, L_ref, nu, rho=1.0, cf_correlation='schlichting'):
    y_plus = _positive_float(y_plus, 'y_plus')
    U_ref = _positive_float(abs(float(U_ref)), 'U_ref')
    L_ref = _positive_float(L_ref, 'L_ref')
    nu = _positive_float(nu, 'nu')
    rho = _positive_float(rho, 'rho')
    Re = U_ref * L_ref / nu
    cf = friction_coefficient(Re, cf_correlation)
    tau_w = 0.5 * rho * U_ref * U_ref * cf
    u_tau = float(np.sqrt(tau_w / rho))
    if u_tau <= 0.0 or not np.isfinite(u_tau):
        raise ValueError('friction velocity is invalid,, cannot back-calculate the first-layer height')
    return float(y_plus * nu / u_tau)

def _spacing_array(nodes):
    nodes = np.asarray(nodes, dtype=float)
    if nodes.ndim != 1 or nodes.size < 2:
        raise ValueError('nodes must be 1-D and contain at least two nodes')
    return np.diff(nodes)

def growth_ratio(nodes):
    d = _spacing_array(nodes)
    if np.any(~np.isfinite(d)) or np.any(d <= 0.0):
        return float('inf')
    ratios = d[1:] / d[:-1]
    return float(max(1.0, np.max(ratios), 1.0 / np.min(ratios)))
_FACE_AXIS = {'i_min': (0, 0, 1), 'i_max': (0, -1, -1), 'j_min': (1, 0, 1), 'j_max': (1, -1, -1), 'k_min': (2, 0, 1), 'k_max': (2, -1, -1)}
_ALL_FACES = tuple(_FACE_AXIS)

def cell_volumes(nodes: np.ndarray) -> np.ndarray:
    x = np.asarray(nodes, dtype=float)
    if x.ndim != 4 or x.shape[3] != 3 or min(x.shape[:3]) < 2:
        raise ValueError('nodes must have shape (ni,nj,nk,3), and each direction at least 2 nodes')
    v0 = x[:-1, :-1, :-1]
    v1 = x[1:, :-1, :-1]
    v2 = x[1:, 1:, :-1]
    v3 = x[:-1, 1:, :-1]
    v4 = x[:-1, :-1, 1:]
    v5 = x[1:, :-1, 1:]
    v6 = x[1:, 1:, 1:]
    v7 = x[:-1, 1:, 1:]
    verts = np.stack((v0, v1, v2, v3, v4, v5, v6, v7), axis=-2)
    tets = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))
    total = np.zeros(verts.shape[:-2], dtype=float)
    for (a, b, c, d) in tets:
        e1 = verts[..., b, :] - verts[..., a, :]
        e2 = verts[..., c, :] - verts[..., a, :]
        e3 = verts[..., d, :] - verts[..., a, :]
        total += np.einsum('...a,...a->...', np.cross(e1, e2), e3)
    return total / 6.0

def _surface_unit_normals(S: np.ndarray, inward_ref: np.ndarray, smooth_iters: int=3, periodic_k: bool=False, periodic_angle: float=0.0) -> np.ndarray:
    S = np.asarray(S, dtype=float)
    if S.ndim != 3 or S.shape[-1] != 3:
        raise ValueError('S must be [ni, nk, 3] structured surface point array')
    if S.shape[0] < 2 or S.shape[1] < 2:
        raise ValueError('S both parameter directions need at least 2 nodes')
    if int(smooth_iters) < 0:
        raise ValueError('smooth_iters must not be negative')
    inward_ref = np.broadcast_to(np.asarray(inward_ref, dtype=float), S.shape)

    def _rot_z(V: np.ndarray, angle: float) -> np.ndarray:
        (c, s) = (math.cos(float(angle)), math.sin(float(angle)))
        return np.stack([c * V[..., 0] - s * V[..., 1], s * V[..., 0] + c * V[..., 1], V[..., 2]], axis=-1)
    tangent_i = np.empty_like(S)
    tangent_i[1:-1] = 0.5 * (S[2:] - S[:-2])
    tangent_i[0] = S[1] - S[0]
    tangent_i[-1] = S[-1] - S[-2]
    tangent_k = np.empty_like(S)
    tangent_k[:, 1:-1] = 0.5 * (S[:, 2:] - S[:, :-2])
    if periodic_k:
        angle = float(periodic_angle)
        prev_wrap = _rot_z(S[:, -1, :], -angle)
        next_wrap = _rot_z(S[:, 0, :], angle)
        tangent_k[:, 0] = 0.5 * (S[:, 1] - prev_wrap)
        tangent_k[:, -1] = 0.5 * (next_wrap - S[:, -2])
    else:
        tangent_k[:, 0] = S[:, 1] - S[:, 0]
        tangent_k[:, -1] = S[:, -1] - S[:, -2]
    normals = np.cross(tangent_i, tangent_k)
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(norm, 1e-30)
    sign = np.where(np.sum(normals * inward_ref, axis=-1, keepdims=True) >= 0.0, 1.0, -1.0)
    normals = normals * sign
    for _ in range(int(smooth_iters)):
        smoothed = normals.copy()
        smoothed[1:-1, 1:-1] = 0.5 * normals[1:-1, 1:-1] + 0.125 * (normals[:-2, 1:-1] + normals[2:, 1:-1] + normals[1:-1, :-2] + normals[1:-1, 2:])
        if periodic_k:
            angle = float(periodic_angle)
            prev_wrap = _rot_z(normals[:, -1, :], -angle)
            next_wrap = _rot_z(normals[:, 0, :], angle)
            smoothed[1:-1, 0, :] = 0.5 * normals[1:-1, 0, :] + 0.125 * (normals[:-2, 0, :] + normals[2:, 0, :] + prev_wrap[1:-1, :] + normals[1:-1, 1, :])
            smoothed[1:-1, -1, :] = 0.5 * normals[1:-1, -1, :] + 0.125 * (normals[:-2, -1, :] + normals[2:, -1, :] + normals[1:-1, -2, :] + next_wrap[1:-1, :])
        normals = smoothed / np.maximum(np.linalg.norm(smoothed, axis=-1, keepdims=True), 1e-30)
    return normals

def build_normal_frozen_layers(X: np.ndarray, h1_m: float, growth_ratio: float, n_layers_hub: int, n_layers_shroud: int, *, max_thickness_frac: float=0.35, smooth_iters: int=3, periodic_k: bool=False, periodic_angle: float=0.0) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    if X.ndim != 4 or X.shape[-1] != 3:
        raise ValueError('X must be [ni, nj, nk, 3] structured mesh point array')
    (ni, nj, nk, _) = X.shape
    if not np.isfinite(h1_m) or float(h1_m) <= 0.0:
        raise ValueError('h1_m must be a finite positive number')
    if not np.isfinite(growth_ratio) or float(growth_ratio) <= 0.0:
        raise ValueError('growth_ratio must be a finite positive number')
    if int(n_layers_hub) < 0 or int(n_layers_shroud) < 0:
        raise ValueError('layer count must not be negative')
    if int(n_layers_hub) + int(n_layers_shroud) >= nj - 2:
        raise ValueError('hub plus shroud layer counts must be less than the spanwise node count nj - 2')
    if not np.isfinite(max_thickness_frac) or not 0.0 < float(max_thickness_frac) < 1.0:
        raise ValueError('max_thickness_frac must be in (0, 1) in')
    X_out = X.copy()
    frozen = np.zeros((ni, nj, nk), dtype=bool)
    frozen[:, 0, :] = True
    frozen[:, -1, :] = True
    hub = X[:, 0, :, :]
    shroud = X[:, -1, :, :]
    span_vec = shroud - hub
    span_h = np.linalg.norm(span_vec, axis=-1, keepdims=True)
    n_hub = _surface_unit_normals(hub, span_vec, smooth_iters=smooth_iters, periodic_k=periodic_k, periodic_angle=periodic_angle)
    n_shr = _surface_unit_normals(shroud, -span_vec, smooth_iters=smooth_iters, periodic_k=periodic_k, periodic_angle=periodic_angle)

    def _march(wall: np.ndarray, normal: np.ndarray, n_lay: int) -> np.ndarray:
        layers = np.empty((ni, n_lay + 1, nk, 3), dtype=float)
        layers[:, 0, :, :] = wall
        cum = np.zeros_like(span_h)
        cap = float(max_thickness_frac) * span_h
        for layer_idx in range(1, n_lay + 1):
            step = float(h1_m) * float(growth_ratio) ** (layer_idx - 1)
            scale = np.minimum(1.0, np.maximum(cap - cum, 0.0) / max(step, 1e-30))
            ds = step * scale
            cum = cum + ds
            layers[:, layer_idx, :, :] = layers[:, layer_idx - 1, :, :] + ds * normal
        return layers
    if n_layers_hub > 0:
        lay_h = _march(hub, n_hub, int(n_layers_hub))
        X_out[:, :n_layers_hub + 1, :, :] = lay_h
        frozen[:, :n_layers_hub + 1, :] = True
    if n_layers_shroud > 0:
        lay_s = _march(shroud, n_shr, int(n_layers_shroud))
        for layer_idx in range(1, n_layers_shroud + 1):
            X_out[:, nj - 1 - layer_idx, :, :] = lay_s[:, layer_idx, :, :]
            frozen[:, nj - 1 - layer_idx, :] = True
    j_lo = int(n_layers_hub)
    j_hi = nj - 1 - int(n_layers_shroud)
    for span_idx in range(j_lo + 1, j_hi):
        frac = (span_idx - j_lo) / float(j_hi - j_lo)
        X_out[:, span_idx, :, :] = (1.0 - frac) * X_out[:, j_lo, :, :] + frac * X_out[:, j_hi, :, :]
    return (X_out, frozen)

def _rotation_z(angle_rad: float) -> np.ndarray:
    (c, s) = (math.cos(float(angle_rad)), math.sin(float(angle_rad)))
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=float)

def _active_face_nonorthogonality_max(X: np.ndarray, active_cell_mask: np.ndarray) -> float:
    x = np.asarray(X, dtype=float)
    active = np.asarray(active_cell_mask, dtype=bool)
    v = np.stack((x[:-1, :-1, :-1], x[1:, :-1, :-1], x[1:, 1:, :-1], x[:-1, 1:, :-1], x[:-1, :-1, 1:], x[1:, :-1, 1:], x[1:, 1:, 1:], x[:-1, 1:, 1:]), axis=-2)
    centres = np.mean(v, axis=-2)
    worst = 0.0
    valid = active[:-1, :, :] & active[1:, :, :]
    q0 = x[1:-1, :-1, :-1]
    q1 = x[1:-1, 1:, :-1]
    q2 = x[1:-1, 1:, 1:]
    q3 = x[1:-1, :-1, 1:]
    normal = 0.5 * np.cross(q2 - q0, q3 - q1)
    d = centres[1:, :, :] - centres[:-1, :, :]
    denom = np.linalg.norm(normal, axis=-1) * np.linalg.norm(d, axis=-1)
    ok = valid & (denom > 0.0)
    if np.any(ok):
        cosine = np.abs(np.sum(normal * d, axis=-1)) / np.maximum(denom, 1e-300)
        worst = max(worst, float(np.max(np.degrees(np.arccos(np.clip(cosine[ok], 0.0, 1.0))))))
    valid = active[:, :-1, :] & active[:, 1:, :]
    q0 = x[:-1, 1:-1, :-1]
    q1 = x[1:, 1:-1, :-1]
    q2 = x[1:, 1:-1, 1:]
    q3 = x[:-1, 1:-1, 1:]
    normal = 0.5 * np.cross(q2 - q0, q3 - q1)
    d = centres[:, 1:, :] - centres[:, :-1, :]
    denom = np.linalg.norm(normal, axis=-1) * np.linalg.norm(d, axis=-1)
    ok = valid & (denom > 0.0)
    if np.any(ok):
        cosine = np.abs(np.sum(normal * d, axis=-1)) / np.maximum(denom, 1e-300)
        worst = max(worst, float(np.max(np.degrees(np.arccos(np.clip(cosine[ok], 0.0, 1.0))))))
    valid = active[:, :, :-1] & active[:, :, 1:]
    q0 = x[:-1, :-1, 1:-1]
    q1 = x[1:, :-1, 1:-1]
    q2 = x[1:, 1:, 1:-1]
    q3 = x[:-1, 1:, 1:-1]
    normal = 0.5 * np.cross(q2 - q0, q3 - q1)
    d = centres[:, :, 1:] - centres[:, :, :-1]
    denom = np.linalg.norm(normal, axis=-1) * np.linalg.norm(d, axis=-1)
    ok = valid & (denom > 0.0)
    if np.any(ok):
        cosine = np.abs(np.sum(normal * d, axis=-1)) / np.maximum(denom, 1e-300)
        worst = max(worst, float(np.max(np.degrees(np.arccos(np.clip(cosine[ok], 0.0, 1.0))))))
    return worst

def elliptic_smooth_with_ortho_source(X_init: np.ndarray, frozen_mask: np.ndarray, rot_matrix_a_to_b: np.ndarray, *, n_iters: int=80, omega_sor: float=0.6, source_gain: float=0.25, decay_rate: float=0.4, clip_frac: float=0.25, tol_m: float=1e-09, spacing_m: float | None=None, active_cell_mask: np.ndarray | None=None, quality_guard: bool=False) -> tuple[np.ndarray, list[float]]:
    X0 = np.asarray(X_init, dtype=float)
    if X0.ndim != 4 or X0.shape[3] != 3:
        raise ValueError('X_init must be (ni,nj,nk,3) array')
    (ni, nj, nk, _) = X0.shape
    if ni < 3 or nj < 3 or nk < 2:
        raise ValueError('X_init must satisfy ni>=3, nj>=3, nk>=2')
    if not np.all(np.isfinite(X0)):
        raise ValueError('X_init contains non-finite coordinates')
    X0 = np.array(X0, dtype=float, copy=True, order='C')
    frozen = np.asarray(frozen_mask)
    if frozen.shape != (ni, nj, nk):
        raise ValueError(f'frozen_mask shape must be {(ni, nj, nk)}')
    frozen = np.array(frozen, dtype=bool, copy=True)
    if not np.array_equal(frozen[:, :, 0], frozen[:, :, -1]):
        raise ValueError('periodic faces k=0 and k=-1 frozen flags must agree')
    R = np.asarray(rot_matrix_a_to_b, dtype=float)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        raise ValueError('rot_matrix_a_to_b must be finite 3x3 matrix')
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-09) or abs(float(np.linalg.det(R)) - 1.0) > 1e-09:
        raise ValueError('rot_matrix_a_to_b must be a right-handed orthogonal rotation matrix')
    n_iters = int(n_iters)
    omega_sor = float(omega_sor)
    source_gain = float(source_gain)
    decay_rate = float(decay_rate)
    clip_frac = float(clip_frac)
    tol_m = float(tol_m)
    if n_iters < 0:
        raise ValueError('n_iters must >= 0')
    if not 0.0 < omega_sor <= 1.0:
        raise ValueError('omega_sor must satisfy 0 < omega_sor <= 1')
    if source_gain < 0.0 or decay_rate < 0.0 or clip_frac <= 0.0:
        raise ValueError('requires source_gain>=0, decay_rate>=0, clip_frac>0')
    if tol_m < 0.0:
        raise ValueError('tol_m must >= 0')
    if spacing_m is not None:
        spacing_m = float(spacing_m)
        if not np.isfinite(spacing_m) or spacing_m <= 0.0:
            raise ValueError('spacing_m must be a finite positive number')
    rot_face_a = np.einsum('ab,ijb->ija', R, X0[:, :, 0, :])
    periodic_err = np.linalg.norm(X0[:, :, -1, :] - rot_face_a, axis=-1)
    frozen_periodic = frozen[:, :, 0]
    if np.any(frozen_periodic) and float(np.max(periodic_err[frozen_periodic])) > 1e-12:
        raise ValueError('periodic error on frozen nodes exceeds 1e-12 m')
    active = None
    active_node = np.ones((ni, nj, nk), dtype=bool)
    if active_cell_mask is not None:
        active = np.asarray(active_cell_mask, dtype=bool)
        if active.shape != (ni - 1, nj - 1, nk - 1):
            raise ValueError(f'active_cell_mask shape must be {(ni - 1, nj - 1, nk - 1)}')
        if not np.any(active):
            raise ValueError('active_cell_mask needs at least one active cell')
        incident = np.zeros((ni, nj, nk), dtype=np.int16)
        valid = np.zeros((ni, nj, nk), dtype=np.int16)
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    sl = (slice(di, di + ni - 1), slice(dj, dj + nj - 1), slice(dk, dk + nk - 1))
                    incident[sl] += 1
                    valid[sl] += active.astype(np.int16)
        active_node = (incident > 0) & (valid == incident)
    X = X0.copy()
    hist_max_disp: list[float] = []
    eta = np.linspace(0.0, 1.0, nj)
    decay_hub = np.exp(-decay_rate * eta * nj)[None, :, None, None]
    decay_shroud = np.exp(-decay_rate * (1.0 - eta) * nj)[None, :, None, None]
    weight_boundary = decay_hub[:, 1:-1, :, :] + decay_shroud[:, 1:-1, :, :]
    free_mid = (~frozen & active_node)[1:-1, 1:-1, :, None]
    row_free = np.any(~frozen, axis=(0, 2))
    free_rows = np.flatnonzero(row_free)
    first_free_hub = int(free_rows[0]) if free_rows.size else None
    first_free_shroud = int(free_rows[-1]) if free_rows.size else None
    raw_volumes0 = cell_volumes(X)
    selected0 = raw_volumes0 if active is None else raw_volumes0[active]
    volume_sign = 1.0 if float(np.median(selected0)) >= 0.0 else -1.0
    volume_floor = max(1e-12 * abs(float(np.median(selected0))), np.finfo(float).tiny)
    quality_active = active if active is not None else np.ones((ni - 1, nj - 1, nk - 1), dtype=bool)
    quality_worst = _active_face_nonorthogonality_max(X, quality_active) if quality_guard else float('inf')
    for _ in range(n_iters):
        x_xi = 0.5 * (X[2:, 1:-1, :] - X[:-2, 1:-1, :])
        x_eta = 0.5 * (X[1:-1, 2:, :] - X[1:-1, :-2, :])
        alpha = np.sum(x_eta * x_eta, axis=-1, keepdims=True)
        gamma = np.sum(x_xi * x_xi, axis=-1, keepdims=True)
        beta = np.sum(x_xi * x_eta, axis=-1, keepdims=True)
        x_xi_eta = 0.25 * (X[2:, 2:, :] - X[2:, :-2, :] - X[:-2, 2:, :] + X[:-2, :-2, :])
        denom_norm = np.sqrt(np.maximum(alpha * gamma, 1e-30))
        cos_skew = beta / denom_norm
        ortho_pull = -source_gain * weight_boundary * cos_skew * x_xi
        step_cap = clip_frac * np.sqrt(np.maximum(alpha, 1e-30))
        pull_norm = np.linalg.norm(ortho_pull, axis=-1, keepdims=True)
        ortho_pull = ortho_pull * np.minimum(1.0, step_cap / np.maximum(pull_norm, 1e-30))
        denom = np.maximum(2.0 * (alpha + gamma), 1e-30)
        target = (alpha * (X[2:, 1:-1, :] + X[:-2, 1:-1, :]) + gamma * (X[1:-1, 2:, :] + X[1:-1, :-2, :]) - 2.0 * beta * x_xi_eta) / denom + ortho_pull
        if spacing_m is not None and first_free_hub is not None:
            for (row, sign) in ((first_free_hub, 1.0), (first_free_shroud, -1.0)):
                if row is None or row < 1 or row >= nj - 1:
                    continue
                wall_row = row - 1 if sign > 0.0 else row + 1
                delta = X[:, row, :] - X[:, wall_row, :]
                dist = np.linalg.norm(delta, axis=-1, keepdims=True)
                normal = np.divide(delta, dist, out=np.zeros_like(delta), where=dist > 1e-30)
                tangent = np.gradient(X[:, row, :], axis=0, edge_order=2)
                t_norm = np.sqrt(np.maximum(np.sum(tangent * tangent, axis=-1, keepdims=True), 1e-30))
                t_hat = tangent / t_norm
                tangential = delta - np.sum(delta * t_hat, axis=-1, keepdims=True) * t_hat
                spacing_delta = (spacing_m - dist) * normal
                correction = -source_gain * (tangential + spacing_delta)
                cap = clip_frac * np.maximum(dist, 1e-30)
                corr_norm = np.linalg.norm(correction, axis=-1, keepdims=True)
                correction = correction * np.minimum(1.0, cap / np.maximum(corr_norm, 1e-30))
                target[:, row - 1, :] += correction[1:-1]
        step = omega_sor
        candidate = None
        for _line in range(12):
            trial = X.copy()
            X_mid = trial[1:-1, 1:-1, :]
            trial[1:-1, 1:-1, :] = np.where(free_mid, X_mid + step * (target - X_mid), X_mid)
            trial[frozen] = X0[frozen]
            trial[:, :, -1, :] = np.einsum('ab,ijb->ija', R, trial[:, :, 0, :])
            trial[frozen] = X0[frozen]
            vols = volume_sign * cell_volumes(trial)
            selected = vols if active is None else vols[active]
            if np.all(np.isfinite(trial)) and float(np.min(selected)) > volume_floor:
                quality = _active_face_nonorthogonality_max(trial, quality_active) if quality_guard else 0.0
                if not quality_guard or quality < quality_worst - 1e-10:
                    candidate = trial
                    quality_worst = quality
                    break
            step *= 0.5
        if candidate is None:
            break
        displacement = candidate - X
        hist_max_disp.append(float(np.max(np.linalg.norm(displacement, axis=-1))))
        X = candidate
        if hist_max_disp[-1] < tol_m:
            break
    return (X, hist_max_disp)
VSMALL = 1e-300
ROOTVSMALL = 1e-150
_QUALITY_HEX_FACES = np.asarray(((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)), dtype=np.int64)
GATES = {'non_orthogonality_max_deg': {'limit': 70.0, 'op': '<=', 'severity': 'warning', 'source': 'OpenFOAM checkMesh -nonOrthThreshold default 70 deg (refs/lit_cache/checkMesh.C:66-68)'}, 'author_non_orthogonality_max_deg': {'metric': 'non_orthogonality_max_deg', 'limit': 65.0, 'op': '<=', 'severity': 'target', 'source': 'author target 65 deg (spec T05-quality)'}, 'skewness_max': {'limit': 4.0, 'op': '<=', 'severity': 'warning', 'source': 'OpenFOAM checkMesh -skewThreshold default 4 (refs/lit_cache/checkMesh.C:70-71)'}, 'cell_determinant_min': {'limit': 0.001, 'op': '>=', 'severity': 'error', 'source': 'OpenFOAM polyMesh::checkCellDeterminant warnDet=1e-3 (OpenFOAM v2606 polyMeshCheck.C:428)'}, 'aspect_ratio_max': {'limit': 1000.0, 'op': '<=', 'severity': 'warning', 'source': 'OpenFOAM meshCheck::checkGeometry aspectThreshold=1000 (refs/lit_cache/meshCheck_checkGeometry.C:518)'}, 'adjacent_volume_ratio_min': {'limit': 0.01, 'op': '>=', 'severity': 'warning', 'source': 'OpenFOAM checkGeometry checkVolRatio minRatio=0.01 (refs/lit_cache/meshCheck_checkGeometry.C:1077)'}, 'face_flatness_min': {'limit': 0.8, 'op': '>=', 'severity': 'warning', 'source': 'OpenFOAM checkGeometry checkFaceFlatness warnFlatness=0.8 (refs/lit_cache/meshCheck_checkGeometry.C:976)'}, 'negative_volume_count': {'limit': 0, 'op': '==', 'severity': 'error', 'source': 'OpenFOAM checkCellVolumes requires cell volume > VSMALL'}, 'zero_volume_count': {'limit': 0, 'op': '==', 'severity': 'error', 'source': 'OpenFOAM checkCellVolumes requires cell volume > VSMALL'}, 'wrongly_oriented_face_count': {'limit': 0, 'op': '==', 'severity': 'error', 'source': 'OpenFOAM checkFacePyramids requires a positive owner/neighbour face pyramid'}, 'zero_area_face_count': {'limit': 0, 'op': '==', 'severity': 'error', 'source': 'OpenFOAM checkFaceAreas requires face area > VSMALL'}}

def _as_points_hexes(points, hexes):
    p = np.asarray(points, dtype=float)
    h = np.asarray(hexes, dtype=np.int64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f'points must be (N,3), got {p.shape}')
    if h.ndim != 2 or h.shape[1] != 8:
        raise ValueError(f'hexes must be (M,8), got {h.shape}')
    if h.size and (h.min() < 0 or h.max() >= len(p)):
        raise ValueError('hexes contains an out-of-range node id')
    return (p, h)

def _face_geometry(points, faces):
    f = np.asarray(faces, dtype=np.int64)
    if f.ndim != 2 or f.shape[1] < 3:
        raise ValueError(f'faces must be (F,k), k>=3, got {f.shape}')
    pts = points[f]
    nxt = np.roll(pts, -1, axis=1)
    centre0 = pts.mean(axis=1)
    rel = centre0[:, None, :] - pts
    tri_n = np.cross(nxt - pts, rel)
    tri_a = np.linalg.norm(tri_n, axis=2)
    sum_n = tri_n.sum(axis=1)
    sum_a = tri_a.sum(axis=1)
    centre_num = (tri_a[:, :, None] * (pts + nxt + centre0[:, None, :])).sum(axis=1)
    centres = centre0.copy()
    good = sum_a > ROOTVSMALL
    centres[good] = centre_num[good] / (3.0 * sum_a[good, None])
    areas = 0.5 * sum_n
    areas[~good] = 0.0
    return (centres, areas, sum_a)

def _hex_signed_volume(points, hexes):
    p = points[hexes]
    total = np.zeros(len(hexes), dtype=float)
    for face in _QUALITY_HEX_FACES:
        a = p[:, face[0]]
        b = p[:, face[1]]
        c = p[:, face[2]]
        d = p[:, face[3]]
        ac = np.einsum('ij,ij->i', a, np.cross(b, c))
        ac += np.einsum('ij,ij->i', a, np.cross(c, d))
        bd = np.einsum('ij,ij->i', a, np.cross(b, d))
        bd += np.einsum('ij,ij->i', b, np.cross(c, d))
        total += 0.5 * (ac + bd)
    return total / 6.0

def _group_hex_faces(hexes):
    n_cells = len(hexes)
    local = hexes[:, _QUALITY_HEX_FACES]
    flat = local.reshape(-1, 4)
    cells = np.repeat(np.arange(n_cells, dtype=np.int64), 6)
    keys = np.sort(flat, axis=1)
    (_, inv, counts) = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind='stable')
    inv_sorted = inv[order]
    faces_sorted = flat[order]
    cells_sorted = cells[order]
    starts = np.searchsorted(inv_sorted, np.arange(len(counts)), side='left')
    return (faces_sorted, cells_sorted, counts, starts)

def derive_hex_faces(points, hexes, boundary_faces=None):
    (p, h) = _as_points_hexes(points, hexes)
    if len(h) == 0:
        return {'faces': np.empty((0, 4), dtype=np.int64), 'owner': np.empty(0, dtype=np.int64), 'neighbour': np.empty(0, dtype=np.int64), 'n_internal_faces': 0, 'wrongly_oriented_face_count': 0}
    (faces_sorted, cells_sorted, counts, starts) = _group_hex_faces(h)
    if np.any(counts > 2):
        bad = int(np.count_nonzero(counts > 2))
        raise ValueError(f'there are {bad} non-manifold faces (one face used by more than two cells)')
    approx = p[h].mean(axis=1)
    internal_groups = np.flatnonzero(counts == 2)
    boundary_groups = np.flatnonzero(counts == 1)
    if len(internal_groups):
        pos0 = starts[internal_groups]
        pos1 = pos0 + 1
        c0 = cells_sorted[pos0]
        c1 = cells_sorted[pos1]
        f0 = faces_sorted[pos0]
        f1 = faces_sorted[pos1]
        owner = np.minimum(c0, c1)
        neighbour = np.maximum(c0, c1)
        internal = np.where((c0 == owner)[:, None], f0, f1)
        (fc, fa, _) = _face_geometry(p, internal)
        d = approx[neighbour] - approx[owner]
        flip = np.einsum('ij,ij->i', fa, d) < 0.0
        if np.any(flip):
            internal[flip] = internal[flip][:, ::-1]
        order = np.lexsort((neighbour, owner))
        internal = internal[order]
        owner = owner[order]
        neighbour = neighbour[order]
    else:
        internal = np.empty((0, 4), dtype=np.int64)
        owner = np.empty(0, dtype=np.int64)
        neighbour = np.empty(0, dtype=np.int64)
    supplied = {}
    if boundary_faces is not None:
        bf = np.asarray(boundary_faces, dtype=np.int64)
        if bf.ndim != 2 or bf.shape[1] != 4:
            raise ValueError(f'boundary_faces must be (Q,4), got {bf.shape}')
        for face in bf:
            key = tuple((int(v) for v in np.sort(face)))
            if key in supplied:
                raise ValueError(f'boundary_faces duplicate face in the set: {key}')
            supplied[key] = face.copy()
    if len(boundary_groups):
        pos = starts[boundary_groups]
        bcell = cells_sorted[pos]
        bface = faces_sorted[pos].copy()
        (bfc, bfa, _) = _face_geometry(p, bface)
        outward = np.einsum('ij,ij->i', bfa, bfc - approx[bcell]) >= 0.0
        flip = ~outward
        if np.any(flip):
            bface[flip] = bface[flip][:, ::-1]
        wrong = 0
        if supplied:
            boundary_keys = {tuple((int(v) for v in np.sort(face))) for face in faces_sorted[pos]}
            missing = set(supplied) - boundary_keys
            if missing:
                raise ValueError(f'boundary_faces  contains {len(missing)} faces that are not boundary faces')
            for (idx, face) in enumerate(bface.copy()):
                key = tuple((int(v) for v in np.sort(face)))
                src = supplied.get(key)
                if src is None:
                    continue
                (sfc, sfa, _) = _face_geometry(p, src[None, :])
                signed = float(np.dot(sfa[0], sfc[0] - approx[bcell[idx]]))
                if signed < 0.0:
                    wrong += 1
                    bface[idx] = src[::-1]
                else:
                    bface[idx] = src
        boundary_owner = bcell
    else:
        bface = np.empty((0, 4), dtype=np.int64)
        boundary_owner = np.empty(0, dtype=np.int64)
        wrong = 0
    if len(internal) or len(bface):
        faces = np.vstack((internal, bface))
    else:
        faces = np.empty((0, 4), dtype=np.int64)
    owner_all = np.concatenate((owner, boundary_owner))
    return {'faces': faces, 'owner': owner_all, 'neighbour': neighbour, 'n_internal_faces': int(len(neighbour)), 'wrongly_oriented_face_count': int(wrong)}

def _cell_centres_volumes(points, face_centres, face_areas, owner, neighbour, n_cells):
    n_nei = len(neighbour)
    count = np.bincount(owner, minlength=n_cells).astype(float)
    if n_nei:
        count += np.bincount(neighbour, minlength=n_cells)
    centre_est = np.zeros((n_cells, 3), dtype=float)
    for d in range(3):
        centre_est[:, d] = np.bincount(owner, weights=face_centres[:, d], minlength=n_cells)
        if n_nei:
            centre_est[:, d] += np.bincount(neighbour, weights=face_centres[:n_nei, d], minlength=n_cells)
    nz = count > 0
    centre_est[nz] /= count[nz, None]
    p_own = np.einsum('ij,ij->i', face_areas, face_centres - centre_est[owner])
    pc_own = 0.75 * face_centres + 0.25 * centre_est[owner]
    vol = np.bincount(owner, weights=p_own, minlength=n_cells)
    acc = np.zeros((n_cells, 3), dtype=float)
    for d in range(3):
        acc[:, d] = np.bincount(owner, weights=p_own * pc_own[:, d], minlength=n_cells)
    if n_nei:
        fci = face_centres[:n_nei]
        fai = face_areas[:n_nei]
        p_nei = -np.einsum('ij,ij->i', fai, fci - centre_est[neighbour])
        pc_nei = 0.75 * fci + 0.25 * centre_est[neighbour]
        vol += np.bincount(neighbour, weights=p_nei, minlength=n_cells)
        for d in range(3):
            acc[:, d] += np.bincount(neighbour, weights=p_nei * pc_nei[:, d], minlength=n_cells)
    centres = centre_est.copy()
    good = np.abs(vol) > VSMALL
    centres[good] = acc[good] / vol[good, None]
    return (centres, vol / 3.0)

def _non_orthogonality(cell_centres, face_areas, owner, neighbour):
    if len(neighbour) == 0:
        return (0.0, 0.0)
    n_internal = len(neighbour)
    areas = face_areas[:n_internal]
    d = cell_centres[neighbour] - cell_centres[owner[:n_internal]]
    den = np.linalg.norm(d, axis=1) * np.linalg.norm(areas, axis=1)
    cos = np.einsum('ij,ij->i', d, areas) / (den + ROOTVSMALL)
    cos = np.clip(cos, -1.0, 1.0)
    angles = np.degrees(np.arccos(cos))
    average = float(np.degrees(np.arccos(np.clip(float(cos.mean()), -1.0, 1.0))))
    return (float(angles.max()), average)

def _skewness(points, faces, face_centres, face_areas, cell_centres, owner, neighbour):
    n_internal = len(neighbour)
    skew = np.zeros(len(faces), dtype=float)
    if n_internal:
        fc = face_centres[:n_internal]
        fa = face_areas[:n_internal]
        own_c = cell_centres[owner[:n_internal]]
        nei_c = cell_centres[neighbour]
        cpf = fc - own_c
        d = nei_c - own_c
        num = np.einsum('ij,ij->i', fa, cpf)
        den = np.einsum('ij,ij->i', fa, d) + ROOTVSMALL
        sv = cpf - (num / den)[:, None] * d
        mag_sv = np.linalg.norm(sv, axis=1)
        sv_hat = sv / (mag_sv + ROOTVSMALL)[:, None]
        fd = 0.2 * np.linalg.norm(d, axis=1) + ROOTVSMALL
        rel = points[faces[:n_internal]] - fc[:, None, :]
        fd = np.maximum(fd, np.abs(np.einsum('fkj,fj->fk', rel, sv_hat)).max(axis=1))
        skew[:n_internal] = mag_sv / fd
    if len(faces) > n_internal:
        fc = face_centres[n_internal:]
        fa = face_areas[n_internal:]
        own_c = cell_centres[owner[n_internal:]]
        cpf = fc - own_c
        mag_fa = np.linalg.norm(fa, axis=1)
        normal = fa / (mag_fa + ROOTVSMALL)[:, None]
        d = normal * np.einsum('ij,ij->i', normal, cpf)[:, None]
        num = np.einsum('ij,ij->i', fa, cpf)
        den = np.einsum('ij,ij->i', fa, d) + ROOTVSMALL
        sv = cpf - (num / den)[:, None] * d
        mag_sv = np.linalg.norm(sv, axis=1)
        sv_hat = sv / (mag_sv + ROOTVSMALL)[:, None]
        fd = 0.4 * np.linalg.norm(d, axis=1) + ROOTVSMALL
        rel = points[faces[n_internal:]] - fc[:, None, :]
        fd = np.maximum(fd, np.abs(np.einsum('fkj,fj->fk', rel, sv_hat)).max(axis=1))
        skew[n_internal:] = mag_sv / fd
    return skew

def _cell_determinant(face_areas, owner, neighbour, n_cells, mesh_dims):
    dims = np.asarray(mesh_dims, dtype=np.int64).reshape(3)
    n_dims = int(np.count_nonzero(dims == 1))
    if n_dims == 1:
        return np.ones(n_cells, dtype=float)
    if n_dims == 0:
        raise ValueError('mesh_dims needs at least one non-zero direction')
    n_internal = len(neighbour)
    if n_internal == 0:
        return np.zeros(n_cells, dtype=float)
    fa = face_areas[:n_internal]
    own = owner[:n_internal]
    nei = neighbour
    mag = np.linalg.norm(fa, axis=1)
    count = np.bincount(own, minlength=n_cells).astype(float)
    count += np.bincount(nei, minlength=n_cells)
    area_sum = np.bincount(own, weights=mag, minlength=n_cells)
    area_sum += np.bincount(nei, weights=mag, minlength=n_cells)
    avg = np.zeros(n_cells, dtype=float)
    nz = (count > 0) & (area_sum >= ROOTVSMALL)
    avg[nz] = area_sum[nz] / count[nz]
    tensor = np.zeros((n_cells, 3, 3), dtype=float)
    for i in range(3):
        for j in range(i, 3):
            wi = fa[:, i] / (avg[own] + ROOTVSMALL)
            wj = fa[:, j] / (avg[own] + ROOTVSMALL)
            nv = np.bincount(own, weights=wi * wj, minlength=n_cells)
            wi = fa[:, i] / (avg[nei] + ROOTVSMALL)
            wj = fa[:, j] / (avg[nei] + ROOTVSMALL)
            nv += np.bincount(nei, weights=wi * wj, minlength=n_cells)
            tensor[:, i, j] = nv
            tensor[:, j, i] = nv
    if n_dims == 2:
        missing = int(np.flatnonzero(dims == 0)[0])
        tensor[:, missing, missing] = 1.0
    det = np.abs(np.linalg.det(tensor)) / 8.0
    det[~nz] = 0.0
    return det

def _cell_aspect_openness(face_areas, owner, neighbour, n_cells, cell_volumes, mesh_dims):
    dims = np.asarray(mesh_dims, dtype=np.int64).reshape(3)
    active = dims == 1
    n_dims = int(np.count_nonzero(active))
    n_nei = len(neighbour)
    closed = np.zeros((n_cells, 3), dtype=float)
    sum_mag = np.zeros((n_cells, 3), dtype=float)
    for d in range(3):
        closed[:, d] = np.bincount(owner, weights=face_areas[:, d], minlength=n_cells)
        sum_mag[:, d] = np.bincount(owner, weights=np.abs(face_areas[:, d]), minlength=n_cells)
        if n_nei:
            closed[:, d] -= np.bincount(neighbour, weights=face_areas[:n_nei, d], minlength=n_cells)
            sum_mag[:, d] += np.bincount(neighbour, weights=np.abs(face_areas[:n_nei, d]), minlength=n_cells)
    openness = np.max(np.abs(closed) / (sum_mag + ROOTVSMALL), axis=1)
    if n_dims:
        min_cmpt = np.min(sum_mag[:, active], axis=1)
        max_cmpt = np.max(sum_mag[:, active], axis=1)
        aspect = max_cmpt / (min_cmpt + ROOTVSMALL)
    else:
        aspect = np.ones(n_cells, dtype=float)
    if n_dims == 3:
        vol = np.maximum(ROOTVSMALL, cell_volumes)
        hyd = 1.0 / 6.0 * sum_mag.sum(axis=1) / np.power(vol, 2.0 / 3.0)
        aspect = np.maximum(aspect, hyd)
    return (aspect, openness)

def _face_flatness(points, faces, face_centres, face_areas):
    pts = points[faces]
    nxt = np.roll(pts, -1, axis=1)
    tri_n = 0.5 * np.cross(nxt - pts, face_centres[:, None, :] - pts)
    sum_a = np.linalg.norm(tri_n, axis=2).sum(axis=1)
    mag_a = np.linalg.norm(face_areas, axis=1)
    flat = mag_a / (sum_a + ROOTVSMALL)
    warp = np.zeros(len(faces), dtype=float)
    good = mag_a > ROOTVSMALL
    if np.any(good):
        unit = face_areas[good] / mag_a[good, None]
        rel = pts[good] - face_centres[good, None, :]
        warp[good] = np.abs(np.einsum('fkj,fj->fk', rel, unit)).max(axis=1)
    return (flat, warp)

def _adjacent_volume_ratio(cell_volumes, neighbour, owner):
    n_internal = len(neighbour)
    if n_internal == 0:
        return (1.0, 1.0)
    vo = cell_volumes[owner[:n_internal]]
    vn = cell_volumes[neighbour]
    ratio = np.minimum(vo, vn) / (np.maximum(vo, vn) + VSMALL)
    return (float(ratio.min()), float(ratio.mean()))

def _evaluate_gates(metrics, gates):
    failed = []
    for (name, rule) in gates.items():
        field = rule.get('metric', name)
        if field not in metrics:
            raise KeyError(f'limit {name} references a missing metric {field}')
        value = float(metrics[field])
        limit = float(rule['limit'])
        op = rule.get('op', '<=')
        if op == '<=':
            bad = not value <= limit
        elif op == '<':
            bad = not value < limit
        elif op == '>=':
            bad = not value >= limit
        elif op == '>':
            bad = not value > limit
        elif op == '==':
            bad = not value == limit
        elif op == '!=':
            bad = not value != limit
        else:
            raise ValueError(f'limit {name}  has an invalid op: {op}')
        if bad:
            failed.append({'gate': name, 'metric': field, 'value': value, 'limit': limit, 'op': op, 'severity': rule.get('severity', 'error'), 'source': rule.get('source', '')})
    return failed

def _metrics_from_oriented_faces(points, faces, owner, neighbour, n_cells, face_centres, face_areas, signed_cell_volume, wrongly_oriented_face_count, mesh_dims):
    n_internal = len(neighbour)
    (cell_centres, cell_volumes) = _cell_centres_volumes(points, face_centres, face_areas, owner, neighbour, n_cells)
    (nonorth_max, nonorth_avg) = _non_orthogonality(cell_centres, face_areas, owner, neighbour)
    skew = _skewness(points, faces, face_centres, face_areas, cell_centres, owner, neighbour)
    det = _cell_determinant(face_areas, owner, neighbour, n_cells, mesh_dims)
    (aspect, openness) = _cell_aspect_openness(face_areas, owner, neighbour, n_cells, cell_volumes, mesh_dims)
    (vol_ratio_min, vol_ratio_avg) = _adjacent_volume_ratio(cell_volumes, neighbour, owner)
    (flat, warp) = _face_flatness(points, faces, face_centres, face_areas)
    mag_area = np.linalg.norm(face_areas, axis=1)
    metrics = {'n_points': int(len(points)), 'n_cells': int(n_cells), 'n_faces': int(len(faces)), 'n_internal_faces': int(n_internal), 'n_boundary_faces': int(len(faces) - n_internal), 'non_orthogonality_max_deg': nonorth_max, 'non_orthogonality_avg_deg': nonorth_avg, 'skewness_max': float(skew.max()) if len(skew) else 0.0, 'skewness_avg': float(skew.mean()) if len(skew) else 0.0, 'cell_determinant_min': float(det.min()) if len(det) else 0.0, 'cell_determinant_avg': float(det.mean()) if len(det) else 0.0, 'aspect_ratio_max': float(aspect.max()) if len(aspect) else 0.0, 'aspect_ratio_avg': float(aspect.mean()) if len(aspect) else 0.0, 'adjacent_volume_ratio_min': vol_ratio_min, 'adjacent_volume_ratio_avg': vol_ratio_avg, 'face_flatness_min': float(flat.min()) if len(flat) else 1.0, 'face_flatness_avg': float(flat.mean()) if len(flat) else 1.0, 'face_non_planarity_max': float(max(0.0, 1.0 - float(flat.min()))) if len(flat) else 0.0, 'face_warpage_max_m': float(warp.max()) if len(warp) else 0.0, 'max_cell_openness': float(openness.max()) if len(openness) else 0.0, 'negative_volume_count': int(np.count_nonzero(signed_cell_volume < 0.0)), 'zero_volume_count': int(np.count_nonzero(signed_cell_volume == 0.0)), 'nonpositive_volume_count': int(np.count_nonzero(signed_cell_volume <= 0.0)), 'min_signed_cell_volume': float(signed_cell_volume.min()) if len(signed_cell_volume) else 0.0, 'min_cell_volume': float(cell_volumes.min()) if len(cell_volumes) else 0.0, 'max_cell_volume': float(cell_volumes.max()) if len(cell_volumes) else 0.0, 'total_cell_volume': float(cell_volumes.sum()) if len(cell_volumes) else 0.0, 'wrongly_oriented_face_count': int(wrongly_oriented_face_count), 'zero_area_face_count': int(np.count_nonzero(mag_area <= VSMALL))}
    return metrics

def _explicit_quality(points, hexes, faces, owner, neighbour, mesh_dims, gates):
    f = np.asarray(faces, dtype=np.int64)
    own = np.asarray(owner, dtype=np.int64).reshape(-1)
    nei = np.asarray(neighbour, dtype=np.int64).reshape(-1)
    if f.ndim != 2 or f.shape[1] < 3:
        raise ValueError(f'faces must be (F,k), got {f.shape}')
    if len(own) != len(f):
        raise ValueError('owner length must equal the faces row count')
    if len(nei) > len(f):
        raise ValueError('neighbour length must not exceed the faces row count')
    n_cells = len(hexes)
    if len(own) and (own.min() < 0 or own.max() >= n_cells):
        raise ValueError('owner contains an out-of-range cell id')
    if len(nei) and (nei.min() < 0 or nei.max() >= n_cells):
        raise ValueError('neighbour contains an out-of-range cell id')
    (fc, fa, _) = _face_geometry(points, f)
    approx = np.asarray(points, dtype=float)[hexes].mean(axis=1)
    n_internal = len(nei)
    work_area = fa.copy()
    wrong = 0
    oriented = f.copy()
    if n_internal:
        d = approx[nei] - approx[own[:n_internal]]
        flip = np.einsum('ij,ij->i', fa[:n_internal], d) < 0.0
        wrong += int(np.count_nonzero(flip))
        work_area[:n_internal][flip] *= -1.0
        oriented[:n_internal][flip] = oriented[:n_internal][flip][:, ::-1]
    if len(f) > n_internal:
        d = fc[n_internal:] - approx[own[n_internal:]]
        flip = np.einsum('ij,ij->i', fa[n_internal:], d) < 0.0
        wrong += int(np.count_nonzero(flip))
        work_area[n_internal:][flip] *= -1.0
        oriented[n_internal:][flip] = oriented[n_internal:][flip][:, ::-1]
    signed = _hex_signed_volume(points, hexes)
    metrics = _metrics_from_oriented_faces(points, oriented, own, nei, n_cells, fc, work_area, signed, wrong, mesh_dims)
    return {'metrics': metrics, 'failed_list': _evaluate_gates(metrics, gates)}

def mesh_quality(points, hexes=None, *, faces=None, owner=None, neighbour=None, boundary_faces=None, gates=None, mesh_dims=(1, 1, 1)):
    if hexes is None:
        if not hasattr(points, 'nodes'):
            raise TypeError('hexes when omitted, the, points must be a nodes/hex mesh object carrying attributes')
        mesh = points
        p = np.asarray(mesh.nodes, dtype=float)
        h = getattr(mesh, 'hex', None)
        if h is None:
            h = getattr(mesh, 'hexes', None)
        if h is None:
            raise TypeError('mesh object is missing hex/hexes attribute')
        h = np.asarray(h, dtype=np.int64)
        if boundary_faces is None:
            boundary_faces = getattr(mesh, 'quads', None)
        if faces is None:
            obj_faces = getattr(mesh, 'faces', None)
            obj_owner = getattr(mesh, 'owner', None)
            obj_neighbour = getattr(mesh, 'neighbour', None)
            if obj_faces is not None and obj_owner is not None and (obj_neighbour is not None):
                faces = obj_faces
                if owner is None:
                    owner = obj_owner
                if neighbour is None:
                    neighbour = obj_neighbour
    else:
        (p, h) = _as_points_hexes(points, hexes)
    rule_dict = GATES if gates is None else dict(GATES, **gates)
    if faces is not None:
        if owner is None or neighbour is None:
            raise ValueError('explicit faces mode must also provide owner and neighbour')
        return _explicit_quality(p, h, faces, owner, neighbour, mesh_dims, rule_dict)
    derived = derive_hex_faces(p, h, boundary_faces=boundary_faces)
    f = derived['faces']
    own = derived['owner']
    nei = derived['neighbour']
    (fc, fa, _) = _face_geometry(p, f)
    signed = _hex_signed_volume(p, h)
    metrics = _metrics_from_oriented_faces(p, f, own, nei, len(h), fc, fa, signed, derived['wrongly_oriented_face_count'], mesh_dims)
    return {'metrics': metrics, 'failed_list': _evaluate_gates(metrics, rule_dict)}

def _adjacent_growth_ratio(nodes: np.ndarray) -> float:
    spacing = np.diff(np.asarray(nodes, dtype=float))
    if spacing.size < 2:
        return 1.0
    if np.any(spacing <= 0.0) or not np.all(np.isfinite(spacing)):
        return float('inf')
    ratio = spacing[1:] / spacing[:-1]
    return float(max(np.max(ratio), np.max(1.0 / ratio)))

def _cluster_axis(n: int, *, strength: float=1.0, growth_max: float=1.3, first_spacing: float | None=None, length: float=1.0, one_sided: bool=False) -> np.ndarray:
    n = int(n)
    if n < 2:
        raise ValueError('n must >= 2')
    if n == 2:
        return np.array([0.0, float(length)], dtype=float)
    length = float(length)
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError('length must be a finite positive number')
    strength = float(np.clip(float(strength), 0.0, 1.0))
    growth = float(growth_max)
    if not np.isfinite(growth) or growth < 1.0:
        raise ValueError('growth_max must be finite and >= 1 number')
    u = np.linspace(0.0, 1.0, n)
    if one_sided:
        law = 1.0 - np.cos(0.5 * np.pi * u)
    else:
        law = 0.5 * (1.0 - np.cos(np.pi * u))

    def nodes_at(weight: float) -> np.ndarray:
        x = (1.0 - weight) * u + weight * law
        (x[0], x[-1]) = (0.0, 1.0)
        return length * x

    def feasible(weight: float) -> bool:
        return _adjacent_growth_ratio(nodes_at(weight)) <= growth * (1.0 + 2e-13)
    (lo, hi) = (0.0, 1.0)
    if feasible(hi):
        hi_cap = hi
    else:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if feasible(mid):
                lo = mid
            else:
                hi = mid
        hi_cap = lo
    weight = strength * hi_cap
    if first_spacing is not None:
        target = float(first_spacing)
        if not np.isfinite(target) or target <= 0.0:
            raise ValueError('first_spacing must be a finite positive number')
        target = min(target, 0.499 * length)
        if _adjacent_growth_ratio(nodes_at(0.0)) <= growth:
            if target >= length / float(n - 1) * (1.0 - 1e-12):
                return nodes_at(0.0)
        (w_lo, w_hi) = (0.0, hi_cap)
        if nodes_at(w_hi)[1] - nodes_at(w_hi)[0] > target:
            weight = w_hi
        else:
            for _ in range(60):
                mid = 0.5 * (w_lo + w_hi)
                d_mid = nodes_at(mid)[1] - nodes_at(mid)[0]
                if d_mid > target:
                    w_lo = mid
                else:
                    w_hi = mid
            weight = w_hi
    return nodes_at(weight)

@dataclass
class MeshSpec:
    n_m: int = 96
    n_span: int = 32
    n_pitch: int = 40
    n_cap: int = 6
    n_ext_in: int = 10
    n_ext_out: int = 8
    ext_in: float | None = None
    ext_out: float | None = None
    wall_span: float = 1.0
    y_plus_target: float | None = 50.0
    growth_max: float = 1.3
    first_layer_m: float | None = None
    le_te_cluster: float = 1.0
    blade_cluster: float = 0.0
    smooth_iters: int = 4
    ext_even_split: bool = True
    wall_layer_mode: str = 'off'
    wall_layer_hub: int = 3
    wall_layer_shroud: int = 3
    wall_layer_growth: float = 1.2
    wall_layer_h1_m: float | None = None
    wall_layer_max_thickness_frac: float = 0.35
    wall_layer_smooth_iters: int = 3
    interior_smooth: str = 'off'
    interior_smooth_iters: int = 80
    interior_smooth_omega: float = 0.6
    interior_smooth_source_gain: float = 0.05
    interior_smooth_decay_rate: float = 0.4
    interior_smooth_clip_frac: float = 0.25
    interior_smooth_tol_m: float = 1e-09
    ogrid_hgrid: bool = False
    ogrid_layers: int = 3
    ogrid_growth: float = 1.2
    ogrid_taper_stations: int = 5

    def first_layer_height(self, U_ref: float, L_ref: float, nu: float, rho: float=1.0, cf_correlation: str='schlichting') -> float | None:
        if self.first_layer_m is not None:
            value = float(self.first_layer_m)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError('first_layer_m must be a finite positive number')
            return value
        if self.y_plus_target is None:
            return None
        return first_cell_height(float(self.y_plus_target), U_ref, L_ref, nu, rho=rho, cf_correlation=cf_correlation)

    def report(self) -> dict:
        return dict(n_m=self.n_m, n_span=self.n_span, n_pitch=self.n_pitch, n_cap=self.n_cap, n_ext_in=self.n_ext_in, n_ext_out=self.n_ext_out, wall_span=self.wall_span, ext_in=self.ext_in, ext_out=self.ext_out, y_plus_target=self.y_plus_target, growth_max=self.growth_max, first_layer_m=self.first_layer_m, le_te_cluster=self.le_te_cluster, blade_cluster=self.blade_cluster, smooth_iters=self.smooth_iters, ext_even_split=bool(self.ext_even_split), wall_layer_mode=self.wall_layer_mode, wall_layer_hub=self.wall_layer_hub, wall_layer_shroud=self.wall_layer_shroud, wall_layer_growth=self.wall_layer_growth, wall_layer_h1_m=self.wall_layer_h1_m, wall_layer_max_thickness_frac=self.wall_layer_max_thickness_frac, wall_layer_smooth_iters=self.wall_layer_smooth_iters, interior_smooth=self.interior_smooth, interior_smooth_iters=self.interior_smooth_iters, interior_smooth_omega=self.interior_smooth_omega, interior_smooth_source_gain=self.interior_smooth_source_gain, interior_smooth_decay_rate=self.interior_smooth_decay_rate, interior_smooth_clip_frac=self.interior_smooth_clip_frac, interior_smooth_tol_m=self.interior_smooth_tol_m, ogrid_hgrid=bool(self.ogrid_hgrid), ogrid_layers=self.ogrid_layers, ogrid_growth=self.ogrid_growth, ogrid_taper_stations=self.ogrid_taper_stations)

@dataclass
class Passage:
    r: np.ndarray
    z: np.ndarray
    beta: np.ndarray
    thick: np.ndarray
    theta: np.ndarray
    hh: np.ndarray
    ms: np.ndarray
    is_blade: np.ndarray
    i_le: int = 0
    i_te: int = -1
    j0: int = 0
    j1: int = -1
    dtheta: float = 0.0
    n_blades: int = 1
    hc: np.ndarray = None
    hc_split: list = field(default_factory=list)
    j_cut: list = field(default_factory=list)
    split: int = 0
    k_split: float = 0.8
    m_cut: list = field(default_factory=list)
    mfrac: np.ndarray = field(default=None)
    spec: MeshSpec = field(default_factory=MeshSpec)
    meta: dict = field(default_factory=dict)

    @property
    def ns(self) -> int:
        return self.r.shape[0]

    @property
    def nm(self) -> int:
        return self.r.shape[1]

    def point(self, i: int, j: int, psi) -> np.ndarray:
        psi = np.asarray(psi, float)
        r = self.r[i, j]
        th = self.theta[i, j] + psi
        return np.stack([r * np.cos(th), r * np.sin(th), np.broadcast_to(self.z[i, j], th.shape)], -1)

    def patches(self) -> dict[str, np.ndarray]:
        P: dict[str, np.ndarray] = {}
        (ns, dth) = (self.ns, self.dtheta)
        (K, Kc) = (self.spec.n_pitch, self.spec.n_cap)
        (j0, j1) = (self.j0, self.j1)
        nlast = self.nm - 1

        def wall_psi(i, j, k=K):
            return np.linspace(self.hc[i, j], dth, k + 1)

        def outer_psi(i, j):
            return np.linspace(0.0, self.hc[i, j], Kc + 1)

        def slice_psi(i, js, psi_fn):
            return np.stack([self.point(i, j, psi_fn(i, j)) for j in js])
        up = list(range(0, j0 + 1))
        ch = list(range(j0, j1 + 1))
        dn = list(range(j1, self.nm))
        for (tag, i) in (('hub', 0), ('shroud', ns - 1)):
            P[f'{tag}_a'] = slice_psi(i, up, lambda ii, j: outer_psi(ii, j))
            P[f'{tag}_b'] = slice_psi(i, up, lambda ii, j: wall_psi(ii, j))
            P[f'{tag}_c'] = slice_psi(i, ch, lambda ii, j: wall_psi(ii, j))
            P[f'{tag}_d'] = slice_psi(i, dn, lambda ii, j: outer_psi(ii, j))
            P[f'{tag}_e'] = slice_psi(i, dn, lambda ii, j: wall_psi(ii, j))
        P['blade_ps'] = np.stack([[self.point(i, j, self.hc[i, j]) for j in ch] for i in range(ns)])
        P['blade_ss'] = np.stack([[self.point(i, j, dth) for j in ch] for i in range(ns)])

        def cap(j):
            out = np.empty((ns, Kc + 1, 3))
            for i in range(ns):
                ps = outer_psi(i, j)
                for (k, p) in enumerate(ps):
                    out[i, k] = self.point(i, j, p)
            return out
        P['blade_le'] = cap(j0)
        P['blade_te'] = cap(j1)

        def face(j):
            a = np.stack([self.point(i, j, outer_psi(i, j)) for i in range(ns)])
            b = np.stack([self.point(i, j, wall_psi(i, j)) for i in range(ns)])
            return (a, b)
        (P['inlet_a'], P['inlet_b']) = face(0)
        (P['outlet_a'], P['outlet_b']) = face(nlast)
        for (tag, psi) in (('periodic_a', 0.0), ('periodic_b', dth)):
            P[f'{tag}_in'] = np.stack([[self.point(i, j, psi) for j in up] for i in range(ns)])
            P[f'{tag}_out'] = np.stack([[self.point(i, j, psi) for j in dn] for i in range(ns)])
        return P

    def summary(self) -> dict:
        return dict(n_blades=self.n_blades, pitch_deg=math.degrees(self.dtheta), channels_m=list(np.round(self.ms[[0, self.j0, self.j1, -1]], 5)), chord_m=float(self.ms[self.j1] - self.ms[self.j0]), theta_wrap_deg=float(math.degrees(self.theta[0, self.j1] - self.theta[0, self.j0])), theta_target_deg=self.meta.get('theta_target_deg'), theta_wrap_raw_deg=self.meta.get('theta_wrap_raw_deg'), wrap_spread_deg=self.meta.get('wrap_spread_deg'), beta_3d_vs_beta_deg=self.meta.get('beta_3d_vs_beta_deg'), thickness_mm=[float(1000.0 * self.thick[:, self.j0].max()), float(1000.0 * self.thick[:, self.j1].max())], n_m=self.nm, n_span=self.ns, n_pitch=int(self.spec.n_pitch))

def passage_build(case, spec: MeshSpec | None=None, verbose: bool=False) -> Passage:
    spec = spec or MeshSpec()
    inp = case.input()
    ch = inp.channel()
    bl = inp.blade(ch)
    theta_deg = getattr(inp, 'theta_deg', None)
    nq = int(max(spec.n_m, 8))
    (q_r, q_z) = ch.quasi_orthogonals(nq, n_nodes=49)
    hub_poly = np.stack([ch.r_hub, ch.z_hub], 1)
    shr_poly = np.stack([ch.r_shroud, ch.z_shroud], 1)

    def _d(poly, p):
        return float(np.min(np.linalg.norm(poly - p, axis=1)))
    flipped = sum((_d(hub_poly, [q_r[j, 0], q_z[j, 0]]) > _d(shr_poly, [q_r[j, 0], q_z[j, 0]]) for j in range(nq)))
    if flipped > nq // 2:
        (q_r, q_z) = (q_r[:, ::-1].copy(), q_z[:, ::-1].copy())
    span_flipped = bool(flipped > nq // 2)
    b_in_est = float(np.mean(np.hypot(q_r[:, -1] - q_r[:, 0], q_z[:, -1] - q_z[:, 0])))
    r_in_est = float(np.mean(q_r[:, 0]))
    area_in_est = max(2.0 * math.pi * r_in_est * b_in_est, 1e-14)
    U_ref_est = max(abs(float(getattr(inp, 'q_m3s', 0.0))) / area_in_est, 1e-06)
    try:
        first_layer = spec.first_layer_height(U_ref_est, b_in_est, float(getattr(inp, 'nu', 1.5e-06)), rho=float(getattr(inp, 'rho', 1.0)))
    except (ValueError, TypeError):
        first_layer = None
    chord_len_est = float(np.mean([np.sum(np.hypot(np.diff(q_r[:, k]), np.diff(q_z[:, k]))) for k in range(min(q_r.shape[1], 9))]))
    chord_len_est = max(chord_len_est, 1e-12)
    span_len_est = max(b_in_est, 1e-12)
    u_chord = _cluster_axis(nq, strength=float(spec.le_te_cluster), growth_max=spec.growth_max, first_spacing=None if first_layer is None else first_layer / chord_len_est)
    (q_r_uniform, q_z_uniform) = (q_r.copy(), q_z.copy())
    q_index = u_chord * float(nq - 1)
    for k in range(q_r.shape[1]):
        q_r[:, k] = np.interp(q_index, np.arange(nq), q_r_uniform[:, k])
        q_z[:, k] = np.interp(q_index, np.arange(nq), q_z_uniform[:, k])
    ns = int(max(spec.n_span, 3))
    span_strength = float(np.clip(abs(float(spec.wall_span)), 0.0, 1.0))
    fr = _cluster_axis(ns, strength=span_strength, growth_max=spec.growth_max, first_spacing=None if first_layer is None else first_layer / span_len_est)
    r0 = np.empty((ns, nq))
    z0 = np.empty((ns, nq))
    for j in range(nq):
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(q_r[j]), np.diff(q_z[j])))])
        r0[:, j] = np.interp(fr * s[-1], s, q_r[j])
        z0[:, j] = np.interp(fr * s[-1], s, q_z[j])
    s_orig = np.array([np.sum(np.hypot(np.diff(r0[i]), np.diff(z0[i]))) for i in range(ns)])
    L = float(s_orig.mean())
    mfrac0 = np.array([np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(r0[i]), np.diff(z0[i])))]) / s_orig[i] for i in range(ns)])
    (nb_nq, nb_ns) = bl.beta.shape
    ss_bl = np.linspace(0.0, 1.0, nb_nq)
    le_frac_raw = getattr(case, 'le_frac', None)
    if le_frac_raw is None:
        le_frac_raw = getattr(inp, 'le_frac', 0.0)
    le_frac_val = float(np.clip(float(le_frac_raw or 0.0), 0.0, 0.8))
    m_mid0 = mfrac0[ns // 2]
    j_le0 = int(np.argmax(m_mid0 >= le_frac_val - 1e-09)) if le_frac_val > 1e-06 else 0
    j_le0 = min(max(j_le0, 0), max(nq - 4, 0))
    ib = nb_ns - 1 - np.arange(ns) if span_flipped else np.arange(ns)
    ib = np.clip(ib, 0, nb_ns - 1)
    beta0 = np.empty((ns, nq))
    thick0 = np.zeros((ns, nq))
    for i in range(ns):
        mf_blade = mfrac0[i, j_le0:]
        span_mf = float(mf_blade[-1] - mf_blade[0])
        u_bl = (mf_blade - mf_blade[0]) / span_mf if span_mf > 1e-12 else mf_blade * 0.0
        beta0[i, j_le0:] = np.interp(u_bl, ss_bl, bl.beta[:, ib[i]])
        thick0[i, j_le0:] = np.interp(u_bl, ss_bl, bl.thick[:, ib[i]])
        if j_le0 > 0:
            beta0[i, :j_le0] = beta0[i, j_le0]

    def _chord_height(dr, dz):
        return float(np.mean(np.hypot(dr, dz)))
    b_in = _chord_height(r0[-1, 0] - r0[0, 0], z0[-1, 0] - z0[0, 0])
    b_out = _chord_height(r0[-1, -1] - r0[0, -1], z0[-1, -1] - z0[0, -1])
    dm = L / max(nq - 1, 1)
    lin = float(spec.ext_in if spec.ext_in is not None else 2.0 * max(b_in, 0.0001))
    lout = float(spec.ext_out if spec.ext_out is not None else 3.5 * max(b_out, 0.0001))
    (lin, lout) = (max(lin, 1.5 * dm), max(lout, 1.5 * dm))
    n_in = int(max(spec.n_ext_in, 1))
    n_out = int(max(spec.n_ext_out, 1))
    if n_in > 1:
        cin = _cluster_axis(n_in, strength=float(spec.le_te_cluster), growth_max=spec.growth_max, first_spacing=None if first_layer is None else first_layer / max(abs(lin - dm), 1e-12), one_sided=True)
        s_in = -lin + (lin - dm) * cin
    else:
        s_in = np.array([-lin])
    if n_out > 1:
        cout = _cluster_axis(n_out, strength=float(spec.le_te_cluster), growth_max=spec.growth_max, first_spacing=None if first_layer is None else first_layer / max(abs(lout - dm), 1e-12), one_sided=True)
        s_out = dm + (lout - dm) * cout
    else:
        s_out = np.array([lout])

    def _tangent(i0_, i1_):
        dr = float(np.mean(r0[:, i1_] - r0[:, i0_]))
        dz = float(np.mean(z0[:, i1_] - z0[:, i0_]))
        nrm = math.hypot(dr, dz) or 1.0
        return (dr / nrm, dz / nrm)
    dz_dir = float(np.mean(z0[:, 0] - z0[:, 1]))
    (tr_in, tz_in) = (0.0, -1.0 if dz_dir <= 0.0 else 1.0)
    (tr_out, tz_out) = _tangent(nq - 2, nq - 1)
    d_in = np.abs(s_in)
    r_in = r0[:, 0][None, :] + tr_in * d_in[:, None]
    z_in = z0[:, 0][None, :] + tz_in * d_in[:, None]
    r_out = r0[:, -1][None, :] + tr_out * s_out[:, None]
    z_out_base = z0[:, -1][None, :] + tz_out * s_out[:, None]
    pinch_frac = 0.2 * (s_out / max(lout, 1e-12))[:, None]
    z_mid_out = 0.5 * (z_out_base[:, :1] + z_out_base[:, -1:])
    z_out = z_mid_out + (1.0 - pinch_frac) * (z_out_base - z_mid_out)
    r = np.concatenate([r_in.T, r0, r_out.T], axis=1)
    z = np.concatenate([z_in.T, z0, z_out.T], axis=1)
    beta = np.concatenate([np.repeat(beta0[:, :1], n_in, 1), beta0, np.repeat(beta0[:, -1:], n_out, 1)], axis=1)
    thick = np.concatenate([np.zeros((ns, n_in)), thick0, np.zeros((ns, n_out))], axis=1)
    mfr = np.concatenate([s_in / L, u_chord, 1.0 + s_out / L])
    ms = mfr * L
    (i0, i1) = (n_in + j_le0, n_in + nq - 1)
    r_bl = r0[:, j_le0:]
    beta_bl = beta0[:, j_le0:]
    inv = 1.0 / np.maximum(r_bl * np.tan(np.clip(beta_bl, 0.001, 1.5)), 1e-09)
    i_mid = int(ns // 2)
    per_span = np.concatenate([np.zeros((ns, 1)), np.cumsum(0.5 * (inv[:, 1:] + inv[:, :-1]) * np.diff(ms[i0:i1 + 1])[None, :], axis=1)], axis=1)
    rate = inv[i_mid, :]
    _vq = 0.5 * (ns - 1)
    _j0 = int(np.clip(np.floor(_vq), 0, ns - 1))
    _j1 = int(np.clip(_j0 + 1, 0, ns - 1))
    _w = float(_vq - _j0)
    r_mid_row = (1.0 - _w) * r_bl[_j0, :] + _w * r_bl[_j1, :]
    _bprof = getattr(inp, 'beta_profile_deg', None)
    if _bprof:
        s_chord = ms[i0:i1 + 1]
        span = float(s_chord[-1] - s_chord[0])
        u_chord = (s_chord - s_chord[0]) / span if span > 1e-12 else s_chord * 0.0
        bp = np.radians(np.interp(u_chord, np.linspace(0.0, 1.0, len(_bprof)), np.asarray(_bprof, float)))
        rate = 1.0 / np.maximum(r_mid_row * np.tan(np.clip(bp, 0.001, 1.5)), 1e-09)
    t2 = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(ms[i0:i1 + 1]))])
    # Wrap is the integral of the prescribed blade angle. It is not a target
    # and must not rescale beta (that was turning 28.22° at the exit into ~12°).
    theta_wrap_raw_deg = float(np.degrees(t2[-1]))
    theta_target_deg = None
    theta = np.zeros_like(r)
    theta[:, :i0] = 0.0
    theta[:, i0:i1 + 1] = t2[None, :]
    theta[:, i1 + 1:] = t2[-1]
    wrap_spread_deg = float(np.degrees(np.ptp(per_span[:, -1] - per_span[:, 0])))
    dth_dm = np.gradient(t2, ms[i0:i1 + 1])[None, :]
    # Store the camber metal angle. beta0 is the prescribed table and, with the
    # span index clamped, was what put 57° on the midspan curve.
    metal = np.arctan(1.0 / np.maximum(r[:, i0:i1 + 1] * dth_dm, 1e-12))
    beta[:, i0:i1 + 1] = metal
    beta[:, :i0] = metal[:, :1]
    beta[:, i1 + 1:] = metal[:, -1:]
    beta_3d = np.degrees(metal)
    dbeta_max = float(np.max(np.abs(np.degrees(beta[:, i0:i1 + 1]) - beta_3d)))
    z_main = int(case.z_main)
    dtheta = TAU / float(z_main)
    split_n = int(getattr(case, 'split', 0) or 0)
    sub_pitch = dtheta / float(split_n + 1)
    hh_raw = thick / np.maximum(2.0 * r, 1e-09)
    hc_max_safe = 0.44 * sub_pitch
    hc_min_cap = np.minimum(np.maximum(0.025 * sub_pitch, 0.00025 / np.maximum(r, 0.001)), 0.18 * sub_pitch)
    hh = np.minimum(hh_raw, 0.5 * hc_max_safe)
    hc = 2.0 * hh
    hc[:, i0:i1 + 1] = np.maximum(hc[:, i0:i1 + 1], hc_min_cap[:, i0:i1 + 1])
    hc[:, :i0] = hc[:, i0:i0 + 1]
    hc[:, i1 + 1:] = hc[:, i1:i1 + 1]
    k_split = float(getattr(case, 'k_split', 0.8))
    m_cut = [float(getattr(case, m, 0.45)) for m in ('m_cut1', 'm_cut2')]
    nm_ = int(hc.shape[1])
    chord_s = float(ms[i1] - ms[i0])
    hc_split: list = []
    j_cut: list = []
    for si in range(split_n):
        mc = m_cut[si] if si < len(m_cut) else 0.6
        jc = int(np.argmin(np.abs(ms[i0:i1 + 1] - (ms[i0] + mc * chord_s)))) + i0
        j_cut.append(int(jc))
        ramp = max(3, int(round(0.1 * (i1 - jc + 1))))
        t = (np.arange(nm_) - jc) / float(ramp)
        w = np.clip(t, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        h = np.minimum(k_split * hc * w[None, :], hc_max_safe)
        h[:, :i0] = 0.0
        h[:, i1 + 1:] = h[:, i1:i1 + 1]
        hc_split.append(h)
    ext_even = bool(getattr(spec, 'ext_even_split', True))
    if ext_even:
        Kc = max(1, int(getattr(spec, 'n_cap', 4)))
        Kq = max(1, int(round(int(getattr(spec, 'n_pitch', 24)) / float(max(split_n + 1, 2)))))
        hc_nom = float(sub_pitch) * Kc / float(Kc + Kq)

        def _ramp(j_from: int, j_to: int, h_from: float, h_to: float) -> np.ndarray:
            n = abs(j_to - j_from) + 1
            t = np.clip(np.arange(n) / float(max(n - 1, 1)), 0.0, 1.0)
            t = t * t * (3.0 - 2.0 * t)
            return h_from + (h_to - h_from) * t
        n_out = int(getattr(spec, 'n_ext_out', 8))
        n_in = int(getattr(spec, 'n_ext_in', 10))
        seg0 = hc[:, i1:i1 + 1].copy()
        hc_tgt_out = np.clip(seg0 * 1.35, 0.04 * sub_pitch, min(hc_nom, 0.25 * sub_pitch))
        hc[:, i1:] = _ramp(i1, nm_ - 1, 0.0, 1.0)[None, :] * (hc_tgt_out - seg0) + seg0
        for si in range(split_n):
            hc_split[si][:, :i0] = 0.0
            seg_sp = hc_split[si][:, i1:i1 + 1].copy()
            hc_tgt_sp = np.clip(seg_sp * 1.35, 0.035 * sub_pitch, min(hc_nom, 0.22 * sub_pitch))
            hc_split[si][:, i1:] = _ramp(i1, nm_ - 1, 0.0, 1.0)[None, :] * (hc_tgt_sp - seg_sp) + seg_sp
        seg1 = hc[:, i0:i0 + 1].copy()
        hc_tgt_in = np.clip(seg1 * 1.35, 0.04 * sub_pitch, min(hc_nom, 0.25 * sub_pitch))
        hc[:, :i0 + 1] = _ramp(0, i0, 1.0, 0.0)[None, :] * (hc_tgt_in - seg1) + seg1
        meta_ext = dict(ext_even_split=True, hc_target_deg=float(np.degrees(float(hc_tgt_out.max()))), hc_te_deg=float(np.degrees(float(hc[:, i1].max()))), n_ext_out=n_out, n_ext_in=n_in)
    else:
        meta_ext = dict(ext_even_split=False)
    p = Passage(r=r, z=z, beta=beta, thick=thick, theta=theta, hh=hh, hc=hc, ms=ms, is_blade=np.zeros(len(ms), bool), j0=i0, j1=i1, dtheta=dtheta, n_blades=z_main, mfrac=mfr, spec=spec, hc_split=hc_split, j_cut=j_cut, split=split_n, k_split=k_split, m_cut=m_cut, meta=dict(L=float(L), lin=float(lin), lout=float(lout), b_in=b_in, b_out=b_out, blade_count=int(bl.count), z_main=z_main, split=int(getattr(case, 'split', 0) or 0), k_split=float(getattr(case, 'k_split', 0.8)), m_cut=[float(getattr(case, m, 0.45)) for m in ('m_cut1', 'm_cut2')], le_frac=le_frac_val, span_flipped=span_flipped, wrap_spread_deg=wrap_spread_deg, beta_3d_vs_beta_deg=dbeta_max, theta_wrap_raw_deg=theta_wrap_raw_deg, theta_target_deg=theta_target_deg, theta_wrap_deg=float(np.degrees(t2[-1])), thick_le_m=float(thick0[:, j_le0].max()), thick_te_m=float(thick0[:, -1].max()), **meta_ext))
    p.is_blade[i0:i1 + 1] = True
    if verbose:
        print('  passage:', p.summary())
    return p
_HEX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))

def hex_volume(V: np.ndarray) -> np.ndarray:
    tot = np.zeros(len(V))
    for f in _HEX_FACES:
        (a, b, c, d) = (V[:, f[0]], V[:, f[1]], V[:, f[2]], V[:, f[3]])
        ac = np.einsum('ij,ij->i', a, np.cross(b, c)) + np.einsum('ij,ij->i', a, np.cross(c, d))
        bd = np.einsum('ij,ij->i', a, np.cross(b, d)) + np.einsum('ij,ij->i', b, np.cross(c, d))
        tot += 0.5 * (ac + bd)
    return tot / 6.0

@dataclass
class HexMesh:
    nodes: np.ndarray
    hex: np.ndarray
    quads: np.ndarray
    marks: np.ndarray
    names: list[str]
    volume: float = 0.0
    meta: dict = field(default_factory=dict)

    def check(self, P: Passage) -> dict:
        vol = hex_volume(self.nodes[self.hex])
        q = self.nodes[self.quads]
        area = 0.5 * np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1)
        from collections import Counter
        cnt: Counter = Counter()
        for (a, b, c, d) in self.quads:
            for e in ((a, b), (b, c), (c, d), (d, a)):
                cnt[tuple(sorted(e))] += 1
        open_edges = sum((1 for (k, n) in cnt.items() if n == 1))
        nonmani = sum((1 for (k, n) in cnt.items() if n > 2))
        out = dict(n_nodes=int(len(self.nodes)), n_hex=int(len(self.hex)), n_boundary_faces=int(len(self.quads)), volume=float(vol.sum()), surface_area=float(area.sum()), min_volume=float(vol.min()), negatives=int((vol <= 0).sum()), open_edges=int(open_edges), nonmanifold_edges=int(nonmani), markers={n: int((self.marks == i + 1).sum()) for (i, n) in enumerate(self.names)})
        out['periodic'] = self._periodic(P)
        return out

    def _periodic(self, P: Passage) -> dict:
        res = {}
        dth = P.dtheta
        from collections import defaultdict
        for side in ('in', 'out'):
            (na, nb) = (f'periodic_a_{side}', f'periodic_b_{side}')
            if na not in self.names or nb not in self.names:
                continue
            qa = self.nodes[self.quads[self.marks == self.names.index(na) + 1]]
            qb = self.nodes[self.quads[self.marks == self.names.index(nb) + 1]]
            if len(qa) == 0 or len(qb) == 0:
                continue
            (ca, cb) = (qa.reshape(-1, 3), qb.reshape(-1, 3))
            (c, s) = (math.cos(dth), math.sin(dth))
            R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            rot = ca @ R.T
            d = _nn_dist(rot, cb)
            res[side] = dict(n=len(ca), max_err_m=float(d.max()), paired=bool(d.max() < 1e-09))
        return res

def _ogrid_hgrid_params(spec: MeshSpec) -> dict | None:
    if not bool(getattr(spec, 'ogrid_hgrid', False)):
        return None
    layers = int(getattr(spec, 'ogrid_layers', 0))
    growth = float(getattr(spec, 'ogrid_growth', 1.0))
    taper = int(getattr(spec, 'ogrid_taper_stations', 0))
    if layers < 1:
        raise ValueError('ogrid_layers must >= 1')
    if not np.isfinite(growth) or growth <= 0.0:
        raise ValueError('ogrid_growth must be a finite positive number')
    if taper < 0:
        raise ValueError('ogrid_taper_stations must not be negative')
    return dict(layers=layers, growth=growth, taper=taper)

def _legacy_core_spec(spec: MeshSpec) -> MeshSpec:
    values = {f.name: getattr(spec, f.name) for f in dc_fields(spec)}
    values['wall_layer_mode'] = 'off'
    values['interior_smooth'] = 'off'
    values['ogrid_hgrid'] = False
    return MeshSpec(**values)

def _ogrid_geo_fractions(layers: int, growth: float) -> np.ndarray:
    steps = np.power(float(growth), np.arange(int(layers), dtype=float))
    cum = np.cumsum(steps)
    return np.concatenate(([0.0], cum / max(float(cum[-1]), 1e-300)))

def _ogrid_key_decode(key: tuple, M: int) -> tuple[int, int, int, int]:
    if len(key) == 3:
        (i, j, p) = (int(v) for v in key)
        (k, r) = divmod(p, int(M))
        return (i, j, k, r)
    if len(key) == 4:
        (i, j, k, r) = (int(v) for v in key)
        return (i, j, k, r)
    raise ValueError(f'unknown node-cache key: {key!r}')

def _ogrid_node_psi(point: np.ndarray, P: Passage, i: int, j: int, k: int, dtheta: float) -> float:
    theta = math.atan2(float(point[1]), float(point[0]))
    return (theta - float(P.theta[i, j]) - int(k) * float(dtheta)) % (2.0 * math.pi)

def _ogrid_point_at(P: Passage, i: int, j: int, k: int, dtheta: float, psi: float) -> np.ndarray:
    theta = float(P.theta[i, j]) + int(k) * float(dtheta) + float(psi)
    r = float(P.r[i, j])
    return np.array((r * math.cos(theta), r * math.sin(theta), float(P.z[i, j])), dtype=float)

def _ogrid_update_band(nodes: np.ndarray, cache: dict, P: Passage, meta: dict, *, r_wall: int, direction: int, layers: int, growth: float, taper: int, j_lo: int, j_hi: int) -> None:
    if int(layers) < 2 or int(j_hi) <= int(j_lo):
        return
    M = int(meta['M'])
    groups: dict[tuple[int, int, int], dict[int, int]] = {}
    for (key, node) in cache.items():
        (i, j, k, r) = _ogrid_key_decode(key, M)
        groups.setdefault((i, j, k), {})[r] = int(node)
    frac = _ogrid_geo_fractions(int(layers), float(growth))
    dtheta = float(P.dtheta)
    direction = 1 if int(direction) > 0 else -1
    r_ref = int(r_wall) + direction * int(layers)
    for ((i, j, k), rmap) in groups.items():
        if j < int(j_lo) or j > int(j_hi):
            continue
        if int(r_wall) not in rmap or r_ref not in rmap:
            continue
        psi_wall = _ogrid_node_psi(nodes[rmap[int(r_wall)]], P, i, j, k, dtheta)
        psi_ref = _ogrid_node_psi(nodes[rmap[r_ref]], P, i, j, k, dtheta)
        dpsi = psi_ref - psi_wall
        if abs(dpsi) < 1e-14 or (dpsi > 0.0) != (direction > 0):
            continue
        if taper > 0 and j - int(j_lo) < taper:
            t = (j - int(j_lo) + 0.5) / float(taper)
            w_j = t * t * (3.0 - 2.0 * t)
        else:
            w_j = 1.0
        if taper > 0 and int(j_hi) - j < taper:
            t = (int(j_hi) - j + 0.5) / float(taper)
            w_j *= t * t * (3.0 - 2.0 * t)
        if w_j <= 0.0:
            continue
        for q in range(1, int(layers)):
            r = int(r_wall) + direction * q
            if r not in rmap:
                continue
            psi_target = psi_wall + dpsi * float(frac[q])
            psi_old = _ogrid_node_psi(nodes[rmap[r]], P, i, j, k, dtheta)
            psi_new = psi_old + w_j * (psi_target - psi_old)
            nodes[rmap[r]] = _ogrid_point_at(P, i, j, k, dtheta, psi_new)

def _ogrid_band_ranges(meta: dict, split: int, layers: int) -> list[tuple[int, int]]:
    K = int(meta.get('K', meta.get('Kq', 0)))
    Kc = int(meta['Kc'])
    if int(split) <= 0:
        return [(Kc, Kc + int(layers))]
    Kq = int(meta.get('Kq', 0))
    if Kq <= 0:
        return []
    lay = min(int(layers), max(1, (Kq - 1) // 2))
    o = [0, Kc, Kc + Kq, 2 * Kc + Kq, 2 * Kc + 2 * Kq, 3 * Kc + 2 * Kq]
    M = o[5] + Kq
    ranges = [(o[1], o[1] + lay), (o[2] - 1 - lay, o[2] - 1), (o[3], o[3] + lay), (o[4] - 1 - lay, o[4] - 1), (o[5], o[5] + lay)]
    return [(int(a), int(b)) for (a, b) in ranges if 0 <= a <= b < M]

def _apply_ogrid_hgrid(mesh: HexMesh, P: Passage, params: dict, split: int) -> HexMesh:
    nodes = np.array(mesh.nodes, dtype=float, copy=True)
    meta = dict(mesh.meta)
    cache = dict(meta.get('node_ijk') or {})
    if not cache:
        raise ValueError('O-grid needs node_ijk node cache')
    K = int(meta.get('K', meta.get('Kq', 0)))
    Kc = int(meta['Kc'])
    M = K + Kc
    if int(split) > 0:
        Kq = int(meta.get('Kq', 0))
        M = 3 * Kc + 3 * Kq if Kq > 0 else M
    meta['M'] = int(M)
    j0 = int(getattr(P, 'j0', 0))
    j1 = int(getattr(P, 'j1', P.nm - 1))
    layers = int(params['layers'])
    growth = float(params['growth'])
    taper = int(params['taper'])
    if int(split) <= 0:
        _ogrid_update_band(nodes, cache, P, meta, r_wall=Kc, direction=+1, layers=layers, growth=growth, taper=taper, j_lo=j0, j_hi=j1)
    else:
        Kq = int(meta.get('Kq', 0))
        lay = min(layers, max(1, (Kq - 1) // 2))
        o = [0, Kc, Kc + Kq, 2 * Kc + Kq, 2 * Kc + 2 * Kq, 3 * Kc + 2 * Kq]
        for (r_wall, direction) in ((o[1], +1), (o[2] - 1, -1), (o[3], +1), (o[4] - 1, -1), (o[5], +1)):
            _ogrid_update_band(nodes, cache, P, meta, r_wall=r_wall, direction=direction, layers=lay, growth=growth, taper=taper, j_lo=j0, j_hi=j1)
    inv = {int(node): key for (key, node) in cache.items()}
    ranges = _ogrid_band_ranges(meta, int(split), layers)

    def _is_o(rs: tuple[int, ...]) -> bool:
        return all((any((a <= r <= b for (a, b) in ranges)) for r in rs))
    o_cells: list[int] = []
    h_cells: list[int] = []
    for (cid, cell) in enumerate(mesh.hex):
        rs = []
        for v in cell:
            key = inv.get(int(v))
            if key is None:
                rs = []
                break
            rs.append(_ogrid_key_decode(key, M)[3])
        if rs and _is_o(tuple(rs)):
            o_cells.append(cid)
        else:
            h_cells.append(cid)
    order = np.asarray(o_cells + h_cells, dtype=np.int64)
    hexa = np.asarray(mesh.hex, dtype=np.int64)
    if len(order) == len(hexa):
        hexa = hexa[order]
    meta['ogrid_hgrid'] = True
    meta['ogrid_blocks'] = {'o_cells': int(len(o_cells)), 'h_cells': int(len(h_cells)), 'o_r_ranges': [[int(a), int(b)] for (a, b) in ranges], 'layers': int(layers), 'growth': float(growth), 'taper_stations': int(taper)}
    volume = float(np.sum(hex_volume(nodes[hexa]))) if len(hexa) else 0.0
    return HexMesh(nodes=nodes, hex=hexa, quads=np.array(mesh.quads, copy=True), marks=np.array(mesh.marks, copy=True), names=list(mesh.names), volume=volume, meta=meta)

def hexmesh_build(P: Passage, spec: MeshSpec | None=None, n_passage: int=1) -> HexMesh:
    spec = spec or P.spec
    ogrid = _ogrid_hgrid_params(spec)
    if ogrid is not None:
        base_spec = _legacy_core_spec(spec)
        if int(getattr(P, 'split', 0) or 0) > 0 and getattr(P, 'hc_split', None):
            base = build_tiers(P, base_spec, n_passage=n_passage)
        else:
            base = _build_one_blade(P, base_spec, n_passage=n_passage)
        return _apply_ogrid_hgrid(base, P, ogrid, split=int(getattr(P, 'split', 0) or 0))
    if int(getattr(P, 'split', 0) or 0) > 0 and getattr(P, 'hc_split', None):
        return build_tiers(P, spec, n_passage=n_passage)
    return _build_one_blade(P, spec, n_passage=n_passage)

def _orient_boundary_quads(nodes: np.ndarray, hexes: np.ndarray, quads: np.ndarray) -> np.ndarray:
    q = np.asarray(quads, dtype=np.int64)
    if q.size == 0:
        return q.reshape((0, 4))
    owners: dict[tuple[int, int, int, int], tuple[int, tuple[int, ...]]] = {}
    duplicate: set[tuple[int, int, int, int]] = set()
    for (cid, cell) in enumerate(np.asarray(hexes, dtype=np.int64)):
        for local in _HEX_FACES:
            outward = tuple((int(cell[k]) for k in local))
            key = tuple(sorted(outward))
            if key in owners:
                duplicate.add(key)
            else:
                owners[key] = (int(cid), outward)
    oriented = np.empty_like(q)
    for (idx, face) in enumerate(q):
        key = tuple(sorted((int(v) for v in face)))
        owner = owners.get(key)
        if owner is None or key in duplicate:
            raise ValueError(f'boundary face {key} no unique owning cell for owner')
        oriented[idx] = owner[1]
    return oriented

def _wall_layer_params(spec: MeshSpec) -> dict | None:
    mode = str(getattr(spec, 'wall_layer_mode', 'off') or 'off').strip().lower()
    if mode in ('off', 'none', 'false', '0', ''):
        return None
    if mode != 'normal_freeze':
        raise ValueError(f'unknown wall_layer_mode: {spec.wall_layer_mode!r}')
    n_hub = int(getattr(spec, 'wall_layer_hub', 0))
    n_shr = int(getattr(spec, 'wall_layer_shroud', 0))
    if n_hub < 0 or n_shr < 0:
        raise ValueError('wall_layer_hub / wall_layer_shroud must not be negative')
    growth = float(getattr(spec, 'wall_layer_growth', 1.2))
    frac = float(getattr(spec, 'wall_layer_max_thickness_frac', 0.35))
    smooth = int(getattr(spec, 'wall_layer_smooth_iters', 3))
    h1 = getattr(spec, 'wall_layer_h1_m', None)
    if h1 is None:
        h1 = getattr(spec, 'first_layer_m', None)
    if h1 is not None:
        h1 = float(h1)
        if not np.isfinite(h1) or h1 <= 0.0:
            raise ValueError('wall_layer_h1_m / first_layer_m must be a finite positive number')
    if not np.isfinite(growth) or growth <= 0.0:
        raise ValueError('wall_layer_growth must be a finite positive number')
    if not np.isfinite(frac) or not 0.0 < frac < 1.0:
        raise ValueError('wall_layer_max_thickness_frac must be in (0, 1) in')
    return dict(h1_m=h1, growth=growth, n_hub=n_hub, n_shr=n_shr, max_thickness_frac=frac, smooth_iters=smooth)

def _normal_freeze_arrays(X: np.ndarray, layer: dict, *, periodic_k: bool=False, periodic_angle: float=0.0) -> tuple[np.ndarray, np.ndarray]:
    h1 = layer['h1_m']
    if h1 is None:
        h1 = float(np.median(np.linalg.norm(X[1] - X[0], axis=-1)))
        if not np.isfinite(h1) or h1 <= 0.0:
            raise ValueError('cannot estimate the first-layer height from the mesh, set wall_layer_h1_m or first_layer_m')
    (X_out, frozen) = build_normal_frozen_layers(np.ascontiguousarray(X.transpose(1, 0, 2, 3)), h1, layer['growth'], layer['n_hub'], layer['n_shr'], max_thickness_frac=layer['max_thickness_frac'], smooth_iters=layer['smooth_iters'], periodic_k=periodic_k, periodic_angle=periodic_angle)
    return (np.ascontiguousarray(X_out.transpose(1, 0, 2, 3)), frozen)

def _interior_smooth_params(spec: MeshSpec) -> dict | None:
    mode = str(getattr(spec, 'interior_smooth', 'off') or 'off').strip().lower()
    if mode in ('off', 'none', 'false', '0', ''):
        return None
    if mode != 'elliptic_ortho':
        raise ValueError(f'unknown interior_smooth: {spec.interior_smooth!r}')
    iters = int(getattr(spec, 'interior_smooth_iters', 80))
    omega = float(getattr(spec, 'interior_smooth_omega', 0.6))
    gain = float(getattr(spec, 'interior_smooth_source_gain', 0.25))
    decay = float(getattr(spec, 'interior_smooth_decay_rate', 0.4))
    clip = float(getattr(spec, 'interior_smooth_clip_frac', 0.25))
    tol = float(getattr(spec, 'interior_smooth_tol_m', 1e-09))
    if iters < 0:
        raise ValueError('interior_smooth_iters must >= 0')
    if not 0.0 < omega <= 1.0:
        raise ValueError('interior_smooth_omega must satisfy 0 < omega <= 1')
    if gain < 0.0 or decay < 0.0 or clip <= 0.0 or (tol < 0.0):
        raise ValueError('interior_smooth source term/limiter/tolerance parameters are invalid')
    return dict(n_iters=iters, omega_sor=omega, source_gain=gain, decay_rate=decay, clip_frac=clip, tol_m=tol)

def _interior_cell_mask(cache: dict, ns: int, nm: int, nk: int, split_tiers: bool) -> np.ndarray:

    def pkey(key: tuple) -> int:
        return int(key[-1]) if not split_tiers else int(key[2]) * nk + int(key[3])
    present = {(int(k[0]), int(k[1]), pkey(k)) for k in cache}
    mask = np.zeros((ns - 1, nm - 1, nk), dtype=bool)
    for span in range(ns - 1):
        for stream in range(nm - 1):
            for p in range(nk):
                nodes8 = ((span, stream, p), (span + 1, stream, p), (span + 1, stream + 1, p), (span, stream + 1, p), (span, stream, p + 1), (span + 1, stream, p + 1), (span + 1, stream + 1, p + 1), (span, stream + 1, p + 1))
                mask[span, stream, p] = all((item in present for item in nodes8))
    return mask

def _interior_smooth_arrays(X: np.ndarray, frozen_mask: np.ndarray, params: dict, *, periodic_angle: float, periodic: bool=True, active_cell_mask: np.ndarray | None=None, spacing_m: float | None=None) -> np.ndarray:
    Xt = np.ascontiguousarray(np.asarray(X, dtype=float).transpose(1, 0, 2, 3))
    ft = np.ascontiguousarray(np.asarray(frozen_mask, dtype=bool).transpose(1, 0, 2))
    if periodic:
        R = _rotation_z(periodic_angle)
        Xt = np.concatenate((Xt, np.einsum('ab,ijb->ija', R, Xt[:, :, 0, :])[:, :, None, :]), axis=2)
        ft = np.concatenate((ft, ft[:, :, :1]), axis=2)
    else:
        R = np.eye(3)
        ft[:, :, 0] = True
        ft[:, :, -1] = True
    active_t = None
    if active_cell_mask is not None:
        active_t = np.ascontiguousarray(np.asarray(active_cell_mask, dtype=bool).transpose(1, 0, 2))
    (smoothed, _history) = elliptic_smooth_with_ortho_source(Xt, ft, R, active_cell_mask=active_t, spacing_m=spacing_m, quality_guard=True, **params)
    return np.ascontiguousarray(smoothed.transpose(1, 0, 2, 3))

def _write_structured_nodes(nodes: np.ndarray, cache: dict, X: np.ndarray, nk: int, *, split_tiers: bool, periodic_angle: float) -> None:
    out_nk = int(X.shape[2])
    (c, s) = (math.cos(float(periodic_angle)), math.sin(float(periodic_angle)))
    for (key, node) in cache.items():
        if split_tiers:
            p = int(key[2]) * nk + int(key[3])
            (i, j) = (int(key[0]), int(key[1]))
        else:
            p = int(key[-1])
            (i, j) = (int(key[0]), int(key[1]))
        if p < out_nk:
            nodes[node] = X[i, j, p, :]
        elif out_nk == nk + 1 and p == nk:
            nodes[node] = X[i, j, nk, :]
        elif p == nk:
            (x, y, z) = X[i, j, 0, :]
            nodes[node] = (c * x - s * y, s * x + c * y, z)
        else:
            raise ValueError(f'structured circumferential index is out of range: p={p}, out_nk={out_nk}')

def _mesh_quality_metrics(mesh: 'HexMesh') -> dict:
    quality = mesh_quality(mesh)
    return quality.get('metrics', quality) if isinstance(quality, dict) else quality

def build_tiers(P: Passage, spec: MeshSpec | None=None, n_passage: int=1) -> HexMesh:
    spec = spec or P.spec
    Kq = max(2, int(round(int(spec.n_pitch) / 3.0)))
    Kc = int(spec.n_cap)
    (ns, nm, j0, j1, dth) = (P.ns, P.nm, P.j0, P.j1, P.dtheta)
    npass = int(max(1, n_passage))
    hs = list(getattr(P, 'hc_split', None) or [])
    jcs = list(getattr(P, 'j_cut', None) or [])
    h1a = hs[0] if len(hs) >= 1 else None
    h2a = hs[1] if len(hs) >= 2 else None
    jc1 = int(jcs[0]) if len(jcs) >= 1 else nm - 1
    jc2 = int(jcs[1]) if len(jcs) >= 2 else nm - 1
    if len(hs) == 1:
        (p1, p2) = (0.5 * dth, 0.75 * dth)
    else:
        (p1, p2) = (dth / 3.0, 2.0 * dth / 3.0)
    o = [0, Kc, Kc + Kq, Kc + Kq + Kc, Kc + Kq + Kc + Kq, Kc + Kq + Kc + Kq + Kc]
    M = o[5] + Kq
    PT = npass * M
    TINY = 1e-14
    blade_strength = float(np.clip(spec.blade_cluster, 0.0, 1.0))
    frac_l1 = _cluster_axis(Kc + 1, strength=blade_strength, growth_max=spec.growth_max)
    frac_s1 = _cluster_axis(Kq + 1, strength=blade_strength, growth_max=spec.growth_max)
    frac_l2 = _cluster_axis(Kc + 1, strength=blade_strength, growth_max=spec.growth_max)
    frac_s2 = _cluster_axis(Kq + 1, strength=blade_strength, growth_max=spec.growth_max)
    frac_l3 = _cluster_axis(Kc + 1, strength=blade_strength, growth_max=spec.growth_max)
    frac_s3 = _cluster_axis(Kq + 1, strength=blade_strength, growth_max=spec.growth_max)

    def hh1(i, j):
        return float(h1a[i, j]) if h1a is not None else 0.0

    def hh2(i, j):
        return float(h2a[i, j]) if h2a is not None else 0.0
    h1s = h1a.max(axis=0) if h1a is not None else np.zeros(nm)
    h2s = h2a.max(axis=0) if h2a is not None else np.zeros(nm)

    def psi_of(i, j, r_):
        (hc, h1, h2) = (float(P.hc[i, j]), hh1(i, j), hh2(i, j))
        if r_ < o[1]:
            t = frac_l1[int(r_) - o[0]]
            base = hc * t
            return base
        if r_ < o[2]:
            t = frac_s1[int(r_) - o[1]]
            base = hc + (p1 - hc) * t
            return base
        if r_ < o[3]:
            t = frac_l2[int(r_) - o[2]]
            base = p1 + h1 * t
            return base
        if r_ < o[4]:
            t = frac_s2[int(r_) - o[3]]
            base = p1 + h1 + (p2 - p1 - h1) * t
            return base
        if r_ < o[5]:
            t = frac_l3[int(r_) - o[4]]
            base = p2 + h2 * t
            return base
        t = frac_s3[int(r_) - o[5]]
        base = p2 + h2 + (dth - p2 - h2) * t
        return base

    def canon(i, j, r_):
        if o[2] <= r_ < o[3] and h1s[j] <= TINY:
            return o[3]
        if o[4] <= r_ < o[5] and h2s[j] <= TINY:
            return o[5]
        return r_
    cache: dict[tuple, int] = {}
    coords: list[tuple[float, float, float]] = []
    KB = [0]

    def nid(i, j, pid):
        pid = int(pid) + KB[0]
        pid = pid % PT if npass > 1 else pid
        (k, r_) = divmod(int(pid), M)
        r_ = canon(i, j, r_)
        key = (int(i), int(j), int(k), int(r_))
        got = cache.get(key)
        if got is None:
            th = P.theta[i, j] + k * dth + psi_of(i, j, r_)
            r = P.r[i, j]
            got = len(coords)
            cache[key] = got
            coords.append((r * math.cos(th), r * math.sin(th), P.z[i, j]))
        return got
    names: list[str] = []

    def nmark(name: str) -> int:
        if name not in names:
            names.append(name)
        return names.index(name) + 1
    hexes: list[list[int]] = []
    faces: list[list[int]] = []
    fm: list[int] = []

    def face(ids, name):
        faces.append(list(ids))
        fm.append(nmark(name))

    def face_j(i, j, pa, pb, name):
        face([nid(i, j, pa), nid(i, j, pb), nid(i + 1, j, pb), nid(i + 1, j, pa)], name)

    def face_i(i, j, pa, pb, name):
        face([nid(i, j, pa), nid(i, j, pb), nid(i, j + 1, pb), nid(i, j + 1, pa)], name)

    def face_psi(i, j, pid, name):
        face([nid(i, j, pid), nid(i, j + 1, pid), nid(i + 1, j + 1, pid), nid(i + 1, j, pid)], name)

    def hexa(i, j, pa, pb, k=None):
        return [nid(i, j, pa), nid(i, j + 1, pa), nid(i + 1, j + 1, pa), nid(i + 1, j, pa), nid(i, j, pb), nid(i, j + 1, pb), nid(i + 1, j + 1, pb), nid(i + 1, j, pb)]
    for k in range(npass):
        KB[0] = k * M
        for (seg, rlo, nq) in (('S1', o[1], o[2] - o[1]), ('S2', o[3], o[4] - o[3]), ('S3', o[5], M - o[5])):
            if nq <= 0:
                continue
            for j in range(nm - 1):
                chord = j0 <= j < j1
                hub = 'hub_b' if j < j0 else 'hub_c' if chord else 'hub_e'
                shr = hub.replace('hub', 'shroud')
                for i in range(ns - 1):
                    for qi in range(nq):
                        if canon(i, j, rlo + qi) == canon(i, j, rlo + qi + 1) and canon(i + 1, j, rlo + qi) == canon(i + 1, j, rlo + qi + 1):
                            continue
                        hexes.append(hexa(i, j, rlo + qi, rlo + qi + 1))
                        face_i(i, j, rlo + qi, rlo + qi + 1, hub)
                        face_i(i + 1, j, rlo + qi, rlo + qi + 1, shr)
                        if j == 0:
                            face_j(i, 0, rlo + qi, rlo + qi + 1, 'inlet_b')
                        if j == nm - 2:
                            face_j(i, nm - 1, rlo + qi, rlo + qi + 1, 'outlet_b')
        for (lo, hi, hname, sname, legend) in ((0, j0, 'hub_a', 'shroud_a', 'periodic_a_in'), (j1, nm - 1, 'hub_d', 'shroud_d', 'periodic_a_out')):
            for j in range(lo, hi):
                for i in range(ns - 1):
                    for qi in range(Kc):
                        hexes.append(hexa(i, j, qi, qi + 1))
                        face_i(i, j, qi, qi + 1, hname)
                        face_i(i + 1, j, qi, qi + 1, sname)
                        if j == 0:
                            face_j(i, 0, qi, qi + 1, 'inlet_a')
                        if j == nm - 2:
                            face_j(i, nm - 1, qi, qi + 1, 'outlet_a')
                    face_psi(i, j, o[0], legend)
        for (sp_idx, r_base, hs_arr, te_name) in ((0, o[2], h1s, 'split1_te'), (1, o[4], h2s, 'split2_te')):
            if len(hs) > sp_idx and hs_arr[j1] > TINY:
                for i in range(ns - 1):
                    for qi in range(Kc):
                        face_j(i, j1, r_base + qi, r_base + qi + 1, te_name)
                for j in range(j1, nm - 1):
                    for i in range(ns - 1):
                        for qi in range(Kc):
                            if canon(i, j, r_base + qi) == canon(i, j, r_base + qi + 1) and canon(i + 1, j, r_base + qi) == canon(i + 1, j, r_base + qi + 1):
                                continue
                            hexes.append(hexa(i, j, r_base + qi, r_base + qi + 1))
                            face_i(i, j, r_base + qi, r_base + qi + 1, 'hub_d')
                            face_i(i + 1, j, r_base + qi, r_base + qi + 1, 'shroud_d')
                            if j == nm - 2:
                                face_j(i, nm - 1, r_base + qi, r_base + qi + 1, 'outlet_a')
        for i in range(ns - 1):
            for qi in range(Kc):
                face_j(i, j0, qi, qi + 1, 'blade_le')
                face_j(i, j1, qi, qi + 1, 'blade_te')
        for j in range(nm - 1):
            chord = j0 <= j < j1
            for i in range(ns - 1):
                if chord:
                    face_psi(i, j, o[1], 'blade_ps')
                    face_psi(i, j, o[2], 'split1_ss')
                    face_psi(i, j, o[3], 'split1_ps')
                    face_psi(i, j, o[4], 'split2_ss')
                    face_psi(i, j, o[5], 'split2_ps')
                face_psi(i, j, M, 'blade_ss' if chord else 'periodic_b_in' if j < j0 else 'periodic_b_out')
    nodes = np.asarray(coords, float)
    layer = _wall_layer_params(spec)
    smooth = _interior_smooth_params(spec)
    X_pre_smooth = None
    if layer is not None or smooth is not None:
        nk = M if npass == 1 else PT
        X = np.empty((ns, nm, nk, 3), dtype=float)
        for i in range(ns):
            for j in range(nm):
                for p in range(nk):
                    (k, r_) = divmod(p, M)
                    rc = canon(i, j, r_)
                    node = cache.get((i, j, k, rc))
                    if node is None:
                        X[i, j, p, :] = P.point(i, j, k * dth + psi_of(i, j, r_))
                    else:
                        X[i, j, p, :] = nodes[node]
        if layer is not None:
            (X, frozen_t) = _normal_freeze_arrays(X, layer, periodic_k=True, periodic_angle=dth if npass == 1 else 0.0)
            frozen = np.ascontiguousarray(frozen_t.transpose(1, 0, 2))
        else:
            frozen = np.zeros((ns, nm, nk), dtype=bool)
            frozen[0, :, :] = True
            frozen[-1, :, :] = True
            frozen[:, 0, :] = True
            frozen[:, -1, :] = True
        if smooth is not None:
            cell_mask = _interior_cell_mask(cache, ns, nm, nk, True)
            spacing = float(np.median(np.linalg.norm(X[1] - X[0], axis=-1)))
            X_pre_smooth = X.copy()
            X = _interior_smooth_arrays(X, frozen, smooth, periodic_angle=dth if npass == 1 else 0.0, periodic=npass == 1, active_cell_mask=cell_mask, spacing_m=spacing)
        _write_structured_nodes(nodes, cache, X, nk, split_tiers=True, periodic_angle=dth if npass == 1 else 0.0)
    hx = np.asarray(hexes, np.int64)
    vol_cells = hex_volume(nodes[hx]) if len(hx) else np.zeros(0)
    flipped = False
    if len(hx) and float(np.sum(vol_cells)) < 0.0:
        hx = hx[:, [0, 3, 2, 1, 4, 7, 6, 5]]
        vol_cells = -vol_cells
        flipped = True
    keyed: dict[tuple, list[int]] = {}
    for (idx, f) in enumerate(faces):
        keyed.setdefault(tuple(sorted(f)), []).append(idx)
    keep = [ks[0] for ks in keyed.values() if len(ks) == 1]
    if keep:
        qd = np.asarray([faces[k] for k in keep], np.int64)
        mk = np.asarray([fm[k] for k in keep], np.int64)
    else:
        qd = np.zeros((0, 4), np.int64)
        mk = np.zeros((0,), np.int64)
    qd = _orient_boundary_quads(nodes, hx, qd)
    vol = float(np.sum(vol_cells)) if len(hx) else 0.0
    meta = dict(Kq=Kq, Kc=Kc, ns=ns, nm=nm, j0=j0, j1=j1, dtheta=dth, split=len(hs), j_cut=list(jcs), flipped=bool(flipped), node_ijk=dict(cache), n_internal_faces=len(faces) - len(keep))
    mesh = HexMesh(nodes=nodes, hex=hx, quads=qd, marks=mk, names=names, volume=vol, meta=meta)
    if X_pre_smooth is not None:
        nodes_base = np.array(coords, dtype=float, copy=True)
        _write_structured_nodes(nodes_base, cache, X_pre_smooth, nk, split_tiers=True, periodic_angle=dth if npass == 1 else 0.0)
        base_quads = _orient_boundary_quads(nodes_base, hx, qd)
        base_vol = float(np.sum(hex_volume(nodes_base[hx]))) if len(hx) else 0.0
        base_mesh = HexMesh(nodes=nodes_base, hex=hx, quads=base_quads, marks=mk, names=names, volume=base_vol, meta=meta)
        metrics_new = _mesh_quality_metrics(mesh)
        metrics_base = _mesh_quality_metrics(base_mesh)
        if int(metrics_new['negative_volume_count']) > int(metrics_base['negative_volume_count']) or int(metrics_new['wrongly_oriented_face_count']) > int(metrics_base['wrongly_oriented_face_count']) or float(metrics_new['non_orthogonality_max_deg']) >= float(metrics_base['non_orthogonality_max_deg']) - 1e-09:
            return base_mesh
    return mesh

def _build_one_blade(P: Passage, spec: MeshSpec | None=None, n_passage: int=1) -> HexMesh:
    spec = spec or P.spec
    (K, Kc) = (int(spec.n_pitch), int(spec.n_cap))
    (ns, nm, j0, j1, dth) = (P.ns, P.nm, P.j0, P.j1, P.dtheta)
    npass = int(max(1, n_passage))
    M = K + Kc
    PT = npass * M
    blade_strength = float(np.clip(spec.blade_cluster, 0.0, 1.0))
    frac_l = _cluster_axis(Kc + 1, strength=blade_strength, growth_max=spec.growth_max)
    frac_r = _cluster_axis(K + 1, strength=blade_strength, growth_max=spec.growth_max)

    def psi_global(i, j, p):
        hc = float(P.hc[i, j])
        if npass > 1:
            p = p % PT
        (k, r_) = divmod(int(p), M)
        if r_ < Kc:
            return k * dth + hc * frac_l[r_]
        return k * dth + hc + (dth - hc) * frac_r[r_ - Kc]

    def pindex(side, q, k):
        loc = Kc + q if side == 'R' else q
        p = k * M + loc
        return p % PT if npass > 1 else p
    cache: dict[tuple, int] = {}
    coords: list[tuple[float, float, float]] = []

    def nid(i, j, side, q, k=0):
        if side == 'L' and q == Kc:
            (side, q) = ('R', 0)
        p = pindex(side, q, k)
        key = (i, j, p)
        got = cache.get(key)
        if got is None:
            th = P.theta[i, j] + psi_global(i, j, p)
            r = P.r[i, j]
            got = len(coords)
            cache[key] = got
            coords.append((r * math.cos(th), r * math.sin(th), P.z[i, j]))
        return got

    def cell(i, j, side, q, k):
        return [nid(i, j, side, q, k), nid(i, j + 1, side, q, k), nid(i + 1, j + 1, side, q, k), nid(i + 1, j, side, q, k), nid(i, j, side, q + 1, k), nid(i, j + 1, side, q + 1, k), nid(i + 1, j + 1, side, q + 1, k), nid(i + 1, j, side, q + 1, k)]
    names: list[str] = []

    def nmark(name: str) -> int:
        if name not in names:
            names.append(name)
        return names.index(name) + 1
    hexes: list[list[int]] = []
    faces: list[list[int]] = []
    fm: list[int] = []

    def face(ids, name):
        faces.append(list(ids))
        fm.append(nmark(name))

    def face_q(i, j, side, q, name, k):
        face([nid(i, j, side, q, k), nid(i, j + 1, side, q, k), nid(i + 1, j + 1, side, q, k), nid(i + 1, j, side, q, k)], name)

    def face_j(i, j, side, q, name, k):
        face([nid(i, j, side, q, k), nid(i, j, side, q + 1, k), nid(i + 1, j, side, q + 1, k), nid(i + 1, j, side, q, k)], name)

    def face_i(i, j, side, q, name, k):
        face([nid(i, j, side, q, k), nid(i, j, side, q + 1, k), nid(i, j + 1, side, q + 1, k), nid(i, j + 1, side, q, k)], name)
    for k in range(npass):
        for j in range(nm - 1):
            chord = j0 <= j < j1
            hub = 'hub_b' if j < j0 else 'hub_c' if chord else 'hub_e'
            shr = hub.replace('hub', 'shroud')
            pb = 'blade_ss' if chord else 'periodic_b_in' if j < j0 else 'periodic_b_out'
            for i in range(ns - 1):
                for q in range(K):
                    hexes.append(cell(i, j, 'R', q, k))
                    face_i(i, j, 'R', q, hub, k)
                    face_i(i + 1, j, 'R', q, shr, k)
                    if j == 0:
                        face_j(i, 0, 'R', q, 'inlet_b', k)
                    if j == nm - 2:
                        face_j(i, nm - 1, 'R', q, 'outlet_b', k)
                face_q(i, j, 'R', K, pb, k)
                if chord:
                    face_q(i, j, 'R', 0, 'blade_ps', k)
        for (lo, hi, hname, sname, legend) in ((0, j0, 'hub_a', 'shroud_a', 'periodic_a_in'), (j1, nm - 1, 'hub_d', 'shroud_d', 'periodic_a_out')):
            cap = 'blade_le' if lo == 0 else 'blade_te'
            capj = j0 if lo == 0 else j1
            for j in range(lo, hi):
                for i in range(ns - 1):
                    for q in range(Kc):
                        hexes.append(cell(i, j, 'L', q, k))
                        face_i(i, j, 'L', q, hname, k)
                        face_i(i + 1, j, 'L', q, sname, k)
                        if j == 0:
                            face_j(i, 0, 'L', q, 'inlet_a', k)
                        if j == nm - 2:
                            face_j(i, nm - 1, 'L', q, 'outlet_a', k)
                    face_q(i, j, 'L', 0, legend, k)
                if lo == 0 and j == j0 - 1 or (lo != 0 and j == j1):
                    for i in range(ns - 1):
                        for q in range(Kc):
                            face_j(i, capj, 'L', q, cap, k)
    nodes = np.asarray(coords, float)
    layer = _wall_layer_params(spec)
    smooth = _interior_smooth_params(spec)
    X_pre_smooth = None
    if layer is not None or smooth is not None:
        nk = M if npass == 1 else PT
        X = np.empty((ns, nm, nk, 3), dtype=float)
        for ((i, j, p), node) in cache.items():
            if p < nk:
                X[i, j, p, :] = nodes[node]
        for i in range(ns):
            for j in range(nm):
                for p in range(nk):
                    if (i, j, p) not in cache:
                        X[i, j, p, :] = P.point(i, j, psi_global(i, j, p))
        if layer is not None:
            (X, frozen_t) = _normal_freeze_arrays(X, layer, periodic_k=True, periodic_angle=dth if npass == 1 else 0.0)
            frozen = np.ascontiguousarray(frozen_t.transpose(1, 0, 2))
        else:
            frozen = np.zeros((ns, nm, nk), dtype=bool)
            frozen[0, :, :] = True
            frozen[-1, :, :] = True
            frozen[:, 0, :] = True
            frozen[:, -1, :] = True
        if smooth is not None:
            cell_mask = _interior_cell_mask(cache, ns, nm, nk, False)
            spacing = float(np.median(np.linalg.norm(X[1] - X[0], axis=-1)))
            X_pre_smooth = X.copy()
            X = _interior_smooth_arrays(X, frozen, smooth, periodic_angle=dth if npass == 1 else 0.0, periodic=npass == 1, active_cell_mask=cell_mask, spacing_m=spacing)
        _write_structured_nodes(nodes, cache, X, nk, split_tiers=False, periodic_angle=dth if npass == 1 else 0.0)
    hexa = np.asarray(hexes, np.int64)
    vol = hex_volume(nodes[hexa])
    flipped = False
    if vol.sum() < 0:
        hexa = hexa[:, [0, 3, 2, 1, 4, 7, 6, 5]]
        vol = -vol
        flipped = True
    keyed: dict[tuple, list[int]] = {}
    for (k, f) in enumerate(faces):
        keyed.setdefault(tuple(sorted(f)), []).append(k)
    keep = [ks[0] for ks in keyed.values() if len(ks) == 1]
    quads = np.asarray([faces[k] for k in keep], np.int64)
    marks = np.asarray([fm[k] for k in keep], np.int64)
    quads = _orient_boundary_quads(nodes, hexa, quads)
    meta = dict(K=K, Kc=Kc, ns=ns, nm=nm, j0=j0, j1=j1, dtheta=dth, oriented_flipped=flipped, node_ijk=dict(cache), n_internal_faces=len(faces) - len(keep))
    mesh = HexMesh(nodes=nodes, hex=hexa, quads=quads, marks=marks, names=names, volume=float(vol.sum()), meta=meta)
    if X_pre_smooth is not None:
        nodes_base = np.array(coords, dtype=float, copy=True)
        _write_structured_nodes(nodes_base, cache, X_pre_smooth, nk, split_tiers=False, periodic_angle=dth if npass == 1 else 0.0)
        base_quads = _orient_boundary_quads(nodes_base, hexa, quads)
        base_vol = hex_volume(nodes_base[hexa])
        base_mesh = HexMesh(nodes=nodes_base, hex=hexa, quads=base_quads, marks=marks, names=names, volume=float(base_vol.sum()), meta=meta)
        metrics_new = _mesh_quality_metrics(mesh)
        metrics_base = _mesh_quality_metrics(base_mesh)
        if int(metrics_new['negative_volume_count']) > int(metrics_base['negative_volume_count']) or int(metrics_new['wrongly_oriented_face_count']) > int(metrics_base['wrongly_oriented_face_count']) or float(metrics_new['non_orthogonality_max_deg']) >= float(metrics_base['non_orthogonality_max_deg']) - 1e-09:
            return base_mesh
    return mesh

def family(name: str) -> str:
    return _default_family(name)

def areas(mesh: 'HexMesh') -> dict:
    q = mesh.nodes[mesh.quads]
    a = 0.5 * np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1)
    out: dict[str, float] = {}
    for (k, m) in enumerate(mesh.marks):
        t = family(mesh.names[int(m) - 1])
        out[t] = out.get(t, 0.0) + float(a[k])
    return out
_BC_NAME = {2: 'interior', 3: 'wall', 5: 'pressure-outlet', 7: 'symmetry', 10: 'velocity-inlet', 12: 'periodic', 20: 'mass-flow-inlet', 4: 'pressure-inlet', 36: 'outflow'}
_DEFAULT_BC = {'INLET': 20, 'OUTLET': 5, 'HUB_EXT': 7, 'SHROUD_EXT': 7}
_MSH_HEX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))

def _default_family(name: str) -> str:
    low = name.lower()
    if low in ('split1_te', 'split2_te'):
        return 'BLADE_TE'
    if low == 'hub_c':
        return 'HUB'
    if low == 'shroud_c':
        return 'SHROUD'
    if low.startswith('hub_'):
        return 'HUB_EXT'
    if low.startswith('shroud_'):
        return 'SHROUD_EXT'
    for (pre, tag) in (('inlet', 'INLET'), ('outlet', 'OUTLET'), ('periodic_a', 'PERIODIC_A'), ('periodic_b', 'PERIODIC_B')):
        if low.startswith(pre):
            return tag
    return name.upper()

def write_fluent_msh(path, mesh, *, title: str='PumpStudio hex mesh', group_by_family: bool=True, bc_types: dict[str, int] | None=None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(mesh.nodes, dtype=float)
    hexa = np.asarray(mesh.hex, dtype=np.int64)
    quads = np.asarray(mesh.quads, dtype=np.int64)
    marks = np.asarray(mesh.marks, dtype=np.int64)
    names = list(mesh.names)
    (n_node, n_cell) = (len(xyz), len(hexa))
    face_owners: dict[tuple[int, int, int, int], list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    for (cid, h) in enumerate(hexa, start=1):
        for f in _MSH_HEX_FACES:
            q1 = (int(h[f[0]]) + 1, int(h[f[1]]) + 1, int(h[f[2]]) + 1, int(h[f[3]]) + 1)
            key = tuple(sorted(q1))
            face_owners[key].append((cid, q1))
    interior_faces: list[tuple[int, int, int, int, int, int]] = []
    bnd_owner_map: dict[tuple[int, int, int, int], tuple[int, tuple[int, int, int, int]]] = {}
    for (key, owners) in face_owners.items():
        if len(owners) == 2:
            ((c0, q0), (c1, _q1)) = owners
            interior_faces.append((q0[3], q0[2], q0[1], q0[0], c0, c1))
        elif len(owners) == 1:
            bnd_owner_map[key] = owners[0]
        else:
            raise ValueError(f'non-manifold face {key}: shared by {len(owners)} cells')
    grouped_bnd: dict[str, list[tuple[int, int, int, int, int, int]]] = defaultdict(list)
    zone_order: list[str] = []
    for (k, raw_name) in enumerate(names):
        zname = _default_family(raw_name) if group_by_family else str(raw_name).replace(' ', '_')
        sel = quads[marks == k + 1]
        if len(sel) == 0:
            continue
        if zname not in grouped_bnd:
            zone_order.append(zname)
        for q in sel:
            key = tuple(sorted((int(v) + 1 for v in q)))
            owner = bnd_owner_map.get(key)
            if owner is None:
                raise KeyError(f'boundary face {key} ({zname}) no matching one-sided cell was found on the hex surface')
            (c0, q_out) = owner
            grouped_bnd[zname].append((q_out[3], q_out[2], q_out[1], q_out[0], c0, 0))
    bct = dict(_DEFAULT_BC)
    if bc_types:
        bct.update(bc_types)
    n_int_face = len(interior_faces)
    n_bnd_face = sum((len(grouped_bnd[z]) for z in zone_order))
    n_total_face = n_int_face + n_bnd_face
    L: list[str] = []
    L.append(f'(0 "{title}")')
    L.append('(2 3)')
    L.append(f'(10 (0 1 {n_node:x} 0 3))')
    L.append(f'(10 (1 1 {n_node:x} 1 3)(')
    for (x, y, z) in xyz:
        L.append(f' {x:.10e} {y:.10e} {z:.10e}')
    L.append('))')
    L.append(f'(12 (0 1 {n_cell:x} 0))')
    L.append(f'(12 (2 1 {n_cell:x} 1 4))')
    L.append(f'(13 (0 1 {n_total_face:x} 0))')
    first_f = 1
    last_f = n_int_face
    L.append(f'(13 (3 {first_f:x} {last_f:x} 2 4)(')
    for (n0, n1, n2, n3, c0, c1) in interior_faces:
        L.append(f' {n0:x} {n1:x} {n2:x} {n3:x} {c0:x} {c1:x}')
    L.append('))')
    first_f = last_f + 1
    zone_meta: list[tuple[int, str, str, int]] = [(2, 'fluid', 'FLUID', n_cell), (3, 'interior', 'interior-fluid', n_int_face)]
    for (idx, zname) in enumerate(zone_order):
        zid = 4 + idx
        flist = grouped_bnd[zname]
        bc = int(bct.get(zname, bct.get(zname.upper(), 3)))
        last_f = first_f + len(flist) - 1
        L.append(f'(13 ({zid:x} {first_f:x} {last_f:x} {bc:x} 4)(')
        for (n0, n1, n2, n3, c0, c1) in flist:
            L.append(f' {n0:x} {n1:x} {n2:x} {n3:x} {c0:x} {c1:x}')
        L.append('))')
        zone_meta.append((zid, _BC_NAME.get(bc, 'wall'), zname, len(flist)))
        first_f = last_f + 1
    for (zid, ztype, zname, _cnt) in zone_meta:
        L.append(f'(45 ({zid} {ztype} {zname})())')
    path.write_text('\n'.join(L) + '\n', encoding='ascii')
    return path

def _of_header(class_name: str, object_name: str, extra: str='') -> str:
    return f'/*--------------------------------*- C++ -*----------------------------------*\\\n| =========                 |                                                 |\n| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |\n|  \\\\    /   O peration     | Version:  v2606                                 |\n|   \\\\  /    A nd           | Website:  www.openfoam.com                      |\n|    \\\\/     M anipulation  |                                                 |\n\\*---------------------------------------------------------------------------*/\nFoamFile\n{{\n    version     2.0;\n    format      ascii;\n    class       {class_name};\n' + (f'    {extra}\n' if extra else '') + f'    location    "constant/polyMesh";\n    object      {object_name};\n}}\n// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n'

def _openfoam_patch_type(name: str, overrides: dict[str, str] | None=None) -> str:
    if overrides and name in overrides:
        return str(overrides[name])
    if name in ('INLET', 'OUTLET'):
        return 'patch'
    if name in ('HUB_EXT', 'SHROUD_EXT'):
        return 'symmetry'
    if name.startswith('PERIODIC_'):
        return 'cyclic'
    return 'wall'

def _rotation_matrix(axis, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=float).reshape(3)
    norm = float(np.linalg.norm(ax))
    if norm <= 0.0:
        raise ValueError('cyclic rotationAxis must not be the zero vector')
    ax /= norm
    (c, s) = (math.cos(float(angle_rad)), math.sin(float(angle_rad)))
    cross = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=float)
    return c * np.eye(3) + s * cross + (1.0 - c) * np.outer(ax, ax)

def _match_cyclic_patch_order(points: np.ndarray, group_a: list[tuple[tuple[int, ...], int]], group_b: list[tuple[tuple[int, ...], int]], axis, centre, angle_deg: float | None) -> None:
    if angle_deg is None or abs(float(angle_deg)) <= 0.0:
        return
    if len(group_a) != len(group_b):
        raise ValueError('cyclic the two sides have different face counts,, cannot build a face order')
    ca = np.array([points[list(face)].mean(axis=0) for (face, _cell) in group_a])
    cb = np.array([points[list(face)].mean(axis=0) for (face, _cell) in group_b])
    rot = _rotation_matrix(axis, math.radians(float(angle_deg)))
    origin = np.asarray(centre, dtype=float).reshape(3)
    rotated = (ca - origin) @ rot.T + origin
    dist2 = np.sum((rotated[:, None, :] - cb[None, :, :]) ** 2, axis=2)
    nearest = np.argmin(dist2, axis=1)
    if len(np.unique(nearest)) != len(nearest):
        raise ValueError('cyclic face centres are not one-to-one after rotation')
    scale = max(float(np.ptp(points, axis=0).max()), 1e-30)
    err = float(np.sqrt(np.min(dist2, axis=1).max()))
    if err > 1e-07 * scale:
        raise ValueError(f'cyclic face-centre rotation error {err:.3e} m is too large')
    group_b[:] = [group_b[int(idx)] for idx in nearest]

def write_openfoam_polymesh(mesh, case_dir, *, title: str='pumpython hex mesh', patch_types: dict[str, str] | None=None, cyclic_pairs: dict[str, str] | None=None, cyclic_axis=(0.0, 0.0, 1.0), cyclic_centre=(0.0, 0.0, 0.0), cyclic_angle_deg: float | None=None, with_control_dict: bool=True) -> dict:
    points = np.asarray(mesh.nodes, dtype=float)
    hexes = np.asarray(mesh.hex, dtype=np.int64)
    quads = np.asarray(mesh.quads, dtype=np.int64)
    marks = np.asarray(mesh.marks, dtype=np.int64)
    names = list(mesh.names)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f'nodes must be (N,3), got {points.shape}')
    if hexes.ndim != 2 or hexes.shape[1] != 8:
        raise ValueError(f'hex must be (H,8), got {hexes.shape}')
    if quads.ndim != 2 or quads.shape[1] != 4:
        raise ValueError(f'quads must be (Q,4), got {quads.shape}')
    if len(marks) != len(quads):
        raise ValueError('marks length must equal the quads row count')
    if marks.size and (marks.min() < 1 or marks.max() > len(names)):
        raise ValueError('marks must be 1-based and must not exceed the names length')
    derived = derive_hex_faces(points, hexes, boundary_faces=quads)
    n_internal = int(derived['n_internal_faces'])
    faces = [tuple((int(v) for v in face)) for face in derived['faces'][:n_internal]]
    owner = [int(v) for v in derived['owner'][:n_internal]]
    neighbour = [int(v) for v in derived['neighbour']]
    face_family: dict[tuple[int, int, int, int], str] = {}
    for (qi, quad) in enumerate(quads):
        key = tuple(sorted((int(v) for v in quad)))
        if key in face_family:
            raise ValueError(f'duplicate boundary face: {key}')
        face_family[key] = _default_family(names[int(marks[qi]) - 1])
    grouped: dict[str, list[tuple[tuple[int, ...], int]]] = defaultdict(list)
    order: list[str] = []
    for (face, cell) in zip(derived['faces'][n_internal:], derived['owner'][n_internal:]):
        key = tuple(sorted(face))
        pname = face_family.get(key)
        if pname is None:
            raise KeyError(f'boundary face {key} not in mesh.quads in')
        if pname not in grouped:
            order.append(pname)
        grouped[pname].append((tuple((int(v) for v in face)), int(cell)))
    pairs = dict(cyclic_pairs or {})
    if not pairs:
        if 'PERIODIC_A' in grouped and 'PERIODIC_B' in grouped:
            pairs = {'PERIODIC_A': 'PERIODIC_B'}
    for (a, b) in list(pairs.items()):
        pairs.setdefault(b, a)
    angle_deg = cyclic_angle_deg
    if angle_deg is None:
        dtheta = float(getattr(mesh, 'meta', {}).get('dtheta', 0.0) or 0.0)
        angle_deg = math.degrees(dtheta) if dtheta else None
    paired_done: set[tuple[str, str]] = set()
    for (a, b) in pairs.items():
        canonical = tuple(sorted((a, b)))
        if canonical in paired_done or a not in grouped or b not in grouped:
            continue
        _match_cyclic_patch_order(points, grouped[a], grouped[b], cyclic_axis, cyclic_centre, angle_deg)
        paired_done.add(canonical)
    patches: list[dict] = []
    start = n_internal
    for pname in order:
        ptype = _openfoam_patch_type(pname, patch_types)
        entry = {'name': pname, 'type': ptype, 'nFaces': len(grouped[pname]), 'startFace': start}
        if ptype == 'cyclic':
            other = pairs.get(pname)
            if other is None or other not in grouped:
                raise ValueError(f'cyclic patch {pname} missing neighbourPatch')
            if _openfoam_patch_type(other, patch_types) != 'cyclic':
                raise ValueError(f'cyclic strip {pname}/{other} types do not match')
            if len(grouped[pname]) != len(grouped[other]):
                raise ValueError(f'cyclic strip {pname}/{other} face counts differ: {len(grouped[pname])} vs {len(grouped[other])}')
            entry.update(neighbourPatch=other, transform='rotational', rotationAxis=tuple((float(v) for v in cyclic_axis)), rotationCentre=tuple((float(v) for v in cyclic_centre)))
        patches.append(entry)
        start += len(grouped[pname])
    ordered_boundary = [item for pname in order for item in grouped[pname]]
    faces.extend((face for (face, _cell) in ordered_boundary))
    owner.extend((cell for (_face, cell) in ordered_boundary))
    root = Path(case_dir)
    pm = root / 'constant' / 'polyMesh'
    pm.mkdir(parents=True, exist_ok=True)
    with (pm / 'points').open('w', encoding='ascii') as fh:
        fh.write(_of_header('vectorField', 'points'))
        fh.write(f'{len(points)}\n(\n')
        for (x, y, z) in points:
            fh.write(f'({float(x):.16e} {float(y):.16e} {float(z):.16e})\n')
        fh.write(')\n')
    with (pm / 'faces').open('w', encoding='ascii') as fh:
        fh.write(_of_header('faceList', 'faces'))
        fh.write(f'{len(faces)}\n(\n')
        for face in faces:
            fh.write(f'{len(face)}(' + ' '.join((str(int(v)) for v in face)) + ')\n')
        fh.write(')\n')
    note = f'nPoints:{len(points)} nCells:{len(hexes)} nFaces:{len(faces)} nInternalFaces:{n_internal}'
    with (pm / 'owner').open('w', encoding='ascii') as fh:
        fh.write(_of_header('labelList', 'owner', f'note        "{note}";'))
        fh.write(f'{len(owner)}\n(\n')
        for value in owner:
            fh.write(f'{value}\n')
        fh.write(')\n')
    with (pm / 'neighbour').open('w', encoding='ascii') as fh:
        fh.write(_of_header('labelList', 'neighbour', f'note        "{note}";'))
        fh.write(f'{len(neighbour)}\n(\n')
        for value in neighbour:
            fh.write(f'{value}\n')
        fh.write(')\n')
    with (pm / 'boundary').open('w', encoding='ascii') as fh:
        fh.write(_of_header('polyBoundaryMesh', 'boundary'))
        fh.write(f'{len(patches)}\n(\n')
        for patch in patches:
            fh.write(f"    {patch['name']}\n    {{\n")
            fh.write(f"        type            {patch['type']};\n")
            if patch['type'] == 'cyclic':
                ax = patch['rotationAxis']
                ce = patch['rotationCentre']
                fh.write(f"        neighbourPatch  {patch['neighbourPatch']};\n")
                fh.write(f"        transform       {patch['transform']};\n")
                fh.write(f'        rotationAxis    ({ax[0]:g} {ax[1]:g} {ax[2]:g});\n')
                fh.write(f'        rotationCentre  ({ce[0]:g} {ce[1]:g} {ce[2]:g});\n')
            fh.write(f"        nFaces          {patch['nFaces']};\n")
            fh.write(f"        startFace       {patch['startFace']};\n")
            fh.write('    }\n\n')
        fh.write(')\n\n// ************************************************************************* //\n')
    if with_control_dict:
        system = root / 'system'
        system.mkdir(parents=True, exist_ok=True)
        (system / 'controlDict').write_text(_of_header('dictionary', 'controlDict', f'title        "{title}";').replace('location    "constant/polyMesh"', 'location    "system"') + 'application     checkMesh;\n' + 'startFrom       startTime;\n' + 'startTime       0;\n' + 'stopAt          endTime;\n' + 'endTime         1;\n' + 'deltaT          1;\n' + 'writeControl    timeStep;\n' + 'writeInterval   1;\n' + 'writeFormat     ascii;\n' + 'writePrecision  16;\n' + 'runTimeModifiable false;\n', encoding='ascii')
        (system / 'fvSchemes').write_text(_of_header('dictionary', 'fvSchemes').replace('location    "constant/polyMesh"', 'location    "system"') + 'ddtSchemes\n{\n    default         steadyState;\n}\n' + 'gradSchemes\n{\n    default         Gauss linear;\n}\n' + 'divSchemes\n{\n    default         none;\n}\n' + 'laplacianSchemes\n{\n    default         Gauss linear corrected;\n}\n' + 'interpolationSchemes\n{\n    default         linear;\n}\n' + 'snGradSchemes\n{\n    default         corrected;\n}\n', encoding='ascii')
        (system / 'fvSolution').write_text(_of_header('dictionary', 'fvSolution').replace('location    "constant/polyMesh"', 'location    "system"') + 'solvers\n{\n' + '    "p.*"\n    {\n        solver          PCG;\n' + '        preconditioner  DIC;\n        tolerance       1e-06;\n' + '        relTol          0.01;\n    }\n' + '    U\n    {\n        solver          smoothSolver;\n' + '        smoother        symGaussSeidel;\n        tolerance       1e-05;\n' + '        relTol          0.1;\n    }\n}\n' + 'SIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n}\n', encoding='ascii')
    return {'case_dir': str(root), 'n_points': int(len(points)), 'n_cells': int(len(hexes)), 'n_faces': int(len(faces)), 'n_internal_faces': n_internal, 'n_boundary_faces': int(len(faces) - n_internal), 'patches': {p['name']: int(p['nFaces']) for p in patches}}

def summarize(path) -> dict:
    import re
    p = Path(path)
    txt = p.read_text(encoding='ascii', errors='replace')
    npts = re.search('\\(10 \\(0 1 ([0-9a-fA-F]+) 0 3\\)\\)', txt)
    ncells = re.search('\\(12 \\(0 1 ([0-9a-fA-F]+) 0\\)\\)', txt)
    nfaces = re.search('\\(13 \\(0 1 ([0-9a-fA-F]+) 0\\)\\)', txt)
    zones = re.findall('\\(45 \\(\\d+ (\\S+) (\\S+)\\)\\(\\)\\)', txt)
    bnd_zones = [zn for (zt, zn) in zones if zt != 'fluid' and zt != 'interior']
    return dict(bytes=p.stat().st_size, n_node=int(npts.group(1), 16) if npts else None, n_cell=int(ncells.group(1), 16) if ncells else None, n_face=int(nfaces.group(1), 16) if nfaces else None, zones=bnd_zones)
from pumpython_core import volute as _volute
BETA_MAX_DEG = _volute.BETA_MAX_DEG
TONGUE_T_RATIO = _volute.TONGUE_T_RATIO
SHAPES = _volute.SHAPES
SHAPE_KEYS = _volute.SHAPE_KEYS
SHAPE_LABELS = _volute.SHAPE_LABELS
DEFAULT_RATIO = _volute.DEFAULT_RATIO
DEFAULT_SIDE_DEG = _volute.DEFAULT_SIDE_DEG
INNER_MIN_RATIO = _volute.INNER_MIN_RATIO
CORNER_R_RATIO = _volute.CORNER_R_RATIO
FILLET_MIN_PTS = _volute.FILLET_MIN_PTS
_poly_loop = _volute._poly_loop
_loop_area = _volute._loop_area
_fillet_loop = _volute._fillet_loop
section_profile = _volute.section_profile
_densify = _volute._densify
_face_samples = _volute._face_samples
_duct_ring = _volute._duct_ring
_cap_fan = _volute._cap_fan
_tube_tris = _volute._tube_tris
_circle_dist = _volute._circle_dist
_disc_dist = _volute._disc_dist
_ring_circle = _volute._ring_circle
_volute_volume = _volute._volute_volume
volute_manifold_report = _volute.volute_manifold_report
design_spiral_volute = _volute.design_spiral_volute
from pumpython_core import surface as _surface
_tri_normal = _surface._tri_normal
_signed_volume = _surface._signed_volume
write_stl = _surface.write_stl
tri_manifold_report = _surface.tri_manifold_report
tri_idx_from_quads = _surface.tri_idx_from_quads
_weld_points = _surface._weld_points
coincident_face_mask = _surface.coincident_face_mask
orient_faces = _surface.orient_faces
tri_area = _surface.tri_area
surface_audit = _surface.surface_audit

def impeller_domain_surfaces(task: dict, geometry: dict, *, spec=None, logger=print) -> dict:
    case = DesignCase(throughflow_input(task, geometry), int(geometry['z_main']), int(geometry['split']), float(geometry['m_cut1']), float(geometry['m_cut2']), float(geometry['k_split']))
    passage = passage_build(case, spec or mesh_spec(), verbose=False)
    z_main = int(geometry['z_main'])
    out = {}
    for (tag, npass, drop_per) in (('single', 1, False), ('wheel', z_main, True)):
        mesh = hexmesh_build(passage, n_passage=npass)
        nodes = np.asarray(mesh.nodes, float) * 1000.0
        quads = np.asarray(mesh.quads, int)
        marks = np.asarray(mesh.marks, int)
        names = [str(np.asarray(nm).tolist()) if not isinstance(nm, str) else nm for nm in mesh.names]
        keep = np.ones(len(quads), bool)
        if drop_per:
            for (i, nm) in enumerate(names):
                if nm.startswith('periodic'):
                    keep &= marks != i + 1
        idx = tri_idx_from_quads(quads[keep])
        face_keep = np.ones(len(idx), bool)
        face_keep &= ~coincident_face_mask(nodes, idx)
        idx = idx[face_keep]
        (flip, _comp) = orient_faces(nodes, idx)
        idx = idx.copy()
        idx[flip] = idx[flip][:, ::-1]
        src_quad = np.arange(len(quads))[keep]
        qmarks = marks[src_quad]
        tri_group = np.concatenate([qmarks, qmarks])
        tri_group = tri_group[face_keep]
        groups = {}
        for (i, nm) in enumerate(names):
            sel = tri_group == i + 1
            if np.any(sel):
                groups[nm] = sel
        pts = nodes[idx]
        audit = surface_audit(nodes, idx)
        audit['mesh_volume_mm3'] = float(hex_volume(nodes[mesh.hex]).sum())
        logger('  impeller fluid [%s]: %d faces  boundary=%d nonmanifold=%d winding=%d euler=%d  V=%.1f mm3  groups=%d' % (tag, len(pts), audit['boundary'], audit['nonmanifold'], audit['winding'], audit['euler'], audit['volume_mm3'], len(groups)))
        out[tag] = dict(pts=pts, groups=groups, names=names, audit=audit)
    return out

def export_impeller_domain(task: dict, geometry: dict, outdir, *, spec=None, logger=print) -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    surf = impeller_domain_surfaces(task, geometry, spec=spec, logger=logger)
    man: dict = {}
    gdir = out / 'groups'
    gdir.mkdir(exist_ok=True)
    for (tag, d) in surf.items():
        a = d['audit']
        if a['boundary'] or a['nonmanifold'] or a['winding']:
            raise ValueError('impeller fluid [%s] failed the closure check %r; not writing' % (tag, a))
        stem = 'impeller_fluid_wheel' if tag == 'wheel' else 'impeller_fluid_single'
        f = write_stl(out / (stem + '.stl'), d['pts'], name='impeller fluid domain %s' % tag)
        info = dict(path=f['path'], tris=f['tris'], bytes=f['bytes'], volume_mm3=f['volume_mm3'], audit=d['audit'], volume_vs_mesh=round(f['volume_mm3'] / max(d['audit'].get('mesh_volume_mm3', 0.0), 1e-09), 5), groups={})
        for (nm, sel) in d['groups'].items():
            g = write_stl(gdir / ('%s_%s.stl' % (tag, nm)), d['pts'][sel], name='group %s' % nm)
            info['groups'][nm] = dict(tris=g['tris'], area_mm2=tri_area(d['pts'][sel]), path=g['path'])
        man[tag] = info
    (out / 'impeller_fluid.json').write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding='utf-8')
    return man
VOLUTE_DR_ATT_MM = _volute.VOLUTE_DR_ATT_MM
VOLUTE_N_CONTOUR = _volute.VOLUTE_N_CONTOUR
VOLUTE_N_NECK = _volute.VOLUTE_N_NECK
VOLUTE_N_INLET = _volute.VOLUTE_N_INLET
_vp_clip_chain = _volute._vp_clip_chain
_vp_resample = _volute._vp_resample
_vp_edge_points = _volute._vp_edge_points
volute_keyhole = _volute.volute_keyhole
_vp_triangulate = _volute._vp_triangulate
volute_domain_sections = _volute.volute_domain_sections
volute_domain_surface = _volute.volute_domain_surface
export_volute_domain = _volute.export_volute_domain
FLUENT_ROOT = Path(os.environ.get('PYFLUENT_FLUENT_ROOT', 'C:\\ANSYS2026R1\\ANSYS Inc\\v261\\fluent'))

def _natural_cubic(x, y, xs):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    h = np.diff(x)
    if n < 3:
        return np.interp(xs, x, y)
    a = np.zeros(n)
    b = np.zeros(n)
    c = np.zeros(n)
    d = np.zeros(n)
    b[1:-1] = (h[:-1] + h[1:]) / 3.0
    a[1:-1] = h[:-1] / 6.0
    c[1:-1] = h[1:] / 6.0
    d[1:-1] = (y[2:] - y[1:-1]) / h[1:] - (y[1:-1] - y[:-2]) / h[:-1]
    b[0] = b[-1] = 1.0
    M = np.linalg.solve(np.diag(a[1:], -1) + np.diag(b) + np.diag(c[:-1], 1), d)
    xs = np.asarray(xs, float)
    i = np.clip(np.searchsorted(x, xs) - 1, 0, n - 2)
    hi = h[i]
    t0 = x[i + 1] - xs
    t1 = xs - x[i]
    return (t0 ** 3 * M[i] + t1 ** 3 * M[i + 1]) / (6.0 * hi) + (y[i] - M[i] * hi ** 2 / 6.0) * t0 / hi + (y[i + 1] - M[i + 1] * hi ** 2 / 6.0) * t1 / hi

def _nn_dist(a, b, cell=None):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if cell is None:
        extent = float(np.ptp(b, axis=0).max())
        cell = max(extent / max(int(round(b.shape[0] ** (1 / 3))), 1) * 2.0, 1e-09)
    key_b = np.floor(b / cell).astype(np.int64)
    buckets: dict = {}
    for (k, idx) in zip(map(tuple, key_b), range(b.shape[0])):
        buckets.setdefault(k, []).append(idx)
    offs = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    out = np.empty(a.shape[0])
    for (n, p) in enumerate(a):
        kp = tuple(np.floor(p / cell).astype(np.int64))
        cand = []
        for o in offs:
            idx = buckets.get((kp[0] + o[0], kp[1] + o[1], kp[2] + o[2]))
            if idx:
                cand.extend(idx)
        out[n] = np.min(np.linalg.norm(b[cand] - p, axis=1)) if cand else np.min(np.linalg.norm(b - p, axis=1))
    return out

def smoothstep(t):
    t = np.asarray(t, dtype=float)
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def _dist_shape(u, dist: int | None=None):
    if dist is None:
        u = np.clip(np.asarray(u, float), 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)
    return dist_shape(u, int(dist))

def arclength(r, z):
    r = np.asarray(r, float)
    z = np.asarray(z, float)
    d = np.hypot(np.diff(r), np.diff(z))
    return np.concatenate([[0.0], np.cumsum(d)])

def _resample(r, z, n):
    s = arclength(r, z)
    sn = np.linspace(0.0, s[-1], int(n))
    ok = np.concatenate([[True], np.diff(s) > 0.0])
    return (np.interp(sn, s[ok], np.asarray(r, float)[ok]), np.interp(sn, s[ok], np.asarray(z, float)[ok]))

def _savgol(y, win, order=3):
    y = np.asarray(y, float)
    n = y.size
    win = int(min(win, n if n % 2 else n - 1))
    if win < order + 2:
        return y.copy()
    half = win // 2
    out = y.copy()
    for i in range(n):
        lo = min(max(i - half, 0), n - win)
        idx = np.arange(lo, lo + win)
        out[i] = np.polyval(np.polyfit(idx - i, y[idx], order), 0.0)
    return out

def _hermite_bend(z0, r0, z1, r1, n=41, k=1.6):
    t = np.linspace(0.0, 1.0, int(n))
    h00 = 2 * t ** 3 - 3 * t ** 2 + 1
    h10 = t ** 3 - 2 * t ** 2 + t
    h01 = -2 * t ** 3 + 3 * t ** 2
    h11 = t ** 3 - t ** 2
    m0 = k * (z1 - z0)
    m1 = k * (r1 - r0)
    return (h00 * z0 + h10 * m0 + h01 * z1, h00 * r0 + h01 * r1 + h11 * m1)

def _smooth_wall(r, z, n: int=401):
    s = arclength(r, z)
    keep = np.concatenate([[True], np.diff(s) > 1e-12])
    (s, r, z) = (s[keep], np.asarray(r, float)[keep], np.asarray(z, float)[keep])
    if s.size < 4:
        return (np.asarray(r, float), np.asarray(z, float))
    sn = np.linspace(0.0, s[-1], int(n))
    return (_natural_cubic(s, r, sn), _natural_cubic(s, z, sn))

@dataclass
class MeridionalChannel:
    r_hub: np.ndarray
    z_hub: np.ndarray
    r_shroud: np.ndarray
    z_shroud: np.ndarray
    name: str = 'channel'

    def __post_init__(self):
        self.r_hub = np.asarray(self.r_hub, float)
        self.z_hub = np.asarray(self.z_hub, float)
        self.r_shroud = np.asarray(self.r_shroud, float)
        self.z_shroud = np.asarray(self.z_shroud, float)
        n = self.r_hub.size
        if not self.z_hub.size == self.r_shroud.size == self.z_shroud.size == n:
            raise ValueError('hub/shroud arrays must share one length')
        if n < 4:
            raise ValueError('need at least 4 paired stations')
        span = np.hypot(self.r_shroud - self.r_hub, self.z_shroud - self.z_hub)
        if np.any(span <= 1e-09):
            raise ValueError('hub and shroud coincide at some station: each quasi-orthogonal needs a non-zero span (note a radial outlet legitimately has equal radii but different z)')
        if np.any(self.r_hub < 0.0) or np.any(self.r_shroud <= 0.0):
            raise ValueError('radii must be positive')

    @property
    def n_stations(self):
        return self.r_hub.size

    def width(self):
        return np.hypot(self.r_shroud - self.r_hub, self.z_shroud - self.z_hub)

    def wall_tangents(self):
        out = []
        for (r, z) in ((self.r_hub, self.z_hub), (self.r_shroud, self.z_shroud)):
            tr = np.gradient(r)
            tz = np.gradient(z)
            norm = np.maximum(np.hypot(tr, tz), 1e-30)
            out.append((tr / norm, tz / norm))
        return out

    @classmethod
    def from_walls(cls, hub_r, hub_z, shroud_r, shroud_z, n: int=401, name: str='polylines') -> 'MeridionalChannel':
        (hr, hz) = _smooth_wall(np.asarray(hub_r, float), np.asarray(hub_z, float), n)
        (sr, sz) = _smooth_wall(np.asarray(shroud_r, float), np.asarray(shroud_z, float), n)
        sh = arclength(hr, hz)
        ss = arclength(sr, sz)
        u = np.linspace(0.0, 1.0, n)
        return cls(np.interp(u, sh / sh[-1], hr), np.interp(u, sh / sh[-1], hz), np.interp(u, ss / ss[-1], sr), np.interp(u, ss / ss[-1], sz), name=name)

    @classmethod
    def parametric(cls, D1: float, D_hub: float, R2: float, b2: float, L: float | None=None, n_straight: int=10, n_arc: int=41, name: str='parametric') -> 'MeridionalChannel':
        (R1s, R1h) = (0.5 * D1, 0.5 * D_hub)
        if L is None:
            L = 0.51 * R2
        if not R2 > R1s > R1h > 0.0:
            raise ValueError('expect R2 > R1s > R1h > 0')
        zs0 = np.linspace(0.0, 0.45 * L, n_straight)
        (za, ra) = _hermite_bend(0.45 * L, R1s, L - b2, R2, n_arc)
        z_shroud = np.concatenate([zs0[:-1], za])
        r_shroud = np.concatenate([np.full(n_straight - 1, R1s), ra])
        zh0 = np.linspace(0.0, 0.75 * L, n_straight)
        (zb, rb) = _hermite_bend(0.75 * L, R1h, L, R2, n_arc)
        z_hub = np.concatenate([zh0[:-1], zb])
        r_hub = np.concatenate([np.full(n_straight - 1, R1h), rb])
        sh = arclength(r_hub, z_hub)
        ss = arclength(r_shroud, z_shroud)
        u = np.linspace(0.0, 1.0, max(r_hub.size, r_shroud.size))
        rh = np.interp(u, sh / sh[-1], r_hub)
        zh = np.interp(u, sh / sh[-1], z_hub)
        rs = np.interp(u, ss / ss[-1], r_shroud)
        zs = np.interp(u, ss / ss[-1], z_shroud)
        return cls(rh, zh, rs, zs, name=name)

    def quasi_orthogonals(self, n_qo: int | None=41, n_nodes: int=49):
        rm = 0.5 * (self.r_hub + self.r_shroud)
        zm = 0.5 * (self.z_hub + self.z_shroud)
        (rm, zm) = _resample(rm, zm, 101)
        rm = _savgol(rm, 11, 3)
        zm = _savgol(zm, 11, 3)
        sm = arclength(rm, zm)
        tr = np.gradient(rm, sm)
        tz = np.gradient(zm, sm)
        tn = np.maximum(np.hypot(tr, tz), 1e-30)
        (tr, tz) = (tr / tn, tz / tn)
        (nr, nz) = (-tz, tr)
        (hw_r, hw_z) = _smooth_wall(self.r_hub, self.z_hub)
        (sw_r, sw_z) = _smooth_wall(self.r_shroud, self.z_shroud)
        n_qo = 41 if n_qo is None else int(n_qo)
        s_st = np.linspace(sm[1], sm[-2], n_qo)
        pos = np.interp(s_st, sm, np.arange(sm.size, dtype=float))
        pr_v = np.interp(pos, np.arange(sm.size), rm)
        pz_v = np.interp(pos, np.arange(sm.size), zm)
        nr_v = np.interp(pos, np.arange(sm.size), nr)
        nz_v = np.interp(pos, np.arange(sm.size), nz)
        q_r = np.empty((n_qo, n_nodes))
        q_z = np.empty((n_qo, n_nodes))
        t = np.linspace(0.0, 1.0, n_nodes)
        sh_w = arclength(hw_r, hw_z)
        ss_w = arclength(sw_r, sw_z)
        for j in range(n_qo):
            (pr, pz) = (pr_v[j], pz_v[j])
            hit_h = self._hits(pr, pz, nr_v[j], nz_v[j], hw_r, hw_z)
            hit_s = self._hits(pr, pz, nr_v[j], nz_v[j], sw_r, sw_z)
            if not hit_h or not hit_s:
                u_j = j / max(n_qo - 1, 1)
                ar = float(np.interp(u_j * sh_w[-1], sh_w, hw_r))
                az = float(np.interp(u_j * sh_w[-1], sh_w, hw_z))
                br = float(np.interp(u_j * ss_w[-1], ss_w, sw_r))
                bz = float(np.interp(u_j * ss_w[-1], ss_w, sw_z))
            else:
                (ar, az, sa) = hit_h[0]
                (br, bz, sb) = hit_s[0]
                if sa > sb:
                    ((ar, az, sa), (br, bz, sb)) = ((br, bz, sb), (ar, az, sa))
            q_r[j] = ar + (br - ar) * t
            q_z[j] = az + (bz - az) * t
        return (q_r, q_z)

    @staticmethod
    def _hits(pr, pz, dr, dz, r, z):
        (vx, vy) = (r - pr, z - pz)
        ss = vx * dr + vy * dz
        off = vx * dz - vy * dr
        out = []
        for i in range(len(r) - 1):
            if off[i] * off[i + 1] <= 0.0 and abs(off[i] - off[i + 1]) > 1e-18:
                w = off[i] / (off[i] - off[i + 1])
                out.append((r[i] + w * (r[i + 1] - r[i]), z[i] + w * (z[i + 1] - z[i]), ss[i] + w * (ss[i + 1] - ss[i])))
        out.sort(key=lambda t: abs(t[2]))
        return out

@dataclass
class Blade:
    beta: np.ndarray
    thick: np.ndarray
    count: int
    z_prof: np.ndarray | None = None

    def __post_init__(self):
        self.beta = np.asarray(self.beta, float)
        self.thick = np.asarray(self.thick, float)
        if self.beta.shape != self.thick.shape:
            raise ValueError('beta and thick must share a shape')
        self.count = int(self.count)
        if self.count < 1:
            raise ValueError('blade count must be >= 1')
        if self.z_prof is not None:
            z = np.asarray(self.z_prof, float)
            if z.shape != (self.beta.shape[0],):
                raise ValueError('z_prof must be (n_qo,)')
            self.z_prof = np.maximum(z, 0.0)

    @property
    def count_local(self) -> np.ndarray:
        if self.z_prof is None:
            return np.full(self.beta.shape[0], float(self.count))
        return self.z_prof

    @property
    def shape(self):
        return self.beta.shape

    @classmethod
    def from_design(cls, channel: MeridionalChannel, n_qo: int, n_span: int, beta2_deg: float, Z2: int, Q: float, N_rpm: float, hub_ratio: float, thick_le: float=0.001, thick_te: float=0.0006, D1: float | None=None, beta1_tip_deg: float | None=None, theta_deg: float | None=None, twist: bool=False, d_beta_deg: float=0.0, dist_law: int | None=None, thick_profile: list[float] | None=None, beta_profile_deg: list | None=None, n_blades_long: int | None=None, splitters: tuple[float, ...]=(), le_width: float=0.06) -> 'Blade':
        beta2 = math.radians(beta2_deg)
        d1 = 2.0 * channel.r_shroud[0] if D1 is None else D1
        d_hub = hub_ratio * d1
        a1 = math.pi / 4.0 * (d1 * d1 - d_hub * d_hub)
        vm1 = Q / a1
        u_tip = math.pi * (N_rpm / 60.0) * d1
        vu1 = 0.0
        beta1_s = math.atan2(vm1, max(u_tip - vu1, 0.15 * u_tip))
        u_hub = u_tip * hub_ratio
        beta1_h = math.atan2(vm1, max(u_hub - vu1 * hub_ratio, 0.15 * u_hub))
        if beta1_tip_deg is not None:
            b1s_new = math.radians(float(beta1_tip_deg))
            b1s_new = min(max(b1s_new, math.radians(2.0)), math.radians(85.0))
            # twist=False keeps the prescribed inlet angle on both walls.
            # Adding (beta1_h-beta1_s) here used hub_ratio=0.35 and wrote ~57° on the hub.
            if twist:
                beta1_h = b1s_new + (beta1_h - beta1_s)
            else:
                beta1_h = b1s_new
            beta1_s = b1s_new
        r_mid = 0.5 * (channel.r_hub + channel.r_shroud)
        z_mid = 0.5 * (channel.z_hub + channel.z_shroud)
        s = arclength(r_mid, z_mid)
        idx = np.unique(np.linspace(0, s.size - 1, int(n_qo)).astype(int))
        ss = s[idx] / s[-1]
        v = np.linspace(0.0, 1.0, int(n_span))
        f = _dist_shape(ss, dist_law)
        (b2_h, b2_s) = (beta2, beta2)
        if twist and abs(float(d_beta_deg)) > 1e-09:
            half = math.radians(0.5 * float(d_beta_deg))
            (b2_h, b2_s) = (beta2 + half, beta2 - half)
        b_h = beta1_h + (b2_h - beta1_h) * f
        b_s = beta1_s + (b2_s - beta1_s) * f
        if theta_deg is not None and (not beta_profile_deg):
            r_q = np.maximum(0.5 * (channel.r_hub + channel.r_shroud)[idx], 1e-06)
            dm = np.diff(s[idx])
            b_mid = 0.5 * (b_h + b_s)
            tan_nom = np.maximum(np.tan(0.5 * (b_mid[1:] + b_mid[:-1])), 0.0001)
            theta_nom = float(np.sum(dm / (0.5 * (r_q[1:] + r_q[:-1]) * tan_nom)))
            k = math.radians(float(theta_deg)) / max(theta_nom, 1e-09)
            k = min(max(k, 0.25), 4.0)
            b_h = np.arctan2(np.tan(np.clip(b_h, 0.001, 1.5)), k)
            b_s = np.arctan2(np.tan(np.clip(b_s, 0.001, 1.5)), k)
        beta = b_h[:, None] + (b_s - b_h)[:, None] * v[None, :]
        if thick_profile is not None and len(thick_profile) > 1:
            tp = np.asarray(thick_profile, float).ravel()
            tt = np.interp(ss, np.linspace(0.0, 1.0, tp.size), tp)
        else:
            tt = thick_te + (thick_le - thick_te) * (1.0 - ss) ** 2
        thick = np.repeat(tt[:, None], v.size, axis=1)
        z_long = float(Z2 if n_blades_long is None else n_blades_long)
        z_long = min(max(z_long, 1.0), float(Z2))
        if splitters:
            w_sum = np.zeros_like(ss)
            for cut in splitters:
                w_sum += smoothstep((ss - float(cut)) / max(float(le_width), 1e-06))
            w_sum = np.minimum(w_sum, 1.0) if len(splitters) == 1 else w_sum
            z_prof = z_long + (float(Z2) - z_long) * np.clip(w_sum, 0.0, 1.0)
        else:
            z_prof = np.full(ss.size, float(Z2))
        return cls(beta=beta, thick=thick, count=Z2, z_prof=z_prof)

@dataclass
class ThroughflowInput:
    hub_r: list
    hub_z: list
    shroud_r: list
    shroud_z: list
    parametric: tuple | None = None
    beta1_deg: float | None = None
    beta2_deg: float = 43.6345
    n_blades: int = 12
    theta_deg: float | None = None
    twist: bool = False
    d_beta_deg: float = 0.0
    dist_law: int | None = None
    thick_profile: list | None = None
    beta_profile_deg: list | None = None
    beta1_tip_deg: float | None = None
    n_blades_long: int | None = None
    splitters: tuple = ()
    le_width: float = 0.06
    le_frac: float = 0.0
    thick_le: float = 0.00082
    thick_te: float = 0.00041
    rho: float = 780.0
    nu: float = 1.5e-06
    rpm: float = 20000.0
    q_m3s: float = 0.011125
    leakage_frac: float = 0.012
    cf: float = 0.004
    inlet_Vt: float = 0.0
    loss_scale: float = 1.0
    p_in: float | None = None
    p_v: float = 2000.0
    dpv_dT: float = 0.0
    enable_cav: bool = True
    cav_model: str = 'zwart'
    cav_c_blk: float = 0.85
    cav_b_min: float = 0.55
    cav_overrides: dict | None = None
    enable_thermal: bool = False
    theta0_m: float = 2e-06
    tu_pct: float | None = None
    n_stream: int = 13
    n_qo: int = 49
    relax_vm: float = 0.25
    relax_s1: float = 0.3
    anderson_depth: int = 5
    max_iter: int = 120
    tol: float = 1e-06
    zeta_splitter_le: float = 0.12
    c_inc: float = 0.4
    c_load: float = 0.035
    c_sec: float = 0.08
    slip_closure: bool = True
    dev_bias_deg: float = 0.0
    blk_scale: float = 1.0

    @property
    def omega(self) -> float:
        return 2.0 * math.pi * self.rpm / 60.0

    @property
    def mdot(self) -> float:
        return self.rho * self.q_m3s * (1.0 + self.leakage_frac)

    def channel(self) -> MeridionalChannel:
        if self.parametric is not None:
            return MeridionalChannel.parametric(*self.parametric)
        if not self.hub_r:
            raise ValueError('give either ``parametric`` or the wall polylines')
        return MeridionalChannel.from_walls(self.hub_r, self.hub_z, self.shroud_r, self.shroud_z)

    def blade(self, channel: MeridionalChannel | None=None) -> Blade:
        ch = channel or self.channel()
        d1 = float(ch.r_shroud[0] * 2.0)
        return Blade.from_design(ch, self.n_qo, self.n_stream, self.beta2_deg, self.n_blades, self.q_m3s, self.rpm, hub_ratio=0.35, thick_le=self.thick_le, thick_te=self.thick_te, D1=d1, beta1_tip_deg=float(getattr(self, 'beta1_tip_deg', None) or self.beta1_deg), theta_deg=self.theta_deg, twist=bool(self.twist), d_beta_deg=float(self.d_beta_deg), dist_law=None if self.dist_law is None else int(self.dist_law), beta_profile_deg=self.beta_profile_deg, thick_profile=self.thick_profile, n_blades_long=self.n_blades_long, splitters=tuple(self.splitters or ()), le_width=float(self.le_width))

def dist_shape(u, dist: int=0) -> np.ndarray:
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    d = int(dist)
    if d <= 0:
        return u
    if d == 1:
        return u ** 2
    if d == 2:
        return 1.0 - (1.0 - u) ** 2
    if d == 3:
        return u ** 3
    if d == 4:
        return 1.0 - (1.0 - u) ** 3
    if d == 5:
        return 0.5 * (1.0 - np.cos(np.pi * u))
    if d == 6:
        return np.sin(0.5 * np.pi * u)
    if d == 7:
        return (np.exp(2.5 * u) - 1.0) / (np.exp(2.5) - 1.0)
    if d == 8:
        return u ** 1.5
    return 1.0 - (1.0 - u) ** 1.5

from pumpython_core import thickness as _thickness
naca4_half = _thickness.naca4_half
F_PEAK = _thickness.F_PEAK
map_to_naca_x = _thickness.map_to_naca_x
shape_hat = _thickness.shape_hat
thickness_ratio_profile = _thickness.thickness_ratio_profile
thickness_profile_mm = _thickness.thickness_profile_mm

def throughflow_input(task: dict, geometry: dict, *, n_stream: int=13, n_qo: int=49, max_iter: int=120, tol: float=1e-06, le_thickness_ratio: float=LE_THICKNESS_RATIO, te_thickness_ratio: float | None=None):
    walls = geometry['walls']
    hub_r = np.asarray(walls['hub'][:, 1], float) * 0.001
    hub_z = np.asarray(walls['hub'][:, 0], float) * 0.001
    shr_r = np.asarray(walls['shroud'][:, 1], float) * 0.001
    shr_z = np.asarray(walls['shroud'][:, 0], float) * 0.001
    n_long = int(geometry['z_main'])
    n_all = int(geometry['n_blades'])
    cuts = ()
    if int(geometry['split']) >= 1:
        cuts = (float(geometry['m_cut1']),)
        if int(geometry['split']) >= 2:
            cuts = cuts + (float(geometry['m_cut2']),)
    profile = np.asarray(geometry['thick_profile_mm'], float).copy()
    t_max = max(float(profile.max()), LE_THICKNESS_MIN_MM)
    t_le = max(LE_THICKNESS_MIN_MM, 0.18, float(le_thickness_ratio) * t_max)
    te_ratio_eff = max(float(le_thickness_ratio), 0.2) if te_thickness_ratio is None else float(te_thickness_ratio)
    t_te = max(float(profile[-1]), LE_THICKNESS_MIN_MM, 0.2, te_ratio_eff * t_max)
    s = np.linspace(0.0, 1.0, profile.size)
    w_le = np.clip((LE_RAMP_FRACTION - s) / LE_RAMP_FRACTION, 0.0, 1.0) ** 2
    w_te = np.clip((s - (1.0 - LE_RAMP_FRACTION)) / LE_RAMP_FRACTION, 0.0, 1.0) ** 2
    profile = np.maximum(profile, t_le * w_le + t_te * 0.0)
    profile = np.maximum(profile, t_te * w_te)
    profile[0] = t_le
    profile[-1] = max(profile[-1], t_te)
    return ThroughflowInput(hub_r=hub_r.tolist(), hub_z=hub_z.tolist(), shroud_r=shr_r.tolist(), shroud_z=shr_z.tolist(), beta1_deg=float(geometry['beta1_deg']), beta1_tip_deg=float(geometry.get('beta1_tip_deg', geometry['beta1_deg'])), beta2_deg=float(geometry['beta2_deg']), n_blades=n_all, n_blades_long=n_long, splitters=cuts, theta_deg=float(geometry['theta_deg']), twist=bool(geometry['twist']), d_beta_deg=float(geometry['d_beta_deg']), dist_law=int(geometry['dist_law']), beta_profile_deg=None if geometry.get('beta_profile_deg') is None else list(geometry['beta_profile_deg']), thick_profile=(profile * 0.001).tolist(), thick_le=float(t_le) * 0.001, thick_te=float(profile[-1]) * 0.001, le_frac=float(geometry.get('le_frac', 0.0) or 0.0), rho=float(task['rho']), nu=float(task['nu']), rpm=float(task['rpm']), q_m3s=float(task['Q_m3s']), p_in=float(task['p_in_pa']), p_v=float(task['p_v']), n_stream=int(n_stream), n_qo=int(n_qo), max_iter=int(max_iter), tol=float(tol))

@dataclass(frozen=True)
class DesignCase:
    throughflow: object
    z_main: int
    split: int
    m_cut1: float
    m_cut2: float
    k_split: float
    le_frac: float | None = None

    def input(self):
        return self.throughflow

def mesh_spec(n_m: int=48, n_span: int=16, n_pitch: int=24, n_cap: int=4, n_ext_in: int=8, n_ext_out: int=6, wall_span: float=1.0, ext_even_split: bool=True):
    return MeshSpec(n_m=int(n_m), n_span=int(n_span), n_pitch=int(n_pitch), n_cap=int(n_cap), n_ext_in=int(n_ext_in), n_ext_out=int(n_ext_out), wall_span=float(wall_span), ext_even_split=bool(ext_even_split))
export_volute_geometry = _volute.export_volute_geometry
step7_volute = _volute.step7_volute
