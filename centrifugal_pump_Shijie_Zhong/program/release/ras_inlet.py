# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import numpy as np
_C_MU = 0.09
_LENGTH_SCALE_COEFF = 0.07
_TINY = 1e-30

def _positive_finite(value: float, name: str) -> float:
    out = float(value)
    if not np.isfinite(out) or out <= 0.0:
        raise ValueError(f'{name} must be a finite positive number, got {value!r}')
    return out

def hydraulic_diameter(area: float, perimeter: float) -> float:
    area_val = _positive_finite(area, 'section area')
    perimeter_val = _positive_finite(perimeter, 'wetted perimeter')
    return float(4.0 * area_val / perimeter_val)

def estimate_inlet_turbulence(q_m3s: float, area_in_m2: float, nu_m2s: float, d_hyd_m: float, *, intensity: float=0.05, mode: str='length_scale', eddy_viscosity_ratio: float=10.0) -> dict:
    q_val = _positive_finite(q_m3s, 'volume flow q_m3s')
    area_val = _positive_finite(area_in_m2, 'inlet area area_in_m2')
    nu_val = _positive_finite(nu_m2s, 'kinematic viscosity nu_m2s')
    d_hyd_val = _positive_finite(d_hyd_m, 'hydraulic diameter d_hyd_m')
    intensity_val = float(intensity)
    if not np.isfinite(intensity_val) or not 0.001 <= intensity_val <= 0.5:
        raise ValueError('turbulence intensity intensity should be inside [0.001, 0.5] range')
    u_in = q_val / area_val
    k_in = 1.5 * (intensity_val * u_in) ** 2
    length_scale = None
    ratio_echo = None
    if mode == 'length_scale':
        length_scale = _LENGTH_SCALE_COEFF * d_hyd_val
        omega_in = float(np.sqrt(k_in)) / (_C_MU ** 0.25 * length_scale)
        nut_in = k_in / max(omega_in, _TINY)
        source = 'k=1.5*(I*U)^2, omega=sqrt(k)/(C_mu^0.25*0.07*D_h)'
    elif mode == 'viscosity_ratio':
        ratio_echo = _positive_finite(eddy_viscosity_ratio, 'eddy-viscosity ratio')
        nut_in = ratio_echo * nu_val
        omega_in = k_in / max(nut_in, _TINY)
        source = 'k=1.5*(I*U)^2, omega=k/(nu*(nut/nu))'
    else:
        raise ValueError(f"unknown mode={mode!r}, supports only 'length_scale' or 'viscosity_ratio'")
    assumptions = ['isotropic-turbulence assumption: k = 1.5*(I*U)^2, U uses the section-mean speed Q/A_in', f'turbulence intensity I = {intensity_val:g} is an engineering assumption, not a measurement, not a measurement; a clean inflow may use 0.01–0.05', 'C_mu = 0.09 is the standard two-equation model constant (k-epsilon/k-omega across the model family)']
    if mode == 'length_scale':
        assumptions.append('l = 0.07*D_h is the fully developed pipe-flow mixing-length upper bound, and is an engineering approximation for a pump inlet that is not fully developed')
    else:
        assumptions.append(f'eddy-viscosity ratio nut/nu = {ratio_echo:g} is an engineering assumption, not a measurement (internal flows often use 1–10), not a measurement')
    return {'u_in_ms': float(u_in), 'k_m2s2': float(k_in), 'omega_1s': float(omega_in), 'nut_m2s': float(nut_in), 'intensity': intensity_val, 'mode': mode, 'eddy_viscosity_ratio': ratio_echo, 'length_scale_m': None if length_scale is None else float(length_scale), 'c_mu': _C_MU, 'formula_source': source, 'assumptions': assumptions}
