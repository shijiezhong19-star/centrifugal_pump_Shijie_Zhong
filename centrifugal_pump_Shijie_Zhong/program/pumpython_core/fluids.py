# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import math
import numpy as np
G = 9.80665
TWO_PI = 2.0 * math.pi
A_SOUND_FUEL = 1300.0
MEDIA_LIBRARY = {'RP-3': {'label': 'RP-3 / Jet A-1 aviation kerosene', 'rho_kg_m3': ((-40, 826.0), (-30, 818.5), (-20, 811.0), (-10, 803.5), (0, 796.1), (10, 788.5), (20, 780.9), (30, 773.3), (40, 765.7), (50, 757.9), (60, 750.3), (70, 742.7), (80, 735.0), (90, 727.3), (100, 719.6), (110, 711.8), (120, 704.0)), 'nu_mm2_s': ((-40, 5.43), (-30, 4.09), (-20, 3.15), (-10, 2.48), (0, 1.98), (10, 1.64), (20, 1.44), (30, 1.25), (40, 1.1), (50, 0.98), (60, 0.88), (70, 0.79), (80, 0.71), (90, 0.65), (100, 0.6), (110, 0.55), (120, 0.51)), 'pv_pa': ((-40, 30.0), (-35, 50.0), (-20, 150.0), (15, 2000.0), (40, 7000.0), (150, 40000.0), (170, 90000.0)), 'T_freeze_C': -47.0, 'T_boil_C': 175.0, 'T_confident_C': (-35.0, 40.0), 'source': 'RP-3/Jet A-1 measured property tables (rho, nu) + ASTM D86 initial-boiling p_v anchors'}, 'water': {'label': 'water (liquid, 0-120 C)', 'rho_kg_m3': ((0, 999.8), (10, 999.7), (20, 998.2), (30, 995.6), (40, 992.2), (50, 988.0), (60, 983.2), (70, 977.8), (80, 971.8), (90, 965.3), (100, 958.4), (110, 951.0), (120, 943.1)), 'nu_mm2_s': ((0, 1.792), (10, 1.307), (20, 1.004), (30, 0.801), (40, 0.658), (50, 0.553), (60, 0.475), (70, 0.413), (80, 0.365), (90, 0.326), (100, 0.294), (110, 0.268), (120, 0.246)), 'pv_pa': ((0, 611.0), (20, 2339.0), (40, 7384.0), (60, 19950.0), (80, 47410.0), (100, 101420.0), (120, 198500.0)), 'T_freeze_C': 0.0, 'T_boil_C': 100.0, 'T_confident_C': (5.0, 95.0), 'source': 'standard water property table (0-120 C)'}}
DEFAULT_INPUT_DATA = {'p_in_mpa': 1.0, 'p_out_mpa': 3.0, 'm_kgh': 20000.0, 'rpm': 8000.0, 'medium': 'RP-3', 'T_C': 15.0}

def _table_xy(table):
    arr = np.asarray(table, dtype=float)
    return (arr[:, 0], arr[:, 1])

def _interp_linear(x: float, table) -> float:
    (xs, ys) = _table_xy(table)
    return float(np.interp(float(x), xs, ys))

def _interp_arrhenius(x: float, table, x_is_temperature: bool=True) -> float:
    (xs, ys) = _table_xy(table)
    x = float(x)
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    u = 1.0 / (x + 273.15) if x_is_temperature else 1.0 / x
    us = 1.0 / (xs + 273.15) if x_is_temperature else 1.0 / xs
    order = np.argsort(us)
    (us, ys) = (us[order], ys[order])
    i = int(np.clip(np.searchsorted(us, u) - 1, 0, len(us) - 2))
    w = (u - us[i]) / (us[i + 1] - us[i])
    return float(math.exp(math.log(ys[i]) + w * (math.log(ys[i + 1]) - math.log(ys[i]))))

def medium_properties(medium: str, T_C: float) -> dict:
    key = str(medium)
    if key not in MEDIA_LIBRARY:
        raise ValueError(f'medium {key!r} is not in the library; choices: {sorted(MEDIA_LIBRARY)}')
    lib = MEDIA_LIBRARY[key]
    temperature = float(T_C)
    rho = _interp_linear(temperature, lib['rho_kg_m3'])
    nu = _interp_arrhenius(temperature, lib['nu_mm2_s']) * 1e-06
    p_v = _interp_arrhenius(temperature, lib['pv_pa'])
    warnings = []
    temperatures = _table_xy(lib['rho_kg_m3'])[0]
    (t_lo, t_hi) = (temperatures[0], temperatures[-1])
    if temperature < t_lo or temperature > t_hi:
        warnings.append(f'working temperature {temperature:.1f} C is outside the {key} table {t_lo:.0f}...{t_hi:.0f} C; using the endpoint (no extrapolation)')
    if temperature <= float(lib['T_freeze_C']):
        warnings.append(f"temperature {temperature:.1f} C is below the freezing point {lib['T_freeze_C']:.0f} C: the single-phase liquid assumption fails")
    if temperature >= 0.95 * float(lib['T_boil_C']):
        warnings.append(f"temperature {temperature:.1f} C is near the boiling point {lib['T_boil_C']:.0f} C: p_v is composition-sensitive")
    return {'medium': key, 'label': lib['label'], 'T_C': temperature, 'T_K': temperature + 273.15, 'rho': rho, 'nu': nu, 'mu': rho * nu, 'p_v': p_v, 'T_freeze_C': lib['T_freeze_C'], 'T_boil_C': lib['T_boil_C'], 'T_confident_C': lib['T_confident_C'], 'source': lib['source'], 'warnings': warnings}

def normalize_operating_point(input_data: dict) -> dict:
    messages: list[str] = []
    required = ('p_in_mpa', 'p_out_mpa', 'm_kgh', 'rpm', 'medium', 'T_C')
    missing = [key for key in required if input_data.get(key) is None]
    if missing:
        return {'ok': False, 'messages': [f"missing inputs: {', '.join(missing)}"]}
    try:
        p_in = float(input_data['p_in_mpa'])
        p_out = float(input_data['p_out_mpa'])
        m_kgh = float(input_data['m_kgh'])
        rpm = float(input_data['rpm'])
        temperature = float(input_data['T_C'])
    except (TypeError, ValueError):
        return {'ok': False, 'messages': ['inputs are not numeric']}
    if not all((math.isfinite(value) for value in (p_in, p_out, m_kgh, rpm, temperature))):
        return {'ok': False, 'messages': ['inputs must be finite numbers (not NaN/Inf)']}
    if temperature <= -273.15:
        return {'ok': False, 'messages': [f'temperature must be above absolute zero -273.15 C, got {temperature} C']}
    medium = str(input_data['medium'])
    if medium not in MEDIA_LIBRARY:
        return {'ok': False, 'messages': [f'medium {medium!r} is not in the library; choices: {sorted(MEDIA_LIBRARY)}']}
    if not p_in > 0.0:
        messages.append('inlet absolute pressure must be > 0 (absolute, not gauge)')
    if not p_out > p_in:
        messages.append('outlet absolute pressure must exceed the inlet absolute pressure')
    if not m_kgh > 0.0:
        messages.append('mass flow must be > 0')
    if not rpm > 0.0:
        messages.append('rotational speed must be > 0')
    properties = medium_properties(medium, temperature)
    messages.extend(properties['warnings'])
    if messages and (p_out <= p_in or m_kgh <= 0.0 or rpm <= 0.0 or (p_in <= 0.0)):
        return {'ok': False, 'messages': messages}
    omega = TWO_PI * rpm / 60.0
    dp = (p_out - p_in) * 1000000.0
    rho = properties['rho']
    head = dp / (rho * G)
    flow_rate = m_kgh / 3600.0 / rho
    return {'ok': True, 'messages': messages, 'p_in_pa': p_in * 1000000.0, 'p_out_pa': p_out * 1000000.0, 'p_in_mpa': p_in, 'p_out_mpa': p_out, 'dp_pa': dp, 'm_kgh': m_kgh, 'mdot_kg_s': m_kgh / 3600.0, 'rpm': rpm, 'omega': omega, 'medium': medium, 'medium_label': properties['label'], 'T_C': temperature, 'rho': rho, 'nu': properties['nu'], 'mu': properties['mu'], 'p_v': properties['p_v'], 'Q_m3s': flow_rate, 'H_spec_m': head, 'u_sound': A_SOUND_FUEL, 'property_source': properties['source']}
step1_normalize = normalize_operating_point
