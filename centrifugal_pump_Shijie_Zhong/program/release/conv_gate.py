# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import numpy as np

def evaluate_convergence_gate(residuals_final: dict | None, mdot_in_kg_s: float | None, mdot_out_kg_s: float | None, outlet_backflow_frac: float | None, torque_series_nm: np.ndarray | None, *, residual_limit: float=0.0001, mass_imbalance_limit: float=0.005, backflow_limit: float=0.15, torque_window: int=100, torque_rel_span_limit: float=0.005, torque_cv_limit: float=0.002) -> dict:
    if torque_window < 1 or int(torque_window) != torque_window:
        raise ValueError('torque_window must be a positive integer (the plan suggests W≥100 steps)')
    for (limit_name, limit_value) in (('residual_limit', residual_limit), ('mass_imbalance_limit', mass_imbalance_limit), ('backflow_limit', backflow_limit), ('torque_rel_span_limit', torque_rel_span_limit), ('torque_cv_limit', torque_cv_limit)):
        if not np.isfinite(limit_value) or limit_value < 0.0:
            raise ValueError(f'{limit_name} must be a non-negative finite number, must not be set to an illegal value')
    checks: dict = {}
    if not residuals_final:
        checks['residuals'] = {'status': 'unknown', 'reason': 'missing solverInfo residual reading'}
    else:
        parsed: dict = {}
        bad_eq = None
        for (eq_name, raw_value) in residuals_final.items():
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                bad_eq = eq_name
                break
            if not np.isfinite(value) or value < 0.0:
                bad_eq = eq_name
                break
            parsed[eq_name] = value
        if bad_eq is not None:
            checks['residuals'] = {'status': 'unknown', 'reason': f'equation {bad_eq} residual sample is missing or invalid (non-finite/negative), does not count as a pass'}
        else:
            (worst_eq, worst_val) = max(parsed.items(), key=lambda kv: kv[1])
            checks['residuals'] = {'status': 'pass' if worst_val <= float(residual_limit) else 'fail', 'worst_eq': worst_eq, 'worst_value': float(worst_val), 'limit': float(residual_limit)}
    if mdot_in_kg_s is None or mdot_out_kg_s is None:
        checks['mass_balance'] = {'status': 'unknown', 'reason': 'missing inlet//outlet flow reading'}
    else:
        mdot_in = float(mdot_in_kg_s)
        mdot_out = float(mdot_out_kg_s)
        if not (np.isfinite(mdot_in) and np.isfinite(mdot_out)):
            checks['mass_balance'] = {'status': 'unknown', 'reason': 'inlet/outlet-flow sample is not finite, and is treated as missing'}
        else:
            denom = max(abs(mdot_in), abs(mdot_out), 1e-30)
            imbalance = abs(abs(mdot_in) - abs(mdot_out)) / denom
            checks['mass_balance'] = {'status': 'pass' if imbalance <= float(mass_imbalance_limit) else 'fail', 'imbalance': float(imbalance), 'limit': float(mass_imbalance_limit)}
    if outlet_backflow_frac is None:
        checks['backflow'] = {'status': 'unknown', 'reason': 'missing outlet backflow area fraction'}
    else:
        backflow_frac = float(outlet_backflow_frac)
        if not np.isfinite(backflow_frac) or backflow_frac < 0.0 or backflow_frac > 1.0:
            checks['backflow'] = {'status': 'unknown', 'reason': 'outlet backflow-area fraction is invalid (non-finite or not inside [0,1] in)'}
        else:
            checks['backflow'] = {'status': 'pass' if backflow_frac <= float(backflow_limit) else 'fail', 'value': backflow_frac, 'limit': float(backflow_limit)}
    window = int(torque_window)
    tail = None
    if torque_series_nm is not None:
        try:
            series = np.asarray(torque_series_nm, dtype=float).ravel()
        except (TypeError, ValueError):
            series = None
        if series is not None and series.size >= window:
            tail = series[-window:]
    if tail is None:
        checks['torque_stability'] = {'status': 'unknown', 'reason': f'torque series is missing or shorter than {window} steps'}
    elif not np.all(np.isfinite(tail)):
        checks['torque_stability'] = {'status': 'unknown', 'reason': 'torque window contains a non-finite sample, and is treated as missing'}
    else:
        mean_nm = float(np.mean(tail))
        mean_abs = max(abs(mean_nm), 1e-30)
        rel_span = float(np.max(tail) - np.min(tail)) / mean_abs
        cv = float(np.std(tail)) / mean_abs
        stable = rel_span <= float(torque_rel_span_limit) and cv <= float(torque_cv_limit)
        checks['torque_stability'] = {'status': 'pass' if stable else 'fail', 'mean_nm': mean_nm, 'rel_span': rel_span, 'cv': cv, 'limits': {'rel_span': float(torque_rel_span_limit), 'cv': float(torque_cv_limit)}}
    all_passed = all((item['status'] == 'pass' for item in checks.values()))
    return {'ok': bool(all_passed), 'checks': checks}
