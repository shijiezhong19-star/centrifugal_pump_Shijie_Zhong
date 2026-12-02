# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import numpy as np
NACA_A = (0.2969, -0.126, -0.3516, 0.2843, -0.1036)
NACA_S_T = 0.3
(S_T_MIN, S_T_MAX) = (0.15, 0.7)
T_TE_RATIO_MAX = 0.85

def naca4_half(x) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    (a0, a1, a2, a3, a4) = NACA_A
    return a0 * np.sqrt(x) + a1 * x + a2 * x ** 2 + a3 * x ** 3 + a4 * x ** 4
F_PEAK = float(naca4_half(NACA_S_T))

def map_to_naca_x(s, s_t: float) -> np.ndarray:
    s = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
    st = float(s_t)
    num = NACA_S_T * (1.0 - st) * s
    den = NACA_S_T * (1.0 - st) + (st - NACA_S_T) * (1.0 - s)
    return num / np.maximum(den, 1e-12)

def shape_hat(s, s_t: float) -> np.ndarray:
    return naca4_half(map_to_naca_x(s, s_t)) / F_PEAK

def thickness_ratio_profile(s, s_t: float=NACA_S_T, t_te_ratio: float=0.0) -> np.ndarray:
    r = float(np.clip(t_te_ratio, 0.0, T_TE_RATIO_MAX))
    st = float(np.clip(s_t, S_T_MIN, S_T_MAX))
    s = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
    return (1.0 - r * st) * shape_hat(s, st) + r * s

def thickness_profile_mm(t_max_mm: float, s_t: float, t_te_ratio: float, n: int=129) -> list:
    s = np.linspace(0.0, 1.0, int(n))
    return (float(t_max_mm) * thickness_ratio_profile(s, s_t, t_te_ratio)).tolist()
