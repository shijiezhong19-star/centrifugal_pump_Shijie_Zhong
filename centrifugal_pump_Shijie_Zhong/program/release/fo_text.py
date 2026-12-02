# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
from typing import Sequence

def fmt_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return format(float(value), '.15g')

def fmt_vector(values: Sequence[float]) -> str:
    return '(' + ' '.join((fmt_number(v) for v in values)) + ')'
