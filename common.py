"""
Common utilities for B5G risk-adaptive secure slicing experiments.

By: Sameer Ali | Contact: sameer43786@gmail.com
"""
from __future__ import annotations

import json
import math
from pathlib import Path

def jain_index(values):
    vals = [float(v) for v in values]
    if not vals:
        return float("nan")
    s = sum(vals)
    ss = sum(v*v for v in vals)
    if ss == 0:
        return 1.0
    return (s*s)/(len(vals)*ss)

def safe_div(a,b):
    return float("nan") if b == 0 else a/b

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)

def theoretical_model_size(U,S,R):
    # Before solver presolve.
    binary = U*S*R + U*S + U*R + U + S*R
    integer = 2*U
    continuous = U*S
    total_vars = binary + integer + continuous
    constraints = (
        U*S*R + R + U*S + 2*U*S + 2*U*S + 2*U*R
        + 2*U + U + U + S*R + 3*U + 2*S*R
    )
    return {
        "variables_total": total_vars,
        "variables_binary": binary,
        "variables_integer": integer,
        "variables_continuous": continuous,
        "constraints_total": constraints,
    }
