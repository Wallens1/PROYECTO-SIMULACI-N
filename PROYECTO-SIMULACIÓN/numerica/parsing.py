from __future__ import annotations
import numpy as np
import sympy as sp
from typing import Callable, List, Tuple

def parse_function_1d(expr: str) -> Callable[[float], float]:
    x = sp.Symbol("x")
    parsed = sp.sympify(expr)
    f_lam = sp.lambdify(x, parsed, "numpy")
    def f(v: float) -> float:
        return float(f_lam(v))
    return f

def parse_points(s: str) -> List[Tuple[float, float]]:
    pts = []
    for pair in s.split(";"):
        pair = pair.strip()
        if not pair:
            continue
        x_str, y_str = pair.split(",")
        pts.append((float(x_str.strip()), float(y_str.strip())))
    return pts

def parse_matrix_vector(A_str: str, b_str: str):
    rows = []
    for r in A_str.split(";"):
        r = r.strip()
        if not r:
            continue
        rows.append([float(v.strip()) for v in r.split(",")])
    A = np.array(rows, dtype=float)
    b = np.array([float(v.strip()) for v in b_str.split(",")], dtype=float)
    return A, b

def parse_vector(v_str: str, n: int | None = None):
    x = np.array([float(v.strip()) for v in v_str.split(",")], dtype=float)
    if n is not None and len(x) != n:
        raise ValueError(f"Vector debe tener longitud {n}, pero tiene {len(x)}")
    return x

def parse_system_functions(equations: List[str], n: int):
    xs = sp.symbols("x1:"+str(n+1))  # x1..xn
    funcs = []
    for eq in equations:
        expr = sp.sympify(eq)
        lam = sp.lambdify(xs, expr, "numpy")
        funcs.append(lam)
    # retorna lista de callables: f_i(xvec)->float
    def wrap(lam):
        def f(x):
            return float(lam(*x))
        return f
    return [wrap(l) for l in funcs]
