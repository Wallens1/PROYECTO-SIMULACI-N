from __future__ import annotations
from typing import List, Tuple
import numpy as np
from numerica.report import StepReport

def least_squares_poly(points: List[Tuple[float, float]], degree: int, rep: StepReport):
    rep.add_title("Mínimos Cuadrados: Ajuste Polinomial")
    rep.add("Objetivo: ajustar un polinomio p(x) de grado d que minimice Σ (y_i - p(x_i))^2.")
    rep.add_hr()

    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    m = len(points)
    d = degree
    if d < 0:
        raise ValueError("El grado debe ser >= 0.")
    if m < d + 1:
        raise ValueError("Se requieren al menos d+1 puntos para ajustar un polinomio de grado d.")

    # Matriz de Vandermonde (col: x^0..x^d)
    V = np.vander(xs, N=d+1, increasing=True)

    rep.add("1) Matriz de diseño (Vandermonde): V_{i,k} = x_i^k")
    rep.add(f"   Dim(V) = {V.shape}  (m x (d+1))")
    rep.add("2) Ecuaciones normales:\n   (V^T V) a = V^T y")
    rep.add_hr()

    VT_V = V.T @ V
    VT_y = V.T @ ys
    rep.add("Sustitución numérica:")
    rep.add(f"   V^T V =\n{VT_V}")
    rep.add(f"   V^T y =\n{VT_y}")

    a = np.linalg.solve(VT_V, VT_y)  # coeficientes a0..ad
    rep.add_hr()
    rep.add("3) Solución de coeficientes a:")
    rep.add("   a = (V^T V)^{-1} (V^T y)")
    rep.add(f"   a = {a}")

    def p(x: float) -> float:
        powers = np.array([x**k for k in range(d+1)], dtype=float)
        return float(np.dot(a, powers))

    # Error SSE
    residuals = ys - np.array([p(x) for x in xs], dtype=float)
    sse = float(np.sum(residuals**2))
    rep.add(f"\n4) Error SSE = Σ (y_i - p(x_i))^2 = {sse:.6g}")

    return {"coeffs": a, "poly_func": p, "sse": sse}
