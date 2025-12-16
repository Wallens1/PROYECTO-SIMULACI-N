from __future__ import annotations
from typing import List, Tuple, Callable
import numpy as np
from numerica.report import StepReport

def lagrange_interpolation(points: List[Tuple[float, float]], x_eval: float | None, rep: StepReport):
    rep.add_title("Interpolación de Lagrange")
    rep.add("Objetivo: construir P(x) que pasa exactamente por los puntos dados.")
    rep.add_hr()

    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    n = len(points)

    rep.add("1) Polinomio de Lagrange:")
    rep.add("   P(x) = Σ_{i=0}^{n-1} y_i L_i(x)")
    rep.add("   L_i(x) = Π_{j≠i} (x-x_j)/(x_i-x_j)")
    rep.add_hr()

    def P(x: float) -> float:
        total = 0.0
        for i in range(n):
            Li = 1.0
            for j in range(n):
                if j != i:
                    Li *= (x - xs[j]) / (xs[i] - xs[j])
            total += ys[i] * Li
        return float(total)

    # Paso a paso para un x_eval (si existe)
    if x_eval is not None:
        rep.add(f"2) Evaluación numérica en x={x_eval}:")
        for i in range(n):
            terms = []
            Li = 1.0
            for j in range(n):
                if j != i:
                    num = (x_eval - xs[j])
                    den = (xs[i] - xs[j])
                    terms.append(f"({num:.6g}/{den:.6g})")
                    Li *= num / den
            rep.add(f"   L_{i}({x_eval}) = " + " * ".join(terms) + f" = {Li:.10f}")
        rep.add(f"\n   P({x_eval}) = Σ y_i L_i = {P(x_eval):.10f}")

    return {"poly_func": P, "y_eval": (P(x_eval) if x_eval is not None else None)}

def newton_interpolation(points: List[Tuple[float, float]], x_eval: float | None, rep: StepReport):
    rep.add_title("Interpolación de Newton (Diferencias divididas)")
    rep.add("Objetivo: construir P(x) usando una tabla de diferencias divididas.")
    rep.add_hr()

    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    n = len(points)

    # Tabla de diferencias divididas
    dd = np.zeros((n, n), dtype=float)
    dd[:, 0] = ys
    for j in range(1, n):
        for i in range(n - j):
            dd[i, j] = (dd[i+1, j-1] - dd[i, j-1]) / (xs[i+j] - xs[i])

    rep.add("1) Diferencias divididas:")
    for j in range(n):
        col = [f"{dd[i, j]:.6g}" for i in range(n - j)]
        rep.add(f"   orden {j}: " + ", ".join(col))

    a = dd[0, :]  # coeficientes
    rep.add_hr()
    rep.add("2) Forma de Newton:")
    rep.add("   P(x)=a0 + a1(x-x0) + a2(x-x0)(x-x1)+ ...")
    rep.add("   donde a_k = dd[0,k]")
    rep.add("Coeficientes a_k: " + ", ".join([f"a{j}={a[j]:.6g}" for j in range(n)]))

    def P(x: float) -> float:
        total = a[0]
        prod = 1.0
        for k in range(1, n):
            prod *= (x - xs[k-1])
            total += a[k] * prod
        return float(total)

    if x_eval is not None:
        rep.add_hr()
        rep.add(f"3) Evaluación en x={x_eval}:")
        total = a[0]
        prod = 1.0
        rep.add(f"   término 0: a0 = {a[0]:.10f}")
        for k in range(1, n):
            prod *= (x_eval - xs[k-1])
            term = a[k] * prod
            total += term
            rep.add(f"   término {k}: a{k}*Π(x-xi) = {a[k]:.6g} * {prod:.10f} = {term:.10f}")
        rep.add(f"\n   P({x_eval}) = {total:.10f}")

    return {"poly_func": P, "y_eval": (P(x_eval) if x_eval is not None else None)}
