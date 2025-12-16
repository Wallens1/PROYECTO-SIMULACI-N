from __future__ import annotations
import numpy as np
import sympy as sp
from numerica.report import StepReport
from numerica.methods.linear_systems import gauss_seidel

def finite_diff_bvp_linear2(p_str: str, q_str: str, r_str: str, a: float, b: float, ya: float, yb: float, n: int, rep: StepReport):
    rep.add_title("Diferencias Finitas: BVP 2º orden lineal")
    rep.add("Problema: y'' = p(x) y' + q(x) y + r(x), con condiciones y(a)=ya, y(b)=yb.")
    rep.add_hr()

    x = sp.Symbol("x")
    p_expr = sp.sympify(p_str)
    q_expr = sp.sympify(q_str)
    r_expr = sp.sympify(r_str)
    p = sp.lambdify(x, p_expr, "numpy")
    q = sp.lambdify(x, q_expr, "numpy")
    r = sp.lambdify(x, r_expr, "numpy")

    xs = np.linspace(a, b, n)
    h = xs[1] - xs[0]

    rep.add(f"1) Discretización: n={n} nodos, h=(b-a)/(n-1) = {h:.6g}")
    rep.add("2) Aproximaciones centrales:")
    rep.add("   y''(x_i) ≈ (y_{i-1} - 2y_i + y_{i+1})/h^2")
    rep.add("   y'(x_i)  ≈ (y_{i+1} - y_{i-1})/(2h)")
    rep.add("3) Sustituyendo en la ecuación, se obtiene un sistema lineal tridiagonal para y_1..y_{n-2}.")
    rep.add_hr()

    # Sistema para incógnitas internas
    m = n - 2
    A = np.zeros((m, m), dtype=float)
    B = np.zeros(m, dtype=float)

    for i in range(1, n-1):
        xi = xs[i]
        pi = float(p(xi))
        qi = float(q(xi))
        ri = float(r(xi))

        # Coeficientes de y_{i-1}, y_i, y_{i+1}
        a_im1 = (1.0 / h**2) + (pi / (2.0*h))
        a_i   = (-2.0 / h**2) - qi
        a_ip1 = (1.0 / h**2) - (pi / (2.0*h))

        row = i - 1  # 0..m-1
        if row - 1 >= 0:
            A[row, row-1] = a_im1
        else:
            # y_0 conocido (ya)
            B[row] -= a_im1 * ya

        A[row, row] = a_i

        if row + 1 < m:
            A[row, row+1] = a_ip1
        else:
            # y_{n-1} conocido (yb)
            B[row] -= a_ip1 * yb

        B[row] += ri

    rep.add("4) Sistema A y = B para valores internos:")
    rep.add(f"A=\n{A}")
    rep.add(f"B=\n{B}")
    rep.add_hr()

    # Resolver (usamos Gauss-Seidel con reporte “externo” limpio)
    subrep = StepReport("Resolución del sistema (Gauss-Seidel interno)")
    sol_lin = gauss_seidel(A, B, x0=None, tol=1e-12, itmax=20000, rep=subrep)
    rep.add("5) Se resuelve el sistema lineal (se omiten iteraciones internas por brevedad en este módulo).")
    rep.add(f"   Convergió en {sol_lin['iterations']} iteraciones, ||Δx||∞={sol_lin['err']:.3e}")

    y_internal = sol_lin["x"]
    y = np.zeros(n, dtype=float)
    y[0] = ya
    y[-1] = yb
    y[1:-1] = y_internal

    rep.add_hr()
    rep.add("✅ Resultado: vector y en nodos x_i (incluye fronteras).")

    return {"x": xs, "y": y}
