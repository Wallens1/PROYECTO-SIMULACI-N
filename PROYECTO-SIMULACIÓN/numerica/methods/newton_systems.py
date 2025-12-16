from __future__ import annotations
import numpy as np
from numerica.report import StepReport
from numerica.utils.linalg import inf_norm

def jacobian_fd(funcs, x, eps=1e-8):
    n = len(x)
    J = np.zeros((n, n), dtype=float)
    fx = np.array([f(x) for f in funcs], dtype=float)
    for j in range(n):
        x2 = x.copy()
        x2[j] += eps
        fx2 = np.array([f(x2) for f in funcs], dtype=float)
        J[:, j] = (fx2 - fx) / eps
    return J, fx

def newton_systems(funcs, x0: np.ndarray, tol: float, itmax: int, rep: StepReport):
    rep.add_title("Newton para Sistemas No Lineales")
    rep.add("Objetivo: resolver $F(x)=0$ en $\\mathbb{R}^n$ usando Jacobiano (numérico).")
    rep.add_hr()

    rep.add("**Iteración:**  \n$$J(x_k)\\,\\Delta x_k=-F(x_k),\\quad x_{k+1}=x_k+\\Delta x_k$$")
    rep.add("**Parada:**  \n$$\\|\\Delta x\\|_\\infty<tol \\quad \\text{o} \\quad \\|F(x)\\|_\\infty<tol$$")
    rep.add_hr()

    history = []
    xk = x0.astype(float).copy()

    for k in range(1, itmax + 1):
        J, Fx = jacobian_fd(funcs, xk)
        fnorm = inf_norm(Fx)

        try:
            dx = np.linalg.solve(J, -Fx)
        except np.linalg.LinAlgError:
            raise ValueError("Jacobiano singular o mal condicionado en esta iteración.")

        err = inf_norm(dx)
        x_next = xk + dx

        history.append({
            "k": k,
            "x_k": xk.copy(),
            "F(x_k)": Fx.copy(),
            "||F||∞": fnorm,
            "Δx": dx.copy(),
            "||Δx||∞": err,
            "x_{k+1}": x_next.copy()
        })

        rep.add(f"**Iter {k}:** $x_k={xk}$, $\\|F\\|_\\infty={fnorm:.3e}$, $\\|Δx\\|_\\infty={err:.3e}$")

        if fnorm < tol:
            rep.add("\n✅ **Parada:** $\\|F(x)\\|_\\infty<tol$")
            return {"x": xk, "iterations": k, "fnorm": fnorm, "history": history}

        if err < tol:
            rep.add("\n✅ **Parada:** $\\|Δx\\|_\\infty<tol$")
            Fx_next = np.array([f(x_next) for f in funcs], dtype=float)
            return {"x": x_next, "iterations": k, "fnorm": inf_norm(Fx_next), "history": history}

        xk = x_next

    rep.add("\n⚠️ **Parada:** se alcanzó itmax.")
    Fx_end = np.array([f(xk) for f in funcs], dtype=float)
    return {"x": xk, "iterations": itmax, "fnorm": inf_norm(Fx_end), "history": history}
