from __future__ import annotations
import numpy as np
from numerica.report import StepReport
from numerica.utils.linalg import inf_norm, is_diagonally_dominant

def jacobi(A: np.ndarray, b: np.ndarray, x0, tol: float, itmax: int, rep: StepReport):
    rep.add_title("Método de Jacobi (A x = b)")
    rep.add("Objetivo: resolver $Ax=b$ por iteraciones desacopladas.")
    rep.add_hr()

    n = len(b)
    x = np.zeros(n) if x0 is None else x0.astype(float).copy()
    D = np.diag(A)
    if np.any(D == 0):
        raise ValueError("Jacobi requiere diagonal sin ceros (A_ii != 0).")
    R = A - np.diagflat(D)

    rep.add("**Iteración Jacobi:**  \n$$x^{(k+1)}=D^{-1}(b-Rx^{(k)})$$")
    rep.add("**Parada:**  \n$$\\|x^{(k+1)}-x^{(k)}\\|_\\infty<tol$$")
    rep.add(f"**Dominancia diagonal (sugerido):** {is_diagonally_dominant(A)}")
    rep.add_hr()

    history = []
    for k in range(1, itmax + 1):
        x_new = (b - R @ x) / D
        err = inf_norm(x_new - x)
        history.append({"k": k, "x": x_new.copy(), "||Δx||∞": err})
        rep.add(f"**Iter {k}:** $x={x_new}$, $\\|Δx\\|_\\infty={err:.3e}$")
        if err < tol:
            rep.add("\n✅ **Parada:** convergencia alcanzada.")
            return {"x": x_new, "iterations": k, "err": err, "history": history}
        x = x_new

    rep.add("\n⚠️ **Parada:** se alcanzó itmax.")
    return {"x": x, "iterations": itmax, "err": inf_norm((b - R @ x) / D - x), "history": history}

def gauss_seidel(A: np.ndarray, b: np.ndarray, x0, tol: float, itmax: int, rep: StepReport):
    rep.add_title("Método de Gauss-Seidel (A x = b)")
    rep.add("Objetivo: resolver $Ax=b$ usando actualizaciones inmediatas (más rápido que Jacobi en muchos casos).")
    rep.add_hr()

    n = len(b)
    x = np.zeros(n) if x0 is None else x0.astype(float).copy()
    if np.any(np.diag(A) == 0):
        raise ValueError("Gauss-Seidel requiere A_ii != 0.")

    rep.add("**Iteración (por componentes):**  \n"
            "$$x_i^{(k+1)}=\\frac{1}{A_{ii}}\\Big(b_i-\\sum_{j<i}A_{ij}x_j^{(k+1)}-\\sum_{j>i}A_{ij}x_j^{(k)}\\Big)$$")
    rep.add("**Parada:**  \n$$\\|x^{(k+1)}-x^{(k)}\\|_\\infty<tol$$")
    rep.add(f"**Dominancia diagonal (sugerido):** {is_diagonally_dominant(A)}")
    rep.add_hr()

    history = []
    for k in range(1, itmax + 1):
        x_old = x.copy()
        for i in range(n):
            s1 = np.dot(A[i, :i], x[:i])
            s2 = np.dot(A[i, i+1:], x_old[i+1:])
            x[i] = (b[i] - s1 - s2) / A[i, i]
        err = inf_norm(x - x_old)
        history.append({"k": k, "x": x.copy(), "||Δx||∞": err})
        rep.add(f"**Iter {k}:** $x={x}$, $\\|Δx\\|_\\infty={err:.3e}$")
        if err < tol:
            rep.add("\n✅ **Parada:** convergencia alcanzada.")
            return {"x": x, "iterations": k, "err": err, "history": history}

    rep.add("\n⚠️ **Parada:** se alcanzó itmax.")
    return {"x": x, "iterations": itmax, "err": err, "history": history}
