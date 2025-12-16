from __future__ import annotations
import numpy as np
import sympy as sp
from typing import Callable
from numerica.report import StepReport

def bisection(f: Callable[[float], float], a: float, b: float, tol: float, itmax: int, rep: StepReport):
    rep.add_title("Método de Bisección")
    rep.add("Objetivo: encontrar una raíz de $f(x)=0$ en $[a,b]$ usando cambio de signo.")
    rep.add_hr()

    fa, fb = f(a), f(b)
    rep.add(f"**Verificación de cambio de signo:**  \n- $f(a)={fa:.6e}$  \n- $f(b)={fb:.6e}$")
    if fa * fb > 0:
        raise ValueError("No hay cambio de signo en [a,b]. Bisección requiere f(a)*f(b) < 0.")

    rep.add("\n**Fórmula:**  \n$$m_k=\\frac{a_k+b_k}{2}$$")
    rep.add("**Criterio de parada:**  \n$$|m_k-m_{k-1}|<tol \\quad \\text{o} \\quad |f(m_k)|<tol$$")
    rep.add_hr()

    history = []
    m_prev = None

    for k in range(1, itmax + 1):
        m = (a + b) / 2.0
        fm = f(m)
        err = abs(m - m_prev) if m_prev is not None else np.nan

        history.append({
            "k": k,
            "a": a,
            "b": b,
            "m": m,
            "f(m)": fm,
            "|Δm|": err
        })

        rep.add(f"**Iter {k}:** $a={a:.6f}$, $b={b:.6f}$, $m={m:.10f}$, $f(m)={fm:.3e}$, $|Δm|={err:.3e}$")

        if abs(fm) < tol:
            rep.add("\n✅ **Parada:** $|f(m)|<tol$")
            return {"root": m, "f_root": fm, "iterations": k, "history": history}

        if m_prev is not None and err < tol:
            rep.add("\n✅ **Parada:** $|m_k-m_{k-1}|<tol$")
            return {"root": m, "f_root": fm, "iterations": k, "history": history}

        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm

        m_prev = m

    rep.add("\n⚠️ **Parada:** se alcanzó itmax.")
    return {"root": m, "f_root": f(m), "iterations": itmax, "history": history}

def newton_raphson(f_str: str, df_str: str, x0: float, tol: float, itmax: int, rep: StepReport):
    rep.add_title("Método de Newton-Raphson")
    rep.add("Objetivo: aproximar una raíz de $f(x)=0$ usando tangentes.")
    rep.add_hr()

    x = sp.Symbol("x")
    f_expr = sp.sympify(f_str)
    f = sp.lambdify(x, f_expr, "numpy")

    if df_str.strip() == "":
        df_expr = sp.diff(f_expr, x)
        rep.add("Derivada no proporcionada: se calcula automáticamente $f'(x)$.")
    else:
        df_expr = sp.sympify(df_str)

    df = sp.lambdify(x, df_expr, "numpy")

    rep.add("**Fórmula:**  \n$$x_{k+1}=x_k-\\frac{f(x_k)}{f'(x_k)}$$")
    rep.add("**Criterio de parada:**  \n$$|x_{k+1}-x_k|<tol \\quad \\text{o} \\quad |f(x_{k+1})|<tol$$")
    rep.add_hr()

    history = []
    xk = float(x0)

    for k in range(1, itmax + 1):
        fxk = float(f(xk))
        dfxk = float(df(xk))
        if dfxk == 0:
            raise ZeroDivisionError(f"f'(x_k)=0 en x={xk}. Newton no puede continuar.")

        x_next = xk - fxk / dfxk
        err = abs(x_next - xk)
        fx_next = float(f(x_next))

        history.append({
            "k": k,
            "x_k": xk,
            "f(x_k)": fxk,
            "f'(x_k)": dfxk,
            "x_{k+1}": x_next,
            "|Δx|": err,
            "f(x_{k+1})": fx_next
        })

        rep.add(
            f"**Iter {k}:** $x_k={xk:.10f}$, $f(x_k)={fxk:.3e}$, $f'(x_k)={dfxk:.3e}$  \n"
            f"$x_{{k+1}}={x_next:.10f}$, $|Δx|={err:.3e}$, $f(x_{{k+1}})={fx_next:.3e}$"
        )

        if abs(fx_next) < tol:
            rep.add("\n✅ **Parada:** $|f(x_{k+1})|<tol$")
            return {"root": x_next, "f_root": fx_next, "iterations": k, "history": history, "f": lambda t: float(f(t))}
        if err < tol:
            rep.add("\n✅ **Parada:** $|x_{k+1}-x_k|<tol$")
            return {"root": x_next, "f_root": fx_next, "iterations": k, "history": history, "f": lambda t: float(f(t))}

        xk = x_next

    rep.add("\n⚠️ **Parada:** se alcanzó itmax.")
    return {"root": xk, "f_root": float(f(xk)), "iterations": itmax, "history": history, "f": lambda t: float(f(t))}
