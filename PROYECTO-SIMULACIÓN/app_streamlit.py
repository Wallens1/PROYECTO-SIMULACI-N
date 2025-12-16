import streamlit as st
import numpy as np
import pandas as pd

from numerica.ui_theme import apply_theme, card, badge_row, kpi, step_block
from numerica.report import StepReport
from numerica.parsing import (
    parse_function_1d, parse_points, parse_matrix_vector, parse_vector, parse_system_functions
)
from numerica.utils.validation import (
    validate_tol_iter, validate_interval, validate_square_matrix, validate_points
)

from numerica.methods.roots import bisection, newton_raphson
from numerica.methods.linear_systems import jacobi, gauss_seidel
from numerica.methods.interpolation import lagrange_interpolation, newton_interpolation
from numerica.methods.least_squares import least_squares_poly
from numerica.methods.finite_differences_bvp import finite_diff_bvp_linear2
from numerica.methods.newton_systems import newton_systems

from numerica.plotting import (
    plot_function_root_fig,
    plot_interpolation_fig,
    plot_least_squares_fig,
    plot_bvp_solution_fig
)

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="Métodos Numéricos – Calculadora Académica",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()

# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------
st.markdown("# 📐 Calculadora Académica de Métodos Numéricos")
st.markdown(
    "Interfaz diseñada para **explicar paso a paso** (fórmulas, sustitución numérica, iteraciones, criterio de parada) "
    "y producir **tablas + gráficas**"
)
st.divider()

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Panel de Control")
    st.caption("Selecciona el método y usa presets para ejemplos rápidos.")

    method = st.selectbox(
        "Método",
        [
            "Bisección (Raíces)",
            "Newton-Raphson (Raíces)",
            "Jacobi (Sistemas lineales)",
            "Gauss-Seidel (Sistemas lineales)",
            "Interpolación Lagrange",
            "Interpolación Newton",
            "Mínimos Cuadrados (Polinomio)",
            "Diferencias Finitas (BVP 2º orden lineal)",
            "Newton (Sistemas no lineales)",
        ],
        index=0
    )

    st.markdown("### 🎛️ Opciones de Presentación")
    show_theory = st.toggle("Mostrar teoría (objetivo + fórmulas)", value=True)
    show_steps = st.toggle("Mostrar paso a paso segmentado", value=True)
    show_table = st.toggle("Mostrar tablas (iteraciones / datos)", value=True)
    show_plot = st.toggle("Mostrar gráfica", value=True)

    st.markdown("### 🧪 Presets (ejemplos)")
    preset = st.selectbox(
        "Cargar ejemplo",
        [
            "Ninguno",
            "Ejemplo clásico (Bisección)",
            "Ejemplo clásico (Newton-Raphson)",
            "Ejemplo Jacobi/Seidel",
            "Ejemplo Interpolación",
            "Ejemplo Mínimos Cuadrados",
            "Ejemplo Newton Sistemas"
        ],
        index=0
    )

    st.divider()
    st.caption("💡 Tip: en sustentación: **Teoría → Entradas → 2–3 iteraciones → Resultado → Gráfica**.")

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def safe_run(fn):
    try:
        return fn(), None
    except Exception as e:
        return None, str(e)

def df_from_history(history):
    rows = []
    for h in history:
        row = {}
        for k_, v in h.items():
            if isinstance(v, np.ndarray):
                row[k_] = np.array2string(v, precision=6, suppress_small=True)
            else:
                row[k_] = v
        rows.append(row)
    return pd.DataFrame(rows)

def download_report(rep: StepReport, filename: str):
    st.download_button(
        "⬇️ Descargar reporte (.md)",
        data=rep.render_text(),
        file_name=filename,
        mime="text/plain"
    )

def render_steps_segmented(rep: StepReport, title: str = "Paso a paso (segmentado)"):
    """
    Organiza el texto del StepReport en bloques bonitos.
    Regla: usamos separadores (hr) como cortes y agrupamos contenido.
    """
    st.markdown(f"### 🧾 {title}")

    # Partimos en segmentos usando los separadores de StepReport
    segments = []
    current = []
    for s in rep.sections:
        if s.strip() == "-" * 70:
            if current:
                segments.append("\n".join(current).strip())
                current = []
        else:
            current.append(s)
    if current:
        segments.append("\n".join(current).strip())

    # Si no hay segmentos, mostramos todo como fallback
    if not segments:
        step_block("Desarrollo", "Detalle del método", rep.render_text())
        return

    # Render estilo “cards”
    for i, seg in enumerate(segments, start=1):
        # Heurística: primera línea como mini-título si existe
        lines = [ln for ln in seg.splitlines() if ln.strip()]
        head = lines[0] if lines else f"Sección {i}"
        body = "\n".join(lines[1:]) if len(lines) > 1 else ""

        # Convertimos saltos a <br> para mantener formato en HTML
        body_html = (body.replace("&", "&amp;")
                         .replace("<", "&lt;")
                         .replace(">", "&gt;")
                         .replace("\n", "<br>"))

        step_block(
            title=f"Paso {i}",
            subtitle=head,
            body_md=body_html
        )

    download_report(rep, "reporte_metodo_numerico.txt")

# ------------------------------------------------------------
# MAIN (FULL WIDTH - sin columna derecha)
# ------------------------------------------------------------
card(
    title=method,
    subtitle="Prioridad total al contenido del método: teoría + entradas + resultado + tablas + gráfica + paso a paso.",
    badges=[("Presentación", "mn-ok"), ("UI Full Width", "mn-ok")]
)
st.write("")

# TABS PRINCIPALES (organización tipo “profe”)
tabs = st.tabs(["📚 Teoría", "✍️ Entradas", "✅ Resultado", "📋 Tablas", "📈 Gráfica", "🧾 Paso a paso"])

# Variables comunes de salida (para rellenar tabs después)
rep = StepReport()
result = None
plot_fig = None
table_df = None
result_summary = None

# ------------------------------------------------------------
# MÉTODOS (resolver en el tab de Entradas)
# ------------------------------------------------------------
with tabs[1]:
    st.markdown("## ✍️ Entradas")
    st.caption("Ingresa los datos. Al resolver, se llenan automáticamente Resultado / Tablas / Gráfica / Paso a paso.")

    # ----------------------- BISECCIÓN -----------------------
    if method == "Bisección (Raíces)":
        default_fx = "x**3 - x - 2"
        default_a, default_b = 1.0, 2.0
        if preset == "Ejemplo clásico (Bisección)":
            default_fx, default_a, default_b = "x**3 - x - 2", 1.0, 2.0

        with st.form("form_biseccion", border=False):
            f_str = st.text_input("Función f(x)", default_fx, help="Sintaxis: x**2, sin(x), cos(x), exp(x), etc.")
            c1, c2 = st.columns(2)
            with c1:
                a = st.number_input("a", value=float(default_a))
                tol = st.number_input("Tolerancia", value=1e-6, format="%.1e")
            with c2:
                b = st.number_input("b", value=float(default_b))
                itmax = st.number_input("Iteraciones máximas", value=50, step=1)
            run_btn = st.form_submit_button("🚀 Resolver")

        if run_btn:
            def solve():
                validate_tol_iter(float(tol), int(itmax))
                validate_interval(float(a), float(b))
                f = parse_function_1d(f_str)
                sol = bisection(f, float(a), float(b), float(tol), int(itmax), rep)
                fig = plot_function_root_fig(f, float(a), float(b), sol["root"], title="Bisección: raíz aproximada") if show_plot else None
                df = df_from_history(sol["history"]) if (show_table and sol.get("history")) else None
                summary = {
                    "Raíz": f"{sol['root']:.10f}",
                    "f(raíz)": f"{sol['f_root']:.3e}",
                    "Iteraciones": str(sol["iterations"])
                }
                return sol, fig, df, summary

            out, err = safe_run(solve)
            if err:
                badge_row([("Error de validación / ejecución", "mn-err")])
                st.error(err)
            else:
                result, plot_fig, table_df, result_summary = out
                badge_row([("Resuelto", "mn-ok"), (f"Iteraciones: {result['iterations']}", "mn-badge")])
                st.success("✅ Solución generada. Ve a las pestañas **Resultado / Tablas / Gráfica / Paso a paso**.")

    # ------------------- NEWTON-RAPHSON ---------------------
    elif method == "Newton-Raphson (Raíces)":
        default_fx = "cos(x) - x"
        default_x0 = 0.7
        if preset == "Ejemplo clásico (Newton-Raphson)":
            default_fx, default_x0 = "cos(x) - x", 0.7

        with st.form("form_newton", border=False):
            f_str = st.text_input("Función f(x)", default_fx)
            df_str = st.text_input("Derivada f'(x) (opcional)", "", help="Si está vacía, se deriva automáticamente.")
            c1, c2, c3 = st.columns(3)
            with c1:
                x0 = st.number_input("x0 (inicial)", value=float(default_x0))
            with c2:
                tol = st.number_input("Tolerancia", value=1e-6, format="%.1e")
            with c3:
                itmax = st.number_input("Iteraciones máximas", value=50, step=1)
            run_btn = st.form_submit_button("🚀 Resolver")

        if run_btn:
            def solve():
                validate_tol_iter(float(tol), int(itmax))
                sol = newton_raphson(f_str, df_str, float(x0), float(tol), int(itmax), rep)
                fig = plot_function_root_fig(sol["f"], float(x0)-5, float(x0)+5, sol["root"], title="Newton-Raphson: raíz aproximada") if show_plot else None
                df = df_from_history(sol["history"]) if (show_table and sol.get("history")) else None
                summary = {
                    "Raíz": f"{sol['root']:.10f}",
                    "f(raíz)": f"{sol['f_root']:.3e}",
                    "Iteraciones": str(sol["iterations"])
                }
                return sol, fig, df, summary

            out, err = safe_run(solve)
            if err:
                badge_row([("Error de validación / ejecución", "mn-err")])
                st.error(err)
            else:
                result, plot_fig, table_df, result_summary = out
                badge_row([("Resuelto", "mn-ok"), (f"Iteraciones: {result['iterations']}", "mn-badge")])
                st.success("✅ Solución generada. Ve a **Resultado / Tablas / Gráfica / Paso a paso**.")

    # ------------------- JACOBI / GAUSS-SEIDEL ---------------------
    elif method in ["Jacobi (Sistemas lineales)", "Gauss-Seidel (Sistemas lineales)"]:
        is_jacobi = method.startswith("Jacobi")

        A_def = "4,1,2; 1,3,0; 2,0,5"
        b_def = "4,5,6"
        if preset == "Ejemplo Jacobi/Seidel":
            A_def, b_def = "10,2,1; 1,5,1; 2,3,10", "7,-8,6"

        with st.form("form_sist", border=False):
            A_str = st.text_area("Matriz A (filas con ';' columnas con ',')", A_def, height=90)
            b_str = st.text_input("Vector b", b_def)
            x0_str = st.text_input("Vector inicial x0 (opcional)", "")
            c1, c2 = st.columns(2)
            with c1:
                tol = st.number_input("Tolerancia", value=1e-6, format="%.1e")
            with c2:
                itmax = st.number_input("Iteraciones máximas", value=200, step=1)
            run_btn = st.form_submit_button("🚀 Resolver")

        if run_btn:
            def solve():
                validate_tol_iter(float(tol), int(itmax))
                A, b = parse_matrix_vector(A_str, b_str)
                validate_square_matrix(A, b)
                x0 = parse_vector(x0_str, n=len(b)) if x0_str.strip() else None
                sol = jacobi(A, b, x0, float(tol), int(itmax), rep) if is_jacobi else gauss_seidel(A, b, x0, float(tol), int(itmax), rep)
                df = df_from_history(sol["history"]) if (show_table and sol.get("history")) else None
                summary = {
                    "x": np.array2string(sol["x"], precision=6, suppress_small=True),
                    "Iteraciones": str(sol["iterations"]),
                    "||Δx||∞": f"{sol['err']:.3e}"
                }
                return sol, None, df, summary

            out, err = safe_run(solve)
            if err:
                badge_row([("Error de validación / ejecución", "mn-err")])
                st.error(err)
            else:
                result, plot_fig, table_df, result_summary = out
                badge_row([("Resuelto", "mn-ok"), (f"Iteraciones: {result['iterations']}", "mn-badge")])
                st.success("✅ Solución generada. Ve a **Resultado / Tablas / Paso a paso**.")

    # ------------------- INTERPOLACIÓN ---------------------
    elif method in ["Interpolación Lagrange", "Interpolación Newton"]:
        is_lagrange = method.endswith("Lagrange")
        pts_def = "0,1; 1,3; 2,2; 3,5"
        x_eval_def = "1.5"
        if preset == "Ejemplo Interpolación":
            pts_def, x_eval_def = "0,1; 1,2; 2,1; 3,2.5", "2.2"

        with st.form("form_interp", border=False):
            pts_str = st.text_input("Puntos (x,y) separados por ';'", pts_def)
            x_eval_str = st.text_input("x a interpolar (opcional)", x_eval_def)
            run_btn = st.form_submit_button("🚀 Resolver")

        if run_btn:
            def solve():
                points = parse_points(pts_str)
                validate_points(points)
                x_eval = float(x_eval_str) if x_eval_str.strip() else None
                sol = lagrange_interpolation(points, x_eval, rep) if is_lagrange else newton_interpolation(points, x_eval, rep)
                fig = plot_interpolation_fig(points, sol["poly_func"], x_eval=x_eval, title=method) if show_plot else None
                df = pd.DataFrame(points, columns=["x", "y"]) if show_table else None
                summary = {"P(x)": f"{sol['y_eval']:.10f}" if x_eval is not None else "Polinomio construido"}
                return sol, fig, df, summary

            out, err = safe_run(solve)
            if err:
                badge_row([("Error de validación / ejecución", "mn-err")])
                st.error(err)
            else:
                result, plot_fig, table_df, result_summary = out
                badge_row([("Resuelto", "mn-ok")])
                st.success("✅ Solución generada. Ve a **Resultado / Tablas / Gráfica / Paso a paso**.")

    # ------------------- MÍNIMOS CUADRADOS ---------------------
    elif method == "Mínimos Cuadrados (Polinomio)":
        pts_def = "0,1; 1,2; 2,2.5; 3,3.7; 4,3.9"
        degree_def = 1
        if preset == "Ejemplo Mínimos Cuadrados":
            pts_def, degree_def = "0,1; 1,2.1; 2,2.9; 3,3.95; 4,5.1; 5,5.9", 2

        with st.form("form_ls", border=False):
            pts_str = st.text_input("Datos (x,y)", pts_def)
            degree = st.number_input("Grado del polinomio", value=int(degree_def), step=1)
            run_btn = st.form_submit_button("🚀 Resolver")

        if run_btn:
            def solve():
                points = parse_points(pts_str)
                validate_points(points)
                sol = least_squares_poly(points, int(degree), rep)
                fig = plot_least_squares_fig(points, sol["poly_func"], title="Mínimos Cuadrados: Ajuste polinomial") if show_plot else None
                df = pd.DataFrame(points, columns=["x", "y"]) if show_table else None
                summary = {"SSE": f"{sol['sse']:.6g}", "Coeficientes": np.array2string(sol["coeffs"], precision=6)}
                return sol, fig, df, summary

            out, err = safe_run(solve)
            if err:
                badge_row([("Error de validación / ejecución", "mn-err")])
                st.error(err)
            else:
                result, plot_fig, table_df, result_summary = out
                badge_row([("Resuelto", "mn-ok")])
                st.success("✅ Solución generada. Ve a **Resultado / Tablas / Gráfica / Paso a paso**.")

    # ------------------- DIFERENCIAS FINITAS ---------------------
    elif method == "Diferencias Finitas (BVP 2º orden lineal)":
        with st.form("form_bvp", border=False):
            c1, c2, c3 = st.columns(3)
            with c1:
                p_str = st.text_input("p(x)", "0")
                a = st.number_input("a", value=0.0)
                ya = st.number_input("y(a)", value=0.0)
            with c2:
                q_str = st.text_input("q(x)", "-1")
                b = st.number_input("b", value=3.14159)
                yb = st.number_input("y(b)", value=0.0)
            with c3:
                r_str = st.text_input("r(x)", "sin(x)")
                n = st.number_input("n nodos (>=3)", value=12, step=1)
            run_btn = st.form_submit_button("🚀 Resolver")

        if run_btn:
            def solve():
                validate_interval(float(a), float(b))
                if int(n) < 3:
                    raise ValueError("n debe ser >= 3.")
                sol = finite_diff_bvp_linear2(p_str, q_str, r_str, float(a), float(b), float(ya), float(yb), int(n), rep)
                fig = plot_bvp_solution_fig(sol["x"], sol["y"], title="Diferencias Finitas: solución BVP") if show_plot else None
                df = pd.DataFrame({"x": sol["x"], "y": sol["y"]}) if show_table else None
                summary = {"Nodos": str(len(sol["x"]))}
                return sol, fig, df, summary

            out, err = safe_run(solve)
            if err:
                badge_row([("Error de validación / ejecución", "mn-err")])
                st.error(err)
            else:
                result, plot_fig, table_df, result_summary = out
                badge_row([("Resuelto", "mn-ok")])
                st.success("✅ Solución generada. Ve a **Resultado / Tablas / Gráfica / Paso a paso**.")

    # ------------------- NEWTON SISTEMAS ---------------------
    elif method == "Newton (Sistemas no lineales)":
        n_def = 2
        eq1_def = "x1**2 + x2 - 37"
        eq2_def = "x1 - x2**2 - 5"
        x0_def = "1,1"
        if preset == "Ejemplo Newton Sistemas":
            x0_def = "6,6"

        with st.form("form_ns", border=False):
            n = st.number_input("Dimensión n", value=int(n_def), step=1)
            eqs = []
            for i in range(int(n)):
                default_eq = eq1_def if i == 0 else (eq2_def if i == 1 else "0")
                eqs.append(st.text_input(f"f{i+1}(x1..xn)", default_eq))
            x0_str = st.text_input("Vector inicial x0 (ej: 1,1)", x0_def)
            c1, c2 = st.columns(2)
            with c1:
                tol = st.number_input("Tolerancia", value=1e-8, format="%.1e")
            with c2:
                itmax = st.number_input("Iteraciones máximas", value=50, step=1)
            run_btn = st.form_submit_button("🚀 Resolver")

        if run_btn:
            def solve():
                validate_tol_iter(float(tol), int(itmax))
                x0 = np.array([float(v.strip()) for v in x0_str.split(",")], dtype=float)
                if len(x0) != int(n):
                    raise ValueError("x0 no coincide con n.")
                funcs = parse_system_functions(eqs, n=int(n))
                sol = newton_systems(funcs, x0, float(tol), int(itmax), rep)
                df = df_from_history(sol["history"]) if (show_table and sol.get("history")) else None
                summary = {"x": np.array2string(sol["x"], precision=6), "||F||∞": f"{sol['fnorm']:.3e}", "Iteraciones": str(sol["iterations"])}
                return sol, None, df, summary

            out, err = safe_run(solve)
            if err:
                badge_row([("Error de validación / ejecución", "mn-err")])
                st.error(err)
            else:
                result, plot_fig, table_df, result_summary = out
                badge_row([("Resuelto", "mn-ok")])
                st.success("✅ Solución generada. Ve a **Resultado / Tablas / Paso a paso**.")

# ------------------------------------------------------------
# TEORÍA TAB
# ------------------------------------------------------------
with tabs[0]:
    st.markdown("## 📚 Teoría")
    if not show_theory:
        st.info("Activa “Mostrar teoría” en el Panel de Control para visualizar esta sección.")
    else:
        if method == "Bisección (Raíces)":
            st.markdown("""
### Objetivo
Encontrar raíces reales de una función continua $f(x)$ que cumple $f(x)=0$.

### Base teórica
**Teorema del Valor Intermedio:** Si $f(x)$ es continua en $[a,b]$ y se cumple que:

$$f(a) \\cdot f(b) < 0$$

entonces existe al menos una raíz en el intervalo $(a,b)$.

### Procedimiento

**1.** Elegir un intervalo inicial $[a,b]$ que cumpla la condición de cambio de signo.

**2.** Calcular el punto medio del intervalo:

$$c = \\frac{a+b}{2}$$

**3.** Evaluar la función en el punto medio:

- Si $f(c) = 0$, entonces $c$ es la raíz exacta.
- Si $f(a) \\cdot f(c) < 0$, la raíz está en $[a,c]$.
- Si $f(c) \\cdot f(b) < 0$, la raíz está en $[c,b]$.

**4.** Repetir el proceso con el nuevo intervalo hasta que se cumpla el criterio de parada:

$$|f(c)| < \\varepsilon \\quad \\text{o} \\quad |b-a| < \\varepsilon$$

donde $\\varepsilon$ es la tolerancia definida.

### Convergencia
El método tiene **convergencia lineal**, y el error después de $n$ iteraciones está acotado por:

$$\\text{Error}_n \\leq \\frac{b-a}{2^n}$$

### Ejemplo sencillo

Sea la función:

$$f(x) = x^2 - 4$$

Se desea encontrar una raíz en el intervalo $[1,3]$.

**Evaluamos los extremos:**
- $f(1) = 1^2 - 4 = -3$
- $f(3) = 3^2 - 4 = 5$

Como $f(1) \\cdot f(3) < 0$, existe una raíz en el intervalo.

**Calculamos el punto medio:**

$$c = \\frac{1+3}{2} = 2$$

**Evaluamos la función:**

$$f(2) = 2^2 - 4 = 0$$

Como $f(2) = 0$, se concluye que la raíz exacta es $x = 2$.
""")
        elif method == "Newton-Raphson (Raíces)":
            st.markdown("""
### Objetivo
Encontrar raíces reales de una función, es decir, valores de $x$ tales que:

$$f(x) = 0$$

### Fundamento teórico
A diferencia del método de bisección, este método se basa en el uso de la **derivada de la función** y en una aproximación lineal de la misma, lo que le permite converger mucho más rápido cuando se cumplen las condiciones adecuadas.

El método consiste en aproximar la función $f(x)$ por la recta tangente en un punto cercano a la raíz. Dado un valor inicial $x_0$, se construye la recta tangente a la curva $y=f(x)$ en ese punto y se calcula el punto donde dicha recta corta al eje $x$. Ese punto de intersección es una mejor aproximación de la raíz.

### Fórmula iterativa

$$x_{n+1} = x_n - \\frac{f(x_n)}{f'(x_n)}$$

donde:
- $x_n$ es la aproximación actual
- $x_{n+1}$ es la nueva aproximación
- $f'(x_n)$ es la derivada de la función evaluada en $x_n$

### Procedimiento

**1.** Elegir un valor inicial $x_0$ cercano a la raíz.

**2.** Evaluar la función y su derivada en ese punto.

**3.** Calcular $x_{n+1}$ usando la fórmula anterior.

**4.** Repetir el proceso hasta que se cumpla un criterio de parada:

$$|f(x_n)| < \\varepsilon \\quad \\text{o} \\quad |x_{n+1} - x_n| < \\varepsilon$$

donde $\\varepsilon$ es la tolerancia deseada.

### Convergencia
El método de Newton-Raphson tiene **convergencia cuadrática** cuando la aproximación inicial es adecuada y la función es suficientemente suave. Esto significa que el número de cifras correctas se duplica aproximadamente en cada iteración.

### Ventajas y desventajas

**Ventajas:**
- Convergencia muy rápida (cuadrática)
- Pocas iteraciones necesarias

**Desventajas:**
- Requiere calcular la derivada de la función
- Puede fallar si $f'(x_n) = 0$ o es muy pequeña
- No garantiza convergencia si el valor inicial está lejos de la raíz

### Ejemplo sencillo

Sea la función:

$$f(x) = x^2 - 4$$

Su derivada es:

$$f'(x) = 2x$$

Tomamos un valor inicial $x_0 = 3$.

**Primera iteración:**

$$x_1 = 3 - \\frac{f(3)}{f'(3)} = 3 - \\frac{9-4}{6} = 3 - \\frac{5}{6} = 2.1667$$

**Segunda iteración:**

$$x_2 = 2.1667 - \\frac{(2.1667)^2 - 4}{2(2.1667)} \\approx 2.0064$$

**Tercera iteración:**

$$x_3 \\approx 2.0000$$

Por lo tanto, la raíz de la función es $x = 2$.

Este ejemplo muestra cómo el método de Newton-Raphson permite encontrar raíces de forma rápida y eficiente cuando se elige un buen valor inicial.
""")
        elif method == "Jacobi (Sistemas lineales)":
            st.markdown("""
### Objetivo
Resolver sistemas de ecuaciones lineales de la forma:

$$Ax = b$$

donde $A$ es una matriz cuadrada de coeficientes, $x$ es el vector de incógnitas y $b$ es el vector de términos independientes.

### Fundamento teórico
El método de Jacobi es un **método iterativo** especialmente útil cuando los sistemas son grandes y no resulta eficiente aplicar métodos directos como la eliminación de Gauss.

La idea fundamental consiste en **despejar cada ecuación** con respecto a su incógnita principal y luego utilizar valores aproximados de las demás incógnitas obtenidos en la iteración anterior. A diferencia del método de Gauss-Seidel, el método de Jacobi **no actualiza los valores de forma inmediata**, sino que calcula todas las nuevas aproximaciones usando únicamente los valores de la iteración previa.

### Sistema lineal

$$
\\begin{aligned}
a_{11}x_1 + a_{12}x_2 + \\cdots + a_{1n}x_n &= b_1 \\\\
a_{21}x_1 + a_{22}x_2 + \\cdots + a_{2n}x_n &= b_2 \\\\
&\\vdots \\\\
a_{n1}x_1 + a_{n2}x_2 + \\cdots + a_{nn}x_n &= b_n
\\end{aligned}
$$

Cada ecuación se despeja en términos de su incógnita correspondiente:

$$x_i = \\frac{1}{a_{ii}}\\left(b_i - \\sum_{j=1, j\\neq i}^{n} a_{ij}x_j\\right), \\quad i=1,2,\\ldots,n$$

### Fórmula iterativa

$$x_i^{(k+1)} = \\frac{1}{a_{ii}}\\left(b_i - \\sum_{j=1, j\\neq i}^{n} a_{ij}x_j^{(k)}\\right)$$

donde:
- $x_i^{(k)}$ es el valor de la incógnita $x_i$ en la iteración $k$
- $x_i^{(k+1)}$ es el valor actualizado en la siguiente iteración

### Procedimiento

**1.** Elegir un vector inicial $x^{(0)}$, usualmente el vector cero.

**2.** Calcular todas las componentes de $x^{(k+1)}$ a partir de los valores de $x^{(k)}$ usando la fórmula iterativa.

**3.** Comparar el error y repetir el proceso hasta que se cumpla el criterio de parada:

$$\\|x^{(k+1)} - x^{(k)}\\| < \\varepsilon$$

### Condición de convergencia
Para que el método de Jacobi converja, una condición suficiente es que la matriz $A$ sea **diagonalmente dominante**, es decir:

$$|a_{ii}| > \\sum_{j=1, j\\neq i}^{n} |a_{ij}| \\quad \\text{para todo } i$$

### Ventajas y desventajas

**Ventajas:**
- Fácil de implementar
- No requiere factorizaciones complejas
- Permite paralelizar los cálculos (todas las incógnitas se actualizan de manera independiente)

**Desventajas:**
- Convergencia lenta
- Puede no converger si la matriz no cumple las condiciones adecuadas

### Ejemplo sencillo

Resolver el sistema:

$$
\\begin{aligned}
10x + 2y &= 14 \\\\
3x + 15y &= 27
\\end{aligned}
$$

**Despejamos cada incógnita:**

$$x = \\frac{14 - 2y}{10}$$

$$y = \\frac{27 - 3x}{15}$$

**Vector inicial:** $x^{(0)} = 0, \\, y^{(0)} = 0$

**Primera iteración:**

$$x^{(1)} = \\frac{14 - 2(0)}{10} = 1.4$$

$$y^{(1)} = \\frac{27 - 3(0)}{15} = 1.8$$

**Segunda iteración:**

$$x^{(2)} = \\frac{14 - 2(1.8)}{10} = 1.04$$

$$y^{(2)} = \\frac{27 - 3(1.4)}{15} = 1.52$$

Tras varias iteraciones, los valores convergen a la solución: $x = 1, \\, y = 2$
""")
        elif method == "Gauss-Seidel (Sistemas lineales)":
            st.markdown("""
### Objetivo
Resolver sistemas de ecuaciones lineales de la forma:

$$Ax = b$$

donde $A$ es una matriz cuadrada de coeficientes, $x$ es el vector de incógnitas y $b$ es el vector de términos independientes.

### Fundamento teórico
El método de Gauss-Seidel es un **método iterativo** que se emplea principalmente cuando el sistema es grande o cuando los métodos directos resultan costosos computacionalmente. Se diferencia del método de Jacobi en que **actualiza las incógnitas inmediatamente** dentro de la misma iteración.

La idea fundamental consiste en despejar cada ecuación con respecto a su incógnita principal y utilizar, en cada iteración, los **valores más recientes disponibles**. Es decir, cuando se calcula $x_i^{(k+1)}$, se usan los valores ya actualizados $x_1^{(k+1)}, x_2^{(k+1)}, \\ldots, x_{i-1}^{(k+1)}$, junto con los valores antiguos $x_{i+1}^{(k)}, \\ldots, x_n^{(k)}$.

### Sistema lineal

$$
\\begin{aligned}
a_{11}x_1 + a_{12}x_2 + \\cdots + a_{1n}x_n &= b_1 \\\\
a_{21}x_1 + a_{22}x_2 + \\cdots + a_{2n}x_n &= b_2 \\\\
&\\vdots \\\\
a_{n1}x_1 + a_{n2}x_2 + \\cdots + a_{nn}x_n &= b_n
\\end{aligned}
$$

### Fórmula iterativa

$$x_i^{(k+1)} = \\frac{1}{a_{ii}}\\left(b_i - \\sum_{j=1}^{i-1} a_{ij}x_j^{(k+1)} - \\sum_{j=i+1}^{n} a_{ij}x_j^{(k)}\\right), \\quad i=1,2,\\ldots,n$$

Donde la primera suma usa valores **ya actualizados** y la segunda suma usa valores de la iteración anterior.

### Procedimiento

**1.** Elegir un vector inicial $x^{(0)}$, usualmente el vector cero.

**2.** Recorrer las ecuaciones una por una actualizando cada incógnita de forma inmediata.

**3.** Repetir el proceso hasta que se cumpla el criterio de parada:

$$\\|x^{(k+1)} - x^{(k)}\\| < \\varepsilon$$

### Condición de convergencia
El método de Gauss-Seidel converge bajo condiciones similares a Jacobi. Una condición suficiente es que la matriz $A$ sea **diagonalmente dominante**:

$$|a_{ii}| > \\sum_{j=1, j\\neq i}^{n} |a_{ij}| \\quad \\text{para todo } i$$

### Ventajas y desventajas

**Ventajas:**
- Mayor velocidad de convergencia en comparación con Jacobi
- Simplicidad de implementación
- Eficiente para sistemas bien condicionados

**Desventajas:**
- Más difícil de paralelizar (depende de valores actualizados secuencialmente)
- Puede no converger si la matriz no cumple las condiciones adecuadas

### Comparación con Jacobi
En la práctica, **Gauss-Seidel suele converger más rápido** que Jacobi debido al uso inmediato de los valores actualizados.

### Ejemplo sencillo

Resolver el sistema:

$$
\\begin{aligned}
10x + 2y &= 14 \\\\
3x + 15y &= 27
\\end{aligned}
$$

**Despejamos las incógnitas:**

$$x = \\frac{14 - 2y}{10}$$

$$y = \\frac{27 - 3x}{15}$$

**Vector inicial:** $x^{(0)} = 0, \\, y^{(0)} = 0$

**Primera iteración:**

$$x^{(1)} = \\frac{14 - 2(0)}{10} = 1.4$$

$$y^{(1)} = \\frac{27 - 3(1.4)}{15} = 1.52$$ 
(nota: se usa $x^{(1)} = 1.4$ recién calculado)

**Segunda iteración:**

$$x^{(2)} = \\frac{14 - 2(1.52)}{10} = 1.096$$

$$y^{(2)} = \\frac{27 - 3(1.096)}{15} = 1.7808$$

Tras varias iteraciones, los valores convergen a la solución exacta: $x = 1, \\, y = 2$
""")
        elif method == "Interpolación Lagrange":
            st.markdown("""
### Objetivo
Encontrar un polinomio que pase exactamente por un conjunto dado de puntos.

Dado un conjunto de $n+1$ puntos distintos:

$$(x_0, y_0), (x_1, y_1), \\ldots, (x_n, y_n)$$

existe un **único polinomio** de grado a lo sumo $n$ que satisface:

$$P(x_i) = y_i \\quad \\text{para } i = 0, 1, \\ldots, n$$

### Fundamento teórico
La idea del método consiste en construir el polinomio interpolante como una **combinación lineal de polinomios base** llamados polinomios de Lagrange. Cada uno de estos polinomios vale 1 en su punto correspondiente y 0 en todos los demás.

### Fórmula del polinomio interpolante

El polinomio interpolante de Lagrange se define como:

$$P(x) = \\sum_{i=0}^{n} y_i L_i(x)$$

donde $L_i(x)$ son los **polinomios base de Lagrange**, definidos por:

$$L_i(x) = \\prod_{\\substack{j=0 \\\\ j \\neq i}}^{n} \\frac{x - x_j}{x_i - x_j}$$

### Propiedades de los polinomios base

Cada polinomio $L_i(x)$ cumple que:

$$L_i(x_i) = 1 \\quad \\text{y} \\quad L_i(x_j) = 0 \\quad \\text{para } j \\neq i$$

lo que garantiza que el polinomio final pase exactamente por todos los puntos dados.

### Procedimiento

**1.** Seleccionar los puntos conocidos $(x_i, y_i)$.

**2.** Construir los polinomios base $L_i(x)$ para cada punto.

**3.** Formar el polinomio interpolante $P(x)$ usando la suma ponderada.

**4.** Si se desea, evaluar el polinomio en un punto específico $x$ para estimar el valor correspondiente de $y$.

### Ventajas y desventajas

**Ventajas:**
- Simplicidad conceptual
- No requiere resolver sistemas de ecuaciones
- El polinomio se obtiene directamente a partir de los datos

**Desventajas:**
- Computacionalmente costoso para un número grande de puntos
- Añadir un nuevo punto obliga a recalcular todo el polinomio
- Pueden aparecer oscilaciones importantes (fenómeno de Runge) con muchos puntos o intervalos grandes

### Ejemplo sencillo

Dados los puntos:

$$(1, 2), (2, 3), (3, 5)$$

**Construimos los polinomios base:**

Para $i=0$ (punto $x_0 = 1$):

$$L_0(x) = \\frac{(x-2)(x-3)}{(1-2)(1-3)} = \\frac{(x-2)(x-3)}{2}$$

Para $i=1$ (punto $x_1 = 2$):

$$L_1(x) = \\frac{(x-1)(x-3)}{(2-1)(2-3)} = -(x-1)(x-3)$$

Para $i=2$ (punto $x_2 = 3$):

$$L_2(x) = \\frac{(x-1)(x-2)}{(3-1)(3-2)} = \\frac{(x-1)(x-2)}{2}$$

**El polinomio interpolante es:**

$$P(x) = 2L_0(x) + 3L_1(x) + 5L_2(x)$$

**Si se desea interpolar en $x = 2.5$:**

$$P(2.5) \\approx 3.875$$
""")
        elif method == "Interpolación Newton":
            st.markdown("""
### Objetivo
Construir un polinomio que pasa exactamente por un conjunto de puntos dados, de forma similar a la interpolación de Lagrange, pero con una **formulación más eficiente y flexible**, especialmente cuando se agregan nuevos puntos.

Dado un conjunto de $n+1$ puntos distintos:

$$(x_0, y_0), (x_1, y_1), \\ldots, (x_n, y_n)$$

existe un **único polinomio interpolante** de grado a lo sumo $n$ que satisface:

$$P(x_i) = y_i \\quad \\text{para } i = 0, 1, \\ldots, n$$

### Fundamento teórico
El método de Newton se basa en el uso de **diferencias divididas**, que permiten construir el polinomio de manera incremental.

### Diferencias divididas

Las diferencias divididas se definen de forma recursiva como:

**Orden 0 (valores iniciales):**
$$f[x_i] = y_i$$

**Orden 1 (primeras diferencias):**
$$f[x_i, x_{i+1}] = \\frac{f[x_{i+1}] - f[x_i]}{x_{i+1} - x_i}$$

**Orden k (diferencias de orden superior):**
$$f[x_i, x_{i+1}, \\ldots, x_{i+k}] = \\frac{f[x_{i+1}, \\ldots, x_{i+k}] - f[x_i, \\ldots, x_{i+k-1}]}{x_{i+k} - x_i}$$

### Fórmula del polinomio interpolante

El polinomio interpolante de Newton se expresa como:

$$P(x) = f[x_0] + f[x_0,x_1](x-x_0) + f[x_0,x_1,x_2](x-x_0)(x-x_1) + \\cdots$$

$$+ f[x_0,x_1,\\ldots,x_n](x-x_0)(x-x_1)\\cdots(x-x_{n-1})$$

### Procedimiento

**1.** Construir una tabla de diferencias divididas.

**2.** Calcular los coeficientes $f[x_0], f[x_0,x_1], \\ldots$

**3.** Formar el polinomio utilizando la expresión anterior.

**4.** Si se desea, evaluar el polinomio en un punto específico.

### Ventaja clave

Si se agrega un **nuevo punto**, no es necesario recalcular todo el polinomio, sino únicamente las nuevas diferencias correspondientes. Esto hace que el método de Newton sea más eficiente que Lagrange cuando se trabaja con conjuntos de datos dinámicos.

### Ventajas y desventajas

**Ventajas:**
- Eficiencia computacional
- Facilidad para evaluar el polinomio
- Adaptabilidad cuando se incorporan nuevos datos
- No requiere recalcular todo al agregar puntos

**Desventajas:**
- Posibles oscilaciones cuando se utilizan muchos puntos (como todos los métodos polinómicos)
- Dependencia del orden en que se eligen los nodos $x_i$

### Ejemplo sencillo

Dados los puntos:

$$(1, 2), (2, 3), (3, 5)$$

**Construimos la tabla de diferencias divididas:**

**Valores iniciales (orden 0):**
$$f[x_0] = 2, \\quad f[x_1] = 3, \\quad f[x_2] = 5$$

**Primeras diferencias (orden 1):**
$$f[x_0, x_1] = \\frac{3-2}{2-1} = 1$$

$$f[x_1, x_2] = \\frac{5-3}{3-2} = 2$$

**Segundas diferencias (orden 2):**
$$f[x_0, x_1, x_2] = \\frac{2-1}{3-1} = \\frac{1}{2}$$

**El polinomio interpolante de Newton es:**

$$P(x) = 2 + 1(x-1) + \\frac{1}{2}(x-1)(x-2)$$

**Si se desea interpolar en $x = 2.5$:**

$$P(2.5) = 2 + 1(1.5) + \\frac{1}{2}(1.5)(0.5) = 3.875$$
""")
        elif method == "Mínimos Cuadrados (Polinomio)":
            st.markdown("""
### Objetivo
**Aproximar** un conjunto de datos experimentales mediante un **polinomio**, cuando no existe un polinomio que pase exactamente por todos los puntos o cuando se desea suavizar el efecto del ruido en los datos.

A diferencia de la interpolación, el método de mínimos cuadrados **no obliga** al polinomio a pasar por todos los puntos, sino que busca el polinomio que **mejor se ajusta** a los datos en promedio.

### Planteamiento del problema

Sea un conjunto de $m$ datos experimentales:

$$(x_1, y_1), (x_2, y_2), \\ldots, (x_m, y_m)$$

Se desea aproximarlos mediante un polinomio de grado $n$ (con $n < m$):

$$P(x) = a_0 + a_1x + a_2x^2 + \\cdots + a_nx^n$$

### Criterio de ajuste

El objetivo es encontrar los coeficientes $a_0, a_1, \\ldots, a_n$ que **minimizan la suma de los cuadrados de los errores** entre los valores observados y los valores aproximados:

$$S = \\sum_{i=1}^{m} \\left(y_i - P(x_i)\\right)^2$$

### Ecuaciones normales

Para minimizar esta expresión, se deriva $S$ con respecto a cada coeficiente $a_j$ y se iguala a cero, lo que conduce a un sistema de ecuaciones lineales conocido como las **ecuaciones normales**:

$$\\sum_{k=0}^{n} a_k \\sum_{i=1}^{m} x_i^{j+k} = \\sum_{i=1}^{m} y_i x_i^{j}, \\quad j = 0,1,\\ldots,n$$

### Forma matricial

Este sistema puede escribirse en forma matricial como:

$$A^TA \\mathbf{a} = A^T \\mathbf{y}$$

donde:
- $A$ es la matriz de diseño
- $\\mathbf{a}$ es el vector de coeficientes del polinomio
- $\\mathbf{y}$ es el vector de valores observados

### Procedimiento

**1.** Elegir el grado del polinomio $n$ (usualmente $n \\ll m$).

**2.** Construir las ecuaciones normales a partir de los datos.

**3.** Resolver el sistema lineal para obtener los coeficientes del polinomio.

**4.** Utilizar el polinomio resultante para aproximar o predecir valores.

### Ventajas y desventajas

**Ventajas:**
- Capacidad para trabajar con datos ruidosos
- Amplia aplicación en ingeniería y ciencias
- Proporciona el "mejor" ajuste en el sentido cuadrático
- Suaviza fluctuaciones en los datos

**Desventajas:**
- Sensibilidad a valores atípicos (outliers)
- Un grado polinómico muy alto puede provocar **sobreajuste**
- Requiere resolver un sistema de ecuaciones lineales

### Diferencia con la interpolación

En **interpolación**, el polinomio pasa exactamente por todos los puntos. En **mínimos cuadrados**, el polinomio **no pasa necesariamente** por ningún punto, pero minimiza el error total.

### Ejemplo sencillo

Dados los datos:

$$(1, 2), \\quad (2, 3), \\quad (3, 5)$$

Se desea ajustar un **polinomio de grado 1** (recta):

$$P(x) = a_0 + a_1x$$

**Las ecuaciones normales para este caso son:**

$$
\\begin{aligned}
3a_0 + 6a_1 &= 10 \\\\
6a_0 + 14a_1 &= 23
\\end{aligned}
$$

**Resolviendo el sistema, se obtiene:**

$$a_0 = -\\frac{1}{3}, \\quad a_1 = \\frac{3}{2}$$

**Por lo tanto, el polinomio de mínimos cuadrados es:**

$$P(x) = -\\frac{1}{3} + \\frac{3}{2}x$$

Este polinomio **no pasa exactamente por todos los puntos**, pero representa el **mejor ajuste lineal** a los datos en el sentido de mínimos cuadrados.
""")
        elif method == "Diferencias Finitas (BVP 2º orden lineal)":
            st.markdown("""
### Objetivo
Aproximar la solución de ecuaciones diferenciales ordinarias de segundo orden lineales cuando se conocen **condiciones en los extremos del intervalo** (problemas de valor en la frontera).

Este tipo de problemas aparece con frecuencia en transferencia de calor, elasticidad, electrostática y mecánica de fluidos.

### Problema de valor en la frontera (BVP)

Un BVP lineal de segundo orden tiene la forma general:

$$y''(x) + p(x)y'(x) + q(x)y(x) = r(x), \\quad a \\leq x \\leq b$$

con **condiciones de frontera**:

$$y(a) = \\alpha, \\quad y(b) = \\beta$$

### Fundamento teórico

La idea del método de diferencias finitas consiste en:

1. **Discretizar** el intervalo $[a,b]$ en un número finito de puntos
2. **Reemplazar** las derivadas por aproximaciones algebraicas basadas en diferencias

### Discretización del intervalo

Se divide el intervalo en $n$ subintervalos iguales de longitud:

$$h = \\frac{b-a}{n}$$

y se definen los nodos:

$$x_i = a + ih, \\quad i = 0,1,2,\\ldots,n$$

donde $y_i \\approx y(x_i)$.

### Aproximaciones por diferencias finitas

**Primera derivada (diferencia central):**

$$y'(x_i) \\approx \\frac{y_{i+1} - y_{i-1}}{2h}$$

**Segunda derivada (diferencia central):**

$$y''(x_i) \\approx \\frac{y_{i+1} - 2y_i + y_{i-1}}{h^2}$$

### Sistema de ecuaciones

Sustituyendo estas expresiones en la ecuación diferencial evaluada en cada nodo interior $x_i$, $i=1,2,\\ldots,n-1$:

$$\\frac{y_{i+1} - 2y_i + y_{i-1}}{h^2} + p_i\\frac{y_{i+1} - y_{i-1}}{2h} + q_i y_i = r_i$$

Multiplicando por $h^2$ y reorganizando, resulta:

$$A_i y_{i-1} + B_i y_i + C_i y_{i+1} = D_i$$

donde:

$$
\\begin{aligned}
A_i &= 1 - \\frac{h}{2}p_i \\\\
B_i &= -2 + h^2 q_i \\\\
C_i &= 1 + \\frac{h}{2}p_i \\\\
D_i &= h^2 r_i
\\end{aligned}
$$

### Condiciones de frontera

Las condiciones de frontera se imponen directamente:

$$y_0 = \\alpha, \\quad y_n = \\beta$$

### Sistema lineal tridiagonal

Esto permite construir un **sistema lineal tridiagonal** con incógnitas $y_1, y_2, \\ldots, y_{n-1}$, que puede resolverse mediante métodos como Gauss-Seidel, Jacobi o eliminación directa para matrices tridiagonales.

### Ventajas y desventajas

**Ventajas:**
- Simplicidad conceptual
- Facilidad de implementación
- Aplicabilidad a una amplia variedad de problemas físicos

**Desventajas:**
- La precisión depende del tamaño del paso $h$ (más nodos = mayor precisión)
- La formulación puede complicarse para geometrías o condiciones de frontera más complejas

### Ejemplo sencillo

Resolver aproximadamente el problema:

$$y''(x) = -2, \\quad 0 \\leq x \\leq 1$$

con condiciones de frontera:

$$y(0) = 0, \\quad y(1) = 0$$

**Dividimos el intervalo en $n = 4$ subintervalos:**

$$h = \\frac{1-0}{4} = 0.25$$

**Los nodos son:**

$$x_0 = 0, \\; x_1 = 0.25, \\; x_2 = 0.5, \\; x_3 = 0.75, \\; x_4 = 1$$

**Usando la aproximación para la segunda derivada:**

$$\\frac{y_{i+1} - 2y_i + y_{i-1}}{h^2} = -2$$

**Multiplicando por $h^2$:**

$$y_{i-1} - 2y_i + y_{i+1} = -2h^2 = -0.125$$

**Para los nodos interiores se obtiene el sistema:**

$$
\\begin{aligned}
-2y_1 + y_2 &= -0.125 \\\\
y_1 - 2y_2 + y_3 &= -0.125 \\\\
y_2 - 2y_3 &= -0.125
\\end{aligned}
$$

**Resolviendo este sistema, se obtiene:**

$$y_1 = 0.1875, \\quad y_2 = 0.25, \\quad y_3 = 0.1875$$

Estos valores aproximan la solución en los nodos interiores del intervalo.
""")
        elif method == "Newton (Sistemas no lineales)":
            st.markdown("""
### Objetivo
Resolver sistemas de ecuaciones no lineales de la forma:

$$
\\begin{aligned}
f_1(x_1, x_2, \\ldots, x_n) &= 0 \\\\
f_2(x_1, x_2, \\ldots, x_n) &= 0 \\\\
&\\vdots \\\\
f_n(x_1, x_2, \\ldots, x_n) &= 0
\\end{aligned}
$$

o, de manera compacta: $F(x) = 0$

donde $x = (x_1, x_2, \\ldots, x_n)^T$ es el vector de incógnitas y $F = (f_1, f_2, \\ldots, f_n)^T$ es el vector de funciones no lineales.

### Fundamento teórico

El método de Newton para sistemas no lineales es una **extensión del método de Newton-Raphson** aplicado a una sola ecuación. La idea fundamental consiste en **linearizar el sistema** alrededor de una aproximación inicial utilizando una expansión de Taylor de primer orden, y resolver en cada iteración un sistema lineal que corrige la aproximación actual.

### Matriz Jacobiana

Para ello se utiliza la **matriz Jacobiana**, definida como:

$$
J(x) = \\left[ \\begin{array}{cccc}
\\frac{\\partial f_1}{\\partial x_1} & \\frac{\\partial f_1}{\\partial x_2} & \\cdots & \\frac{\\partial f_1}{\\partial x_n} \\\\
\\frac{\\partial f_2}{\\partial x_1} & \\frac{\\partial f_2}{\\partial x_2} & \\cdots & \\frac{\\partial f_2}{\\partial x_n} \\\\
\\vdots & \\vdots & \\ddots & \\vdots \\\\
\\frac{\\partial f_n}{\\partial x_1} & \\frac{\\partial f_n}{\\partial x_2} & \\cdots & \\frac{\\partial f_n}{\\partial x_n}
\\end{array} \\right]
$$

### Fórmula iterativa

La fórmula iterativa del método de Newton para sistemas no lineales se expresa como:

**1. Resolver el sistema lineal:**
$$J(x^{(k)}) \\Delta x^{(k)} = -F(x^{(k)})$$

**2. Actualizar la solución:**
$$x^{(k+1)} = x^{(k)} + \\Delta x^{(k)}$$

Es decir, en cada iteración se resuelve un sistema lineal para obtener el vector de corrección $\\Delta x^{(k)}$, el cual se suma a la aproximación actual.

### Procedimiento

**1.** Elegir un vector inicial $x^{(0)}$ cercano a la solución.

**2.** Evaluar las funciones $F(x^{(k)})$ y la matriz Jacobiana $J(x^{(k)})$ en el punto actual.

**3.** Resolver el sistema lineal $J(x^{(k)}) \\Delta x^{(k)} = -F(x^{(k)})$.

**4.** Actualizar la solución: $x^{(k+1)} = x^{(k)} + \\Delta x^{(k)}$.

**5.** Repetir hasta cumplir un criterio de parada:

$$\\|F(x^{(k)})\\| < \\varepsilon \\quad \\text{o} \\quad \\|x^{(k+1)} - x^{(k)}\\| < \\varepsilon$$

### Convergencia

El método presenta **convergencia cuadrática** cuando:
- La aproximación inicial es suficientemente buena
- El Jacobiano es no singular en la solución

### Ventajas y desventajas

**Ventajas:**
- Convergencia muy rápida (cuadrática) cerca de la solución
- Generalización natural del método de Newton-Raphson

**Desventajas:**
- Alto costo computacional por iteración (calcular Jacobiano + resolver sistema lineal)
- Necesidad de calcular y evaluar derivadas parciales
- Posibilidad de divergencia si el punto inicial no es adecuado
- El Jacobiano debe ser no singular

### Ejemplo sencillo

Resolver el sistema no lineal:

$$
\\begin{aligned}
f_1(x, y) &= x^2 + y^2 - 4 = 0 \\\\
f_2(x, y) &= x - y = 0
\\end{aligned}
$$

**La matriz Jacobiana es:**

$$
J(x, y) = \\left[ \\begin{array}{cc}
2x & 2y \\\\
1 & -1
\\end{array} \\right]
$$

**Tomamos un vector inicial:**

$$x^{(0)} = (1, 1)$$

**Evaluamos:**

$$
F(1, 1) = \\left[ \\begin{array}{c} -2 \\\\ 0 \\end{array} \\right], \\quad J(1, 1) = \\left[ \\begin{array}{cc} 2 & 2 \\\\ 1 & -1 \\end{array} \\right]
$$

**Resolvemos el sistema:**

$$
\\left[ \\begin{array}{cc} 2 & 2 \\\\ 1 & -1 \\end{array} \\right]
\\left[ \\begin{array}{c} \\Delta x \\\\ \\Delta y \\end{array} \\right]
= \\left[ \\begin{array}{c} 2 \\\\ 0 \\end{array} \\right]
$$

lo que da: $\\Delta x = 0.5, \\; \\Delta y = 0.5$

**Actualizamos:**

$$x^{(1)} = 1.5, \\quad y^{(1)} = 1.5$$

Tras pocas iteraciones adicionales, el método converge a la solución:

$$x = y = \\sqrt{2} \\approx 1.414$$
""")
        else:
            st.info("La teoría específica se muestra en el método cuando corresponde (o puedes ampliarla aquí).")

# ------------------------------------------------------------
# RESULTADO TAB
# ------------------------------------------------------------
with tabs[2]:
    st.markdown("## ✅ Resultado")
    if result_summary is None:
        st.warning("Primero resuelve en la pestaña **Entradas**.")
    else:
        c1, c2, c3 = st.columns(3)
        items = list(result_summary.items())
        # KPIs bonitos
        if len(items) >= 1:
            with c1: kpi(items[0][0], items[0][1])
        if len(items) >= 2:
            with c2: kpi(items[1][0], items[1][1])
        if len(items) >= 3:
            with c3: kpi(items[2][0], items[2][1])

        if len(items) > 3:
            st.write("")
            for k_, v_ in items[3:]:
                step_block("Detalle", k_, v_)

# ------------------------------------------------------------
# TABLAS TAB
# ------------------------------------------------------------
with tabs[3]:
    st.markdown("## 📋 Tablas")
    if not show_table:
        st.info("Activa “Mostrar tablas” en el Panel de Control.")
    elif table_df is None:
        st.warning("No hay tabla disponible aún. Resuelve en **Entradas**.")
    else:
        st.dataframe(table_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Descargar tabla (CSV)",
            table_df.to_csv(index=False).encode("utf-8"),
            file_name="tabla.csv",
            mime="text/csv"
        )

# ------------------------------------------------------------
# GRÁFICA TAB
# ------------------------------------------------------------
with tabs[4]:
    st.markdown("## 📈 Gráfica")
    if not show_plot:
        st.info("Activa “Mostrar gráfica” en el Panel de Control.")
    elif plot_fig is None:
        st.warning("No hay gráfica disponible aún. Resuelve en **Entradas**.")
    else:
        st.pyplot(plot_fig, use_container_width=True)

# ------------------------------------------------------------
# PASO A PASO TAB (BONITO + SEGMENTADO)
# ------------------------------------------------------------
with tabs[5]:
    if not show_steps:
        st.info("Activa “Mostrar paso a paso segmentado” en el Panel de Control.")
    elif result is None:
        st.warning("Primero resuelve en **Entradas**.")
    else:
        render_steps_segmented(rep, title="Paso a paso (organizado por bloques)")
