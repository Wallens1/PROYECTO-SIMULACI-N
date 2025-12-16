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
        if method == "Gauss-Seidel (Sistemas lineales)":
            st.markdown(r"""
**Objetivo:** resolver \(Ax=b\) usando actualización inmediata.

\[
x_i^{(k+1)}=\frac{1}{A_{ii}}\left(b_i-\sum_{j<i}A_{ij}x_j^{(k+1)}-\sum_{j>i}A_{ij}x_j^{(k)}\right)
\]

**Parada:**
\[
\|x^{(k+1)}-x^{(k)}\|_\infty<tol
\]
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
