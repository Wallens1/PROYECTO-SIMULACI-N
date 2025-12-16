from numerica.report import StepReport
from numerica.parsing import parse_function_1d, parse_points, parse_matrix_vector, parse_vector, parse_system_functions
from numerica.utils.validation import validate_tol_iter, validate_interval, validate_square_matrix, validate_points
from numerica.methods.roots import bisection, newton_raphson
from numerica.methods.linear_systems import jacobi, gauss_seidel
from numerica.methods.interpolation import lagrange_interpolation, newton_interpolation
from numerica.methods.least_squares import least_squares_poly
from numerica.methods.finite_differences_bvp import finite_diff_bvp_linear2
from numerica.methods.newton_systems import newton_systems
from numerica.plotting import (
    plot_function_root,
    plot_interpolation,
    plot_least_squares,
    plot_bvp_solution,
)

def menu():
    print("\n=== Calculadora Académica: Métodos Numéricos ===")
    print("1) Lagrange (Interpolación)")
    print("2) Newton para sistemas no lineales")
    print("3) Jacobi (Sistemas lineales)")
    print("4) Gauss-Seidel (Sistemas lineales)")
    print("5) Diferencias Finitas (BVP 2º orden lineal)")
    print("6) Bisección (Raíces)")
    print("7) Interpolación de Newton (Diferencias divididas)")
    print("8) Mínimos Cuadrados (Ajuste polinomial)")
    print("9) Newton-Raphson (Raíces)")
    print("0) Salir")

def ask_float(msg: str) -> float:
    return float(input(msg).strip())

def ask_int(msg: str) -> int:
    return int(input(msg).strip())

def ask_str(msg: str) -> str:
    return input(msg).strip()

def run():
    while True:
        menu()
        op = ask_str("Selecciona una opción: ")
        if op == "0":
            print("Saliendo.")
            break

        rep = StepReport()
        try:
            if op == "6":  # Bisección
                f_str = ask_str("Ingresa f(x) (ej: x**3 - x - 2): ")
                f = parse_function_1d(f_str)

                a = ask_float("a (extremo izquierdo): ")
                b = ask_float("b (extremo derecho): ")
                tol = ask_float("Tolerancia (ej: 1e-6): ")
                itmax = ask_int("Máx iteraciones: ")
                validate_tol_iter(tol, itmax)
                validate_interval(a, b)

                sol = bisection(f, a, b, tol, itmax, rep)
                print(rep.render_text())
                print(f"\n✅ RESULTADO FINAL: x ≈ {sol['root']:.10f}, f(x) ≈ {sol['f_root']:.3e}, iter = {sol['iterations']}")
                plot_function_root(f, a, b, sol["root"], title="Bisección: raíz aproximada")

            elif op == "9":  # Newton-Raphson
                f_str = ask_str("Ingresa f(x) (ej: cos(x)-x): ")
                df_str = ask_str("Ingresa f'(x) (opcional, ENTER para auto-derivar): ")
                x0 = ask_float("x0 (valor inicial): ")
                tol = ask_float("Tolerancia (ej: 1e-6): ")
                itmax = ask_int("Máx iteraciones: ")
                validate_tol_iter(tol, itmax)

                sol = newton_raphson(f_str, df_str, x0, tol, itmax, rep)
                print(rep.render_text())
                print(f"\n✅ RESULTADO FINAL: x ≈ {sol['root']:.10f}, f(x) ≈ {sol['f_root']:.3e}, iter = {sol['iterations']}")
                plot_function_root(sol["f"], x0 - 5, x0 + 5, sol["root"], title="Newton-Raphson: raíz aproximada")

            elif op == "3":  # Jacobi
                print("Ingresa A como filas separadas por ';' y columnas por ','  (ej: 4,1,2; 1,3,0; 2,0,5)")
                A_str = ask_str("A = ")
                b_str = ask_str("b (ej: 4,5,6) = ")
                x0_str = ask_str("x0 (opcional, ENTER para cero) = ")
                tol = ask_float("Tolerancia (ej: 1e-6): ")
                itmax = ask_int("Máx iteraciones: ")
                validate_tol_iter(tol, itmax)

                A, b = parse_matrix_vector(A_str, b_str)
                validate_square_matrix(A, b)
                x0 = parse_vector(x0_str, n=len(b)) if x0_str else None

                sol = jacobi(A, b, x0, tol, itmax, rep)
                print(rep.render_text())
                print(f"\n✅ RESULTADO FINAL: x ≈ {sol['x']}, iter = {sol['iterations']}, ||Δx||∞ = {sol['err']:.3e}")

            elif op == "4":  # Gauss-Seidel
                print("Ingresa A como filas separadas por ';' y columnas por ','")
                A_str = ask_str("A = ")
                b_str = ask_str("b = ")
                x0_str = ask_str("x0 (opcional, ENTER para cero) = ")
                tol = ask_float("Tolerancia (ej: 1e-6): ")
                itmax = ask_int("Máx iteraciones: ")
                validate_tol_iter(tol, itmax)

                A, b = parse_matrix_vector(A_str, b_str)
                validate_square_matrix(A, b)
                x0 = parse_vector(x0_str, n=len(b)) if x0_str else None

                sol = gauss_seidel(A, b, x0, tol, itmax, rep)
                print(rep.render_text())
                print(f"\n✅ RESULTADO FINAL: x ≈ {sol['x']}, iter = {sol['iterations']}, ||Δx||∞ = {sol['err']:.3e}")

            elif op == "1":  # Lagrange
                pts_str = ask_str("Puntos (x,y) separados por ';' ej: 0,1; 1,3; 2,2 : ")
                points = parse_points(pts_str)
                validate_points(points)
                x_eval_str = ask_str("x a interpolar (opcional, ENTER para solo polinomio): ")

                x_eval = float(x_eval_str) if x_eval_str else None
                sol = lagrange_interpolation(points, x_eval, rep)
                print(rep.render_text())
                if x_eval is not None:
                    print(f"\n✅ RESULTADO FINAL: P({x_eval}) ≈ {sol['y_eval']:.10f}")
                plot_interpolation(points, sol["poly_func"], x_eval=x_eval, title="Interpolación de Lagrange")

            elif op == "7":  # Newton interpolación
                pts_str = ask_str("Puntos (x,y) separados por ';' ej: 0,1; 1,3; 2,2 : ")
                points = parse_points(pts_str)
                validate_points(points)
                x_eval_str = ask_str("x a interpolar (opcional, ENTER para solo polinomio): ")

                x_eval = float(x_eval_str) if x_eval_str else None
                sol = newton_interpolation(points, x_eval, rep)
                print(rep.render_text())
                if x_eval is not None:
                    print(f"\n✅ RESULTADO FINAL: P({x_eval}) ≈ {sol['y_eval']:.10f}")
                plot_interpolation(points, sol["poly_func"], x_eval=x_eval, title="Interpolación de Newton (Dif. divididas)")

            elif op == "8":  # Mínimos cuadrados
                pts_str = ask_str("Datos (x,y) separados por ';' ej: 0,1; 1,2; 2,2.5; 3,3.7 : ")
                points = parse_points(pts_str)
                validate_points(points)
                degree = ask_int("Grado del polinomio (ej: 1,2,3): ")
                sol = least_squares_poly(points, degree, rep)
                print(rep.render_text())
                print(f"\n✅ RESULTADO FINAL: coeficientes (a0..ad) = {sol['coeffs']}")
                plot_least_squares(points, sol["poly_func"], title="Mínimos Cuadrados: ajuste polinomial")

            elif op == "5":  # Diferencias finitas BVP 2º orden lineal
                print("Resolver BVP lineal: y'' = p(x) y' + q(x) y + r(x),  con y(a)=ya, y(b)=yb")
                p_str = ask_str("p(x) (ej: 0): ")
                q_str = ask_str("q(x) (ej: -1): ")
                r_str = ask_str("r(x) (ej: sin(x)): ")
                a = ask_float("a: ")
                b = ask_float("b: ")
                ya = ask_float("y(a)=: ")
                yb = ask_float("y(b)=: ")
                n = ask_int("Número de nodos (>= 3): ")
                if n < 3:
                    raise ValueError("n debe ser >= 3")
                validate_interval(a, b)

                sol = finite_diff_bvp_linear2(p_str, q_str, r_str, a, b, ya, yb, n, rep)
                print(rep.render_text())
                print(f"\n✅ RESULTADO FINAL: y(x) en nodos (x_i, y_i) generado. Nodos = {len(sol['x'])}")
                plot_bvp_solution(sol["x"], sol["y"], title="Diferencias Finitas: solución BVP")

            elif op == "2":  # Newton sistemas no lineales
                print("Sistema: ingresa ecuaciones en variables x1,x2,...,xn")
                print("Ejemplo n=2: f1=x1**2+x2-37 ; f2=x1-x2**2-5")
                n = ask_int("Dimensión n: ")
                eqs = []
                for i in range(n):
                    eqs.append(ask_str(f"f{i+1}(x1..xn)= "))
                x0_str = ask_str("Vector inicial x0 (ej: 1,1, ENTER no permitido): ")
                tol = ask_float("Tolerancia (ej: 1e-8): ")
                itmax = ask_int("Máx iteraciones: ")
                validate_tol_iter(tol, itmax)
                x0 = parse_vector(x0_str, n=n)

                funcs = parse_system_functions(eqs, n=n)
                sol = newton_systems(funcs, x0, tol, itmax, rep)
                print(rep.render_text())
                print(f"\n✅ RESULTADO FINAL: x ≈ {sol['x']}, iter = {sol['iterations']}, ||F(x)||∞ = {sol['fnorm']:.3e}")

            else:
                print("Opción no válida.")

        except Exception as e:
            print("\n❌ Error:", str(e))

if __name__ == "__main__":
    run()
