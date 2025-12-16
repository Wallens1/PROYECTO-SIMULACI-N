import numpy as np

def validate_tol_iter(tol: float, itmax: int):
    if tol <= 0:
        raise ValueError("La tolerancia debe ser > 0.")
    if itmax <= 0:
        raise ValueError("El máximo de iteraciones debe ser > 0.")

def validate_interval(a: float, b: float):
    if a == b:
        raise ValueError("El intervalo debe tener a != b.")
    if a > b:
        raise ValueError("Se requiere a < b.")

def validate_square_matrix(A: np.ndarray, b: np.ndarray):
    if A.ndim != 2:
        raise ValueError("A debe ser 2D.")
    m, n = A.shape
    if m != n:
        raise ValueError(f"A debe ser cuadrada. Se recibió {m}x{n}.")
    if b.shape[0] != n:
        raise ValueError("Dimensión de b incompatible con A.")

def validate_points(points):
    if len(points) < 2:
        raise ValueError("Se requieren al menos 2 puntos.")
    xs = [p[0] for p in points]
    if len(set(xs)) != len(xs):
        raise ValueError("Los x_i deben ser distintos (no se permiten repetidos).")
