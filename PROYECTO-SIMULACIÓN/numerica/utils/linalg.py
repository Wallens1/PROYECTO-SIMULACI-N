import numpy as np

def inf_norm(v: np.ndarray) -> float:
    return float(np.max(np.abs(v)))

def is_diagonally_dominant(A: np.ndarray) -> bool:
    D = np.abs(np.diag(A))
    S = np.sum(np.abs(A), axis=1) - D
    return bool(np.all(D >= S) and np.any(D > S))
