import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, List, Tuple

def plot_function_root_fig(f: Callable[[float], float], a: float, b: float, root: float, title: str):
    xs = np.linspace(a, b, 800)
    ys = np.array([f(x) for x in xs], dtype=float)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.axhline(0.0)
    ax.plot(xs, ys)
    ax.scatter([root], [f(root)], marker="o")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig

def plot_interpolation_fig(points: List[Tuple[float, float]], poly_func: Callable[[float], float], x_eval=None, title="Interpolación"):
    xs_pts = np.array([p[0] for p in points], dtype=float)
    ys_pts = np.array([p[1] for p in points], dtype=float)

    xs = np.linspace(xs_pts.min(), xs_pts.max(), 800)
    ys = np.array([poly_func(x) for x in xs], dtype=float)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(xs, ys)
    ax.scatter(xs_pts, ys_pts, marker="o")
    if x_eval is not None:
        ax.scatter([x_eval], [poly_func(x_eval)], marker="x")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig

def plot_least_squares_fig(points, poly_func, title="Mínimos Cuadrados"):
    xs_pts = np.array([p[0] for p in points], dtype=float)
    ys_pts = np.array([p[1] for p in points], dtype=float)

    xs = np.linspace(xs_pts.min(), xs_pts.max(), 800)
    ys = np.array([poly_func(x) for x in xs], dtype=float)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(xs, ys)
    ax.scatter(xs_pts, ys_pts, marker="o")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig

def plot_bvp_solution_fig(x, y, title="BVP"):
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(x, y)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y(x)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


# Convenience wrappers that create the figure and display it for CLI use.
def plot_function_root(f: Callable[[float], float], a: float, b: float, root: float, title: str = "Raíz"):
    fig = plot_function_root_fig(f, a, b, root, title)
    plt.show()
    return fig


def plot_interpolation(points: List[Tuple[float, float]], poly_func: Callable[[float], float], x_eval=None, title="Interpolación"):
    fig = plot_interpolation_fig(points, poly_func, x_eval=x_eval, title=title)
    plt.show()
    return fig


def plot_least_squares(points, poly_func, title="Mínimos Cuadrados"):
    fig = plot_least_squares_fig(points, poly_func, title=title)
    plt.show()
    return fig


def plot_bvp_solution(x, y, title="BVP"):
    fig = plot_bvp_solution_fig(x, y, title=title)
    plt.show()
    return fig
