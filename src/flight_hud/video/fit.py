"""Two small optimisers, enough for the few parameters fitted here.

- ``robust_lsq``: Levenberg-Marquardt on residuals with Huber weights
  (iteratively reweighted), finite-difference Jacobian.
- ``nelder_mead``: the downhill simplex method, for objectives that are not
  sums of squares.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def huber_weights(r: np.ndarray, scale: float) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= scale, 1.0, scale / np.maximum(a, 1e-300))


def robust_lsq(
    fun: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    scale: float,
    steps: np.ndarray,
    iterations: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimise sum(huber(fun(x))) from ``x0``.

    ``scale`` is where residuals stop counting quadratically; ``steps`` are
    the finite-difference steps per parameter. Returns (x, final residuals).
    """
    x = np.asarray(x0, dtype=np.float64).copy()
    steps = np.asarray(steps, dtype=np.float64)
    r = fun(x)
    lam = 1e-3

    def cost(res: np.ndarray) -> float:
        a = np.abs(res)
        return float(np.where(a <= scale, 0.5 * a * a, scale * (a - 0.5 * scale)).sum())

    c = cost(r)
    for _ in range(iterations):
        w = huber_weights(r, scale)
        jac = np.empty((len(r), len(x)))
        for k in range(len(x)):
            dx = np.zeros_like(x)
            dx[k] = steps[k]
            jac[:, k] = (fun(x + dx) - fun(x - dx)) / (2 * steps[k])
        jw = jac * w[:, None]
        a = jw.T @ jac
        g = jw.T @ r
        improved = False
        for _ in range(10):
            delta = -np.linalg.solve(a + lam * np.diag(np.diag(a) + 1e-12), g)
            rn = fun(x + delta)
            cn = cost(rn)
            if cn < c:
                x, r, lam = x + delta, rn, max(lam / 3, 1e-9)
                improved = c - cn > 1e-10 * max(c, 1e-300)
                c = cn
                break
            lam *= 10
        if not improved:
            break
    return x, r


def nelder_mead(
    f: Callable[[np.ndarray], float],
    x0: np.ndarray,
    steps: np.ndarray,
    iterations: int = 2000,
    tol: float = 1e-7,
) -> tuple[np.ndarray, float]:
    """Minimise ``f`` from ``x0``; ``steps`` size the first simplex. Returns (x, f(x))."""
    x0 = np.asarray(x0, dtype=np.float64)
    n = len(x0)
    pts = np.vstack([x0] + [x0 + np.eye(n)[k] * steps[k] for k in range(n)])
    vals = np.array([f(p) for p in pts])
    for _ in range(iterations):
        order = np.argsort(vals)
        pts, vals = pts[order], vals[order]
        if abs(vals[-1] - vals[0]) <= tol * (abs(vals[0]) + tol):
            break
        centroid = pts[:-1].mean(axis=0)
        xr = centroid + (centroid - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = centroid + 2 * (centroid - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            inside = fr >= vals[-1]
            xc = centroid + 0.5 * ((pts[-1] if inside else xr) - centroid)
            fc = f(xc)
            if fc < min(fr, vals[-1]):
                pts[-1], vals[-1] = xc, fc
            else:  # shrink towards the best point
                pts[1:] = pts[0] + 0.5 * (pts[1:] - pts[0])
                vals[1:] = [f(p) for p in pts[1:]]
    k = int(np.argmin(vals))
    return pts[k], float(vals[k])
