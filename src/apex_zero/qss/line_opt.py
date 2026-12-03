"""Minimum-curvature line within the track edges (P5.2): the calibration line.

The line is a lateral offset ``n(s)`` from the asset's reference line (the geometric
centerline, asset v2), sampled every ``step_m``. It minimises the summed squared path
curvature subject to ``-w_right + margin <= n <= w_left - margin`` (``margin``, default 0: the
car's centre may reach an edge, as the reference sim allows).

Curvature of the offset path, linearised about ``n = 0`` (Braghin et al. 2008; Heilmeier et
al. 2019 use the same quadratic form)::

    kappa_path ~ kappa_ref + n'' + kappa_ref^2 n

so the problem is a bounded linear least-squares problem ``min ||J n + kappa_ref||^2``, a convex
QP with box bounds and a banded (periodic pentadiagonal) Hessian ``J^T J``. It is solved by a
primal active-set method (``box_qp``): sparse direct solves on the free variables, clamping
violators and releasing bounds whose gradient points inwards, until the KKT conditions hold
(no QP dependency; ``scipy.optimize.lsq_linear`` took 10 s per solve and hit its iteration
cap on Suzuka). The linearisation is poor in hairpins
(``kappa_ref n`` up to ~0.4), so it is refined by Gauss-Newton steps on the **exact**
discrete curvature of the offset path (Menger curvature of three consecutive points) with
the same ``J``. It is the baseline line; it is not a lap-time-optimal racing line.

It is the line the QSS solver runs on, never a ghost's line: positions are map-matched, so
the data contain no driver line (ADR 0003).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import spsolve

from apex_zero.track.asset import TrackAsset
from apex_zero.track.frenet import RefLine, interp_periodic
from apex_zero.track.reconstruct import heading_curvature

__all__ = ["DEFAULT_MARGIN_M", "QssLine", "box_qp", "menger_curvature", "min_curvature_line"]

FloatArray = NDArray[np.float64]

#: Distance [m] kept between the car's centre and each measured edge. 0: the centre may reach the
#: edge, the reference sim's current off-track rule (sim/reference.py). P7.4 later allows half
#: a car width beyond it; 1.5 m (half the car plus clearance) was tried and fitted no better.
DEFAULT_MARGIN_M: float = 0.0


@dataclass(frozen=True)
class QssLine:
    """A line along the track, sampled uniformly in its own arc length.

    Attributes:
        s_path: ``(K,)`` arc length along the line [m], uniform.
        length: Line length [m].
        s_ref: ``(K,)`` the reference-line ``s`` of each point [m] (for track channels, DRS,
            active aero, and comparison with ghosts).
        n: ``(K,)`` lateral offset from the reference line [m].
        xyz: ``(K, 3)`` world position [m].
        kappa: ``(K,)`` curvature of the line [1/m].
        grade: ``(K,)`` ``dz/ds`` along the line.
        bank: ``(K,)`` bank [rad].
        kappa_v: ``(K,)`` vertical curvature [1/m].
        kappa_ref: ``(K,)`` reference-line curvature at ``s_ref`` (2026 active-aero flag, as in
            the sim).
        n_opt: ``(M,)`` the optimised offsets on the coarse grid ``s_opt`` [m] (diagnostic).
        s_opt: ``(M,)`` coarse reference grid [m].
    """

    s_path: FloatArray
    length: float
    s_ref: FloatArray
    n: FloatArray
    xyz: FloatArray
    kappa: FloatArray
    grade: FloatArray
    bank: FloatArray
    kappa_v: FloatArray
    kappa_ref: FloatArray
    n_opt: FloatArray
    s_opt: FloatArray

    @classmethod
    def from_offsets(
        cls, asset: TrackAsset, s_opt: FloatArray, n_opt: FloatArray, ell_kappa_m: float = 5.0
    ) -> QssLine:
        """The line ``n(s)`` (offsets on ``s_opt``) on the asset, resampled at 1 m.

        ``ell_kappa_m``: curvature smoothing [m]; 5 m is the point spacing of the TUMFTM edges
        behind the reference line (10 m flattened short chicanes by ~20 %).
        """
        s_fine = np.asarray(asset.s, dtype=np.float64)
        n_fine = interp_periodic(s_opt, n_opt, s_fine, asset.length)
        nrm = asset.line.normals
        xyz = asset.xyz.copy()
        xyz[:, :2] += nrm * n_fine[:, None]
        seg = np.linalg.norm(np.diff(np.vstack([xyz, xyz[:1]]), axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        path = RefLine.resample(xyz, 1.0)
        # s_ref of each resampled point: invert the cumulative arc length of the fine points
        s_ref = np.interp(path.s, cum, np.append(s_fine, asset.length)) % asset.length
        _, kappa = heading_curvature(path, ell_kappa_m)
        ratio = np.interp(path.s, cum[:-1], np.full(len(seg), 1.0) * seg / asset.ds)
        theta = np.arctan(asset.at("grade", s_ref) / np.maximum(ratio, 1e-6))
        grade = np.tan(theta)
        kv = (np.roll(theta, -1) - np.roll(theta, 1)) / (2.0 * path.ds)
        return cls(
            s_path=path.s,
            length=path.length,
            s_ref=s_ref,
            n=interp_periodic(s_fine, n_fine, s_ref, asset.length),
            xyz=path.xyz,
            kappa=kappa,
            grade=grade,
            bank=asset.at("bank", s_ref),
            kappa_v=kv,
            kappa_ref=asset.at("kappa", s_ref),
            n_opt=np.asarray(n_opt, dtype=np.float64),
            s_opt=np.asarray(s_opt, dtype=np.float64),
        )

    @classmethod
    def centerline(cls, asset: TrackAsset) -> QssLine:
        """The reference line itself (``n = 0``)."""
        s_opt = np.asarray(asset.s, dtype=np.float64)
        return cls.from_offsets(asset, s_opt, np.zeros(len(s_opt)))


def menger_curvature(xy: FloatArray) -> FloatArray:
    """Signed curvature of a closed polyline at each vertex (circle through 3 points).

    Args:
        xy: ``(M, 2)`` vertices.

    Returns:
        ``(M,)`` curvature [1/m] (> 0 turning left).
    """
    a = xy - np.roll(xy, 1, axis=0)
    b = np.roll(xy, -1, axis=0) - xy
    c = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(c, axis=1)
    out: FloatArray = 2.0 * cross / np.maximum(denom, 1e-12)
    return out


def box_qp(
    hess: sparse.csr_matrix,
    grad0: FloatArray,
    lo: FloatArray,
    hi: FloatArray,
    max_iter: int = 20000,
) -> FloatArray:
    """``argmin 1/2 x^T H x + g^T x`` subject to ``lo <= x <= hi`` (H sparse, positive definite).

    Primal active-set method (Nocedal & Wright 2006, Alg. 16.3, specialised to bounds): from a
    feasible point, step towards the minimiser over the free variables, stopping at the first
    bound that blocks (it joins the active set); at a free minimiser, release the bound with
    the most wrong-signed gradient. Each iteration is one sparse direct solve.

    Raises:
        ValueError: No convergence in ``max_iter`` iterations.
    """
    m = len(grad0)
    hess = hess.tocsr()
    x = np.clip(np.zeros(m), lo, hi)
    at_lo = x <= lo
    at_hi = (x >= hi) & ~at_lo
    for _ in range(max_iter):
        fixed = at_lo | at_hi
        free = ~fixed
        target = x.copy()
        if free.any():
            rhs = -(grad0[free] + hess[free][:, fixed] @ x[fixed])
            target[free] = spsolve(hess[free][:, free].tocsc(), rhs)
        p = target - x
        with np.errstate(divide="ignore", invalid="ignore"):
            a_lo = np.where(free & (p < 0), (lo - x) / p, np.inf)
            a_hi = np.where(free & (p > 0), (hi - x) / p, np.inf)
        alpha = min(1.0, float(a_lo.min()), float(a_hi.min()))
        x = x + alpha * p
        if alpha < 1.0:  # a bound blocks: activate it
            k_lo, k_hi = int(np.argmin(a_lo)), int(np.argmin(a_hi))
            if a_lo[k_lo] <= a_hi[k_hi]:
                at_lo[k_lo], x[k_lo] = True, lo[k_lo]
            else:
                at_hi[k_hi], x[k_hi] = True, hi[k_hi]
            continue
        g = hess @ x + grad0
        wrong = np.where(at_lo, -g, 0.0) + np.where(at_hi, g, 0.0)  # > 0: wants to leave
        k = int(np.argmax(wrong))
        if wrong[k] <= 1e-12 * max(1.0, float(np.abs(g).max())):
            return np.clip(x, lo, hi)
        at_lo[k] = at_hi[k] = False
    raise ValueError("box_qp: active set did not converge")


def min_curvature_line(
    asset: TrackAsset,
    step_m: float = 5.0,
    margin_m: float = DEFAULT_MARGIN_M,
    iterations: int = 5,
) -> QssLine:
    """The minimum-curvature line within the edges (module docstring).

    Args:
        asset: Track (reference line, curvature, widths).
        step_m: Spacing of the optimisation grid [m].
        margin_m: Distance kept from each edge [m].
        iterations: Gauss-Newton refinements on the exact curvature.
    """
    m = max(int(round(asset.length / step_m)), 16)
    h = asset.length / m
    s_opt: FloatArray = np.arange(m, dtype=np.float64) * h
    xy0 = interp_periodic(asset.s, asset.xyz[:, :2], s_opt, asset.length)
    nrm = interp_periodic(asset.s, asset.line.normals, s_opt, asset.length)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    k_ref = menger_curvature(xy0)
    lo = -asset.at("w_right", s_opt) + margin_m
    hi = asset.at("w_left", s_opt) - margin_m
    bad = lo > hi  # narrower than twice the margin: keep the middle
    lo[bad] = hi[bad] = 0.5 * (lo[bad] + hi[bad])
    hi[bad] += 1e-6
    i = np.arange(m)
    d2 = sparse.csr_matrix(
        (
            np.concatenate([np.full(m, -2.0), np.ones(m), np.ones(m)]) / h**2,
            (np.concatenate([i, i, i]), np.concatenate([i, (i + 1) % m, (i - 1) % m])),
        ),
        shape=(m, m),
    )
    jac = (d2 + sparse.diags(k_ref**2)).tocsr()
    n = np.zeros(m)
    for _ in range(iterations + 1):
        kappa = menger_curvature(xy0 + nrm * n[:, None])
        # min ||J n - (J n_k - kappa_k)||^2  ->  H = J^T J, g = -J^T (J n_k - kappa_k)
        target = jac @ n - kappa
        n_new = box_qp((jac.T @ jac).tocsr(), -(jac.T @ target), lo, hi)
        step = n_new - n
        n = n_new
        if float(np.max(np.abs(step))) < 1e-3:
            break
    return QssLine.from_offsets(asset, s_opt, n)
