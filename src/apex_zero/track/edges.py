"""External track edges registered to our centerline (ADR 0004).

The F1 position feed is map-matched, so it carries no width (ADR 0003). An external source (the
TUMFTM racetrack-database) gives a measured centerline with left/right widths in its own local
frame. This module:

1. **Registers** that centerline to ours with ICP: each external point is matched to the nearest
   point of our (densely resampled, 2D) line and a similarity transform (rotation,
   translation, scale; Umeyama 1991) is solved in closed form, repeated to convergence. The
   start is a grid of rotations (and mirrored axes), keeping the lowest residual. The fitted
   **scale** tests our unit constant: ~1.000 means our metres are metres (P5 prerequisite).
2. **Refuses** the source if the scale is off by more than ``max_scale_dev`` or the RMS
   residual exceeds ``max_rms_m`` (wrong track or layout).
3. Applies the rigid part (scale fixed to 1) and expresses the external edges relative to our
   line: if our line sits at lateral offset ``n`` from the external centerline,
   ``w_left = w_left_ext - n`` and ``w_right = w_right_ext + n``.
4. Marks each ``s`` **matched** where our line lies within the external edges plus
   ``max_outside_m``. This is a **layout-match tolerance only**: our line is the feed's
   reference line, not a car, and it can run a few metres from the measured centreline and
   beyond an edge (Monza chicanes: up to ~2.3 m). It is never a track-limit or kerb allowance;
   track limits come from the measured edges (IMPLEMENTATION.md P7.4). Elsewhere
   the layout differs (or the registration failed locally) and the caller falls back.

Where our line lies beyond an edge (within the tolerance), that side's width would be negative;
``TrackAsset`` widths must be positive, so it is clamped to ``min_width_m`` and counted in
``outside_frac``. **Known limitation:** the clamped boundary sits up to the excursion distance
*outside* the measured edge there, i.e. the stored limit is too loose on those stretches
(Monza: 1.8 % of the lap). Phase 7 must not use it as is (``docs/todo.md``). The edges are
horizontal (the external data is 2D).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from apex_zero.errors import TrackReconstructionError
from apex_zero.track.centerline import continuous_s
from apex_zero.track.frenet import RefLine, interp_periodic, world_to_frenet

__all__ = [
    "ExternalEdges",
    "ExternalTrack",
    "Registration",
    "fit_similarity",
    "register_edges",
]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ExternalTrack:
    """An external centerline with widths, in its own frame, plus its provenance.

    Attributes:
        xy: ``(M, 2)`` closed centerline [m], order of travel.
        w_left: ``(M,)`` width to the left [m].
        w_right: ``(M,)`` width to the right [m].
        source: Citation (URL pinned to a version, licence).
        sha256: Hash of the source file.
    """

    xy: FloatArray
    w_left: FloatArray
    w_right: FloatArray
    source: str
    sha256: str


@dataclass(frozen=True)
class Registration:
    """Similarity transform mapping external points onto our line: ``y = scale R x + t``.

    Attributes:
        scale: Fitted scale (1.0: same units).
        rotation_deg: Rotation [deg].
        translation: ``(2,)`` translation [m].
        mirrored: Whether the external y axis had to be flipped.
        rms_m: RMS distance of external points to our line after the fit [m].
        p95_m: 95th percentile of that distance [m].
        length_ratio: Our line's 2D length / the external centerline's length.
    """

    scale: float
    rotation_deg: float
    translation: FloatArray
    mirrored: bool
    rms_m: float
    p95_m: float
    length_ratio: float

    def apply(self, xy: FloatArray, with_scale: bool = True) -> FloatArray:
        """Transform external ``(N, 2)`` points into our frame."""
        a = np.deg2rad(self.rotation_deg)
        r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        p = xy * np.array([1.0, -1.0]) if self.mirrored else xy
        s = self.scale if with_scale else 1.0
        out: FloatArray = s * (p @ r.T) + self.translation
        return out


@dataclass(frozen=True)
class ExternalEdges:
    """External edges on our line's grid.

    Attributes:
        w_left: ``(N,)`` left width from our line [m] (> 0).
        w_right: ``(N,)`` right width [m] (> 0).
        matched: ``(N,)`` where the layout matches (see module docstring).
        offset_n: ``(N,)`` our line's lateral offset from the external centerline [m].
        outside: ``(N,)`` where our line lies beyond an external edge (width clamped).
        mid_n: ``(N,)`` lateral offset [m] of the midpoint between the measured edges from our
            line (unclamped: ``(w_left_raw - w_right_raw) / 2``); the geometric centerline.
        registration: The fitted transform.
        rigid: The same with the scale fixed to 1 (applied to the edges).
    """

    w_left: FloatArray
    w_right: FloatArray
    matched: NDArray[np.bool_]
    offset_n: FloatArray
    outside: NDArray[np.bool_]
    registration: Registration
    mid_n: FloatArray
    rigid: Registration


def _umeyama(
    x: FloatArray, y: FloatArray, with_scale: bool
) -> tuple[float, FloatArray, FloatArray]:
    """Least-squares ``y ~ s R x + t`` (Umeyama 1991, reflection excluded)."""
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mx, y - my
    u, d, vt = np.linalg.svd(yc.T @ xc / len(x))
    sign = np.eye(2)
    if np.linalg.det(u @ vt) < 0:
        sign[1, 1] = -1.0
    r = u @ sign @ vt
    s = float(np.trace(np.diag(d) @ sign) / np.mean(np.sum(xc**2, axis=1))) if with_scale else 1.0
    return s, r, my - s * r @ mx


def _icp(
    x: FloatArray,
    tree: cKDTree,
    dense: FloatArray,
    s: float,
    r: FloatArray,
    t: FloatArray,
    iterations: int,
    with_scale: bool,
) -> tuple[float, FloatArray, FloatArray, FloatArray]:
    for _ in range(iterations):
        y = dense[tree.query(s * x @ r.T + t)[1]]
        s, r, t = _umeyama(x, y, with_scale)
    dist = np.asarray(tree.query(s * x @ r.T + t)[0], dtype=np.float64)
    return s, r, t, dist


def fit_similarity(
    line: RefLine,
    ext_xy: FloatArray,
    *,
    with_scale: bool = True,
    n_angles: int = 36,
    iterations: int = 100,
    start: Registration | None = None,
    allow_mirror: bool = True,
) -> Registration:
    """Register external ``(M, 2)`` points to ``line`` (ICP + Umeyama, see module docstring).

    The global search over ``n_angles`` start rotations (and mirrored axes) runs on a decimated
    problem (line at 2 m, every 4th external point); the best start is then refined at full
    resolution (line at 0.25 m, all points). ``start`` skips the search and refines from a
    previous registration. ``allow_mirror=False`` only considers proper rotations.
    """
    dense = RefLine.resample(np.column_stack([line.xyz[:, :2], np.zeros(len(line.s))]), 0.25)
    pts = dense.xyz[:, :2]
    tree = cKDTree(pts)
    if start is None:
        coarse = RefLine.resample(np.column_stack([line.xyz[:, :2], np.zeros(len(line.s))]), 2.0)
        cpts = coarse.xyz[:, :2]
        ctree = cKDTree(cpts)
        best: tuple[float, bool, float, FloatArray, FloatArray] | None = None
        for mirrored in (False, True) if allow_mirror else (False,):
            x = (ext_xy * np.array([1.0, -1.0]) if mirrored else ext_xy)[::4]
            for ang in np.linspace(0, 2 * np.pi, n_angles, endpoint=False):
                r0 = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
                t0 = cpts.mean(axis=0) - r0 @ x.mean(axis=0)
                s, r, t, dist = _icp(x, ctree, cpts, 1.0, r0, t0, 15, with_scale)
                rms = float(np.sqrt(np.mean(dist**2)))
                if best is None or rms < best[0]:
                    best = (rms, mirrored, s, r, t)
        assert best is not None
        _, mirrored, s, r, t = best
    else:
        a0 = np.deg2rad(start.rotation_deg)
        r = np.array([[np.cos(a0), -np.sin(a0)], [np.sin(a0), np.cos(a0)]])
        mirrored, s, t = start.mirrored, start.scale if with_scale else 1.0, start.translation
    x = ext_xy * np.array([1.0, -1.0]) if mirrored else ext_xy
    s, r, t, dist = _icp(x, tree, pts, s, r, t, iterations, with_scale)
    ext_len = float(np.linalg.norm(np.diff(np.vstack([ext_xy, ext_xy[:1]]), axis=0), axis=1).sum())
    return Registration(
        scale=s,
        rotation_deg=float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))),
        translation=t,
        mirrored=mirrored,
        rms_m=float(np.sqrt(np.mean(dist**2))),
        p95_m=float(np.percentile(dist, 95)),
        length_ratio=dense.length / ext_len,
    )


def register_edges(
    line: RefLine,
    ext_xy: FloatArray,
    ext_w_left: FloatArray,
    ext_w_right: FloatArray,
    *,
    max_outside_m: float = 3.0,
    min_width_m: float = 0.1,
    max_scale_dev: float = 0.005,
    max_rms_m: float = 5.0,
    transform: tuple[Registration, Registration] | None = None,
) -> ExternalEdges:
    """External edges expressed on ``line``'s grid (see module docstring).

    ``transform``: the ``(similarity, rigid)`` pair of an earlier call (``ExternalEdges``
    ``.registration`` and ``.rigid``) to reuse instead of fitting. The transform maps the
    external frame onto the cars' world frame, whatever line it was fitted against; refitting
    it to a line built from the edges themselves (the edge midline) would be biased wherever
    the external centerline is not the midpoint of its edges.

    Raises:
        TrackReconstructionError: The fitted scale or residual says this is not the same track
            in the same units.
    """
    reg = fit_similarity(line, ext_xy) if transform is None else transform[0]
    if abs(reg.scale - 1.0) > max_scale_dev or reg.rms_m > max_rms_m:
        raise TrackReconstructionError(
            f"external edges do not match: scale {reg.scale:.5f} (allowed 1 ± {max_scale_dev}), "
            f"RMS {reg.rms_m:.2f} m (allowed {max_rms_m} m)"
        )
    # rigid refit with the scale fixed to 1, then the external line in our frame
    rigid = (
        fit_similarity(line, ext_xy, with_scale=False, start=reg)
        if transform is None
        else transform[1]
    )
    xy = rigid.apply(ext_xy)
    wl_ext, wr_ext = np.asarray(ext_w_left, float), np.asarray(ext_w_right, float)
    if rigid.mirrored:
        wl_ext, wr_ext = wr_ext, wl_ext
    ext = RefLine.resample(np.column_stack([xy, np.zeros(len(xy))]), 1.0)
    seg = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
    s_ext = np.concatenate([[0.0], np.cumsum(seg)[:-1]]) * (ext.length / seg.sum())

    ours = np.column_stack([line.xyz[:, :2], np.zeros(len(line.s))])
    coarse = world_to_frenet(ext, ours)  # 3D-nearest seed (z = 0: plain 2D)
    hint = continuous_s(coarse.s, ext.length)
    f = world_to_frenet(ext, ours, s_hint=hint, window_m=30.0)
    # does our travel direction follow the external order?
    step = np.mod(np.diff(f.s) + ext.length / 2, ext.length) - ext.length / 2
    reversed_order = float(np.median(step)) < 0
    if reversed_order:
        # travelling the other way: the external "left" is our right, and n flips sign
        wl_ext, wr_ext = wr_ext, wl_ext
        n = -f.n
    else:
        n = f.n
    wl = interp_periodic(s_ext, wl_ext, f.s, ext.length)
    wr = interp_periodic(s_ext, wr_ext, f.s, ext.length)
    valid = f.valid & np.isfinite(n)
    n = np.where(valid, n, 0.0)
    matched = valid & (n <= wl + max_outside_m) & (n >= -(wr + max_outside_m))
    raw_left, raw_right = wl - n, wr + n
    outside = matched & ((raw_left < min_width_m) | (raw_right < min_width_m))
    return ExternalEdges(
        w_left=np.maximum(raw_left, min_width_m),
        w_right=np.maximum(raw_right, min_width_m),
        matched=matched,
        offset_n=n,
        outside=outside,
        registration=reg,
        mid_n=0.5 * (raw_left - raw_right),
        rigid=rigid,
    )
