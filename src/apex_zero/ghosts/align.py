"""Align a driver lap to a track: ``s(t)``, exact line crossings, 50 Hz resampling (P3.3, P3.4).

Steps (``SKILLS.md`` -> *extract-ghost*):

1. **Project** the lap's raw position samples (plus ~5 s of context from the neighbouring laps,
   so both line crossings lie well inside the data) onto the track's reference line with the
   ``s``-continuity window (``track.centerline.project_laps``; safe at Suzuka's crossover). The
   lateral offset ``n`` is kept only as a diagnostic: F1 positions are map-matched (ADR 0003), so
   it is not the driver's line and is never stored in the ghost.
2. **Unwrap** ``s`` so it runs continuously from before ``s = 0`` to past ``s = L``, and make it
   **monotone** with pool-adjacent-violators isotonic regression (removes small backward steps).
3. **Fuse with speed** (a deviation from a plain PCHIP of positions, measured 2026-11-28):
   OpenF1 location timestamps jitter by ~0.07-0.08 s RMS relative to the positions they carry
   (raw sample-to-sample speeds reach 146 m/s on a 90 m/s lap; residuals against integrated
   speed are ~4 m RMS, up to 27 m). Interpolating positions alone puts that jitter straight into
   the crossing times (lap-time errors up to 0.12 s, RMS 0.058 s over the 2024 Suzuka Q top 20).
   Instead ``s(t) = S_v(t) + c(t)``: ``S_v`` is the integral of the telemetry speed (short-term
   shape; it matches position distance to 0.1-0.3 % over a lap) and ``c`` a smoothing spline of
   the position residuals ``s_i - S_v(t_i)`` with time scale ``FUSION_ELL_S`` (slow drift and
   absolute anchoring). ``FUSION_ELL_S`` = 2 s is chosen **without official lap times**: it
   minimises the 5-fold held-out position error (predicting left-out position samples) over
   every accurate 2024 Q lap at Suzuka (74) and Monza (89); both tracks give 2.0 s (Suzuka
   3.38 m, Monza 3.67 m; 1 s: 3.47/3.76 m, 3 s: 3.43/3.71 m). An earlier choice of 3 s, made on
   lap-time agreement, carried a +0.009 s lap-time bias: the stiffer the correction, the more
   the crossings follow the speed integral, whose distance runs up to ±2 % off the reference
   line locally (``docs/data.md``).
4. **Crossings** of ``s = 0`` and ``s = L`` on the fused ``s(t)`` (200 Hz grid, linear), so the
   lap's start and end need not fall on a sample. Ghost time is ``t = 0`` at the first.
5. **Resample** ``s(t)`` to 50 Hz. Car channels are merged by ``extract.py``.

Validation (P3.4), each with its tolerance from ``IMPLEMENTATION.md``:

- position-derived lap time (crossing to crossing) vs the official lap time: within
  ``LAP_TIME_TOL_S`` = 0.075 s, 3σ of the measured spread (σ = 0.025 s over 162 accurate 2024 Q
  laps at Suzuka and Monza; approved 2026-12-01, ``docs/data.md``);
- raw samples inside the track boundaries (``-w_right <= n <= w_left``): at least 99 %; with
  map-matched data this is a projection sanity check, not a line check;
- ghost vs positions: RMS distance along the track between the ghost's ``s(t)`` and the raw
  projected positions of the lap, within ``POSITION_RMS_TOL_M``. (A ``ds/dt`` vs ``Speed`` check
  would be circular, since ``s(t)`` is built from ``Speed``.) Over the 163 accurate 2024 Q laps
  at Suzuka and Monza it is 2.68-3.99 m (median 3.12 m, 99th percentile 3.75 m, Q3 + 3 IQR
  3.93 m): the floor is OpenF1's timestamp jitter (~0.07 s at 50-90 m/s). The limit, 5 m, sits
  above every observed lap with margin; a lap beyond it has positions the speed trace cannot
  explain (a projection jump, a data gap, a clock fault).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import make_smoothing_spline

from apex_zero.errors import GhostAlignmentError
from apex_zero.track.asset import TrackAsset
from apex_zero.track.centerline import LapPoints, project_laps

__all__ = [
    "FUSION_ELL_S",
    "LAP_TIME_TOL_S",
    "MIN_INSIDE_FRAC",
    "RATE_HZ",
    "POSITION_RMS_TOL_M",
    "Alignment",
    "AlignmentChecks",
    "align_lap",
    "check_alignment",
    "fuse_speed",
    "isotonic",
]

FloatArray = NDArray[np.float64]

RATE_HZ: float = 50.0
LAP_TIME_TOL_S: float = 0.075
MIN_INSIDE_FRAC: float = 0.99
#: Ghost vs raw projected positions, RMS [m] (module docstring, validation).
POSITION_RMS_TOL_M: float = 5.0
#: Fusion time scale [s] (module docstring, step 3).
FUSION_ELL_S: float = 2.0
_DENSE_HZ: float = 200.0


def isotonic(y: FloatArray) -> FloatArray:
    """Least-squares non-decreasing fit (pool adjacent violators, equal weights).

    Args:
        y: ``(N,)`` values.

    Returns:
        ``(N,)`` the closest non-decreasing sequence in the L2 sense.
    """
    vals: list[float] = []
    counts: list[int] = []
    for v in np.asarray(y, dtype=np.float64):
        vals.append(float(v))
        counts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            c = counts[-2] + counts[-1]
            m = (vals[-2] * counts[-2] + vals[-1] * counts[-1]) / c
            vals[-2:] = [m]
            counts[-2:] = [c]
    return np.repeat(np.array(vals), np.array(counts))


@dataclass(frozen=True)
class Alignment:
    """A lap aligned to a track.

    Attributes:
        t: ``(K,)`` ghost time [s], 0 at the ``s = 0`` crossing, uniform at ``RATE_HZ``; the last
            sample is ``lap_time_s`` exactly.
        s: ``(K,)`` distance along the track [m], ``0 .. L``.
        ds_dt: ``(K,)`` fused speed along the track at ``t`` [m/s].
        t0_session: Session time of the ``s = 0`` crossing [s].
        lap_time_s: Position-derived lap time (``s = L`` crossing minus ``s = 0`` crossing) [s].
        sample_t: ``(M,)`` raw sample times relative to ``t0_session`` [s].
        sample_s: ``(M,)`` raw samples' monotone, unwrapped ``s`` [m].
        sample_n: ``(M,)`` raw samples' lateral offset (diagnostic only) [m].
        position_rms_m: RMS of the lap's raw ``s`` minus the ghost's ``s(t)`` at the sample
            times, in-lap samples only [m].
        inside_frac: Fraction of in-lap raw samples inside the boundaries.
        backward_m: Largest correction made by the isotonic fit [m].
    """

    t: FloatArray
    s: FloatArray
    ds_dt: FloatArray
    t0_session: float
    lap_time_s: float
    sample_t: FloatArray
    sample_s: FloatArray
    sample_n: FloatArray
    position_rms_m: float
    inside_frac: float
    backward_m: float


def fuse_speed(
    sample_t: FloatArray,
    sample_s: FloatArray,
    car_t: FloatArray,
    car_v: FloatArray,
    ell_s: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """``s(t) = S_v(t) + c(t)`` on a dense grid (module docstring, step 3).

    Args:
        sample_t: ``(M,)`` position sample times [s].
        sample_s: ``(M,)`` their (monotone, unwrapped) ``s`` [m].
        car_t: ``(C,)`` car sample times [s] on the same clock.
        car_v: ``(C,)`` speed [m/s].
        ell_s: Smoothing time scale of the correction ``c`` [s].

    Returns:
        ``(t, s, ds_dt)`` on a 200 Hz grid over the overlap of both clocks; ``s`` is forced
        non-decreasing.

    Raises:
        GhostAlignmentError: Too little data or no overlap.
    """
    ok = np.isfinite(car_v)
    ct, cv = car_t[ok], np.maximum(car_v[ok], 0.0)
    if len(ct) < 2 or len(sample_t) < 8:
        raise GhostAlignmentError("too few position or car samples to fuse")
    lo, hi = max(ct[0], sample_t[0]), min(ct[-1], sample_t[-1])
    if hi - lo < 1.0:
        raise GhostAlignmentError("position and car data do not overlap")
    s_v = np.concatenate([[0.0], np.cumsum(0.5 * (cv[1:] + cv[:-1]) * np.diff(ct))])
    resid = sample_s - np.interp(sample_t, ct, s_v)
    h = float(np.mean(np.diff(sample_t)))
    corr = make_smoothing_spline(sample_t, resid, lam=h * ell_s**4)
    grid = np.arange(lo, hi, 1.0 / _DENSE_HZ)
    s_f = np.maximum.accumulate(np.interp(grid, ct, s_v) + corr(grid))
    v_f = np.interp(grid, ct, cv) + corr.derivative()(grid)
    return grid, s_f, np.asarray(v_f, dtype=np.float64)


def _crossing(t: FloatArray, s: FloatArray, target: float) -> float:
    """Time at which the non-decreasing ``s(t)`` reaches ``target`` (linear on a dense grid)."""
    i = int(np.searchsorted(s, target, side="left"))
    if i == 0 or i >= len(s):
        raise GhostAlignmentError(f"s = {target:.1f} m is outside the data")
    s0, s1 = s[i - 1], s[i]
    w = 0.0 if s1 == s0 else (target - s0) / (s1 - s0)
    return float(t[i - 1] + w * (t[i] - t[i - 1]))


def align_lap(
    asset: TrackAsset,
    lap: LapPoints,
    car_t: FloatArray,
    car_v: FloatArray,
    window_m: float = 50.0,
    ell_s: float | None = None,
) -> Alignment:
    """Project, unwrap, make monotone, fuse with speed, find the crossings and resample.

    Args:
        asset: Track.
        lap: Position samples of the lap with context either side (session clock).
        car_t: ``(C,)`` car sample times (session clock) covering the same span.
        car_v: ``(C,)`` telemetry speed [m/s].
        window_m: Projection continuity window [m].
        ell_s: Fusion time scale [s]; default ``FUSION_ELL_S``.

    Raises:
        GhostAlignmentError: The data do not span a full lap, or projection failed.
    """
    ell = FUSION_ELL_S if ell_s is None else ell_s
    length = asset.length
    ((s_raw, n_raw, _),) = project_laps(asset.line, [lap], None, window_m)
    ok = np.isfinite(s_raw)
    if ok.mean() < 0.99:
        raise GhostAlignmentError(f"{lap.lap_id}: only {ok.mean():.1%} of samples projected")
    t, s, n = lap.t[ok], s_raw[ok], n_raw[ok]
    order = np.argsort(t, kind="stable")
    t, s, n = t[order], s[order], n[order]
    if np.any(np.diff(t) <= 0):
        raise GhostAlignmentError(f"{lap.lap_id}: duplicate sample times")

    s_u = np.unwrap(s * (2 * np.pi / length)) * (length / (2 * np.pi))
    i0 = int(np.argmin(np.abs(t - lap.t_start)))
    s_u -= length * np.round(s_u[i0] / length)
    s_mono = isotonic(s_u)
    backward = float(np.max(np.abs(s_u - s_mono), initial=0.0))

    grid, s_f, v_f = fuse_speed(
        t, s_mono, np.asarray(car_t, dtype=np.float64), np.asarray(car_v, dtype=np.float64), ell
    )
    if not (s_f[0] < 0.0 and s_f[-1] > length):
        raise GhostAlignmentError(
            f"{lap.lap_id}: data cover s = {s_f[0]:.1f} .. {s_f[-1]:.1f} m, not both crossings "
            f"(0 and {length:.1f} m)"
        )
    t0 = _crossing(grid, s_f, 0.0)
    t1 = _crossing(grid, s_f, length)
    lap_time = t1 - t0
    nominal = lap.t_end - lap.t_start
    if not (0.5 * nominal < lap_time < 1.5 * nominal):
        raise GhostAlignmentError(
            f"{lap.lap_id}: crossings give {lap_time:.3f} s for a {nominal:.3f} s lap window; "
            "the projection probably jumped"
        )
    n_steps = int(np.floor(lap_time * RATE_HZ + 1e-9))
    rel = np.arange(n_steps + 1) / RATE_HZ
    if lap_time - rel[-1] > 1e-6:
        rel = np.append(rel, lap_time)
    s_grid = np.clip(np.interp(rel + t0, grid, s_f), 0.0, length)
    s_grid[0], s_grid[-1] = 0.0, length
    v_grid = np.interp(rel + t0, grid, v_f)

    inside_sel = (t >= t0) & (t <= t1)
    ghost_at = np.interp(t[inside_sel] - t0, rel, s_grid)
    pos_rms = float(np.sqrt(np.mean((s_mono[inside_sel] - ghost_at) ** 2)))
    s_in = np.mod(s_mono[inside_sel], length)
    wl = asset.at("w_left", s_in)
    wr = asset.at("w_right", s_in)
    n_in = n[inside_sel]
    inside = float(np.mean((n_in <= wl) & (n_in >= -wr))) if inside_sel.any() else 0.0
    return Alignment(
        t=rel,
        s=s_grid,
        ds_dt=v_grid,
        t0_session=t0,
        lap_time_s=lap_time,
        sample_t=t - t0,
        sample_s=s_mono,
        sample_n=n,
        position_rms_m=pos_rms,
        inside_frac=inside,
        backward_m=backward,
    )


@dataclass(frozen=True)
class AlignmentChecks:
    """P3.4 validation results."""

    lap_time_error_s: float
    inside_frac: float
    position_rms_m: float

    @property
    def failures(self) -> list[str]:
        """Human-readable list of failed checks (empty if all pass)."""
        out = []
        if abs(self.lap_time_error_s) > LAP_TIME_TOL_S:
            out.append(f"lap time off by {self.lap_time_error_s:+.3f} s (tol ±{LAP_TIME_TOL_S} s)")
        if self.inside_frac < MIN_INSIDE_FRAC:
            out.append(
                f"{self.inside_frac:.1%} of samples inside bounds (min {MIN_INSIDE_FRAC:.0%})"
            )
        if not self.position_rms_m <= POSITION_RMS_TOL_M:
            out.append(
                f"ghost vs positions RMS {self.position_rms_m:.2f} m (max {POSITION_RMS_TOL_M} m)"
            )
        return out


def check_alignment(alignment: Alignment, official_lap_time_s: float) -> AlignmentChecks:
    """Run the P3.4 checks.

    Args:
        alignment: Result of :func:`align_lap`.
        official_lap_time_s: Official lap time [s].
    """
    return AlignmentChecks(
        lap_time_error_s=alignment.lap_time_s - official_lap_time_s,
        inside_frac=alignment.inside_frac,
        position_rms_m=alignment.position_rms_m,
    )
