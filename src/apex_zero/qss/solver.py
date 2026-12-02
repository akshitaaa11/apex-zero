"""Quasi-steady-state (QSS) lap-time solver (P5.1).

Given a line (``line_opt.QssLine``; the min-curvature line for calibration, never a ghost's
line) and a car, the speed profile ``v(s)`` is the largest speed that is

(a) **laterally feasible** at every point: the axle lateral forces needed for the path
    curvature, ``Fy_f = m a_y lr / L`` and ``Fy_r = m a_y lf / L`` with
    ``a_y = v^2 kappa - g_n`` (``g_n = -g cos(theta) sin(phi)``, bank), stay within
    ``mu(Fz) Fz`` on each axle;
(b) **reachable accelerating** from the previous point (forward pass): rear-wheel drive force
    ``min(P / max(v, v_min), rear grip left by the friction ellipse)``, one pass of
    longitudinal load transfer ``h_cg Fx / L``, minus drag, plus grade ``-g sin(theta)``;
(c) **stoppable** for the next point (backward pass): full pedal, brake force split by
    ``brake_bias``, each axle capped by its grip left by the friction ellipse, load transfer
    to the front, plus drag (DRS closed) and grade.

Every force comes from the reference sim's own functions with the same parameters:
``sim.tyre.mu_of_load`` (load sensitivity, per-tyre load ``Fz_axle / 2``),
``sim.aero.aero_coefficients`` / ``aero_forces`` (2026 active aero from the reference
line's curvature, as in the sim; DRS open in a zone while accelerating, closed under
braking), ``sim.powertrain.drive_brake_demand`` and the sim's normal-load model (grade,
bank, vertical curvature ``m v^2 kappa_v``, aero split by ``aero_balance``).

Assumptions (the QSS is a bound, not a simulation): the peak tyre force is available at the
right slip; no yaw or lateral transients; the car follows the line exactly. Lap time
``T = sum ds / v_mean`` (trapezoid in ``1/v``). Both passes start at the slowest apex, a
fixed point of the profile, and run over two laps, so ``v`` is periodic even with no limiting
corner. Each step is second order in ``v^2`` (Heun), since aero makes the acceleration grow with
``v^2`` (first-order steps were 1.4 % off the analytic braking curve at ``ds = 1 m``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from apex_zero.qss.line_opt import QssLine
from apex_zero.sim.aero import aero_coefficients, aero_forces
from apex_zero.sim.params import CarParams, G
from apex_zero.sim.powertrain import drive_brake_demand
from apex_zero.sim.tyre import mu_of_load, mu_of_load_array
from apex_zero.track.drs import drs_mask

__all__ = ["QssResult", "drs_on_line", "solve_qss"]

FloatArray = NDArray[np.float64]
_BISECT = 50


@dataclass(frozen=True)
class QssResult:
    """Speed profile on a line.

    Attributes:
        line: The line.
        v: ``(K,)`` speed at ``line.s_path`` [m/s].
        v_lat: ``(K,)`` lateral limit [m/s].
        lap_time_s: Lap time [s].
        t: ``(K,)`` time at each point from ``s_path = 0`` [s].
    """

    line: QssLine
    v: FloatArray
    v_lat: FloatArray
    lap_time_s: float
    t: FloatArray

    def speed_at_ref(self, s_ref: FloatArray, ref_length: float) -> FloatArray:
        """Speed [m/s] at reference-line positions ``s_ref`` (to compare with ghosts)."""
        order = np.argsort(self.line.s_ref, kind="stable")
        sr, vv = self.line.s_ref[order], self.v[order]
        out: FloatArray = np.interp(np.mod(s_ref, ref_length), sr, vv, period=ref_length)
        return out


def drs_on_line(
    line: QssLine, zones: list[tuple[float, float]], ref_length: float
) -> NDArray[np.bool_]:
    """DRS-zone flag at each point of the line (zones are on the reference line's ``s``)."""
    return drs_mask(line.s_ref, zones, ref_length)


def _normal_loads(
    p: CarParams,
    v: FloatArray | float,
    ctheta_cphi: FloatArray | float,
    kappa_v: FloatArray | float,
    down: FloatArray | float,
) -> tuple[FloatArray | float, FloatArray | float]:
    fz_body = p.mass * (G * ctheta_cphi + v * v * kappa_v)
    return (
        fz_body * p.lr / p.wheelbase + p.aero_balance * down,
        fz_body * p.lf / p.wheelbase + (1.0 - p.aero_balance) * down,
    )


def _left(force: float, fz: float, p: CarParams) -> float:
    """Longitudinal grip [N] of an axle left after lateral force ``force`` (friction ellipse)."""
    if fz <= 0.0:
        return 0.0
    cap = mu_of_load(0.5 * fz, p) * fz
    return cap * math.sqrt(max(0.0, 1.0 - (force / cap) ** 2))


def solve_qss(
    line: QssLine, p: CarParams, drs: NDArray[np.bool_] | None = None, v_floor: float = 1.0
) -> QssResult:
    """Speed profile and lap time of ``p`` on ``line`` (module docstring).

    Args:
        line: The line.
        p: Car.
        drs: ``(K,)`` DRS-zone flag per point (``drs_on_line``); ignored for cars without DRS.
        v_floor: Lowest speed considered [m/s].
    """
    k = len(line.s_path)
    ds = line.length / k
    drs_flag = np.zeros(k, dtype=bool) if drs is None or not p.drs else np.asarray(drs, bool)
    theta = np.arctan(line.grade)
    cc = np.cos(theta) * np.cos(line.bank)
    g_t = -G * np.sin(theta)
    g_n = -G * np.cos(theta) * np.sin(line.bank)
    coeffs = [aero_coefficients(float(kr), p) for kr in line.kappa_ref]
    cl_a = np.array([c[0] for c in coeffs])
    cd_a = np.array([c[1] for c in coeffs])
    cd_open = np.array(
        [
            aero_coefficients(float(kr), p, bool(d))[1]
            for kr, d in zip(line.kappa_ref, drs_flag, strict=True)
        ]
    )
    v_top = (2.0 * p.p_max / (p.rho * float(min(cd_open.min(), cd_a.min())))) ** (1 / 3) * 1.01

    # (a) lateral limit: bisection on all points at once
    lo, hi = np.full(k, v_floor), np.full(k, v_top)
    ok_top = _lateral_ok(p, np.full(k, v_top), line.kappa, g_n, cc, line.kappa_v, cl_a)
    for _ in range(_BISECT):
        mid = 0.5 * (lo + hi)
        ok = _lateral_ok(p, mid, line.kappa, g_n, cc, line.kappa_v, cl_a)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    v_lat = np.where(ok_top, v_top, lo)

    def accel(i: int, vi: float) -> float:
        """Largest acceleration at point ``i`` and speed ``vi`` (forward pass)."""
        down, _ = aero_forces(vi, float(cl_a[i]), float(cd_a[i]), p.rho)
        _, drag = aero_forces(vi, float(cl_a[i]), float(cd_open[i]), p.rho)
        _, fzr = _normal_loads(p, vi, float(cc[i]), float(line.kappa_v[i]), down)
        ay = vi * vi * float(line.kappa[i]) - float(g_n[i])
        fy_r = abs(ay) * p.mass * p.lf / p.wheelbase
        demand = drive_brake_demand(1.0, vi, p)[1]
        fx = min(demand, _left(fy_r, float(fzr), p))
        fx = min(demand, _left(fy_r, float(fzr) + p.h_cg * fx / p.wheelbase, p))
        return (fx - drag) / p.mass + float(g_t[i])

    def decel(n: int, vn: float) -> float:
        """Largest deceleration (> 0) at point ``n`` and speed ``vn`` (backward pass)."""
        down, drag = aero_forces(vn, float(cl_a[n]), float(cd_a[n]), p.rho)
        fzf, fzr = _normal_loads(p, vn, float(cc[n]), float(line.kappa_v[n]), down)
        ay = vn * vn * float(line.kappa[n]) - float(g_n[n])
        fy_f = abs(ay) * p.mass * p.lr / p.wheelbase
        fy_r = abs(ay) * p.mass * p.lf / p.wheelbase
        dem_f, dem_r = (-f for f in drive_brake_demand(-1.0, vn, p))
        bf = min(dem_f, _left(fy_f, float(fzf), p))
        br = min(dem_r, _left(fy_r, float(fzr), p))
        dfz = p.h_cg * (bf + br) / p.wheelbase
        bf = min(dem_f, _left(fy_f, float(fzf) + dfz, p))
        br = min(dem_r, _left(fy_r, float(fzr) - dfz, p))
        return (bf + br + drag) / p.mass - float(g_t[n])

    v = v_lat.copy()
    start = int(np.argmin(v_lat))
    floor2 = v_floor * v_floor
    # (b) forward pass, (c) backward pass; each over two laps so that a lap with no limiting
    # corner still settles to the periodic solution. Steps are second order in v^2 (Heun:
    # the acceleration averaged over both ends of each step), since aero makes it grow ~v^2.
    for j in range(2 * k):
        i = (start + j) % k
        n = (i + 1) % k
        vi = max(float(v[i]), v_floor)
        a0 = accel(i, vi)
        v_pred = math.sqrt(max(vi * vi + 2.0 * ds * a0, floor2))
        a1 = accel(n, v_pred)
        v[n] = min(v[n], math.sqrt(max(vi * vi + ds * (a0 + a1), floor2)))
    for j in range(2 * k):
        n = (start - j) % k
        i = (n - 1) % k
        vn = max(float(v[n]), v_floor)
        d0 = decel(n, vn)
        v_pred = math.sqrt(max(vn * vn + 2.0 * ds * d0, floor2))
        d1 = decel(i, v_pred)
        v[i] = min(v[i], math.sqrt(max(vn * vn + ds * (d0 + d1), floor2)))

    dt = ds / (0.5 * (v + np.roll(v, -1)))
    t = np.concatenate([[0.0], np.cumsum(dt)[:-1]])
    return QssResult(line=line, v=v, v_lat=v_lat, lap_time_s=float(dt.sum()), t=t)


def _lateral_ok(
    p: CarParams,
    v: FloatArray,
    kappa: FloatArray,
    g_n: FloatArray,
    cc: FloatArray,
    kappa_v: FloatArray,
    cl_a: FloatArray,
) -> NDArray[np.bool_]:
    down = 0.5 * p.rho * cl_a * v * v
    fzf, fzr = _normal_loads(p, v, cc, kappa_v, down)
    fzf_a, fzr_a = np.maximum(np.asarray(fzf), 1e-9), np.maximum(np.asarray(fzr), 1e-9)
    ay = np.abs(v * v * kappa - g_n)
    need_f = ay * p.mass * p.lr / p.wheelbase
    need_r = ay * p.mass * p.lf / p.wheelbase
    ok: NDArray[np.bool_] = (need_f <= mu_of_load_array(fzf_a / 2, p) * fzf_a) & (
        need_r <= mu_of_load_array(fzr_a / 2, p) * fzr_a
    )
    return ok
