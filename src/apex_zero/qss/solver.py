"""Quasi-steady-state (QSS) lap-time solver (P5.1).

Given a line (``line_opt.QssLine``; the min-curvature line for calibration, never a ghost's
line) and a car, the speed profile ``v(s)`` is the largest speed that is

(a) **laterally feasible** at every point: the axle lateral forces needed for the path
    curvature, ``Fy_f = m a_y lr / L`` and ``Fy_r = m a_y lf / L`` with
    ``a_y = v^2 kappa - g_n`` (``g_n = -g cos(theta) sin(phi)``, bank), stay within
    ``mu(Fz) Fz`` on each axle while the car holds its speed: the drive that takes (aero drag,
    the tyres' induced drag ``Fy sin(alpha)``, grade) costs rear grip via the friction ellipse
    and moves load from the front axle to the rear (``_lateral_ok``);
(b) **reachable accelerating** from the previous point (forward pass): rear-wheel drive force
    ``min(P / max(v, v_min), rear grip left by the friction ellipse)`` (the rear-axle traction
    limit on exits), one pass of longitudinal load transfer ``h_cg Fx / L``, minus drag and the
    tyres' induced drag, plus grade ``-g sin(theta)``;
(c) **stoppable** for the next point (backward pass): full pedal, brake force split by
    ``brake_bias``, each axle capped by its grip left by the friction ellipse, load transfer
    to the front, plus drag (DRS closed), induced drag and grade (``point_decel``).

Every force comes from the reference sim's own functions with the same parameters:
``sim.tyre.mu_of_load`` (load sensitivity, per-tyre load ``Fz_axle / 2``),
``sim.aero.aero_coefficients`` / ``aero_forces`` (2026 active aero from the reference
line's curvature, as in the sim; DRS open in a zone while accelerating, closed under
braking), ``sim.powertrain.drive_brake_demand`` and the sim's normal-load model (grade,
bank, vertical curvature ``m v^2 kappa_v``, aero split by ``aero_balance``).

**ERS deployment** (2026-12-03; the reference sim has no energy store): the combustion share
``p_max - p_ers`` is always available; the MGU-K adds ``p_ers`` for the first fraction ``phi``
of every full-throttle, power-limited stretch (exits first, the way cars run out of energy
before the end of a straight: "clipping"), with ``phi`` set so the electric energy per lap
equals ``e_ers_lap`` (re-solved until within ``ERS_ENERGY_TOL``, at most ``ERS_ITERATIONS``
times; the stretches are those of the full-power profile). Where drive is
traction-limited (slow exits) the rear-axle traction limit of (b) applies and no electric
energy is counted.

Assumptions (the QSS is a bound, not a simulation): the peak tyre force is available at the
right slip; no yaw or lateral transients; the car follows the line exactly. Lap time
``T = sum ds / v_mean`` (trapezoid in ``1/v``). Both passes start at the slowest apex, a
fixed point of the profile, and run over two laps, so ``v`` is periodic even with no limiting
corner. Each step is second order in ``v^2`` (Heun), since aero makes the acceleration grow with
``v^2`` (first-order steps were 1.4 % off the analytic braking curve at ``ds = 1 m``).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from apex_zero.qss.line_opt import QssLine
from apex_zero.sim.aero import aero_coefficients, aero_forces
from apex_zero.sim.params import CarParams, G, TyreAxle
from apex_zero.sim.powertrain import drive_brake_demand
from apex_zero.sim.tyre import mu_of_load, mu_of_load_array
from apex_zero.track.drs import drs_mask

__all__ = ["QssResult", "drs_on_line", "lateral_limit", "point_decel", "solve_qss"]

FloatArray = NDArray[np.float64]
_BISECT = 50
#: Most re-solves of the ERS allocation (the stretches change as power drops); stops once the
#: deployed energy is within ERS_ENERGY_TOL of the budget.
ERS_ITERATIONS: int = 6
ERS_ENERGY_TOL: float = 0.02


@dataclass(frozen=True)
class QssResult:
    """Speed profile on a line.

    Attributes:
        line: The line.
        v: ``(K,)`` speed at ``line.s_path`` [m/s].
        v_lat: ``(K,)`` lateral limit [m/s].
        lap_time_s: Lap time [s].
        t: ``(K,)`` time at each point from ``s_path = 0`` [s].
        ers_fraction: Fraction of each full-throttle stretch with electric deployment (1: the
            lap's energy budget is not binding).
        ers_energy_j: Electric energy deployed over the lap [J].
    """

    line: QssLine
    v: FloatArray
    v_lat: FloatArray
    lap_time_s: float
    t: FloatArray
    ers_fraction: float = 1.0
    ers_energy_j: float = 0.0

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


def point_decel(
    p: CarParams,
    v: float,
    kappa: float,
    cl_a: float | None = None,
    cd_a: float | None = None,
    cc: float = 1.0,
    kappa_v: float = 0.0,
    g_n: float = 0.0,
    g_t: float = 0.0,
) -> float:
    """The QSS's largest deceleration [m/s^2] (> 0) at speed ``v`` on curvature ``kappa``: full
    pedal split by ``brake_bias``, each axle capped by the grip the friction ellipse leaves after
    the lateral force the curvature needs, the shared pedal capped by an axle that must keep
    its lateral force (``_brake_split``), one pass of load transfer to the front, plus drag (DRS
    closed) and grade. Defaults: flat, cornering-mode aero.

    Induced drag is *not* added here. Against the sim's quasi-steady trail-braking limit
    (``qss/envelope.py``, R = 40-150 m at 60-90 % of the lateral limit) the ratio sim/QSS is
    0.985-1.108 without it (QSS conservative near the lateral limit) and 0.92-0.97 with it
    (QSS optimistic everywhere); the conservative, closer variant is used (2026-12-03).
    """
    cl = p.cl_a if cl_a is None else cl_a
    cd = p.cd_a if cd_a is None else cd_a
    down, drag = aero_forces(v, cl, cd, p.rho)
    fzf, fzr = _normal_loads(p, v, cc, kappa_v, down)
    ay = v * v * kappa - g_n
    fy_f = abs(ay) * p.mass * p.lr / p.wheelbase
    fy_r = abs(ay) * p.mass * p.lf / p.wheelbase
    total = -sum(drive_brake_demand(-1.0, v, p))  # full pedal [N]
    bf, br = _brake_split(p, total, fy_f, fy_r, float(fzf), float(fzr))
    dfz = p.h_cg * (bf + br) / p.wheelbase
    fzf2, fzr2 = float(fzf) + dfz, float(fzr) - dfz
    bf, br = _brake_split(p, total, fy_f, fy_r, fzf2, fzr2)
    return (bf + br + drag) / p.mass - g_t


#: An axle whose lateral force exceeds this share of its grip must not lock, so it caps the
#: shared brake pedal (``_brake_split``).
LATERAL_LOCK_SHARE: float = 0.02


def _brake_split(
    p: CarParams, total: float, fy_f: float, fy_r: float, fzf: float, fzr: float
) -> tuple[float, float]:
    """Front and rear brake force [N] for at most ``total`` with the fixed ``brake_bias``.

    One pedal drives both axles in the ratio ``bias : 1 - bias`` (as in the sim). An axle that
    also carries lateral force (more than ``LATERAL_LOCK_SHARE`` of its grip) must keep its
    braking within what the friction ellipse leaves, so it caps the pedal for both: in a corner
    the front, already near its lateral limit, limits the braking and the rear cannot take
    more than its share. On a straight an axle may saturate (the sim allows it), and the other
    still brakes with its share.
    """
    left_f = _left(fy_f, fzf, p.tyre_f)
    left_r = _left(fy_r, fzr, p.tyre_r)
    cap_f = mu_of_load(0.5 * fzf, p.tyre_f) * fzf if fzf > 0 else 0.0
    cap_r = mu_of_load(0.5 * fzr, p.tyre_r) * fzr if fzr > 0 else 0.0
    f = total
    if cap_f > 0 and fy_f > LATERAL_LOCK_SHARE * cap_f:
        f = min(f, left_f / p.brake_bias)
    if cap_r > 0 and fy_r > LATERAL_LOCK_SHARE * cap_r:
        f = min(f, left_r / (1.0 - p.brake_bias))
    return min(p.brake_bias * f, left_f), min((1.0 - p.brake_bias) * f, left_r)


def _induced(fy: float, fz: float, fx: float, t: TyreAxle) -> float:
    """Induced drag [N] of an axle: ``Fy sin(alpha)``, ``alpha`` the slip angle at which the
    axle's tyre curve gives ``Fy`` from the lateral grip the friction ellipse leaves after
    ``fx``."""
    if fz <= 0.0 or fy <= 0.0:
        return 0.0
    cap = mu_of_load(0.5 * fz, t) * fz
    lat = math.sqrt(max(cap * cap - fx * fx, 1e-12))
    frac, alpha = _inverse_curve(t)
    return fy * math.sin(float(np.interp(min(fy / lat, 1.0), frac, alpha)))


def lateral_limit(p: CarParams, kappa: float, v_max: float = 120.0) -> float:
    """The QSS's lateral-limit speed [m/s] on a flat curve of curvature ``kappa`` (bisection)."""
    k = np.array([kappa])
    one, zero = np.ones(1), np.zeros(1)
    cl, cd = np.array([p.cl_a]), np.array([p.cd_a])
    if _lateral_ok(p, np.array([v_max]), k, zero, one, zero, cl, cd, zero)[0]:
        return v_max
    lo, hi = 1.0, v_max
    for _ in range(_BISECT):
        mid = 0.5 * (lo + hi)
        if _lateral_ok(p, np.array([mid]), k, zero, one, zero, cl, cd, zero)[0]:
            lo = mid
        else:
            hi = mid
    return lo


def _left(force: float, fz: float, t: TyreAxle) -> float:
    """Longitudinal grip [N] of an axle left after lateral force ``force`` (friction ellipse)."""
    if fz <= 0.0:
        return 0.0
    cap = mu_of_load(0.5 * fz, t) * fz
    return cap * math.sqrt(max(0.0, 1.0 - (force / cap) ** 2))


def _profile(
    line: QssLine,
    p: CarParams,
    drs_flag: NDArray[np.bool_],
    power: FloatArray,
    v_floor: float,
) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
    """``(v, v_lat, power_limited)`` with per-point available drive power ``power`` [W]."""
    k = len(line.s_path)
    ds = line.length / k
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
    ok_top = _lateral_ok(p, np.full(k, v_top), line.kappa, g_n, cc, line.kappa_v, cl_a, cd_a, g_t)
    for _ in range(_BISECT):
        mid = 0.5 * (lo + hi)
        ok = _lateral_ok(p, mid, line.kappa, g_n, cc, line.kappa_v, cl_a, cd_a, g_t)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    v_lat = np.where(ok_top, v_top, lo)

    def accel(i: int, vi: float) -> float:
        """Largest acceleration at point ``i`` and speed ``vi`` (forward pass)."""
        down, _ = aero_forces(vi, float(cl_a[i]), float(cd_a[i]), p.rho)
        _, drag = aero_forces(vi, float(cl_a[i]), float(cd_open[i]), p.rho)
        fzf, fzr = _normal_loads(p, vi, float(cc[i]), float(line.kappa_v[i]), down)
        ay = vi * vi * float(line.kappa[i]) - float(g_n[i])
        fy_f = abs(ay) * p.mass * p.lr / p.wheelbase
        fy_r = abs(ay) * p.mass * p.lf / p.wheelbase
        demand = drive_brake_demand(1.0, vi, p, float(power[i]))[1]
        fx = min(demand, _left(fy_r, float(fzr), p.tyre_r))  # rear-axle traction limit
        dfz = p.h_cg * fx / p.wheelbase
        fx = min(demand, _left(fy_r, float(fzr) + dfz, p.tyre_r))
        induced = _induced(fy_f, float(fzf) - dfz, 0.0, p.tyre_f) + _induced(
            fy_r, float(fzr) + dfz, fx, p.tyre_r
        )
        return (fx - drag - induced) / p.mass + float(g_t[i])

    def power_limited_at(i: int, vi: float) -> bool:
        """Whether drive at ``i`` is limited by power (not by rear traction)."""
        down, _ = aero_forces(vi, float(cl_a[i]), float(cd_a[i]), p.rho)
        _, fzr = _normal_loads(p, vi, float(cc[i]), float(line.kappa_v[i]), down)
        ay = vi * vi * float(line.kappa[i]) - float(g_n[i])
        fy_r = abs(ay) * p.mass * p.lf / p.wheelbase
        demand = drive_brake_demand(1.0, vi, p, float(power[i]))[1]
        return demand < _left(fy_r, float(fzr) + p.h_cg * demand / p.wheelbase, p.tyre_r)

    def decel(n: int, vn: float) -> float:
        """Largest deceleration (> 0) at point ``n`` and speed ``vn`` (backward pass)."""
        return point_decel(
            p,
            vn,
            float(line.kappa[n]),
            float(cl_a[n]),
            float(cd_a[n]),
            float(cc[n]),
            float(line.kappa_v[n]),
            float(g_n[n]),
            float(g_t[n]),
        )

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

    accelerating = np.roll(v, -1) > v + 1e-9
    limited = np.array(
        [bool(accelerating[i]) and power_limited_at(i, float(v[i])) for i in range(k)]
    )
    return v, v_lat, limited


def _stretch_mask(on: NDArray[np.bool_], dt: FloatArray, frac: float) -> NDArray[np.bool_]:
    """The first ``frac`` (by time) of every run of ``on`` (periodic)."""
    k = len(on)
    out = np.zeros(k, dtype=bool)
    if on.all():
        idx = [np.arange(k)]
    else:
        start = int(np.argmin(on))
        order = (start + np.arange(k)) % k
        runs, cur = [], []
        for i in order:
            if on[i]:
                cur.append(i)
            elif cur:
                runs.append(np.array(cur))
                cur = []
        if cur:
            runs.append(np.array(cur))
        idx = runs
    for run in idx:
        t = np.cumsum(dt[run])
        out[run[t - dt[run] < frac * t[-1]]] = True
    return out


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
    full = np.full(k, p.p_max)
    v, v_lat, limited = _profile(line, p, drs_flag, full, v_floor)
    frac, used = 1.0, 0.0
    if p.p_ers > 0.0:
        dt = ds / (0.5 * (v + np.roll(v, -1)))
        need = p.p_ers * float(dt[limited].sum())
        used = need
        if need > p.e_ers_lap:
            frac = p.e_ers_lap / need if need > 0 else 1.0
            base_limited, base_dt = limited, dt
            for _ in range(ERS_ITERATIONS):
                mask = _stretch_mask(base_limited, base_dt, frac)
                power = np.where(mask, p.p_max, p.p_max - p.p_ers)
                v, v_lat, limited = _profile(line, p, drs_flag, power, v_floor)
                dt = ds / (0.5 * (v + np.roll(v, -1)))
                used = p.p_ers * float(dt[mask & limited].sum())
                if used <= 0 or abs(used / p.e_ers_lap - 1.0) <= ERS_ENERGY_TOL:
                    break
                frac = min(1.0, frac * p.e_ers_lap / used)
    dt = ds / (0.5 * (v + np.roll(v, -1)))
    t = np.concatenate([[0.0], np.cumsum(dt)[:-1]])
    return QssResult(
        line=line,
        v=v,
        v_lat=v_lat,
        lap_time_s=float(dt.sum()),
        t=t,
        ers_fraction=frac,
        ers_energy_j=used,
    )


@functools.lru_cache(maxsize=64)
def _inverse_curve(t: TyreAxle) -> tuple[FloatArray, FloatArray]:
    """``(force fraction, slip angle)`` on the rising branch of an axle's normalised Pacejka
    curve ``F / D`` (independent of load: ``D = mu Fz``), for inverting it with ``np.interp``."""
    a = np.linspace(0.0, 0.5, 5001)
    ba = t.tyre_b * a
    f = np.sin(t.tyre_c * np.arctan(ba - t.tyre_e * (ba - np.arctan(ba))))
    ip = int(np.argmax(f))
    return f[: ip + 1], a[: ip + 1]


def _lateral_ok(
    p: CarParams,
    v: FloatArray,
    kappa: FloatArray,
    g_n: FloatArray,
    cc: FloatArray,
    kappa_v: FloatArray,
    cl_a: FloatArray,
    cd_a: FloatArray,
    g_t: FloatArray,
) -> NDArray[np.bool_]:
    """Lateral feasibility at constant speed (steady cornering).

    Each axle's lateral force must stay within its grip, where holding the speed needs drive
    ``Fx = drag + Fy_f sin(a_f) + Fy_r sin(a_r) - m g_t``: aerodynamic drag plus the tyres'
    induced drag (each lateral force has a component ``Fy sin(a)`` against the direction of
    travel; slip angles from the axles' own Pacejka curves at the force they carry) plus
    grade. That drive (a) costs rear grip through the friction ellipse and (b) moves load
    ``h_cg Fx / L`` from the front axle to the rear, which on a front-limited car directly cuts
    cornering grip. Solved by three fixed-point passes. Without (a) and (b) the QSS was
    1.5-4 % faster than the sim's own equilibrium on circles (``qss/envelope.py``); with them
    it agrees within 0.3 % (2026-12-03).
    """
    down = 0.5 * p.rho * cl_a * v * v
    fzf0, fzr0 = _normal_loads(p, v, cc, kappa_v, down)
    fzf0 = np.maximum(np.asarray(fzf0, dtype=np.float64), 1e-9)
    fzr0 = np.maximum(np.asarray(fzr0, dtype=np.float64), 1e-9)
    ay = np.abs(v * v * kappa - g_n)
    need_f = ay * p.mass * p.lr / p.wheelbase
    need_r = ay * p.mass * p.lf / p.wheelbase
    drag = 0.5 * p.rho * cd_a * v * v - p.mass * g_t
    curve_f, curve_r = _inverse_curve(p.tyre_f), _inverse_curve(p.tyre_r)
    drive = np.maximum(drag, 0.0)
    cap_f = cap_r = lat_r = np.zeros_like(v)
    for _ in range(3):
        dfz = p.h_cg * drive / p.wheelbase
        fzf, fzr = np.maximum(fzf0 - dfz, 1e-9), fzr0 + dfz
        cap_f = mu_of_load_array(fzf / 2, p.tyre_f) * fzf
        cap_r = mu_of_load_array(fzr / 2, p.tyre_r) * fzr
        lat_r = np.sqrt(np.maximum(cap_r**2 - drive**2, 1e-12))
        a_f = np.interp(np.clip(need_f / cap_f, 0, 1), *curve_f)
        a_r = np.interp(np.clip(need_r / lat_r, 0, 1), *curve_r)
        drive = np.maximum(drag + need_f * np.sin(a_f) + need_r * np.sin(a_r), 0.0)
    ok: NDArray[np.bool_] = (need_f <= cap_f) & (
        need_r <= np.sqrt(np.maximum(cap_r**2 - drive**2, 0.0))
    )
    return ok
