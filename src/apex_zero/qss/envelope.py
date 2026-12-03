"""Grip-envelope check: does the reference sim sustain what the QSS assumes? (P5.5, revised)

The QSS assumes the car can use the peak tyre force on each axle in steady state. These checks
ask the time-domain reference sim (``sim/vehicle.py``) the same question directly, with no
driver in the loop:

- **Steady cornering**: on a circle of radius ``R`` the sim's equations of motion are solved for
  equilibrium (``vx' = vy' = r' = 0``, ``n' = dpsi' = 0`` at given ``vx``; unknowns ``vy, r,
  delta, pedal, dpsi``). The largest ``vx`` with an equilibrium on the stable branch (both slip
  angles below the tyres' peak) is the sim's cornering limit; the QSS's is
  ``solver.lateral_limit``. Their ratio, by radius (hence speed), is the result.
- **Hold**: the sim is run for ``seconds`` on the circle at the QSS speed itself, from the
  equilibrium, with feedforward (the equilibrium's steer and pedal) plus small feedback on
  ``n``, ``dpsi`` and speed. It holds if it neither spins nor drifts; the lateral acceleration
  it sustains is compared with the QSS's ``v^2 / R``.
- **Trail-braking (quasi-steady)**: at speed ``v`` on radius ``R``, the largest deceleration the
  sim can produce while staying on the circle with its yaw balanced (``r' = kappa vx'``,
  ``vy' = 0``, ``n' = dpsi' = 0``, slip angles below peak; bisection on the brake pedal, balance
  solved by least squares), compared with the QSS's braking limit at the same point
  (``solver.point_decel``).
- **Turn-in (time domain)**: braking from a straight into a corner along the QSS speed profile
  with feedforward control; reports the sim's time over the braking-and-corner segment against
  the QSS's, and whether it stayed on the line.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from apex_zero.qss.line_opt import QssLine
from apex_zero.qss.solver import lateral_limit, point_decel, solve_qss
from apex_zero.sim.params import CarParams
from apex_zero.sim.reference import ReferenceSim
from apex_zero.sim.tyre import pacejka_lateral, slip_angles
from apex_zero.sim.vehicle import DELTA, DPSI, PEDAL, VX, VY, N, R, TrackProfile, derivatives

__all__ = [
    "Hold",
    "SteadyCorner",
    "TurnIn",
    "hold_on_circle",
    "peak_slip",
    "sim_corner_limit",
    "steady_corner",
    "trail_brake_decel",
    "turn_in",
]

FloatArray = NDArray[np.float64]


def peak_slip(p: CarParams) -> tuple[float, float]:
    """Slip angle [rad] of peak lateral force, front and rear tyre (nominal load)."""
    a = np.linspace(1e-4, 0.5, 5000)
    out = []
    for t in (p.tyre_f, p.tyre_r):
        out.append(float(a[np.argmax([pacejka_lateral(float(x), t.fz0, t) for x in a])]))
    return out[0], out[1]


@dataclass(frozen=True)
class SteadyCorner:
    """An equilibrium of the sim on a circle."""

    v: float
    radius: float
    ay: float
    delta: float
    pedal: float
    dpsi: float
    vy: float
    r: float
    slip_f: float
    slip_r: float
    residual: float


def _circle(radius: float) -> TrackProfile:
    return TrackProfile.uniform(2 * math.pi * radius, kappa=1.0 / radius, half_width=1e6)


def _state(v: float, u: FloatArray) -> FloatArray:
    vy, r, delta, pedal, dpsi = (float(x) for x in u)
    x = np.zeros(8)
    x[DPSI], x[VX], x[VY], x[R], x[DELTA], x[PEDAL] = dpsi, v, vy, r, delta, pedal
    return x


def steady_corner(
    p: CarParams, radius: float, v: float, guess: FloatArray | None = None
) -> SteadyCorner | None:
    """Equilibrium of the sim at ``vx = v`` on a circle (module docstring), or ``None``."""
    track = _circle(radius)

    def res(u: FloatArray) -> FloatArray:
        x = _state(v, u)
        xd, _ = derivatives(x, x[DELTA] / p.delta_max, x[PEDAL], track, p)
        return np.array([xd[VX], xd[VY], xd[R] * 10.0, xd[N], xd[DPSI] * 10.0])

    x0 = guess if guess is not None else np.array([0.0, v / radius, p.wheelbase / radius, 0.1, 0.0])
    lo = [-20.0, -5.0, -p.delta_max, -1.0, -0.5]
    hi = [20.0, 5.0, p.delta_max, 1.0, 0.5]
    sol = least_squares(res, np.clip(x0, lo, hi), bounds=(lo, hi), xtol=1e-12, ftol=1e-12)
    err = float(np.max(np.abs(sol.fun)))
    x = _state(v, sol.x)
    a_f, a_r = slip_angles(v, x[VY], x[R], x[DELTA], p)
    pk_f, pk_r = peak_slip(p)
    if err > 1e-6 or abs(a_f) > pk_f or abs(a_r) > pk_r or abs(x[PEDAL]) >= 1.0 - 1e-6:
        return None
    _, aux = derivatives(x, x[DELTA] / p.delta_max, x[PEDAL], track, p)
    return SteadyCorner(v, radius, aux.ay, x[DELTA], x[PEDAL], x[DPSI], x[VY], x[R], a_f, a_r, err)


def sim_corner_limit(p: CarParams, radius: float, tol: float = 0.01) -> tuple[float, SteadyCorner]:
    """Largest speed [m/s] with a stable equilibrium on the circle (continuation + bisection)."""
    v_qss = lateral_limit(p, 1.0 / radius)
    v_floor = 1.2 * p.v_min  # below v_min the sim's slip angles are floored (sim/tyre.py)
    lo, sol = max(0.7 * v_qss, v_floor), None
    while sol is None and lo >= v_floor:
        sol = steady_corner(p, radius, lo)
        if sol is None:
            lo *= 0.9
    if sol is None:
        raise ValueError(f"no equilibrium on R = {radius} m")
    hi = 1.5 * v_qss
    guess = np.array([sol.vy, sol.r, sol.delta, sol.pedal, sol.dpsi])
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        trial = steady_corner(p, radius, mid, guess)
        if trial is None:
            hi = mid
        else:
            lo, sol = mid, trial
            guess = np.array([trial.vy, trial.r, trial.delta, trial.pedal, trial.dpsi])
    return lo, sol


@dataclass(frozen=True)
class Hold:
    """Result of holding the sim on a circle."""

    v: float
    radius: float
    held: bool
    ay_mean: float
    ay_qss: float
    speed_mean: float
    max_n: float
    max_dpsi_err: float


def hold_on_circle(p: CarParams, radius: float, v: float, seconds: float = 15.0) -> Hold:
    """Run the sim at ``v`` on the circle from equilibrium (module docstring)."""
    eq = steady_corner(p, radius, v)
    ay_qss = v * v / radius
    if eq is None:
        return Hold(
            v, radius, False, float("nan"), ay_qss, float("nan"), float("nan"), float("nan")
        )
    sim = ReferenceSim(_circle(radius), p)
    x = sim.reset(_state(v, np.array([eq.vy, eq.r, eq.delta, eq.pedal, eq.dpsi])))
    ays, vs, max_n, max_e = [], [], 0.0, 0.0
    steps = int(seconds / sim.dt)
    for k in range(steps):
        steer = (eq.delta - 0.01 * x[N] - 0.5 * (x[DPSI] - eq.dpsi)) / p.delta_max
        pedal = eq.pedal + 0.2 * (v - x[VX])
        x, info = sim.step(np.array([steer, pedal]))
        max_n = max(max_n, abs(float(x[N])))
        max_e = max(max_e, abs(float(x[DPSI]) - eq.dpsi))
        if k >= steps - int(5.0 / sim.dt):
            ays.append(float(info["ay"]))
            vs.append(float(x[VX]))
        if max_e > 0.5 or not np.all(np.isfinite(x)):
            break
    held = max_e < 0.05 and max_n < 2.0 and len(ays) > 0 and abs(np.mean(vs) / v - 1) < 0.01
    return Hold(
        v,
        radius,
        bool(held),
        float(np.mean(ays)) if ays else float("nan"),
        ay_qss,
        float(np.mean(vs)) if vs else float("nan"),
        max_n,
        max_e,
    )


def trail_brake_decel(p: CarParams, radius: float, v: float) -> tuple[float, float]:
    """``(sim, qss)`` largest deceleration [m/s^2] at ``v`` on the circle (module docstring).

    For a brake pedal ``b`` the sim's balance equations (``vy' = 0``, ``r' = kappa vx'``,
    ``n' = dpsi' = 0``) are solved for ``vy, r, delta, dpsi``; the strongest braking is the most
    negative ``b`` with a solution on the stable branch (slip angles below peak). NaN if the car
    cannot even hold the circle at ``v``.
    """
    track = _circle(radius)
    kappa = 1.0 / radius
    pk_f, pk_r = peak_slip(p)
    eq = steady_corner(p, radius, v)
    if eq is None:
        return math.nan, point_decel(p, v, kappa)

    def solve(pedal: float, guess: FloatArray) -> tuple[float, FloatArray] | None:
        def res(u: FloatArray) -> FloatArray:
            x = _state(v, np.array([u[0], u[1], u[2], pedal, u[3]]))
            xd, _ = derivatives(x, x[DELTA] / p.delta_max, pedal, track, p)
            return np.array([xd[VY], (xd[R] - kappa * xd[VX]) * 10.0, xd[N], xd[DPSI] * 10.0])

        lo = [-20.0, -5.0, -p.delta_max, -0.5]
        hi = [20.0, 5.0, p.delta_max, 0.5]
        sol = least_squares(res, np.clip(guess, lo, hi), bounds=(lo, hi), xtol=1e-12, ftol=1e-12)
        if float(np.max(np.abs(sol.fun))) > 1e-6:
            return None
        x = _state(v, np.array([sol.x[0], sol.x[1], sol.x[2], pedal, sol.x[3]]))
        a_f, a_r = slip_angles(v, x[VY], x[R], x[DELTA], p)
        if abs(a_f) > pk_f or abs(a_r) > pk_r:
            return None
        xd, _ = derivatives(x, x[DELTA] / p.delta_max, pedal, track, p)
        return -float(xd[VX]), sol.x

    guess = np.array([eq.vy, eq.r, eq.delta, eq.dpsi])
    first = solve(0.0, guess)
    if first is None:
        return math.nan, point_decel(p, v, kappa)
    best, guess = first[0], first[1]
    lo_b, hi_b = -1.0, 0.0  # most negative pedal still feasible lies in (lo_b, hi_b]
    for _ in range(30):
        mid = 0.5 * (lo_b + hi_b)
        out = solve(mid, guess)
        if out is None:
            lo_b = mid
        else:
            hi_b, best, guess = mid, out[0], out[1]
    return best, point_decel(p, v, kappa)


@dataclass(frozen=True)
class TurnIn:
    """Time-domain braking turn-in along the QSS profile."""

    t_sim: float
    t_qss: float
    v_min_sim: float
    v_min_qss: float
    max_n: float
    spun: bool


def _stadium(straight: float, radius: float) -> tuple[TrackProfile, QssLine]:
    half = math.pi * radius
    length = 2 * straight + 2 * half
    k = int(round(length))
    s: FloatArray = np.arange(k, dtype=np.float64) * (length / k)
    u = np.mod(s, straight + half)
    kappa = np.where(u < straight, 0.0, 1.0 / radius)
    z = np.zeros(k)
    track = TrackProfile(length, kappa, z, z, np.full(k, 1e6), np.full(k, 1e6))
    line = QssLine(
        s_path=s,
        length=length,
        s_ref=s,
        n=z,
        xyz=np.zeros((k, 3)),
        kappa=kappa,
        grade=z,
        bank=z,
        kappa_v=z,
        kappa_ref=kappa,
        n_opt=z,
        s_opt=s,
    )
    return track, line


def _understeer_gradient(p: CarParams, v: float) -> float:
    """Linear-bicycle understeer gradient [rad per m/s^2] at speed ``v`` (cornering stiffness
    ``B C mu(Fz) Fz`` per axle at its static + aero load)."""
    from apex_zero.sim.params import G
    from apex_zero.sim.tyre import mu_of_load

    down = 0.5 * p.rho * p.cl_a * v * v
    fzf = p.mass * G * p.lr / p.wheelbase + p.aero_balance * down
    fzr = p.mass * G * p.lf / p.wheelbase + (1 - p.aero_balance) * down
    cf = p.tyre_b_f * p.tyre_c * mu_of_load(fzf / 2, p.tyre_f) * fzf
    cr = p.tyre_b_r * p.tyre_c * mu_of_load(fzr / 2, p.tyre_r) * fzr
    return p.mass / p.wheelbase * (p.lr / cf - p.lf / cr)


def turn_in(p: CarParams, radius: float, straight: float = 800.0, fraction: float = 1.0) -> TurnIn:
    """Brake from a straight into a semicircle following ``fraction`` of the QSS profile.

    Feedforward: brake (or throttle) pedal for the QSS's acceleration ``v dv/ds``; steer
    ``L kappa``; feedback on speed, ``n`` and ``dpsi``. Timed from the start of braking to the
    corner's exit, against the QSS over the same segment.
    """
    track, line = _stadium(straight, radius)
    q = solve_qss(line, p)
    s, v_t = line.s_path, fraction * q.v
    a_t = v_t * np.gradient(v_t, s)
    i_brake = int(np.argmax((a_t < -1.0) & (s > 0.3 * straight)))
    i_exit = int(round((straight + math.pi * radius) / (line.length / len(s))))
    t_qss = float(
        np.sum(
            np.diff(s[i_brake : i_exit + 1])
            / (0.5 * (v_t[i_brake:i_exit] + v_t[i_brake + 1 : i_exit + 1]))
        )
    )
    sim = ReferenceSim(track, p)
    k_us = _understeer_gradient(p, float(np.interp(s[i_brake], s, v_t)))
    x = sim.reset(np.array([s[i_brake] - 50.0, 0.0, 0.0, v_t[i_brake], 0.0, 0.0, 0.0, 0.0]))
    t, v_min, max_n, spun, started = 0.0, math.inf, 0.0, False, False
    for _ in range(20000):
        si = float(x[0])
        vt = float(np.interp(si, s, v_t))
        at = float(np.interp(si, s, a_t))
        kap = float(np.interp(si + 0.3 * x[VX], s, line.kappa))
        drag = 0.5 * p.rho * p.cd_a * x[VX] ** 2
        force = p.mass * at + drag
        ff = force * max(x[VX], p.v_min) / p.p_max if force > 0 else force / p.f_brake_max
        pedal = ff + 0.3 * (vt - x[VX])
        # feedforward: kinematic angle plus the slip-angle difference of the linear bicycle
        # model at this lateral acceleration; feedback on n, heading and yaw rate
        ay = x[VX] ** 2 * kap
        steer = (
            p.wheelbase * kap
            + k_us * ay
            - 0.02 * x[N]
            - 0.3 * x[DPSI]
            - 0.05 * (x[R] - x[VX] * kap)
        ) / p.delta_max
        x, _ = sim.step(np.array([steer, pedal]))
        if float(x[0]) >= s[i_brake]:
            started = True
        if started:
            t += sim.dt
            v_min = min(v_min, float(x[VX]))
            max_n = max(max_n, abs(float(x[N])))
        if abs(float(x[DPSI])) > 0.5:
            spun = True
            break
        if started and float(x[0]) >= s[i_exit]:
            break
    return TurnIn(t, t_qss, v_min, float(v_t[i_brake:i_exit].min()), max_n, spun)
