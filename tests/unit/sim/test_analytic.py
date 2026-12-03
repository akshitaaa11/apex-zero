"""Analytic checks of the reference sim (P4.9, AGENTS.md §6.2).

Tolerances are set from the physics, not tuned to the result: 1 % for steady-state cornering,
braking distance and the grade effect integrated over time (AGENTS.md); 0.2 % for top speed (an
asymptote the sim approaches from below); grade/bank/vertical-curvature/load-transfer terms at
the derivative level to round-off (1e-9). Euler vs RK4 (dt = 0.005 s): see that test.
"""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np
import pytest

from apex_zero.sim.params import CarParams, G
from apex_zero.sim.reference import ReferenceSim
from apex_zero.sim.tyre import mu_of_load
from apex_zero.sim.vehicle import TrackProfile, derivatives


def _state(vx: float, **kw: float) -> np.ndarray:
    x = np.zeros(8)
    x[3] = vx
    for k, v in kw.items():
        x[{"s": 0, "n": 1, "dpsi": 2, "vy": 4, "r": 5, "delta": 6, "pedal": 7}[k]] = v
    return x


def test_steady_state_cornering(car: CarParams, env_check: ModuleType) -> None:
    """Constant speed on a circle: ay = v^2 / R_path within 1 %, steer = linear bicycle model."""
    radius, v = 100.0, 20.0
    track = TrackProfile.uniform(2 * math.pi * radius, kappa=1 / radius, half_width=20.0)
    s_grid = np.arange(0.0, track.length, 1.0)
    driver = env_check.ScriptedDriver(track, car, s_grid, np.full(len(s_grid), v), 0.01)
    sim = ReferenceSim(track, car)
    x = sim.reset(_state(v))
    ays, vxs, ns, deltas = [], [], [], []
    for k in range(3000):
        x, info = sim.step(driver.action(x))
        if k >= 2500:
            ays.append(info["ay"])
            vxs.append(x[3])
            ns.append(x[1])
            deltas.append(x[6])
    ay, vx, n = float(np.mean(ays)), float(np.mean(vxs)), float(np.mean(ns))
    r_path = radius - n
    print(f"steady state: ay {ay:.4f} vs v^2/R {vx**2 / r_path:.4f} m/s^2 (R = {r_path:.2f} m)")
    assert ay == pytest.approx(vx**2 / r_path, rel=0.01)
    # linear bicycle model: delta = L/R + m/L (lr/Cf - lf/Cr) ay (cornering stiffness B C D)
    fzf = (
        car.mass * G * car.lr / car.wheelbase + car.aero_balance * 0.5 * car.rho * car.cl_a * vx**2
    )
    fzr = (
        car.mass * G * car.lf / car.wheelbase
        + (1 - car.aero_balance) * 0.5 * car.rho * car.cl_a * vx**2
    )
    cf = car.tyre_b_f * car.tyre_c * mu_of_load(fzf / 2, car.tyre_f) * fzf
    cr = car.tyre_b_r * car.tyre_c * mu_of_load(fzr / 2, car.tyre_r) * fzr
    delta_lin = car.wheelbase / r_path + car.mass / car.wheelbase * (car.lr / cf - car.lf / cr) * ay
    print(f"steer {np.mean(deltas):.5f} rad vs linear model {delta_lin:.5f} rad")
    assert float(np.mean(deltas)) == pytest.approx(delta_lin, rel=0.03)


def test_top_speed(car: CarParams) -> None:
    """Full throttle on a flat straight: drag = drive at v_max = (2 P / (rho CdA))^(1/3)."""
    sim = ReferenceSim(TrackProfile.uniform(100_000.0), car)
    x = sim.reset(_state(60.0, pedal=1.0))
    for _ in range(12000):
        x, _ = sim.step(np.array([0.0, 1.0]))
    v_max = (2 * car.p_max / (car.rho * car.cd_a)) ** (1 / 3)
    print(f"top speed {x[3]:.4f} m/s vs analytic {v_max:.4f} m/s")
    assert x[3] == pytest.approx(v_max, rel=0.002) and x[3] <= v_max


def test_braking_distance(car: CarParams) -> None:
    """mu-limited braking with aero: d = m / (rho K) ln((1 + c v0^2) / (1 + c v1^2)),
    K = mu ClA + CdA, c = rho K / (2 mu m g). Constant mu (no load sensitivity) and brakes
    strong enough to saturate both axles, so the total is mu * Fz whatever the load split."""
    p = car.replace(load_sensitivity=0.0, f_brake_max=1e6)
    sim = ReferenceSim(TrackProfile.uniform(100_000.0), p, dt=0.001)
    v0, v1 = 80.0, 10.0
    x = sim.reset(_state(v0, pedal=-1.0))
    while x[3] > v1:
        x_prev = x
        x, _ = sim.step(np.array([0.0, -1.0]))
    f = (v1 - x[3]) / (x_prev[3] - x[3])  # interpolate the crossing of v1
    dist = x_prev[0] + (1 - f) * (x[0] - x_prev[0])
    k = p.mu0_f * p.cl_a + p.cd_a  # mu0_f == mu0_r in the configs
    c = p.rho * k / (2 * p.mu0_f * p.mass * G)
    d_exact = p.mass / (p.rho * k) * math.log((1 + c * v0**2) / (1 + c * v1**2))
    print(f"braking {v0:.0f}->{v1:.0f} m/s: {dist:.2f} m vs analytic {d_exact:.2f} m")
    assert dist == pytest.approx(d_exact, rel=0.01)


def test_grade_reduces_acceleration(car: CarParams) -> None:
    """5 % uphill: longitudinal acceleration drops by g sin(atan(0.05)) at the same state.

    Checked at every step of a 2 s part-throttle run on the hill (against the flat-road
    derivative at that state). Comparing the two runs' final speeds is not analytic: the drive
    is power-limited (F = P / v), so the slower car on the hill gets more drive force.
    """
    theta = math.atan(0.05)
    flat, hill = TrackProfile.uniform(10_000.0), TrackProfile.uniform(10_000.0, grade=0.05)
    x = _state(40.0, pedal=0.3)
    a_flat = derivatives(x, 0.0, 0.3, flat, car)[0][3]
    a_hill = derivatives(x, 0.0, 0.3, hill, car)[0][3]
    assert a_flat - a_hill == pytest.approx(G * math.sin(theta), rel=1e-9)
    sim = ReferenceSim(hill, car)
    y = sim.reset(x)
    for _ in range(200):
        d_hill = derivatives(y, 0.0, 0.3, hill, car)[0][3]
        d_flat = derivatives(y, 0.0, 0.3, flat, car)[0][3]
        assert d_flat - d_hill == pytest.approx(G * math.sin(theta), rel=1e-9)
        y, _ = sim.step(np.array([0.0, 0.3]))
    assert y[3] > 40.0


def test_bank_and_vertical_curvature(car: CarParams) -> None:
    """Bank: lateral gravity -g cos(theta) sin(phi) with no tyre force (straight, no slip).
    Vertical curvature: normal load grows by m v^2 kappa_v."""
    phi = 0.1
    x = _state(30.0)
    d_bank = derivatives(x, 0.0, 0.0, TrackProfile.uniform(5000.0, bank=phi), car)
    assert d_bank[0][4] == pytest.approx(-G * math.sin(phi), rel=1e-9)
    m = 5000
    grade = np.linspace(-0.05, 0.05, m)  # a dip: theta increases with s
    dip = TrackProfile(5000.0, np.zeros(m), grade, np.zeros(m), np.full(m, 6.0), np.full(m, 6.0))
    x = _state(50.0, s=2500.0)
    aux = derivatives(x, 0.0, 0.0, dip, car)[1]
    aux0 = derivatives(x, 0.0, 0.0, TrackProfile.uniform(5000.0, grade=float(grade[2500])), car)[1]
    kv = float(np.interp(2500.0, np.arange(m), dip.kappa_v))
    assert (aux.fz_f + aux.fz_r) - (aux0.fz_f + aux0.fz_r) == pytest.approx(
        car.mass * 50.0**2 * kv, rel=1e-6
    )


def test_longitudinal_load_transfer(car: CarParams) -> None:
    """Under drive below the traction limit: rear load grows by h_cg * Fx / L."""
    x = _state(60.0, pedal=0.4)
    aux = derivatives(x, 0.0, 0.4, TrackProfile.uniform(5000.0), car)[1]
    aux0 = derivatives(_state(60.0), 0.0, 0.0, TrackProfile.uniform(5000.0), car)[1]
    fx = 0.4 * car.p_max / 60.0
    assert aux.fz_r - aux0.fz_r == pytest.approx(car.h_cg * fx / car.wheelbase, rel=1e-9)
    assert aux.fz_f + aux.fz_r == pytest.approx(aux0.fz_f + aux0.fz_r, rel=1e-12)


def test_euler_matches_rk4(car: CarParams) -> None:
    """dt = 0.005 s: semi-implicit Euler stays close to RK4 over 10 s of open-loop driving
    (steer centred on the road's curvature L kappa plus a sinusoid, sinusoidal pedal, on a
    500 m radius curve; the car stays near the road, s advances ~500 m). Tolerances: 0.5 m in
    s and n, 0.05 m/s in speed, 0.01 rad in heading; a first-order method at dt = 0.005 s on
    a ~1 s yaw time scale should be well inside them."""
    track = TrackProfile.uniform(20_000.0, kappa=0.002, half_width=50.0)
    out = []
    for method in ("euler", "rk4"):
        sim = ReferenceSim(track, car, dt=0.005, method=method)  # type: ignore[arg-type]
        x = sim.reset(_state(50.0))
        for k in range(2000):
            t = k * 0.005
            steer = car.wheelbase * 0.002 / car.delta_max + 0.02 * math.sin(1.3 * t)
            x, _ = sim.step(np.array([steer, 0.4 * math.sin(0.7 * t)]))
        out.append(x)
    e, r = out
    print("euler - rk4:", np.round(e - r, 5))
    assert 300 < r[0] < 800  # the manoeuvre stayed on the road
    assert abs(e[0] - r[0]) < 0.5 and abs(e[1] - r[1]) < 0.5
    assert abs(e[3] - r[3]) < 0.05 and abs(e[2] - r[2]) < 0.01
