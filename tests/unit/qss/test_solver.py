"""QSS solver against closed-form cases (P5.6, AGENTS.md §6.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from apex_zero.qss.line_opt import QssLine
from apex_zero.qss.solver import solve_qss
from apex_zero.sim.params import CarParams, G
from tests.unit.qss.conftest import circle_asset, stadium_line


def test_constant_radius_circle(car: CarParams) -> None:
    """Constant speed at the lateral limit of the first axle to saturate (no load sensitivity):
    m v^2/R * l_other/L = mu (m g l_other/L + share * 1/2 rho ClA v^2) -> v^2 closed form;
    lap time 2 pi R / v. R = 50 m, so grip (not power) is the limit. The QSS also accounts for
    the drive that holds the speed (it moves load rearwards and costs rear grip); the closed form
    does not, so the case removes both: no CG height (no load transfer) and the aero balance
    moved back (front-limited, the rear's spare grip absorbs the drive). Tolerance 0.1 % (the
    polyline circle's own curvature error)."""
    p = car.replace(load_sensitivity=0.0, h_cg=0.0, aero_balance=0.40)
    radius = 50.0
    line = QssLine.centerline(circle_asset(radius))
    res = solve_qss(line, p)
    q = 0.5 * p.rho * p.cl_a
    lw = {"front": (p.lr, p.aero_balance, p.mu0_f), "rear": (p.lf, 1 - p.aero_balance, p.mu0_r)}
    limits = []
    for arm, share, mu in lw.values():
        den = p.mass * arm / (p.wheelbase * radius) - mu * share * q
        limits.append(mu * p.mass * G * arm / p.wheelbase / den if den > 0 else math.inf)
    v2 = min(limits)
    t_exact = 2 * math.pi * radius / math.sqrt(v2)
    print(f"circle: QSS {res.lap_time_s:.4f} s vs analytic {t_exact:.4f} s")
    assert res.lap_time_s == pytest.approx(t_exact, rel=1e-3)
    assert np.ptp(res.v) / res.v.mean() < 1e-3


def test_straight_plus_hairpin_braking(car: CarParams) -> None:
    """Braking into the hairpin with both axles friction-limited (huge brake force, constant mu):
    v(d)^2 = (v_c^2 + c) exp(rho K d / m) - c, K = mu ClA + CdA, c = 2 mu m g / (rho K), d the
    distance before a point 2 m before the corner entry (fully on the straight: the entry point
    itself is at its lateral limit, so the solver's step across the junction is half-braking).
    Tolerance 0.5 % in speed over the braking zone."""
    p = car.replace(load_sensitivity=0.0, f_brake_max=1e7, h_cg=0.0)
    radius, straight = 30.0, 1500.0
    line = stadium_line(straight, radius)
    res = solve_qss(line, p)
    entry = 2 * straight + math.pi * radius - 2.0  # 2 m before the second corner starts
    v_c = float(np.interp(entry, line.s_path, res.v))
    k = p.mu0_f * p.cl_a + p.cd_a  # mu0_f == mu0_r in the configs
    c = 2 * p.mu0_f * p.mass * G / (p.rho * k)
    checked = 0
    for d in (20.0, 60.0, 120.0):
        v_exact = math.sqrt((v_c**2 + c) * math.exp(p.rho * k * d / p.mass) - c)
        v_qss = float(np.interp(entry - d, line.s_path, res.v))
        if v_qss < res.v.max() - 0.5:  # still in the braking zone
            print(f"d {d:.0f} m: QSS {v_qss:.3f} vs analytic {v_exact:.3f} m/s")
            assert v_qss == pytest.approx(v_exact, rel=5e-3)
            checked += 1
    assert checked >= 2


def test_top_speed_and_drs(car: CarParams) -> None:
    """A long straight reaches (2 P / (rho CdA))^(1/3); DRS raises it to the reduced-drag value.
    ERS off (p_ers = 0): this is the full-power asymptote."""
    car = car.replace(p_ers=0.0)
    line = stadium_line(4000.0, 60.0)
    v_top = (2 * car.p_max / (car.rho * car.cd_a)) ** (1 / 3)
    plain = solve_qss(line, car)
    assert plain.v.max() == pytest.approx(v_top, rel=0.005)
    drs = solve_qss(line, car, drs=np.abs(line.kappa) == 0)
    v_drs = (2 * car.p_max / (car.rho * car.cd_a * (1 - car.drs_cd_a_reduction))) ** (1 / 3)
    assert drs.v.max() == pytest.approx(v_drs, rel=0.005)
    assert drs.lap_time_s < plain.lap_time_s


def test_grade_slows_the_uphill(car: CarParams) -> None:
    line = stadium_line(2000.0, 200.0)
    up = QssLine(**{**line.__dict__, "grade": np.where(line.s_path < 2000, 0.05, 0.0)})
    assert solve_qss(up, car).lap_time_s > solve_qss(line, car).lap_time_s


def test_ers_budget_and_clipping(car: CarParams) -> None:
    """With a binding energy budget the deployed energy matches it (2 %) and the top speed
    drops to between the combustion-only and the full-power asymptotes (clipping)."""
    line = stadium_line(3000.0, 60.0)
    unlimited = solve_qss(line, car.replace(e_ers_lap=1e12))
    res = solve_qss(line, car)
    assert unlimited.ers_fraction == 1.0 and res.ers_fraction < 1.0
    assert res.ers_energy_j == pytest.approx(car.e_ers_lap, rel=0.02)
    v_full = (2 * car.p_max / (car.rho * car.cd_a)) ** (1 / 3)
    v_ice = (2 * (car.p_max - car.p_ers) / (car.rho * car.cd_a)) ** (1 / 3)
    assert v_ice * 0.99 < res.v.max() < unlimited.v.max() <= v_full * 1.005
    assert res.lap_time_s > unlimited.lap_time_s


def test_exit_is_traction_limited_then_power_limited(car: CarParams) -> None:
    """Out of a slow corner the rear axle's grip caps the drive (acceleration well below P/(m v)
    at low speed); at high speed power is the limit."""
    from apex_zero.qss.solver import _profile

    line = stadium_line(1500.0, 20.0)
    k = len(line.s_path)
    v, _, limited = _profile(line, car, np.zeros(k, bool), np.full(k, car.p_max), 1.0)
    exit_i = int(np.argmax((line.kappa == 0) & (np.roll(line.kappa, 1) > 0)))  # corner exit
    assert not limited[exit_i + 2]  # just out of the hairpin: traction-limited
    assert limited[exit_i + 600]  # 600 m later: power-limited
