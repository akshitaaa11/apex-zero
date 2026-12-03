"""Grip-envelope check (P5.5, revised): fast spot checks; the full table is the slow gate test."""

from __future__ import annotations

import math

import pytest

from apex_zero.qss import envelope as env
from apex_zero.qss.solver import lateral_limit
from apex_zero.sim.params import CarParams


def test_steady_corner_matches_qss(car: CarParams) -> None:
    v_qss = lateral_limit(car, 1 / 50.0)
    v_sim, sol = env.sim_corner_limit(car, 50.0)
    assert v_sim / v_qss == pytest.approx(1.0, abs=0.02)
    assert sol.ay == pytest.approx(v_sim**2 / 50.0, rel=1e-3)  # it is a circle
    assert abs(sol.slip_f) <= env.peak_slip(car)[0]
    assert env.steady_corner(car, 50.0, 1.2 * v_qss) is None  # beyond the limit: no equilibrium


def test_hold_at_qss_speed(car: CarParams) -> None:
    v = 0.995 * lateral_limit(car, 1 / 50.0)
    h = env.hold_on_circle(car, 50.0, v, seconds=4.0)
    assert h.held and h.ay_mean == pytest.approx(h.ay_qss, rel=0.01)


def test_trail_brake_point(car: CarParams) -> None:
    v = 0.6 * lateral_limit(car, 1 / 80.0)
    d_sim, d_qss = env.trail_brake_decel(car, 80.0, v)
    assert d_qss > 0 and not math.isnan(d_sim)
    assert d_sim / d_qss >= 0.90  # the QSS is not optimistic beyond 10 %
    beyond = 1.3 * lateral_limit(car, 1 / 80.0)
    assert math.isnan(env.trail_brake_decel(car, 80.0, beyond)[0])
