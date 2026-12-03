"""Tyre, aero and powertrain components (P4.3, P4.4)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from apex_zero.sim.aero import aero_coefficients, aero_forces
from apex_zero.sim.params import CarParams
from apex_zero.sim.powertrain import drive_brake_demand
from apex_zero.sim.tyre import MU_FLOOR, axle_forces, mu_of_load, pacejka_lateral, slip_angles
from tests.unit.sim.conftest import REPO


def test_load_sensitivity(car: CarParams) -> None:
    t = car.tyre_f
    assert car.tyre_r.fz0 > t.fz0  # wider rear tyres
    assert mu_of_load(t.fz0, t) == pytest.approx(t.mu0)
    assert mu_of_load(2 * t.fz0, t) == pytest.approx(t.mu0 * (1 - t.load_sensitivity))
    assert mu_of_load(1e9, t) == pytest.approx(MU_FLOOR * t.mu0)


def test_pacejka_shape(car: CarParams) -> None:
    t = car.tyre_f
    a = np.linspace(1e-4, 0.5, 5000)
    f = np.array([pacejka_lateral(float(x), t.fz0, t) for x in a])
    assert pacejka_lateral(0.0, t.fz0, t) == 0.0
    assert pacejka_lateral(-0.05, t.fz0, t) == pytest.approx(-pacejka_lateral(0.05, t.fz0, t))
    assert f.max() == pytest.approx(t.mu0 * t.fz0, rel=1e-4)  # D = mu Fz for C > 1
    assert math.degrees(a[f.argmax()]) == pytest.approx(6.1, abs=0.2)  # config comment
    # small-angle slope is the cornering stiffness B C D
    assert pacejka_lateral(1e-5, t.fz0, t) / 1e-5 == pytest.approx(
        t.tyre_b * t.tyre_c * t.mu0 * t.fz0, rel=1e-3
    )
    assert pacejka_lateral(0.1, 0.0, t) == 0.0


@settings(max_examples=200, deadline=None)
@given(
    alpha=st.floats(-0.6, 0.6),
    fx=st.floats(-1e5, 1e5),
    fz=st.floats(0.0, 3e4),
)
def test_friction_ellipse(alpha: float, fx: float, fz: float) -> None:
    from apex_zero.sim.params import load_car_params

    car = load_car_params(REPO / "configs" / "cars" / "f1_2024.yaml")
    fxa, fya = axle_forces(alpha, fx, fz, car.tyre_r)
    if fz == 0.0:
        assert (fxa, fya) == (0.0, 0.0)
        return
    f_max = mu_of_load(fz / 2, car.tyre_r) * fz
    assert (fxa / f_max) ** 2 + (fya / f_max) ** 2 <= 1.0 + 1e-9
    assert abs(fxa) <= abs(fx) + 1e-9 and math.copysign(1, fxa) == math.copysign(1, fx) or fxa == 0


def test_axle_longitudinal_priority(car: CarParams) -> None:
    fz = 8000.0
    f_max = mu_of_load(fz / 2, car.tyre_r) * fz
    fx, fy = axle_forces(0.05, 0.6 * f_max, fz, car.tyre_r)
    _, fy0 = axle_forces(0.05, 0.0, fz, car.tyre_r)
    assert fx == pytest.approx(0.6 * f_max) and fy == pytest.approx(0.8 * fy0)
    fx, fy = axle_forces(0.05, 5 * f_max, fz, car.tyre_r)
    assert fx == pytest.approx(f_max) and fy == pytest.approx(0.0, abs=1e-6)


def test_slip_angles(car: CarParams) -> None:
    af, ar = slip_angles(50.0, 0.0, 0.0, 0.02, car)
    assert (af, ar) == (pytest.approx(0.02), pytest.approx(0.0))
    af, ar = slip_angles(50.0, 1.0, 0.1, 0.0, car)
    assert af == pytest.approx(-math.atan2(1 + car.lf * 0.1, 50.0))
    assert ar == pytest.approx(-math.atan2(1 - car.lr * 0.1, 50.0))
    # v_min floor: bounded at standstill
    assert abs(slip_angles(0.0, 1.0, 0.0, 0.0, car)[0]) == pytest.approx(math.atan(1 / car.v_min))


def test_aero(car: CarParams) -> None:
    down, drag = aero_forces(50.0, car.cl_a, car.cd_a, car.rho)
    assert down == pytest.approx(0.5 * car.rho * car.cl_a * 2500)
    assert drag == pytest.approx(0.5 * car.rho * car.cd_a * 2500)
    assert aero_forces(-10.0, 1.0, 1.0, 1.2)[1] < 0  # opposes the motion
    assert aero_coefficients(0.0, car) == (car.cl_a, car.cd_a)  # no active aero
    from apex_zero.sim.params import load_car_params

    c26 = load_car_params(REPO / "configs" / "cars" / "f1_2026.yaml")
    assert aero_coefficients(0.0, c26) == (c26.cl_a_straight, c26.cd_a_straight)
    assert aero_coefficients(-0.01, c26) == (c26.cl_a, c26.cd_a)


def test_powertrain(car: CarParams) -> None:
    f, r = drive_brake_demand(1.0, 70.0, car)
    assert (f, r) == (0.0, pytest.approx(car.p_max / 70.0))  # rear-wheel drive, power limit
    assert drive_brake_demand(0.5, 0.0, car)[1] == pytest.approx(0.5 * car.p_max / car.v_min)
    f, r = drive_brake_demand(-1.0, 60.0, car)
    assert f / (f + r) == pytest.approx(car.brake_bias)
    assert f + r == pytest.approx(-car.f_brake_max, rel=1e-6)
    assert drive_brake_demand(-1.0, 0.0, car) == (pytest.approx(0.0), pytest.approx(0.0))
    assert drive_brake_demand(0.0, 30.0, car) == (0.0, 0.0)
