"""ReferenceSim API, integrators, determinism, robustness (P4.6, P4.7, P4.10)."""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np
import pytest

from apex_zero.sim.integrator import rk4_step, semi_implicit_euler_step
from apex_zero.sim.params import CarParams
from apex_zero.sim.reference import ReferenceSim
from apex_zero.sim.vehicle import TrackProfile
from apex_zero.track.synthetic import blob_track
from tests.unit.sim.conftest import profile_from_synthetic


def test_rk4_is_fourth_order() -> None:
    def deriv(x: np.ndarray) -> np.ndarray:
        return np.array([x[1], -x[0]])

    errs = []
    for dt in (0.1, 0.05):
        x = np.array([1.0, 0.0])
        for _ in range(int(round(2.0 / dt))):
            x = rk4_step(x, deriv, dt)
        errs.append(abs(x[0] - math.cos(2.0)))
    assert errs[0] / errs[1] == pytest.approx(16.0, rel=0.1)


def test_semi_implicit_euler_keeps_oscillator_bounded() -> None:
    """Symplectic Euler on x'' = -x: energy stays bounded (explicit Euler grows (1+dt^2)^k)."""
    x = np.zeros(8)
    x[0], x[3] = 1.0, 0.0  # position in slot 0, velocity in slot 3

    def deriv(y: np.ndarray) -> np.ndarray:
        out = np.zeros(8)
        out[3] = -y[0]
        return out

    def kin(y: np.ndarray) -> tuple[float, float, float]:
        return float(y[3]), 0.0, 0.0

    energies = []
    for _ in range(20000):
        x = semi_implicit_euler_step(x, deriv, kin, 0.05)
        energies.append(x[0] ** 2 + x[3] ** 2)
    assert max(energies) < 1.06 and min(energies) > 0.94


def test_reset_step_and_info(car: CarParams) -> None:
    track = TrackProfile.uniform(1000.0, half_width=5.0)
    sim = ReferenceSim(track, car)
    x = sim.reset(np.array([1005.0, 0.0, 0.0, 50.0, 0.0, 0.0]))
    assert x.shape == (8,) and x[0] == pytest.approx(5.0) and x[6] == x[7] == 0.0
    x, info = sim.step(np.array([0.0, 0.5]))
    assert set(info) == {
        "ax",
        "ay",
        "slip_f",
        "slip_r",
        "Fz",
        "offtrack",
        "lap_crossed",
        "drs_open",
    }
    assert np.asarray(info["Fz"]).shape == (2,) and not info["offtrack"]
    sim.reset(np.array([999.9, 0.0, 0.0, 50.0, 0.0, 0.0]))
    x, info = sim.step(np.array([0.0, 0.0]))
    assert info["lap_crossed"] and x[0] < 1.0
    sim.reset(np.array([0.0, 4.99, 0.0, 50.0, 2.0, 0.0]))
    assert sim.step(np.array([0.0, 0.0]))[1]["offtrack"]
    x = sim.reset(np.array([0.0, 0.0, 0.0, 50.0, 0.0, 0.0]))
    sim.step(np.array([5.0, -5.0]))  # commands are clipped to [-1, 1]
    assert abs(sim.state[6]) <= car.delta_rate_max * 0.01 + 1e-12
    with pytest.raises(ValueError):
        sim.reset(np.zeros(3))
    with pytest.raises(ValueError):
        ReferenceSim(track, car, dt=0.0)
    with pytest.raises(ValueError):
        ReferenceSim(track, car, method="midpoint")  # type: ignore[arg-type]


def test_steering_actuator(car: CarParams) -> None:
    """Rate limit, then first-order lag towards the command."""
    sim = ReferenceSim(TrackProfile.uniform(5000.0), car)
    sim.reset(np.array([0.0, 0.0, 0.0, 40.0, 0.0, 0.0]))
    x = sim.state
    for _ in range(10):
        x, _ = sim.step(np.array([1.0, 0.0]))
    assert x[6] == pytest.approx(10 * 0.01 * car.delta_rate_max)  # rate-limited ramp


def _rollout(car: CarParams, seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sim = ReferenceSim(TrackProfile.uniform(3000.0, kappa=0.003, half_width=1e6), car)
    x = sim.reset(np.array([0.0, 0.0, 0.0, 50.0, 0.0, 0.0]))
    out = np.empty((n, 8))
    for k in range(n):
        x, _ = sim.step(rng.uniform(-1, 1, 2))
        out[k] = x
    return out


def test_determinism(car: CarParams) -> None:
    """P4.10: same seed and config, bit-identical trajectories."""
    a, b = _rollout(car, 7, 2000), _rollout(car, 7, 2000)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, _rollout(car, 8, 2000))


def random_action_steps(
    car: CarParams, track: TrackProfile, steps: int, seed: int
) -> tuple[int, int]:
    """Random actions with resets on termination; returns (non-finite states, resets)."""
    rng = np.random.default_rng(seed)
    sim = ReferenceSim(track, car)

    def start() -> np.ndarray:
        return sim.reset(
            np.array(
                [
                    rng.uniform(0, track.length),
                    rng.uniform(-2, 2),
                    0.0,
                    rng.uniform(10, 80),
                    0.0,
                    0.0,
                ]
            )
        )

    x, bad, resets, t = start(), 0, 0, 0
    for _ in range(steps):
        x, info = sim.step(rng.uniform(-1, 1, 2))
        t += 1
        if not np.all(np.isfinite(x)) or not all(
            np.all(np.isfinite(np.asarray(info[k]))) for k in ("ax", "ay", "Fz")
        ):
            bad += 1
        if info["offtrack"] or abs(x[2]) > math.pi / 2 or x[3] < 1.0 or t > 3000:
            x, t = start(), 0
            resets += 1
    return bad, resets


def test_random_actions_short(car: CarParams) -> None:
    track = profile_from_synthetic(blob_track())
    bad, resets = random_action_steps(car, track, 20_000, 0)
    assert bad == 0 and resets > 0


@pytest.mark.slow
@pytest.mark.parametrize("era", [2024, 2026])
def test_random_actions_million(era: int) -> None:
    """Phase 4 gate: no NaN/inf in 10^6 random-action steps (with resets on termination)."""
    from apex_zero.sim.params import load_car_params
    from tests.unit.sim.conftest import REPO

    car = load_car_params(REPO / "configs" / "cars" / f"f1_{era}.yaml")
    bad, resets = random_action_steps(car, profile_from_synthetic(blob_track()), 1_000_000, era)
    print(f"f1_{era}: 10^6 random steps, {resets} resets, {bad} non-finite")
    assert bad == 0


def test_scripted_laps_synthetic(car: CarParams, env_check: ModuleType) -> None:
    """The scripted driver laps a synthetic circuit at 90 % of the stub QSS speed (CI-sized
    version of the Suzuka gate, which needs the built asset)."""
    track = profile_from_synthetic(blob_track())
    profile = env_check.qss_stub(track, car)
    rng = np.random.default_rng(0)
    laps = [env_check.drive_lap(track, car, 0.9, rng, profile=profile) for _ in range(3)]
    print("synthetic laps:", [(round(r.lap_time_s, 2), r.offtrack_steps) for r in laps])
    assert all(r.completed for r in laps)
