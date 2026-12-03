"""DRS (2023-2025): zone derivation, mask, aero effect; and no driver aids inside the sim."""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from apex_zero.config.car import CarConfig
from apex_zero.config.track import DrsZone
from apex_zero.sim.params import CarParams, load_car_params
from apex_zero.sim.reference import ReferenceSim
from apex_zero.sim.vehicle import TrackProfile, derivatives
from apex_zero.track.drs import drs_mask, zones_from_samples
from tests.unit.sim.conftest import ERAS, REPO


def test_zones_from_samples() -> None:
    rng = np.random.default_rng(0)
    s = rng.uniform(0, 5000, 200_000)
    truth = ((s >= 4700) | (s < 600)) | ((s >= 2000) & (s < 2500))
    noisy = truth ^ (rng.uniform(size=s.size) < 0.1)  # 10 % of samples flipped
    zones = zones_from_samples(s, noisy, 5000.0)
    assert [(round(a), round(b)) for a, b in zones] == [(2000, 2500), (4700, 600)]
    # a short burst is not a zone
    burst = (s >= 1000) & (s < 1050)
    assert zones_from_samples(s, burst, 5000.0) == []
    assert zones_from_samples(s, np.ones(s.size, bool), 5000.0) == [(0.0, 5000.0)]


def test_drs_mask_wraps() -> None:
    m = drs_mask(
        np.array([10.0, 650.0, 4800.0, 2100.0]), [(4700.0, 600.0), (2000.0, 2500.0)], 5000.0
    )
    assert m.tolist() == [True, False, True, True]
    assert DrsZone(start_m=4700, end_m=600).start_m > 0


@pytest.mark.parametrize("era", ERAS)
def test_drs_only_before_2026(era: int) -> None:
    p = load_car_params(REPO / "configs" / "cars" / f"f1_{era}.yaml")
    assert p.drs == (era < 2026)
    assert (p.drs_cd_a_reduction > 0) == (era < 2026)


def test_drs_config_rules() -> None:
    raw = yaml.safe_load((REPO / "configs" / "cars" / "f1_2024.yaml").read_text())
    raw["drs"] = False
    with pytest.raises(ValidationError, match="drs"):
        CarConfig.model_validate(raw)
    raw26 = yaml.safe_load((REPO / "configs" / "cars" / "f1_2026.yaml").read_text())
    raw26["drs"] = True
    raw26["params"]["drs_cd_a_reduction"] = {"value": 0.1, "min": 0.05, "max": 0.2}
    with pytest.raises(ValidationError, match="exclusive"):
        CarConfig.model_validate(raw26)


def test_drs_top_speed(car: CarParams) -> None:
    """In a DRS zone (whole straight) top speed is (2 P / (rho CdA (1 - r)))^(1/3)."""
    sim = ReferenceSim(TrackProfile.uniform(200_000.0, drs=True), car)
    x = sim.reset(np.array([0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 1.0]))
    for _ in range(14000):
        x, info = sim.step(np.array([0.0, 1.0]))
    assert info["drs_open"]
    v = (2 * car.p_max / (car.rho * car.cd_a * (1 - car.drs_cd_a_reduction))) ** (1 / 3)
    print(f"DRS top speed {x[3]:.3f} m/s vs analytic {v:.3f} m/s")
    assert x[3] == pytest.approx(v, rel=0.002)


def test_drs_closes_under_braking_and_outside_zones(car: CarParams) -> None:
    zone, plain = TrackProfile.uniform(5000.0, drs=True), TrackProfile.uniform(5000.0)
    x = np.array([10.0, 0.0, 0.0, 80.0, 0.0, 0.0, 0.0, 0.5])
    assert derivatives(x, 0.0, 0.5, zone, car)[1].drs_open
    assert not derivatives(x, 0.0, 0.5, plain, car)[1].drs_open
    x_brk = x.copy()
    x_brk[7] = -0.2
    assert not derivatives(x_brk, 0.0, -0.2, zone, car)[1].drs_open
    # drag difference is exactly the DRS reduction
    a_zone = derivatives(x, 0.0, 0.5, zone, car)[0][3]
    a_plain = derivatives(x, 0.0, 0.5, plain, car)[0][3]
    drag = 0.5 * car.rho * car.cd_a * 80.0**2
    assert (a_zone - a_plain) * car.mass == pytest.approx(car.drs_cd_a_reduction * drag, rel=1e-9)
    c26 = load_car_params(REPO / "configs" / "cars" / "f1_2026.yaml")
    assert not derivatives(x, 0.0, 0.5, zone, c26)[1].drs_open


def test_no_driver_aids_in_the_sim(car: CarParams) -> None:
    """The sim applies the commands as given: no traction control, slip limiting or yaw
    correction (those live only in scripts/env_check.py's scripted driver). Full throttle at
    15 m/s demands more drive force than the rear tyres have, and the rear force the sim
    applies is exactly the friction limit mu(Fz) Fz: saturated, not capped below it."""
    from apex_zero.sim.tyre import mu_of_load

    track = TrackProfile.uniform(5000.0)
    x = np.array([0.0, 0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 1.0])
    x_dot, aux = derivatives(x, 0.0, 1.0, track, car)
    limit = mu_of_load(aux.fz_r / 2, car.tyre_r) * aux.fz_r
    assert car.p_max / 15.0 > 1.5 * limit  # demand well beyond grip
    drag = 0.5 * car.rho * car.cd_a * 15.0**2
    assert x_dot[3] * car.mass == pytest.approx(limit - drag, rel=1e-9)
    src = "".join(p.read_text() for p in (REPO / "src" / "apex_zero" / "sim").glob("*.py"))
    for word in ("TRACTION_FRACTION", "SLIP_FADE", "K_YAW", "ScriptedDriver", "alpha_peak"):
        assert word not in src
