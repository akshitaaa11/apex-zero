"""Car configs and CarParams (P4.1, P4.2)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from apex_zero.config.car import CarConfig
from apex_zero.sim.params import CarParams, G, load_car_params
from apex_zero.sim.tyre import mu_of_load
from tests.unit.sim.conftest import ERAS, REPO


@pytest.mark.parametrize("era", ERAS)
def test_era_configs_load_within_bounds(era: int) -> None:
    p = load_car_params(REPO / "configs" / "cars" / f"f1_{era}.yaml")
    assert p.era == era
    for name, (lo, hi) in p.bounds.items():
        assert lo <= getattr(p, name) <= hi, name
    assert p.lf + p.lr == pytest.approx(p.wheelbase, abs=1e-3)
    assert p.active_aero == (era == 2026)
    if era == 2026:
        assert p.cl_a_straight < p.cl_a and p.cd_a_straight < p.cd_a
    else:
        assert (p.cl_a_straight, p.cd_a_straight) == (p.cl_a, p.cd_a)


def test_only_2023_onwards() -> None:
    eras = sorted(int(f.stem.split("_")[1]) for f in (REPO / "configs" / "cars").glob("f1_*.yaml"))
    assert eras == list(ERAS)


@pytest.mark.parametrize("era", ERAS)
def test_configs_understeer(era: int) -> None:
    """The aero balance comment in the configs: understeer gradient > 0 at 20-80 m/s."""
    p = load_car_params(REPO / "configs" / "cars" / f"f1_{era}.yaml")
    for v in (20.0, 40.0, 60.0, 80.0):
        down = 0.5 * p.rho * p.cl_a * v * v
        fzf = p.mass * G * p.lr / p.wheelbase + p.aero_balance * down
        fzr = p.mass * G * p.lf / p.wheelbase + (1 - p.aero_balance) * down
        cf = p.tyre_b * p.tyre_c * mu_of_load(fzf / 2, p) * fzf
        cr = p.tyre_b * p.tyre_c * mu_of_load(fzr / 2, p) * fzr
        assert p.mass / p.wheelbase * (p.lr / cf - p.lf / cr) > 0, v


def _raw() -> dict[str, object]:
    raw = yaml.safe_load((REPO / "configs" / "cars" / "f1_2024.yaml").read_text())
    assert isinstance(raw, dict)
    return raw


def test_config_validation() -> None:
    raw = _raw()
    raw["params"]["mass"] = {"value": 700.0, "min": 798.0, "max": 830.0}  # type: ignore[index]
    with pytest.raises(ValidationError, match="outside"):
        CarConfig.model_validate(raw)
    raw = _raw()
    raw["params"]["lf"]["value"] = 1.9  # in bounds, but lf + lr != wheelbase  # type: ignore[index]
    with pytest.raises(ValidationError, match="wheelbase"):
        CarConfig.model_validate(raw)
    raw = _raw()
    raw["active_aero"] = True
    with pytest.raises(ValidationError, match="active_aero needs"):
        CarConfig.model_validate(raw)
    raw = _raw()
    raw["params"]["typo"] = {"value": 1.0, "min": 0.0, "max": 2.0}  # type: ignore[index]
    with pytest.raises(ValidationError):
        CarConfig.model_validate(raw)
    raw = _raw()
    raw["schema_version"] = 99
    with pytest.raises(ValidationError, match="schema version"):
        CarConfig.model_validate(raw)


def test_carparams_checks_and_replace(car: CarParams, tmp_path: Path) -> None:
    q = car.replace(mu0=1.5)
    assert q.mu0 == 1.5 and q.bounds == car.bounds and q.mass == car.mass
    with pytest.raises(ValueError, match="mass"):
        car.replace(mass=0.0)
    with pytest.raises(ValueError, match="wheelbase"):
        car.replace(lf=1.0)
