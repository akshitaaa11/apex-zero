"""Phase 4 gate on Suzuka (slow): the scripted driver completes 10/10 laps in the reference sim
at 90 % of the stub QSS speed without leaving the track, for every era config.

Needs the built Suzuka asset (``apex track build suzuka``); skipped otherwise.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from apex_zero.config.paths import resolve_paths
from apex_zero.sim.params import load_car_params
from apex_zero.track.reconstruct import track_dir

pytestmark = pytest.mark.slow
REPO = Path(__file__).resolve().parents[2]


def _env_check():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("env_check", REPO / "scripts" / "env_check.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["env_check"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("era", [2023, 2024, 2025, 2026])
def test_suzuka_ten_laps(era: int) -> None:
    d = track_dir(resolve_paths(), "suzuka")
    if not (d / "asset.npz").is_file():
        pytest.skip("Suzuka asset not built (apex track build suzuka)")
    ec = _env_check()
    track = ec.profile_from_asset_name("suzuka")
    car = load_car_params(REPO / "configs" / "cars" / f"f1_{era}.yaml")
    profile = ec.qss_stub(track, car)
    rng = np.random.default_rng(era)
    laps = [ec.drive_lap(track, car, 0.9, rng, profile=profile) for _ in range(10)]
    print(
        f"f1_{era}: "
        + ", ".join(f"{r.lap_time_s:.2f}" for r in laps)
        + f" s; max |n| {max(r.max_abs_n for r in laps):.2f} m"
    )
    assert sum(r.completed for r in laps) == 10


def test_monza_ten_laps() -> None:
    """Monza (asset v2, edge-midline reference): 10/10 laps for f1_2024 (0/10 on asset v1)."""
    d = track_dir(resolve_paths(), "monza")
    if not (d / "asset.npz").is_file():
        pytest.skip("Monza asset not built (apex track build monza)")
    ec = _env_check()
    track = ec.profile_from_asset_name("monza")
    car = load_car_params(REPO / "configs" / "cars" / "f1_2024.yaml")
    profile = ec.qss_stub(track, car)
    rng = np.random.default_rng(1)
    laps = [ec.drive_lap(track, car, 0.9, rng, profile=profile) for _ in range(10)]
    print("monza f1_2024: " + ", ".join(f"{r.lap_time_s:.2f}" for r in laps))
    assert sum(r.completed for r in laps) == 10
