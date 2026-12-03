"""Phase 5 gate on real data (slow; needs the built Suzuka asset and the target ghosts).

- calibration of f1_2024 against the 2024 Suzuka pole (VER, 88.197 s) and of f1_2026 against the
  fastest 2026 Suzuka Q lap with intact car data (PIA, 89.132 s; ANT's pole lap has frozen
  car_data, docs/data.md): lap-time error <= 1.5 % and speed RMS <= 8 km/h;
- the scripted driver following the QSS line and profile (indicator only since 2026-12-03:
  P5.5 is now the grip-envelope check, tests/integration/test_grip_envelope.py).

Each criterion is its own test so the report shows which ones hold.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from apex_zero.config.paths import resolve_paths
from apex_zero.ghosts.ghost import Ghost, ghost_dir
from apex_zero.qss.calibrate import SPEED_STEP_M, Calibration, SpeedTrace, calibrate
from apex_zero.qss.line_opt import min_curvature_line
from apex_zero.qss.solver import drs_on_line
from apex_zero.sim.params import load_car_params
from apex_zero.track.asset import TrackAsset
from apex_zero.track.reconstruct import load_track_config, track_dir

pytestmark = pytest.mark.slow
REPO = Path(__file__).resolve().parents[2]
TARGETS = {2024: "2024_Q_VER_11", 2026: "2026_Q_PIA_16"}
_cache: dict[int, Calibration] = {}


def _calibration(era: int) -> Calibration:
    if era in _cache:
        return _cache[era]
    paths = resolve_paths()
    d = track_dir(paths, "suzuka")
    gid = TARGETS[era]
    if (
        not (d / "asset.npz").is_file()
        or not (ghost_dir(paths.processed_dir, "suzuka") / f"{gid}.npz").is_file()
    ):
        pytest.skip(
            "needs the Suzuka asset and the target ghost (apex track build / ghost extract)"
        )
    asset = TrackAsset.load(d)
    cfg = load_track_config(REPO / "configs" / "tracks" / "suzuka.yaml")
    line = min_curvature_line(asset)
    drs = drs_on_line(line, [(z.start_m, z.end_m) for z in cfg.drs_zones], asset.length)
    g = Ghost.load(ghost_dir(paths.processed_dir, "suzuka"), gid)
    s = np.arange(0.0, asset.length, SPEED_STEP_M)
    target = SpeedTrace(
        s, np.interp(s, g.s, g.speed), g.meta.official_lap_time_s, asset.length, gid
    )
    cal = calibrate(
        line, load_car_params(REPO / "configs" / "cars" / f"f1_{era}.yaml"), target, drs
    )
    print(
        f"f1_{era} vs {gid}: {cal.lap_time_error_pct:+.3f} %, RMS {cal.speed_rms_kph:.2f} km/h, "
        f"scales {cal.scales}"
    )
    _cache[era] = cal
    return cal


@pytest.mark.parametrize("era", [2024, 2026])
def test_calibration_lap_time(era: int) -> None:
    assert abs(_calibration(era).lap_time_error_pct) <= 1.5


@pytest.mark.parametrize("era", [2024, 2026])
def test_calibration_speed_trace(era: int) -> None:
    assert _calibration(era).speed_rms_kph <= 8.0


def test_scripted_qss_lap_indicator() -> None:
    """Indicator, not a gate: prints the scripted lap against the QSS time."""
    paths = resolve_paths()
    if not (track_dir(paths, "suzuka") / "asset.npz").is_file():
        pytest.skip("Suzuka asset not built")
    spec = importlib.util.spec_from_file_location("env_check", REPO / "scripts" / "env_check.py")
    assert spec is not None and spec.loader is not None
    ec = importlib.util.module_from_spec(spec)
    sys.modules["env_check"] = ec
    spec.loader.exec_module(ec)
    car = load_car_params(REPO / "configs" / "cars" / "f1_2024.yaml")
    track = ec.profile_from_asset_name("suzuka")
    s_ref, v, n, t_qss = ec.qss_target("suzuka", car)
    ran = 0
    for frac in (0.92, 0.95, 0.98):
        r = ec.drive_lap(
            track, car, frac, np.random.default_rng(0), profile=(s_ref, v), line_n=(s_ref, n)
        )
        clean = np.isfinite(r.lap_time_s) and r.max_abs_dpsi < 0.5
        print(f"fraction {frac}: lap {r.lap_time_s:.3f} s vs QSS {t_qss:.3f} s, spin {not clean}")
        if clean:
            print(f"  sim / QSS = {r.lap_time_s / t_qss:.4f}")
        ran += 1
    assert ran == 3
