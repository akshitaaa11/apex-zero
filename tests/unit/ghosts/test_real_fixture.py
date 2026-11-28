"""The committed real lap (VER, 2024 Suzuka Q pole, OpenF1) through the alignment (P3.6).

The real track asset is not committed, so the reference line is built from the lap's own
samples (resampled, lightly smoothed). The fixture holds only ±1 s around the lap, less context
than ``extract.py`` uses (±5 s), so this is a harder case than production.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from apex_zero.data.openf1_loader import convert_car_data, convert_location
from apex_zero.ghosts.align import align_lap, check_alignment
from apex_zero.ghosts.extract import merge_car
from apex_zero.track.asset import TrackAsset
from apex_zero.track.centerline import LapPoints, smooth_line
from apex_zero.track.frenet import RefLine, world_to_frenet
from apex_zero.track.reconstruct import heading_curvature, shift_start

T0 = pd.Timestamp("2024-04-06T06:00:00+00:00")


def asset_from_lap(pos: pd.DataFrame, t_start: float, t_end: float) -> TrackAsset:
    inside = pos[(pos["SessionTime"] >= t_start) & (pos["SessionTime"] <= t_end)]
    line = smooth_line(RefLine.resample(inside[["X", "Y", "Z"]].to_numpy(), 1.0), 10.0, 60.0)
    start = np.array([[np.interp(t_start, pos["SessionTime"], pos[c]) for c in "XYZ"]])
    line = shift_start(line, float(world_to_frenet(line, start).s[0]))
    psi, kappa = heading_curvature(line, 10.0)
    n = len(line.s)
    return TrackAsset(
        name="fixture",
        length=line.length,
        s=line.s,
        x=line.xyz[:, 0],
        y=line.xyz[:, 1],
        z=line.xyz[:, 2],
        psi=psi,
        kappa=kappa,
        grade=np.zeros(n),
        bank=np.zeros(n),
        w_left=np.full(n, 6.0),
        w_right=np.full(n, 6.0),
        source_sessions=("fixture",),
        build_hash="0" * 64,
    )


def test_real_lap_alignment(real_lap: dict[str, Any]) -> None:
    pos = convert_location(real_lap["location"], T0)
    car = convert_car_data(real_lap["car_data"], T0)
    lap = real_lap["lap"]
    t_start = (pd.Timestamp(lap["date_start"]) - T0).total_seconds()
    t_end = t_start + float(lap["lap_duration"])
    asset = asset_from_lap(pos, t_start, t_end)
    lp = LapPoints(
        "VER/11", pos["SessionTime"].to_numpy(), pos[["X", "Y", "Z"]].to_numpy(), t_start, t_end
    )
    al = align_lap(asset, lp, car["SessionTime"].to_numpy(), car["Speed"].to_numpy())
    speed = merge_car(car, al.t + al.t0_session)["speed"]
    checks = check_alignment(al, float(lap["lap_duration"]), np.asarray(speed, dtype=float))
    print(
        f"real fixture: ghost {al.lap_time_s:.3f} s vs official {lap['lap_duration']} s "
        f"({checks.lap_time_error_s:+.3f}), ds/dt RMS {checks.speed_rel_rms:.2%}, "
        f"fusion residual {al.fusion_residual_rms_m:.2f} m"
    )
    assert checks.failures == []
    assert al.fusion_residual_rms_m < 6.0  # ~4 m of timestamp jitter, see align.py
    assert al.ds_dt.max() * 3.6 == pytest.approx(speed.max() * 3.6, abs=10.0)  # ~325 km/h
