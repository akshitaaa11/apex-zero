"""Session-frame alignment and frozen car channels (ghosts/frame.py, extract.frozen_seconds)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from apex_zero.errors import GhostAlignmentError
from apex_zero.ghosts.extract import MAX_FROZEN_S, extract_ghost, frozen_seconds
from apex_zero.ghosts.frame import FrameAlignment, align_session_frame
from tests.unit.ghosts.conftest import GhostWorld

SHIFT = np.array([9.2, -30.1])


def test_frozen_seconds() -> None:
    t = np.arange(0.0, 20.0, 0.25)
    car = pd.DataFrame(
        {"SessionTime": t, "Speed": 50 + np.sin(t), "RPM": 1e4 + t, "nGear": 5, "Throttle": 1.0}
    )
    assert frozen_seconds(car) == 0.0
    stuck = car.copy()
    stuck.loc[40:60, ["Speed", "RPM"]] = [52.5, 11000.0]  # 20 samples identical: 5 s
    assert frozen_seconds(stuck) == pytest.approx(5.0)
    assert frozen_seconds(car.iloc[:1]) == 0.0


def test_frame_alignment_apply() -> None:
    fa = FrameAlignment(90.0, np.array([1.0, 2.0]), 0.5, 1.0, 0.1)
    out = fa.apply(np.array([[1.0, 0.0, 0.0]]))
    np.testing.assert_allclose(out, [[1.0, 3.0, 0.5]], atol=1e-12)
    ident = FrameAlignment(0.0, np.zeros(2), 0.0, 1.0, 0.0, identity=True)
    np.testing.assert_array_equal(ident.apply(np.ones((2, 3))), np.ones((2, 3)))


def _shifted_session(world: GhostWorld, year: int, shift: np.ndarray, rot_deg: float = 0.0):  # type: ignore[no-untyped-def]
    a = np.deg2rad(rot_deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pos = {}
    for d, df in world.session.pos.items():
        q = df.copy()
        q[["X", "Y"]] = q[["X", "Y"]].to_numpy() @ r.T + shift
        pos[d] = q
    return dataclasses.replace(world.session, pos=pos).write(world.paths, year=year)


@pytest.mark.slow
def test_aligns_a_shifted_session(world: GhostWorld) -> None:
    """A session in a shifted frame (as F1's 2026 Suzuka frame is vs 2024) is mapped back."""
    own = align_session_frame(world.paths, world.key, world.asset)
    assert own.identity
    meta = _shifted_session(world, 2025, SHIFT)
    fa = align_session_frame(world.paths, meta.key, world.asset)
    assert not fa.identity and fa.scale == pytest.approx(1.0, abs=2e-3)
    assert abs(fa.rotation_deg) < 0.1
    # what matters: shifted positions land back on the originals. The fit matches positions to
    # the asset's line while the cars spread laterally around it, which leaves a ~0.35 m bias
    # (~4 ms along track at 80 m/s); 0.5 m is ~1/20 of a track width.
    orig = np.vstack([df[["X", "Y", "Z"]].to_numpy() for df in world.session.pos.values()])
    moved = fa.apply(orig + np.append(SHIFT, 0.0))
    assert np.sqrt(np.mean(np.sum((moved[:, :2] - orig[:, :2]) ** 2, axis=1))) < 0.5
    g = extract_ghost(world.paths, meta.key, world.asset, "D03", lap=2)
    assert g.meta.inside_frac >= 0.99
    assert np.linalg.norm(np.array(g.meta.frame_translation_m) + SHIFT) < 1.0


@pytest.mark.slow
def test_refuses_other_units(world: GhostWorld) -> None:
    """A session whose positions are 1 % larger (another unit scale) is refused."""
    pos = {d: df.assign(X=1.01 * df["X"], Y=1.01 * df["Y"]) for d, df in world.session.pos.items()}
    meta = dataclasses.replace(world.session, pos=pos).write(world.paths, year=2027)
    with pytest.raises(GhostAlignmentError, match="scale"):
        align_session_frame(world.paths, meta.key, world.asset)


@pytest.mark.slow
def test_frozen_lap_is_refused(world: GhostWorld) -> None:
    car = {d: df.copy() for d, df in world.session.car.items()}
    num = str(world.session.laps.loc[world.session.laps["Driver"] == "D04", "DriverNumber"].iloc[0])
    df = car[num]
    t = df["SessionTime"].to_numpy()
    lap2 = (t > t[len(t) // 2]) & (t < t[len(t) // 2] + 3 * MAX_FROZEN_S)
    df.loc[lap2, ["Speed", "RPM", "nGear", "Throttle"]] = (
        df.loc[lap2].iloc[0][["Speed", "RPM", "nGear", "Throttle"]].to_numpy()
    )
    meta = dataclasses.replace(world.session, car=car).write(world.paths, year=2028)
    from apex_zero.data import cache

    laps = pd.read_parquet(cache.laps_path(world.paths, meta.key))
    mine = laps[laps["Driver"] == "D04"]
    hit = [
        int(r.LapNumber)
        for r in mine.itertuples()
        if r.LapStartTime < t[lap2][0] < r.LapEndTime and not pd.isna(r.LapTime)
    ]
    if not hit:
        pytest.skip("the frozen stretch fell outside a timed lap")
    with pytest.raises(GhostAlignmentError, match="frozen"):
        extract_ghost(world.paths, meta.key, world.asset, "D04", lap=hit[0])
