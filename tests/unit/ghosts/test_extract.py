"""Ghost extraction on a synthetic session with ground truth (P3.6; Phase 3 gate)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apex_zero.data import cache
from apex_zero.errors import GhostAlignmentError
from apex_zero.ghosts.align import POSITION_RMS_TOL_M, RATE_HZ, align_lap, check_alignment
from apex_zero.ghosts.extract import (
    extract_ghost,
    lap_with_context,
    merge_car,
    select_lap,
    top_drivers,
)
from apex_zero.ghosts.ghost import GHOST_VERSION, Ghost, ghost_dir, list_ghosts
from apex_zero.track.centerline import LapPoints
from tests.unit.ghosts.conftest import GhostWorld

DRIVER = "D03"


@pytest.fixture(scope="module")
def ghost(world: GhostWorld) -> Ghost:
    return extract_ghost(world.paths, world.key, world.asset, DRIVER, lap=2, team="Test Team")


def test_synthetic_ghost_reproduces_ground_truth_lap_time(world: GhostWorld, ghost: Ghost) -> None:
    """Phase 3 gate: a synthetic ghost reproduces its ground-truth lap time within 0.01 s."""
    truth = world.session.lap_times_s[DRIVER][1]
    print(
        f"synthetic ghost {ghost.lap_time_s:.4f} s vs truth {truth:.4f} s "
        f"({ghost.lap_time_s - truth:+.4f} s)"
    )
    assert abs(ghost.lap_time_s - truth) < 0.01
    assert ghost.meta.lap_number == 2 and ghost.meta.source == "synthetic"


def test_synthetic_ghost_follows_true_progress(world: GhostWorld, ghost: Ghost) -> None:
    sess = world.session
    t_session = ghost.t + (sess.run_start_s[DRIVER] + sess.lap_times_s[DRIVER][0])
    s_true = sess.true_s(DRIVER, t_session) - sess.track.length_m  # lap 2 starts after one lap
    # the asset is a reconstruction (its length differs from the truth by ~0.1 %)
    s_true *= world.asset.length / sess.track.length_m
    assert np.sqrt(np.mean((ghost.s - s_true) ** 2)) < 1.0
    assert ghost.meta.position_rms_m < 2.0


def test_ghost_structure(world: GhostWorld, ghost: Ghost) -> None:
    dt = np.diff(ghost.t)
    np.testing.assert_allclose(dt[:-1], 1 / RATE_HZ, atol=1e-9)
    assert 0 < dt[-1] <= 1 / RATE_HZ + 1e-9  # last sample: the exact s = L crossing
    assert ghost.s[0] == 0.0 and ghost.s[-1] == pytest.approx(world.asset.length)
    assert np.all(np.diff(ghost.s) >= 0)
    # x, y, z are the reference line's at s, not a driver line
    np.testing.assert_allclose(ghost.x[0], world.asset.x[0], atol=1e-6)
    assert ghost.brake.dtype == np.bool_ and ghost.gear.dtype == np.int16
    m = ghost.meta
    assert m.track_build_hash == world.asset.build_hash and m.team == "Test Team"
    assert {"laps.parquet", "D03/pos_lap002.parquet", "D03/car_lap001.parquet"} <= set(
        m.input_sha256
    )
    assert m.lateral_residual_rms_m > 0  # diagnostic only
    assert ghost.time_at(np.array([0.0, world.asset.length])).tolist() == pytest.approx(
        [0.0, ghost.lap_time_s]
    )


def test_save_load_and_listing(tmp_path: Path, ghost: Ghost) -> None:
    d = ghost_dir(tmp_path, "synthetic")
    ghost.save(d)
    back = Ghost.load(d, ghost.meta.id)
    np.testing.assert_array_equal(back.s, ghost.s)
    assert back.meta.npz_sha256 and back.meta.id == ghost.meta.id
    assert [m.id for m in list_ghosts(tmp_path)] == [ghost.meta.id]
    js = d / f"{ghost.meta.id}.json"
    raw = json.loads(js.read_text())
    js.write_text(json.dumps({**raw, "npz_sha256": "0" * 64}))
    with pytest.raises(GhostAlignmentError, match="checksum"):
        Ghost.load(d, ghost.meta.id)
    js.write_text(json.dumps({**raw, "ghost_version": GHOST_VERSION + 1}))
    with pytest.raises(GhostAlignmentError, match="version"):
        Ghost.load(d, ghost.meta.id)
    assert list_ghosts(tmp_path) == []  # other versions are not listed
    with pytest.raises(GhostAlignmentError, match="no ghost"):
        Ghost.load(d, "nope")


def test_ghost_validates_arrays(ghost: Ghost) -> None:
    fields = {
        c: getattr(ghost, c)
        for c in ("t", "s", "x", "y", "z", "speed", "throttle", "brake", "gear", "drs")
    }
    with pytest.raises(ValueError, match="strictly increasing"):
        Ghost(meta=ghost.meta, **{**fields, "t": np.zeros(len(ghost.t))})
    with pytest.raises(ValueError, match="non-decreasing"):
        Ghost(meta=ghost.meta, **{**fields, "s": ghost.s[::-1].copy()})
    with pytest.raises(ValueError, match="shape"):
        Ghost(meta=ghost.meta, **{**fields, "speed": np.zeros(3)})


def test_wrong_official_time_is_refused(world: GhostWorld, monkeypatch: pytest.MonkeyPatch) -> None:
    laps = pd.read_parquet(cache.laps_path(world.paths, world.key))
    laps.loc[(laps["Driver"] == DRIVER) & (laps["LapNumber"] == 2), "LapTime"] += 0.2
    monkeypatch.setattr(
        pd,
        "read_parquet",
        lambda p, *a, **k: laps if str(p).endswith("laps.parquet") else _real_read(p),
    )
    with pytest.raises(GhostAlignmentError, match="lap time off by"):
        extract_ghost(world.paths, world.key, world.asset, DRIVER, lap=2)


_real_read = pd.read_parquet


def test_lap_selection(world: GhostWorld) -> None:
    laps = pd.read_parquet(cache.laps_path(world.paths, world.key))
    fastest = select_lap(laps, DRIVER)
    assert int(fastest["LapNumber"]) in (2, 3) and bool(fastest["IsAccurate"])
    assert int(select_lap(laps, "4", lap=3)["LapNumber"]) == 3  # by car number
    lt = float(laps[(laps["Driver"] == DRIVER) & (laps["LapNumber"] == 3)]["LapTime"].iloc[0])
    assert int(select_lap(laps, DRIVER, lap_time_s=lt + 0.001)["LapNumber"]) == 3
    with pytest.raises(GhostAlignmentError, match="no laps"):
        select_lap(laps, "XYZ")
    with pytest.raises(GhostAlignmentError, match="no lap 9"):
        select_lap(laps, DRIVER, lap=9)
    one = laps[laps["Driver"] == DRIVER].copy()
    one["LapTime"] = np.nan
    with pytest.raises(GhostAlignmentError, match="no timed laps"):
        select_lap(one, DRIVER, lap_time_s=90.0)
    with pytest.raises(GhostAlignmentError, match="no accurate"):
        select_lap(one, DRIVER)
    with pytest.raises(GhostAlignmentError, match="no official lap time"):
        select_lap(one, DRIVER, lap=2)
    top = top_drivers(laps, 3)
    assert len(top) == 3 and len(set(top)) == 3


def test_merge_car_rules() -> None:
    car = pd.DataFrame(
        {
            "SessionTime": [0.0, 1.0, 2.0],
            "Speed": [10.0, 20.0, np.nan],
            "Throttle": [0.0, 1.0, 1.0],
            "Brake": pd.array([True, False, pd.NA], dtype="boolean"),
            "nGear": pd.array([3, 4, 5], dtype="Int64"),
            "DRS": pd.array([0, pd.NA, 12], dtype="Int64"),
        }
    )
    ch = merge_car(car, np.array([0.25, 0.75, 1.6]))
    np.testing.assert_allclose(ch["speed"], [12.5, 17.5, 20.0])  # linear, NaN skipped
    np.testing.assert_allclose(ch["throttle"], [0.25, 0.75, 1.0])
    assert ch["brake"].tolist() == [True, False, False]  # nearest; missing -> off
    assert ch["gear"].tolist() == [3, 4, 5]
    assert ch["drs"].tolist() == [0, -1, 12]  # missing -> -1
    with pytest.raises(GhostAlignmentError, match="cover"):
        merge_car(car, np.array([10.0]))


def test_context_and_missing_telemetry(world: GhostWorld) -> None:
    laps = pd.read_parquet(cache.laps_path(world.paths, world.key))
    row = laps[(laps["Driver"] == DRIVER) & (laps["LapNumber"] == 2)].iloc[0]
    pos, used = lap_with_context(
        world.paths,
        world.key,
        DRIVER,
        2,
        float(row["LapStartTime"]),
        float(row["LapEndTime"]),
        "pos",
    )
    assert used == ["D03/pos_lap001.parquet", "D03/pos_lap002.parquet", "D03/pos_lap003.parquet"]
    t = pos["SessionTime"]
    assert t.min() < row["LapStartTime"] - 4 and t.max() > row["LapEndTime"] + 4
    assert t.is_monotonic_increasing and t.is_unique
    with pytest.raises(GhostAlignmentError, match="rejected"):
        lap_with_context(world.paths, world.key, DRIVER, 9, 0.0, 1.0, "car")
    with pytest.raises(GhostAlignmentError, match="processed cache"):
        extract_ghost(world.paths, cache.SessionKey(2020, "x", "Q"), world.asset, DRIVER)


def test_position_check_catches_a_clock_fault(world: GhostWorld) -> None:
    """The ghost-vs-positions check is independent of speed: a 1 s position clock jump over
    a few seconds of the lap is refused, while speed is untouched."""
    laps = pd.read_parquet(cache.laps_path(world.paths, world.key))
    row = select_lap(laps, DRIVER, 2)
    t0, t1 = float(row["LapStartTime"]), float(row["LapEndTime"])
    pos, _ = lap_with_context(world.paths, world.key, DRIVER, 2, t0, t1, "pos")
    car, _ = lap_with_context(world.paths, world.key, DRIVER, 2, t0, t1, "car")
    t = pos["SessionTime"].to_numpy(dtype=np.float64).copy()
    xyz = pos[["X", "Y", "Z"]].to_numpy(dtype=np.float64)
    ct, cv = car["SessionTime"].to_numpy(dtype=np.float64), car["Speed"].to_numpy(dtype=np.float64)

    def rms(times: np.ndarray) -> float:
        al = align_lap(world.asset, LapPoints("x", times, xyz, t0, t1), ct, cv)
        return check_alignment(al, float(row["LapTime"])).position_rms_m

    clean = rms(t)
    mid = (t > t0 + 0.4 * (t1 - t0)) & (t < t0 + 0.4 * (t1 - t0) + 4.0)
    t[mid] += 1.0  # positions in this block carry timestamps 1 s late
    order_ok = np.all(np.diff(t) > 0)
    faulty = rms(t if order_ok else np.sort(t))
    print(f"ghost vs positions: clean {clean:.2f} m, clock fault {faulty:.2f} m")
    assert clean < POSITION_RMS_TOL_M < faulty
