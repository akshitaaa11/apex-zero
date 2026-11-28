"""The synthetic session generator must itself be right, since later phases test against it."""

from __future__ import annotations

import numpy as np
import pytest

from apex_zero.config.paths import Paths
from apex_zero.data import cache
from apex_zero.data.schemas import CAR, LAPS, POSITION, validate_frame
from apex_zero.track.synthetic import ellipse_track, figure_eight_track, make_session


def test_ellipse_length_matches_ramanujan() -> None:
    a, b = 600.0, 300.0
    h = ((a - b) / (a + b)) ** 2
    planar = np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))
    tr = ellipse_track(a, b, z_amp_m=0.0)
    assert tr.length_m == pytest.approx(planar, rel=1e-4)
    assert np.allclose(np.diff(tr.s), 1.0)


def test_figure_eight_crosses_itself_at_different_heights() -> None:
    tr = figure_eight_track(scale_m=500.0, bridge_m=8.0)
    near_origin = np.hypot(tr.xyz[:, 0], tr.xyz[:, 1]) < 2.0
    z = tr.xyz[near_origin, 2]
    assert z.min() == pytest.approx(-8.0, abs=0.1)
    assert z.max() == pytest.approx(8.0, abs=0.1)


def test_session_is_deterministic_and_in_si_contracts() -> None:
    tr = ellipse_track()
    a = make_session(tr, np.random.default_rng(3), n_laps=2)
    b = make_session(tr, np.random.default_rng(3), n_laps=2)
    assert a.laps.equals(b.laps)
    assert a.pos["1"].equals(b.pos["1"])
    assert set(a.pos) == {"1", "2", "3"}
    assert validate_frame(a.laps, LAPS) == []
    assert validate_frame(a.pos["1"], POSITION) == []
    assert validate_frame(a.car["1"], CAR) == []
    dt = np.diff(a.pos["1"]["SessionTime"].to_numpy())
    assert 0.2 < dt.mean() < 0.3  # ~4 Hz
    assert (dt > 0).all()
    assert np.allclose(a.pos["1"]["X"], np.round(a.pos["1"]["X"], 1))  # 0.1 m quantisation


def test_positions_follow_the_track_within_width() -> None:
    tr = figure_eight_track()
    sess = make_session(tr, np.random.default_rng(5), n_laps=1, pos_noise_m=0.0)
    xy = sess.pos["2"][["X", "Y"]].to_numpy()
    d = np.min(np.linalg.norm(xy[:, None, :] - tr.xyz[None, ::2, :2], axis=2), axis=1)
    assert d.max() < tr.half_width_m + 1.0


def test_lap_times_and_ground_truth() -> None:
    sess = make_session(ellipse_track(), np.random.default_rng(1), n_laps=3)
    aaa = sess.laps[sess.laps["Driver"] == "AAA"]
    np.testing.assert_allclose(aaa["LapTime"], sess.lap_times_s["AAA"])
    assert aaa["IsAccurate"].tolist() == [False, True, True]
    lap2 = aaa.iloc[1]
    s0, s1 = sess.true_s("AAA", np.array([lap2["LapStartTime"], lap2["LapEndTime"]]))
    assert s0 == pytest.approx(sess.track.length_m, abs=1e-6)  # lap 2 starts after one lap
    assert s1 - s0 == pytest.approx(sess.track.length_m, abs=1e-6)


def test_write_to_processed_cache(tmp_path: object) -> None:
    from pathlib import Path

    root = Path(str(tmp_path))
    paths = Paths(root / "c", root / "p", root / "r")
    sess = make_session(ellipse_track(), np.random.default_rng(1), n_laps=2)
    meta = sess.write(paths)
    assert meta.source == "synthetic" and meta.n_laps == 6
    assert cache.is_complete(paths, meta.key)
    assert cache.alias_lookup(paths, "synthetic", 2024, sess.event_name, "Q") == meta.key
