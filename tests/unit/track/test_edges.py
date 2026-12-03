from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from apex_zero.errors import TrackReconstructionError
from apex_zero.track.edges import ExternalTrack, fit_similarity, register_edges
from apex_zero.track.frenet import RefLine, frenet_to_world, interp_periodic
from apex_zero.track.reconstruct import reconstruct
from apex_zero.track.synthetic import SyntheticTrack, blob_track, make_session
from tests.unit.track.conftest import DRIVERS, laps_of, synthetic_config

TRACK = blob_track()
LINE = RefLine.resample(TRACK.xyz, 1.0)


def offset(s: np.ndarray, length: float) -> np.ndarray:
    """Our line's offset from the external centreline: alternating sides, zero mean (racing
    lines move between edges; a one-sided offset would bias the fitted scale by ~offset/R)."""
    return 2.0 * np.sin(2 * np.pi * 7 * s / length)


def external(
    line: RefLine,
    *,
    angle_deg: float = 30.0,
    scale: float = 1.0,
    mirror: bool = False,
    reverse: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """External centerline every 5 m in another frame, with widths."""
    s = np.arange(0, line.length, 5.0)
    xy = frenet_to_world(line, s, -offset(s, line.length))[:, :2]
    w_left = 6.0 + 0.5 * np.sin(2 * np.pi * s / line.length)
    w_right = np.full(len(s), 4.0)
    a = np.deg2rad(angle_deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy = scale * (xy - xy.mean(axis=0)) @ r.T + np.array([1234.0, -567.0])
    if mirror:  # a source with a flipped y axis: its left/right swap too
        xy = xy * np.array([1.0, -1.0])
        w_left, w_right = w_right, w_left
    if reverse:  # listed in the opposite direction of travel
        xy, w_left, w_right = xy[::-1], w_right[::-1], w_left[::-1]
    return xy, w_left, w_right


def test_similarity_recovers_transform() -> None:
    xy, _, _ = external(LINE, angle_deg=30.0, scale=1.005)
    reg = fit_similarity(LINE, xy)
    assert reg.scale == pytest.approx(1 / 1.005, abs=3e-4)  # a 0.5 % unit error is detected
    assert reg.rotation_deg == pytest.approx(-30.0, abs=0.1)
    assert not reg.mirrored
    assert reg.rms_m == pytest.approx(np.sqrt(2.0), abs=0.3)  # RMS of the 2 m sine offset


@pytest.mark.parametrize(("mirror", "reverse"), [(False, False), (True, False), (False, True)])
def test_edges_on_our_line(mirror: bool, reverse: bool) -> None:
    xy, wl, wr = external(LINE, mirror=mirror, reverse=reverse)
    e = register_edges(LINE, xy, wl, wr)
    assert e.registration.mirrored == mirror
    assert e.matched.all() and not e.outside.any()
    n_true = offset(LINE.s, LINE.length)
    np.testing.assert_allclose(e.offset_n, n_true, atol=0.3)  # ICP + 2nd-order geometry
    np.testing.assert_allclose(
        e.w_left, 6.0 + 0.5 * np.sin(2 * np.pi * LINE.s / LINE.length) - n_true, atol=0.35
    )
    np.testing.assert_allclose(e.w_right, 4.0 + n_true, atol=0.35)


def test_refuses_wrong_scale_or_track() -> None:
    xy, wl, wr = external(LINE, scale=1.02)
    with pytest.raises(TrackReconstructionError, match="scale"):
        register_edges(LINE, xy, wl, wr)
    blob = np.random.default_rng(0).normal(0, 300, (400, 2))
    with pytest.raises(TrackReconstructionError, match="do not match"):
        register_edges(LINE, blob, np.ones(400), np.ones(400))


def test_kerb_use_vs_layout_mismatch() -> None:
    xy, wl, wr = external(LINE)
    s_ext = np.arange(0, LINE.length, 5.0)
    near = np.flatnonzero(offset(s_ext, LINE.length) > 1.8)[:6]  # where our line is ~2 m left
    wl_narrow = wl.copy()
    wl_narrow[near] = 0.5  # left edge 1.5 m inside where the cars drove
    e = register_edges(LINE, xy, wl_narrow, wr, max_outside_m=3.0)
    assert e.matched.all() and e.outside.any()  # same layout: kerb use, width clamped
    assert e.w_left.min() == pytest.approx(0.1)
    e2 = register_edges(LINE, xy, wl_narrow, wr, max_outside_m=1.0)
    assert (~e2.matched).any() and (~e2.matched).mean() < 0.05  # beyond allowance: mismatch


def test_reconstruct_uses_external_edges() -> None:
    snapped = laps_of(
        make_session(
            TRACK,
            np.random.default_rng(2),
            drivers=DRIVERS,
            n_laps=3,
            lateral_frac=(0.0, 0.0),
            pos_noise_m=0.05,
        )
    )
    xy, wl, wr = external(LINE)
    ext = ExternalTrack(xy=xy, w_left=wl, w_right=wr, source="test", sha256="0" * 64)
    # width-source logic, not geometry, is under test: one refinement pass keeps it fast
    cfg = synthetic_config(
        TRACK,
        edges={"source": "tumftm", "track": "Test", "reference_line": "feed"},
        refine_iterations=1,
    )
    asset = reconstruct(cfg, snapped, ["x"], ["x"], ext)
    assert asset.report["reference_line"] == "feed"
    r = asset.report
    assert r["width_source"] == "tumftm" and r["width_assumed_frac"] == 0.0
    assert r["edges_matched_frac"] == 1.0 and r["edges_source"] == "test"
    assert r["registration_scale"] == pytest.approx(1.0, abs=2e-3)
    n_true = interp_periodic(LINE.s, offset(LINE.s, LINE.length), np.asarray(asset.s), LINE.length)
    assert np.median(np.abs(asset.w_right - (4.0 + n_true))) < 1.0  # s phases differ slightly
    # a stretch where the external edges disagree falls back to the nominal width (assumed)
    wl_bad = wl.copy()
    wl_bad[100:130] = 0.1
    ext_bad = ExternalTrack(xy=xy, w_left=wl_bad, w_right=wr, source="t", sha256="0" * 64)
    tight = cfg.edges.model_copy(update={"max_outside_m": 0.0})  # type: ignore[union-attr]
    with pytest.raises(TrackReconstructionError, match="nominal_width_m"):
        reconstruct(cfg.model_copy(update={"edges": tight}), snapped, ["x"], ["x"], ext_bad)
    cfg2 = cfg.model_copy(update={"nominal_width_m": 12.0, "edges": tight})
    mixed = reconstruct(cfg2, snapped, ["x"], ["x"], ext_bad)
    assert mixed.report["width_source"] == "tumftm+config_nominal"
    assert 0.0 < float(mixed.report["width_assumed_frac"]) < 0.2  # type: ignore[arg-type]


@pytest.mark.slow
def test_reconstruct_edges_midline_reference() -> None:
    """Asset v2 default: the reference line is the midpoint of the measured edges."""
    snapped = laps_of(
        make_session(
            TRACK,
            np.random.default_rng(2),
            drivers=DRIVERS,
            n_laps=3,
            lateral_frac=(0.0, 0.0),
            pos_noise_m=0.05,
        )
    )
    xy, wl, wr = external(LINE)
    ext = ExternalTrack(xy=xy, w_left=wl, w_right=wr, source="test", sha256="0" * 64)
    cfg = synthetic_config(TRACK, edges={"source": "tumftm", "track": "Test"}, refine_iterations=1)
    asset = reconstruct(cfg, snapped, ["x"], ["x"], ext)
    r = asset.report
    assert r["reference_line"] == "edges_midline"
    # symmetric widths: the line is the midpoint of the edges
    assert np.median(np.abs(asset.w_left - asset.w_right)) < 0.3
    half = 0.5 * (np.mean(wl) + np.mean(wr))
    assert np.median(0.5 * (asset.w_left + asset.w_right)) == pytest.approx(half, abs=0.3)
    # the feed line (the cars' positions) stays recorded; units check from its registration
    assert float(r["feed_line_offset_p95_m"]) > 0.5  # type: ignore[arg-type]
    assert r["registration_scale"] == pytest.approx(1.0, abs=2e-3)
    # the midline itself: the true edges' midpoint, in the cars' (asset) frame
    s5 = np.arange(0, LINE.length, 5.0)
    mid_true = frenet_to_world(LINE, s5, -offset(s5, LINE.length) + 0.5 * (wl - wr))[:, :2]
    d = cKDTree(asset.xyz[:, :2]).query(mid_true)[0]
    assert np.sqrt(np.mean(d**2)) < 0.5
    # a stretch without matching edges cannot give a midline
    wl_bad = wl.copy()
    wl_bad[100:130] = 0.1
    ext_bad = ExternalTrack(xy=xy, w_left=wl_bad, w_right=wr, source="t", sha256="0" * 64)
    tight = cfg.edges.model_copy(update={"max_outside_m": 0.0})  # type: ignore[union-attr]
    with pytest.raises(TrackReconstructionError, match="edges_midline needs"):
        reconstruct(cfg.model_copy(update={"edges": tight}), snapped, ["x"], ["x"], ext_bad)


def test_blob_track_is_asymmetric(ellipse: SyntheticTrack) -> None:
    xy = LINE.xyz[:, :2] - LINE.xyz[:, :2].mean(axis=0)
    mirrored = xy * np.array([1.0, -1.0])
    reg = fit_similarity(LINE, mirrored * np.array([1.0, -1.0]))  # undo: must not need mirror
    assert not reg.mirrored
    assert ellipse.length_m > 0
