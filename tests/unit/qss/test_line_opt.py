"""Min-curvature line (P5.2)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import lsq_linear

from apex_zero.qss.line_opt import box_qp, menger_curvature, min_curvature_line
from apex_zero.track.asset import TrackAsset
from tests.unit.qss.conftest import circle_asset


def test_box_qp_matches_lsq_linear() -> None:
    rng = np.random.default_rng(3)
    a = sparse.random(60, 40, density=0.3, random_state=4) + sparse.eye(60, 40)
    b = rng.normal(size=60)
    lo, hi = np.full(40, -0.3), np.full(40, 0.2)
    ref = lsq_linear(a.toarray(), b, bounds=(lo, hi), method="bvls").x
    x = box_qp((a.T @ a).tocsr(), -(a.T @ b), lo, hi)
    np.testing.assert_allclose(x, ref, atol=1e-6)


def test_menger_curvature_of_a_circle() -> None:
    a = np.linspace(0, 2 * np.pi, 500, endpoint=False)
    k = menger_curvature(50.0 * np.column_stack([np.cos(a), np.sin(a)]))
    np.testing.assert_allclose(k, 1 / 50.0, rtol=1e-3)


def test_circle_line_takes_the_outside() -> None:
    """On a left-hand circle the least-curved path is the outermost one (n = -w_right + m)."""
    asset = circle_asset(100.0, half_width=5.0)
    line = min_curvature_line(asset, margin_m=1.0)
    np.testing.assert_allclose(line.n, -4.0, atol=0.05)
    assert np.median(line.kappa) == pytest.approx(1 / 104.0, rel=0.01)


def test_blob_line_within_edges_and_straighter(blob_asset: TrackAsset) -> None:
    line = min_curvature_line(blob_asset, step_m=10.0, margin_m=0.5)
    wl, wr = blob_asset.at("w_left", line.s_ref), blob_asset.at("w_right", line.s_ref)
    assert np.all(line.n <= wl - 0.5 + 0.05) and np.all(line.n >= -wr + 0.5 - 0.05)
    centre = np.sum(blob_asset.kappa**2) * blob_asset.ds
    assert np.sum(line.kappa**2) * (line.length / len(line.s_path)) < centre
    assert np.all(np.diff(line.s_path) > 0)
