from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from apex_zero.errors import GhostAlignmentError
from apex_zero.ghosts.align import (
    AlignmentChecks,
    _crossing,
    check_alignment,
    fuse_speed,
    isotonic,
)


@settings(max_examples=100, deadline=None)
@given(st.lists(st.floats(-1e3, 1e3, allow_nan=False), min_size=1, max_size=60))
def test_isotonic_properties(values: list[float]) -> None:
    y = np.array(values)
    fit = isotonic(y)
    assert fit.shape == y.shape
    assert np.all(np.diff(fit) >= -1e-9)  # non-decreasing
    assert fit.sum() == pytest.approx(y.sum(), abs=1e-6)  # PAVA preserves the mean
    if np.all(np.diff(y) >= 0):
        np.testing.assert_array_equal(fit, y)  # monotone input is untouched


def test_isotonic_pools_violators() -> None:
    np.testing.assert_allclose(isotonic(np.array([1.0, 3.0, 2.0, 4.0])), [1.0, 2.5, 2.5, 4.0])


def test_fusion_removes_timestamp_jitter() -> None:
    """Positions with 0.08 s timestamp jitter, clean speed: the fusion recovers s(t)."""
    rng = np.random.default_rng(0)
    t_true = np.arange(0.0, 60.0, 0.25)
    s_of = lambda t: 60 * t - 100 * np.cos(t / 5) + 100  # noqa: E731  (integral of v)
    jitter = rng.normal(0, 0.08, len(t_true))
    s_obs = s_of(t_true)  # the position is right ...
    t_obs = np.sort(t_true + jitter)  # ... its timestamp is not
    car_t = np.arange(0.0, 60.0, 0.24)
    car_v = 60 + 20 * np.sin(car_t / 5)
    grid, s_f, v_f = fuse_speed(t_obs, isotonic(s_obs), car_t, car_v, 3.0)
    inner = (grid > 5) & (grid < 55)
    err = s_f[inner] - s_of(grid[inner])
    raw = np.interp(grid[inner], t_obs, isotonic(s_obs)) - s_of(grid[inner])
    assert np.sqrt(np.mean(err**2)) < 0.4 * np.sqrt(np.mean(raw**2))
    assert np.sqrt(np.mean(err**2)) < 1.5  # metres
    assert np.all(np.diff(s_f) >= 0)
    np.testing.assert_allclose(v_f[inner], 60 + 20 * np.sin(grid[inner] / 5), atol=2.0)


def test_fusion_needs_data() -> None:
    t = np.arange(10.0)
    with pytest.raises(GhostAlignmentError, match="too few"):
        fuse_speed(t[:3], t[:3], t, t, 3.0)
    with pytest.raises(GhostAlignmentError, match="overlap"):
        fuse_speed(t, t, t + 100, t, 3.0)


def test_crossing() -> None:
    t = np.array([0.0, 1.0, 2.0])
    s = np.array([-5.0, 5.0, 15.0])
    assert _crossing(t, s, 0.0) == pytest.approx(0.5)
    assert _crossing(t, np.array([-5.0, 0.0, 15.0]), 0.0) == pytest.approx(1.0)
    with pytest.raises(GhostAlignmentError, match="outside"):
        _crossing(t, s, 100.0)


def test_check_messages() -> None:
    ok = AlignmentChecks(0.01, 1.0, 3.1)
    assert ok.failures == []
    bad = AlignmentChecks(-0.09, 0.95, 7.5)
    msgs = " ".join(bad.failures)
    assert "-0.090 s" in msgs and "±0.075 s" in msgs and "95.0%" in msgs and "7.50 m" in msgs
    assert AlignmentChecks(0.0, 1.0, float("nan")).failures  # NaN never passes
    assert check_alignment.__doc__
