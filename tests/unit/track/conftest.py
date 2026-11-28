from __future__ import annotations

import numpy as np
import pytest

from apex_zero.track.centerline import LapPoints
from apex_zero.track.synthetic import (
    DEFAULT_DRIVERS,
    SyntheticTrack,
    ellipse_track,
    figure_eight_track,
    lap_points,
    make_session,
    synthetic_config,
)

DRIVERS = DEFAULT_DRIVERS
laps_of = lap_points

__all__ = ["DRIVERS", "laps_of", "synthetic_config"]


@pytest.fixture(scope="session")
def ellipse() -> SyntheticTrack:
    return ellipse_track()


@pytest.fixture(scope="session")
def figure8() -> SyntheticTrack:
    return figure_eight_track()


@pytest.fixture(scope="session")
def ellipse_laps(ellipse: SyntheticTrack) -> list[LapPoints]:
    return laps_of(make_session(ellipse, np.random.default_rng(1), drivers=DRIVERS, n_laps=3))


@pytest.fixture(scope="session")
def figure8_laps(figure8: SyntheticTrack) -> list[LapPoints]:
    return laps_of(make_session(figure8, np.random.default_rng(1), drivers=DRIVERS, n_laps=3))
