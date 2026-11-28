from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from apex_zero.config.paths import Paths
from apex_zero.data.cache import SessionKey
from apex_zero.track.asset import TrackAsset
from apex_zero.track.reconstruct import reconstruct
from apex_zero.track.synthetic import (
    DEFAULT_DRIVERS,
    SyntheticSession,
    figure_eight_track,
    lap_points,
    make_session,
    synthetic_config,
)


@dataclass(frozen=True)
class GhostWorld:
    """A synthetic session in a processed cache, plus the track reconstructed from it."""

    paths: Paths
    session: SyntheticSession
    key: SessionKey
    asset: TrackAsset


@pytest.fixture(scope="session")
def world(tmp_path_factory: pytest.TempPathFactory) -> GhostWorld:
    root = Path(tmp_path_factory.mktemp("ghosts"))
    paths = Paths(root / "c", root / "p", root / "r")
    # figure-eight: exercises the self-crossing; 3 laps -> lap 2 has neighbours either side
    session = make_session(
        figure_eight_track(), np.random.default_rng(4), drivers=DEFAULT_DRIVERS, n_laps=3
    )
    meta = session.write(paths)
    asset = reconstruct(
        synthetic_config(session.track, refine_iterations=1), lap_points(session), [str(meta.key)]
    )
    return GhostWorld(paths=paths, session=session, key=meta.key, asset=asset)
