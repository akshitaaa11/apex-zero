"""Phase 3 gate on real data (slow + network): the 2024 Suzuka Q top 5 must validate.

``uv run pytest -m "slow and network" tests/integration/test_ghosts.py -s``. Builds Suzuka (as in
``test_track_build.py``) into a temporary processed dir from cached OpenF1 data, then extracts the
five fastest drivers' fastest laps. Every ghost must pass P3.4 (lap time within 0.075 s of the
official time, >= 99 % inside bounds, ghost vs raw positions within 5 m RMS).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from apex_zero.config.paths import Paths, resolve_paths
from apex_zero.data import cache
from apex_zero.data.openf1_loader import fetch_openf1_session
from apex_zero.errors import GhostAlignmentError
from apex_zero.ghosts.extract import extract_ghost, top_drivers
from apex_zero.track.reconstruct import build_track, load_track_config, resolve_sessions

pytestmark = [pytest.mark.slow, pytest.mark.network]

REPO = Path(__file__).resolve().parents[2]


def test_suzuka_top5_ghosts_validate(tmp_path: Path) -> None:
    cfg = load_track_config(REPO / "configs/tracks/suzuka.yaml")
    real = resolve_paths()
    paths = Paths(cache_dir=real.cache_dir, processed_dir=tmp_path / "p", runs_dir=tmp_path / "r")
    ref = cfg.sessions.reference
    meta = fetch_openf1_session(ref.year, ref.event, ref.session, paths=paths).meta
    asset = build_track(cfg, resolve_sessions(paths, cfg.sessions.all), paths)
    laps = pd.read_parquet(cache.laps_path(paths, meta.key))
    failures = []
    for d in top_drivers(laps, 5):
        try:
            g = extract_ghost(paths, meta.key, asset, d)
            print(
                f"{g.meta.id}: {g.meta.lap_time_error_s:+.3f} s, "
                f"vs positions {g.meta.position_rms_m:.2f} m"
            )
        except GhostAlignmentError as exc:
            print(f"{d}: {exc}")
            failures.append(str(exc))
    assert failures == []
