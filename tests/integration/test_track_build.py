"""Real-track builds (P2.11 and the ADR 0004 follow-up; slow + network).

``uv run pytest -m "slow and network" tests/integration/test_track_build.py -s``. Fetches 2024
qualifying from OpenF1 and the TUMFTM edges (both cached after the first run) into the
configured cache, builds into a temporary processed dir, and checks:

- the asset against the official circuit length (±0.5 %: currently **fails** by design of the
  data, ~-0.5 %, see docs/data.md; the check is kept failing until resolved),
- each driver's fastest lap against the boundaries (≥ 99 %),
- the registration scale against the TUMFTM centerline (~1.000: the unit constant is right),
- that the measured edges cover the lap.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from apex_zero.config.paths import Paths, resolve_paths
from apex_zero.data.openf1_loader import fetch_openf1_session
from apex_zero.track.asset import TrackAsset
from apex_zero.track.mesh import export_glb
from apex_zero.track.reconstruct import build_track, load_track_config, resolve_sessions

pytestmark = [pytest.mark.slow, pytest.mark.network]

REPO = Path(__file__).resolve().parents[2]


def build(name: str, tmp_path: Path) -> tuple[TrackAsset, float]:
    cfg = load_track_config(REPO / f"configs/tracks/{name}.yaml")
    real = resolve_paths()
    paths = Paths(
        cache_dir=real.cache_dir, processed_dir=tmp_path / "processed", runs_dir=tmp_path / "runs"
    )
    ref = cfg.sessions.reference
    fetch_openf1_session(ref.year, ref.event, ref.session, paths=paths)
    t0 = time.perf_counter()
    asset = build_track(cfg, resolve_sessions(paths, cfg.sessions.all), paths)
    export_glb(asset, tmp_path / "track.glb")
    seconds = time.perf_counter() - t0
    r = asset.report
    print(
        f"{name}: {asset.length:.1f} m vs {cfg.official_length_m} m "
        f"({r['length_error_pct']:+.3f} %), inside {r['fastest_laps_inside_frac']:.4f}, "
        f"width {r['width_source']} (matched {r.get('edges_matched_frac')}), "
        f"scale {r.get('registration_scale')}, build+glb {seconds:.1f} s"
    )
    return asset, seconds


@pytest.mark.parametrize("name", ["suzuka", "monza"])
def test_measured_edges_and_scale(tmp_path: Path, name: str) -> None:
    asset, seconds = build(name, tmp_path)
    r = asset.report
    assert seconds < 60.0
    assert float(r["fastest_laps_inside_frac"]) >= 0.99  # type: ignore[arg-type]
    assert abs(float(r["registration_scale"]) - 1.0) < 0.002  # type: ignore[arg-type]
    assert float(r["edges_matched_frac"]) > 0.95  # type: ignore[arg-type]


def test_suzuka_length_against_official(tmp_path: Path) -> None:
    asset, _ = build("suzuka", tmp_path)
    assert abs(float(asset.report["length_error_pct"])) <= 0.5  # type: ignore[arg-type]
