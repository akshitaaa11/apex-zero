"""Real-track builds (P2.11 and the ADR 0004 follow-up; slow + network).

``uv run pytest -m "slow and network" tests/integration/test_track_build.py -s``. Fetches 2024
qualifying from OpenF1 and the TUMFTM edges (both cached after the first run) into the
configured cache, builds into a temporary processed dir, and checks:

- the length (asset v2: the reference is the midpoint of the measured edges): within 0.5 % of
  the official length, and within 0.2 % of the TUM centerline length (measured +0.035 % /
  1.0006 Suzuka, -0.056 % / 0.9999 Monza). The feed's own line stays recorded:
  ``feed_line_length_m`` / length must be 0.993-0.997 (racing-line-like, docs/data.md),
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


@pytest.mark.parametrize("name", ["suzuka", "monza"])
def test_length_offset_against_measured_centerline(tmp_path: Path, name: str) -> None:
    asset, _ = build(name, tmp_path)
    r = asset.report
    assert r["reference_line"] == "edges_midline"
    assert abs(float(r["length_error_pct"])) <= 0.5  # type: ignore[arg-type]
    assert abs(float(r["line_to_edges_centre_length_ratio"]) - 1.0) <= 0.002  # type: ignore[arg-type]
    feed_ratio = float(r["feed_line_length_m"]) / asset.length  # type: ignore[arg-type]
    assert 0.993 <= feed_ratio <= 0.997
