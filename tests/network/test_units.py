"""P1.4: pin position units and axes against official circuit lengths (live data).

For each circuit, the fastest lap's raw position samples inside the lap window, joined into a
closed polyline and multiplied by the unit factor, must be within 2 % of the official length.
At ~4 Hz the polyline cuts corners, so it reads slightly short; 2 % covers that.

Run with ``uv run pytest -m network tests/network/test_units.py``. OpenF1 only (2023+, ADR
0005). The independent check against measured TUMFTM centerlines is in
``tests/integration/test_track_build.py``.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from apex_zero.config.paths import resolve_paths
from apex_zero.data.cache import openf1_cache_dir
from apex_zero.data.openf1_client import OpenF1Client, Record
from apex_zero.utils.units import OPENF1_POS_TO_M

pytestmark = pytest.mark.network

#: (id, year, event query, official lap length [m] as published by F1/FIA).
CIRCUITS = [
    pytest.param(2024, "Suzuka", 5807.0, id="suzuka"),
    pytest.param(2024, "Monza", 5793.0, id="monza"),
]
TOLERANCE = 0.02


def closed_length(xy: np.ndarray) -> float:
    closed = np.vstack([xy, xy[:1]])
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def openf1_fastest_lap(client: OpenF1Client, year: int, event: str) -> tuple[Record, list[Record]]:
    sess = client.find_session(year, event, "Q")
    laps = [r for r in client.laps(sess.session_key) if isinstance(r["lap_duration"], float)]
    lap = min(laps, key=lambda r: float(r["lap_duration"]))  # type: ignore[arg-type]
    start = datetime.fromisoformat(str(lap["date_start"]))
    end = start + timedelta(seconds=float(lap["lap_duration"]))  # type: ignore[arg-type]
    loc = client.location(
        sess.session_key,
        int(lap["driver_number"]),  # type: ignore[arg-type]
        start.isoformat(),
        end.isoformat(),
    )
    return lap, loc


@pytest.mark.parametrize(("year", "event", "official_m"), CIRCUITS)
def test_openf1_position_units(year: int, event: str, official_m: float) -> None:
    with OpenF1Client(openf1_cache_dir(resolve_paths())) as client:
        lap, loc = openf1_fastest_lap(client, year, event)
    xy = np.array([[p["x"], p["y"]] for p in loc], dtype=np.float64) * OPENF1_POS_TO_M
    length = closed_length(xy)
    print(
        f"OpenF1 {event} {year}: driver {lap['driver_number']} {lap['lap_duration']} s, "
        f"{len(loc)} samples, polyline {length:.1f} m vs official {official_m:.0f} m "
        f"({length / official_m - 1:+.2%})"
    )
    assert abs(length / official_m - 1) < TOLERANCE
