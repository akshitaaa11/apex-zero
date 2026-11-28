"""Live TUMFTM download at the pinned commit (``uv run pytest -m network tests/network``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from apex_zero.data.tumftm import fetch_tumftm_track

pytestmark = pytest.mark.network

#: sha256 of the files at TUMFTM_COMMIT, recorded 2026-11-28.
PINNED = {
    "Monza": "4b5993986e67950df1b89efa03a4df02127f07b7213985917f0bad27ad3d48b6",
    "Suzuka": "b4d3e325edd1e85e4e73765a80f7203b741e6dff5cceec4260390716c10eee67",
}


@pytest.mark.parametrize("name", sorted(PINNED))
def test_pinned_files(tmp_path: Path, name: str) -> None:
    track = fetch_tumftm_track(name, tmp_path)
    assert track.sha256 == PINNED[name]
    assert len(track.xy) > 1000 and (track.w_left + track.w_right).min() > 7.0
