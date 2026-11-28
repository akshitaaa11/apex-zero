"""Live Ergast mirror (``uv run pytest -m network tests/network/test_results.py``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from apex_zero.data.results import ResultsClient

pytestmark = pytest.mark.network


def test_2019_suzuka_pole(tmp_path: Path) -> None:
    with ResultsClient(tmp_path) as client:
        q = client.qualifying(2019, "suzuka")
    assert (q[0].driver, q[0].time_s) == ("VET", pytest.approx(87.064))
    assert len(q) == 20
