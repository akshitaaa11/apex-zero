from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest

from apex_zero.data.tumftm import TUMFTM_COMMIT, fetch_tumftm_track, parse_tumftm_csv, tumftm_url
from apex_zero.errors import DataUnavailableError


def csv_text(n: int = 60, width: float = 5.0) -> str:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rows = [f"{100 * np.cos(a):.3f},{50 * np.sin(a):.3f},{width:.3f},{width + 0.5:.3f}" for a in t]
    return "# x_m,y_m,w_tr_right_m,w_tr_left_m\n" + "\n".join(rows) + "\n"


def test_parse() -> None:
    xy, wr, wl = parse_tumftm_csv(csv_text())
    assert xy.shape == (60, 2) and wr[0] == 5.0 and wl[0] == 5.5
    for bad, match in [
        ("1,2,3\n" * 60, "4 columns"),
        (csv_text(10), "only 10"),
        (csv_text().replace("5.000", "-1.000", 1), "non-positive"),
        (csv_text().replace("5.000", "nan", 1), "non-finite"),
        ("a,b,c,d\n", "parse"),
    ]:
        with pytest.raises(DataUnavailableError, match=match):
            parse_tumftm_csv(bad)


def test_url_is_pinned() -> None:
    assert tumftm_url("Suzuka") == (
        f"https://raw.githubusercontent.com/TUMFTM/racetrack-database/{TUMFTM_COMMIT}"
        "/tracks/Suzuka.csv"
    )


def test_fetch_caches_and_validates(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        name = request.url.path.rsplit("/", 1)[-1]
        if name == "Nowhere.csv":
            return httpx.Response(404)
        if name == "Broken.csv":
            return httpx.Response(200, text="garbage")
        if name == "Down.csv":
            return httpx.Response(503)
        return httpx.Response(200, text=csv_text())

    transport = httpx.MockTransport(handler)
    first = fetch_tumftm_track("Suzuka", tmp_path, transport=transport)
    again = fetch_tumftm_track("Suzuka", tmp_path, transport=transport)
    assert len(calls) == 1  # second load comes from the cache
    assert first.sha256 == again.sha256 and first.url == tumftm_url("Suzuka")
    assert (tmp_path / "tumftm" / TUMFTM_COMMIT / "Suzuka.csv").is_file()
    with pytest.raises(DataUnavailableError, match="no track 'Nowhere'"):
        fetch_tumftm_track("Nowhere", tmp_path, transport=transport)
    with pytest.raises(DataUnavailableError, match="parse"):
        fetch_tumftm_track("Broken", tmp_path, transport=transport)
    assert not (tmp_path / "tumftm" / TUMFTM_COMMIT / "Broken.csv").exists()
    with pytest.raises(DataUnavailableError, match="HTTP 503"):
        fetch_tumftm_track("Down", tmp_path, transport=transport)

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    with pytest.raises(DataUnavailableError, match="offline"):
        fetch_tumftm_track("Monza", tmp_path, transport=httpx.MockTransport(boom))
