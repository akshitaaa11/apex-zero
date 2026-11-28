from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from apex_zero.data.results import ResultsClient, parse_lap_time
from apex_zero.errors import DataUnavailableError


def driver(code: str) -> dict[str, str]:
    return {"driverId": code.lower(), "code": code, "familyName": code.title()}


QUALI = {"MRData": {"RaceTable": {"Races": [{
    "season": "2019", "round": "17", "raceName": "Japanese Grand Prix",
    "QualifyingResults": [
        {"position": "1", "Driver": driver("VET"), "Constructor": {"name": "Ferrari"},
         "Q1": "1:28.988", "Q2": "1:28.174", "Q3": "1:27.064"},
        {"position": "20", "Driver": driver("KUB"), "Constructor": {"name": "Williams"},
         "Q1": ""},
    ]}]}}}
RACE = {"MRData": {"RaceTable": {"Races": [{
    "season": "2019", "round": "17", "raceName": "Japanese Grand Prix",
    "Results": [
        {"position": "1", "Driver": driver("BOT"), "Constructor": {"name": "Mercedes"},
         "FastestLap": {"Time": {"time": "1:31.862"}}},
        {"position": "20", "Driver": driver("GIO"), "Constructor": {"name": "Alfa Romeo"}},
    ]}]}}}
EMPTY = {"MRData": {"RaceTable": {"Races": []}}}


def test_parse_lap_time() -> None:
    assert parse_lap_time("1:27.064") == pytest.approx(87.064)
    assert parse_lap_time("58.1") == pytest.approx(58.1)
    assert parse_lap_time(" 1:01.05 ") == pytest.approx(61.05)
    with pytest.raises(ValueError):
        parse_lap_time("DNF")


def make(tmp_path: Path, responses: dict[str, Any], failures: list[int] | None = None,
         sleeps: list[float] | None = None) -> tuple[ResultsClient, list[str]]:
    seen: list[str] = []
    fails = list(failures or [])

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if fails:
            return httpx.Response(fails.pop(0))
        for key, body in responses.items():
            if request.url.path.endswith(key):
                return httpx.Response(200, json=body)
        return httpx.Response(200, json=EMPTY)

    return ResultsClient(tmp_path, transport=httpx.MockTransport(handler),
                         sleep=(sleeps.append if sleeps is not None else lambda s: None)), seen


def test_qualifying_and_race(tmp_path: Path) -> None:
    client, seen = make(tmp_path, {"suzuka/qualifying.json": QUALI, "suzuka/results.json": RACE})
    q = client.qualifying(2019, "suzuka")
    assert (q[0].driver, q[0].time_s, q[0].position, q[0].round_number) == ("VET", 87.064, 1, 17)
    assert q[1].time_s is None and q[0].session == "Q"
    r = client.race_fastest_laps(2019, "suzuka")
    assert r[0].time_s == pytest.approx(91.862) and r[1].time_s is None
    assert seen == ["/ergast/f1/2019/circuits/suzuka/qualifying.json",
                    "/ergast/f1/2019/circuits/suzuka/results.json"]
    client2, seen2 = make(tmp_path, {})
    assert client2.qualifying(2019, "suzuka") == q  # from the disk cache
    assert seen2 == [] and client2.network_calls == 0
    client.close()
    with client2 as c:
        assert c is client2


def test_errors_and_retries(tmp_path: Path) -> None:
    client, _ = make(tmp_path, {})
    with pytest.raises(DataUnavailableError, match="no 2019 race"):
        client.qualifying(2019, "nowhere")
    sleeps: list[float] = []
    flaky, seen = make(tmp_path / "b", {"monza/qualifying.json": QUALI}, [503, 429], sleeps)
    assert flaky.qualifying(2019, "monza")[0].driver == "VET"
    assert len(seen) == 3 and [s for s in sleeps if s >= 1.0] == [1.0, 2.0]  # backoff waits
    bad, _ = make(tmp_path / "c", {}, [404])
    with pytest.raises(DataUnavailableError, match="HTTP 404"):
        bad.qualifying(2019, "spa")
    down, _ = make(tmp_path / "d", {}, [500] * 4)
    with pytest.raises(DataUnavailableError, match="after 4 tries"):
        down.qualifying(2019, "spa")
    odd, _ = make(tmp_path / "e", {"x/qualifying.json": {"nope": 1}})
    with pytest.raises(DataUnavailableError, match="unexpected"):
        odd.qualifying(2019, "x")

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    off = ResultsClient(tmp_path / "f", transport=httpx.MockTransport(boom), max_retries=0,
                        sleep=lambda s: None)
    with pytest.raises(DataUnavailableError, match="offline"):
        off.qualifying(2019, "spa")
