"""Official results from the Ergast API mirror at jolpi.ca (any season, no account).

Used for **text only**: official lap times of seasons without telemetry (before 2023, ADR 0005),
e.g. "2019 pole: VET 1:27.064". They are never used to build ghosts, calibrate a car or compare
with an AI lap, because there is no position or speed trace behind them.

API (checked 2026-11-28): ``GET https://api.jolpi.ca/ergast/f1/<season>/circuits/<circuitId>/
qualifying.json`` returns ``MRData.RaceTable.Races[0].QualifyingResults[*]`` with ``Driver.code``,
``Constructor.name``, ``position`` and ``Q1``/``Q2``/``Q3`` as ``"m:ss.sss"``; ``results.json``
returns ``Results[*].FastestLap.Time.time``. An unknown season or circuit returns HTTP 200 with
an empty ``Races`` list. Circuit ids are Ergast's (``suzuka``, ``monza``, ``silverstone``...).

Responses are cached under ``APEX_CACHE_DIR/ergast/`` by request-URL hash (one request per
query, ever) and throttled to 4 req/s with backoff, matching the mirror's published limits.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import httpx

from apex_zero.data.openf1_client import TokenBucket
from apex_zero.errors import DataUnavailableError
from apex_zero.utils.logging import get_logger

__all__ = ["ERGAST_BASE_URL", "OfficialTime", "ResultsClient", "parse_lap_time"]

log = get_logger(__name__)

ERGAST_BASE_URL: str = "https://api.jolpi.ca/ergast/f1"
_TIME = re.compile(r"^(?:(\d+):)?(\d{1,2})\.(\d{1,3})$")


def parse_lap_time(text: str) -> float:
    """``"1:27.064"`` or ``"58.123"`` -> seconds.

    Raises:
        ValueError: Not a lap time.
    """
    m = _TIME.match(text.strip())
    if m is None:
        raise ValueError(f"not a lap time: {text!r}")
    minutes = int(m.group(1) or 0)
    frac = m.group(3).ljust(3, "0")
    return 60.0 * minutes + int(m.group(2)) + int(frac) / 1000.0


@dataclass(frozen=True)
class OfficialTime:
    """One driver's official time in a session (text-only use, see module docstring).

    Attributes:
        year: Season.
        round_number: Championship round.
        race_name: e.g. ``"Japanese Grand Prix"``.
        session: ``"Q"`` (best of Q1-Q3) or ``"R"`` (fastest race lap).
        driver: Three-letter code.
        constructor: Team name.
        position: Classified position in that session.
        time_s: Best lap time [s], or ``None`` if the driver set none.
    """

    year: int
    round_number: int
    race_name: str
    session: Literal["Q", "R"]
    driver: str
    constructor: str
    position: int
    time_s: float | None


class ResultsClient:
    """Cached, rate-limited client of the Ergast mirror.

    Args:
        cache_dir: ``APEX_CACHE_DIR``; responses go to ``<cache_dir>/ergast/``.
        base_url: API root.
        transport: httpx transport (tests).
        max_retries: Retries on 429/5xx/transport errors.
        sleep: Sleep function (tests).
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        base_url: str = ERGAST_BASE_URL,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = cache_dir / "ergast"
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self._sleep = sleep
        self._bucket = TokenBucket(4.0, 1.0, sleep=sleep)
        self._http = httpx.Client(timeout=30.0, transport=transport)
        #: HTTP requests actually sent.
        self.network_calls = 0

    def close(self) -> None:
        """Close the connection pool."""
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _get(self, path: str) -> dict[str, object]:
        url = f"{self.base_url}/{path}"
        cached = self.cache_dir / f"{hashlib.sha256(url.encode()).hexdigest()}.json"
        if cached.is_file():
            data: dict[str, object] = json.loads(cached.read_text(encoding="utf-8"))
            return data
        error = ""
        for attempt in range(self.max_retries + 1):
            self._bucket.acquire()
            self.network_calls += 1
            try:
                resp = self._http.get(url)
            except httpx.TransportError as exc:
                error = str(exc)
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    cached.write_text(json.dumps(data), encoding="utf-8")
                    return data
                error = f"HTTP {resp.status_code}"
                if resp.status_code != 429 and resp.status_code < 500:
                    raise DataUnavailableError(f"Ergast {url}: {error}")
            if attempt < self.max_retries:
                self._sleep(2.0**attempt)
        raise DataUnavailableError(f"Ergast {url}: {error} after {self.max_retries + 1} tries")

    def _race(self, year: int, circuit: str, what: str) -> dict[str, object]:
        data = self._get(f"{year}/circuits/{circuit}/{what}.json")
        try:
            races = data["MRData"]["RaceTable"]["Races"]  # type: ignore[index]
        except (KeyError, TypeError) as exc:
            raise DataUnavailableError(f"Ergast: unexpected response for {year} {circuit}") from exc
        if not races:
            raise DataUnavailableError(f"Ergast: no {year} race at circuit {circuit!r}")
        race: dict[str, object] = races[0]
        return race

    def qualifying(self, year: int, circuit: str) -> list[OfficialTime]:
        """Official qualifying: each driver's best of Q1-Q3, by position."""
        race = self._race(year, circuit, "qualifying")
        out = []
        for q in race["QualifyingResults"]:  # type: ignore[attr-defined]
            times = [parse_lap_time(q[k]) for k in ("Q1", "Q2", "Q3") if q.get(k)]
            out.append(self._row(year, race, "Q", q, min(times) if times else None))
        return out

    def race_fastest_laps(self, year: int, circuit: str) -> list[OfficialTime]:
        """Official race result with each driver's fastest race lap."""
        race = self._race(year, circuit, "results")
        out = []
        for r in race["Results"]:  # type: ignore[attr-defined]
            fl = r.get("FastestLap", {}).get("Time", {}).get("time")
            out.append(self._row(year, race, "R", r, parse_lap_time(fl) if fl else None))
        return out

    @staticmethod
    def _row(
        year: int, race: dict[str, object], session: Literal["Q", "R"],
        r: dict[str, dict[str, str] | str], time_s: float | None,
    ) -> OfficialTime:
        driver = r["Driver"]
        team = r["Constructor"]
        assert isinstance(driver, dict) and isinstance(team, dict)
        return OfficialTime(
            year=year,
            round_number=int(str(race["round"])),
            race_name=str(race["raceName"]),
            session=session,
            driver=str(driver.get("code", driver.get("familyName", "?"))),
            constructor=str(team.get("name", "?")),
            position=int(str(r["position"])),
            time_s=time_s,
        )
