# ADR 0005: Telemetry is OpenF1 only (2023+); FastF1 removed; no credentials anywhere

- **Status:** accepted
- **Date:** 2026-11-28
- **Supersedes:** the "FastF1 stays optional" part of ADR 0002

## Context

F1's live-timing archive (`livetiming.formula1.com/static/...`), which FastF1 reads, answers
HTTP 401 to every request without an F1TV subscription token, for every season tried (2018,
2019, 2022, 2024; checked with plain `curl` as well). Loading 2019 Japan qualifying with FastF1
3.9.2 and no account gave: no laps, no position data, no car telemetry, no session or track
status. What worked without login: the event schedule, the driver list and the official results
(Q1/Q2/Q3, from the Ergast mirror at jolpi.ca). OpenF1 is free and covers 2023+.

The project owner decided: 2023+ only, via OpenF1; no F1TV or credentials anywhere.

## Decision

- Ghosts and all telemetry: **2023+ via OpenF1**.
- FastF1 removed: `data/fastf1_loader.py`, `apex data fetch --source fastf1`, the FastF1 network
  tests and the `fastf1` dependency (and its 13 transitive packages) are gone. The synthetic
  generator now produces the processed SI tables directly and writes `source: "synthetic"`.
- Official results for any season via `data/results.py` (httpx, Ergast mirror, cached):
  `apex data results --year 2019 --circuit suzuka`. **Text only**: never a ghost, a
  calibration target or an AI comparison, because no position or speed trace exists.
- Cache layout v3 (`docs/migrations.md`): session sources are `openf1` or `synthetic`.

## Consequences

- Cross-era races (Phase 11) are 2023-vs-2026 style; car eras start at 2023.
- `apex data ls` / `info` skip leftover v2 FastF1 exports instead of failing.
