# Data sources, units and limits

Phase 1 (data ingestion). Code: `src/apex_zero/data/`. Formats: `docs/migrations.md`.

## Sources

Telemetry is **OpenF1 only, 2023+** ([ADR 0005](decisions/0005-openf1-only-2023-plus.md)). No
account or credentials are used anywhere.

| Source | Years | Access | Used for |
|---|---|---|---|
| OpenF1 (`https://api.openf1.org/v1`) | 2023+ | free, no key | `apex data fetch`, ghosts, track builds, unit pinning, real-lap fixture |
| Ergast mirror (`https://api.jolpi.ca/ergast/f1`) | all seasons | free, no key | `apex data results`: official lap times, **text only** |
| TUMFTM racetrack-database | n/a | free, LGPL-3.0 / ODbL | measured track edges (ADR 0004) |

F1's live-timing archive (read by FastF1) answers HTTP 401 without a paid F1TV login for every
season, so FastF1 was removed (2026-11-28). Before 2023 only official results exist here: they
may be shown as text, never used as a ghost, calibration target or AI comparison.

### Live sessions fetched so far (OpenF1, 2026-11-18)

| Session | Drivers | Laps | Rejected | Pole (matches official) | Cold fetch |
|---|---|---|---|---|---|
| 2024 Japanese GP Q | 20 | 223 | 0 | VER 88.197 s, 2nd PER 88.263 s | ~2 min |
| 2024 Italian GP Q | 20 | 276 | 0 | NOR 79.327 s, 2nd PIA 79.436 s | ~1.5 min |

Re-fetching either takes under a second from the processed cache, with no HTTP requests. Each
driver's final untimed in-lap is skipped (no end crossing), and so is a first lap without a
start time; both are logged.

### How OpenF1 maps onto the processed tables

See the module docstring of `data/openf1_loader.py`. In short: `SessionTime` counts from the
session's scheduled start; a lap ends at start + official duration, except pit-out laps (whose
`lap_duration` includes garage time) and untimed laps, which end at the next lap's start;
`IsAccurate` means timed, not an out-lap, not followed by an out-lap, and not the driver's last
lap; pit times, deleted-lap flags and `Status` are missing; compound and tyre age come from
`stints`; brake is on/off (0/100).

## Processed tables (SI)

See the docstring of `data/schemas.py` for the column contracts. Conversions at ingest:
positions 1/10 m → m, speed km/h → m/s, throttle % → fraction, times timedelta → s. Nothing is
resampled or smoothed; each lap file holds the raw samples in the lap window plus one sample
either side.

What the telemetry does **not** contain: steering, brake pressure (brake is on/off only),
tyre or suspension data. Position and car data arrive at about 4 Hz each, on separate clocks.

## Units and axes (P1.4)

`tests/network/test_units.py`: fastest qualifying lap, raw samples inside the lap window, closed
polyline, times the unit factor, against the official circuit length. Tolerance 2 % (the ~4 Hz
polyline cuts corners and reads short).

| Source | Circuit | Lap | Samples | Polyline | Official | Error | Status |
|---|---|---|---|---|---|---|---|
| OpenF1 | Suzuka 2024 Q | #1 VER 88.197 s | 341 | 5771.2 m | 5807 m | −0.62 % | **pass** |
| OpenF1 | Monza 2024 Q | #4 NOR 79.327 s | 320 | 5760.6 m | 5793 m | −0.56 % | **pass** |

Results from `uv run pytest -m network tests/network/test_units.py -s` on 2026-11-18.
`OPENF1_POS_TO_M = 0.1` is verified here and, independently, by the similarity fit against
TUMFTM centerlines (scale 1.000, below).

## Official results (Ergast mirror)

`data/results.py` reads `GET https://api.jolpi.ca/ergast/f1/<season>/circuits/<circuitId>/
qualifying.json` (``QualifyingResults[*]``: ``Driver.code``, ``Constructor.name``, ``position``,
``Q1``-``Q3`` as ``m:ss.sss``) and ``results.json`` (``Results[*].FastestLap.Time.time``).
Unknown season/circuit: HTTP 200 with an empty ``Races`` list. Responses are cached under
``APEX_CACHE_DIR/ergast/``. Checked 2026-11-28: 2019 Suzuka pole VET 1:27.064.

## Positions are map-matched (found in Phase 2)

Across 74 accurate laps of 20 drivers at Suzuka 2024 Q, the lateral spread of all samples around
the reconstructed line is ~0.2 m (1st to 99th percentile per 10 m bin, median over the lap).
Different cars' racing lines differ by metres, so the feed's positions are snapped onto one
reference line. Consequences ([ADR 0003](decisions/0003-track-width-from-map-matched-data.md)):

- **Track width and banking cannot be measured from this data.** Widths now come from measured
  external edges (ADR 0004); an assumed width is used only where none matches, and labelled.
- **Ghosts have no line**: ghost comparisons are braking, speed and time only.
- The reconstructed centerline is F1's reference line, recovered to within ~0.2 m.
- The line comes out **~0.5 % shorter than the official lap length** at both circuits tried:

| Circuit | Reconstructed | Official | Error | Dense multi-lap medians (independent check) |
|---|---|---|---|---|
| Suzuka 2024 Q | 5777.9 m | 5807 m | −0.502 % | 5776–5782 m |
| Monza 2024 Q | 5761.5 m | 5793 m | −0.544 % | not computed |

The Suzuka value does not move with smoothing once smoothing is small enough not to cut
corners (5777.8–5778.2 m over seed 5–15 m, offsets 3–5 m), so it is the line's length, not a
fitting artefact.

**Resolved (2026-11-28): the units are right; the reference line takes a shorter path.** A
similarity transform (rotation, translation, scale) fitted between our line and the
independently measured TUMFTM centerline (OpenStreetMap-derived, ADR 0004) gives:

| Track | Fitted scale | Rotation | RMS | Our length / TUM centerline length | TUM centerline vs official |
|---|---|---|---|---|---|
| Monza | **1.00075** (inlier refits 1.0004–1.0007) | −0.03° | 2.26 m | 0.9950 | 5790.2 m vs 5793 m (−0.05 %) |
| Suzuka | **0.99979** (inlier refits 0.9990–0.9994) | −0.04° | 1.56 m | 0.9952 | 5802.9 m vs 5807 m (−0.07 %) |

A 1/10 m unit error would show as a scale of ~1.005; the fit recovers a deliberate 0.5 % scale
error to 0.03 % on synthetic data (`tests/unit/track/test_edges.py`). The measured scale is
1.000 to within ~0.1 % (the residual inside-of-corner bias of a racing-like line can shift it by
about offset/radius), so **`OPENF1_POS_TO_M = 0.1` stands**. The axes also agree with
OpenStreetMap's east/north frame (no rotation, no mirroring). The shortfall is a path
difference: the feed's reference line deviates from the measured centerline by up to ~3–4 m
(95th percentile) and is ~0.5 % shorter, as a racing line is, while the TUM centerline matches
the official lengths to ~0.06 %. The Phase 2 length check against the official length is kept,
and keeps failing (−0.502 %); it measures the reference line, not the track centre.

This was done with the OpenF1 line (the only telemetry source, ADR 0005).

## OpenF1 timestamp jitter (found in Phase 3)

`location` samples (~4 Hz) carry timestamp jitter of about 0.07-0.08 s RMS against the true
sampling instants (estimated during Phase 3 on the 2024 Suzuka Q laps). Interpolating `s(t)` through the fixes alone therefore gives a
`ds/dt` that disagrees with `Speed` by ~27 % RMS, and lap times scatter by ~0.06 s RMS against the
official times over the top 20. `ghosts/align.py` fuses instead: integrated `Speed` carries the
short-term shape, and a smoothing-spline correction (3 s scale) of the position residuals carries
the absolute progress. Over the top 20 this gives 0.026 s RMS lap-time error and ~1 % `ds/dt` RMS;
the result is flat for correction scales of 2-3 s. Each lap file holds only one sample beyond the
line, so extraction adds ±5 s from the neighbouring laps' files.

## Track edges: TUMFTM racetrack-database

Measured edges come from https://github.com/TUMFTM/racetrack-database (LGPL-3.0), pinned to
commit `e59595d1`. Centerlines are derived from OpenStreetMap (© OpenStreetMap contributors,
ODbL); widths from satellite imagery. Files are downloaded into `APEX_CACHE_DIR/tumftm/`, not
committed, and cited (URL, hash) in every track asset that uses them. Suzuka and Monza: edges
match the layout over 100 % of the lap (ADR 0004).

## OpenF1 API facts the client relies on

Checked against live responses on 2026-11-18:

- Each endpoint returns a JSON list of flat objects. Equality filters are query parameters;
  comparison filters carry the operator (`date>=...`), raw or percent-encoded.
- No results → HTTP 404 `{"detail": "No results found."}` (the client returns `[]`, cached).
- `meetings`: `meeting_key, meeting_name, meeting_official_name, country_name, location,
  circuit_short_name, circuit_key, year, date_start, ...`
- `sessions`: `session_key, session_name, session_type, meeting_key, year, circuit_short_name,
  country_name, location, date_start, date_end, ...`. `session_name` is `Qualifying`, `Practice 1`, `Sprint`, ...;
  `data.cache.normalize_session` maps it to the session code of the cache key.
- `laps`: `driver_number, lap_number, date_start, lap_duration, duration_sector_1..3,
  is_pit_out_lap, i1_speed, i2_speed, st_speed, segments_sector_*`. `date_start` is approximate
  (up to ~0.2 s off the previous lap's start + duration); `lap_duration` of a pit-out lap counts
  from the previous crossing, garage time included; the first out-lap has no duration.
- `drivers`: `driver_number, name_acronym, full_name, team_name, ...` per session.
- `stints`: `driver_number, stint_number, lap_start, lap_end, compound, tyre_age_at_start`.
- `location`: `date, driver_number, x, y, z` (integers, 1/10 m), ~3.7–4 Hz.
- `car_data`: `date, driver_number, speed (km/h), rpm, n_gear, throttle (%), brake (0/100),
  drs`, ~3.7–4 Hz.

## Data etiquette

Everything is cached: official results under `APEX_CACHE_DIR/ergast`, OpenF1 responses under
`APEX_CACHE_DIR/openf1` keyed by request-URL hash. OpenF1 limits clients to 3 req/s and
30 req/min (429 "Max 30 requests/minute" observed); the client spaces requests evenly at
29/min and backs off (honouring `Retry-After`) on 429/5xx. A full session is ~45 requests. Raw data is not redistributed; the only committed real data
is one trimmed lap in `tests/fixtures/` (see its README).
