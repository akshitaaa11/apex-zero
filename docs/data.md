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
sampling instants (estimated during Phase 3 on the 2024 Suzuka Q laps). Interpolating `s(t)`
through the fixes alone therefore gives a `ds/dt` that disagrees with `Speed` by ~27 % RMS and
noisy lap times (std 0.05 s). `ghosts/align.py` fuses instead: integrated `Speed` carries the
short-term shape, and a smoothing-spline correction of the position residuals carries the
absolute progress. Each lap file holds only one sample beyond the line, so extraction adds ±5 s
from the neighbouring laps' files.

**Correction time scale: 2 s, chosen without official lap times.** 5-fold held-out position
error (left-out position samples, all accurate 2024 Q laps):

| scale | 0.5 s | 1 s | 1.5 s | **2 s** | 2.5 s | 3 s | 5 s |
|---|---|---|---|---|---|---|---|
| Suzuka (74 laps) [m] | 3.77 | 3.47 | 3.40 | **3.38** | 3.40 | 3.43 | 3.58 |
| Monza (89 laps) [m] | 4.09 | 3.76 | 3.68 | **3.67** | 3.68 | 3.71 | 3.84 |

## Ghost lap-time bias (2026-12-01)

Signed error = ghost lap time - official lap time, all accurate 2024 Q laps.

| method | Suzuka (74) | Monza (88*) | pooled (162*) |
|---|---|---|---|
| positions only (0.5 s) | -0.0095 ± 0.0048 s | +0.0022 ± 0.0060 s | -0.0031 ± 0.0040 s |
| fused, 3 s (Phase 3 as committed) | +0.0102 ± 0.0028 s | +0.0082 ± 0.0048 s | +0.0091 ± 0.0029 s |
| **fused, 2 s (now)** | **+0.0038 ± 0.0030 s** | **+0.0039 ± 0.0026 s** | **+0.0038 ± 0.0020 s** |

(mean ± standard error. *Monza VER lap 5 excluded: +0.38 s with every method, while its
official sectors sum exactly to its lap time, so its position data is faulty. It is refused at
any tolerance below 0.38 s. Positions-only Monza includes it.) Suzuka top 20: +0.0129 s mean,
16/20 positive at 3 s; +0.0076 s mean (std 0.026 s), 12/20 positive at 2 s.

What was checked:
- **Speed quantisation.** `Speed` is whole km/h; adding +0.5 km/h changes nothing (0.0000 s):
  a constant speed offset is a linear drift, which the correction absorbs exactly.
- **`s = 0` placement.** Moving the crossing point by -100..+50 m changes the mean by <= 0.005 s.
- **Crossing interpolation.** Linear on a 200 Hz grid: < 1 ms at 80 m/s.
- **Car vs location clock offset.** The best offset by fusion residual is -0.1 s; applying it
  moves the mean by 0.001 s.
- **Context length.** Widening ±5 s to ±20 s moves the mean by 0.003 s.
- **Cause found:** the bias grows with the correction scale (Suzuka: -0.010 s at 0.3 s, +0.004 at
  2 s, +0.010 at 3 s, +0.026 at 10 s, +0.030 at 30 s). The ratio of reference-line distance to
  speed-integrated distance, k(s), varies by ±1.8 % around Suzuka (200 m bins; the two halves of
  the laps correlate at 0.94), with its largest swings just before the line (0.96, 1.05). A stiff
  correction cannot follow that, so the crossings inherit it. Weighting speed by a held-out k(s)
  removes about half of the stiff-limit bias (10 s: +0.026 to +0.011 s with 50 m bins) but nothing
  at 2-3 s. Fix applied: the scale is now 2 s from held-out positions (above) instead of 3 s from
  lap-time agreement. Residual mean: +0.004 ± 0.002 s, 15 % of the spread; not significant per
  track (1.3σ, 1.5σ), marginal pooled (1.9σ).

**Lap-time tolerance: ±0.075 s (approved and applied 2026-12-01; was ±0.05 s).** Spread after the fix: std 0.0251 s
(pooled, 162 laps, 2 tracks; Suzuka 0.0260, Monza 0.0244; robust σ = 1.4826 MAD = 0.0222 s);
99th percentile of |error| 0.067 s. Tolerance: **3σ = ±0.075 s**. Rationale: the spread is a property of OpenF1's position timing, not of the ghost. At ±0.05 s,
4.9 % of genuine laps are refused (Suzuka 6.8 %, Monza 3.4 %), which is a test of OpenF1 position
timing, not of the ghost. At ±0.075 s, SAI (+0.051 s) and MAG (+0.060 s) pass. The faulty Monza
VER lap (+0.38 s) is still refused, and the synthetic gate (0.01 s, -0.0007 s) is unchanged.

**Ghost vs positions check (replaces `ds/dt` vs `Speed`).** RMS of raw in-lap projected
positions minus the ghost's `s(t)`: 2.68-3.99 m over the 163 laps (median 3.12 m, p99 3.75 m,
Q3 + 3 IQR 3.93 m); the floor is the timestamp jitter. Limit: 5 m. A synthetic 1 s position-clock
fault over 4 s of a lap gives 6.06 m (clean: 0.29 m).

## DRS channel and zones (2026-12-02)

OpenF1 `car_data.drs` codes, from the docs' table "from FastF1", which calls them the
*supposed* interpretation (https://openf1.org/docs/, Car data): 0/1 off, 8 "detected, eligible
once in activation zone", **10/12/14 on**, 2/3/9 undocumented. Observed in 2024 Suzuka Q: 8,
10, 12, 14 only. 2026 sessions send `drs = null` throughout (no DRS under the 2026 rules); the
`CAR` contract allows it since 2026-12-02.

Zones (`apex track drs-zones`): every accurate lap of the reference session, car samples
mapped to `s` through the projected positions, 10 m bins open in >= 50 % of samples:

| track | zones (s on the edge midline) | note |
|---|---|---|
| Suzuka 2024 Q (74 laps) | 5689 -> 630 m | main straight, opens after the final chicane |
| Monza 2024 Q (92 laps) | 0 -> 770 m, 3050 -> 3820 m | the main-straight zone opens right **after** the line in these data (0 % open in the last 400 m, 89-96 % from 0 m) |

## 2026 Suzuka Q (OpenF1, fetched 2026-12-02)

- **Position frame**: same scale (1.0003) and rotation (-0.007 deg) as 2024, but translated by
  (+9.1, -30.0) m. Ghosts from sessions other than the asset's are moved into the asset frame
  (`ghosts/frame.py`); without it only 10 % of samples landed inside the track.
- **Frozen car_data**: 50 of 128 accurate laps contain a stretch where Speed, RPM, gear and
  throttle repeat exactly for >= 2 s (often tens of seconds, all cars at the same session
  time, e.g. from 3017.8 s). ANT's pole lap (88.778 s) is frozen from 63 s in (189 km/h,
  4th gear, brake on). 2024 Suzuka Q has no such lap. Ghost extraction refuses frozen laps;
  the fastest intact lap is PIA's lap 16, 89.132 s.

## Calibration at Suzuka (Phase 5, 2026-12-03)

QSS on the min-curvature line, three scales (`mu`, aero level = `cl_a` and `cd_a`, `p_max`),
after per-axle tyres, the QSS fixes found by the grip-envelope check and ERS deployment:

| car | target | uncalibrated | fitted lap | lap error | speed RMS | scales (mu / aero / power) |
|---|---|---|---|---|---|---|
| f1_2024 | VER 88.197 s | 90.669 s | 88.206 s | +0.011 % | **12.92 km/h** (was 12.67) | 1.161 / 1.062 / 0.857 (min) |
| f1_2026 | PIA 89.132 s | 96.581 s | 89.270 s | +0.155 % | **15.28 km/h** (was 19.55) | 1.182 (max) / 1.257 / 0.959 |

**Where the error is** (`segment_breakdown`, corners where |kappa| > 1/400 m^-1; full table in
`configs/cars/calibrated/suzuka_<era>.calibration_report.json`). 2024, largest shares:

| segment (s on the reference line) | v_min ghost / QSS | mean err (QSS - ghost) | share of squared error | time QSS - ghost |
|---|---|---|---|---|
| Esses, 1040-1620 m | 189 / 182 km/h | -11.1 km/h | 22.4 % | +0.49 s |
| Casio chicane, 5300-5730 m | 90 / 107 km/h | +13.0 km/h | 21.6 % | -0.83 s |
| hairpin to Spoon entry, 2715-3615 m | 74 / 85 km/h | +10.1 km/h | 21.2 % | -1.11 s |
| Spoon, 3745-4080 m | 168 / 166 km/h | +8.2 km/h | 9.2 % | -0.13 s |
| main straight, 5730-620 m | 258 / 272 km/h | -3.4 km/h | 6.0 % | +0.07 s |
| T1-T2, 620-905 m | 172 / 159 km/h | -7.2 km/h | 5.3 % | +0.22 s |
| Degner 2, 2405-2460 m | 140 / 114 km/h | -24.7 km/h | 3.6 % | +0.27 s |

The QSS is too fast in the slow corners (hairpin, chicane) and too slow in the medium- and
high-speed ones (Esses, T1-T2, Degner): the model's grip rises with speed less steeply than the
car's. The scales cannot change that shape: `mu` went up 16 %, more downforce costs drag (aero
level) and power is at its minimum. 2026: main straight QSS +14.5 km/h (energy deployment),
hairpin-to-Spoon and Esses as in 2024, Degner 2 QSS -38 km/h.

**Noise floor from real laps.** The speed-trace RMS between the 2024 pole lap and each of the
other top-10 laps (same 5 m grid): 3.71-5.44 km/h, median 4.23 km/h (PER, +0.066 s: 3.86 km/h).
2026 (only two other intact laps): 6.48 and 8.27 km/h.

**Proposed limit (NOT applied; needs approval).** Speed RMS <= 2 x the median speed-trace RMS
between the target lap and the session's other top-10 laps: a calibrated car should match the
target lap no worse than twice as far as near-equal real laps differ from it. Suzuka 2024: 2 x
4.23 = **8.5 km/h** (close to today's 8 km/h, which the evidence supports); Suzuka 2026: 2 x 7.4
= 14.8 km/h from two laps only (weak; the frozen car data removed the rest). Under it both
calibrations still fail (12.92 > 8.5, 15.28 > 14.8): the evidence says the remaining error is
in the model (speed dependence of grip, deployment), not in the tolerance. Next step it points
to: fit `load_sensitivity` as a fourth scale (it sets the grip-vs-speed shape), a scope change to
P5.3 that needs approval.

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
