# ADR 0004: Measured track edges from the TUMFTM racetrack-database

- **Status:** accepted
- **Date:** 2026-11-28
- **Phase:** 2 follow-up (supersedes the width part of ADR 0003 where a measured source exists)

## Context

F1 positions are map-matched (ADR 0003), so widths cannot be measured from them. The TUMFTM
racetrack-database (https://github.com/TUMFTM/racetrack-database) publishes, for 25 circuits
including **Monza and Suzuka**, a closed centerline (from OpenStreetMap GPS points, smoothed)
and left/right widths extracted from satellite imagery.

Licence: the repository is **LGPL-3.0**; the centerlines derive from **OpenStreetMap (ODbL:
attribution, share-alike for derived databases)**. We do not redistribute the files: they are
downloaded at a pinned commit (`e59595d1`) into `APEX_CACHE_DIR/tumftm/` and every asset records
the URL, licence note and file hash in its report. The README warns that quality varies by
location.

## Decision

- `data/tumftm.py` downloads and validates `tracks/<Name>.csv` at the pinned commit (cached,
  zero network on reuse). No new dependency (httpx).
- `track/edges.py` registers the TUMFTM centerline to our line (ICP with a closed-form
  similarity fit; mirrored axes and reversed travel handled), refuses the source if the scale is
  off by more than 0.5 % or the residual exceeds 5 m, then expresses the measured edges relative
  to our line. Each `s` is "matched" where our line lies within the edges plus `max_outside_m`
  (3 m). That is a layout-match tolerance only: our line is the feed's reference line, not a
  car, so how far it runs beyond an edge says nothing about kerb use. Where it does, that side
  is clamped to 0.1 m and counted in `edges_line_outside_frac` (which makes the stored limit
  too loose there; see Consequences).
- Track configs set `edges: {source: tumftm, track: <Name>}`. Widths: measured edges where
  matched; elsewhere the cars' spread if observable, else `nominal_width_m` (assumed). The asset
  report records `width_source` (`tumftm`, `tumftm+config_nominal`, ...), `width_assumed_frac`,
  the registration scale/rotation/RMS and the match fractions.

## Results (2026-11-28, OpenF1 2024 Q lines)

| Track | Matched | Line beyond edge | Scale | Rotation | RMS | Our length / TUM length |
|---|---|---|---|---|---|---|
| Suzuka | 100 % | 0.02 % of s | 0.99979 | −0.04° | 1.56 m | 0.9952 |
| Monza | 100 % | 1.8 % of s (chicanes; reference line, not a car) | 1.00075 | −0.03° | 2.26 m | 0.9950 |

No assumed width remains at either track.

## Consequences

- Track limits rest on satellite-measured asphalt edges: limit = measured edge + half a car
  width, with kerb allowances only from explicit per-corner config (IMPLEMENTATION.md P7.4).
  The 2.3 m excursion at Monza's chicanes is the feed's reference line, not evidence of kerb
  use. Where the reference line lies beyond an edge the stored width is clamped, which loosens
  the limit by up to that distance; Phase 7 must correct this (`docs/todo.md`).
- The scale measurement settles the unit question (see `docs/data.md`).
- Any new circuit needs either a TUMFTM entry whose layout matches, or a labelled assumption.
