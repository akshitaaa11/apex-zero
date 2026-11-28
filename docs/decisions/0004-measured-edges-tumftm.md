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
  (3 m: F1 cars use kerbs that the asphalt edge excludes); there our line beyond an edge gets
  that side clamped to 0.1 m and is counted in `edges_line_outside_frac`.
- Track configs set `edges: {source: tumftm, track: <Name>}`. Widths: measured edges where
  matched; elsewhere the cars' spread if observable, else `nominal_width_m` (assumed). The asset
  report records `width_source` (`tumftm`, `tumftm+config_nominal`, ...), `width_assumed_frac`,
  the registration scale/rotation/RMS and the match fractions.

## Results (2026-11-28, OpenF1 2024 Q lines)

| Track | Matched | Line beyond edge | Scale | Rotation | RMS | Our length / TUM length |
|---|---|---|---|---|---|---|
| Suzuka | 100 % | 0.02 % of s | 0.99979 | −0.04° | 1.56 m | 0.9952 |
| Monza | 100 % | 1.8 % of s (chicanes: kerb use) | 1.00075 | −0.03° | 2.26 m | 0.9950 |

No assumed width remains at either track.

## Consequences

- Track limits rest on satellite-measured asphalt edges. They exclude kerbs, so at Monza's
  chicanes the real cars' line is up to ~2.3 m beyond the edge; the env's off-track tolerance
  (Phase 7) has to account for kerb use explicitly rather than by loosening edges.
- The scale measurement settles the unit question (see `docs/data.md`).
- Any new circuit needs either a TUMFTM entry whose layout matches, or a labelled assumption.
