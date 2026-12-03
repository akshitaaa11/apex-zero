# Migrations

Every change to a versioned format (`TrackAsset`, `Ghost`, `CarParams`, replay bundle
`REPLAY_FORMAT_VERSION`, cache layout/keys) gets an entry here: the version bump, what changed,
why, and how to migrate existing data (or that it must be regenerated).

## Cache layout v3 (2026-11-28, ADR 0005)

`CACHE_LAYOUT_VERSION = 3`. `SessionMeta.source` is `"openf1"` or `"synthetic"` (FastF1 removed);
fetch aliases may be recorded under `"synthetic"`. Track configs accept `source: synthetic`.
Migration: none by hand. v2 sessions read as "not fetched" (`read_meta` returns `None`,
`list_sessions` skips them) and OpenF1 sessions are re-fetched on the next `apex data fetch`;
leftover v2 FastF1 exports can be deleted. `APEX_CACHE_DIR/fastf1/` is no longer used;
`APEX_CACHE_DIR/ergast/` holds official-results responses.

## Track config and report additions (2026-11-28, ADR 0004): backwards compatible

No version bump: `TrackAsset` arrays and `meta.json` layout are unchanged; old assets still load.

- `TrackConfig` gains optional `edges: {source: tumftm, track: <Name>, max_outside_m}`.
- The asset `report` gains `width_assumed_frac`, `edges_*` (source URL and licence, sha256,
  matched and outside fractions), `registration_*` (scale, rotation, mirrored, RMS, p95) and
  `line_to_edges_centre_length_ratio`, `line_offset_from_edges_centre_p95_m`. `width_source`
  can now be `tumftm` or combinations such as `tumftm+config_nominal`.
- New cache directory `APEX_CACHE_DIR/tumftm/<commit>/<Name>.csv` (downloads, not a format of
  ours).
- The synthetic generator moved from `tests/fixtures/synthetic.py` to
  `apex_zero.track.synthetic` (import path change for tests only).

## TrackAsset v1 (Phase 2, P2.1), new

`track.asset.ASSET_VERSION = 1`. First version; nothing to migrate. Written to
`APEX_PROCESSED_DIR/tracks/<name>/`: `asset.npz` (float64 channels `s, x, y, z, psi, kappa,
grade, bank, w_left, w_right` on a uniform ~1 m grid, `s = 0` at the timing line) and
`meta.json` (`name, length, n_points, source_sessions, build_hash, params, report,
asset_sha256`). `report` holds the build's validation results, including `width_source` and
`bank_source` (ADR 0003). `track.glb` (glTF 2.0, y-up) sits next to them. `TrackAsset.load`
refuses another version or a checksum mismatch.

## Car config v3, asset build hash, asset report keys (2026-12-03)

- **Car config schema v3** (`CAR_SCHEMA_VERSION = 3`): per-axle tyres replace `tyre_b`, `mu0`,
  `fz0` with `tyre_b_f/_r`, `mu0_f/_r`, `fz0_f/_r` (`tyre_c`, `tyre_e`, `load_sensitivity`
  shared); new `p_ers` (MGU-K share of `p_max`) and `e_ers_lap` (deployable energy per lap), used
  by the QSS's ERS model only. `CarParams` exposes `tyre_f` / `tyre_r` (`TyreAxle`), which the
  `sim.tyre` functions now take instead of the whole car. Aero balance re-derived (0.455; 2026
  0.46). v2 files are refused; migrate by renaming the tyre keys (rear `fz0` scaled by the
  tread-width ratio) and adding the ERS keys.
- **Asset build hash**: now includes the sha256 of the reconstruction modules' source
  (`reconstruct.code_versions()`), so any reconstruction code change gives a new hash and ghosts
  extracted on an older build are detectably stale (re-extract them). `ASSET_VERSION` unchanged.
- **Asset report**: `fastest_laps_inside_frac` now applies the P7.4 limit (edge +
  `track_limit_half_car_m` = 1.0 m); the strict value is `fastest_laps_inside_strict_frac`.
- **Track configs** (Suzuka, Monza): `smoothing.kappa` 10 -> 5 m (the TUMFTM point spacing).

## Car config v2, track config DRS, CAR contract, Ghost v3 fields (2026-12-02)

- **Car config schema v2** (`CAR_SCHEMA_VERSION = 2`): `drs: bool` and the parameter
  `drs_cd_a_reduction` (required with `drs: true`, forbidden otherwise; exclusive with
  `active_aero`). f1_2023-2025 have `drs: true`, 0.10 (0.05-0.18); f1_2026 has none. v1 files
  are refused; migrate by setting `schema_version: 2` (and DRS for 2023-2025).
- **Track config**: `drs_zones: [{start_m, end_m}]` (s on the asset's reference line;
  `start_m > end_m` crosses the line) and `drs_source` (provenance). Derived with
  `apex track drs-zones <track>`; excluded from the asset build hash.
- **Processed cache, `CAR` contract**: `DRS` may now be null (not budgeted). OpenF1 sends
  `drs = null` for 2026 sessions (no DRS under the 2026 rules); before this every 2026 lap was
  rejected. No layout change; existing sessions are unaffected (re-fetch 2026 sessions with
  `--force`).
- **Ghost v3** (still `GHOST_VERSION = 3`, extended before its first commit): `GhostMeta`
  gains `frame_rotation_deg`, `frame_translation_m`, `frame_dz_m` (session -> asset frame,
  zero for the asset's own sessions) and `car_frozen_s` (longest frozen stretch of the car
  channels; > 2 s is refused).
- **Calibration outputs** (new): `configs/cars/calibrated/<track>_<era>.yaml` (a car config with
  the fitted values; written only when accepted) and `<track>_<era>.calibration_report.json`.

## TrackAsset v2, Ghost v3, track config `edges.reference_line` (2026-12-02)

Asset v1 used the feed's position line as the Frenet reference. That line is racing-line-like
(~0.5 % shorter than the measured centerline, up to 4-6 m off it at Suzuka/Monza), so every
`s, n`, curvature and width was relative to one driving line.

- **TrackAsset v2** (`ASSET_VERSION = 2`; same arrays): with measured edges that match the
  whole lap, the reference line is the **midpoint of the registered TUMFTM edges** (geometric
  centerline), so `w_left ~ w_right`. New report keys: `reference_line` (`"edges_midline"` or
  `"feed"`), `feed_line_length_m`, `feed_line_offset_p95_m`, `feed_line_offset_max_m`.
  `registration_*` (the units check) still compare the feed line with the TUM centerline;
  `line_to_edges_centre_length_ratio` is now the midline's (~1.000). The length check is
  again official length ±0.5 % (Suzuka 5809.0 m, +0.035 %; Monza 5789.8 m, -0.056 %) plus
  length / TUM centerline within 1 ± 0.002. Migration: v1 assets are refused on load; rebuild
  with `apex track build --name <track>`.
- **Track config**: `edges.reference_line: edges_midline | feed` (default `edges_midline`;
  `feed` reproduces v1 geometry). `edges_midline` refuses to build if the edges do not match
  the whole lap.
- **Ghost v3** (`GHOST_VERSION = 3`; same arrays): `s` is now along the geometric centerline and
  `x, y, z` are the centerline's. Lap times are unchanged (all 20 Suzuka 2024 Q ghosts within 1 ms
  of v2). Migration: v2 ghosts are ignored/refused; re-run `apex ghost extract`.

## Car config schema v1 (Phase 4, new)

`config.car.CAR_SCHEMA_VERSION = 1`. New; nothing to migrate.

- `configs/cars/f1_<era>.yaml` (2023-2026): `schema_version`, `era`, `description`,
  `active_aero`, and `params`, where every `CarParams` field is `{value, min, max}` in SI units.
  Straight-mode aero (`cl_a_straight`, `cd_a_straight`, `active_aero_kappa_max`) is required
  with `active_aero: true` and forbidden without it. Unknown keys are rejected.
- Reference sim state: `(8,)` float64 `[s, n, dpsi, vx, vy, r, delta, pedal]` (`sim/vehicle.py`).

## Ghost v2 (Phase 3 rework, 2026-12-01)

`GHOST_VERSION = 2`. `GhostMeta`: `speed_rel_rms` (`ds/dt` vs `Speed`, circular once progress is
built from speed) and `fusion_residual_rms_m` are replaced by `position_rms_m` (RMS of the raw
in-lap positions minus the ghost's `s(t)`, limit 5 m). The fusion scale (`fusion_ell_s`) is now
2 s. Migration: v1 ghosts are ignored by `apex ghost ls` and refused by `Ghost.load`; re-run
`apex ghost extract`.

## Ghost v1 (Phase 3, new format)

`ghosts.ghost.GHOST_VERSION = 1`. New; nothing to migrate.

- `APEX_PROCESSED_DIR/ghosts/<track>/<year>_<session>_<DRIVER>_<lap>.npz`: `t, s, x, y, z, speed,
  throttle` (float64), `brake` (bool), `gear, drs` (int16), all `(K,)` at 50 Hz, SI. No `n`
  (ADR 0003); `x, y, z` are the reference line's at `s`.
- `<id>.json`: `GhostMeta` (provenance, input file sha256s, track build hash, validation numbers,
  the `.npz` sha256). `Ghost.load` refuses another version or a modified `.npz`.

## Cache layout v2 (Phase 1, OpenF1 as primary source, ADR 0002)

`CACHE_LAYOUT_VERSION = 2`. Migration: none needed by hand. A v1 session no longer counts as
cached (`is_complete` checks the version) and is re-fetched on the next `apex data fetch`.

- `session_meta.json`: `round_number` may be `null` (OpenF1 publishes no round numbers);
  `source` may be `"openf1"` (`source_version` `"api-v1"`).
- `aliases.json` keys gain the source: `"<source>|<year>|<event query>|<session>"`. Old keys are
  ignored.
- `POSITION.Status` is exempt from the NaN budget (absent throughout for OpenF1).
- Laps whose lap window holds no position or car samples are rejected (listed in
  `rejected_laps.json`) instead of being written as empty files.
- For OpenF1 exports, `SessionTime` counts from the session's scheduled `date_start`; see
  `data/openf1_loader.py` for how lap tables are derived.

## Cache layout v1 (Phase 1, P1.1), superseded by v2

`data.cache.CACHE_LAYOUT_VERSION = 1`. First version; nothing to migrate.

- `APEX_CACHE_DIR/fastf1/`: FastF1's own cache. `APEX_CACHE_DIR/openf1/<h[:2]>/<h>.json`: OpenF1
  responses keyed by sha256 of the canonical request URL.
- `APEX_PROCESSED_DIR/<year>/<event_slug>/<session>/`: `laps.parquet`,
  `<DRIVER>/pos_lap<NNN>.parquet`, `<DRIVER>/car_lap<NNN>.parquet`, optional
  `rejected_laps.json`, and `session_meta.json` (written last; lists every file with its sha256).
- `APEX_PROCESSED_DIR/aliases.json`: `"<year>|<event query>|<session>"` → session directory, so a
  repeated fetch needs no schedule lookup.
- Table contracts (SI units): `data.schemas.POSITION`, `CAR`, `LAPS`.

A session whose `layout_version` differs from the current one counts as not cached and is
re-fetched.
