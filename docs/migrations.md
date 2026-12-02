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
