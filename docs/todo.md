# TODO / noted issues

Out-of-scope issues spotted while working on a task. Each entry: what, where, and when noticed.

- (Phase 1, open) OpenF1 lacks deleted-lap flags (`Deleted` is missing). Deletions for track
  limits appear in OpenF1's `race_control` messages; parsing them would fill the flag.
- (Phase 2, done 2026-11-28) Suzuka and Monza widths now come from TUMFTM measured edges
  (ADR 0004); no assumed width remains there.
- (Phase 2, resolved 2026-11-28) The ~0.5 % length shortfall is the reference line's shorter
  path, not a unit error (registration scale 1.000; `docs/data.md`). The length checks now
  assert our length / TUM centerline length within 0.993-0.997.
- (Phase 7, open) Where the feed's reference line runs beyond a measured edge (Monza chicanes,
  1.8 % of the lap, up to ~2.3 m), the asset's width on that side is clamped to 0.1 m, which
  places the stored boundary outside the measured edge. Phase 7 needs the true edge there
  (signed widths or the measured edge positions; a TrackAsset format change, ask first).
  Track limit = measured edge + half car width; kerb allowances only from per-corner config.
- (Phase 3) Ghosts are 2023+ only (ADR 0005); pre-2023 official times are text only
  (`apex data results`).
- (Phase 3, done 2026-12-01) Lap-time tolerance set to ±0.075 s (3σ, `docs/data.md`); SAI
  (+0.051 s) and MAG (+0.060 s) now pass.
- (Phase 3, open) Test whether a 0.5 s position-clock fault is caught by the 5 m ghost-vs-positions
  check. Only a 1 s fault over 4 s is tested (6.06 m vs 5 m, a thin margin); a 0.5 s fault may
  pass unnoticed.
- (Phase 3, open) Residual lap-time bias +0.004 ± 0.002 s (pooled). Part of the fusion bias comes
  from the track-position-dependent ratio k(s) of reference-line to speed-integrated distance
  (`docs/data.md`); a k(s)-weighted speed helps only for stiff corrections. Monza VER lap 5:
  faulty positions (+0.38 s with every method), correctly refused.
- (Phase 4, done 2026-12-02) Monza scripted laps: 10/10 since the reference line is the
  midpoint of the measured edges (TrackAsset v2).
- (Phase 4, open) One tyre set for both axles. Real F1 rear tyres are wider; here high-speed
  stability comes from the aero balance (0.40, behind the 45.5 % weight share). If Phase 5
  calibration needs a balance outside 0.36-0.46, add per-axle tyre parameters (schema change).
- (Phase 4, open) Not modelled: wheel speeds / slip ratio (P4.5's optional flag), DRS, lateral
  load transfer, the normal-load share of centripetal force on banking, and the 2026
  energy store (2026 `p_max` is peak power; real deployment is energy-limited).
- (Phase 4, open) The QSS speed in `scripts/env_check.py` is a stub (centerline, no racing
  line); Phase 5's `qss/solver.py` replaces it. Re-run the Suzuka 10/10 test against it.
- (Phase 5, open) Speed-trace calibration gate (RMS <= 8 km/h) not met at Suzuka: 12.67 km/h
  (2024), 19.55 km/h (2026); best possible with three scales 12.4 / 16.6 km/h. Candidates, in
  order of size: (1) the Casio chicane is over-smoothed in the asset (QSS +50 km/h; the TUM
  OSM-based edges and smoothing.xy/kappa round off a ~15 m-radius flick); (2) one tyre set for
  both axles forces a front-limited balance (per-axle tyre parameters: CarParams schema change,
  ask first); (3) no traction-limited/ERS-limited exits; (4) the min-curvature line is not the
  drivers' line in the Esses/Degner. Do not move the 8 km/h tolerance or the bounds to pass.
- (Phase 5, open) P5.5 cross-check not met: the scripted driver spins at the hairpin above 92 %
  of the QSS speed. A stronger driver (lookahead tuned per speed, trail-brake model) or the RL
  agent itself is needed to drive at the QSS limit.
- (Phase 5, open) 2026 Suzuka Q (OpenF1): 50 of 128 accurate laps have frozen car_data
  (all channels constant for tens of seconds, e.g. ANT's pole lap from 63 s in); such ghosts are
  refused. NOR's lap 16 is refused at -0.114 s lap-time error.
- (Phase 5, open) Fast suite: 61 s on this machine on 2026-12-02 (budget 60 s); the pre-existing
  tests alone took 46 s that day vs 36-42 s the day before. Consider pytest-xdist (dependency,
  ask) or moving the reconstruction-heavy unit tests to `slow`.
- (open) `build_hash` covers config, inputs and package version but not the code: a
  reconstruction code change keeps the hash (seen when the midline transform was fixed on
  2026-12-02). Ghosts record the hash, so a stale ghost can look current. Include a code version
  (e.g. ASSET_VERSION plus a reconstruction revision) in the hash.
- (open) Monza build: fastest laps 97.0 % inside the measured edges (min 99 %); the feed's
  position line cuts the chicanes up to 1.7 m beyond the edge. With half a car width allowed
  (the P7.4 rule) it is 99.0 %. Decide in Phase 7 whether the build check uses the P7.4 limit.
