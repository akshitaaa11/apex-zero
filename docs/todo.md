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
- (Phase 4, open) The scripted driver (`scripts/env_check.py`) completes 0/10 Monza laps: in the
  chicanes the asset's reference line runs beyond the measured inside edge, where widths are
  clamped to 0.1 m (the Phase 7 item above), so "inside the edges" is not well defined there.
- (Phase 4, open) One tyre set for both axles. Real F1 rear tyres are wider; here high-speed
  stability comes from the aero balance (0.40, behind the 45.5 % weight share). If Phase 5
  calibration needs a balance outside 0.36-0.46, add per-axle tyre parameters (schema change).
- (Phase 4, open) Not modelled: wheel speeds / slip ratio (P4.5's optional flag), DRS, lateral
  load transfer, the normal-load share of centripetal force on banking, and the 2026
  energy store (2026 `p_max` is peak power; real deployment is energy-limited).
- (Phase 4, open) The QSS speed in `scripts/env_check.py` is a stub (centerline, no racing
  line); Phase 5's `qss/solver.py` replaces it. Re-run the Suzuka 10/10 test against it.
