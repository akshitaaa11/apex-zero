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
- (done 2026-12-03) Per-axle tyre parameters (car schema v3); aero balance 0.455 / 0.46.
- (Phase 4, open) Not modelled: wheel speeds / slip ratio (P4.5's optional flag), DRS, lateral
  load transfer, the normal-load share of centripetal force on banking, and the 2026
  energy store (2026 `p_max` is peak power; real deployment is energy-limited).
- (Phase 4, open) The QSS speed in `scripts/env_check.py` is a stub (centerline, no racing
  line); Phase 5's `qss/solver.py` replaces it. Re-run the Suzuka 10/10 test against it.
- (Phase 5, open) Speed-trace calibration gate (8 km/h) still not met after per-axle tyres,
  the QSS fixes and ERS: 12.92 km/h (2024), 15.28 km/h (2026). The error is a grip-vs-speed
  shape mismatch (QSS too fast in slow corners, too slow in fast ones; `docs/data.md`). A limit
  of 2 x the real top-10 lap-to-lap spread is proposed there (8.5 km/h at Suzuka 2024), not
  applied. Candidate fix: fit `load_sensitivity` as a fourth scale (P5.3 scope change, ask).
- (Phase 5, done 2026-12-03) Scripted-lap cross-check replaced by the grip-envelope check (P5.5);
  the QSS now agrees with the sim within 0.3 % on circles. The scripted QSS lap is an indicator.
- (Phase 5, open) The reference sim has no energy store: on straights it uses full `p_max`, while
  the QSS deploys ERS within the lap budget. Phase 6/7 must add the energy state (sim and
  batched) or the AI's straight-line speed will exceed what the QSS assumes.
- (Phase 5, open) Trail braking: the QSS is conservative near the lateral limit (sim/QSS up to
  1.14 at 90 % of the lateral limit); adding induced drag to braking made it optimistic
  (0.92-0.97) and was not kept.
- (Phase 5, open) 2026 Suzuka Q (OpenF1): 50 of 128 accurate laps have frozen car_data
  (all channels constant for tens of seconds, e.g. ANT's pole lap from 63 s in); such ghosts are
  refused. NOR's lap 16 is refused at -0.114 s lap-time error.
- (Phase 5, done 2026-12-03) Fast suite 51-53 s after moving the heavy new tests to `slow`.
- (done 2026-12-03) `build_hash` includes the reconstruction modules' source hashes.
- (open) Monza build check with the P7.4 rule (edge + 1.0 m): 98.96 % (min 99 %). The 66 samples
  beyond (1.04 %) are all at the Rettifilo (800-900 m) and Roggia (2100-2300 m) chicanes, up to
  1.6 m beyond the edge (kerb use by the feed's position line). Not loosened.
