# IMPLEMENTATION.md

The complete step-by-step development roadmap for **APEX ZERO**, written for Claude Code (and humans) to follow phase by phase.

**How to use this file**
- Work on phases **in order**. A phase starts only when its dependencies' acceptance criteria are met.
- Each task has an ID (`P2.3`). Reference it in commits: `feat(track): P2.3 periodic smoothing spline`.
- Tick `[x]` when a task meets the definition of done in `AGENTS.md` §9.
- Each phase ends with a **gate**: every acceptance criterion must pass before you move on.
- Workflows for each kind of task are in `SKILLS.md`. Conventions are in `AGENTS.md`.

**Data limits (decided 2026-11-28, ADR 0003/0004).** F1 position data is map-matched onto one
reference line: it carries **no lateral information**. So:
- ghosts have no line: ghost comparisons are **braking, speed and time only**;
- track edges come from measured external data (TUMFTM) where the layout matches, otherwise an
  assumed width, always labelled;
- QSS calibration (Phase 5) runs on a **minimum-curvature line within the track edges**, not on
  a ghost's line;
- line comparisons (`n` at entry/apex/exit, line overlays) are **AI-only** (AI vs AI, or the AI
  against the min-curvature reference line), never AI vs ghost.

**Seasons (decided 2026-11-28, ADR 0005).** Ghosts and telemetry are **2023+ via OpenF1** only.
No F1TV account or credentials anywhere. Official pre-2023 lap times (Ergast mirror, jolpi.ca)
may be shown as text only: never as a ghost, a calibration target or an AI comparison.

---

## Overview

| Phase | Name | Depends on | Main deliverable | Est. effort |
|---|---|---|---|---|
| 0 | Scaffolding and tooling | — | Repo skeleton, CI, CLI stub | 1–2 days |
| 1 | Data ingestion | 0 | Cached, validated sessions | 3–4 days |
| 2 | Track reconstruction | 1 | `TrackAsset` + glTF for Suzuka | 5–7 days |
| 3 | Ghost extraction | 2 | Validated driver ghosts | 2–3 days |
| 4 | Reference vehicle sim | 2 | NumPy dynamic bicycle model | 5–7 days |
| 5 | QSS solver and calibration | 3, 4 | Calibrated 2024 car | 3–5 days |
| 6 | Batched GPU sim | 4 | Torch sim with parity, ≥ 2M steps/s | 4–6 days |
| 7 | RL environment | 5, 6 | Gymnasium + vectorised env | 3–4 days |
| 8 | RL training | 7 | Agent that completes clean Suzuka laps | 7–14 days |
| 9 | Evaluation and analysis | 3, 8 | Corner-by-corner reports | 3–4 days |
| 10 | Replay export and 3D viewer | 9 | Three.js head-to-head viewer | 7–10 days |
| 11 | Multi-track and cross-era | 10 | 3+ tracks, era races | 4–6 days |
| 12 | Clips, polish and release | 11 | Clip renderer, docs, v1.0 | 4–6 days |

Critical path: 0 → 1 → 2 → 4 → 6 → 7 → 8 → 9 → 10. Phases 3 and 5 can run in parallel with 4 and 6.

---

## Phase 0: Scaffolding and tooling

**Goal:** a clean, reproducible repo where every later phase can drop in code and tests.

**Tasks**
- [x] **P0.1** Initialise the repo: `pyproject.toml` (uv, Python 3.12, `src/` layout, package `apex_zero`), the `.gitignore` (`data/`, `runs/`, `replays/`, `clips/`, `.env`, `viewer/node_modules`, `viewer/dist`), `.env.example`, MIT `LICENSE`.
- [x] **P0.2** Dependencies:
  - runtime: `numpy`, `scipy`, `pandas`, `pyarrow`, `pydantic>=2`, `pyyaml`, `typer`, `rich`, `structlog`, `httpx`, `trimesh`, `pygltflib`, `matplotlib`, `gymnasium`, `torch`, `tensorboard`
  - extras: `gpu` (CUDA torch index), `dev` (`pytest`, `pytest-cov`, `hypothesis`, `ruff`, `mypy`, `pandas-stubs`, `types-PyYAML`), `wandb` (optional)
- [x] **P0.3** Create the folder structure exactly as in `AGENTS.md` §3, with an `__init__.py` and a module docstring per package.
- [x] **P0.4** Tooling config: ruff (line length 100, rules `E,F,I,B,UP,N,SIM,NPY`), mypy strict for `src/`, and pytest markers `slow`, `gpu`, `network`.
- [x] **P0.5** `apex_zero/errors.py`, `utils/logging.py` (structlog), `utils/seeding.py`, `utils/units.py` (kph↔mps, deg↔rad, and the telemetry unit constants, filled in during P1).
- [x] **P0.6** CLI skeleton (`cli.py`, Typer) with subcommand groups `data`, `track`, `ghost`, `car`, `qss`, `train`, `eval`, `compare`, `export`, `clip`, `doctor`. `apex doctor` checks the Python version, torch, CUDA availability, cache dir permissions and the Node version.
- [x] **P0.7** `tests/unit/test_layering.py`: parse imports with `ast` and enforce the layer table in `AGENTS.md` §2.
- [x] **P0.8** Viewer scaffold: `viewer/` with Vite + TS + Three.js, ESLint, Prettier, Vitest, and a spinning-cube placeholder scene.
- [x] **P0.9** GitHub Actions CI: jobs `python` (ruff, mypy, pytest fast suite on ubuntu-latest, CPU torch) and `viewer` (lint, typecheck, test, build). Cache uv and pnpm.
- [x] **P0.10** Add the five docs files (`README.md`, `AGENTS.md`, `CLAUDE.md`, `SKILLS.md`, `IMPLEMENTATION.md`) and a `docs/decisions/0001-architecture.md` ADR.

**Deliverables:** a repo that installs with `uv sync --extra dev`, `apex --help` and `apex doctor` both work, and CI is green.

**Gate (acceptance criteria)**
- `uv run apex doctor` exits 0 on a clean machine (CUDA reported as optional).
- The quality gate in `AGENTS.md` §4 passes, both locally and in CI.
- The layering test fails when a forbidden import is added (check manually once).

---

## Phase 1: Data ingestion

**Goal:** reliable, cached, schema-validated access to positions and telemetry for any session from 2023 on (OpenF1; ADR 0005). _Originally FastF1 2018+, dropped: it needs a paid F1TV login._

**Dependencies:** Phase 0.

**Tasks**
- [x] **P1.1** `data/cache.py`: cache layout under `APEX_CACHE_DIR` and `APEX_PROCESSED_DIR/<year>/<event_slug>/<session>/`. Keys are deterministic. Metadata goes in `session_meta.json`.
- [x] **P1.2** `data/fastf1_loader.py` _(built, then removed 2026-11-28 with FastF1, ADR 0005; `data/openf1_loader.py` fills this role)_:
  - `load_session(year, event, session) -> SessionHandle` (resolves the event via the event schedule, enables the cache)
  - `iter_driver_laps(handle, driver=None, accurate_only=False)`
  - `export_processed(handle)`: per-driver, per-lap Parquet files for position (`SessionTime, X, Y, Z, Status`) and car data (`SessionTime, Speed, RPM, nGear, Throttle, Brake, DRS`), plus a lap table (`LapNumber, LapTime, Sector1-3, Compound, TyreLife, IsAccurate, PitIn/Out`).
- [x] **P1.3** `data/schemas.py`: column contracts and validators (dtypes, monotonic time, NaN budget ≤ 2% per channel per lap).
- [x] **P1.4** **Pin units and axes.** Write `tests/network/test_units.py`, which loads one known session and checks that the fastest lap's polyline length, after the unit conversion, is within 2% of the official circuit length. Record the conversion factor in `utils/units.py` as `FASTF1_POS_TO_M`. Do the same for OpenF1 (`OPENF1_POS_TO_M`), and check whether its axes match FastF1's, recording any transform.
  - _Done on OpenF1 (ADR 0002): units verified at Suzuka (−0.62 %) and Monza (−0.56 %). Confirmed independently against TUMFTM centerlines (scale 1.000). The FastF1 half was dropped with FastF1 (ADR 0005)._
- [x] **P1.5** `data/openf1_client.py`: an httpx client with base URL `https://api.openf1.org/v1`, endpoints `sessions`, `meetings`, `laps`, `location`, `car_data`, a token-bucket limit (~3 req/s), exponential backoff, and an on-disk cache keyed by URL hash. Map `session_key` to the FastF1 session.
- [x] **P1.6** CLI: `apex data fetch`, `apex data ls`, `apex data info <year> <event> <session>`.
- [x] **P1.7** Fixtures: a trimmed real lap (one driver, one lap, about 300 KB) and a synthetic session generator `tests/fixtures/synthetic.py` (ellipse and figure-eight tracks with noise and elevation, multiple "drivers").
- [x] **P1.8** Unit tests with fixtures (no network) and network tests marked.

**Deliverables:** `apex data fetch --year 2024 --event Japan --session Q` produces validated Parquet for all drivers.

_Delivered with OpenF1 as the source (ADR 0002): 2024 Suzuka Q, 20 drivers, 223 laps, 0 rejected. See `docs/data.md`._

**Gate**
- Fetching the same session twice makes zero network calls the second time.
- The unit-conversion test passes for at least 2 circuits (Suzuka plus one other) and both sources where they're available.
- Schema validation flags a deliberately corrupted fixture.
- Fast-suite coverage of `data/` ≥ 80% (network paths excluded).

---

## Phase 2: Track reconstruction

**Goal:** an accurate 3D `TrackAsset` (centerline, width, elevation, curvature, banking) and a glTF mesh, built only from data.

**Dependencies:** Phase 1. Workflow: `SKILLS.md` → *reconstruct-track*.

**Tasks**
- [x] **P2.1** `track/asset.py`: a `TrackAsset` frozen dataclass with arrays on a 1 m `s` grid: `s, x, y, z, psi, kappa, grade, bank, w_left, w_right`, plus `length`, `name`, `source_sessions`, `build_hash`, `params`. `.save(path)` and `.load(path)` (`.npz` + `meta.json`).
- [x] **P2.2** `track/frenet.py`: vectorised `world_to_frenet(points, s_hint=None, window_m=50)` (windowed, handles self-intersection) and `frenet_to_world(s, n)`, plus interpolation helpers for every asset channel at arbitrary `s` (periodic).
- [x] **P2.3** `track/centerline.py`: seed from the fastest accurate lap, run iterative median refinement (bins over `s`, 2–3 iterations), and fit a periodic smoothing spline, with smoothing params from `configs/tracks/<name>.yaml`.
- [x] **P2.4** Start/finish alignment: `s = 0` at the timing line (the interpolated position at lap start across fastest laps).
- [x] **P2.5** `track/width.py`: percentile-based left/right boundaries with priors, margin and smoothing. Exclude pit and out laps.
- [x] **P2.6** `track/elevation.py`: heavy z smoothing, `grade(s)`, vertical curvature, and an optional banking estimate (a regression of z on n per s window, clipped to ±10°).
- [x] **P2.7** `track/mesh.py`: generate a road ribbon (left/right boundaries at 1 m), kerb strips at corners (from curvature), a run-off plane, and centerline and boundary polylines as glTF nodes. Normals and UVs for a tiling asphalt texture. Export `track.glb`.
- [x] **P2.8** `track/reconstruct.py`: the orchestrator `build_track(config, sessions) -> TrackAsset`.
- [x] **P2.9** CLI: `apex track build`, `apex track inspect <name> [--debug]`. Inspect saves `docs/media/tracks/<name>_{xy,curvature,width,elevation}.png`.
- [x] **P2.10** `configs/tracks/suzuka.yaml`, with `self_intersecting: true` and the official length.
- [ ] **P2.11** Tests:
  - synthetic ellipse: centerline RMS < 0.5 m, length error < 0.2%, curvature error < 5% relative
  - synthetic figure-eight with elevation: correct `s` continuity through the crossing, z RMS < 0.5 m
  - property test (hypothesis): `frenet_to_world(world_to_frenet(p)) ≈ p` for points within 20 m of the line
  - real Suzuka (marked `slow` and `network`): length within 0.5% of official, ≥ 99% of fastest-lap points inside bounds
  - _Status (2026-11-18): all synthetic tests and the property test pass. The real Suzuka test is written and run: inside-bounds 100 % passes, length −0.502 % **fails** the ±0.5 % check (`docs/data.md`). Left unticked._

**Deliverables:** `data/processed/tracks/suzuka/{asset.npz, meta.json, track.glb}`, plus inspection plots.

_Status (2026-11-18): deliverables built from OpenF1 2024 Q; plots in `docs/media/tracks/`. Gate: synthetic tests pass; build 12–15 s (< 60 s); `track.glb` passes the Khronos glTF validator (0 errors, 0 warnings), road normals all point up, the ribbon is closed, and it renders in three.js (`docs/media/tracks/suzuka_glb_*.png`). Not met: Suzuka length −0.502 % vs ±0.5 % (kept failing by decision: the units are right, the reference line is shorter; `docs/data.md`). Widths: measured TUMFTM edges over 100 % of the lap (ADR 0004)._

**Gate**
- All synthetic tests pass. Suzuka passes the real-data checks.
- The track build takes < 60 s on a laptop CPU.
- `track.glb` opens correctly in a glTF viewer: no flipped normals, and the loop is closed.

---

## Phase 3: Ghost extraction

**Goal:** turn any driver's lap into a validated ghost aligned to the track asset.

**Dependencies:** Phase 2. Workflow: `SKILLS.md` → *extract-ghost*.

**Tasks**
- [x] **P3.1** `ghosts/ghost.py`: a `Ghost` dataclass with `t, s, x, y, z, speed, throttle, brake, gear, drs` at 50 Hz (no `n`: positions are map-matched, so a ghost has progress `s` but no line; `x, y, z` are the reference line's at `s`), plus meta (driver, team, year, session, lap number, official lap time, source versions, track build hash).
- [x] **P3.2** `ghosts/extract.py`: lap selection (`fastest`, number, nearest lap time) and the merge of position and car data (interpolation rules from `SKILLS.md`).
- [x] **P3.3** `ghosts/align.py`: windowed Frenet projection to `s` only (the lateral residual is a diagnostic, never stored as a line), monotone `s` (isotonic), exact start/finish crossing interpolation, and 50 Hz resampling. *Done differently:* plain PCHIP through the ~4 Hz fixes inherits OpenF1's timestamp jitter (~0.07 s RMS, `ds/dt` RMS 27 %), so `s(t)` is the integrated telemetry `Speed` plus a smooth (2 s, chosen from held-out positions) correction fitted to the projected fixes, with ±5 s of neighbouring-lap samples for the crossings (`docs/data.md`).
- [x] **P3.4** Validation: lap time within 0.075 s (3σ of the measured spread; was 0.05 s, changed with approval 2026-12-01, `docs/data.md`), ≥ 99% inside bounds (a projection sanity check here, not a line check), and the ghost within 5 m RMS of the raw projected positions (replaces `ds/dt` against `Speed` within 5%, which is circular once `s(t)` is built from `Speed`; limit from data, `docs/data.md`). Raise `GhostAlignmentError` with diagnostics if any check fails.
- [x] **P3.5** CLI: `apex ghost extract`, `apex ghost ls`, `apex ghost plot <id>` (speed, throttle and brake vs s).
- [x] **P3.6** Tests on the synthetic session (known ground-truth lap) and the trimmed real fixture.

**Deliverables:** ghosts for the 2024 Suzuka Q top 5.

**Gate**
- The top-5 ghosts pass validation.
- A synthetic ghost reproduces its ground-truth lap time within 0.01 s.

**Status (2026-12-01): Phase 3 complete; gate met.** Synthetic: -0.0007 s (target 0.01 s). 2024 Suzuka Q top 5 at ±0.075 s: VER -0.008, PER +0.013, NOR +0.033, SAI +0.051, ALO -0.004 s, all within 5 m of the raw positions and 100 % inside bounds (`tests/integration/test_ghosts.py`). Top 20: all 20 pass (largest MAG +0.060 s). The tolerance was 0.05 s; it is now 3σ of the measured spread (σ = 0.025 s, 162 laps, 2 tracks), approved 2026-12-01 (`docs/data.md`).

---

## Phase 4: Reference vehicle simulation (NumPy)

**Goal:** a correct, readable, deterministic single-car simulator that's the ground truth for everything else.

**Dependencies:** Phase 2 (track asset, read-only). Workflow: `SKILLS.md` → *modify-vehicle-physics*.

**Tasks**
- [x] **P4.1** `sim/params.py`: `CarParams` (SI units): mass, wheelbase, CG position `lf/lr`, `h_cg`, yaw inertia `Iz`, `track_width`, tyre coefficients (`B, C, E, mu0, load_sensitivity, Fz0`), `ClA`, `CdA`, `aero_balance`, `rho`, `P_max`, `F_brake_max`, `brake_bias`, `delta_max`, `delta_rate_max`, `v_min`. Load from `configs/cars/f1_<era>.yaml`.
- [x] **P4.2** `configs/cars/f1_2023.yaml`, `f1_2024.yaml`, `f1_2025.yaml` and `f1_2026.yaml`, for 2023–2026 only (earlier eras have no telemetry to calibrate against, ADR 0005): plausible public-domain-level estimates with min/max bounds per parameter, and comments on each assumption. (2026 regulations: lighter car, more electric power share, active aero. Model active aero as two `ClA/CdA` modes switched by a straight/corner flag from curvature.)
- [x] **P4.3** `sim/tyre.py`: simplified Pacejka lateral, longitudinal force from the demanded force capped by `μ·Fz`, friction-ellipse combined slip, load sensitivity, and low-speed blending.
- [x] **P4.4** `sim/aero.py`, `sim/powertrain.py` (power-limited drive, rear-wheel drive, brake split).
- [x] **P4.5** `sim/vehicle.py`: state `[s, n, dpsi, vx, vy, r]` plus the actuator states `delta, pedal` (wheel speeds optional, behind a flag: not implemented; longitudinal forces are demanded forces capped by friction), the curvilinear dynamic bicycle model (equations in `SKILLS.md` §5), longitudinal load transfer, grade and vertical-curvature effects on normal load, and banking on the lateral force balance.
- [x] **P4.6** `sim/integrator.py`: semi-implicit Euler (default, `dt = 0.01`) and RK4 (validation). Steering rate limiting and actuator first-order lag.
- [x] **P4.7** `sim/reference.py`: `ReferenceSim(track, params, dt)` with `reset(state)`, `step(action) -> state, info` (info: `ax, ay, slip_f, slip_r, Fz, offtrack`).
- [x] **P4.8** `scripts/env_check.py`: a scripted driver (pure pursuit with lookahead plus a PI speed controller tracking a target speed profile) to drive full laps.
- [x] **P4.9** Analytic tests (`AGENTS.md` §6.2): steady-state cornering, top speed, braking distance, grade, and a Euler vs RK4 agreement test at `dt = 0.005`.
- [x] **P4.10** Determinism test: bit-identical trajectories across runs.

**Deliverables:** the scripted driver completes a Suzuka lap in the reference sim, with a plot of speed vs s.

**Gate**
- Every analytic test is within tolerance.
- The scripted driver completes 10/10 laps without going off track at 90% of the QSS speed (the QSS speed can be stubbed with a constant-μ estimate until Phase 5).
- No NaN or inf in 10⁶ random-action steps (with resets on termination).

**Status (2026-12-02): Phase 4 complete; gate met.**
- Analytic tests (`tests/unit/sim/test_analytic.py`): steady-state cornering ay 4.0008 vs v²/R 4.0007 m/s² (tol 1 %), steer 0.03619 vs linear bicycle model 0.03611 rad (3 %); top speed 95.2513 vs 95.2513 m/s (0.2 %); braking 80→10 m/s 89.69 vs 89.75 m (1 %); 5 % grade g·sinθ to 1e-9 at every step of a run; bank, vertical curvature and load transfer to round-off; Euler vs RK4 at dt = 0.005 s: 0.06 m in s, 0.16 m in n after 10 s (tol 0.5 m).
- Scripted driver on Suzuka at 90 % of the stub QSS speed: 10/10 laps for each of f1_2023 … f1_2026 (`tests/integration/test_reference_sim.py`, slow; 107.8–107.9 s for 2023–2025, 113.0 s for 2026), max |n| 2.0 m, no off-track step. Plot: `docs/media/sim/suzuka_2024_scripted.png`. The QSS speed is a stub (`scripts/env_check.py`) until Phase 5.
- 10⁶ random-action steps, f1_2024 and f1_2026: 0 non-finite values (4291 / 4556 resets).
- Changes made while getting there, all physics-motivated and documented in the configs: aero balance 0.45 → 0.40 (at 0.45 the car oversteered at every speed), Pacejka E 0.95 → 0.5 (peak slip 8.4° → 6.1°, matching the stated 5–7°).
- Not met elsewhere: Monza 0/10 with the same driver (the asset's reference line runs beyond the measured edges in the chicanes, where widths are clamped; `docs/todo.md`).

---

## Phase 5: QSS lap-time solver and calibration

**Goal:** a fast physics bound on lap time, used to calibrate the car to real eras and to catch an AI that's impossibly fast.

**Dependencies:** Phases 3 and 4, and the unit/length question resolved (done 2026-11-28: the registration scale against TUMFTM is 1.000, so the units are right and the ~0.5 % shortfall is the reference line's path, `docs/data.md`). Workflow: `SKILLS.md` → *calibrate-car*.

**Tasks**
- [x] **P5.1** `qss/solver.py`: given a line `n(s)` (the P5.2 min-curvature line; never a ghost's line, which the data does not contain), compute the path curvature, then the velocity profile from (a) lateral-limit apex speeds with aero-dependent grip, (b) a forward pass under power, traction, drag and grade, and (c) a backward pass under braking, drag and grade. Use the g-g-v envelope from the same tyre, aero and powertrain functions as the sim. Integrate `t = ∫ ds / v`.
- [x] **P5.2** `qss/line_opt.py`: a minimum-curvature line within the track edges (quadratic programme; solved with a primal active-set box-QP on sparse matrices, no new dependency: `scipy.optimize.lsq_linear` took 10 s per solve and hit its iteration cap). This is **the** calibration line; it also serves as the reference line for AI line comparisons.
- [ ] **P5.3** `qss/calibrate.py`: on the P5.2 min-curvature line, fit `mu_scale`, `cl_a_scale` and `p_max_scale` to the target ghost's lap time plus its speed trace `v(s)` (speed and time only), within the bounds in the car config. Output `configs/cars/calibrated/<track>_<era>.yaml` and `calibration_report.json` (target, achieved, error %, speed RMS, params, hashes).
- [x] **P5.4** CLI: `apex qss solve`, `apex car calibrate`.
- [x] **P5.5** Grip-envelope check (replaces the scripted-lap cross-check, 2026-12-03): `qss/envelope.py`. On constant-radius circles of several radii, hold the sim car at the QSS-predicted speed and check that it sustains the lateral acceleration the QSS assumes; find the sim's own cornering limit (equilibrium of its equations on the stable branch) and report the sim/QSS ratio by speed; add a trail-braking turn-in case (quasi-steady: the sim's largest yaw-balanced deceleration on the circle vs the QSS's braking limit; time-domain: braking into a corner along the QSS profile). Criteria: cornering-limit ratio within 1 ± 0.02 on every radius; the QSS speed held for 15 s with lateral acceleration within 1 % wherever it is within the sim's limit; trail braking not more than 10 % optimistic in the QSS (sim/QSS ≥ 0.90). The scripted QSS lap (`env_check --qss`) is kept as an indicator only.
- [x] **P5.6** Tests: a constant-radius circle (an analytic lap time), a straight-plus-hairpin with known braking distance, and calibration recovering known params from a synthetic ghost generated by the sim itself.

**Deliverables:** a calibrated 2024 car for Suzuka, and a report.

**Gate**
- Calibration error ≤ 1.5% on lap time, and speed-trace RMS ≤ 8 km/h against the target ghost.
- Synthetic param recovery within 2% per parameter.
- The grip-envelope check (P5.5) meets its criteria.

**Status (2026-12-03): Phase 5 NOT complete; gate partly met.** After per-axle tyres (car schema v3, aero balance 0.455 / 0.46), QSS fixes (steady-cornering drive with load transfer and induced drag, shared brake pedal in corners, ERS deployment) and the 5 m curvature smoothing:
- Synthetic recovery: met (exact).
- Grip-envelope check (new P5.5): met. Cornering-limit ratio sim/QSS 0.9997-1.0033 on R = 20-130 m (2024 and 2026); the sim holds the QSS speed with lateral acceleration 1.000-1.002 of the QSS's; trail braking sim/QSS 0.989-1.138 (QSS conservative near the lateral limit); time-domain turn-in at 90 % of the QSS profile within 2 % of the QSS time (indicator; at 100 % the simple controller spins or runs wide).
- Calibration, lap time: met (2024 +0.011 %, 2026 +0.155 %).
- Calibration, speed trace: **not met**. 12.92 km/h (2024, was 12.67) and 15.28 km/h (2026, was 19.55) against 8 km/h. Three segments hold 65 % of the 2024 squared error: Esses (QSS -11 km/h, +0.49 s), Casio chicane (QSS apex 107 vs 90 km/h, -0.83 s), hairpin to Spoon (QSS apex 85 vs 74 km/h, -1.11 s): too fast in slow corners, too slow in fast ones, i.e. the model's grip-vs-speed shape differs from the car's; the three scales cannot change that shape. A proposed limit with evidence is in `docs/data.md` (not applied).
- P5.3 stays unticked (no accepted calibration); P5.5 ticked (grip-envelope check met).

**Done before Phase 5 (2026-12-02, at the user's request):** asset reference line = midpoint of the TUMFTM edges (TrackAsset v2; Suzuka 5809.0 m +0.035 %, Monza 5789.8 m -0.056 %); Monza scripted laps 10/10 (were 0/10); DRS for 2023-2025 (zones from OpenF1's DRS channel in the track configs, `cd_a` reduction); ghosts from other sessions are moved into the asset's frame (2026 Suzuka positions are offset by (9.1, -30.0) m from 2024); ghosts with frozen car channels are refused.

---

## Phase 6: Batched GPU simulation (PyTorch)

**Goal:** the same physics as the reference sim, vectorised over thousands of cars on the GPU.

**Dependencies:** Phase 4. Workflow: *modify-vehicle-physics*, *performance-profiling*.

**Tasks**
- [ ] **P6.1** `sim/batched/track_tensors.py`: upload the track asset channels as `float32` tensors, with periodic linear interpolation by gather (`idx = floor(s)`, `frac`).
- [ ] **P6.2** `sim/batched/vehicle.py`: tensorised dynamics with no data-dependent Python control flow (`torch.where`), and the state as a `(N, S)` tensor.
- [ ] **P6.3** `sim/batched/sim.py`: `BatchedSim(track, params, num_envs, device, dt)` with `reset(mask, states)` and `step(actions) -> states, info`. Partial resets by mask. A params tensor per env (for domain randomisation later).
- [ ] **P6.4** `torch.compile` the step function, with a fallback flag. Benchmark script `scripts/bench_sim.py`.
- [ ] **P6.5** `tests/gpu/test_parity.py`: the same initial states and action sequences (random and scripted) for 2,000 steps, with relative error < 1e-3 on every state component. The CPU-device variant of the batched sim runs in CI (non-GPU) at small N.
- [ ] **P6.6** `scripts/parity_bisect.py`: find the first divergent step and component.

**Deliverables:** a batched sim with a benchmark table in `docs/perf.md`.

**Gate**
- Parity passes on both CPU and CUDA.
- ≥ 2M env-steps/s at N = 4096 on an RTX 4090-class GPU (record the actual hardware in `docs/perf.md`; on smaller GPUs, ≥ 0.5M steps/s).
- No host-device sync inside `step` (checked with `torch.cuda.set_sync_debug_mode("error")` in a test).

---

## Phase 7: RL environment

**Goal:** Gymnasium-compatible single and vectorised environments with a well-designed observation, action and reward.

**Dependencies:** Phases 5 and 6.

**Tasks**
- [ ] **P7.1** `env/observation.py`:
  - ego: `vx, vy, r, n / half_width, dpsi, last_action (2), slip_f, slip_r`
  - lookahead at configurable distances (default 11 points, 10–300 m): `kappa`, `w_left`, `w_right`, `grade`, plus optional `bank`
  - normalisation constants from config, with running mean/variance handled in the RL layer
- [ ] **P7.2** Action: `[steer, pedal] ∈ [-1,1]²`, with steering rate limiting in the sim. Action repeat of 5 (20 Hz policy over a 100 Hz sim).
- [ ] **P7.3** `env/reward.py`: `r = w_p·Δs/Δs_ref + w_off·offtrack + w_sr·|Δsteer|² + w_time·(−dt)`. Δs is unwrapped across the finish line. Rewards are returned as components in `info` for logging.
- [ ] **P7.4** `env/termination.py`: off-track beyond tolerance (**track limit = measured edge + half a car width**; kerb allowances only from explicit per-corner entries in `configs/tracks/<name>.yaml`, never inferred from the feed's reference line, which is not a car; where the asset's width is clamped because the reference line runs beyond an edge, use the measured edge position instead, see `edges_line_outside_frac`), going backwards for more than 2 s, speed < 2 m/s for more than 3 s, physics NaN guard, and a time limit. Lap-completion detection only on a forward `s` wrap after passing ≥ 95% of `L` (anti-exploit).
- [ ] **P7.5** `env/racing_env.py`: `RacingEnv(gymnasium.Env)` on the reference sim, for debugging, tests and eval.
- [ ] **P7.6** `env/vec_env.py`: `TorchVecEnv` on the batched sim, auto-reset, and start-state sampling (random `s`, random `n` within ±30% of the width, speed from 0.5–1.0 × the QSS speed at `s`, small heading noise).
- [ ] **P7.7** Tests: Gymnasium `check_env` on `RacingEnv`; obs/reward parity between `RacingEnv` and `TorchVecEnv` for identical seeds; lap-completion logic (including a reverse-crossing exploit attempt, which must not count); reward unwrap at `s` wrap.

**Deliverables:** envs ready for training, and `scripts/env_check.py` updated to drive through the env API.

**Gate**
- `check_env` passes. Parity between the single and vec envs holds.
- The scripted driver through the env gets a lap time within 5% of QSS.
- The exploit tests pass.

---

## Phase 8: RL training

**Goal:** an agent that reliably completes clean, fast laps of Suzuka in the calibrated car.

**Dependencies:** Phase 7. Workflows: *train-agent*, *debug-rl-agent*.

**Tasks**
- [ ] **P8.1** `rl/networks.py`: separate actor and critic MLPs (3×256, SiLU, orthogonal init), a tanh-squashed Gaussian with state-independent log-std, and a correct log-prob correction.
- [ ] **P8.2** `rl/ppo.py`: a GPU-native PPO (CleanRL-style) with GAE, clipped objective, value clipping (optional), advantage normalisation, grad-norm clip, KL early stop, and running observation normalisation plus reward scaling.
- [ ] **P8.3** `rl/train.py`: the loop, TensorBoard logging (and W&B optional), checkpoints (`latest.pt`, `best.pt` by eval lap time, a ring buffer of the last 5), resume, and `summary.json` (git SHA, config hash, calibration hash, track hash, hardware).
- [ ] **P8.4** `rl/curriculum.py`: stages A → B → C (`SKILLS.md` §7), advanced on metrics (completion rate ≥ 90% → next stage).
- [ ] **P8.5** `rl/evaluate.py`: deterministic policy (mean action), flying-lap protocol (one out-lap, then timed laps), and track-limit validation of every timed lap.
- [ ] **P8.6** `rl/sac.py`: a SAC baseline on the same vec env, for comparison (lower priority).
- [ ] **P8.7** Optional domain randomisation (±3% grip, ±2% power) for robustness, off by default for headline runs.
- [ ] **P8.8** Configs: `configs/training/smoke.yaml` (CPU, 64 envs, 2 min), `suzuka_ppo.yaml` (full).
- [ ] **P8.9** Tests: PPO learns `Pendulum`-like toy dynamics (a fast CPU sanity check), a smoke training run improves progress by > 50% in 2 minutes on CPU (marked `slow`), and checkpoint save/load round-trip.

**Deliverables:** `runs/suzuka_ppo_v1/` with `best.pt`, curves and summary.

**Gate**
- Eval completion rate is 100% over 20 laps, with all laps inside track limits.
- Best AI lap time is within 3% of the calibrated QSS bound **and** not faster than the QSS bound on its own line by more than 0.3% (anything faster is an exploit, so go to *debug-rl-agent*).
- Training is reproducible: two seeds land within 1% of each other's lap time.

---

## Phase 9: Evaluation and analysis

**Goal:** turn laps into a corner-by-corner story that holds up.

**Dependencies:** Phases 3 and 8. Workflow: *compare-laps*.

**Tasks**
- [ ] **P9.1** `analysis/delta.py`: time-at-distance curves and Δt(s) between any two laps (agent or ghost).
- [ ] **P9.2** `analysis/corners.py`: curvature-threshold detection, merging, and naming from the track config. Add Suzuka corner names (Turn 1–2, the S Curves, Dunlop, Degner 1 and 2, Hairpin, Spoon, 130R, Casio Triangle).
- [ ] **P9.3** `analysis/metrics.py`: for every lap, brake point, entry/min/exit speed, apex `s` (from the speed minimum) and time gained per corner, with uncertainty bands from the ghost sample spacing. Line `n` at entry/apex/exit only for AI laps (AI vs AI, or vs the min-curvature line); never reported for a ghost.
- [ ] **P9.4** `analysis/report.py`: `analysis.json`, `report.md`, figures (speed vs s, Δt vs s; per-corner line overlay for AI laps only), and an automatic headline sentence for the biggest gain and its cause.
- [ ] **P9.5** CLI: `apex compare`, and `apex eval --ghosts ... --export` to chain eval → analysis → export.
- [ ] **P9.6** Tests: synthetic laps with known differences (a later brake point by 10 m, +5 km/h minimum speed) are detected correctly, and the delta sign convention is documented and tested.

**Deliverables:** `reports/suzuka_ai_vs_VER/` with JSON, markdown and figures.

**Gate**
- Synthetic difference detection is exact within the sample resolution.
- The report for AI vs VER includes the calibration report and its uncertainty notes.

---

## Phase 10: Replay export and 3D viewer

**Goal:** a smooth, honest, good-looking 3D head-to-head.

**Dependencies:** Phase 9. Workflows: *export-replay*, *viewer-feature*.

**Tasks: export (Python)**
- [ ] **P10.1** `export/replay_format.py`: a Pydantic schema for `manifest.json`, the binary layout, and `REPLAY_FORMAT_VERSION = 1`.
- [ ] **P10.2** `export/exporter.py`: deterministic agent lap → world poses (yaw from the track `psi + dpsi`; pitch from grade; roll from bank plus a small lateral-g roll term for visuals only, flagged as such), ghosts → poses, 50 Hz float32 binaries, glTF track copy, `analysis.json` (decimated). Enforces the credibility invariants.
- [ ] **P10.3** Tests: schema round-trip, refusal without a calibration report, pose continuity (no yaw jumps across the 2π wrap).

**Tasks: viewer (TypeScript)**
- [ ] **P10.4** `replay/schema.ts` (mirrors Python), `loader.ts` (fetch, or drag-and-drop a folder or zip), `interpolate.ts` (binary search on t plus slerp for orientation).
- [ ] **P10.5** `scene/track.ts`: load `track.glb`, asphalt and kerb materials, a sky, a directional light with shadows, and a ground plane.
- [ ] **P10.6** `scene/car.ts`: a generic low-poly open-wheel car model (original geometry, no liveries), colour per car, driver-code label sprite, and an era badge.
- [ ] **P10.7** `scene/trails.ts`: line trails coloured by speed or by car, with a toggle. Only the AI has a line; ghost trails follow the reference line and are drawn as progress markers, not as a racing line.
- [ ] **P10.8** Cameras: chase (spring-damped follow), TV (auto-switching fixed positions along the track by `s`), and top-down (orthographic).
- [ ] **P10.9** UI: timeline scrubber with corner markers, a play/pause/speed control (0.25×–4×), a live delta bar (AI vs the selected ghost), a corner table (from `analysis.json`), and a permanent honesty label.
- [ ] **P10.10** `record/`: MediaRecorder capture of the canvas to WebM (in-browser clip capture).
- [ ] **P10.11** Keyboard controls (README table), and `?debug=1` for the stats overlay.
- [ ] **P10.12** Vitest: schema parse, interpolation accuracy, delta lookup.

**Deliverables:** `pnpm --dir viewer dev` plays `replays/suzuka_ai_vs_ver/` with the AI and 3+ ghosts.

**Gate**
- 60 fps at 1080p with 1 AI car and 5 ghosts on a mid-range laptop GPU.
- Ghost lap times shown in the UI match the official times to 0.01 s.
- Cars sit on the road surface everywhere: max vertical error < 5 cm, visually verified at the 3 highest-grade points.
- Screenshots saved in `docs/media/` and linked from the README.

---

## Phase 11: Multi-track and cross-era racing

**Goal:** generalise beyond Suzuka and enable 2023-vs-2026 style matchups (ghosts are 2023+ only, ADR 0005; earlier official times may appear as text).

**Dependencies:** Phase 10. Workflows: *add-new-track*, *cross-era-race*.

**Tasks**
- [ ] **P11.1** Add at least 3 more tracks with different character: Monaco (tight, low speed), Monza (power), Silverstone (fast sweeps). Run the full pipeline per track.
- [ ] **P11.2** A reference-build mechanism: ghosts from any season are aligned to a chosen track build, with the layout check (≥ 98% inside bounds, length within 0.5%) and a clear refusal message when it fails.
- [ ] **P11.3** Era car configs (2023+), calibrated per track and era where reference data exists. Store the calibration matrix in `docs/calibration.md`.
- [ ] **P11.4** The optional era-normalisation mode, clearly labelled in the viewer and in clips.
- [ ] **P11.5** Multi-track training: one policy across tracks (track ID not in the observation, so it relies on lookahead features), compared with per-track policies. Report the generalisation gap.
- [ ] **P11.6** The viewer shows the year badge per car and has an era filter.
- [ ] **P11.7** Tests: the layout-change refusal (a synthetic track with a moved chicane), and normalisation math.

**Deliverables:** "2023 VER vs 2026 pole vs AI at Suzuka", plus 3 other tracks with replays.

**Gate**
- Every new track passes the Phase 2 real-data checks and the Phase 8 completion gate.
- Cross-era replays pass the layout check or refuse with a clear message.

---

## Phase 12: Clips, polish and release

**Goal:** make it easy to share and easy for others to run and contribute to.

**Dependencies:** Phase 11. Workflow: *make-clip*.

**Tasks**
- [ ] **P12.1** `apex clip`: a headless renderer (Playwright + Chromium driving the viewer in deterministic frame-step mode via `?render=1`), frame capture, and an ffmpeg encode (`libx264 -preset veryfast -crf 18 -pix_fmt yuv420p`).
- [ ] **P12.2** Presets: `full-lap`, `corner`, `split-screen`, `topdown-lines`, `vertical-9x16`. A title card and an end card with the honesty label and data credits.
- [ ] **P12.3** An auto-story: `apex story --track suzuka --vs VER` picks the top 3 corners by |Δt| and renders a 30–45 s montage.
- [ ] **P12.4** Optionally deploy a static viewer build (GitHub Pages) with 2–3 bundled demo replays (small, decimated).
- [ ] **P12.5** Docs: finish the README with real screenshots and GIFs, `docs/physics.md` (model and assumptions), `docs/data.md` (sources, limits, units), `docs/fairness.md` (calibration methodology), and `CONTRIBUTING.md`.
- [ ] **P12.6** Release hygiene: pinned versions in `uv.lock` and `pnpm-lock.yaml`, `CHANGELOG.md`, a v1.0.0 tag, and pretrained checkpoints published as release assets (if within data terms).
- [ ] **P12.7** An end-to-end test (`slow`): synthetic track → ghost → calibrate → smoke train → eval → export → headless render of 2 s.

**Deliverables:** v1.0.0, 3+ shareable clips, and a public demo viewer.

**Gate**
- A fresh clone gets to the first replay by following the README only (tested on a clean machine or container).
- The end-to-end test passes in under 10 minutes on CPU.
- Every published clip carries the honesty label and data credits.

---

## Cross-cutting requirements

| Area | Requirement |
|---|---|
| Reproducibility | Every artefact (track, ghost, calibration, run, replay) records its input hashes, git SHA and tool versions. |
| Determinism | Fixed seeds give identical CPU results. GPU results are reproducible within float tolerance. |
| Observability | structlog JSON logs, TensorBoard for training, and timing logs for every pipeline stage. |
| Performance | Budgets in `AGENTS.md` §7, tracked in `docs/perf.md`. |
| Credibility | Invariants in `AGENTS.md` §7 are enforced in code, not just in docs. |
| Legal | No F1 or team IP assets. Data credits on every output. |

## Risk register

| Risk | Impact | Mitigation |
|---|---|---|
| Position data too noisy or sparse for a clean rebuild | Bad track, bad comparisons | Multi-lap, multi-driver fusion; median refinement; synthetic ground-truth tests; FP sessions as extra input |
| Units or axes misread | Everything wrong in scale | P1.4 pinning tests against official lengths |
| Self-intersecting tracks (Suzuka) | Projection jumps | Windowed Frenet projection with `s` continuity |
| Car model too simple or miscalibrated | "AI beat VER" is meaningless | QSS calibration plus speed-trace fit; the QSS bound as an exploit detector; published calibration report |
| RL exploits (cutting, physics glitches) | Fake results | Strict termination, lap-validity checks, the QSS-bound check, regression tests |
| GPU throughput too low | Slow iteration | Batched sim, `torch.compile`, no host syncs, smaller-N fallback |
| Data access or terms change | Pipeline breaks | Aggressive caching, pinned versions, schema tests, no redistribution of raw data |
| Cross-era layout changes | Invalid comparisons | Layout check with refusal |
| Positions are map-matched (no lateral info) | Ghost lines and observed widths are meaningless | Ghosts compared on braking, speed, time only; measured external edges (ADR 0004); assumed widths labelled |

## Milestone demos

1. **M1 (end of Phase 2):** a rotating 3D Suzuka rebuilt from data, with an elevation profile plot.
2. **M2 (end of Phase 5):** "Physics-optimal lap vs VER", a QSS speed trace overlaid on real telemetry.
3. **M3 (end of Phase 8):** the AI completing a clean Suzuka lap, from training-curve GIFs to a first lap.
4. **M4 (end of Phase 10):** **the hook clip**, "I trained an AI to drive Suzuka, then raced it against Verstappen's real pole lap."
5. **M5 (end of Phase 11):** the cross-era showdown, 2023 vs 2026 vs AI.
