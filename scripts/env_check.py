"""Scripted driver for the reference sim (P4.8): drive full laps and plot speed vs s.

    uv run python scripts/env_check.py --track suzuka --era 2024 --laps 10 \
        --plot docs/media/sim/suzuka_2024_scripted.png

The driver is deliberately simple and has no knowledge of the car beyond its geometry:

- **Steering**: pure pursuit on the centerline, pushed inside the measured edges where it
  comes closer than ``EDGE_MARGIN_M`` to one: ``n_t(s) = clip(0, -w_right + m, w_left - m)``.
  The asset's centerline is the feed's reference line, which runs along or beyond a measured
  edge in places (Suzuka: 327 of 5800 samples have under 1.5 m to one edge; ``docs/todo.md``).
  (Tracking the middle of the edges everywhere was tried and was worse: the midline wanders
  by up to 4 m and unsettled the car at the hairpin.) The target point lies ``Ld``
  ahead (``Ld = max(LD_MIN_M, LD_TIME_S * vx)``); its lateral position in the car frame is the
  offset/heading error plus the centerline's own bend over ``Ld`` (curvature integrated
  twice). Road-wheel angle ``delta = atan(2 L y_t / Ld^2) - KN_I * integral((n - n_t) dt)``;
  the slow integral removes the steady offset that understeer leaves at high lateral acceleration.
  Yaw-rate feedback ``+ K_YAW (vx kappa_pp - r)`` (``kappa_pp = 2 y_t / Ld^2``, the path
  curvature pure pursuit asks for) countersteers when the rear steps out, as a driver does.
  The steer angle is clamped so the front slip angle never exceeds the tyre's peak (past it
  the force drops, and more lock only pushes the car wider).
- **Speed**: a PI controller on ``vx`` tracking ``fraction * v_qss(s + vx * PREVIEW_S)``.
- **Slip awareness** (what a driver feels): the pedal is scaled down as the larger slip angle
  (estimated from ``vx, vy, r, delta`` in the state) approaches the tyre's peak slip angle,
  so the driver does not trail-brake or power out of a corner beyond the grip that is left.
  **Traction control**: throttle is capped so the drive force stays below
  ``TRACTION_FRACTION`` of the rear axle's grip at the current speed (``axle_grip``), as a
  driver feeds in power out of slow corners.
- **Target profile** ``v_qss(s)``: a **stub** of the Phase 5 QSS solver on the centerline (the
  gate allows one). Grip per axle is ``mu(Fz) Fz`` with the sim's load sensitivity at the
  axle's static + aero load (``tyre.mu_of_load``). Lateral limit: the largest ``v`` with
  ``v^2 |kappa| <= ay_max(v)``, where ``ay_max`` is set by whichever axle saturates first
  (front needs ``m ay lr / L``, rear ``m ay lf / L``). Then a forward pass with power-,
  rear-traction- and drag-limited acceleration and a backward pass with friction- and
  brake-limited deceleration (grade included), each limited by the friction circle: only
  ``sqrt(1 - u^2)`` of the grip is left for the pedal, ``u = v^2 |kappa| / ay_max(v)`` the
  lateral usage. Not included: load transfer, a racing line. A first version used a single
  ``mu = mu0``; it overestimated corner speed by ~10 % (it ignores load sensitivity), which put
  "90 %" at the grip limit.

``--qss`` (P5.5 cross-check): the driver follows the QSS min-curvature line (``qss/line_opt``)
and ``fraction`` of its QSS speed profile (``qss/solver``) instead of the stub; a lap counts for
the cross-check if the car does not spin (|dpsi| < 0.5 rad), and the script prints the sim lap
time against the QSS lap time (tolerance 3 %). The line touches the edges, so "offtrack"
steps are expected there.

A lap counts if the car crosses the line once more without ``offtrack`` (CG beyond an edge)
and within ``3 x`` the stub lap time. Laps start at ``s = 0`` with seeded perturbations of the
offset, heading and speed.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from apex_zero.sim.params import CarParams, G, load_car_params
from apex_zero.sim.reference import ReferenceSim
from apex_zero.sim.vehicle import DPSI, VX, N, TrackProfile

FloatArray = NDArray[np.float64]

LD_MIN_M = 12.0
LD_TIME_S = 0.3
EDGE_MARGIN_M = 1.5  # half the car's width plus clearance
KN_I = 0.004  # rad of steer per m*s of integrated lateral offset (removes understeer drift)
K_YAW = 0.05  # rad of steer per rad/s of yaw-rate error
PREVIEW_S = 0.25
KP = 0.6  # pedal per m/s
KI = 0.3  # pedal per m
TRACTION_FRACTION = 0.75
SLIP_FADE = (0.4, 0.8)  # pedal fades from full to zero between these fractions of peak slip


def peak_slip_angle(p: CarParams) -> float:
    """Slip angle [rad] at which the Pacejka lateral force peaks (nominal load)."""
    from apex_zero.sim.tyre import pacejka_lateral

    a = np.linspace(1e-4, 0.5, 5000)
    t = p.tyre_f  # the front limits steering
    return float(a[np.argmax([pacejka_lateral(float(x), t.fz0, t) for x in a])])


def axle_grip(p: CarParams, v: FloatArray, cl_a: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Front and rear axle friction force capacity [N] at speed ``v`` (static + aero load)."""
    from apex_zero.sim.tyre import mu_of_load

    down = 0.5 * p.rho * cl_a * v * v
    fzf = p.mass * G * p.lr / p.wheelbase + p.aero_balance * down
    fzr = p.mass * G * p.lf / p.wheelbase + (1.0 - p.aero_balance) * down
    mu_f = np.vectorize(lambda f: mu_of_load(float(f), p.tyre_f))
    mu_r = np.vectorize(lambda f: mu_of_load(float(f), p.tyre_r))
    return mu_f(fzf / 2) * fzf, mu_r(fzr / 2) * fzr


def qss_stub(track: TrackProfile, p: CarParams, ds: float = 1.0) -> tuple[FloatArray, FloatArray]:
    """Stub speed profile ``(s, v)`` on a ``ds`` grid (module docstring)."""
    s = np.arange(0.0, track.length, ds)
    rows = [track.lookup(float(x)) for x in s]
    kappa = np.array([r[0] for r in rows])
    grade = np.array([r[1] for r in rows])
    straight = p.active_aero & (np.abs(kappa) < p.active_aero_kappa_max)
    v_top = (2.0 * p.p_max / (p.rho * p.cd_a_straight)) ** (1.0 / 3.0)
    vg = np.linspace(1.0, v_top, 400)
    v_lat = np.full(len(s), v_top)
    ay_tab = {}
    for mode in (True, False):
        cl = p.cl_a_straight if mode else p.cl_a
        gf, gr = axle_grip(p, vg, np.full_like(vg, cl))
        ay_tab[mode] = np.minimum(
            gf / (p.mass * p.lr / p.wheelbase), gr / (p.mass * p.lf / p.wheelbase)
        )
    for i in range(len(s)):
        ok = vg * vg * abs(kappa[i]) <= ay_tab[bool(straight[i])]
        v_lat[i] = vg[ok].max() if ok.any() else vg[0]
    cl_a = np.where(straight, p.cl_a_straight, p.cl_a)
    cd_a = np.where(straight, p.cd_a_straight, p.cd_a)

    def left(i: int, v: float) -> float:
        """Fraction of grip left for the pedal at ``s[i]`` and speed ``v`` (friction circle)."""
        u = v * v * abs(kappa[i]) / float(np.interp(v, vg, ay_tab[bool(straight[i])]))
        return math.sqrt(max(0.0, 1.0 - min(u, 1.0) ** 2))

    v = v_lat.copy()
    for _ in range(2):  # two laps of passes so the profile is periodic
        for i in range(len(s)):  # forward: acceleration limits
            j = (i + 1) % len(s)
            vi = max(v[i], 1.0)
            _, grip_r = axle_grip(p, np.array([vi]), np.array([cl_a[i]]))
            drag = 0.5 * p.rho * cd_a[i] * vi * vi
            drive = min(p.p_max / vi, float(grip_r[0]) * left(i, vi))
            a = (drive - drag) / p.mass - G * grade[i]
            v[j] = min(v[j], math.sqrt(max(vi * vi + 2.0 * ds * a, 1.0)))
        for i in range(len(s) - 1, -1, -1):  # backward: braking limits
            j = (i + 1) % len(s)
            vj = v[j]
            gf, gr = axle_grip(p, np.array([vj]), np.array([cl_a[j]]))
            drag = 0.5 * p.rho * cd_a[j] * vj * vj
            brake = min(p.f_brake_max, float(gf[0] + gr[0])) * left(j, vj)
            a = (brake + drag) / p.mass + G * grade[j]
            v[i] = min(v[i], math.sqrt(vj * vj + 2.0 * ds * a))
    return s, v


def n_line(row: tuple[float, float, float, float, float, float]) -> float:
    """Driver's target offset [m] from a ``TrackProfile.lookup`` row (module docstring)."""
    lo, hi = -row[5] + EDGE_MARGIN_M, row[4] - EDGE_MARGIN_M
    return 0.5 * (lo + hi) if lo > hi else min(max(0.0, lo), hi)


@dataclass
class ScriptedDriver:
    """Pure pursuit + PI speed control (module docstring)."""

    track: TrackProfile
    params: CarParams
    s_grid: FloatArray
    v_target: FloatArray
    dt: float
    line_n: tuple[FloatArray, FloatArray] | None = None
    integral: float = 0.0
    n_integral: float = 0.0
    alpha_peak: float = 0.0

    def __post_init__(self) -> None:
        self.alpha_peak = peak_slip_angle(self.params)

    def target_n(self, s: float, row: tuple[float, float, float, float, float, float]) -> float:
        """Target offset: the given line (QSS mode) or the centerline kept off the edges."""
        if self.line_n is None:
            return n_line(row)
        return float(np.interp(s % self.track.length, *self.line_n, period=self.track.length))

    def target_speed(self, s: float) -> float:
        return float(
            np.interp(s % self.track.length, self.s_grid, self.v_target, period=self.track.length)
        )

    def action(self, x: FloatArray) -> FloatArray:
        s, n, dpsi, vx = float(x[0]), float(x[N]), float(x[DPSI]), float(x[VX])
        ld = max(LD_MIN_M, LD_TIME_S * vx)
        # lateral position of the centerline point at s + ld, in the frame of the car
        k = 8
        bend = 0.0
        for i in range(k):
            u = (i + 0.5) * ld / k
            bend += (ld - u) * self.track.lookup(s + u)[0] * (ld / k)
        row_t = self.track.lookup(s + ld)
        n_target = self.target_n(s + ld, row_t)
        y_t = (n_target - n) * math.cos(dpsi) - ld * math.sin(dpsi) + bend
        row_0 = self.track.lookup(s)
        n_err = n - self.target_n(s, row_0)
        self.n_integral = min(max(self.n_integral + n_err * self.dt, -10.0), 10.0)
        kappa_pp = 2.0 * y_t / (ld * ld)
        delta = (
            math.atan(self.params.wheelbase * kappa_pp)
            - KN_I * self.n_integral
            + K_YAW * (vx * kappa_pp - float(x[5]))
        )
        beta_f = math.atan2(float(x[4]) + self.params.lf * float(x[5]), max(vx, self.params.v_min))
        delta = min(max(delta, beta_f - self.alpha_peak), beta_f + self.alpha_peak)
        steer = delta / self.params.delta_max
        err = self.target_speed(s + vx * PREVIEW_S) - vx
        self.integral = min(max(self.integral + err * self.dt, -2.0), 2.0)
        pedal = KP * err + KI * self.integral
        from apex_zero.sim.tyre import slip_angles

        a_f, a_r = slip_angles(vx, float(x[4]), float(x[5]), float(x[6]), self.params)
        use = max(abs(a_f), abs(a_r)) / self.alpha_peak
        lo, hi = SLIP_FADE
        pedal *= min(max((hi - use) / (hi - lo), 0.0), 1.0)
        if pedal > 0.0:
            v = max(vx, self.params.v_min)
            _, grip_r = axle_grip(self.params, np.array([v]), np.array([self.params.cl_a]))
            pedal = min(pedal, TRACTION_FRACTION * float(grip_r[0]) * v / self.params.p_max)
        return np.array([min(max(steer, -1.0), 1.0), min(max(pedal, -1.0), 1.0)])


@dataclass(frozen=True)
class LapResult:
    completed: bool
    lap_time_s: float
    offtrack_steps: int
    s: FloatArray
    v: FloatArray
    max_abs_n: float
    max_abs_dpsi: float = 0.0


def drive_lap(
    track: TrackProfile,
    params: CarParams,
    fraction: float,
    rng: np.random.Generator,
    dt: float = 0.01,
    profile: tuple[FloatArray, FloatArray] | None = None,
    line_n: tuple[FloatArray, FloatArray] | None = None,
) -> LapResult:
    """One lap from ``s = 0`` at ``fraction`` of the stub QSS speed (seeded perturbations)."""
    s_grid, v_qss = profile if profile is not None else qss_stub(track, params)
    v_tgt = fraction * v_qss
    driver = ScriptedDriver(track, params, s_grid, v_tgt, dt, line_n=line_n)
    sim = ReferenceSim(track, params, dt)
    x = sim.reset(
        np.array(
            [
                0.0,
                rng.uniform(-1.5, 1.5),
                rng.uniform(-0.03, 0.03),
                v_tgt[0] * rng.uniform(0.9, 1.0),
                0.0,
                0.0,
            ]
        )
    )
    t_limit = 3.0 * float(np.sum(np.diff(np.append(s_grid, track.length)) / v_tgt))
    ss, vs, off, max_n, max_dpsi = [float(x[0])], [float(x[VX])], 0, 0.0, 0.0
    for k in range(int(t_limit / dt)):
        x, info = sim.step(driver.action(x))
        off += int(bool(info["offtrack"]))
        max_n = max(max_n, abs(float(x[N])))
        max_dpsi = max(max_dpsi, abs(float(x[DPSI])))
        if not np.all(np.isfinite(x)):
            break
        if info["lap_crossed"]:
            return LapResult(
                off == 0, (k + 1) * dt, off, np.array(ss), np.array(vs), max_n, max_dpsi
            )
        ss.append(float(x[0]))
        vs.append(float(x[VX]))
    return LapResult(False, float("nan"), off, np.array(ss), np.array(vs), max_n, max_dpsi)


def qss_target(name: str, params: CarParams) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    """P5.5: the QSS speed profile and line on the min-curvature line, on the reference ``s``.

    Returns:
        ``(s_ref, v, n, lap_time_s)`` sorted by ``s_ref``.
    """
    from apex_zero.config.paths import resolve_paths
    from apex_zero.qss.line_opt import min_curvature_line
    from apex_zero.qss.solver import drs_on_line, solve_qss
    from apex_zero.track.asset import TrackAsset
    from apex_zero.track.reconstruct import load_track_config, track_dir

    root = Path(__file__).resolve().parents[1]
    cfg = load_track_config(root / "configs" / "tracks" / f"{name}.yaml")
    asset = TrackAsset.load(track_dir(resolve_paths(), name))
    line = min_curvature_line(asset)
    zones = [(z.start_m, z.end_m) for z in cfg.drs_zones]
    res = solve_qss(line, params, drs_on_line(line, zones, asset.length))
    order = np.argsort(line.s_ref, kind="stable")
    return line.s_ref[order], res.v[order], line.n[order], res.lap_time_s


def profile_from_asset_name(name: str) -> TrackProfile:
    """The built asset of ``name`` plus the DRS zones of ``configs/tracks/<name>.yaml``."""
    from apex_zero.config.paths import resolve_paths
    from apex_zero.track.asset import TrackAsset
    from apex_zero.track.reconstruct import load_track_config, track_dir

    root = Path(__file__).resolve().parents[1]
    cfg = load_track_config(root / "configs" / "tracks" / f"{name}.yaml")
    zones = [(z.start_m, z.end_m) for z in cfg.drs_zones]
    return TrackProfile.from_asset(TrackAsset.load(track_dir(resolve_paths(), name)), zones)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--track", default="suzuka")
    ap.add_argument("--era", type=int, default=2024)
    ap.add_argument("--laps", type=int, default=10)
    ap.add_argument("--fraction", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", type=Path, default=None)
    ap.add_argument(
        "--qss",
        action="store_true",
        help="P5.5 cross-check: follow the QSS min-curvature line and profile",
    )
    ap.add_argument("--car", type=Path, default=None, help="car config (default f1_<era>)")
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    params = load_car_params(a.car or root / "configs" / "cars" / f"f1_{a.era}.yaml")
    track = profile_from_asset_name(a.track)
    line_n = None
    if a.qss:
        s_ref, v_q, n_q, stub_time = qss_target(a.track, params)
        profile = (s_ref, v_q)
        line_n = (s_ref, n_q)
        kind = "QSS"
    else:
        profile = qss_stub(track, params)
        stub_time = float(np.sum(1.0 / profile[1]))
        kind = "stub QSS"
    rng = np.random.default_rng(a.seed)
    results = [
        drive_lap(track, params, a.fraction, rng, profile=profile, line_n=line_n)
        for _ in range(a.laps)
    ]
    ok = sum(r.completed for r in results)
    for i, r in enumerate(results):
        sys.stdout.write(
            f"lap {i + 1}: {'ok ' if r.completed else 'FAIL'} {r.lap_time_s:8.3f} s, "
            f"offtrack steps {r.offtrack_steps}, max |n| {r.max_abs_n:.2f} m\n"
        )
    sys.stdout.write(
        f"{ok}/{a.laps} laps completed at {a.fraction:.0%} of the {kind} speed "
        f"({kind} lap {stub_time:.3f} s, {a.track}, f1_{a.era})\n"
    )
    if a.qss:
        # P5.5: a lap counts for the cross-check if the car did not spin (|dpsi| < 0.5 rad);
        # "offtrack" (centre beyond an edge) is reported but expected: the line touches them
        clean = [r for r in results if np.isfinite(r.lap_time_s) and r.max_abs_dpsi < 0.5]
        sys.stdout.write(f"P5.5: {len(clean)}/{len(results)} laps without a spin\n")
        if clean:
            t_sim = float(np.median([r.lap_time_s for r in clean]))
            sys.stdout.write(
                f"P5.5 cross-check: sim {t_sim:.3f} s vs QSS {stub_time:.3f} s "
                f"({100 * (t_sim / stub_time - 1):+.2f} %, tol 3 %); vs the followed profile "
                f"{stub_time / a.fraction:.3f} s "
                f"({100 * (t_sim * a.fraction / stub_time - 1):+.2f} %)\n"
            )
    if a.plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(
            profile[0],
            3.6 * profile[1],
            lw=0.8,
            color="0.6",
            label="stub QSS (centerline, no racing line)",
        )
        ax.plot(
            profile[0],
            3.6 * a.fraction * profile[1],
            lw=0.8,
            ls="--",
            color="0.3",
            label=f"target ({a.fraction:.0%})",
        )
        r = results[0]
        ax.plot(
            r.s, 3.6 * r.v, lw=1.2, label=f"reference sim, scripted driver ({r.lap_time_s:.2f} s)"
        )
        ax.set(
            xlabel="s [m]",
            ylabel="speed [km/h]",
            title=f"{a.track}, f1_{a.era}: scripted lap in the reference sim",
        )
        ax.legend(loc="lower right", fontsize=8)
        a.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.plot, dpi=150, bbox_inches="tight")
    return 0 if ok == a.laps else 1


if __name__ == "__main__":
    raise SystemExit(main())
