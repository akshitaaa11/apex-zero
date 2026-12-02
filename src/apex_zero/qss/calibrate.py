"""Calibrate a car to a real lap: fit three scales on the min-curvature line (P5.3).

``mu_scale`` (``mu0``), ``cl_a_scale`` and ``p_max_scale`` (``p_max``) are fitted so that the
QSS lap on the P5.2 min-curvature line matches the target ghost's **lap time and speed trace**
(speed and time only: the ghost has no line, ADR 0003). The speed trace is compared on the
reference line's ``s`` every ``SPEED_STEP_M``.

``cl_a_scale`` is an **aero-level** scale: it multiplies ``cl_a`` *and* ``cd_a`` (and the 2026
straight-mode pair), keeping the lift-to-drag ratio. Downforce and drag are not independent (a
higher-downforce package costs drag), and with drag fixed the fit cannot separate power from
drag: on Suzuka 2024 it pinned ``cl_a`` at its maximum and ``p_max`` at its minimum and still
had straights ~20 km/h too fast (speed RMS 17 km/h). Its bounds keep both ``cl_a`` and ``cd_a``
inside their config ranges.

Loss (``scipy.optimize.minimize``, Nelder-Mead with bounds)::

    (lap-time error / TIME_SCALE)^2 + (speed RMS / SPEED_SCALE)^2

``TIME_SCALE = 0.2 %`` and ``SPEED_SCALE = 8 km/h / 3`` weigh the lap time ~4x more than the
trace at the acceptance limits; the trace term prevents an unphysical mix (huge grip with tiny
power) that a lap time alone allows. Each scale is bounded so the fitted value stays inside
the config's plausible ``[min, max]``.

**Acceptance** (``SKILLS.md`` -> *calibrate-car*): lap-time error <= 1.5 %, speed RMS <= 8 km/h,
every fitted value inside its bounds. Never calibrate against an AI result.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.optimize import minimize

from apex_zero import __version__
from apex_zero.qss.line_opt import QssLine
from apex_zero.qss.solver import QssResult, solve_qss
from apex_zero.sim.params import CarParams

__all__ = [
    "LAP_TIME_TOL_PCT",
    "SCALED",
    "SPEED_RMS_TOL_KPH",
    "Calibration",
    "SpeedTrace",
    "apply_scales",
    "calibrate",
    "scale_bounds",
    "write_calibrated_config",
]

FloatArray = NDArray[np.float64]

LAP_TIME_TOL_PCT: float = 1.5
SPEED_RMS_TOL_KPH: float = 8.0
TIME_SCALE: float = 0.002
SPEED_SCALE: float = SPEED_RMS_TOL_KPH / 3.6 / 3.0
SPEED_STEP_M: float = 5.0
#: Fitted CarParams fields, in the order of the scales.
SCALED: tuple[str, ...] = ("mu0", "cl_a", "p_max")


@dataclass(frozen=True)
class SpeedTrace:
    """A target lap: speed vs reference-line ``s`` plus the lap time.

    Attributes:
        s_ref: ``(M,)`` reference-line positions [m].
        speed: ``(M,)`` speed [m/s].
        lap_time_s: Target lap time [s] (official).
        ref_length: Reference-line length [m].
        label: Provenance (ghost id).
        sha256: Hash of the source (ghost ``.npz``).
    """

    s_ref: FloatArray
    speed: FloatArray
    lap_time_s: float
    ref_length: float
    label: str
    sha256: str = ""


@dataclass(frozen=True)
class Calibration:
    """Calibration result (``report`` is what ``calibration_report.json`` holds)."""

    scales: dict[str, float]
    params: CarParams
    qss: QssResult
    lap_time_error_pct: float
    speed_rms_kph: float
    accepted: bool
    failures: list[str]
    report: dict[str, object] = field(default_factory=dict)


def scale_bounds(p: CarParams) -> list[tuple[float, float]]:
    """Bounds of each scale so the fitted value stays inside the config range."""
    out = []
    for group in (("mu0",), ("cl_a", "cd_a"), ("p_max",)):
        lo_s, hi_s = 0.0, np.inf
        for name in group:
            v = getattr(p, name)
            lo, hi = p.bounds.get(name, (v, v))
            lo_s, hi_s = max(lo_s, lo / v), min(hi_s, hi / v)
        out.append((lo_s, hi_s))
    return out


def apply_scales(p: CarParams, scales: FloatArray) -> CarParams:
    """``p`` with ``mu0``, ``cl_a`` (and ``cl_a_straight``) and ``p_max`` scaled."""
    mu_s, cl_s, pw_s = (float(x) for x in scales)
    changes = {
        "mu0": p.mu0 * mu_s,
        "cl_a": p.cl_a * cl_s,
        "cd_a": p.cd_a * cl_s,
        "p_max": p.p_max * pw_s,
    }
    if p.active_aero:
        changes["cl_a_straight"] = p.cl_a_straight * cl_s
        changes["cd_a_straight"] = p.cd_a_straight * cl_s
    return p.replace(**changes)


def _errors(res: QssResult, target: SpeedTrace) -> tuple[float, float]:
    err = (res.lap_time_s - target.lap_time_s) / target.lap_time_s
    v = res.speed_at_ref(target.s_ref, target.ref_length)
    return err, float(np.sqrt(np.mean((v - target.speed) ** 2)))


def calibrate(
    line: QssLine,
    car: CarParams,
    target: SpeedTrace,
    drs: NDArray[np.bool_] | None = None,
    x0: FloatArray | None = None,
    max_evals: int = 600,
) -> Calibration:
    """Fit the scales (module docstring); never raises on a poor fit (see ``accepted``)."""
    bounds = scale_bounds(car)
    start = np.ones(3) if x0 is None else np.asarray(x0, dtype=np.float64)
    start = np.clip(start, [b[0] for b in bounds], [b[1] for b in bounds])

    def loss(x: FloatArray) -> float:
        err, rms = _errors(solve_qss(line, apply_scales(car, x), drs), target)
        return (err / TIME_SCALE) ** 2 + (rms / SPEED_SCALE) ** 2

    opt = minimize(
        loss,
        start,
        method="Nelder-Mead",
        bounds=bounds,
        options={"maxfev": max_evals, "xatol": 1e-5, "fatol": 1e-8, "initial_simplex": None},
    )
    x = np.asarray(opt.x, dtype=np.float64)
    fitted = apply_scales(car, x)
    res = solve_qss(line, fitted, drs)
    err, rms = _errors(res, target)
    failures = []
    if abs(err) * 100 > LAP_TIME_TOL_PCT:
        failures.append(f"lap time error {err * 100:+.2f} % (tol ±{LAP_TIME_TOL_PCT} %)")
    if rms * 3.6 > SPEED_RMS_TOL_KPH:
        failures.append(f"speed RMS {rms * 3.6:.2f} km/h (tol {SPEED_RMS_TOL_KPH} km/h)")
    for name in (*SCALED, "cd_a"):
        lo, hi = car.bounds.get(name, (-np.inf, np.inf))
        if not lo - 1e-9 <= getattr(fitted, name) <= hi + 1e-9:
            failures.append(f"{name} {getattr(fitted, name):.4g} outside [{lo}, {hi}]")
    scales = {f"{n}_scale": float(v) for n, v in zip(("mu", "cl_a", "p_max"), x, strict=True)}
    at_bound = [
        k
        for k, v, (lo, hi) in zip(scales, x, bounds, strict=True)
        if min(v - lo, hi - v) < 1e-3 * (hi - lo)
    ]
    report: dict[str, object] = {
        "apex_zero_version": __version__,
        "date": date.today().isoformat(),
        "target": {"label": target.label, "sha256": target.sha256, "lap_time_s": target.lap_time_s},
        "achieved_lap_time_s": res.lap_time_s,
        "lap_time_error_pct": err * 100,
        "speed_rms_kph": rms * 3.6,
        "accepted": not failures,
        "failures": failures,
        "scales": scales,
        "scales_at_bound": at_bound,
        "scale_bounds": {k: list(b) for k, b in zip(scales, bounds, strict=True)},
        "params": {
            n: getattr(fitted, n) for n in (*SCALED, "cd_a", "cl_a_straight", "cd_a_straight")
        },
        "uncalibrated_lap_time_s": solve_qss(line, car, drs).lap_time_s,
        "line": {"length_m": line.length, "kind": "min_curvature"},
        "optimizer": {"evals": int(opt.nfev), "loss": float(opt.fun), "message": str(opt.message)},
    }
    return Calibration(
        scales=scales,
        params=fitted,
        qss=res,
        lap_time_error_pct=err * 100,
        speed_rms_kph=rms * 3.6,
        accepted=not failures,
        failures=failures,
        report=report,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_calibrated_config(
    cal: Calibration, base_config: Path, out_yaml: Path, out_report: Path
) -> None:
    """Write the calibrated car config (the base config with fitted values) and the report."""
    raw = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    for name in (*SCALED, "cd_a", "cl_a_straight", "cd_a_straight"):
        if name in raw["params"]:
            raw["params"][name]["value"] = float(getattr(cal.params, name))
    report = dict(cal.report)
    report["base_config"] = {"path": base_config.as_posix(), "sha256": _sha256(base_config)}
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    head = (
        f"# CALIBRATED from {base_config.as_posix()} against {cal.report['target']}\n"
        f"# by apex car calibrate ({cal.report['date']}); report: {out_report.name}\n"
        f"# lap-time error {cal.lap_time_error_pct:+.3f} %, speed RMS "
        f"{cal.speed_rms_kph:.2f} km/h; scales {json.dumps(cal.scales)}\n"
    )
    out_yaml.write_text(head + yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    report["calibrated_config"] = {"path": out_yaml.as_posix(), "sha256": _sha256(out_yaml)}
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
