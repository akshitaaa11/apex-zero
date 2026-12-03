"""``CarParams``: the vehicle parameters of the reference sim, SI units (P4.1).

Loaded from ``configs/cars/f1_<era>.yaml`` (schema: ``apex_zero.config.car``). Values are
public-domain-level estimates, not team data; each file comments its assumptions, and
``bounds`` holds the plausible range used by calibration (Phase 5).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from apex_zero.config.car import CarConfig

__all__ = ["CarParams", "TyreAxle", "load_car_params"]

G: float = 9.80665  # standard gravity [m/s^2]


@dataclass(frozen=True, slots=True)
class TyreAxle:
    """The tyre parameters of one axle (both tyres alike), as ``sim.tyre`` uses them."""

    tyre_b: float
    tyre_c: float
    tyre_e: float
    mu0: float
    load_sensitivity: float
    fz0: float


@dataclass(frozen=True, slots=True)
class CarParams:
    """Vehicle parameters (all SI).

    Attributes:
        mass: Car + driver + fuel [kg].
        wheelbase: Front-to-rear axle distance [m]; ``lf + lr``.
        lf: CG to front axle [m].
        lr: CG to rear axle [m].
        h_cg: CG height [m].
        iz: Yaw inertia about the CG [kg m^2].
        track_width: Mean track width [m] (geometry only; the model is single-track).
        tyre_b_f, tyre_b_r: Pacejka stiffness factor B, front / rear tyres [1/rad].
        tyre_c: Pacejka shape factor C [-] (both axles).
        tyre_e: Pacejka curvature factor E [-] (both axles).
        mu0_f, mu0_r: Peak friction coefficient at the nominal load, front / rear [-].
        load_sensitivity: ``k`` in ``mu(Fz) = mu0 (1 - k (Fz - fz0) / fz0)`` [-] (both).
        fz0_f, fz0_r: Nominal load per tyre, front / rear [N] (scales with tread width).
        cl_a: Downforce coefficient times area (cornering mode) [m^2].
        cd_a: Drag coefficient times area (cornering mode) [m^2].
        aero_balance: Front share of downforce [-].
        rho: Air density [kg/m^3].
        p_max: Peak drive power at the wheels [W] (combustion + electric).
        p_ers: Electric (MGU-K) share of ``p_max`` [W]; used by the QSS's ERS model only.
        e_ers_lap: Electric energy the car may deploy per lap [J] (QSS ERS model only).
        f_brake_max: Total brake force at full pedal [N].
        brake_bias: Front share of brake force [-].
        delta_max: Maximum road-wheel steer angle [rad].
        delta_rate_max: Maximum steer rate [rad/s].
        v_min: Speed floor for slip angles and power [m/s] (low-speed blending).
        tau_steer: Steering actuator time constant [s].
        tau_pedal: Pedal actuator time constant [s].
        active_aero: Whether the car switches to a low-drag mode on straights (2026).
        cl_a_straight: Straight-mode ``cl_a`` [m^2] (``cl_a`` if no active aero).
        cd_a_straight: Straight-mode ``cd_a`` [m^2] (``cd_a`` if no active aero).
        active_aero_kappa_max: Straight mode where ``|kappa| <`` this [1/m] (0: never).
        drs: Whether the car has DRS (2023-2025): drag drops in the track's DRS zones.
        drs_cd_a_reduction: Fractional ``cd_a`` reduction with DRS open (0 without DRS).
        era: Season the estimates describe.
        bounds: Plausible ``(min, max)`` per field name.
        tyre_f, tyre_r: The per-axle :class:`TyreAxle` (derived).
    """

    mass: float
    wheelbase: float
    lf: float
    lr: float
    h_cg: float
    iz: float
    track_width: float
    tyre_b_f: float
    tyre_b_r: float
    tyre_c: float
    tyre_e: float
    mu0_f: float
    mu0_r: float
    load_sensitivity: float
    fz0_f: float
    fz0_r: float
    cl_a: float
    cd_a: float
    aero_balance: float
    rho: float
    p_max: float
    f_brake_max: float
    brake_bias: float
    delta_max: float
    delta_rate_max: float
    v_min: float
    tau_steer: float
    tau_pedal: float
    active_aero: bool = False
    cl_a_straight: float = float("nan")
    cd_a_straight: float = float("nan")
    active_aero_kappa_max: float = 0.0
    drs: bool = False
    drs_cd_a_reduction: float = 0.0
    p_ers: float = 0.0
    e_ers_lap: float = 0.0
    era: int = 0
    bounds: Mapping[str, tuple[float, float]] = field(default_factory=dict, compare=False)
    tyre_f: TyreAxle = field(init=False, compare=False, repr=False)
    tyre_r: TyreAxle = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not self.active_aero:
            object.__setattr__(self, "cl_a_straight", self.cl_a)
            object.__setattr__(self, "cd_a_straight", self.cd_a)
            object.__setattr__(self, "active_aero_kappa_max", 0.0)
        if not self.drs:
            object.__setattr__(self, "drs_cd_a_reduction", 0.0)
        if not 0.0 <= self.p_ers <= self.p_max or self.e_ers_lap < 0.0:
            raise ValueError("CarParams.p_ers must be in [0, p_max] and e_ers_lap >= 0")
        if not 0.0 <= self.drs_cd_a_reduction < 1.0:
            raise ValueError("CarParams.drs_cd_a_reduction must be in [0, 1)")
        for name in (
            "mass",
            "wheelbase",
            "lf",
            "lr",
            "iz",
            "mu0_f",
            "mu0_r",
            "fz0_f",
            "fz0_r",
            "v_min",
            "tau_steer",
            "tau_pedal",
            "delta_max",
            "delta_rate_max",
        ):
            if not getattr(self, name) > 0:
                raise ValueError(f"CarParams.{name} must be > 0")
        if abs(self.lf + self.lr - self.wheelbase) > 1e-3:
            raise ValueError("lf + lr must equal wheelbase")
        for name, b, mu, fz0 in (
            ("tyre_f", self.tyre_b_f, self.mu0_f, self.fz0_f),
            ("tyre_r", self.tyre_b_r, self.mu0_r, self.fz0_r),
        ):
            axle = TyreAxle(b, self.tyre_c, self.tyre_e, mu, self.load_sensitivity, fz0)
            object.__setattr__(self, name, axle)

    def replace(self, **changes: float) -> CarParams:
        """A copy with some values changed (bounds kept)."""
        kw = {f.name: getattr(self, f.name) for f in fields(self) if f.init}
        kw.update(changes)
        return CarParams(**kw)


def load_car_params(path: Path) -> CarParams:
    """Read and validate ``configs/cars/f1_<era>.yaml``."""
    cfg = CarConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    values: dict[str, float] = {}
    bounds: dict[str, tuple[float, float]] = {}
    for name, spec in cfg.params:
        if spec is not None:
            values[name] = spec.value
            bounds[name] = (spec.min, spec.max)
    return CarParams(**values, active_aero=cfg.active_aero, drs=cfg.drs, era=cfg.era, bounds=bounds)
