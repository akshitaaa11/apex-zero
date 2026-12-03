"""``configs/cars/f1_<era>.yaml``: vehicle parameter estimates with plausible bounds (P4.2).

Every parameter is ``{value, min, max}`` in SI units. ``min``/``max`` are the physically
plausible range for the era; Phase 5 calibration must keep every fitted value inside it.
Loaded with :func:`apex_zero.sim.params.load_car_params` (YAML parsing lives outside L0).
Schema version 3 (v2 adds DRS; v3 per-axle tyres and ERS); change it only with a version bump and a
``docs/migrations.md`` note.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["CAR_SCHEMA_VERSION", "CarConfig", "CarParamsSpec", "ParamSpec"]

CAR_SCHEMA_VERSION: int = 3


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ParamSpec(_Frozen):
    """One parameter: estimate and plausible range (same unit, SI)."""

    value: float
    min: float
    max: float

    @model_validator(mode="after")
    def _inside(self) -> ParamSpec:
        if not self.min <= self.value <= self.max:
            raise ValueError(f"value {self.value} outside [{self.min}, {self.max}]")
        return self


class CarParamsSpec(_Frozen):
    """All ``CarParams`` fields (see ``sim/params.py`` for meanings and units)."""

    mass: ParamSpec
    wheelbase: ParamSpec
    lf: ParamSpec
    lr: ParamSpec
    h_cg: ParamSpec
    iz: ParamSpec
    track_width: ParamSpec
    tyre_b_f: ParamSpec
    tyre_b_r: ParamSpec
    tyre_c: ParamSpec
    tyre_e: ParamSpec
    mu0_f: ParamSpec
    mu0_r: ParamSpec
    load_sensitivity: ParamSpec
    fz0_f: ParamSpec
    fz0_r: ParamSpec
    cl_a: ParamSpec
    cd_a: ParamSpec
    aero_balance: ParamSpec
    rho: ParamSpec
    p_max: ParamSpec
    p_ers: ParamSpec
    e_ers_lap: ParamSpec
    f_brake_max: ParamSpec
    brake_bias: ParamSpec
    delta_max: ParamSpec
    delta_rate_max: ParamSpec
    v_min: ParamSpec
    tau_steer: ParamSpec
    tau_pedal: ParamSpec
    cl_a_straight: ParamSpec | None = None
    cd_a_straight: ParamSpec | None = None
    active_aero_kappa_max: ParamSpec | None = None
    drs_cd_a_reduction: ParamSpec | None = None


class CarConfig(_Frozen):
    """A car config file."""

    schema_version: int = Field(CAR_SCHEMA_VERSION)
    era: int
    description: str
    active_aero: bool = False
    drs: bool = False
    params: CarParamsSpec

    @model_validator(mode="after")
    def _consistent(self) -> CarConfig:
        if self.schema_version != CAR_SCHEMA_VERSION:
            raise ValueError(f"car schema version {self.schema_version} != {CAR_SCHEMA_VERSION}")
        p = self.params
        if abs(p.lf.value + p.lr.value - p.wheelbase.value) > 1e-3:
            raise ValueError("lf + lr must equal wheelbase")
        aa = (p.cl_a_straight, p.cd_a_straight, p.active_aero_kappa_max)
        if self.active_aero and any(x is None for x in aa):
            raise ValueError(
                "active_aero needs cl_a_straight, cd_a_straight, active_aero_kappa_max"
            )
        if not self.active_aero and any(x is not None for x in aa):
            raise ValueError("straight-mode aero values given but active_aero is false")
        if p.p_ers.value > p.p_max.value:
            raise ValueError("p_ers (electric share) cannot exceed p_max")
        if self.drs and self.active_aero:
            raise ValueError("drs and active_aero are exclusive (2026 replaced DRS)")
        if self.drs != (p.drs_cd_a_reduction is not None):
            raise ValueError("drs: true needs drs_cd_a_reduction, and only then")
        return self
