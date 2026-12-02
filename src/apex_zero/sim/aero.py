"""Aerodynamic downforce and drag, with the 2026 active-aero mode switch (P4.4).

``F_down = 1/2 rho ClA v^2`` (split front/rear by ``aero_balance`` in ``vehicle.py``) and
``F_drag = 1/2 rho CdA v |v|`` along the body x axis, with ``v`` the body longitudinal speed
(no wind, no yaw-angle or ride-height dependence, no DRS).

Active aero (2026): two coefficient sets. The car is in **straight mode** (``cl_a_straight``,
``cd_a_straight``) where ``|kappa(s)| < active_aero_kappa_max`` and in **cornering mode**
(``cl_a``, ``cd_a``) elsewhere. The switch is instantaneous and decided from the track's
curvature at the car's ``s`` (no driver input, no lookahead): an approximation of the
regulations, where the driver opens it in designated zones.

DRS (2023-2025): with the flap open, ``cd_a`` is reduced by the fraction ``drs_cd_a_reduction``.
The loss of rear downforce is not modelled (DRS is open on straights, where grip is not the
limit). When it is open is decided in ``vehicle.py``.
"""

from __future__ import annotations

from apex_zero.sim.params import CarParams

__all__ = ["aero_coefficients", "aero_forces"]


def aero_coefficients(kappa: float, p: CarParams, drs_open: bool = False) -> tuple[float, float]:
    """``(cl_a, cd_a)`` [m^2] at track curvature ``kappa`` [1/m], DRS open or not."""
    if p.active_aero and abs(kappa) < p.active_aero_kappa_max:
        return p.cl_a_straight, p.cd_a_straight
    if drs_open and p.drs:
        return p.cl_a, p.cd_a * (1.0 - p.drs_cd_a_reduction)
    return p.cl_a, p.cd_a


def aero_forces(vx: float, cl_a: float, cd_a: float, rho: float) -> tuple[float, float]:
    """``(downforce, drag)`` [N] at body longitudinal speed ``vx`` [m/s]; drag opposes ``vx``."""
    q = 0.5 * rho * vx
    return q * cl_a * vx, q * cd_a * abs(vx)
