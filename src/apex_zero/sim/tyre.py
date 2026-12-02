"""Tyre forces per axle: simplified Pacejka lateral, demanded longitudinal, friction ellipse (P4.3).

Single-track (bicycle) model: each axle stands for its two tyres, which share the axle load
equally (no lateral load transfer).

- **Load sensitivity** (per tyre, load ``Fz_t = Fz_axle / 2``):
  ``mu(Fz_t) = mu0 (1 - k (Fz_t - Fz0) / Fz0)``, floored at ``MU_FLOOR * mu0`` so that absurd
  loads cannot give zero or negative grip (never reached in normal driving).
- **Lateral** (Pacejka 2012, simplified Magic Formula, eq. 4.6 with ``Sh = Sv = 0``):
  ``Fy0 = D sin(C atan(B a - E (B a - atan(B a))))`` with ``D = mu(Fz_t) Fz_t`` per tyre.
  Positive slip angle gives a positive (leftward) force. The peak equals ``mu Fz`` for ``C > 1``.
- **Longitudinal**: no slip-ratio model. The demanded force (drive/brake) is applied up to
  the friction limit ``mu Fz_axle``.
- **Combined slip** (friction ellipse, longitudinal priority): the lateral force is scaled by
  ``sqrt(1 - (Fx / (mu Fz))^2)``, so ``(Fx/Fmax)^2 + (Fy/Fmax)^2 <= 1``.
- **Low-speed blending**: slip angles use ``max(vx, v_min)`` in the denominator. This bounds
  them at standstill and keeps the explicit integrator stable: the lightly damped yaw mode
  has a rate of about ``(Cf lf^2 + Cr lr^2) / (Iz v)`` (Cf, Cr cornering stiffness ``B C D``),
  ~1800/v 1/s for the 2024 car, so ``dt = 0.01`` needs ``v`` of at least ~9 m/s. Below
  ``v_min`` the tyres are therefore softer than real ones.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from apex_zero.sim.params import CarParams

__all__ = [
    "MU_FLOOR",
    "axle_forces",
    "mu_of_load",
    "mu_of_load_array",
    "pacejka_lateral",
    "slip_angles",
]

#: Lowest friction coefficient as a fraction of ``mu0`` (guards against extreme loads).
MU_FLOOR: float = 0.2


def mu_of_load(fz_tyre: float, p: CarParams) -> float:
    """Peak friction coefficient at a per-tyre load ``fz_tyre`` [N]."""
    mu = p.mu0 * (1.0 - p.load_sensitivity * (fz_tyre - p.fz0) / p.fz0)
    return max(mu, MU_FLOOR * p.mu0)


def mu_of_load_array(fz_tyre: NDArray[np.float64], p: CarParams) -> NDArray[np.float64]:
    """:func:`mu_of_load` for an array of per-tyre loads (same formula; used by the QSS)."""
    mu = p.mu0 * (1.0 - p.load_sensitivity * (np.asarray(fz_tyre) - p.fz0) / p.fz0)
    out: NDArray[np.float64] = np.maximum(mu, MU_FLOOR * p.mu0)
    return out


def pacejka_lateral(alpha: float, fz_tyre: float, p: CarParams) -> float:
    """Pure lateral force of one tyre [N] at slip angle ``alpha`` [rad] and load [N]."""
    if fz_tyre <= 0.0:
        return 0.0
    d = mu_of_load(fz_tyre, p) * fz_tyre
    ba = p.tyre_b * alpha
    return d * math.sin(p.tyre_c * math.atan(ba - p.tyre_e * (ba - math.atan(ba))))


def slip_angles(vx: float, vy: float, r: float, delta: float, p: CarParams) -> tuple[float, float]:
    """Front and rear slip angles [rad] (body-frame velocities, ``v_min`` floor)."""
    vxb = max(vx, p.v_min)
    alpha_f = delta - math.atan2(vy + p.lf * r, vxb)
    alpha_r = -math.atan2(vy - p.lr * r, vxb)
    return alpha_f, alpha_r


def axle_forces(
    alpha: float, fx_demand: float, fz_axle: float, p: CarParams
) -> tuple[float, float]:
    """Longitudinal and lateral force of one axle (two tyres) in the wheel frame [N].

    Args:
        alpha: Slip angle [rad].
        fx_demand: Demanded longitudinal force [N] (drive > 0, brake < 0).
        fz_axle: Axle normal load [N].
        p: Car parameters.

    Returns:
        ``(fx, fy)``: ``fx`` is the demand clipped to ``mu Fz``; ``fy`` the Pacejka force
        scaled by the friction ellipse.
    """
    if fz_axle <= 0.0:
        return 0.0, 0.0
    fz_t = 0.5 * fz_axle
    f_max = mu_of_load(fz_t, p) * fz_axle
    fx = min(max(fx_demand, -f_max), f_max)
    scale = math.sqrt(max(0.0, 1.0 - (fx / f_max) ** 2))
    return fx, 2.0 * pacejka_lateral(alpha, fz_t, p) * scale
