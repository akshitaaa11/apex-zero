"""Drive and brake force demands per axle (P4.4).

- **Drive** (rear-wheel drive, power-limited): ``F_drive = throttle * P_max / max(vx, v_min)``.
  The traction limit ``mu Fz_rear`` is applied by ``tyre.axle_forces``. No gears, no
  energy store (the 2026 deployment limit is not modelled, see ``configs/cars/f1_2026.yaml``).
- **Brake**: ``F_brake = brake * F_brake_max``, front share ``brake_bias``. Brakes oppose the
  motion with a smooth sign ``tanh(vx / BRAKE_V_EPS)`` so that they stop the car instead of
  reversing it.

The pedal is one signed channel: ``pedal > 0`` throttle, ``pedal < 0`` brake.
"""

from __future__ import annotations

import math

from apex_zero.sim.params import CarParams

__all__ = ["BRAKE_V_EPS", "drive_brake_demand"]

#: Speed scale of the brake smooth sign [m/s].
BRAKE_V_EPS: float = 0.5


def drive_brake_demand(
    pedal: float, vx: float, p: CarParams, power: float | None = None
) -> tuple[float, float]:
    """Demanded longitudinal force ``(front, rear)`` [N] for ``pedal`` in ``[-1, 1]``.

    ``power``: available drive power [W] instead of ``p.p_max`` (the QSS's ERS model passes
    the combustion share where the lap's electric energy is spent).
    """
    throttle = max(pedal, 0.0)
    brake = max(-pedal, 0.0)
    drive = throttle * (p.p_max if power is None else power) / max(vx, p.v_min)
    f_brake = brake * p.f_brake_max * math.tanh(vx / BRAKE_V_EPS)
    return -p.brake_bias * f_brake, drive - (1.0 - p.brake_bias) * f_brake
