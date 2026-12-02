"""Time integration of the vehicle state (P4.6).

- **Semi-implicit (symplectic) Euler**, the default at ``dt = 0.01 s``: the velocity-level
  entries (``vx, vy, r`` and the actuator states ``delta, pedal``) are advanced first with the
  derivatives at the current state; the positions (``s, n, dpsi``) are then advanced with the
  kinematics evaluated at the *updated* velocities. First order, cheap, and better behaved
  than explicit Euler for the oscillatory yaw/lateral modes.
- **RK4** (classic, four stages, all entries together): fourth order, used to validate Euler.

Actuators (in ``vehicle.derivatives``): steering ``delta' = clip((delta_cmd - delta) / tau_steer,
-delta_rate_max, delta_rate_max)``, a first-order lag with a rate limit; pedal
``pedal' = (pedal_cmd - pedal) / tau_pedal``. Both need ``dt < tau`` with Euler (``tau`` is
0.05 s in the configs).

The integrators know nothing about the car: they take the derivative and kinematics as
callables over the ``(8,)`` state (positions are entries 0-2, velocities 3-7).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

__all__ = ["POSITIONS", "rk4_step", "semi_implicit_euler_step"]

FloatArray = NDArray[np.float64]
#: Number of leading position-level state entries (``s, n, dpsi``).
POSITIONS: int = 3


def semi_implicit_euler_step(
    x: FloatArray,
    deriv: Callable[[FloatArray], FloatArray],
    kin: Callable[[FloatArray], tuple[float, float, float]],
    dt: float,
) -> FloatArray:
    """One semi-implicit Euler step (module docstring)."""
    x_dot = deriv(x)
    out = x.copy()
    out[POSITIONS:] = x[POSITIONS:] + dt * x_dot[POSITIONS:]
    out[:POSITIONS] = x[:POSITIONS] + dt * np.asarray(kin(out), dtype=np.float64)
    return out


def rk4_step(x: FloatArray, deriv: Callable[[FloatArray], FloatArray], dt: float) -> FloatArray:
    """One classic Runge-Kutta 4 step."""
    k1 = deriv(x)
    k2 = deriv(x + 0.5 * dt * k1)
    k3 = deriv(x + 0.5 * dt * k2)
    k4 = deriv(x + dt * k3)
    out: FloatArray = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return out
