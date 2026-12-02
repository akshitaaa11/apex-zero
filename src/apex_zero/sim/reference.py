"""``ReferenceSim``: the single-car NumPy ground truth (P4.7).

``reset(state)`` sets the ``(8,)`` state (``vehicle.py``; a ``(6,)`` state starts with the
actuators at rest). ``step(action)`` applies ``action = (steer, pedal)`` in ``[-1, 1]^2`` for one
``dt`` and returns ``(state, info)``. ``s`` is wrapped into ``[0, L)`` after each step and
``info["lap_crossed"]`` says whether the step crossed ``s = 0`` going forwards.

``info``: ``ax, ay`` [m/s^2] (body specific forces), ``slip_f, slip_r`` [rad], ``Fz`` ``(2,)``
axle loads [N] (front, rear), all at the start of the step (the forces that drove it);
``offtrack`` (the CG beyond an edge after the step: ``n > w_left`` or ``n < -w_right``; the
centre line of the car, not its wheels. Phase 7 defines the track limits with the car width);
``drs_open`` (2023-2025 cars in a DRS zone, not braking).

Deterministic: no randomness inside; the same state and actions give bit-identical results.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from apex_zero.sim.integrator import rk4_step, semi_implicit_euler_step
from apex_zero.sim.params import CarParams
from apex_zero.sim.vehicle import STATE_DIM, Aux, N, S, TrackProfile, derivatives, kinematics

__all__ = ["DEFAULT_DT", "Info", "ReferenceSim"]

DEFAULT_DT: float = 0.01
FloatArray = NDArray[np.float64]
Info = dict[str, float | bool | FloatArray]


class ReferenceSim:
    """Single-car reference simulator.

    Args:
        track: Track channels.
        params: Car parameters.
        dt: Time step [s].
        method: ``"euler"`` (semi-implicit, default) or ``"rk4"``.
    """

    def __init__(
        self,
        track: TrackProfile,
        params: CarParams,
        dt: float = DEFAULT_DT,
        method: Literal["euler", "rk4"] = "euler",
    ) -> None:
        if dt <= 0:
            raise ValueError("dt must be > 0")
        if method not in ("euler", "rk4"):
            raise ValueError(f"unknown method {method!r}")
        self.track = track
        self.params = params
        self.dt = dt
        self.method = method
        self._x = np.zeros(STATE_DIM)

    @property
    def state(self) -> FloatArray:
        """A copy of the current ``(8,)`` state."""
        return self._x.copy()

    def reset(self, state: FloatArray) -> FloatArray:
        """Set the state (``(6,)`` or ``(8,)``); returns a copy of it."""
        x = np.asarray(state, dtype=np.float64)
        if x.shape not in ((6,), (STATE_DIM,)):
            raise ValueError(f"state must have shape (6,) or (8,), got {x.shape}")
        self._x = np.zeros(STATE_DIM)
        self._x[: len(x)] = x
        self._x[S] %= self.track.length
        return self.state

    def step(self, action: FloatArray) -> tuple[FloatArray, Info]:
        """Advance one ``dt`` with ``action = (steer, pedal)``."""
        steer, pedal = float(action[0]), float(action[1])
        aux_box: list[Aux] = []

        def deriv(x: FloatArray) -> FloatArray:
            x_dot, aux = derivatives(x, steer, pedal, self.track, self.params)
            if not aux_box:
                aux_box.append(aux)
            return x_dot

        x0 = self._x
        if self.method == "euler":
            x1 = semi_implicit_euler_step(x0, deriv, lambda x: kinematics(x, self.track), self.dt)
        else:
            x1 = rk4_step(x0, deriv, self.dt)
        crossed = bool(x1[S] >= self.track.length)
        x1[S] %= self.track.length
        self._x = x1
        aux = aux_box[0]
        _, _, _, _, w_left, w_right = self.track.lookup(float(x1[S]))
        info: Info = {
            "ax": aux.ax,
            "ay": aux.ay,
            "slip_f": aux.slip_f,
            "slip_r": aux.slip_r,
            "Fz": np.array([aux.fz_f, aux.fz_r]),
            "offtrack": bool(x1[N] > w_left or x1[N] < -w_right),
            "lap_crossed": crossed,
            "drs_open": aux.drs_open,
        }
        return self.state, info
