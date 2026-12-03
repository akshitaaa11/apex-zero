"""Curvilinear dynamic bicycle model (P4.5; equations in ``SKILLS.md`` §5).

**State** (``STATE_DIM = 8``, float64): ``[s, n, dpsi, vx, vy, r, delta, pedal]``

- ``s`` [m] arc length along the track centerline, ``n`` [m] lateral offset (> 0 left),
  ``dpsi`` [rad] car heading minus track heading (Frenet);
- ``vx, vy`` [m/s] body-frame velocity of the CG, ``r`` [rad/s] yaw rate;
- ``delta`` [rad] road-wheel steer angle and ``pedal`` [-1, 1] actual pedal (actuator states).

Wheel speeds are not modelled (the optional flag of P4.5 is not implemented): longitudinal
forces are demanded forces capped by friction (``tyre.py``).

**Kinematics** (track frame)::

    s'    = (vx cos dpsi - vy sin dpsi) / (1 - n kappa)
    n'    =  vx sin dpsi + vy cos dpsi
    dpsi' = r - kappa s'

``1 - n kappa`` is floored at ``KIN_DENOM_MIN`` (only reachable far beyond the track edges,
where an episode has already ended).

**Dynamics** (body frame, front forces rotated by ``delta``)::

    m (vx' - vy r) = Fxf cos d - Fyf sin d + Fxr - F_drag + m gx
    m (vy' + vx r) = Fxf sin d + Fyf cos d + Fyr        + m gy
    Iz r'          = lf (Fxf sin d + Fyf cos d) - lr Fyr

**Gravity on the road surface**: ``theta = atan(grade)`` (pitch), ``phi = bank`` (> 0: left
edge higher). In the track frame the in-plane components are ``g_t = -g sin(theta)`` along
``s`` and ``g_n = -g cos(theta) sin(phi)`` along ``n``; rotated into the body frame by
``dpsi``: ``gx = g_t cos dpsi + g_n sin dpsi``, ``gy = -g_t sin dpsi + g_n cos dpsi``.

**Normal load**: ``Fz = m g cos(theta) cos(phi) + m vx^2 kappa_v + F_down``, with
``kappa_v = d theta / ds`` the vertical curvature (> 0 in a dip: more load). Static split by
``lr/L`` and ``lf/L``, downforce by ``aero_balance``. **Longitudinal load transfer**
``dFz = h_cg * sum(Fx_tyres) / L`` (equal to ``m ax h_cg / L`` on the flat without drag) moves
load from front to rear under drive. It is solved with one fixed-point pass (tyre forces at
static loads -> transfer -> tyre forces again), so the model has no algebraic loop and no
lagged state. Not modelled: lateral load transfer (single track), the normal-load share of
the centripetal force on a banked turn, pitch/heave dynamics, kerbs.

**DRS** (2023-2025 cars): open where the track has a DRS zone and the pedal is not braking
(``pedal >= 0``); open, ``cd_a`` drops by ``drs_cd_a_reduction`` (``aero.py``). Stateless: a
car that brakes inside a zone and accelerates again reopens it (in reality it stays shut
until the next zone; zones end at braking points, so the difference is small).

**Accelerations reported** (``Aux.ax, ay``) are the specific forces of the tyres and aero,
``sum(F) / m`` in the body frame, as an accelerometer would read them (gravity excluded).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from apex_zero.sim.aero import aero_coefficients, aero_forces
from apex_zero.sim.params import CarParams, G
from apex_zero.sim.powertrain import drive_brake_demand
from apex_zero.sim.tyre import axle_forces, slip_angles
from apex_zero.track.asset import TrackAsset
from apex_zero.track.drs import drs_mask

__all__ = [
    "DELTA",
    "DPSI",
    "KIN_DENOM_MIN",
    "N",
    "PEDAL",
    "R",
    "S",
    "STATE_DIM",
    "VX",
    "VY",
    "Aux",
    "TrackProfile",
    "derivatives",
    "kinematics",
]

S, N, DPSI, VX, VY, R, DELTA, PEDAL = range(8)
STATE_DIM: int = 8
KIN_DENOM_MIN: float = 0.05

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class TrackProfile:
    """The track channels the sim needs, on a uniform periodic ``s`` grid (read-only).

    Attributes:
        length: Lap length [m].
        kappa: ``(M,)`` horizontal curvature [1/m] (> 0 left).
        grade: ``(M,)`` ``dz/ds``.
        bank: ``(M,)`` bank angle [rad].
        w_left: ``(M,)`` distance to the left edge [m].
        w_right: ``(M,)`` distance to the right edge [m].
        drs: ``(M,)`` inside a DRS zone (bool; all False if the track config has none).
        kappa_v: ``(M,)`` vertical curvature ``d atan(grade) / ds`` [1/m] (derived).
    """

    length: float
    kappa: FloatArray
    grade: FloatArray
    bank: FloatArray
    w_left: FloatArray
    w_right: FloatArray
    drs: NDArray[np.bool_] | None = None
    kappa_v: FloatArray = field(init=False)
    _rows: list[tuple[float, float, float, float, float, float]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        m = len(self.kappa)
        for name in ("grade", "bank", "w_left", "w_right"):
            if len(getattr(self, name)) != m:
                raise ValueError(f"TrackProfile.{name} length differs from kappa")
        theta = np.arctan(np.asarray(self.grade, dtype=np.float64))
        ds = self.length / m
        kv = (np.roll(theta, -1) - np.roll(theta, 1)) / (2.0 * ds)
        object.__setattr__(self, "kappa_v", kv)
        drs = np.zeros(m, dtype=bool) if self.drs is None else np.asarray(self.drs, dtype=bool)
        if drs.shape != (m,):
            raise ValueError("TrackProfile.drs length differs from kappa")
        object.__setattr__(self, "drs", drs)
        cols = (self.kappa, self.grade, self.bank, kv, self.w_left, self.w_right)
        object.__setattr__(self, "_rows", [tuple(float(c[i]) for c in cols) for i in range(m)])

    @classmethod
    def from_asset(
        cls, asset: TrackAsset, drs_zones: Sequence[tuple[float, float]] = ()
    ) -> TrackProfile:
        """Channels of a reconstructed track (``s`` grid of the asset) and its DRS zones
        (``(start_m, end_m)`` from the track config)."""
        return cls(
            drs=drs_mask(np.asarray(asset.s), list(drs_zones), asset.length),
            length=asset.length,
            kappa=np.array(asset.kappa),
            grade=np.array(asset.grade),
            bank=np.array(asset.bank),
            w_left=np.array(asset.w_left),
            w_right=np.array(asset.w_right),
        )

    @classmethod
    def uniform(
        cls,
        length: float,
        kappa: float = 0.0,
        grade: float = 0.0,
        bank: float = 0.0,
        half_width: float = 6.0,
        ds: float = 1.0,
        drs: bool = False,
    ) -> TrackProfile:
        """A track with constant channels (straight, circle, slope; for tests)."""
        m = max(int(round(length / ds)), 2)
        return cls(
            drs=np.full(m, drs),
            length=length,
            kappa=np.full(m, kappa),
            grade=np.full(m, grade),
            bank=np.full(m, bank),
            w_left=np.full(m, half_width),
            w_right=np.full(m, half_width),
        )

    def drs_at(self, s: float) -> bool:
        """Whether ``s`` lies in a DRS zone (grid cell of ``s``; zones are step functions)."""
        assert self.drs is not None
        m = len(self.drs)
        return bool(self.drs[int((s % self.length) / self.length * m) % m])

    def lookup(self, s: float) -> tuple[float, float, float, float, float, float]:
        """``(kappa, grade, bank, kappa_v, w_left, w_right)`` at ``s`` (linear, periodic)."""
        m = len(self._rows)
        x = (s % self.length) / self.length * m
        i = int(x)
        f = x - i
        i %= m
        a, b = self._rows[i], self._rows[(i + 1) % m]
        return (
            a[0] + f * (b[0] - a[0]),
            a[1] + f * (b[1] - a[1]),
            a[2] + f * (b[2] - a[2]),
            a[3] + f * (b[3] - a[3]),
            a[4] + f * (b[4] - a[4]),
            a[5] + f * (b[5] - a[5]),
        )


@dataclass(frozen=True, slots=True)
class Aux:
    """Quantities computed alongside the derivatives (for ``info``).

    Attributes:
        ax: Body longitudinal specific force [m/s^2] (tyres + aero, gravity excluded).
        ay: Body lateral specific force [m/s^2].
        slip_f: Front slip angle [rad].
        slip_r: Rear slip angle [rad].
        fz_f: Front axle normal load [N].
        fz_r: Rear axle normal load [N].
        drs_open: DRS open.
    """

    ax: float
    ay: float
    slip_f: float
    slip_r: float
    fz_f: float
    fz_r: float
    drs_open: bool = False


def kinematics(x: FloatArray, track: TrackProfile) -> tuple[float, float, float]:
    """``(s', n', dpsi')`` from the state's position and velocity entries."""
    kappa = track.lookup(float(x[S]))[0]
    dpsi, vx, vy = float(x[DPSI]), float(x[VX]), float(x[VY])
    c, sn = math.cos(dpsi), math.sin(dpsi)
    s_dot = (vx * c - vy * sn) / max(1.0 - float(x[N]) * kappa, KIN_DENOM_MIN)
    return s_dot, vx * sn + vy * c, float(x[R]) - kappa * s_dot


def derivatives(
    x: FloatArray, steer_cmd: float, pedal_cmd: float, track: TrackProfile, p: CarParams
) -> tuple[FloatArray, Aux]:
    """Time derivative of the state for commands ``steer_cmd, pedal_cmd`` in ``[-1, 1]``.

    Returns:
        ``(x_dot (8,) float64, aux)``.
    """
    s, n, dpsi, vx, vy, r, delta, pedal = (float(v) for v in x)
    kappa, grade, bank, kappa_v, _, _ = track.lookup(s)

    # actuators: first-order lag, steering rate limited (sim/integrator.py docstring)
    delta_cmd = min(max(steer_cmd, -1.0), 1.0) * p.delta_max
    delta_dot = min(max((delta_cmd - delta) / p.tau_steer, -p.delta_rate_max), p.delta_rate_max)
    pedal_dot = (min(max(pedal_cmd, -1.0), 1.0) - pedal) / p.tau_pedal

    s_dot, n_dot, dpsi_dot = kinematics(x, track)

    theta = math.atan(grade)
    g_t = -G * math.sin(theta)
    g_n = -G * math.cos(theta) * math.sin(bank)
    cd, sd = math.cos(dpsi), math.sin(dpsi)
    gx = g_t * cd + g_n * sd
    gy = -g_t * sd + g_n * cd

    drs_open = p.drs and pedal >= 0.0 and track.drs_at(s)
    cl_a, cd_a = aero_coefficients(kappa, p, drs_open)
    down, drag = aero_forces(vx, cl_a, cd_a, p.rho)
    fz_body = p.mass * (G * math.cos(theta) * math.cos(bank) + vx * vx * kappa_v)
    fz_f0 = fz_body * p.lr / p.wheelbase + p.aero_balance * down
    fz_r0 = fz_body * p.lf / p.wheelbase + (1.0 - p.aero_balance) * down

    fxf_d, fxr_d = drive_brake_demand(pedal, vx, p)
    alpha_f, alpha_r = slip_angles(vx, vy, r, delta, p)
    cdl, sdl = math.cos(delta), math.sin(delta)

    fxf, fyf = axle_forces(alpha_f, fxf_d, fz_f0, p.tyre_f)
    fxr, _ = axle_forces(alpha_r, fxr_d, fz_r0, p.tyre_r)
    dfz = p.h_cg * (fxf * cdl - fyf * sdl + fxr) / p.wheelbase
    fz_f = max(fz_f0 - dfz, 0.0)
    fz_r = max(fz_r0 + dfz, 0.0)
    fxf, fyf = axle_forces(alpha_f, fxf_d, fz_f, p.tyre_f)
    fxr, fyr = axle_forces(alpha_r, fxr_d, fz_r, p.tyre_r)

    fy_front = fxf * sdl + fyf * cdl
    ax = (fxf * cdl - fyf * sdl + fxr - drag) / p.mass
    ay = (fy_front + fyr) / p.mass
    vx_dot = ax + gx + r * vy
    vy_dot = ay + gy - r * vx
    r_dot = (p.lf * fy_front - p.lr * fyr) / p.iz

    x_dot = np.array(
        [s_dot, n_dot, dpsi_dot, vx_dot, vy_dot, r_dot, delta_dot, pedal_dot], dtype=np.float64
    )
    return x_dot, Aux(ax, ay, alpha_f, alpha_r, fz_f, fz_r, drs_open)
