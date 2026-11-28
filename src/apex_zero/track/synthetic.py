"""Synthetic tracks and sessions with known ground truth (P1.7; moved here from
``tests/fixtures`` so that ``apex track build --fixture`` can use it).

Two closed tracks with elevation:

- ``ellipse_track``: an ellipse with a gentle sinusoidal elevation profile.
- ``figure_eight_track``: a lemniscate of Gerono whose two branches cross at different heights
  (a bridge, like Suzuka), so 2D nearest-point projection is ambiguous at the crossing.

``make_session`` drives several "drivers" round a track for a few laps, each with its own
lateral-offset profile and a curvature-dependent speed profile, and samples position and car
data at ~4 Hz with timestamp jitter and position noise, like the real feed. The output is in the
processed SI contracts (``data.schemas``) with its ground truth, and ``write()`` stores it in the
processed cache as ``source: "synthetic"``.

Every function takes an explicit ``np.random.Generator``.

``FIXTURES`` names the two tracks for ``apex track build --fixture``; :func:`lap_points` turns a
session into the reconstruction's input and :func:`synthetic_config` gives the matching config.
The synthetic feed is deliberately noisier than the real one (0.3 m position noise per axis,
drivers spread up to ±4.8 m across a 12 m road), so its config uses longer smoothing scales
than ``configs/tracks/suzuka.yaml``, whose feed is map-matched (spread ~0.2 m).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apex_zero.config.track import TrackConfig

if TYPE_CHECKING:
    from apex_zero.config.paths import Paths
    from apex_zero.data.cache import SessionMeta
    from apex_zero.track.centerline import LapPoints

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SyntheticTrack:
    """Ground-truth centerline resampled every ``ds`` metres (periodic, ``s`` in [0, L))."""

    name: str
    s: FloatArray  # (N,) arc length [m]
    xyz: FloatArray  # (N, 3) world position [m]
    length_m: float
    half_width_m: float

    def at(self, s: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Centerline position ``(M, 3)`` and unit left-normal ``(M, 2)`` at arc lengths ``s``."""
        s = np.mod(s, self.length_m)
        s_ext = np.append(self.s, self.length_m)
        pts = np.vstack([self.xyz, self.xyz[:1]])
        xyz = np.column_stack([np.interp(s, s_ext, pts[:, k]) for k in range(3)])
        d = np.gradient(pts[:, :2], s_ext, axis=0)
        tx = np.interp(s, s_ext, d[:, 0])
        ty = np.interp(s, s_ext, d[:, 1])
        norm = np.hypot(tx, ty)
        normal = np.column_stack([-ty / norm, tx / norm])
        return xyz, normal

    def curvature(self, s: FloatArray) -> FloatArray:
        """Unsigned planar curvature [1/m] at ``s`` (finite differences)."""
        pts = self.xyz[:, :2]
        d1 = np.gradient(pts, self.s, axis=0)
        d2 = np.gradient(d1, self.s, axis=0)
        k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3
        out: FloatArray = np.interp(np.mod(s, self.length_m), self.s, k)
        return out


def _resample(name: str, xyz_dense: FloatArray, half_width_m: float, ds: float) -> SyntheticTrack:
    closed = np.vstack([xyz_dense, xyz_dense[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s_dense = np.concatenate([[0.0], np.cumsum(seg)])
    length = float(s_dense[-1])
    s = np.arange(0.0, length, ds)
    xyz = np.column_stack([np.interp(s, s_dense, closed[:, k]) for k in range(3)])
    return SyntheticTrack(name, s, xyz, length, half_width_m)


def ellipse_track(
    a_m: float = 600.0, b_m: float = 300.0, z_amp_m: float = 6.0, ds: float = 1.0
) -> SyntheticTrack:
    """Ellipse with semi-axes ``a_m``, ``b_m`` and elevation ``z = z_amp sin(2t)``."""
    t = np.linspace(0.0, 2 * np.pi, 20000, endpoint=False)
    xyz = np.column_stack([a_m * np.cos(t), b_m * np.sin(t), z_amp_m * np.sin(2 * t)])
    return _resample("synthetic_ellipse", xyz, 6.0, ds)


def figure_eight_track(
    scale_m: float = 500.0, bridge_m: float = 8.0, ds: float = 1.0
) -> SyntheticTrack:
    """Lemniscate of Gerono; the branches cross at the origin ``2 * bridge_m`` apart in z."""
    t = np.linspace(0.0, 2 * np.pi, 20000, endpoint=False)
    xyz = np.column_stack(
        [scale_m * np.sin(t), scale_m * np.sin(t) * np.cos(t), bridge_m * np.cos(t)]
    )
    return _resample("synthetic_figure8", xyz, 6.0, ds)


def blob_track(ds: float = 1.0) -> SyntheticTrack:
    """An irregular closed track with no mirror symmetry (registration tests need one)."""
    t = np.linspace(0.0, 2 * np.pi, 20000, endpoint=False)
    r = 400 + 60 * np.cos(t) + 40 * np.sin(2 * t + 0.7) + 25 * np.cos(3 * t + 1.1)
    xyz = np.column_stack([1.3 * r * np.cos(t), r * np.sin(t), 4.0 * np.sin(t + 0.4)])
    return _resample("synthetic_blob", xyz, 6.0, ds)


@dataclass
class SyntheticSession:
    """A synthetic session in the processed (SI) contracts, plus its ground truth.

    Attributes:
        name: Session name (``"Qualifying"``).
        event_name: Event name (also gives the cache slug).
        track: The ground-truth track.
        laps: ``LAPS``-contract table.
        pos: ``POSITION``-contract frames by car number (whole session).
        car: ``CAR``-contract frames by car number (whole session).
        lap_times_s: Ground-truth lap times [s] per driver code, in lap order.
        truth_t: ``(K,)`` time since a driver's run start [s] (shared by all drivers).
        truth_s: ``(K,)`` distance along the run (multi-lap) at ``truth_t`` [m].
        run_start_s: Session time each driver's run starts [s], by driver code.
    """

    name: str
    event_name: str
    track: SyntheticTrack = field(repr=False)
    laps: pd.DataFrame = field(repr=False)
    pos: dict[str, pd.DataFrame] = field(repr=False)
    car: dict[str, pd.DataFrame] = field(repr=False)
    lap_times_s: dict[str, list[float]] = field(default_factory=dict)
    truth_t: FloatArray = field(default_factory=lambda: np.zeros(0), repr=False)
    truth_s: FloatArray = field(default_factory=lambda: np.zeros(0), repr=False)
    run_start_s: dict[str, float] = field(default_factory=dict)

    def true_s(self, driver: str, t: FloatArray) -> FloatArray:
        """Ground-truth distance along the driver's run at session times ``t`` [m]."""
        out: FloatArray = np.interp(
            np.asarray(t) - self.run_start_s[driver], self.truth_t, self.truth_s
        )
        return out

    def write(self, paths: Paths, year: int = 2024, session: str = "Q") -> SessionMeta:
        """Store the session in the processed cache (``source: "synthetic"``).

        The fetch alias is recorded under the event name, so a track config can reference the
        session as ``{year, event: <event_name>, session, source: synthetic}``.
        """
        from apex_zero.data import cache
        from apex_zero.data.processed import (
            SessionIdentity,
            iter_laps,
            remember_query,
            write_session,
        )

        key = cache.SessionKey(
            year, cache.slugify(self.event_name), cache.normalize_session(session)
        )
        ident = SessionIdentity(
            key=key,
            event_name=self.event_name,
            round_number=None,
            country="Testland",
            location="Testville",
            session_name=self.name,
        )
        meta, _ = write_session(
            paths,
            ident,
            self.laps,
            iter_laps(self.laps, self.pos, self.car),
            source="synthetic",
            source_version="apex-zero",
        )
        remember_query(paths, "synthetic", year, self.event_name, session, key)
        return meta


def _sample_times(
    t_start: float, t_end: float, rate_hz: float, rng: np.random.Generator
) -> FloatArray:
    n = int((t_end - t_start) * rate_hz * 1.2) + 2
    dt = (1.0 / rate_hz) * (1.0 + rng.uniform(-0.15, 0.15, n))
    t = t_start + rng.uniform(0, 1.0 / rate_hz) + np.cumsum(dt)
    out: FloatArray = t[t < t_end]
    return out


def make_session(
    track: SyntheticTrack,
    rng: np.random.Generator,
    drivers: tuple[str, ...] = ("AAA", "BBB", "CCC"),
    n_laps: int = 3,
    rate_hz: float = 4.0,
    pos_noise_m: float = 0.3,
    v_max_mps: float = 80.0,
    t0_s: float = 600.0,
    session_name: str = "Qualifying",
    lateral_frac: tuple[float, float] = (0.3, 0.8),
) -> SyntheticSession:
    """Simulate ``n_laps`` consecutive laps per driver, sampled like the real feed.

    Every driver follows the same speed profile (curvature-limited), with its own lateral-offset
    profile. Position and car data are sampled independently at ~``rate_hz`` with timestamp
    jitter; positions get Gaussian noise and are quantised to 0.1 m, speed to 1 km/h, like the
    live-timing feed.

    Args:
        track: Ground-truth track.
        rng: Random generator (offsets, noise, timestamp jitter).
        drivers: Three-letter codes; car numbers are 1, 2, 3, ...
        n_laps: Laps per driver. Lap 1 is flagged inaccurate (as an out-lap would be).
        rate_hz: Mean sample rate of position and car data.
        pos_noise_m: Gaussian position noise per axis [m].
        v_max_mps: Speed on straights; corners slow down with curvature.
        t0_s: Session time of the first driver's lap-1 start.
        session_name: Session name.
        lateral_frac: Range of each driver's lateral-offset amplitude as a fraction of the
            half-width. ``(0, 0)`` makes every car follow the centerline exactly, like
            map-matched feed positions.
    """
    ds = 0.5
    s_grid = np.arange(0.0, track.length_m * n_laps + ds, ds)
    v = v_max_mps / (1.0 + 60.0 * track.curvature(s_grid))
    t_grid = np.concatenate([[0.0], np.cumsum(ds / v[:-1])])

    laps_rows: list[dict[str, object]] = []
    pos: dict[str, pd.DataFrame] = {}
    car: dict[str, pd.DataFrame] = {}
    lap_times: dict[str, list[float]] = {}
    starts: dict[str, float] = {}
    for i, drv in enumerate(drivers):
        num = str(i + 1)
        start = t0_s + 90.0 * i
        starts[drv] = start
        amp = rng.uniform(*lateral_frac) * track.half_width_m
        phase = rng.uniform(0, 2 * np.pi)
        k = int(rng.integers(2, 6))
        t_end = start + float(t_grid[-1])

        tp = _sample_times(start - 2.0, t_end + 2.0, rate_hz, rng)
        sp = np.interp(tp - start, t_grid, s_grid)
        center, normal = track.at(sp)
        n_off = amp * np.sin(2 * np.pi * k * sp / track.length_m + phase)
        xyz = center.copy()
        xyz[:, :2] += normal * n_off[:, None]
        xyz = np.round(xyz + rng.normal(0.0, pos_noise_m, xyz.shape), 1)
        pos[num] = pd.DataFrame(
            {
                "SessionTime": tp,
                "X": xyz[:, 0],
                "Y": xyz[:, 1],
                "Z": xyz[:, 2],
                "Status": pd.Series(["OnTrack"] * len(tp), dtype="object"),
            }
        )

        tc = _sample_times(start - 2.0, t_end + 2.0, rate_hz, rng)
        vc = np.interp(np.clip(tc - start, 0, t_grid[-1]), t_grid, v)
        accel = np.gradient(vc, tc)
        car[num] = pd.DataFrame(
            {
                "SessionTime": tc,
                "Speed": np.round(vc * 3.6) / 3.6,
                "RPM": 8000.0 + 50.0 * vc,
                "nGear": pd.array(np.clip((vc / 12).astype(int) + 1, 1, 8), dtype="Int64"),
                "Throttle": np.where(accel >= 0, 1.0, 0.0),
                "Brake": pd.array(accel < -2.0, dtype="boolean"),
                "DRS": pd.array(np.full(len(tc), 8), dtype="Int64"),
            }
        )

        bounds = [float(np.interp(track.length_m * j, s_grid, t_grid)) for j in range(n_laps + 1)]
        lap_times[drv] = [b - a for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
        for j in range(n_laps):
            lap_start, lap_end = start + bounds[j], start + bounds[j + 1]
            lt = lap_end - lap_start
            laps_rows.append(
                {
                    "Driver": drv,
                    "DriverNumber": num,
                    "LapNumber": j + 1,
                    "LapStartTime": lap_start,
                    "LapEndTime": lap_end,
                    "LapTime": lt,
                    "Sector1Time": lt * 0.3,
                    "Sector2Time": lt * 0.4,
                    "Sector3Time": lt * 0.3,
                    "PitInTime": np.nan,
                    "PitOutTime": np.nan,
                    "Compound": "SOFT",
                    "TyreLife": float(j + 1),
                    "IsAccurate": j > 0,
                    "Deleted": False,
                }
            )

    laps = pd.DataFrame(laps_rows)
    laps["Driver"] = laps["Driver"].astype("object")
    laps["DriverNumber"] = laps["DriverNumber"].astype("object")
    laps["Compound"] = laps["Compound"].astype("object")
    laps["LapNumber"] = laps["LapNumber"].astype("Int64")
    laps["IsAccurate"] = laps["IsAccurate"].astype("boolean")
    laps["Deleted"] = laps["Deleted"].astype("boolean")
    return SyntheticSession(
        name=session_name,
        event_name=f"{track.name.replace('_', ' ').title()} Grand Prix",
        track=track,
        laps=laps.sort_values(["Driver", "LapNumber"]).reset_index(drop=True),
        pos=pos,
        car=car,
        lap_times_s=lap_times,
        truth_t=t_grid,
        truth_s=s_grid,
        run_start_s=starts,
    )


#: Fixture name -> track constructor (``apex track build --fixture <name>``).
FIXTURES: dict[str, Callable[[], SyntheticTrack]] = {
    "synthetic_ellipse": ellipse_track,
    "synthetic_figure8": figure_eight_track,
}

#: A realistic session size: 20 cars, 3 laps each (lap 1 is an out-lap -> 40 accurate laps).
DEFAULT_DRIVERS: tuple[str, ...] = tuple(f"D{i:02d}" for i in range(20))


def lap_points(session: SyntheticSession) -> list[LapPoints]:
    """Accurate laps of a synthetic session as reconstruction input."""
    from apex_zero.data.processed import iter_laps
    from apex_zero.track.centerline import LapPoints  # noqa: F811

    return [
        LapPoints(
            lap_id=f"{dl.driver}/{dl.lap_number}",
            t=dl.pos["SessionTime"].to_numpy(dtype=np.float64),
            xyz=dl.pos[["X", "Y", "Z"]].to_numpy(dtype=np.float64),
            t_start=float(dl.lap["LapStartTime"]),
            t_end=float(dl.lap["LapEndTime"]),
        )
        for dl in iter_laps(session.laps, session.pos, session.car, accurate_only=True)
    ]


def synthetic_config(
    track: SyntheticTrack, name: str = "synthetic", **overrides: Any
) -> TrackConfig:
    """Track config for a synthetic track (see module docstring for the smoothing choice)."""
    data: dict[str, Any] = {
        "name": name,
        "official_length_m": track.length_m,
        "width_prior_m": {"min": 8.0, "max": 20.0},
        "width_margin_m": 1.0,
        "smoothing": {"seed": 25.0, "xy": 15.0, "z": 60.0, "width": 40.0, "kappa": 20.0},
        "sessions": {"reference": {"year": 2024, "event": "Synthetic", "session": "Q"}},
    }
    data.update(overrides)
    return TrackConfig.model_validate(data)
