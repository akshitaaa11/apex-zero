from __future__ import annotations

import numpy as np
import pytest

from apex_zero.qss.line_opt import QssLine
from apex_zero.sim.params import CarParams, load_car_params
from apex_zero.track.asset import TrackAsset
from apex_zero.track.frenet import RefLine
from apex_zero.track.reconstruct import heading_curvature
from apex_zero.track.synthetic import SyntheticTrack, blob_track
from tests.unit.sim.conftest import REPO


@pytest.fixture(scope="session")
def car() -> CarParams:
    return load_car_params(REPO / "configs" / "cars" / "f1_2024.yaml")


def asset_from_xy(name: str, xy: np.ndarray, half_width: float = 6.0) -> TrackAsset:
    """A flat TrackAsset from a closed 2D polyline (tests only)."""
    line = RefLine.resample(np.column_stack([xy, np.zeros(len(xy))]), 1.0)
    psi, kappa = heading_curvature(line, 0.0)
    n = len(line.s)
    return TrackAsset(
        name=name,
        length=line.length,
        s=line.s,
        x=line.xyz[:, 0],
        y=line.xyz[:, 1],
        z=np.zeros(n),
        psi=psi,
        kappa=kappa,
        grade=np.zeros(n),
        bank=np.zeros(n),
        w_left=np.full(n, half_width),
        w_right=np.full(n, half_width),
        source_sessions=("test",),
        build_hash="0" * 64,
    )


def circle_asset(radius: float, half_width: float = 6.0) -> TrackAsset:
    a = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    return asset_from_xy("circle", radius * np.column_stack([np.cos(a), np.sin(a)]), half_width)


def stadium_line(straight: float, radius: float, ds: float = 1.0) -> QssLine:
    """Two straights joined by two semicircles (CCW), as a QssLine with n = 0."""
    half = np.pi * radius
    length = 2 * straight + 2 * half
    k = int(round(length / ds))
    s = np.arange(k) * (length / k)
    u = np.mod(s, straight + half)
    kappa = np.where(u < straight, 0.0, 1.0 / radius)
    z = np.zeros(k)
    return QssLine(
        s_path=s,
        length=length,
        s_ref=s,
        n=z,
        xyz=np.zeros((k, 3)),
        kappa=kappa,
        grade=z,
        bank=z,
        kappa_v=z,
        kappa_ref=kappa,
        n_opt=z,
        s_opt=s,
    )


@pytest.fixture(scope="session")
def blob_asset() -> TrackAsset:
    t: SyntheticTrack = blob_track()
    return asset_from_xy("blob", t.xyz[:, :2], half_width=t.half_width_m)


def mixed_line(ds: float = 1.0) -> QssLine:
    """Straights and corners of very different radii (25-400 m): slow corners are grip-limited,
    fast ones downforce-limited, straights power/drag-limited, so the three calibration
    scales are separately identifiable. Only the curvature profile matters to the solver."""
    parts = [
        (900, 0.0),
        (80, 1 / 25),
        (300, 0.0),
        (190, 1 / 60),
        (500, 0.0),
        (470, 1 / 150),
        (700, 0.0),
        (630, -1 / 400),
        (400, 0.0),
        (240, 1 / 80),
    ]
    kappa = np.concatenate([np.full(int(n / ds), k) for n, k in parts])
    m = len(kappa)
    s = np.arange(m) * ds
    z = np.zeros(m)
    return QssLine(
        s_path=s,
        length=m * ds,
        s_ref=s,
        n=z,
        xyz=np.zeros((m, 3)),
        kappa=kappa,
        grade=z,
        bank=z,
        kappa_v=z,
        kappa_ref=kappa,
        n_opt=z,
        s_opt=s,
    )
