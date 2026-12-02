from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from apex_zero.sim.params import CarParams, load_car_params
from apex_zero.sim.vehicle import TrackProfile
from apex_zero.track.synthetic import SyntheticTrack

REPO = Path(__file__).resolve().parents[3]
ERAS = (2023, 2024, 2025, 2026)


@pytest.fixture(scope="session")
def car() -> CarParams:
    return load_car_params(REPO / "configs" / "cars" / "f1_2024.yaml")


@pytest.fixture(scope="session")
def env_check() -> ModuleType:
    """``scripts/env_check.py`` as a module (the scripted driver of P4.8)."""
    spec = importlib.util.spec_from_file_location("env_check", REPO / "scripts" / "env_check.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["env_check"] = mod
    spec.loader.exec_module(mod)
    return mod


def profile_from_synthetic(track: SyntheticTrack) -> TrackProfile:
    """Curvature and grade of a synthetic track on its own 1 m grid."""
    d = np.diff(np.vstack([track.xyz, track.xyz[:1]]), axis=0)
    psi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    seg = np.linalg.norm(d[:, :2], axis=1)
    dpsi = np.diff(np.append(psi, psi[0] + 2 * np.pi * np.round((psi[-1] - psi[0]) / (2 * np.pi))))
    kappa = np.convolve(np.r_[dpsi[-10:], dpsi, dpsi[:10]] / seg.mean(), np.ones(21) / 21, "valid")
    grade = d[:, 2] / np.maximum(seg, 1e-9)
    hw = np.full(len(kappa), track.half_width_m)
    return TrackProfile(
        length=track.length_m,
        kappa=kappa,
        grade=grade,
        bank=np.zeros(len(kappa)),
        w_left=hw,
        w_right=hw,
    )
