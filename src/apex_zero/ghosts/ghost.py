"""``Ghost``: a real driver lap resampled to 50 Hz along a track (P3.1). Format version 3.

A ghost has **progress, not a line** (ADR 0003): ``s(t)`` along the track's reference line plus
the car channels. ``x, y, z`` are the reference line's position at ``s`` (for drawing), not the
car's. Telemetry is 2023+ via OpenF1 only (ADR 0005).

On disk (``<APEX_PROCESSED_DIR>/ghosts/<track>/``)::

    <id>.npz    t, s, x, y, z, speed, throttle (float64); brake (bool); gear, drs (int16)
    <id>.json   GhostMeta, including the sha256 of the .npz

``id`` is ``<year>_<session>_<DRIVER>_<lap>`` (e.g. ``2024_Q_VER_11``). Channels (all ``(K,)``,
SI): ``t`` [s] from the ``s = 0`` crossing, uniform at 50 Hz except the last sample, which is the
exact ``s = L`` crossing; ``s`` [m]; ``speed`` [m/s]; ``throttle`` [fraction]; ``brake`` on/off
(no pressure); ``gear``; ``drs`` (raw feed code; -1 where unknown).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from apex_zero.errors import GhostAlignmentError

__all__ = [
    "CHANNELS",
    "GHOST_VERSION",
    "Ghost",
    "GhostMeta",
    "ghost_dir",
    "ghost_id",
    "list_ghosts",
]

GHOST_VERSION: int = 3
CHANNELS: tuple[str, ...] = (
    "t",
    "s",
    "x",
    "y",
    "z",
    "speed",
    "throttle",
    "brake",
    "gear",
    "drs",
)
_DTYPES: dict[str, type[np.generic]] = {
    "brake": np.bool_,
    "gear": np.int16,
    "drs": np.int16,
}

FloatArray = NDArray[np.float64]


def ghost_id(year: int, session: str, driver: str, lap_number: int) -> str:
    """``<year>_<session>_<DRIVER>_<lap>``."""
    return f"{year}_{session}_{driver}_{lap_number}"


def ghost_dir(processed_dir: Path, track: str) -> Path:
    """Directory of a track's ghosts."""
    return processed_dir / "ghosts" / track


class GhostMeta(BaseModel):
    """Provenance and validation of a ghost."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ghost_version: int = GHOST_VERSION
    apex_zero_version: str
    id: str
    driver: str
    driver_number: str
    team: str | None
    year: int
    event_name: str
    session: str
    lap_number: int
    official_lap_time_s: float
    lap_time_s: float
    source: str
    source_version: str
    session_key: str
    input_sha256: dict[str, str]
    track: str
    track_build_hash: str
    track_length_m: float
    rate_hz: float
    # validation (P3.4)
    lap_time_error_s: float
    inside_frac: float
    position_rms_m: float
    max_backward_m: float
    fusion_ell_s: float
    lateral_residual_rms_m: float
    # session -> asset frame (ghosts/frame.py); zero for the asset's own sessions
    frame_rotation_deg: float = 0.0
    frame_translation_m: list[float] = [0.0, 0.0]
    frame_dz_m: float = 0.0
    car_frozen_s: float = 0.0
    npz_sha256: str = ""


@dataclass(frozen=True)
class Ghost:
    """Immutable ghost (arrays read-only)."""

    meta: GhostMeta
    t: FloatArray = field(repr=False)
    s: FloatArray = field(repr=False)
    x: FloatArray = field(repr=False)
    y: FloatArray = field(repr=False)
    z: FloatArray = field(repr=False)
    speed: FloatArray = field(repr=False)
    throttle: FloatArray = field(repr=False)
    brake: NDArray[np.bool_] = field(repr=False)
    gear: NDArray[np.int16] = field(repr=False)
    drs: NDArray[np.int16] = field(repr=False)

    def __post_init__(self) -> None:
        n = len(self.t)
        for name in CHANNELS:
            arr = np.ascontiguousarray(getattr(self, name), dtype=_DTYPES.get(name, np.float64))
            if arr.shape != (n,):
                raise ValueError(f"channel {name} has shape {arr.shape}, expected ({n},)")
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        if n < 2 or np.any(np.diff(self.t) <= 0):
            raise ValueError("t must be strictly increasing")
        if np.any(np.diff(self.s) < 0):
            raise ValueError("s must be non-decreasing")
        if not np.isfinite(self.t).all() or not np.isfinite(self.s).all():
            raise ValueError("t and s must be finite")

    @property
    def lap_time_s(self) -> float:
        """Duration from the ``s = 0`` to the ``s = L`` crossing [s]."""
        return float(self.t[-1] - self.t[0])

    def time_at(self, s: FloatArray) -> FloatArray:
        """Time at distance ``s`` [s] (linear in the 50 Hz samples; ``s`` in ``[0, L]``)."""
        out: FloatArray = np.interp(s, self.s, self.t)
        return out

    def save(self, directory: Path) -> Path:
        """Write ``<id>.npz`` and ``<id>.json``; returns the ``.npz`` path."""
        directory.mkdir(parents=True, exist_ok=True)
        npz = directory / f"{self.meta.id}.npz"
        np.savez(npz, **{c: getattr(self, c) for c in CHANNELS})
        meta = self.meta.model_copy(update={"npz_sha256": _sha256(npz)})
        (directory / f"{self.meta.id}.json").write_text(
            meta.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        return npz

    @classmethod
    def load(cls, directory: Path, gid: str) -> Ghost:
        """Read a ghost written by :meth:`save`, verifying version and checksum.

        Raises:
            GhostAlignmentError: Missing files, another format version or a modified file.
        """
        npz, js = directory / f"{gid}.npz", directory / f"{gid}.json"
        if not npz.is_file() or not js.is_file():
            raise GhostAlignmentError(f"no ghost {gid!r} in {directory}")
        raw = json.loads(js.read_text(encoding="utf-8"))
        if raw.get("ghost_version") != GHOST_VERSION:
            raise GhostAlignmentError(
                f"{gid}: ghost version {raw.get('ghost_version')} != {GHOST_VERSION}; re-extract"
            )
        meta = GhostMeta.model_validate(raw)
        if meta.npz_sha256 != _sha256(npz):
            raise GhostAlignmentError(f"{npz}: checksum mismatch (file modified?)")
        with np.load(npz) as data:
            arrays = {c: np.array(data[c]) for c in CHANNELS}
        return cls(meta=meta, **arrays)


def list_ghosts(processed_dir: Path, track: str | None = None) -> list[GhostMeta]:
    """Metadata of every stored ghost (optionally one track), sorted by track and id."""
    root = processed_dir / "ghosts"
    pattern = f"{track}/*.json" if track is not None else "*/*.json"
    metas = []
    for p in sorted(root.glob(pattern)):
        raw = json.loads(p.read_text(encoding="utf-8"))
        if raw.get("ghost_version") == GHOST_VERSION:
            metas.append(GhostMeta.model_validate(raw))
    return sorted(metas, key=lambda m: (m.track, m.id))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
