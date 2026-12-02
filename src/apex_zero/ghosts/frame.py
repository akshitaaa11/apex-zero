"""Align the position frame of a session to a track asset's frame (other sessions than its own).

F1 positions come in a per-session world frame. For the same circuit it is the same up to a
rigid shift: the 2026 Suzuka Q positions register to the asset built from 2024 Q with scale
1.0003 and rotation -0.01 deg but a translation of (+9.2, -30.1) m (2024 Q itself: 0.2 m). A
ghost from such a session must be moved into the asset frame before projection, or it would
sit ~30 m off the track.

Method: positions of up to ``max_laps`` accurate laps are registered to the asset's reference
line with the ICP + Umeyama fit of ``track.edges.fit_similarity``, started from the identity
(local refinement only: no mirror, no large rotation). The similarity fit checks
the units (``|scale - 1| <= MAX_SCALE_DEV``); the **rigid** fit (scale fixed to 1) is
applied. The residual RMS includes the cars' racing-line offset from the geometric
centerline (~1.7 m at Suzuka) and must stay below ``MAX_RMS_M`` (a different layout gives far
more). A constant height offset ``dz`` is the median of the cars' ``z`` minus the asset's at
their projected ``s``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apex_zero.config.paths import Paths
from apex_zero.data import cache
from apex_zero.errors import GhostAlignmentError
from apex_zero.track.asset import TrackAsset
from apex_zero.track.edges import Registration, fit_similarity
from apex_zero.track.frenet import world_to_frenet

__all__ = ["MAX_RMS_M", "MAX_SCALE_DEV", "FrameAlignment", "align_session_frame"]

FloatArray = NDArray[np.float64]
MAX_SCALE_DEV: float = 0.002
MAX_RMS_M: float = 3.0


@dataclass(frozen=True)
class FrameAlignment:
    """Rigid map of session positions into the asset frame (identity for the asset's sessions).

    Attributes:
        rotation_deg: Rotation [deg].
        translation_m: ``(2,)`` translation [m].
        dz_m: Height offset [m].
        scale: Similarity-fit scale (units check only; not applied).
        rms_m: Residual RMS of the rigid fit [m].
        identity: The session is one the asset was built from (no transform).
    """

    rotation_deg: float
    translation_m: FloatArray
    dz_m: float
    scale: float
    rms_m: float
    identity: bool = False

    def apply(self, xyz: FloatArray) -> FloatArray:
        """``(M, 3)`` session positions -> asset frame."""
        if self.identity:
            return np.asarray(xyz, dtype=np.float64)
        a = np.deg2rad(self.rotation_deg)
        r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        out = np.array(xyz, dtype=np.float64)
        out[:, :2] = out[:, :2] @ r.T + self.translation_m
        out[:, 2] += self.dz_m
        return out


def align_session_frame(
    paths: Paths, key: cache.SessionKey, asset: TrackAsset, max_laps: int = 30
) -> FrameAlignment:
    """Fit the session-to-asset frame (module docstring).

    Raises:
        GhostAlignmentError: Too few positions, or the fit says this is not the same track in
            the same units.
    """
    if str(key) in asset.source_sessions:
        return FrameAlignment(0.0, np.zeros(2), 0.0, 1.0, 0.0, identity=True)
    laps = pd.read_parquet(cache.laps_path(paths, key))
    acc = laps[laps["IsAccurate"].fillna(False).astype(bool) & laps["LapTime"].notna()]
    frames = []
    for _, row in acc.head(max_laps).iterrows():
        f = cache.pos_path(paths, key, str(row["Driver"]), int(row["LapNumber"]))
        if f.is_file():
            frames.append(pd.read_parquet(f)[["X", "Y", "Z"]].to_numpy(dtype=np.float64))
    if not frames:
        raise GhostAlignmentError(f"{key}: no accurate-lap positions to align the frame")
    xyz = np.vstack(frames)
    xy = xyz[:: max(1, len(xyz) // 4000), :2]
    # Local fit from the identity (translation between centroids): session frames differ by a
    # small rigid shift, never a mirror or a large rotation. A global search would be ambiguous
    # on symmetric layouts (a figure-eight fits rotated by 180 deg, i.e. driven backwards).
    t0 = asset.xyz[:, :2].mean(axis=0) - xy.mean(axis=0)
    ident = Registration(1.0, 0.0, t0, False, float("nan"), float("nan"), float("nan"))
    sim: Registration = fit_similarity(asset.line, xy, start=ident)
    if abs(sim.scale - 1.0) > MAX_SCALE_DEV:
        raise GhostAlignmentError(
            f"{key}: position frame scale {sim.scale:.5f} vs {asset.name} (allowed 1 ± "
            f"{MAX_SCALE_DEV}): different units or layout"
        )
    rigid = fit_similarity(asset.line, xy, with_scale=False, start=sim)
    if rigid.rms_m > MAX_RMS_M:
        raise GhostAlignmentError(
            f"{key}: frame fit RMS {rigid.rms_m:.2f} m (max {MAX_RMS_M} m): different layout?"
        )
    al = FrameAlignment(rigid.rotation_deg, rigid.translation, 0.0, sim.scale, rigid.rms_m)
    moved = al.apply(xyz[:: max(1, len(xyz) // 4000)])
    proj = world_to_frenet(asset.line, np.column_stack([moved[:, :2], moved[:, 2]]))
    ok = np.isfinite(proj.s)
    dz = float(np.median(moved[ok, 2] - asset.at("z", proj.s[ok])))
    return FrameAlignment(rigid.rotation_deg, rigid.translation, -dz, sim.scale, rigid.rms_m)
