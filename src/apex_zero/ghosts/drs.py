"""DRS use of a session mapped onto a track's ``s`` (input to ``track.drs.zones_from_samples``).

Every accurate lap's position samples are projected onto the track (windowed Frenet
projection); each car-data sample gets ``s`` by interpolating the projected ``s(t)`` at its
time (``s`` unwrapped within the lap). No ghost validation is involved, so laps refused as
ghosts still count.

DRS codes (OpenF1 ``car_data.drs``, docs table "from FastF1", described there as the
*supposed* interpretation; checked 2026-12-02): 0/1 off, 8 detected (eligible once in the
activation zone), **10, 12, 14 on**; 2, 3, 9 undocumented (treated as not open).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apex_zero.config.paths import Paths
from apex_zero.data import cache
from apex_zero.ghosts.extract import lap_with_context
from apex_zero.track.asset import TrackAsset
from apex_zero.track.centerline import LapPoints, continuous_s, project_laps

__all__ = ["DRS_OPEN_CODES", "session_drs_samples"]

DRS_OPEN_CODES: tuple[int, ...] = (10, 12, 14)
FloatArray = NDArray[np.float64]


def session_drs_samples(
    paths: Paths, key: cache.SessionKey, asset: TrackAsset, window_m: float = 50.0
) -> tuple[FloatArray, NDArray[np.bool_], int]:
    """``(s, is_open, n_laps)`` over all accurate laps of a processed session."""
    laps = pd.read_parquet(cache.laps_path(paths, key))
    acc = laps[laps["IsAccurate"].fillna(False).astype(bool) & laps["LapTime"].notna()]
    s_out: list[FloatArray] = []
    o_out: list[NDArray[np.bool_]] = []
    n = 0
    for _, row in acc.iterrows():
        drv, lap = str(row["Driver"]), int(row["LapNumber"])
        t0, t1 = float(row["LapStartTime"]), float(row["LapEndTime"])
        pos, _ = lap_with_context(paths, key, drv, lap, t0, t1, "pos", 0.0)
        car, _ = lap_with_context(paths, key, drv, lap, t0, t1, "car", 0.0)
        if len(pos) < 8 or car.empty:
            continue
        lp = LapPoints(
            f"{drv}/{lap}",
            pos["SessionTime"].to_numpy(dtype=np.float64),
            pos[["X", "Y", "Z"]].to_numpy(dtype=np.float64),
            t0,
            t1,
        )
        ((s, _, _),) = project_laps(asset.line, [lp], None, window_m)
        ok = np.isfinite(s)
        if ok.sum() < 8:
            continue
        k = 2 * np.pi / asset.length
        s_u = np.unwrap(continuous_s(s[ok], asset.length) * k) / k
        tc = car["SessionTime"].to_numpy(dtype=np.float64)
        inside = (tc >= lp.t[ok][0]) & (tc <= lp.t[ok][-1])
        s_out.append(np.mod(np.interp(tc[inside], lp.t[ok], s_u), asset.length))
        codes = car["DRS"].to_numpy(dtype=np.float64, na_value=np.nan)[inside]
        o_out.append(np.isin(codes, DRS_OPEN_CODES))
        n += 1
    if not s_out:
        return np.zeros(0), np.zeros(0, dtype=bool), 0
    return np.concatenate(s_out), np.concatenate(o_out), n
