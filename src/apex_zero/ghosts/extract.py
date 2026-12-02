"""Turn a driver lap from the processed cache into a validated ghost (P3.2, P3.4).

- **Lap selection**: ``"fastest"`` (the fastest timed, ``IsAccurate``, not-deleted lap), a lap
  number, or the timed lap nearest a given lap time.
- **Merge** (``SKILLS.md`` -> *extract-ghost*): car channels are sampled at the ghost's 50 Hz
  times, linearly for continuous channels (``Speed``, ``Throttle``) and by nearest sample for
  discrete ones (``Brake``, ``nGear``, ``DRS``). Position and car data are on separate ~4 Hz
  clocks; they are never merged before this point.
- **Frame**: positions of a session the asset was not built from are moved into the asset's
  frame first (``ghosts/frame.py``; F1's position frame shifts between seasons).
- **Validation**: :func:`apex_zero.ghosts.align.check_alignment`, plus no frozen car channels
  (``MAX_FROZEN_S``); any failure raises
  :class:`GhostAlignmentError` with every diagnostic, and nothing is written.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apex_zero import __version__
from apex_zero.config.paths import Paths
from apex_zero.data import cache
from apex_zero.errors import GhostAlignmentError
from apex_zero.ghosts.align import FUSION_ELL_S, RATE_HZ, align_lap, check_alignment
from apex_zero.ghosts.frame import align_session_frame
from apex_zero.ghosts.ghost import Ghost, GhostMeta, ghost_id
from apex_zero.track.asset import TrackAsset
from apex_zero.track.centerline import LapPoints

__all__ = [
    "CONTEXT_S",
    "MAX_FROZEN_S",
    "frozen_seconds",
    "LapChoice",
    "extract_ghost",
    "lap_with_context",
    "merge_car",
    "select_lap",
    "top_drivers",
]

#: Seconds of neighbouring-lap samples kept either side of the lap window, so both line
#: crossings sit well inside the data (each lap file alone has one sample of padding).
CONTEXT_S: float = 5.0

#: Longest stretch [s] over which the car channels may repeat exactly. OpenF1's 2026 Suzuka Q
#: car_data froze for some cars (Speed, RPM, gear and throttle constant for tens of seconds,
#: e.g. ANT's pole lap from 63 s in; 50 of 128 accurate laps); in 2024 no lap has even a 2 s
#: run. A frozen speed channel passes every position-based check, so it gets its own.
MAX_FROZEN_S: float = 2.0
_FROZEN_COLS = ("Speed", "RPM", "nGear", "Throttle")

FloatArray = NDArray[np.float64]
LapChoice = Literal["fastest"] | int


def _timed(laps: pd.DataFrame) -> pd.DataFrame:
    return laps[laps["LapTime"].notna() & ~laps["Deleted"].fillna(False).astype(bool)]


def select_lap(
    laps: pd.DataFrame, driver: str, lap: LapChoice = "fastest", lap_time_s: float | None = None
) -> pd.Series:
    """Pick one lap of ``driver`` (code or car number).

    Args:
        laps: ``LAPS``-contract table.
        driver: Three-letter code or car number.
        lap: ``"fastest"`` or a lap number. Ignored when ``lap_time_s`` is given.
        lap_time_s: Pick the timed lap closest to this time instead.

    Raises:
        GhostAlignmentError: No matching lap.
    """
    mine = laps[(laps["Driver"] == driver) | (laps["DriverNumber"] == str(driver))]
    if mine.empty:
        raise GhostAlignmentError(f"no laps for driver {driver!r}")
    timed = _timed(mine)
    if lap_time_s is not None:
        if timed.empty:
            raise GhostAlignmentError(f"{driver}: no timed laps")
        pos = int(np.argmin((timed["LapTime"] - lap_time_s).abs().to_numpy()))
        return timed.iloc[pos]
    if lap == "fastest":
        acc = timed[timed["IsAccurate"].fillna(False).astype(bool)]
        if acc.empty:
            raise GhostAlignmentError(f"{driver}: no accurate timed laps")
        return acc.iloc[int(np.argmin(acc["LapTime"].to_numpy()))]
    sel = mine[mine["LapNumber"] == int(lap)]
    if sel.empty:
        raise GhostAlignmentError(f"{driver}: no lap {lap}")
    row = sel.iloc[0]
    if pd.isna(row["LapTime"]):
        raise GhostAlignmentError(f"{driver} lap {lap} has no official lap time")
    return row


def top_drivers(laps: pd.DataFrame, n: int) -> list[str]:
    """The ``n`` drivers with the fastest accurate timed laps, fastest first."""
    acc = _timed(laps)
    acc = acc[acc["IsAccurate"].fillna(False).astype(bool)]
    best = acc.groupby("Driver")["LapTime"].min().sort_values()
    return [str(d) for d in best.index[:n]]


def frozen_seconds(car: pd.DataFrame) -> float:
    """Longest run [s] of consecutive car samples with identical Speed, RPM, gear and throttle."""
    if len(car) < 2:
        return 0.0
    t = car["SessionTime"].to_numpy(dtype=np.float64)
    x = car[list(_FROZEN_COLS)].to_numpy(dtype=np.float64, na_value=np.nan)
    same = np.all(x[1:] == x[:-1], axis=1)
    longest, start = 0.0, None
    for i, flag in enumerate(same):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            longest = max(longest, float(t[i] - t[start]))
            start = None
    if start is not None:
        longest = max(longest, float(t[-1] - t[start]))
    return longest


def merge_car(car: pd.DataFrame, t_session: FloatArray) -> dict[str, NDArray[np.generic]]:
    """Car channels at session times ``t_session`` (see module docstring for the rules).

    Args:
        car: ``CAR``-contract frame covering ``t_session``.
        t_session: ``(K,)`` session times [s].

    Raises:
        GhostAlignmentError: The car data does not cover the requested times.
    """
    tc = car["SessionTime"].to_numpy(dtype=np.float64)
    if len(tc) < 2 or t_session[0] < tc[0] - 1.0 or t_session[-1] > tc[-1] + 1.0:
        raise GhostAlignmentError("car data does not cover the lap")

    def linear(col: str) -> FloatArray:
        v = car[col].to_numpy(dtype=np.float64, na_value=np.nan)
        ok = np.isfinite(v)
        out: FloatArray = np.interp(t_session, tc[ok], v[ok])
        return out

    idx = np.clip(np.searchsorted(tc, t_session), 1, len(tc) - 1)
    nearest = np.where(np.abs(tc[idx - 1] - t_session) <= np.abs(tc[idx] - t_session), idx - 1, idx)

    def discrete(col: str, fill: int) -> NDArray[np.int64]:
        v = car[col].to_numpy(dtype=np.float64, na_value=np.nan)[nearest]
        out: NDArray[np.int64] = np.where(np.isfinite(v), v, fill).astype(np.int64)
        return out

    return {
        "speed": linear("Speed"),
        "throttle": linear("Throttle"),
        "brake": discrete("Brake", 0).astype(bool),
        "gear": discrete("nGear", 0),
        "drs": discrete("DRS", -1),
    }


def lap_with_context(
    paths: Paths,
    key: cache.SessionKey,
    driver: str,
    lap_number: int,
    t_start: float,
    t_end: float,
    kind: Literal["pos", "car"],
    context_s: float = CONTEXT_S,
) -> tuple[pd.DataFrame, list[str]]:
    """A lap's samples plus ``context_s`` from the neighbouring laps' files (if present).

    Returns:
        The samples (sorted, de-duplicated by ``SessionTime``) and the files used, relative to
        the session directory.

    Raises:
        GhostAlignmentError: The lap's own file is missing (rejected at ingest).
    """
    path_of = cache.pos_path if kind == "pos" else cache.car_path
    root = cache.session_dir(paths, key)
    own = path_of(paths, key, driver, lap_number)
    if not own.is_file():
        raise GhostAlignmentError(f"{driver} lap {lap_number}: telemetry was rejected at ingest")
    frames, used = [], []
    for k in (lap_number - 1, lap_number, lap_number + 1):
        f = path_of(paths, key, driver, k)
        if f.is_file():
            frames.append(pd.read_parquet(f))
            used.append(f.relative_to(root).as_posix())
    df = pd.concat(frames).drop_duplicates("SessionTime").sort_values("SessionTime")
    t = df["SessionTime"]
    return df[(t >= t_start - context_s) & (t <= t_end + context_s)].reset_index(drop=True), used


def extract_ghost(
    paths: Paths,
    key: cache.SessionKey,
    asset: TrackAsset,
    driver: str,
    lap: LapChoice = "fastest",
    lap_time_s: float | None = None,
    team: str | None = None,
) -> Ghost:
    """Build and validate a ghost from a processed session (does not write it).

    Raises:
        GhostAlignmentError: Session missing, no such lap, or a failed validation check.
    """
    meta = cache.read_meta(paths, key)
    if meta is None or not cache.is_complete(paths, key):
        raise GhostAlignmentError(f"session {key} is not in the processed cache")
    laps = pd.read_parquet(cache.laps_path(paths, key))
    row = select_lap(laps, driver, lap, lap_time_s)
    drv, num, n_lap = str(row["Driver"]), str(row["DriverNumber"]), int(row["LapNumber"])
    t_start, t_end = float(row["LapStartTime"]), float(row["LapEndTime"])
    frame = align_session_frame(paths, key, asset)  # identity for the asset's own sessions
    pos, pos_files = lap_with_context(paths, key, drv, n_lap, t_start, t_end, "pos")
    car, car_files = lap_with_context(paths, key, drv, n_lap, t_start, t_end, "car")
    lap_pts = LapPoints(
        lap_id=f"{key}/{drv}/{n_lap}",
        t=pos["SessionTime"].to_numpy(dtype=np.float64),
        xyz=frame.apply(pos[["X", "Y", "Z"]].to_numpy(dtype=np.float64)),
        t_start=t_start,
        t_end=t_end,
    )
    al = align_lap(
        asset,
        lap_pts,
        car["SessionTime"].to_numpy(dtype=np.float64),
        car["Speed"].to_numpy(dtype=np.float64, na_value=np.nan),
    )
    ch = merge_car(car, al.t + al.t0_session)
    official = float(row["LapTime"])
    checks = check_alignment(al, official)
    gid = ghost_id(key.year, key.session, drv, n_lap)
    in_lap = car[(car["SessionTime"] >= t_start) & (car["SessionTime"] <= t_end)]
    frozen = frozen_seconds(in_lap)
    failures = list(checks.failures)
    if frozen >= MAX_FROZEN_S:
        failures.append(f"car channels frozen for {frozen:.1f} s (max {MAX_FROZEN_S} s)")
    if failures:
        raise GhostAlignmentError(f"{gid} failed validation: " + "; ".join(failures))

    s_wrapped = np.mod(al.s, asset.length)
    wanted = {*pos_files, *car_files, "laps.parquet"}
    hashes = {f.path: f.sha256 for f in meta.files if f.path in wanted}
    gmeta = GhostMeta(
        apex_zero_version=__version__,
        id=gid,
        driver=drv,
        driver_number=num,
        team=team,
        year=key.year,
        event_name=meta.event_name,
        session=key.session,
        lap_number=n_lap,
        official_lap_time_s=official,
        lap_time_s=al.lap_time_s,
        source=meta.source,
        source_version=meta.source_version,
        session_key=str(key),
        input_sha256=hashes,
        track=asset.name,
        track_build_hash=asset.build_hash,
        track_length_m=asset.length,
        rate_hz=RATE_HZ,
        lap_time_error_s=checks.lap_time_error_s,
        inside_frac=checks.inside_frac,
        position_rms_m=checks.position_rms_m,
        max_backward_m=al.backward_m,
        fusion_ell_s=FUSION_ELL_S,
        lateral_residual_rms_m=float(np.sqrt(np.mean(al.sample_n**2))),
        frame_rotation_deg=frame.rotation_deg,
        frame_translation_m=[float(v) for v in frame.translation_m],
        frame_dz_m=frame.dz_m,
        car_frozen_s=frozen,
    )
    return Ghost(
        meta=gmeta,
        t=al.t,
        s=al.s,
        x=asset.at("x", s_wrapped),
        y=asset.at("y", s_wrapped),
        z=asset.at("z", s_wrapped),
        speed=np.asarray(ch["speed"], dtype=np.float64),
        throttle=np.asarray(ch["throttle"], dtype=np.float64),
        brake=np.asarray(ch["brake"], dtype=bool),
        gear=np.asarray(ch["gear"], dtype=np.int16),
        drs=np.asarray(ch["drs"], dtype=np.int16),
    )
