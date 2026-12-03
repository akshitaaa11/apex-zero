"""Build a ``TrackAsset`` from processed sessions (P2.4, P2.8).

``build_track(config, sessions)`` loads every **accurate** lap (``IsAccurate``: no pit or out
laps) of the given sessions from the processed cache and calls :func:`reconstruct`:

1. Seed from the fastest accurate lap; iterative median refinement (``centerline.py``).
2. Boundaries from the lateral spread; the line moves to the middle of the band (``width.py``).
2b. **Reference line** (asset v2): with measured edges that match the whole lap and
   ``edges.reference_line: edges_midline`` (the default), the line is replaced by the
   **geometric centerline**, the midpoint of the registered edges (smoothed at
   ``smoothing.xy``). The feed's own position line is racing-line-like (~0.5 % shorter,
   ``docs/data.md``) and would bias every Frenet quantity towards one driving line. Without
   edges (synthetic tracks) the feed line stays the reference.
3. Start/finish (P2.4): every lap's position at its start time (interpolated between the two
   samples around the timing-line crossing) is projected onto the line; the circular mean of
   those ``s`` becomes ``s = 0``.
4. All samples are re-projected onto the final line; final boundaries (not re-centred),
   elevation, grade and banking from those projections (``elevation.py``).
5. Heading and curvature from the final line; validation report.

The report records the length error against ``official_length_m`` and, for each driver's
fastest accurate lap, the fraction of samples inside the track limit (the P7.4 rule: up to
``TRACK_LIMIT_HALF_CAR_M`` beyond a measured edge; the strict fraction is reported too). The
build hash covers the config, the input files and the source of the reconstruction modules
(``code_versions``).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from apex_zero import __version__
from apex_zero.config.paths import Paths, resolve_paths
from apex_zero.config.track import SessionRef, TrackConfig
from apex_zero.data import cache
from apex_zero.errors import TrackReconstructionError
from apex_zero.track.asset import ASSET_VERSION, JSONScalar, TrackAsset
from apex_zero.track.centerline import (
    LapPoints,
    periodic_smooth,
    project_laps,
    refine_line,
    seed_line,
)
from apex_zero.track.edges import ExternalTrack, register_edges
from apex_zero.track.elevation import estimate_bank, fit_elevation
from apex_zero.track.frenet import RefLine, frenet_to_world, interp_periodic, world_to_frenet
from apex_zero.track.width import estimate_width
from apex_zero.utils.logging import get_logger

__all__ = [
    "build_track",
    "heading_curvature",
    "load_external_edges",
    "load_laps",
    "load_track_config",
    "reconstruct",
    "resolve_sessions",
    "shift_start",
    "track_dir",
]

log = get_logger(__name__)
FloatArray = NDArray[np.float64]


#: The P7.4 track limit: a position counts as inside up to half a car width beyond the measured
#: edge (the car still has wheels on track). 1.0 m: the build check uses 2024 positions, and
#: 2022-2025 cars are 2.0 m wide (2026: 1.9 m).
TRACK_LIMIT_HALF_CAR_M: float = 1.0

#: Modules whose code shapes the asset; their source hashes are part of the build hash, so a
#: reconstruction change gives a new hash (and ghosts extracted on the old build are stale).
_CODE_MODULES: tuple[str, ...] = (
    "track/reconstruct.py",
    "track/centerline.py",
    "track/edges.py",
    "track/width.py",
    "track/elevation.py",
    "track/frenet.py",
    "track/asset.py",
    "data/tumftm.py",
)


def code_versions() -> dict[str, str]:
    """sha256 (first 16 hex digits) of each reconstruction module's source."""
    root = Path(__file__).resolve().parents[1]
    out = {}
    for rel in _CODE_MODULES:
        f = root / rel
        out[rel] = hashlib.sha256(f.read_bytes()).hexdigest()[:16] if f.is_file() else "missing"
    return out


def load_track_config(path: Path) -> TrackConfig:
    """Parse ``configs/tracks/<name>.yaml``."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return TrackConfig.model_validate(data)


def track_dir(paths: Paths, name: str) -> Path:
    """Directory of a built track: ``<APEX_PROCESSED_DIR>/tracks/<name>/``."""
    return paths.processed_dir / "tracks" / name


def resolve_sessions(paths: Paths, refs: Sequence[SessionRef]) -> list[cache.SessionKey]:
    """Processed-cache keys of the configured sessions (they must have been fetched).

    Raises:
        TrackReconstructionError: A session is not in the processed cache (or not intact).
    """
    keys = []
    for ref in refs:
        key = cache.alias_lookup(paths, ref.source, ref.year, ref.event, ref.session)
        if key is None:
            key = cache.SessionKey(
                ref.year, cache.slugify(ref.event), cache.normalize_session(ref.session)
            )
        meta = cache.read_meta(paths, key)
        if meta is None or meta.source != ref.source or not cache.is_complete(paths, key):
            raise TrackReconstructionError(
                f"{ref.year} {ref.event} {ref.session} ({ref.source}) is not in the processed "
                "cache; "
                + (
                    f"run `apex data fetch --year {ref.year} --event {ref.event!r} "
                    f"--session {ref.session}`"
                    if ref.source == "openf1"
                    else "write it with SyntheticSession.write()"
                )
            )
        keys.append(key)
    return keys


def load_laps(paths: Paths, keys: Sequence[cache.SessionKey]) -> tuple[list[LapPoints], list[str]]:
    """Accurate laps of the sessions as :class:`LapPoints`, plus the sessions' input hashes."""
    laps: list[LapPoints] = []
    hashes: list[str] = []
    for key in keys:
        meta = cache.read_meta(paths, key)
        assert meta is not None
        hashes.extend(f"{key}/{f.path}:{f.sha256}" for f in meta.files if f.path == "laps.parquet")
        table = pd.read_parquet(cache.laps_path(paths, key))
        acc = table[table["IsAccurate"].fillna(False).astype(bool)]
        for _, lap in acc.iterrows():
            f = cache.pos_path(paths, key, str(lap["Driver"]), int(lap["LapNumber"]))
            if not f.is_file():
                continue
            rec = next(
                r
                for r in meta.files
                if r.path == f.relative_to(cache.session_dir(paths, key)).as_posix()
            )
            hashes.append(f"{key}/{rec.path}:{rec.sha256}")
            pos = pd.read_parquet(f)
            laps.append(
                LapPoints(
                    lap_id=f"{key}/{lap['Driver']}/{int(lap['LapNumber'])}",
                    t=pos["SessionTime"].to_numpy(dtype=np.float64),
                    xyz=pos[["X", "Y", "Z"]].to_numpy(dtype=np.float64),
                    t_start=float(lap["LapStartTime"]),
                    t_end=float(lap["LapEndTime"]),
                )
            )
    return laps, hashes


def heading_curvature(line: RefLine, ell_kappa_m: float = 0.0) -> tuple[FloatArray, FloatArray]:
    """Heading ``psi`` [rad] and signed curvature ``kappa = dpsi/ds`` [1/m] (central diffs).

    ``kappa`` uses the wrapped heading change between neighbours, so it is continuous across
    the ±π wrap and the loop seam. ``ell_kappa_m > 0`` smooths it further.
    """
    xy = line.xyz[:, :2]
    t = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    psi = np.arctan2(t[:, 1], t[:, 0])
    dpsi = np.angle(np.exp(1j * (np.roll(psi, -1) - np.roll(psi, 1))))
    kappa = dpsi / (2 * line.ds)
    if ell_kappa_m > 0:
        kappa = periodic_smooth(line.s, kappa, line.length, ell_kappa_m, line.s)
    return psi, kappa


def shift_start(line: RefLine, s0: float) -> RefLine:
    """The same loop with ``s = 0`` moved to ``s0`` of ``line``."""
    xyz = interp_periodic(line.s, line.xyz, line.s + s0, line.length)
    return RefLine(s=line.s.copy(), xyz=xyz, length=line.length)


def _start_positions(laps: Sequence[LapPoints]) -> FloatArray:
    out = []
    for lap in laps:
        i = int(np.searchsorted(lap.t, lap.t_start))
        if i == 0 or i >= len(lap.t):
            continue
        w = (lap.t_start - lap.t[i - 1]) / (lap.t[i] - lap.t[i - 1])
        out.append(lap.xyz[i - 1] + w * (lap.xyz[i] - lap.xyz[i - 1]))
    return np.array(out)


def _circular_mean(s: FloatArray, length: float) -> float:
    ang = s * (2 * np.pi / length)
    return float(
        np.mod(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) * length / (2 * np.pi), length)
    )


def reconstruct(
    config: TrackConfig,
    laps: Sequence[LapPoints],
    source_sessions: Sequence[str],
    input_hashes: Sequence[str] = (),
    external: ExternalTrack | None = None,
) -> TrackAsset:
    """Reconstruct a track from accurate laps (see module docstring).

    ``external`` (from ``config.edges``) supplies measured edges, used where the layout
    matches; elsewhere widths come from the cars' spread if observable, else from
    ``nominal_width_m`` (recorded as assumed).

    Raises:
        TrackReconstructionError: Too few laps or samples, or a degenerate result.
    """
    t0 = time.perf_counter()
    if len(laps) < 3:
        raise TrackReconstructionError(f"need at least 3 accurate laps, got {len(laps)}")
    sm = config.smoothing
    fastest = min(laps, key=lambda lap: lap.t_end - lap.t_start)
    line = seed_line(fastest, ell_m=sm.seed)
    line, proj = refine_line(
        line,
        laps,
        iterations=config.refine_iterations,
        bin_m=config.bin_m,
        ell_xy_m=sm.xy,
        ell_z_m=sm.z,
        window_m=config.window_m,
    )

    s_all = np.concatenate([p[0] for p in proj])
    n_all = np.concatenate([p[1] for p in proj])
    prior = config.width_prior_m
    if config.recentre:
        band = estimate_width(
            line.s,
            line.length,
            s_all,
            n_all,
            bin_m=config.width_bin_m,
            margin_m=config.width_margin_m,
            w_min=prior.w_min,
            w_max=prior.w_max,
            ell_m=sm.xy,
        )
        line = RefLine.resample(frenet_to_world(line, line.s, band.centre_n), line.ds)

    # 2b: geometric centerline from the measured edges
    reference_line = "feed"
    feed_report: dict[str, JSONScalar] = {}
    s_new_of_old: FloatArray | None = None
    pre = None
    allowance = config.edges.max_outside_m if config.edges is not None else 3.0
    if (
        external is not None
        and config.edges is not None
        and config.edges.reference_line == "edges_midline"
    ):
        pre = register_edges(
            line, external.xy, external.w_left, external.w_right, max_outside_m=allowance
        )
        if not pre.matched.all():
            raise TrackReconstructionError(
                f"edges match only {pre.matched.mean():.1%} of the lap; edges_midline needs "
                "the whole lap (set edges.reference_line: feed)"
            )
        mid_n = periodic_smooth(line.s, pre.mid_n, line.length, sm.xy, line.s)
        mid_xyz = frenet_to_world(line, line.s, mid_n)
        seg = np.linalg.norm(np.diff(np.vstack([mid_xyz, mid_xyz[:1]]), axis=0), axis=1)
        s_new_of_old = np.concatenate([[0.0], np.cumsum(seg)[:-1]])  # midline arc at old grid
        feed_report = {
            "feed_line_length_m": line.length,
            "feed_line_offset_p95_m": float(np.percentile(np.abs(mid_n), 95)),
            "feed_line_offset_max_m": float(np.abs(mid_n).max()),
        }
        old_s = line.s
        old_len = line.length
        line = RefLine.resample(mid_xyz, line.ds)
        s_new_of_old = s_new_of_old * (line.length / float(seg.sum()))
        reference_line = "edges_midline"

    # P2.4: s = 0 at the timing line
    starts = _start_positions(laps)
    if len(starts) < 3:
        raise TrackReconstructionError("too few laps with samples around the start crossing")
    s_start = world_to_frenet(line, starts).s
    s0 = _circular_mean(s_start, line.length)
    line = shift_start(line, s0)

    if s_new_of_old is not None:  # projection hints: old-line s -> midline s
        grid = np.append(old_s, old_len)
        new = np.append(s_new_of_old, line.length)
        proj = [
            (np.interp(np.mod(np.nan_to_num(p[0], nan=0.0), old_len), grid, new), *p[1:])
            for p in proj
        ]
    hints = [np.mod(np.nan_to_num(p[0], nan=0.0) - s0, line.length) for p in proj]
    proj = project_laps(line, laps, hints, config.window_m)
    s_all = np.concatenate([p[0] for p in proj])
    n_all = np.concatenate([p[1] for p in proj])
    h_all = np.concatenate([p[2] for p in proj])

    width = estimate_width(
        line.s,
        line.length,
        s_all,
        n_all,
        bin_m=config.width_bin_m,
        margin_m=config.width_margin_m,
        w_min=prior.w_min,
        w_max=prior.w_max,
        ell_m=sm.width,
        recentre=False,
    )
    spread = float(np.median(width.bin_hi - width.bin_lo))
    observable = spread >= config.min_observed_spread_m
    edge_report: dict[str, JSONScalar] = {}
    matched = np.zeros(len(line.s), dtype=bool)
    ext_edges = None
    if external is not None:
        ext_edges = register_edges(
            line,
            external.xy,
            external.w_left,
            external.w_right,
            max_outside_m=allowance,
            transform=None if pre is None else (pre.registration, pre.rigid),
        )
        matched = ext_edges.matched
        reg = ext_edges.registration
        edge_report = {
            "edges_source": external.source,
            "edges_sha256": external.sha256,
            "edges_matched_frac": float(matched.mean()),
            "edges_line_outside_frac": float(ext_edges.outside.mean()),
            "registration_scale": reg.scale,
            "registration_rotation_deg": reg.rotation_deg,
            "registration_mirrored": reg.mirrored,
            "registration_rms_m": reg.rms_m,
            "registration_p95_m": reg.p95_m,
            "line_to_edges_centre_length_ratio": reg.length_ratio,
            "line_offset_from_edges_centre_p95_m": float(
                np.percentile(np.abs(ext_edges.offset_n[matched]), 95)
            )
            if matched.any()
            else None,
        }
        if pre is not None:
            # the units check (scale) compares the cars' positions with the measured
            # centerline: take it from the registration of the feed line, not of the midline
            # built from the edges themselves
            r0 = pre.registration
            xy2 = np.column_stack([line.xyz[:, :2], np.zeros(len(line.s))])
            ext_closed = np.vstack([external.xy, external.xy[:1]])
            ext_len = float(np.linalg.norm(np.diff(ext_closed, axis=0), axis=1).sum())
            edge_report |= {
                "line_to_edges_centre_length_ratio": RefLine.resample(xy2, 0.25).length / ext_len,
                "registration_scale": r0.scale,
                "registration_rotation_deg": r0.rotation_deg,
                "registration_rms_m": r0.rms_m,
                "registration_p95_m": r0.p95_m,
            }
    if observable:
        base_source = "observed"
        w_left, w_right = width.w_left.copy(), width.w_right.copy()
    elif config.nominal_width_m is not None:
        base_source = "config_nominal"
        w_left = np.full(len(line.s), config.nominal_width_m / 2)
        w_right = w_left.copy()
    elif ext_edges is not None and matched.all():
        base_source = ""
        w_left, w_right = ext_edges.w_left.copy(), ext_edges.w_right.copy()
    else:
        where = "where the external edges do not match" if ext_edges is not None else ""
        raise TrackReconstructionError(
            f"median lateral spread of the cars is {spread:.2f} m (< "
            f"{config.min_observed_spread_m} m): the positions look map-matched to one "
            f"reference line, so the track width is not observable {where}. Configure "
            "edges (measured) or nominal_width_m (recorded as an assumption)."
        )
    if ext_edges is not None:
        w_left[matched] = ext_edges.w_left[matched]
        w_right[matched] = ext_edges.w_right[matched]
        sources = ["tumftm"] if matched.any() else []
        if not matched.all():
            sources.append(base_source)
        width_source = "+".join(sources)
    else:
        width_source = base_source
    if base_source == "config_nominal" and not matched.all():
        log.warning(
            "width_assumed",
            lateral_spread_m=spread,
            nominal_width_m=config.nominal_width_m,
            assumed_frac=float(1 - matched.mean()),
        )
    elev = fit_elevation(
        line.s, line.xyz[:, 2], line.length, s_all, h_all, bin_m=config.bin_m, ell_z_m=sm.z
    )
    bank_source = "disabled"
    if config.estimate_bank and not observable:
        bank = np.zeros(len(line.s))
        bank_source = "not_observable"
    elif config.estimate_bank:
        bank_source = "observed"
        h_resid = h_all - (
            interp_periodic(line.s, elev.z, s_all, line.length)
            - interp_periodic(line.s, line.xyz[:, 2], s_all, line.length)
        )
        bank = estimate_bank(line.s, line.length, s_all, n_all, h_resid, ell_m=sm.bank)
    else:
        bank = np.zeros(len(line.s))
    psi, kappa = heading_curvature(line, sm.kappa)

    # validation: each driver's fastest lap inside the boundaries
    best: dict[str, int] = {}
    for i, lap in enumerate(laps):
        drv = lap.lap_id.rsplit("/", 1)[0]
        if (
            drv not in best
            or lap.t_end - lap.t_start < laps[best[drv]].t_end - laps[best[drv]].t_start
        ):
            best[drv] = i
    inside, inside_strict, total = 0, 0, 0
    for i in best.values():
        s_l, n_l, _ = proj[i]
        lap = laps[i]
        sel = (lap.t >= lap.t_start) & (lap.t <= lap.t_end) & np.isfinite(s_l)
        wl = interp_periodic(line.s, w_left, s_l[sel], line.length)
        wr = interp_periodic(line.s, w_right, s_l[sel], line.length)
        tol = TRACK_LIMIT_HALF_CAR_M
        inside += int(np.sum((n_l[sel] <= wl + tol) & (n_l[sel] >= -wr - tol)))
        inside_strict += int(np.sum((n_l[sel] <= wl) & (n_l[sel] >= -wr)))
        total += int(sel.sum())
    valid_frac = float(np.mean(np.isfinite(s_all)))
    # DRS zones are track facts derived after the build, not reconstruction inputs
    params = config.model_dump(mode="json", by_alias=True, exclude={"drs_zones", "drs_source"})
    build_hash = hashlib.sha256(
        json.dumps(
            {
                "asset_version": ASSET_VERSION,
                "apex_zero": __version__,
                "config": params,
                "inputs": sorted(input_hashes),
                "code": code_versions(),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    report: dict[str, JSONScalar] = {
        "length_m": line.length,
        "official_length_m": config.official_length_m,
        "length_error_pct": 100 * (line.length / config.official_length_m - 1),
        "fastest_laps_inside_frac": inside / total if total else float("nan"),
        "fastest_laps_inside_strict_frac": inside_strict / total if total else float("nan"),
        "track_limit_half_car_m": TRACK_LIMIT_HALF_CAR_M,
        "fastest_laps_samples": total,
        "n_laps": len(laps),
        "n_samples": int(len(s_all)),
        "projected_frac": valid_frac,
        "seed_lap": fastest.lap_id,
        "start_offset_spread_m": float(np.std(np.mod(s_start - s0 + line.length / 2, line.length))),
        "max_abs_kappa": float(np.abs(kappa).max()),
        "z_range_m": float(elev.z.max() - elev.z.min()),
        "max_abs_bank_deg": float(np.rad2deg(np.abs(bank).max())),
        "lateral_spread_median_m": spread,
        "width_source": width_source,
        "width_assumed_frac": float(1 - matched.mean()) if base_source == "config_nominal" else 0.0,
        "bank_source": bank_source,
        "reference_line": reference_line,
        **feed_report,
        **edge_report,
        "build_seconds": time.perf_counter() - t0,
    }
    log.info(
        "track_reconstructed",
        name=config.name,
        **{k: v for k, v in report.items() if isinstance(v, float | int)},
    )
    return TrackAsset(
        name=config.name,
        length=line.length,
        s=line.s,
        x=line.xyz[:, 0],
        y=line.xyz[:, 1],
        z=elev.z,
        psi=psi,
        kappa=kappa,
        grade=elev.grade,
        bank=bank,
        w_left=w_left,
        w_right=w_right,
        source_sessions=tuple(source_sessions),
        build_hash=build_hash,
        params=params,
        report=report,
    )


def build_track(
    config: TrackConfig,
    sessions: Sequence[cache.SessionKey] | None = None,
    paths: Paths | None = None,
) -> TrackAsset:
    """Build a track from processed sessions (default: the config's sessions)."""
    paths = resolve_paths() if paths is None else paths
    keys = list(sessions) if sessions is not None else resolve_sessions(paths, config.sessions.all)
    laps, hashes = load_laps(paths, keys)
    external = load_external_edges(config, paths)
    if external is not None:
        hashes = [*hashes, f"edges:{external.sha256}"]
    return reconstruct(config, laps, [str(k) for k in keys], hashes, external)


def load_external_edges(config: TrackConfig, paths: Paths) -> ExternalTrack | None:
    """The config's external edges (downloaded once into ``APEX_CACHE_DIR``), or ``None``."""
    if config.edges is None:
        return None
    from apex_zero.data.tumftm import TUMFTM_ATTRIBUTION, fetch_tumftm_track

    tum = fetch_tumftm_track(config.edges.track, paths.cache_dir)
    return ExternalTrack(
        xy=tum.xy,
        w_left=tum.w_left,
        w_right=tum.w_right,
        source=f"{tum.url} ({TUMFTM_ATTRIBUTION})",
        sha256=tum.sha256,
    )
