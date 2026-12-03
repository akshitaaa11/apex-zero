"""``apex`` command-line interface (Typer).

Phase 0 provides the command tree and ``apex doctor``. Every other command is a placeholder
that says which phase implements it and exits with status 1; nothing is faked.

User-facing output goes through ``rich``; diagnostics go through ``utils.logging``.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import typer
from rich.console import Console
from rich.table import Table

from apex_zero import __version__
from apex_zero.config.paths import resolve_paths

if TYPE_CHECKING:
    from apex_zero.data.cache import SessionKey
    from apex_zero.track.asset import TrackAsset

__all__ = [
    "CheckResult",
    "app",
    "check_cache_dir",
    "check_cuda",
    "check_node",
    "check_python",
    "check_torch",
    "main",
    "run_doctor",
]

REQUIRED_PYTHON: tuple[int, int] = (3, 12)
MIN_NODE_MAJOR: int = 20

console = Console()
err_console = Console(stderr=True)

app = typer.Typer(
    name="apex",
    help="APEX ZERO: rebuild F1 tracks from telemetry, train an RL driver, race real ghosts.",
    no_args_is_help=True,
    add_completion=False,
)


# --------------------------------------------------------------------------------------------
# Command tree. Groups get their sub-commands in the phase named in their help text.
# --------------------------------------------------------------------------------------------

_GROUPS: dict[str, str] = {
    "export": "Export replay bundles for the viewer. [Phase 10]",
}

for _name, _help in _GROUPS.items():
    app.add_typer(typer.Typer(help=_help, no_args_is_help=True), name=_name)

data_app = typer.Typer(
    help="Fetch, cache and list sessions (OpenF1, 2023+) and official results.",
    no_args_is_help=True,
)
app.add_typer(data_app, name="data")


@data_app.command("fetch")
def data_fetch(
    year: int = typer.Option(..., help="Championship year (OpenF1 telemetry: 2023+)."),
    event: str = typer.Option(..., help="Event name, location or country, e.g. Japan."),
    session: str = typer.Option(..., help="Session code or name: FP1-3, SQ, SS, S, Q, R."),
    force: bool = typer.Option(False, help="Re-download and re-export even if cached."),
) -> None:
    """Fetch a session from OpenF1 and write validated Parquet for every driver lap."""
    from apex_zero.data.openf1_loader import fetch_openf1_session
    from apex_zero.errors import DataUnavailableError, SchemaValidationError

    try:
        result = fetch_openf1_session(year, event, session, force=force)
    except (DataUnavailableError, SchemaValidationError, ValueError) as exc:
        err_console.print(f"[red]fetch failed:[/] {exc}")
        raise typer.Exit(code=1) from exc
    m = result.meta
    origin = (
        "processed cache (no network)" if result.from_cache else f"{m.source} {m.source_version}"
    )
    console.print(
        f"{m.year} {m.event_name} {m.session}: {len(m.drivers)} drivers, {m.n_laps} laps, "
        f"{len(m.files)} files from {origin}"
    )
    if result.rejected:
        err_console.print(
            f"[yellow]{len(result.rejected)} lap(s) failed validation and were not written "
            "(see rejected_laps.json)"
        )


@data_app.command("results")
def data_results(
    year: int = typer.Option(..., help="Season (any; no telemetry is fetched)."),
    circuit: str = typer.Option(..., help="Ergast circuit id, e.g. suzuka, monza."),
    session: str = typer.Option("Q", help="Q (best qualifying lap) or R (fastest race lap)."),
) -> None:
    """Show official lap times from the Ergast mirror. Text only: not usable as a ghost."""
    from apex_zero.data.results import ResultsClient
    from apex_zero.errors import DataUnavailableError

    client = ResultsClient(resolve_paths().cache_dir)
    try:
        if session.upper() == "Q":
            rows = client.qualifying(year, circuit)
        elif session.upper() == "R":
            rows = client.race_fastest_laps(year, circuit)
        else:
            err_console.print("[red]--session must be Q or R")
            raise typer.Exit(code=1)
    except DataUnavailableError as exc:
        err_console.print(f"[red]{exc}")
        raise typer.Exit(code=1) from exc
    finally:
        client.close()
    table = Table(title=f"{year} {rows[0].race_name} {session.upper()} (official, text only)")
    for col in ("pos", "driver", "team", "time"):
        table.add_column(col)
    for r in rows:
        t = "-" if r.time_s is None else f"{int(r.time_s // 60)}:{r.time_s % 60:06.3f}"
        table.add_row(str(r.position), r.driver, r.constructor, t)
    console.print(table)


track_app = typer.Typer(help="Build and inspect track assets.", no_args_is_help=True)
app.add_typer(track_app, name="track")

#: Acceptance checks of a real-track build (IMPLEMENTATION.md Phase 2 gate).
LENGTH_TOL_PCT = 0.5
INSIDE_MIN_FRAC = 0.99
#: Feed reference line (asset v1 / ``edges.reference_line: feed``): a shorter path than the
#: measured centerline (racing-line-like, docs/data.md); its length ratio must fall in this band.
EDGES_LENGTH_RATIO = (0.993, 0.997)
#: Edge-midline reference (asset v2): length / TUM centerline length within 1 +- this
#: (AGENTS.md §6.5 length tolerance).
MIDLINE_LENGTH_TOL = 0.002


def _track_config_path(name: str, config: Path | None) -> Path:
    return config if config is not None else Path("configs/tracks") / f"{name}.yaml"


@track_app.command("build")
def track_build(
    name: str = typer.Option(..., help="Track name; config at configs/tracks/<name>.yaml."),
    config: Path | None = typer.Option(None, help="Track config (overrides the default path)."),
    year: int | None = typer.Option(None, help="Override the config's reference session."),
    event: str | None = typer.Option(None, help="Override the config's reference session."),
    session: str | None = typer.Option(None, help="Override the config's reference session."),
    fetch: bool = typer.Option(True, help="Fetch missing sessions (OpenF1) before building."),
    fixture: str | None = typer.Option(
        None, help="Build from a synthetic track instead: synthetic_ellipse, synthetic_figure8."
    ),
    seed: int = typer.Option(0, help="Random seed of the synthetic session (--fixture only)."),
) -> None:
    """Reconstruct a track and write asset.npz, meta.json and track.glb."""
    from apex_zero.config.track import SessionRef
    from apex_zero.errors import DataUnavailableError, TrackReconstructionError
    from apex_zero.track.reconstruct import (
        build_track,
        load_track_config,
        resolve_sessions,
    )

    paths = resolve_paths()
    if fixture is not None:
        asset = _build_fixture(fixture, name, seed)
        _finish_track_build(asset, name)
        return
    cfg = load_track_config(_track_config_path(name, config))
    if cfg.name != name:
        err_console.print(f"[red]config name {cfg.name!r} does not match --name {name!r}")
        raise typer.Exit(code=1)
    if year is not None or event is not None or session is not None:
        ref = cfg.sessions.reference
        new_ref = SessionRef(
            year=year if year is not None else ref.year,
            event=event if event is not None else ref.event,
            session=session if session is not None else ref.session,
            source=ref.source,
        )
        cfg = cfg.model_copy(
            update={"sessions": cfg.sessions.model_copy(update={"reference": new_ref, "extra": []})}
        )
    try:
        if fetch:
            from apex_zero.data.openf1_loader import fetch_openf1_session

            for ref in cfg.sessions.all:
                if ref.source != "openf1":
                    continue  # synthetic sessions are written by their generator
                res = fetch_openf1_session(ref.year, ref.event, ref.session)
                origin = "cache" if res.from_cache else ref.source
                console.print(f"session {res.meta.key} ({origin})")
        asset = build_track(cfg, resolve_sessions(paths, cfg.sessions.all), paths)
    except (DataUnavailableError, TrackReconstructionError) as exc:
        err_console.print(f"[red]track build failed:[/] {exc}")
        raise typer.Exit(code=1) from exc
    _finish_track_build(asset, name)


def _build_fixture(fixture: str, name: str, seed: int) -> TrackAsset:
    """Reconstruct a synthetic track (20 cars x 3 laps) entirely in memory."""
    from apex_zero.errors import TrackReconstructionError
    from apex_zero.track.reconstruct import reconstruct
    from apex_zero.track.synthetic import (
        DEFAULT_DRIVERS,
        FIXTURES,
        lap_points,
        make_session,
        synthetic_config,
    )
    from apex_zero.utils.seeding import make_rng

    if fixture not in FIXTURES:
        err_console.print(f"[red]unknown fixture {fixture!r}; use one of {', '.join(FIXTURES)}")
        raise typer.Exit(code=1)
    track = FIXTURES[fixture]()
    session = make_session(track, make_rng(seed), drivers=DEFAULT_DRIVERS, n_laps=3)
    source = f"synthetic/{fixture}/seed{seed}"
    try:
        return reconstruct(
            synthetic_config(track, name=name), lap_points(session), [source], [source]
        )
    except (TrackReconstructionError, ValueError) as exc:
        err_console.print(f"[red]track build failed:[/] {exc}")
        raise typer.Exit(code=1) from exc


def _finish_track_build(asset: TrackAsset, name: str) -> None:
    """Save asset and glTF, print the acceptance checks, exit 1 if one fails."""
    from apex_zero.track.mesh import export_glb
    from apex_zero.track.reconstruct import track_dir

    out = track_dir(resolve_paths(), name)
    asset.save(out)
    export_glb(asset, out / "track.glb")
    r = asset.report
    ratio = r.get("line_to_edges_centre_length_ratio")
    if ratio is not None and r.get("reference_line") == "edges_midline":
        length_ok = abs(float(r["length_error_pct"] or 0.0)) <= LENGTH_TOL_PCT and (
            abs(float(ratio) - 1.0) <= MIDLINE_LENGTH_TOL
        )
        length_check = (
            "length (geometric centerline)",
            f"{r['length_m']:.1f} m vs official {r['official_length_m']:.0f} m "
            f"({r['length_error_pct']:+.3f} %, tol ±{LENGTH_TOL_PCT} %); vs TUM centerline "
            f"{float(ratio):.4f} (tol ±{MIDLINE_LENGTH_TOL})",
        )
    elif ratio is not None:
        lo, hi = EDGES_LENGTH_RATIO
        length_ok = lo <= float(ratio) <= hi
        length_check = (
            "length vs measured centerline",
            f"ratio {float(ratio):.4f} (expected {lo}-{hi}); "
            f"official {r['official_length_m']:.0f} m, ours {r['length_m']:.1f} m "
            f"({r['length_error_pct']:+.3f} %, info)",
        )
    else:
        length_ok = abs(float(r["length_error_pct"] or 0.0)) <= LENGTH_TOL_PCT
        length_check = (
            "length vs official",
            f"{r['length_m']:.1f} m vs {r['official_length_m']:.0f} m "
            f"({r['length_error_pct']:+.3f} %, tol ±{LENGTH_TOL_PCT} %)",
        )
    inside_ok = float(r["fastest_laps_inside_frac"] or 0.0) >= INSIDE_MIN_FRAC
    table = Table(title=f"track {name} -> {out}")
    table.add_column("check")
    table.add_column("value")
    table.add_column("result")
    table.add_row(*length_check, "[green]pass" if length_ok else "[red]FAIL")
    table.add_row(
        "fastest laps inside the track limit",
        f"{100 * float(r['fastest_laps_inside_frac'] or 0):.2f} % within edge + "
        f"{r.get('track_limit_half_car_m', 0.0)} m (min {100 * INSIDE_MIN_FRAC:.0f} %); "
        f"strict {100 * float(r.get('fastest_laps_inside_strict_frac') or 0):.2f} %",
        "[green]pass" if inside_ok else "[red]FAIL",
    )
    table.add_row(
        "width source",
        str(r["width_source"]),
        f"[yellow]{100 * float(r.get('width_assumed_frac') or 0.0):.1f} % assumed"
        if "config_nominal" in str(r["width_source"])
        else "measured",
    )
    if r.get("registration_scale") is not None:
        table.add_row(
            "edges registration",
            f"scale {float(r['registration_scale'] or 0):.5f}, "
            f"RMS {float(r['registration_rms_m'] or 0):.2f} m, "
            f"{100 * float(r['edges_matched_frac'] or 0):.1f} % matched",
            "",
        )
    table.add_row("bank source", str(r["bank_source"]), "")
    table.add_row("build time", f"{r['build_seconds']:.1f} s", "")
    console.print(table)
    if not (length_ok and inside_ok):
        err_console.print("[red]acceptance checks failed[/] (asset written; see docs/data.md)")
        raise typer.Exit(code=1)


@track_app.command("drs-zones")
def track_drs_zones(
    name: str = typer.Argument(
        ..., help="Track name (built asset and configs/tracks/<name>.yaml)."
    ),
    config: Path | None = typer.Option(None, help="Track config (overrides the default path)."),
    min_frac: float = typer.Option(0.5, help="Open fraction that marks a 10 m bin as DRS."),
) -> None:
    """Derive DRS zones from the reference session's DRS channel; prints YAML for the config."""
    from apex_zero.errors import DataUnavailableError, TrackReconstructionError
    from apex_zero.ghosts.drs import session_drs_samples
    from apex_zero.track.asset import TrackAsset
    from apex_zero.track.drs import zones_from_samples
    from apex_zero.track.reconstruct import load_track_config, resolve_sessions, track_dir

    paths = resolve_paths()
    cfg = load_track_config(_track_config_path(name, config))
    try:
        asset = TrackAsset.load(track_dir(paths, name))
        (key,) = resolve_sessions(paths, [cfg.sessions.reference])
    except (TrackReconstructionError, DataUnavailableError) as exc:
        err_console.print(f"[red]{exc}")
        raise typer.Exit(code=1) from exc
    s, is_open, n_laps = session_drs_samples(paths, key, asset, cfg.window_m)
    zones = zones_from_samples(s, is_open, asset.length, min_frac=min_frac)
    if not zones:
        err_console.print(f"[red]no DRS use found in {key} ({n_laps} laps)")
        raise typer.Exit(code=1)
    console.print(
        f"# derived {date.today().isoformat()} from {key}: {n_laps} accurate laps, "
        f"{len(s)} car samples, open codes 10/12/14, bins >= {min_frac:.0%} open"
    )
    console.print(
        f'drs_source: "{key}, {n_laps} accurate laps, open >= {min_frac:.0%} '
        f'(apex track drs-zones, {date.today().isoformat()})"'
    )
    console.print("drs_zones:")
    for a, b in zones:
        console.print(f"  - {{start_m: {a:.0f}, end_m: {b:.0f}}}")


@track_app.command("inspect")
def track_inspect(
    name: str = typer.Argument(..., help="Track name."),
    out: Path = typer.Option(Path("docs/media/tracks"), help="Directory for the plots."),
    debug: bool = typer.Option(False, help="Also plot raw samples and the lateral spread."),
) -> None:
    """Summarise a built track and save inspection plots."""
    import numpy as np

    from apex_zero.errors import TrackReconstructionError
    from apex_zero.track.asset import TrackAsset
    from apex_zero.track.plots import plot_debug, plot_track
    from apex_zero.track.reconstruct import track_dir

    paths = resolve_paths()
    try:
        asset = TrackAsset.load(track_dir(paths, name))
    except TrackReconstructionError as exc:
        err_console.print(f"[red]{exc}")
        raise typer.Exit(code=1) from exc
    table = Table(title=f"track {name} (build {asset.build_hash[:12]})")
    table.add_column("item")
    table.add_column("value")
    table.add_row("length", f"{asset.length:.1f} m ({len(asset.s)} points)")
    table.add_row("sessions", ", ".join(asset.source_sessions))
    table.add_row("min radius", f"{1 / np.abs(asset.kappa).max():.1f} m")
    table.add_row("elevation range", f"{asset.z.max() - asset.z.min():.1f} m")
    table.add_row("max |grade|", f"{100 * np.abs(asset.grade).max():.1f} %")
    for key in (
        "length_error_pct",
        "fastest_laps_inside_frac",
        "width_source",
        "bank_source",
        "lateral_spread_median_m",
    ):
        table.add_row(key, str(asset.report.get(key)))
    console.print(table)
    written = plot_track(asset, out)
    if debug:
        from apex_zero.track.centerline import project_laps
        from apex_zero.track.reconstruct import load_laps

        keys = [cache_key(s) for s in asset.source_sessions]
        laps, _ = load_laps(paths, keys)
        proj = project_laps(asset.line, laps, None, float(asset.params.get("window_m", 50.0)))  # type: ignore[arg-type]
        pts = np.vstack([lap.xyz for lap in laps])
        n = np.concatenate([p[1] for p in proj])
        written += plot_debug(asset, pts, n, out)
    for p in written:
        console.print(f"wrote {p}")


def cache_key(relpath: str) -> SessionKey:
    """Session key from a ``<year>/<event_slug>/<session>`` string."""
    from apex_zero.data.cache import SessionKey

    return SessionKey.from_relpath(relpath)


ghost_app = typer.Typer(help="Extract, list and plot driver ghosts (2023+).", no_args_is_help=True)
app.add_typer(ghost_app, name="ghost")


def _driver_teams(year: int, event: str, session: str) -> dict[str, str]:
    """Driver code -> team name from OpenF1 (cached); empty if unavailable."""
    from apex_zero.data.cache import openf1_cache_dir
    from apex_zero.data.openf1_client import OpenF1Client
    from apex_zero.errors import DataUnavailableError

    try:
        with OpenF1Client(openf1_cache_dir(resolve_paths())) as client:
            sess = client.find_session(year, event, session)
            return {
                str(d["name_acronym"]): str(d.get("team_name") or "")
                for d in client.drivers(sess.session_key)
                if d.get("name_acronym")
            }
    except DataUnavailableError:
        return {}


@ghost_app.command("extract")
def ghost_extract(
    year: int = typer.Option(..., help="Season (2023+)."),
    event: str = typer.Option(..., help="Event name, location or country, e.g. Japan."),
    session: str = typer.Option(..., help="Session code or name, e.g. Q."),
    track: str = typer.Option(..., help="Built track name, e.g. suzuka."),
    driver: str | None = typer.Option(None, help="Driver code(s), comma-separated."),
    top: int | None = typer.Option(None, help="Instead: the N fastest drivers."),
    lap: str = typer.Option("fastest", help="'fastest' or a lap number."),
    lap_time: str | None = typer.Option(None, help="Pick the lap nearest this time (m:ss.sss)."),
) -> None:
    """Align laps to a track, validate them and save the ghosts (refused ones are not saved)."""
    import pandas as pd

    from apex_zero.data import cache
    from apex_zero.data.openf1_loader import fetch_openf1_session
    from apex_zero.data.results import parse_lap_time
    from apex_zero.errors import DataUnavailableError, GhostAlignmentError, TrackReconstructionError
    from apex_zero.ghosts.extract import extract_ghost, top_drivers
    from apex_zero.ghosts.ghost import ghost_dir
    from apex_zero.track.asset import TrackAsset
    from apex_zero.track.reconstruct import track_dir

    if (driver is None) == (top is None):
        err_console.print("[red]give exactly one of --driver or --top")
        raise typer.Exit(code=1)
    paths = resolve_paths()
    try:
        meta = fetch_openf1_session(year, event, session).meta
        asset = TrackAsset.load(track_dir(paths, track))
    except (DataUnavailableError, TrackReconstructionError) as exc:
        err_console.print(f"[red]{exc}")
        raise typer.Exit(code=1) from exc
    laps = pd.read_parquet(cache.laps_path(paths, meta.key))
    drivers = (
        top_drivers(laps, top) if top is not None else [d.strip() for d in str(driver).split(",")]
    )
    teams = _driver_teams(year, event, session)
    lap_choice: int | str = int(lap) if lap.isdigit() else lap
    if lap_choice != "fastest" and not isinstance(lap_choice, int):
        err_console.print("[red]--lap must be 'fastest' or a lap number")
        raise typer.Exit(code=1)
    target = parse_lap_time(lap_time) if lap_time else None
    table = Table(title=f"ghosts {meta.year} {meta.event_name} {meta.session} on {track}")
    for col in ("ghost", "official", "ghost lap", "error", "inside", "vs positions", "result"):
        table.add_column(col)
    failed = 0
    for d in drivers:
        try:
            g = extract_ghost(paths, meta.key, asset, d, lap_choice, target, teams.get(d))  # type: ignore[arg-type]
        except GhostAlignmentError as exc:
            failed += 1
            table.add_row(d, "", "", "", "", "", f"[red]refused: {exc}")
            continue
        g.save(ghost_dir(paths.processed_dir, track))
        m = g.meta
        table.add_row(
            m.id,
            f"{m.official_lap_time_s:.3f}",
            f"{m.lap_time_s:.3f}",
            f"{m.lap_time_error_s:+.3f} s",
            f"{100 * m.inside_frac:.1f} %",
            f"{m.position_rms_m:.2f} m",
            "[green]saved",
        )
    console.print(table)
    if failed:
        err_console.print(f"[red]{failed} ghost(s) failed validation and were not saved")
        raise typer.Exit(code=1)


@ghost_app.command("ls")
def ghost_ls(track: str | None = typer.Option(None, help="Only this track.")) -> None:
    """List saved ghosts (offline)."""
    from apex_zero.ghosts.ghost import list_ghosts

    metas = list_ghosts(resolve_paths().processed_dir, track)
    if not metas:
        console.print("no ghosts")
        return
    table = Table(title="ghosts")
    for col in ("track", "ghost", "team", "lap time", "official", "error", "source"):
        table.add_column(col)
    for m in metas:
        table.add_row(
            m.track,
            m.id,
            m.team or "-",
            f"{m.lap_time_s:.3f}",
            f"{m.official_lap_time_s:.3f}",
            f"{m.lap_time_error_s:+.3f}",
            f"{m.source} {m.source_version}",
        )
    console.print(table)


@ghost_app.command("plot")
def ghost_plot(
    ghost: str = typer.Argument(..., help="Ghost id, e.g. 2024_Q_VER_11."),
    track: str = typer.Option(..., help="Track name."),
    out: Path = typer.Option(Path("docs/media/ghosts"), help="Directory for the plot."),
) -> None:
    """Plot speed, throttle and brake against distance."""
    from apex_zero.errors import GhostAlignmentError
    from apex_zero.ghosts.ghost import Ghost, ghost_dir
    from apex_zero.ghosts.plots import plot_ghost

    try:
        g = Ghost.load(ghost_dir(resolve_paths().processed_dir, track), ghost)
    except GhostAlignmentError as exc:
        err_console.print(f"[red]{exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"wrote {plot_ghost(g, out)}")


@data_app.command("ls")
def data_ls(
    year: int | None = typer.Option(None, help="Only this year."),
) -> None:
    """List sessions in the processed cache (offline)."""
    from apex_zero.data.cache import list_sessions

    metas = list_sessions(resolve_paths(), year)
    if not metas:
        console.print("no processed sessions")
        return
    table = Table(title="processed sessions")
    for col in ("year", "event", "session", "source", "drivers", "laps", "fetched (UTC)"):
        table.add_column(col)
    for m in metas:
        table.add_row(
            str(m.year),
            m.event_name,
            m.session,
            f"{m.source} {m.source_version}",
            str(len(m.drivers)),
            str(m.n_laps),
            m.fetched_at_utc,
        )
    console.print(table)


@data_app.command("info")
def data_info(
    year: int = typer.Argument(..., help="Championship year."),
    event: str = typer.Argument(..., help="Event query used for fetch, or the event name."),
    session: str = typer.Argument(..., help="Session code or name."),
) -> None:
    """Show metadata of a processed session (offline)."""
    from apex_zero.data import cache

    paths = resolve_paths()
    try:
        code = cache.normalize_session(session)
    except ValueError as exc:
        err_console.print(f"[red]{exc}")
        raise typer.Exit(code=1) from exc
    key = cache.alias_lookup(paths, "openf1", year, event, code) or cache.SessionKey(
        year, cache.slugify(event), code
    )
    meta = cache.read_meta(paths, key)
    if meta is None:
        err_console.print(
            f"[red]{year} {event} {code} is not in the processed cache; run `apex data fetch`."
        )
        raise typer.Exit(code=1)
    intact = cache.is_complete(paths, key)
    console.print(f"[bold]{meta.year} {meta.event_name} - {meta.session_name}[/] ({key.relpath})")
    console.print(
        f"round {meta.round_number or '?'}, {meta.location}, {meta.country}; source {meta.source} "
        f"{meta.source_version}; fetched {meta.fetched_at_utc}; "
        f"{'intact' if intact else '[red]INCOMPLETE OR MODIFIED[/]'}"
    )
    table = Table(title=f"{len(meta.drivers)} drivers, {meta.n_laps} laps")
    table.add_column("driver")
    table.add_column("fastest lap [s]", justify="right")
    for drv in sorted(meta.drivers, key=lambda d: meta.fastest_lap_s.get(d, float("inf"))):
        t = meta.fastest_lap_s.get(drv)
        table.add_row(drv, "-" if t is None else f"{t:.3f}")
    console.print(table)


def _not_implemented(command: str, phase: int) -> Callable[[], None]:
    def _cmd() -> None:
        err_console.print(
            f"[yellow]apex {command}[/] is not implemented yet (planned for Phase {phase}, "
            "see IMPLEMENTATION.md)."
        )
        raise typer.Exit(code=1)

    _cmd.__doc__ = f"[Phase {phase}] Not implemented yet."
    return _cmd


for _cmd_name, _phase in {"train": 8, "eval": 9, "compare": 9, "clip": 12}.items():
    app.command(name=_cmd_name)(_not_implemented(_cmd_name, _phase))


def _print_version(value: bool) -> None:
    if value:
        console.print(__version__)
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        False,
        "--version",
        help="Print the version and exit.",
        is_eager=True,
        callback=_print_version,
    ),
) -> None:
    """APEX ZERO command-line interface."""


# --------------------------------------------------------------------------------------------
# apex qss / apex car (Phase 5)
# --------------------------------------------------------------------------------------------

qss_app = typer.Typer(help="Quasi-steady-state lap-time solver.", no_args_is_help=True)
app.add_typer(qss_app, name="qss")
car_app = typer.Typer(help="Car parameters and calibration.", no_args_is_help=True)
app.add_typer(car_app, name="car")


def _qss_setup(
    track: str, era: int, car_config: Path | None, line_kind: str
) -> tuple[Any, Any, Any, Any, Path]:
    """Asset, track config, line, DRS flags and the car config path for ``track`` / ``era``."""
    from apex_zero.errors import TrackReconstructionError
    from apex_zero.qss.line_opt import QssLine, min_curvature_line
    from apex_zero.qss.solver import drs_on_line
    from apex_zero.track.asset import TrackAsset
    from apex_zero.track.reconstruct import load_track_config, track_dir

    paths = resolve_paths()
    try:
        asset = TrackAsset.load(track_dir(paths, track))
    except TrackReconstructionError as exc:
        err_console.print(f"[red]{exc}")
        raise typer.Exit(code=1) from exc
    cfg_path = _track_config_path(track, None)
    cfg = load_track_config(cfg_path) if cfg_path.is_file() else None
    car_path = car_config or Path("configs/cars") / f"f1_{era}.yaml"
    if not car_path.is_file():
        err_console.print(f"[red]no car config {car_path}")
        raise typer.Exit(code=1)
    if line_kind == "mincurv":
        line = min_curvature_line(asset)
    elif line_kind == "centre":
        line = QssLine.centerline(asset)
    else:
        err_console.print("[red]--line must be 'mincurv' or 'centre'")
        raise typer.Exit(code=1)
    zones = [(z.start_m, z.end_m) for z in cfg.drs_zones] if cfg is not None else []
    drs = drs_on_line(line, zones, asset.length)
    return asset, cfg, line, drs, car_path


@qss_app.command("solve")
def qss_solve(
    track: str = typer.Option(..., help="Track name (built asset)."),
    era: int = typer.Option(2024, help="Car era: configs/cars/f1_<era>.yaml."),
    car_config: Path | None = typer.Option(None, help="Car config (e.g. a calibrated one)."),
    line: str = typer.Option("mincurv", help="'mincurv' (P5.2 line) or 'centre'."),
    plot: Path | None = typer.Option(None, help="Write a speed-vs-s plot here."),
) -> None:
    """QSS lap time and speed profile of a car on a track."""
    from apex_zero.qss.solver import solve_qss
    from apex_zero.sim.params import load_car_params

    asset, _, qline, drs, car_path = _qss_setup(track, era, car_config, line)
    p = load_car_params(car_path)
    res = solve_qss(qline, p, drs)
    m, s = divmod(res.lap_time_s, 60)
    console.print(
        f"{track} {car_path}: QSS lap {int(m)}:{s:06.3f} ({res.lap_time_s:.3f} s) on the {line} "
        f"line ({qline.length:.1f} m); v {res.v.min() * 3.6:.0f}-{res.v.max() * 3.6:.0f} km/h"
    )
    if plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(qline.s_ref, 3.6 * res.v_lat, lw=0.6, color="0.7", label="lateral limit")
        ax.plot(qline.s_ref, 3.6 * res.v, lw=1.2, label=f"QSS ({res.lap_time_s:.3f} s)")
        ax.set(
            xlabel="s (reference line) [m]",
            ylabel="speed [km/h]",
            ylim=(0, 400),
            title=f"{track}, {car_path.name}: QSS on the {line} line",
        )
        ax.legend(loc="lower right", fontsize=8)
        plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot, dpi=150, bbox_inches="tight")
        console.print(f"plot: {plot}")


@car_app.command("calibrate")
def car_calibrate(
    track: str = typer.Option(..., help="Track name (built asset)."),
    era: int = typer.Option(2024, help="Car era: configs/cars/f1_<era>.yaml."),
    target_ghost: str = typer.Option(
        ..., help="Ghost id (e.g. 2024_Q_VER_11) or a driver code (fastest ghost of --year)."
    ),
    year: int | None = typer.Option(None, help="Season of the target (default: --era)."),
    out_dir: Path = typer.Option(Path("configs/cars/calibrated"), help="Output directory."),
    plot: Path | None = typer.Option(None, help="Write a speed-trace comparison plot here."),
) -> None:
    """Fit mu/aero/power scales so the QSS matches a real lap's time and speed trace (P5.3)."""
    import numpy as np

    from apex_zero.errors import GhostAlignmentError
    from apex_zero.ghosts.ghost import Ghost, ghost_dir, list_ghosts
    from apex_zero.qss.calibrate import SPEED_STEP_M, SpeedTrace, calibrate, write_calibrated_config
    from apex_zero.sim.params import load_car_params

    asset, _, qline, drs, car_path = _qss_setup(track, era, None, "mincurv")
    paths = resolve_paths()
    gid = target_ghost
    if "_" not in gid:  # a driver code: their fastest stored ghost of the season
        season = year or era
        mine = [
            m
            for m in list_ghosts(paths.processed_dir, track)
            if m.driver == gid.upper() and m.year == season
        ]
        if not mine:
            err_console.print(f"[red]no {season} ghost of {gid} on {track} (apex ghost extract)")
            raise typer.Exit(code=1)
        gid = min(mine, key=lambda m: m.official_lap_time_s).id
    try:
        ghost = Ghost.load(ghost_dir(paths.processed_dir, track), gid)
    except GhostAlignmentError as exc:
        err_console.print(f"[red]{exc}")
        raise typer.Exit(code=1) from exc
    if ghost.meta.track_build_hash != asset.build_hash:
        err_console.print(f"[red]{gid} was extracted on another build of {track}; re-extract it")
        raise typer.Exit(code=1)
    s = np.arange(0.0, asset.length, SPEED_STEP_M)
    target = SpeedTrace(
        s_ref=s,
        speed=np.interp(s, ghost.s, ghost.speed),
        lap_time_s=ghost.meta.official_lap_time_s,
        ref_length=asset.length,
        label=gid,
        sha256=ghost.meta.npz_sha256,
    )
    car = load_car_params(car_path)
    cal = calibrate(qline, car, target, drs)
    cal.report["track"] = {"name": track, "build_hash": asset.build_hash}
    from apex_zero.qss.calibrate import segment_breakdown

    segments = segment_breakdown(
        s, target.speed, cal.qss.speed_at_ref(s, asset.length), asset.at("kappa", s)
    )
    cal.report["segments"] = segments
    stem = f"{track}_{era}"
    report_path = out_dir / f"{stem}.calibration_report.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = Table(title=f"calibrate {car_path.name} on {track} against {gid}")
    table.add_column("quantity")
    table.add_column("value")
    table.add_row("target lap", f"{target.lap_time_s:.3f} s")
    table.add_row("QSS lap (uncalibrated)", f"{cal.report['uncalibrated_lap_time_s']:.3f} s")
    table.add_row(
        "QSS lap (fitted)", f"{cal.qss.lap_time_s:.3f} s ({cal.lap_time_error_pct:+.3f} %)"
    )
    table.add_row("speed RMS", f"{cal.speed_rms_kph:.2f} km/h")
    for k, v in cal.scales.items():
        flag = " (at bound)" if k in cal.report["scales_at_bound"] else ""  # type: ignore[operator]
        table.add_row(k, f"{v:.4f}{flag}")
    console.print(table)
    seg_table = Table(title="where the speed-trace error is (largest shares first)")
    for col in ("segment", "s [m]", "v_min ghost/QSS [km/h]", "mean err", "RMS", "share", "dt [s]"):
        seg_table.add_column(col)
    for d in sorted(segments, key=lambda d: -float(d["share"]))[:10]:
        seg_table.add_row(
            str(d["kind"]),
            f"{d['s0']:.0f}-{d['s1']:.0f}",
            f"{d['v_min_ghost_kph']:.0f} / {d['v_min_qss_kph']:.0f}",
            f"{d['mean_err_kph']:+.1f}",
            f"{d['rms_err_kph']:.1f}",
            f"{100 * float(d['share']):.1f} %",
            f"{d['dt_s']:+.3f}",
        )
    console.print(seg_table)
    if plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(s, 3.6 * target.speed, lw=1.0, color="0.3", label=f"{gid} (telemetry)")
        ax.plot(
            s,
            3.6 * cal.qss.speed_at_ref(s, asset.length),
            lw=1.0,
            label=f"QSS fitted ({cal.qss.lap_time_s:.3f} s, RMS {cal.speed_rms_kph:.1f} km/h)",
        )
        ax.set(
            xlabel="s (reference line) [m]",
            ylabel="speed [km/h]",
            title=f"{track} {era}: calibration ({'accepted' if cal.accepted else 'NOT accepted'})",
        )
        ax.legend(loc="lower right", fontsize=8)
        plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot, dpi=150, bbox_inches="tight")
    if cal.accepted:
        write_calibrated_config(cal, car_path, out_dir / f"{stem}.yaml", report_path)
        console.print(f"[green]accepted[/]: {out_dir / f'{stem}.yaml'}, {report_path}")
        return
    report = dict(cal.report)
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    err_console.print(
        "[red]NOT accepted: " + "; ".join(cal.failures) + f" (report: {report_path};"
        " no calibrated config written)"
    )
    raise typer.Exit(code=1)


# --------------------------------------------------------------------------------------------
# apex doctor
# --------------------------------------------------------------------------------------------

Status = Literal["ok", "warn", "fail"]


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of one ``apex doctor`` check.

    Attributes:
        name: Short check name.
        status: ``"ok"``, ``"warn"`` (optional component missing) or ``"fail"`` (required).
        detail: Human-readable explanation.
    """

    name: str
    status: Status
    detail: str


def check_python(version: Sequence[int] | None = None) -> CheckResult:
    """Check that the interpreter is Python 3.12.

    Args:
        version: ``(major, minor, ...)``; defaults to ``sys.version_info``.
    """
    v = tuple(sys.version_info[:3] if version is None else version)
    text = ".".join(str(p) for p in v)
    if v[:2] == REQUIRED_PYTHON:
        return CheckResult("python", "ok", text)
    want = ".".join(str(p) for p in REQUIRED_PYTHON)
    return CheckResult("python", "fail", f"{text} (need {want}.x)")


def check_torch(import_module: Callable[[str], object] = importlib.import_module) -> CheckResult:
    """Check that PyTorch imports.

    Args:
        import_module: Module importer (injectable for tests).
    """
    try:
        torch = import_module("torch")
    except ImportError as exc:
        return CheckResult("torch", "fail", f"not importable: {exc}")
    return CheckResult("torch", "ok", str(getattr(torch, "__version__", "unknown version")))


def check_cuda(import_module: Callable[[str], object] = importlib.import_module) -> CheckResult:
    """Report CUDA availability. CUDA is optional: absence is a warning, never a failure.

    Args:
        import_module: Module importer (injectable for tests).
    """
    try:
        torch = import_module("torch")
    except ImportError:
        return CheckResult("cuda", "warn", "skipped: torch not importable (optional)")
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and bool(cuda.is_available()):
        name = str(cuda.get_device_name(0))
        return CheckResult("cuda", "ok", f"{int(cuda.device_count())} device(s); {name}")
    return CheckResult("cuda", "warn", "not available (optional; GPU training and parity off)")


def check_cache_dir(path: Path) -> CheckResult:
    """Check that the cache directory is (or can be created) readable and writable.

    Does not create the directory. If it exists, a temporary file is written and removed.

    Args:
        path: Cache directory (``APEX_CACHE_DIR``).
    """
    if path.exists():
        if not path.is_dir():
            return CheckResult("cache dir", "fail", f"{path} exists but is not a directory")
        try:
            with tempfile.NamedTemporaryFile(dir=path, prefix=".apex-doctor-"):
                pass
        except OSError as exc:
            return CheckResult("cache dir", "fail", f"{path} is not writable: {exc}")
        return CheckResult("cache dir", "ok", f"{path} (writable)")

    parent = path.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if parent.is_dir() and os.access(parent, os.W_OK | os.X_OK):
        return CheckResult("cache dir", "ok", f"{path} (does not exist yet; creatable)")
    return CheckResult("cache dir", "fail", f"{path} cannot be created: {parent} not writable")


def check_node(
    which: Callable[[str], str | None] = shutil.which,
    run: Callable[[list[str]], str] | None = None,
) -> CheckResult:
    """Check the Node.js version used by the viewer (>= 20). Missing Node is a warning.

    Args:
        which: Executable lookup (injectable for tests).
        run: Runs a command and returns its stdout (injectable for tests).
    """
    exe = which("node")
    if exe is None:
        return CheckResult(
            "node", "warn", f"not found (needed only for the viewer; >= {MIN_NODE_MAJOR})"
        )
    runner = run if run is not None else _run_stdout
    try:
        out = runner([exe, "--version"]).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return CheckResult("node", "warn", f"{exe} --version failed: {exc}")
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", out)
    if match is None:
        return CheckResult("node", "warn", f"unrecognised version string {out!r}")
    if int(match.group(1)) < MIN_NODE_MAJOR:
        return CheckResult("node", "warn", f"{out} (viewer needs >= {MIN_NODE_MAJOR})")
    return CheckResult("node", "ok", out)


def _run_stdout(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10).stdout


def run_doctor(cache_dir: Path | None = None) -> list[CheckResult]:
    """Run every environment check.

    Args:
        cache_dir: Cache directory to check; defaults to the resolved ``APEX_CACHE_DIR``.

    Returns:
        One result per check, in display order.
    """
    cache = resolve_paths().cache_dir if cache_dir is None else cache_dir
    return [check_python(), check_torch(), check_cuda(), check_cache_dir(cache), check_node()]


_STYLE: dict[Status, str] = {
    "ok": "[green]ok[/]",
    "warn": "[yellow]warn[/]",
    "fail": "[red]FAIL[/]",
}


@app.command()
def doctor() -> None:
    """Check the environment: Python, torch, CUDA (optional), cache dir, Node."""
    results = run_doctor()
    table = Table(title=f"apex doctor (apex-zero {__version__})")
    table.add_column("check")
    table.add_column("status")
    table.add_column("detail")
    for r in results:
        table.add_row(r.name, _STYLE[r.status], r.detail)
    console.print(table)
    failed = [r.name for r in results if r.status == "fail"]
    if failed:
        err_console.print(
            f"[red]doctor: {len(failed)} required check(s) failed: {', '.join(failed)}"
        )
        raise typer.Exit(code=1)


def main() -> None:
    """Console-script entry point (``apex``)."""
    app()
