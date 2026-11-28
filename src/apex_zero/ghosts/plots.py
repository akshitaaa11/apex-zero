"""Ghost plot (P3.5): speed, throttle and brake against distance (``apex ghost plot``)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from apex_zero.ghosts.ghost import Ghost  # noqa: E402

__all__ = ["plot_ghost"]


def plot_ghost(ghost: Ghost, out_dir: Path) -> Path:
    """Write ``<out_dir>/<id>.png`` (speed in km/h, throttle %, brake on/off vs s)."""
    m = ghost.meta
    fig, (a1, a2, a3) = plt.subplots(
        3, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.2, 0.8]}
    )
    a1.plot(ghost.s, ghost.speed * 3.6, lw=0.9)
    a1.set_ylabel("speed [km/h]")
    a1.set_title(
        f"{m.driver} {m.year} {m.event_name} {m.session} lap {m.lap_number}: "
        f"{m.lap_time_s:.3f} s (official {m.official_lap_time_s:.3f} s), track {m.track} "
        f"build {m.track_build_hash[:8]}"
    )
    a2.plot(ghost.s, ghost.throttle * 100, color="tab:green", lw=0.9)
    a2.set_ylabel("throttle [%]")
    a3.fill_between(ghost.s, 0, ghost.brake.astype(float), color="tab:red", step="mid")
    a3.set_ylabel("brake")
    a3.set_yticks([0, 1], ["off", "on"])
    a3.set_xlabel("s [m] (distance along the track; a ghost has no lateral line)")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{m.id}.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path
