"""TUMFTM racetrack-database: measured centerlines and track widths (ADR 0004).

Source: https://github.com/TUMFTM/racetrack-database, pinned to commit
``TUMFTM_COMMIT``. Each ``tracks/<Name>.csv`` has columns ``x_m, y_m, w_tr_right_m,
w_tr_left_m``: a closed, smoothed centerline (local metres, points ~5 m apart, the last point
not repeating the first) and the widths to the right and left of it, in the order of travel.

Provenance and licence (checked 2026-11-28): the repository is LGPL-3.0. Its centerlines were
derived from OpenStreetMap GPS points (OSM data is ODbL: attribution required, share-alike for
derived databases); its widths were extracted from satellite images. The README warns that
quality varies by location. We do not redistribute the files: they are downloaded into
``APEX_CACHE_DIR/tumftm/<commit>/`` and cited in every asset built from them.

Includes (README): Austin, Brands Hatch, Budapest, Catalunya, Hockenheim, IMS, Melbourne,
Mexico City, Montreal, Monza, Moscow Raceway, Norisring, Nuerburgring, Oschersleben, Sakhir,
Sao Paulo, Sepang, Shanghai, Silverstone, Sochi, Spa, Spielberg, Suzuka, Yas Marina, Zandvoort.
File names are the CamelCase names (``Monza``, ``Suzuka`` verified).
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
from numpy.typing import NDArray

from apex_zero.errors import DataUnavailableError
from apex_zero.utils.logging import get_logger

__all__ = [
    "TUMFTM_ATTRIBUTION",
    "TUMFTM_COMMIT",
    "TUMFTM_REPO",
    "TumTrack",
    "fetch_tumftm_track",
    "parse_tumftm_csv",
    "tumftm_url",
]

log = get_logger(__name__)

TUMFTM_REPO: str = "TUMFTM/racetrack-database"
#: Pinned commit (``master`` as of 2026-11-28).
TUMFTM_COMMIT: str = "e59595d1f3573b30d1ded6a08984935b957688e0"
TUMFTM_ATTRIBUTION: str = (
    "Track edges: TUMFTM racetrack-database (LGPL-3.0), centerlines from OpenStreetMap "
    "contributors (ODbL), widths from satellite imagery"
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TumTrack:
    """One TUMFTM track.

    Attributes:
        name: File name without ``.csv`` (e.g. ``"Suzuka"``).
        xy: ``(N, 2)`` centerline in the database's local frame [m], order of travel.
        w_right: ``(N,)`` width to the right of the centerline [m].
        w_left: ``(N,)`` width to the left [m].
        url: Exact (commit-pinned) URL.
        sha256: Hash of the downloaded file.
    """

    name: str
    xy: FloatArray
    w_right: FloatArray
    w_left: FloatArray
    url: str
    sha256: str


def tumftm_url(name: str, commit: str = TUMFTM_COMMIT) -> str:
    """Raw-file URL of ``tracks/<name>.csv`` at ``commit``."""
    return f"https://raw.githubusercontent.com/{TUMFTM_REPO}/{commit}/tracks/{name}.csv"


def parse_tumftm_csv(text: str) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Parse a TUMFTM track CSV into ``(xy (N, 2), w_right (N,), w_left (N,))``.

    Raises:
        DataUnavailableError: Wrong column count, non-finite values, non-positive widths or
            fewer than 50 points.
    """
    try:
        data = np.loadtxt(io.StringIO(text), delimiter=",", comments="#", ndmin=2)
    except ValueError as exc:
        raise DataUnavailableError(f"TUMFTM csv: cannot parse: {exc}") from exc
    if data.shape[1] != 4:
        raise DataUnavailableError(f"TUMFTM csv: expected 4 columns, got {data.shape[1]}")
    if len(data) < 50:
        raise DataUnavailableError(f"TUMFTM csv: only {len(data)} points")
    if not np.isfinite(data).all():
        raise DataUnavailableError("TUMFTM csv: non-finite values")
    if (data[:, 2:] <= 0).any():
        raise DataUnavailableError("TUMFTM csv: non-positive widths")
    return data[:, :2].copy(), data[:, 2].copy(), data[:, 3].copy()


def fetch_tumftm_track(
    name: str,
    cache_dir: Path,
    *,
    commit: str = TUMFTM_COMMIT,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 30.0,
) -> TumTrack:
    """Load ``tracks/<name>.csv`` at ``commit``, from ``cache_dir`` if present.

    Args:
        name: Track file name (``"Suzuka"``).
        cache_dir: ``APEX_CACHE_DIR``; the file lands in ``<cache_dir>/tumftm/<commit>/``.
        commit: Repository commit to read.
        transport: httpx transport (tests).
        timeout_s: Request timeout.

    Raises:
        DataUnavailableError: Unknown track (HTTP 404), network failure or a malformed file.
    """
    path = cache_dir / "tumftm" / commit / f"{name}.csv"
    url = tumftm_url(name, commit)
    if path.is_file():
        text = path.read_text(encoding="utf-8")
    else:
        log.info("tumftm_download", url=url)
        try:
            with httpx.Client(timeout=timeout_s, transport=transport) as client:
                resp = client.get(url)
        except httpx.TransportError as exc:
            raise DataUnavailableError(f"TUMFTM {url}: {exc}") from exc
        if resp.status_code == 404:
            raise DataUnavailableError(f"TUMFTM has no track {name!r} at {commit[:8]}")
        if resp.status_code != 200:
            raise DataUnavailableError(f"TUMFTM {url}: HTTP {resp.status_code}")
        text = resp.text
        parse_tumftm_csv(text)  # validate before caching
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    xy, w_right, w_left = parse_tumftm_csv(text)
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return TumTrack(name=name, xy=xy, w_right=w_right, w_left=w_left, url=url, sha256=sha)
