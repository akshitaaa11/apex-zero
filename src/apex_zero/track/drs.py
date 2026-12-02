"""DRS zones from observed DRS use (2023-2025 rules; 2026 has active aero instead).

A zone is a stretch of ``s`` where cars in the reference session had DRS open. In qualifying
DRS may be used in every zone on every lap, so the observed use marks the zones directly. The
zones are derived once (``apex track drs-zones <track>``) and stored in the track config.
``s`` is along the asset's reference line (the edge midline, asset v2): re-derive the zones
if the reference line changes.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["drs_mask", "zones_from_samples"]

FloatArray = NDArray[np.float64]


def zones_from_samples(
    s: FloatArray,
    is_open: NDArray[np.bool_],
    length: float,
    bin_m: float = 10.0,
    min_frac: float = 0.5,
    min_len_m: float = 100.0,
) -> list[tuple[float, float]]:
    """Zones where DRS is open in at least ``min_frac`` of the samples.

    Args:
        s: ``(K,)`` sample positions [m] (wrapped into ``[0, length)``).
        is_open: ``(K,)`` DRS open at the sample.
        length: Lap length [m].
        bin_m: Bin size [m].
        min_frac: Open fraction that marks a bin as part of a zone.
        min_len_m: Shorter runs are dropped (stray samples near a zone edge).

    Returns:
        ``[(start_m, end_m), ...]`` in order of ``start``; ``start > end`` means the zone
        crosses ``s = 0``.
    """
    n_bins = max(int(round(length / bin_m)), 1)
    width = length / n_bins
    idx = np.minimum((np.mod(s, length) / width).astype(int), n_bins - 1)
    tot = np.bincount(idx, minlength=n_bins)
    opn = np.bincount(idx, weights=is_open.astype(float), minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        on = np.where(tot > 0, opn / np.maximum(tot, 1), 0.0) >= min_frac
    if on.all():
        return [(0.0, length)]
    if not on.any():
        return []
    start = int(np.argmin(on))  # a closed bin: walk the ring from there
    zones = []
    k = 0
    while k < n_bins:
        i = (start + k) % n_bins
        if on[i]:
            j = k
            while j < n_bins and on[(start + j) % n_bins]:
                j += 1
            a = ((start + k) % n_bins) * width
            b = ((start + j) % n_bins) * width
            if (j - k) * width >= min_len_m:
                zones.append((a, b if b > 0 or j - k == n_bins else length))
            k = j
        else:
            k += 1
    return sorted(zones)


def drs_mask(s: FloatArray, zones: list[tuple[float, float]], length: float) -> NDArray[np.bool_]:
    """Whether each ``s`` lies inside a zone (``start > end``: crosses ``s = 0``)."""
    s = np.mod(np.asarray(s, dtype=np.float64), length)
    out = np.zeros(s.shape, dtype=bool)
    for a, b in zones:
        out |= (s >= a) & (s < b) if a <= b else (s >= a) | (s < b)
    return out
