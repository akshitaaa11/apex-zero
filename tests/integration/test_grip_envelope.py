"""P5.5 (revised 2026-12-03): the reference sim sustains the grip the QSS assumes (slow).

Criteria (set before the run):
1. cornering limit: sim/QSS speed ratio within 1 +- 0.02 on every radius, both cars;
2. hold: where the QSS speed is within the sim's limit, the sim holds it for 15 s and sustains
   the QSS's lateral acceleration within 1 %;
3. trail braking (quasi-steady): the QSS is never more than 10 % optimistic (sim/QSS >= 0.90).
The time-domain turn-in along the QSS profile is printed as an indicator only.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from apex_zero.qss import envelope as env
from apex_zero.qss.solver import lateral_limit
from apex_zero.sim.params import load_car_params

pytestmark = pytest.mark.slow
REPO = Path(__file__).resolve().parents[2]
RADII = (20.0, 35.0, 50.0, 75.0, 100.0, 130.0)


@pytest.mark.parametrize("era", [2024, 2026])
def test_cornering_limit_and_hold(era: int) -> None:
    p = load_car_params(REPO / "configs" / "cars" / f"f1_{era}.yaml")
    bad = []
    for r in RADII:
        v_q = lateral_limit(p, 1 / r)
        v_s, _ = env.sim_corner_limit(p, r)
        h = env.hold_on_circle(p, r, v_q, seconds=15.0)
        ratio_ay = h.ay_mean / h.ay_qss if h.held else math.nan
        print(
            f"f1_{era} R {r:5.0f} m: QSS {v_q * 3.6:6.1f} km/h, sim limit {v_s * 3.6:6.1f} km/h, "
            f"ratio {v_s / v_q:.4f}; hold at QSS speed: {h.held}, ay sim/QSS {ratio_ay:.4f}"
        )
        if abs(v_s / v_q - 1) > 0.02:
            bad.append(f"R {r}: limit ratio {v_s / v_q:.4f}")
        if v_q <= v_s and not (h.held and abs(ratio_ay - 1) <= 0.01):
            bad.append(f"R {r}: not held at the QSS speed")
    assert bad == []


@pytest.mark.parametrize("era", [2024, 2026])
def test_trail_braking(era: int) -> None:
    p = load_car_params(REPO / "configs" / "cars" / f"f1_{era}.yaml")
    worst = math.inf
    for r in (40.0, 80.0, 150.0):
        v_lat = lateral_limit(p, 1 / r)
        for f in (0.6, 0.8, 0.9):
            d_s, d_q = env.trail_brake_decel(p, r, f * v_lat)
            print(
                f"f1_{era} R {r:4.0f} m, {f * v_lat * 3.6:5.1f} km/h ({f:.0%} of the lateral "
                f"limit): decel sim {d_s:.2f} QSS {d_q:.2f} m/s^2, ratio {d_s / d_q:.4f}"
            )
            worst = min(worst, d_s / d_q)
    for r in (30.0, 80.0, 150.0):
        for f in (0.9, 1.0):
            t = env.turn_in(p, r, fraction=f)
            print(
                f"f1_{era} turn-in R {r:.0f} m at {f:.0%} of the QSS profile: time sim/QSS "
                f"{t.t_sim / t.t_qss:.4f}, spun {t.spun}, max |n| {t.max_n:.2f} m (indicator)"
            )
    assert worst >= 0.90
