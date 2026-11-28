"""Shared pytest configuration.

Unit tests must not touch the network (AGENTS.md §6.7): every test not marked ``network`` runs
with socket connections disabled, so an accidental live call fails loudly instead of passing.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import pytest


class NetworkAccessError(RuntimeError):
    """Raised when a non-network test opens a connection."""


@pytest.fixture(autouse=True)
def _block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("network") is not None:
        return

    def guard(*args: object, **kwargs: object) -> None:
        raise NetworkAccessError(f"network access in a non-network test: {args!r}")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket.socket, "connect_ex", guard)
    monkeypatch.setattr(socket, "create_connection", guard)


REAL_LAP = Path(__file__).resolve().parent / "fixtures" / "openf1_suzuka_2024_q_ver_fastest.json"


@pytest.fixture(scope="session")
def real_lap() -> dict[str, Any]:
    """The committed real lap (OpenF1, VER 2024 Suzuka Q pole; tests/fixtures/README.md)."""
    data: dict[str, Any] = json.loads(REAL_LAP.read_text(encoding="utf-8"))
    return data
