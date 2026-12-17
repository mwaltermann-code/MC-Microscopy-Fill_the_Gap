"""pytest setup for the benchmark bundle: its tests use paths relative to the bundle root."""

from pathlib import Path

import pytest

BUNDLE = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def _bundle_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run each bundle test with the bundle root as the working directory."""
    monkeypatch.chdir(BUNDLE)
