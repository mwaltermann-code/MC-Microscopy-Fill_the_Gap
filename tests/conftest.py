"""pytest setup: the tests read the dataset and the benchmark data, so both must exist.

Build them once from the repository root:

    python -m data.download
    python -m scripts.build_benchmark
"""

import pytest

from training import REPO_ROOT

REQUIRED = {
    "dataset/split_manifest.csv": "python -m data.download",
    "downloads/Images": "python -m data.download",
    "benchmark/dataset/phase1_v2": "python -m scripts.build_benchmark",
}


def pytest_sessionstart(session: pytest.Session) -> None:
    """Stop with the commands to run if the dataset or benchmark data are missing."""
    missing = [
        f"{path} ({command})"
        for path, command in REQUIRED.items()
        if not (REPO_ROOT / path).exists()
    ]
    if missing:
        raise pytest.UsageError("test data missing: " + "; ".join(missing))
