"""Scan loop simulation and frame-change check (challenge 1.2, line selection).

A microscope scans a sequence of frames; per frame only N of the 200 rows are measured, a model
fills in the rest and its std says where it is unsure. The package holds the shared parts
(frame sequences, model inference, row scores and selection rules, metrics) and three entry
points: ``frame_change`` (A), ``score_check`` (C) and ``simulate`` (B). Usage and outputs:
``scanning/README.md``.

Importing ``training`` puts the repository's ``src/`` folder on ``sys.path`` (team data pipeline).
"""

import training  # noqa: F401  (side effect: src/ on sys.path)
