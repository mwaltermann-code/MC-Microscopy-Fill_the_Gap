"""Row scores and row selection rules for the scan loop (numpy only).

After every frame each row gets a score, an estimate of the error the row would have in the next
frame if it is not scanned:

- a row not scanned in this frame: its line std, ``sqrt(mean_x std^2)`` of the calibrated std;
- a row scanned in this frame, by mode:
  ``decay``: its previous stored score times a fixed factor (0 if there is no previous score,
  i.e. in the first frame); a row scanned in several frames in a row loses that factor per scan
  until a fresh line std of another row is higher;
  ``error``: RMS over the row of ``measured_t - recon_{t-1}`` (observed prediction error of the
  previous reconstruction; no ground truth needed);
  ``age``: the constant ``c`` (pure change of a row over one frame, from the score check);
  ``zero``: 0 (the next frame takes rows from the complement).

The selection rules of the scan loop (``RULES``, implemented by ``rule_scores`` and
``rule_rows``): ``std_grid``, the method, puts a share of the N rows on evenly spaced rows with a
shifting offset and takes the rest as the rows with the highest ``decay`` scores (ties broken by
a seeded random generator); the baselines are random rows and evenly spaced rows with a shifting
offset (``regular``). The first frame is not chosen by a rule: the caller scans N random rows
there. The other score modes are used by the score check (``scanning.score_check``).
"""

from __future__ import annotations

import math

import numpy as np

SCORE_MODES = ("decay", "error", "age", "zero")

RULES = ("std_grid", "random", "regular")
STD_RULES = ("std_grid",)
"""Rules that need the model's std (skipped for a predictor without std)."""


def row_rms(values: np.ndarray) -> np.ndarray:
    """RMS over the last axis (along each row): ``[..., H, W] -> [..., H]``."""
    return np.sqrt(np.mean(np.square(values, dtype=np.float64), axis=-1))


def line_std(std: np.ndarray) -> np.ndarray:
    """Line score of each row: ``sqrt(mean_x std^2)``, ``[..., H, W] -> [..., H]``."""
    return row_rms(std)


def paste_rows(mean: np.ndarray, frame: np.ndarray, scanned: np.ndarray) -> np.ndarray:
    """Reconstruction: measured rows from the frame, the others from the model mean.

    Parameters
    ----------
    mean, frame : np.ndarray
        ``[..., H, W]``.
    scanned : np.ndarray
        ``[..., H]`` bool.
    """
    return np.where(scanned[..., None], frame, mean)


def row_scores(
    scanned: np.ndarray,
    line_scores: np.ndarray,
    mode: str,
    observed_error: np.ndarray | None = None,
    c: float | None = None,
    previous: np.ndarray | None = None,
    decay: float | None = None,
) -> np.ndarray:
    """Scores of all rows after a frame (see the module docstring).

    Parameters
    ----------
    scanned : np.ndarray
        ``[H]`` bool, rows scanned in this frame.
    line_scores : np.ndarray
        ``[H]`` line std of this frame.
    mode : str
        Score of scanned rows: ``decay``, ``error``, ``age`` or ``zero``.
    observed_error : np.ndarray, optional
        ``[H]`` RMS of ``measured_t - recon_{t-1}`` per row; needed in ``error`` mode. In the
        first frame there is no previous reconstruction; the caller passes zeros.
    c : float, optional
        Age constant; needed in ``age`` mode.
    previous : np.ndarray, optional
        ``[H]`` stored scores after the previous frame (``decay`` mode); None in the first
        frame, where scanned rows get 0.
    decay : float, optional
        Factor per scan, in (0, 1]; needed in ``decay`` mode.

    Returns
    -------
    np.ndarray
        ``[H]`` float64 scores.

    Raises
    ------
    ValueError
        If the mode is unknown or its input is missing.
    """
    if mode not in SCORE_MODES:
        raise ValueError(f"unknown score mode {mode!r}, expected one of {SCORE_MODES}")
    if mode == "decay":
        if decay is None or not 0 < decay <= 1:
            raise ValueError(f"decay mode needs a factor in (0, 1], got {decay}")
        if previous is None:
            scanned_score = np.zeros(scanned.shape)
        else:
            scanned_score = float(decay) * np.asarray(previous, dtype=np.float64)
    elif mode == "error":
        if observed_error is None:
            raise ValueError("error mode needs observed_error")
        scanned_score = np.asarray(observed_error, dtype=np.float64)
    elif mode == "age":
        if c is None:
            raise ValueError("age mode needs c")
        scanned_score = np.full(scanned.shape, float(c))
    else:
        scanned_score = np.zeros(scanned.shape)
    return np.where(scanned, scanned_score, np.asarray(line_scores, dtype=np.float64))


def _check_budget(n_rows: int, height: int) -> None:
    """Raise if N is not in 1..H."""
    if not 1 <= n_rows <= height:
        raise ValueError(f"n_rows must be in 1..{height}, got {n_rows}")


def top_rows(scores: np.ndarray, n_rows: int, rng: np.random.Generator) -> np.ndarray:
    """``[H]`` bool: the ``n_rows`` rows with the highest scores, ties in random order."""
    _check_budget(n_rows, scores.shape[0])
    order = np.lexsort((rng.random(scores.shape[0]), -scores))
    chosen = np.zeros(scores.shape[0], dtype=bool)
    chosen[order[:n_rows]] = True
    return chosen


def random_rows(height: int, n_rows: int, rng: np.random.Generator) -> np.ndarray:
    """``[H]`` bool: ``n_rows`` distinct random rows."""
    _check_budget(n_rows, height)
    chosen = np.zeros(height, dtype=bool)
    chosen[rng.choice(height, size=n_rows, replace=False)] = True
    return chosen


def regular_rows(height: int, n_rows: int, step: int) -> np.ndarray:
    """``[H]`` bool: ``n_rows`` evenly spaced rows, offset shifted by one per step.

    Rows ``floor(i * H / N) + o`` for i = 0..N-1, with ``o = step mod ceil(H / N)``.
    """
    _check_budget(n_rows, height)
    offset = step % math.ceil(height / n_rows)
    rows = (np.arange(n_rows) * height) // n_rows + offset
    chosen = np.zeros(height, dtype=bool)
    chosen[rows % height] = True
    if chosen.sum() != n_rows:
        raise RuntimeError("regular rows overlap")
    return chosen


def rule_scores(
    rule: str,
    previous: np.ndarray | None,
    scanned: np.ndarray,
    std: np.ndarray | None,
    decay: float,
) -> np.ndarray | None:
    """Stored scores of a rule after a frame; None for rules without scores.

    Parameters
    ----------
    rule : str
        One of ``RULES``.
    previous : np.ndarray, optional
        ``[H]`` stored scores after the previous frame; None after the first frame.
    scanned : np.ndarray
        ``[H]`` bool, rows scanned in this frame.
    std : np.ndarray, optional
        ``[H, W]`` calibrated std of this frame (None for a model without std).
    decay : float
        Factor per scan of the ``decay`` mode.

    Returns
    -------
    np.ndarray or None
        ``[H]`` float64 scores for ``std_grid`` (line std of unscanned rows, ``decay`` for
        scanned rows); None for ``random`` and ``regular``.

    Raises
    ------
    ValueError
        If the rule is unknown or needs a std that is missing.
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}, expected one of {RULES}")
    if rule in ("random", "regular"):
        return None
    if std is None:
        raise ValueError(f"rule {rule!r} needs a model with a std")
    return row_scores(scanned, line_std(std), "decay", previous=previous, decay=decay)


def rule_rows(
    rule: str,
    step: int,
    n_rows: int,
    scores: np.ndarray | None,
    height: int,
    rng: np.random.Generator,
    grid_share: float | None = None,
) -> np.ndarray:
    """``[H]`` bool: the rows a rule scans in frame ``step`` (>= 1).

    Parameters
    ----------
    rule : str
        One of ``RULES``.
    step : int
        Frame index in the sequence, at least 1 (frame 0 is chosen by the caller).
    n_rows : int
        Budget N.
    scores : np.ndarray, optional
        ``[H]`` stored scores after frame ``step - 1`` (from ``rule_scores``).
    height : int
        Number of rows H.
    rng : np.random.Generator
        Generator of the rule (random rows, ties).
    grid_share : float, optional
        Share of the N rows on the grid (``std_grid``): ``floor(grid_share * N)`` rows.

    Returns
    -------
    np.ndarray
        ``random`` and ``regular`` as their row functions; ``std_grid`` see ``grid_rows``.

    Raises
    ------
    ValueError
        If the rule is unknown, the step is below 1, or ``std_grid`` misses its scores or
        ``grid_share``.
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}, expected one of {RULES}")
    if step < 1:
        raise ValueError("rules choose the rows of frames 1, 2, ...; frame 0 is random")
    if rule == "random":
        return random_rows(height, n_rows, rng)
    if rule == "regular":
        return regular_rows(height, n_rows, step)
    if scores is None or grid_share is None:
        raise ValueError(f"rule {rule!r} needs scores and grid_share")
    return grid_rows(scores, n_rows, step, grid_share, rng)


def grid_rows(
    scores: np.ndarray,
    n_rows: int,
    step: int,
    grid_share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """``[H]`` bool: a shifting grid for a share of N, the rest the top rows by score.

    Parameters
    ----------
    scores : np.ndarray
        ``[H]`` stored scores.
    n_rows : int
        Budget N.
    step : int
        Frame index; shifts the grid (``regular_rows``).
    grid_share : float
        Share of N on the grid, in [0, 1]: ``floor(grid_share * N)`` grid rows.
    rng : np.random.Generator
        Generator of the ties.

    Raises
    ------
    ValueError
        If ``grid_share`` is outside [0, 1].
    """
    height = scores.shape[0]
    _check_budget(n_rows, height)
    if not 0 <= grid_share <= 1:
        raise ValueError(f"grid_share must be in [0, 1], got {grid_share}")
    n_grid = math.floor(grid_share * n_rows)
    chosen = (
        regular_rows(height, n_grid, step) if n_grid else np.zeros(height, dtype=bool)
    )
    n_rest = n_rows - n_grid
    if n_rest == 0:
        return chosen
    free = np.flatnonzero(~chosen)
    chosen[free[np.flatnonzero(top_rows(scores[free], n_rest, rng))]] = True
    return chosen
