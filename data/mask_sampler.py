"""Masks with a target share of missing pixels, built from scar.py's mask methods.

scar.py's random settings (``SAMPLERS``) rarely remove more than about half of an image, so
filtering their masks by coverage cannot give an even spread up to high missing fractions.
``TargetCoverageSampler`` instead draws a target fraction first and then draws masks until one
lies close enough to it:

1. draw the target ``t`` uniformly in ``target`` (e.g. [0.2, 0.8]);
2. draw 1-3 different methods from ``pool``, with probabilities proportional to ``weights``;
   for ``t >= area_from`` the pool also holds ``area_pool`` (e.g. blobs and lakes);
3. draw each method's settings from the ranges in ``settings`` (a table of ranges; scar.py's
   ``SAMPLERS`` are not used);
4. build the mask with ``scar.make_mask``; accept it if ``|coverage - t| <= tolerance`` and the
   coverage lies inside ``target``, otherwise go back to step 2.

All randomness comes from one seed per mask, so a mask is reproducible from its seed. The
settings table maps a method to its keyword arguments; each value is one of

- ``{"uniform": [low, high]}``: float, uniform in [low, high];
- ``{"integers": [low, high]}``: int, uniform in [low, high] (both included);
- ``{"choice": [a, b, ...]}``: one of the listed values;
- a list of such specs: a tuple with one drawn value per entry (e.g. ``length_range``);
- any other value: used as it is.

Used by ``data_pipeline.DynamicInpaintingDataset`` (option ``mask_sampler``) and by the
training package's mask check and fixed-set writer.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from data.scar import METHODS, make_mask

RANDOM_KINDS = ("uniform", "integers", "choice")
CONFIG_KEYS = (
    "target",
    "tolerance",
    "methods_per_mask",
    "pool",
    "area_pool",
    "area_from",
    "max_tries",
    "weights",
    "settings",
)


@dataclass(frozen=True)
class MaskDraw:
    """One accepted mask and how it was drawn.

    Attributes
    ----------
    mask : np.ndarray
        Boolean ``(H, W)``, True = missing.
    specs : list of (str, dict)
        Methods and settings passed to ``scar.make_mask``.
    target : float
        Target missing fraction of this draw.
    coverage : float
        Actual missing fraction.
    tries : int
        Number of masks built until this one was accepted (1 = first).
    """

    mask: np.ndarray
    specs: list[tuple[str, dict[str, Any]]]
    target: float
    coverage: float
    tries: int


def _is_random_spec(value: Any) -> bool:
    """Return True if ``value`` is a one-key mapping naming a random kind."""
    return (
        isinstance(value, Mapping)
        and len(value) == 1
        and next(iter(value)) in RANDOM_KINDS
    )


def _check_value_spec(name: str, value: Any) -> None:
    """Validate one entry of the settings table.

    Raises
    ------
    ValueError
        If a random spec has malformed bounds or an empty choice, or a tuple spec has
        overlapping ranges (a later element could be drawn below an earlier one).
    """
    if _is_random_spec(value):
        kind, arg = next(iter(value.items()))
        if kind == "choice":
            if not isinstance(arg, Sequence) or isinstance(arg, str) or not arg:
                raise ValueError(f"{name}: choice needs a non-empty list, got {arg!r}")
            return
        if not (isinstance(arg, Sequence) and len(arg) == 2 and arg[0] <= arg[1]):
            raise ValueError(
                f"{name}: {kind} needs [low, high] with low <= high, got {arg!r}"
            )
        if kind == "integers" and not all(isinstance(v, int) for v in arg):
            raise ValueError(f"{name}: integers needs integer bounds, got {arg!r}")
        return
    if isinstance(value, Mapping):
        # A mapping with an unknown kind is a malformed spec, not a wrong type.
        raise ValueError(  # noqa: TRY004
            f"{name}: a random spec must be one of {RANDOM_KINDS}, got {dict(value)!r}"
        )
    if isinstance(value, list):
        for i, item in enumerate(value):
            _check_value_spec(f"{name}[{i}]", item)
        bounds = [_numeric_bounds(item) for item in value]
        for i in range(len(bounds) - 1):
            if (
                bounds[i] is not None
                and bounds[i + 1] is not None
                and bounds[i][1] > bounds[i + 1][0]
            ):
                raise ValueError(
                    f"{name}: element {i} can exceed element {i + 1} ({bounds[i]} vs {bounds[i + 1]})"
                )


def _numeric_bounds(value: Any) -> tuple[float, float] | None:
    """Smallest and largest value a spec can produce, or None if not numeric."""
    if _is_random_spec(value):
        kind, arg = next(iter(value.items()))
        if kind == "choice":
            return None
        return float(arg[0]), float(arg[1])
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value), float(value)
    return None


def draw_value(spec: Any, rng: np.random.Generator) -> Any:
    """Draw one setting value from its spec.

    Parameters
    ----------
    spec : Any
        Random spec, list of specs (drawn as a tuple) or constant (see module docstring).
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    Any
        Plain Python value (float, int, bool, str or tuple of these).
    """
    if _is_random_spec(spec):
        kind, arg = next(iter(spec.items()))
        if kind == "uniform":
            return float(rng.uniform(arg[0], arg[1]))
        if kind == "integers":
            return int(rng.integers(arg[0], arg[1] + 1))
        picked = arg[int(rng.integers(len(arg)))]
        return picked.item() if isinstance(picked, np.generic) else picked
    if isinstance(spec, list):
        return tuple(draw_value(item, rng) for item in spec)
    return spec


class TargetCoverageSampler:
    """Draw masks whose missing fraction is close to a uniformly drawn target.

    Parameters
    ----------
    target : (float, float)
        Range of the target fraction; accepted masks also lie inside it.
    tolerance : float
        Largest accepted ``|coverage - target|``.
    methods_per_mask : (int, int)
        Smallest and largest number of methods combined in one mask.
    pool : sequence of str
        scar.py methods available for every target.
    area_pool : sequence of str
        Extra methods available when the target is at least ``area_from``.
    area_from : float
        Target fraction from which ``area_pool`` is added.
    max_tries : int
        Masks built per draw before giving up.
    weights : mapping
        Method name -> relative weight (> 0) when drawing methods; needs an entry for every
        method in ``pool`` and ``area_pool``.
    settings : mapping
        Method name -> keyword name -> value spec (see module docstring). Needs an entry for
        every method in ``pool`` and ``area_pool``.

    Raises
    ------
    ValueError
        If a range, pool, method name, keyword or value spec is invalid.
    """

    def __init__(
        self,
        target: Sequence[float],
        tolerance: float,
        methods_per_mask: Sequence[int],
        pool: Sequence[str],
        area_pool: Sequence[str],
        area_from: float,
        max_tries: int,
        weights: Mapping[str, float],
        settings: Mapping[str, Mapping[str, Any]],
    ) -> None:
        low, high = (float(v) for v in target)
        if not 0.0 <= low <= high <= 1.0:
            raise ValueError(
                f"target must satisfy 0 <= low <= high <= 1, got {target!r}"
            )
        if not 0.0 < float(tolerance) < 1.0:
            raise ValueError(f"tolerance must be in (0, 1), got {tolerance!r}")
        k_low, k_high = (int(v) for v in methods_per_mask)
        if not 1 <= k_low <= k_high:
            raise ValueError(
                f"methods_per_mask must satisfy 1 <= min <= max, got {methods_per_mask!r}"
            )
        if not pool:
            raise ValueError("pool must not be empty")
        overlap = sorted(set(pool) & set(area_pool))
        if overlap:
            raise ValueError(
                f"pool and area_pool must not share methods, both have {overlap}"
            )
        if int(max_tries) < 1:
            raise ValueError(f"max_tries must be >= 1, got {max_tries!r}")
        for name in [*pool, *area_pool]:
            if name not in METHODS:
                raise ValueError(
                    f"unknown scar method {name!r}; choose from {sorted(METHODS)}"
                )
            if not float(weights.get(name, 0.0)) > 0.0:
                raise ValueError(f"weights needs a positive entry for method {name!r}")
            if name not in settings:
                raise ValueError(f"settings has no entry for method {name!r}")
            accepted = set(inspect.signature(METHODS[name]).parameters) - {
                "shape",
                "rng",
            }
            unknown = sorted(set(settings[name]) - accepted)
            if unknown:
                raise ValueError(
                    f"settings.{name}: unknown keywords {unknown}; allowed {sorted(accepted)}"
                )
            for key, value in settings[name].items():
                _check_value_spec(f"settings.{name}.{key}", value)
        self.target = (low, high)
        self.tolerance = float(tolerance)
        self.methods_per_mask = (k_low, k_high)
        self.pool = tuple(pool)
        self.area_pool = tuple(area_pool)
        self.area_from = float(area_from)
        self.max_tries = int(max_tries)
        self.weights = {name: float(weights[name]) for name in [*pool, *area_pool]}
        self.settings = {name: dict(settings[name]) for name in [*pool, *area_pool]}

    @classmethod
    def from_config(cls, section: Mapping[str, Any]) -> TargetCoverageSampler:
        """Build the sampler from a config section with exactly the constructor's keys.

        Parameters
        ----------
        section : mapping
            Keys ``CONFIG_KEYS``.

        Returns
        -------
        TargetCoverageSampler

        Raises
        ------
        ValueError
            If keys are missing or unknown, or a value is invalid.
        """
        missing = [key for key in CONFIG_KEYS if key not in section]
        unknown = sorted(set(section) - set(CONFIG_KEYS))
        if missing or unknown:
            raise ValueError(
                f"target mask settings: missing keys {missing}, unknown keys {unknown}"
            )
        return cls(**{key: section[key] for key in CONFIG_KEYS})

    def pool_for(self, target: float) -> tuple[str, ...]:
        """Methods available for a given target fraction.

        Parameters
        ----------
        target : float
            Target missing fraction.

        Returns
        -------
        tuple of str
        """
        return self.pool + self.area_pool if target >= self.area_from else self.pool

    def draw_specs(
        self, target: float, rng: np.random.Generator
    ) -> list[tuple[str, dict[str, Any]]]:
        """Draw the methods and their settings for one mask attempt.

        Parameters
        ----------
        target : float
            Target missing fraction (selects the pool).
        rng : np.random.Generator
            Source of randomness.

        Returns
        -------
        list of (str, dict)
            Specs for ``scar.make_mask``.
        """
        pool = self.pool_for(target)
        n = int(rng.integers(self.methods_per_mask[0], self.methods_per_mask[1] + 1))
        weights = np.array([self.weights[name] for name in pool])
        names = rng.choice(
            len(pool), size=min(n, len(pool)), replace=False, p=weights / weights.sum()
        )
        return [
            (
                pool[int(i)],
                {
                    key: draw_value(spec, rng)
                    for key, spec in self.settings[pool[int(i)]].items()
                },
            )
            for i in names
        ]

    def accepts(self, coverage: float, target: float) -> bool:
        """Return True if a mask with ``coverage`` is accepted for ``target``."""
        low, high = self.target
        return abs(coverage - target) <= self.tolerance and low <= coverage <= high

    def sample(self, shape: tuple[int, int], seed: int) -> MaskDraw:
        """Draw one mask.

        Parameters
        ----------
        shape : (int, int)
            Image height and width.
        seed : int
            Seed; the same seed gives the same mask.

        Returns
        -------
        MaskDraw

        Raises
        ------
        RuntimeError
            If no mask is accepted within ``max_tries`` attempts.
        """
        rng = np.random.default_rng(int(seed))
        target = float(rng.uniform(*self.target))
        for attempt in range(1, self.max_tries + 1):
            specs = self.draw_specs(target, rng)
            mask = make_mask(shape, specs, seed=int(rng.integers(2**32)))
            coverage = float(mask.mean())
            if self.accepts(coverage, target):
                return MaskDraw(mask, specs, target, coverage, attempt)
        raise RuntimeError(
            f"no mask within {self.tolerance} of target {target:.3f} after {self.max_tries} tries (seed {seed})"
        )
