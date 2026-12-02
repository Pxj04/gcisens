"""Weight extraction: global (regression-based) and local (range-sweep).

Global weights follow the regression approach of Sałabun et al. (ISD 2025),
eqs. (1)-(2): fit a linear model to preference values over the criteria space
and normalise the absolute coefficients. Local weights follow the range-sweep
algorithm of Więckowski et al. (2023), the same one implemented in
``pymcdm.methods.comet_tools.get_local_weights``.
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass
from numbers import Real

import numpy as np
from sklearn.linear_model import LinearRegression

from .adapters import validate_bounds


@dataclass
class RegressionWeights:
    """Result of a linear-regression weight fit."""

    weights: np.ndarray
    coefficients: np.ndarray
    intercept: float
    r2: float


def normalize_to_bounds(X: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Min-max normalise columns of ``X`` to [0, 1] using ``bounds``."""
    X = np.asarray(X, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    rng = hi - lo
    rng = np.where(rng > 0, rng, 1.0)
    return (X - lo) / rng


def _linear_fit(X: np.ndarray, y: np.ndarray, bounds: np.ndarray):
    """Fit ``y ~ X`` on bounds-normalised inputs; return the model and its R^2."""
    Xn = normalize_to_bounds(X, bounds)
    reg = LinearRegression()
    reg.fit(Xn, y)
    return reg, float(reg.score(Xn, y))


def linear_fit_r2(X: np.ndarray, y: np.ndarray, bounds: np.ndarray) -> float:
    """R^2 of a linear fit of ``y`` on bounds-normalised ``X`` (no weights)."""
    return _linear_fit(X, y, bounds)[1]


#: Relative tolerance below which all regression coefficients or local-sweep
#: ranges count as zero (float64 rounding noise); see :func:`regression_weights`
#: and :func:`sweep_local_weights`.
ZERO_COEF_RTOL = 1e-12


class UndefinedWeightsError(ValueError):
    """Raised when criterion weights cannot be derived from a model."""


def regression_weights(X: np.ndarray, y: np.ndarray, bounds: np.ndarray) -> RegressionWeights:
    """Fit ``y ~ X`` (bounds-normalised) and return normalised |coef| weights.

    The weights are ``|a_i| / sum_j |a_j|`` (Sałabun et al., ISD 2025, eq. (2)).
    They are undefined when every coefficient is zero; this raises
    ``ValueError`` instead of inventing equal weights.

    Numerical safeguard (not part of the source articles): a symmetric model
    can return coefficients that are zero only up to float64 rounding (about
    ``1e-16`` of the score standard deviation), and their ratios would be
    noise. All coefficients are therefore treated as zero when
    ``sum |a_j| <= ZERO_COEF_RTOL * std(y)``. This implementation tolerance
    sits about four orders of magnitude above float64 rounding noise and well
    below typical non-zero coefficients. It never zeroes a single coefficient
    that stands next to non-zero ones.
    """
    reg, r2 = _linear_fit(X, y, bounds)
    abs_coefs = np.abs(reg.coef_)
    total = abs_coefs.sum()
    scale = float(np.std(y))
    if not total > ZERO_COEF_RTOL * max(scale, np.finfo(float).tiny):
        raise UndefinedWeightsError(
            "Regression weights are undefined: every linear coefficient is zero, "
            "so the linear fit assigns no importance to any criterion "
            "(use gcisens.sobol_analysis(...) if you only need Sobol' indices)"
        )
    return RegressionWeights(
        weights=abs_coefs / total,
        coefficients=reg.coef_.copy(),
        intercept=float(reg.intercept_),
        r2=r2,
    )


def characteristic_objects_grid(cvalues) -> np.ndarray:
    """Cartesian product of characteristic values: the CO grid of a COMET model."""
    return np.array(list(itertools.product(*cvalues)), dtype=float)


#: Characteristic-object count above which :func:`warn_large_grid` warns.
LARGE_GRID_OBJECTS = 20_000


def characteristic_objects_count(grid_lines) -> int:
    """Number of characteristic objects: the product of the grid sizes."""
    return math.prod(len(values) for values in grid_lines)


def warn_large_grid(grid_lines, limit: int | None = None) -> int:
    """Warn when a COMET grid is large; returns the characteristic-object count.

    pymcdm stores a float16 judgment matrix with ``count**2`` entries, so its
    memory grows with the square of the count. Call this *before* the COMET
    model is built, as :func:`gcisens.esp_comet` does, because pymcdm
    allocates the matrix in the constructor.
    """
    limit = LARGE_GRID_OBJECTS if limit is None else limit
    count = characteristic_objects_count(grid_lines)
    if count > limit:
        mej_mib = count**2 * np.dtype(np.float16).itemsize / 1024**2
        warnings.warn(
            f"COMET has {count:,} characteristic objects; pymcdm's float16 "
            f"judgment matrix needs about {mej_mib:,.1f} MiB because its size grows with "
            "the square of the grid size",
            UserWarning,
            stacklevel=3,
        )
    return count


def grid_regression_weights(
    score_fn, grid_lines, bounds: np.ndarray | None = None
) -> RegressionWeights:
    """Global weights by regression on the Cartesian grid of ``grid_lines``.

    For a COMET model the grid is its characteristic objects and ``score_fn``
    its preference function (Sałabun et al., ISD 2025, eqs. (1)-(2)).

    The criteria are normalised by the range of the grid itself (first and
    last value of each grid line), so the weights depend only on the model.
    ``bounds`` overrides that range; pass it only when it equals the grid
    range, otherwise the same model would report different weights.
    """
    grid = characteristic_objects_grid(grid_lines)
    if bounds is None:
        bounds = np.array([[np.min(line), np.max(line)] for line in grid_lines], dtype=float)
    return regression_weights(grid, np.asarray(score_fn(grid)).ravel(), bounds)


def validate_percent_step(percent_step) -> float:
    """Require a finite fraction that samples at least two points per criterion."""
    if (
        isinstance(percent_step, (bool, np.bool_))
        or not isinstance(percent_step, Real)
        or not np.isfinite(percent_step)
        or not 0 < percent_step < 1
    ):
        raise ValueError("local_percent_step must be a finite number in (0, 1)")
    return float(percent_step)


def sweep_local_weights(
    score_fn,
    point,
    bounds,
    percent_step: float = 0.01,
    include_upper: bool = False,
) -> np.ndarray:
    """Local weights at ``point``: preference range under a one-criterion sweep.

    For each criterion the point is swept over the criterion's full domain
    (holding the others fixed) and the range (max - min) of the model score is
    recorded; ranges are normalised to sum to 1. By default, the sweep excludes
    the upper bound, matching ``pymcdm.methods.comet_tools.get_local_weights``.
    Set ``include_upper=True`` to evaluate both bounds. This implementation
    works for any scoring function, not only COMET.
    """
    bounds = validate_bounds(bounds)
    percent_step = validate_percent_step(percent_step)
    point = np.asarray(point, dtype=float)
    m = bounds.shape[0]
    if point.shape != (m,):
        raise ValueError(f"reference point must have {m} values, got {point.shape}")
    if not np.isfinite(point).all():
        raise ValueError("reference point must contain only finite values")
    if np.any((point < bounds[:, 0]) | (point > bounds[:, 1])):
        raise ValueError("reference point must be within the criteria bounds")
    ranges = np.zeros(m)
    scale = 0.0
    for i in range(m):
        lo, hi = bounds[i]
        if include_upper:
            swept = np.linspace(lo, hi, round(1 / percent_step) + 1)
        else:
            step = (hi - lo) * percent_step
            swept = np.arange(lo, hi, step)
        candidates = np.tile(point, (len(swept), 1))
        candidates[:, i] = swept
        scores = np.asarray(score_fn(candidates), dtype=float).ravel()
        if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
            raise ValueError("score_fn must return one finite score per candidate")
        scale = max(scale, float(np.max(np.abs(scores))))
        ranges[i] = np.max(scores) - np.min(scores)
    total = ranges.sum()
    if not total > ZERO_COEF_RTOL * max(scale, np.finfo(float).tiny):
        raise UndefinedWeightsError(
            "Local weights are undefined at this reference point: the score does not "
            "change when any single criterion is swept over its bounds"
        )
    return ranges / total
