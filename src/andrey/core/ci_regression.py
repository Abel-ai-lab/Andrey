"""Regression-based conditional-independence tests: GCM, weighted GCM, and PCM.

Selected through ``indep_test="gcm"``, ``"wgcm"``, and ``"pcm"``, each test regresses one or both
variables on the conditioning set and tests the residual covariance. Tests follow
:class:`~andrey.core.ci.CITest`: built once over the data and called as
``test(x, y, condition_set)``, returning a p-value where larger means more independent.

The three share a data layout and regression layer. Each column is standardized, rounded to 9
decimal places, and signed by its sorted values, making fit inputs independent of column units and
sign. A target computed from other fits is rounded alike before boosted trees are fit to it. Each
fit reads only its own columns, ordered by :func:`~andrey.core.ties.tie_ranks` within the block,
with rows in lexicographic order of the block's values. Sample splits, cross-validation folds, and
multipliers use ``seed`` over that row order, so a query's p-value depends only on its columns'
values, regardless of row, column, or argument order, other columns, or previous queries.
"""

from __future__ import annotations

import functools
import importlib
import math
from collections.abc import Callable, Iterable
from typing import NamedTuple

import numpy as np
import sklearn
from scipy.optimize import brentq
from scipy.special import ndtr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from andrey.core.ties import tie_ranks
from andrey.fcm import cpcm
from andrey.fcm.gam import MAX_KNOTS, SmoothBasis, fit_additive, tp_basis

from . import stats
from .ci import _canonical, per_query
from .seeding import resolve_seed

__all__ = ["GCM", "PCM", "WGCM"]

#: The regressions the tests offer: boosted regression trees with a cross-validated depth and
#: number of rounds, a random forest, and ordinary least squares.
REGRESSIONS: tuple[str, ...] = ("boosting", "forest", "linear")

# Boosted trees as the GCM authors' default: learning rate 0.3, 10-fold cross-validation over the
# tree depths 1, 3, 4, 5, 6 and up to 50 rounds, a fold's rounds cut 10 rounds after its best.
_BOOST_RATE = 0.3
_BOOST_DEPTHS = (1, 3, 4, 5, 6)
_BOOST_ROUNDS = 50
_BOOST_FOLDS = 10
_BOOST_PATIENCE = 10
# Boosted trees follow the wGCM authors' current code: 10-fold cross-validation over learning rates
# 0.1, 0.2, 0.3, 0.5 and depths 1 to 7, up to 500 rounds, stopping 10 rounds after the best mean
# error. Three differences: unpenalized leaf values instead of shrinkage, identical folds at every
# grid point instead of new random folds, and exact split searches instead of feature histogram
# bins.
_MEAN_CV_RATES = (0.1, 0.2, 0.3, 0.5)
_MEAN_CV_DEPTHS = (1, 2, 3, 4, 5, 6, 7)
_MEAN_CV_ROUNDS = 500
# The folds' models grow this many rounds between the refits that resume them.
_WARM_START_ROUNDS = _BOOST_PATIENCE
# A random forest as in the PCM authors' code: 500 trees, every predictor tried at each split, and
# nodes of 5 rows or fewer unsplit. Node size counts distinct rows; the authors' forest counts a row
# sampled twice as two.
_FOREST_TREES = 500
_FOREST_MIN_SPLIT = 6
# Decimal places retained after standardization so copies in other units give identical fits despite
# differences in their last standardized bits.
_DECIMALS = 9

Predictor = Callable[[np.ndarray], np.ndarray]


def _constant(value: float) -> Predictor:
    """A predictor that returns ``value`` for every row."""
    return lambda features: np.full(features.shape[0], value)


def _boosting(
    depth: int, rounds: int, rate: float = _BOOST_RATE, *, warm_start: bool = False
) -> GradientBoostingRegressor:
    """Boosted regression trees of ``depth`` over ``rounds`` rounds at learning rate ``rate``."""
    return GradientBoostingRegressor(
        learning_rate=rate,
        n_estimators=rounds,
        max_depth=depth,
        min_samples_leaf=1,
        random_state=0,  # orders the candidate features at each split; the columns are canonical
        warm_start=warm_start,
    )


class _Kernels(NamedTuple):
    """scikit-learn's compiled staged prediction of boosted trees.

    ``predict_stage(trees, stage, features, scale, out)`` adds ``scale`` times the leaf values of
    one round's trees to the rows of ``out``, and ``predict_stages(trees, features, scale, out)``
    does so for every round of ``trees`` in turn. It is the arithmetic of the finished model's
    ``predict`` and ``staged_predict``, which a platform may compile as a fused multiply-add.
    """

    predict_stage: Callable[..., None]
    predict_stages: Callable[..., None]


class _Boosted:
    """Boosted regression trees of ``depth`` under squared error, grown one round at a time.

    A round fits a tree to the negative gradient of the training rows and adds ``rate`` times the
    tree's prediction to their predictions, from the mean of ``target``. These are the steps of a
    :class:`~sklearn.ensemble.GradientBoostingRegressor` fit without its loss, weights, and checks
    at each round: the trees take random numbers from one ``RandomState(0)`` in turn, read float32
    features, and the predictions add in NumPy, so the trees equal those of a fit with the same
    ``depth`` and ``rate``.
    """

    def __init__(
        self, features: np.ndarray, target: np.ndarray, depth: int, rate: float, rounds: int
    ) -> None:
        self.features = np.ascontiguousarray(features, dtype=np.float32)
        self.target = target
        self.depth = depth
        self.rate = rate
        # The mean as the fit's starting model takes it, over a column.
        self.init = float(target.reshape(-1, 1).mean(axis=0)[0])
        self.raw = np.full((target.size, 1), self.init)
        self.trees = np.empty((rounds, 1), dtype=object)
        self.grown = 0
        self._random_state = np.random.RandomState(0)

    def grow(self) -> DecisionTreeRegressor:
        """Fit the next round's tree, add its prediction, and return it."""
        tree = DecisionTreeRegressor(
            criterion="squared_error", max_depth=self.depth, random_state=self._random_state
        )
        tree.fit(self.features, -(self.raw[:, 0] - self.target), check_input=False)
        self.raw[:, 0] += self.rate * tree.predict(self.features, check_input=False)
        self.trees[self.grown, 0] = tree
        self.grown += 1
        return tree

    def resume(self, kernels: _Kernels) -> None:
        """Replace the predictions with the sum of the grown rounds, from the compiled kernel.

        A warm-start refit of scikit-learn's model resumes from this sum, not from the NumPy sum
        that the rounds before it added.
        """
        self.raw = np.full((self.target.size, 1), self.init)
        kernels.predict_stages(self.trees[: self.grown], self.features, self.rate, self.raw)


def _lean_fold_curve(
    features: np.ndarray, target: np.ndarray, held: np.ndarray, depth: int, kernels: _Kernels
) -> np.ndarray:
    """The curve of :func:`_gbr_fold_curve` from :class:`_Boosted` trees, with each round's
    held-out prediction added by the compiled kernel, as ``staged_predict`` adds it."""
    model = _Boosted(features[~held], target[~held], depth, _BOOST_RATE, _BOOST_ROUNDS)
    held_features = np.ascontiguousarray(features[held], dtype=np.float32)
    held_target = target[held]
    prediction = np.full((held_target.size, 1), model.init)
    curve = np.full(_BOOST_ROUNDS, np.inf)
    best = 0
    for i in range(_BOOST_ROUNDS):
        model.grow()
        kernels.predict_stage(model.trees, i, held_features, model.rate, prediction)
        curve[i] = np.sqrt(np.mean((held_target - prediction[:, 0]) ** 2))
        if curve[i] < curve[best]:
            best = i
        if i - best >= _BOOST_PATIENCE:
            break
    return curve


def _gbr_fold_curve(
    features: np.ndarray, target: np.ndarray, held: np.ndarray, depth: int
) -> np.ndarray:
    """The held-out error after each round of boosted trees of ``depth`` fit on the other rows,
    with every round after the stop set to infinity. The rounds stop once ``_BOOST_PATIENCE``
    rounds in a row have not lowered the best error.

    The model is scikit-learn's, grown only through the stop round: a callback reads each new
    round's prediction of the held-out rows from the model's own ``staged_predict``, so the curve
    is the one the finished model gives on any platform, records the error, and stops the fit.
    """
    held_features = features[held]
    held_target = target[held]
    curve = np.full(_BOOST_ROUNDS, np.inf)
    staged = None
    best = 0

    def stop_at_patience(i: int, model: GradientBoostingRegressor, _: dict) -> bool:
        nonlocal staged, best
        if staged is None:
            staged = model.staged_predict(held_features)
        # The generator's next round is round i, the one just grown.
        curve[i] = np.sqrt(np.mean((held_target - next(staged)) ** 2))
        if curve[i] < curve[best]:
            best = i
        return i - best >= _BOOST_PATIENCE

    _boosting(depth, _BOOST_ROUNDS).fit(features[~held], target[~held], monitor=stop_at_patience)
    return curve


def _fold_curve(
    features: np.ndarray, target: np.ndarray, held: np.ndarray, depth: int
) -> np.ndarray:
    """The held-out error after each round of boosted trees of ``depth`` fit on the other rows,
    with every round after the stop set to infinity.

    The curve is the one :func:`_gbr_fold_curve` returns, bit for bit: a lean loop grows the trees
    where :func:`_lean_kernels` finds scikit-learn's compiled prediction, and scikit-learn's own
    fit grows them elsewhere.
    """
    kernels = _lean_kernels()
    if kernels is None:
        return _gbr_fold_curve(features, target, held, depth)
    return _lean_fold_curve(features, target, held, depth, kernels)


def _fit_boosting(features: np.ndarray, target: np.ndarray, folds: np.ndarray) -> Predictor:
    """Boosted trees whose depth and number of rounds minimize the cross-validated error."""
    if not (np.isfinite(features).all() and np.isfinite(target).all()):
        raise ValueError("boosting needs finite features and a finite target")
    n_folds = int(folds.max()) + 1
    error = np.zeros((_BOOST_ROUNDS, len(_BOOST_DEPTHS)))
    # The inputs are checked once above, not at each of the many small fits.
    with sklearn.config_context(assume_finite=True, skip_parameter_validation=True):
        for j, depth in enumerate(_BOOST_DEPTHS):
            for fold in range(n_folds):
                error[:, j] += _fold_curve(features, target, folds == fold, depth)
        # The first minimum over the depths in turn, each over its rounds.
        j, rounds = divmod(int(np.argmin(error.T)), _BOOST_ROUNDS)
        return _boosting(_BOOST_DEPTHS[j], rounds + 1).fit(features, target).predict


def _lean_mean_cv_error(
    features: np.ndarray,
    target: np.ndarray,
    folds: np.ndarray,
    rate: float,
    depth: int,
    kernels: _Kernels,
) -> tuple[float, int]:
    """The result of :func:`_gbr_mean_cv_error` from :class:`_Boosted` trees.

    The folds grow in step, one round at a time, and the fold errors of a round add in fold order,
    as the mean over the rows of an error array adds them. Every ``_WARM_START_ROUNDS`` rounds each
    fold's training predictions are summed again by the compiled kernel, as the warm-start refit of
    :func:`_gbr_mean_cv_error` resumes from that sum. The held-out predictions add in NumPy, as
    there.
    """
    n_folds = int(folds.max()) + 1
    held = [folds == fold for fold in range(n_folds)]
    models = [_Boosted(features[~h], target[~h], depth, rate, _MEAN_CV_ROUNDS) for h in held]
    held_features = [np.ascontiguousarray(features[h], dtype=np.float32) for h in held]
    held_target = [target[h] for h in held]
    predictions = [np.full(y.size, m.init) for m, y in zip(models, held_target, strict=True)]
    best_error, best = np.inf, 0
    # The many small fits skip scikit-learn's repeated input and parameter checks.
    with sklearn.config_context(assume_finite=True, skip_parameter_validation=True):
        for r in range(_MEAN_CV_ROUNDS):
            total = 0.0
            for k, model in enumerate(models):
                if r and r % _WARM_START_ROUNDS == 0:
                    model.resume(kernels)
                tree = model.grow()
                predictions[k] = predictions[k] + rate * tree.predict(
                    held_features[k], check_input=False
                )
                total = total + np.sqrt(np.mean((held_target[k] - predictions[k]) ** 2))
            error = total / n_folds
            if error < best_error:
                best_error, best = float(error), r
            elif r - best >= _BOOST_PATIENCE:
                break
    return best_error, best + 1


def _gbr_mean_cv_error(
    features: np.ndarray, target: np.ndarray, folds: np.ndarray, rate: float, depth: int
) -> tuple[float, int]:
    """The least mean cross-validated error of boosted trees at ``rate`` and ``depth``, and the
    number of rounds that first reaches it.

    The folds' models are scikit-learn's. They grow together, refit with a warm start every
    ``_WARM_START_ROUNDS`` rounds, and the rounds stop once ``_BOOST_PATIENCE`` rounds in a row
    have not lowered the best mean error, or at ``_MEAN_CV_ROUNDS``.
    """
    n_folds = int(folds.max()) + 1
    held = [folds == fold for fold in range(n_folds)]
    # The trees read their features as float32, which staged prediction converts them to.
    held_features = [np.ascontiguousarray(features[h], dtype=np.float32) for h in held]
    models = [_boosting(depth, 1, rate, warm_start=True) for _ in held]
    predictions = [np.empty(0)] * n_folds
    best_error, best, grown = np.inf, 0, 0
    # The inputs are checked once here, not at each of the many small fits.
    with sklearn.config_context(assume_finite=True, skip_parameter_validation=True):
        while grown < _MEAN_CV_ROUNDS:
            stop = min(grown + _WARM_START_ROUNDS, _MEAN_CV_ROUNDS)
            errors = np.empty((n_folds, stop - grown))
            for k, (model, h) in enumerate(zip(models, held, strict=True)):
                model.set_params(n_estimators=stop).fit(features[~h], target[~h])
                if grown == 0:
                    predictions[k] = model.init_.predict(features[h])
                for r in range(grown, stop):
                    # A round adds its tree's prediction times the rate, as staged prediction does.
                    tree = model.estimators_[r, 0]
                    predictions[k] = predictions[k] + rate * tree.predict(
                        held_features[k], check_input=False
                    )
                    errors[k, r - grown] = np.sqrt(np.mean((target[h] - predictions[k]) ** 2))
            for r, error in enumerate(errors.mean(axis=0), start=grown):
                if error < best_error:
                    best_error, best = float(error), r
                elif r - best >= _BOOST_PATIENCE:
                    return best_error, best + 1
            grown = stop
    return best_error, best + 1


def _mean_cv_error(
    features: np.ndarray, target: np.ndarray, folds: np.ndarray, rate: float, depth: int
) -> tuple[float, int]:
    """The least mean cross-validated error of boosted trees at ``rate`` and ``depth``, and the
    number of rounds that first reaches it.

    The result is the one :func:`_gbr_mean_cv_error` returns, bit for bit: a lean loop grows the
    trees where :func:`_lean_kernels` finds scikit-learn's compiled prediction, and scikit-learn's
    own fit grows them elsewhere.
    """
    kernels = _lean_kernels()
    if kernels is None:
        return _gbr_mean_cv_error(features, target, folds, rate, depth)
    return _lean_mean_cv_error(features, target, folds, rate, depth, kernels)


def _kernels_agree(kernels: _Kernels) -> bool:
    """Whether the lean loops return the bytes of the loops over scikit-learn's fits.

    The case is 15 smooth rows in 3 folds: one fold's curve at depth 3, and one search at rate 0.3
    and depth 2 that runs past two warm-start refits.
    """
    grid = np.linspace(-2.0, 2.0, 15)
    features = np.column_stack([grid, np.sin(3.0 * grid)])
    target = np.cos(grid) + 0.1 * np.sin(17.0 * grid)
    folds = np.arange(15) % 3
    with sklearn.config_context(assume_finite=True, skip_parameter_validation=True):
        curve = _lean_fold_curve(features, target, folds == 1, 3, kernels)
        if curve.tobytes() != _gbr_fold_curve(features, target, folds == 1, 3).tobytes():
            return False
        lean = _lean_mean_cv_error(features, target, folds, 0.3, 2, kernels)
        return lean == _gbr_mean_cv_error(features, target, folds, 0.3, 2)


@functools.cache
def _lean_kernels() -> _Kernels | None:
    """scikit-learn's compiled staged prediction, when the lean loops reproduce its fits with it.

    The kernels are private to scikit-learn. They are used only when the lean loops return the bytes
    of the loops over scikit-learn's own fits on the case of :func:`_kernels_agree`, so any other
    scikit-learn, and any failure of the import or of a kernel, leaves those loops. The answer is
    computed at the first fit and kept.
    """
    try:
        compiled = importlib.import_module("sklearn.ensemble._gradient_boosting")
        kernels = _Kernels(compiled.predict_stage, compiled.predict_stages)
        return kernels if _kernels_agree(kernels) else None
    except Exception:
        return None


def _fit_boosting_mean_cv(features: np.ndarray, target: np.ndarray, folds: np.ndarray) -> Predictor:
    """Boosted trees minimizing mean cross-validated error over learning rate, depth, and rounds;
    ties favor the first depth, then rate."""
    best = (np.inf, _MEAN_CV_RATES[0], _MEAN_CV_DEPTHS[0], 1)
    for depth in _MEAN_CV_DEPTHS:
        for rate in _MEAN_CV_RATES:
            error, rounds = _mean_cv_error(features, target, folds, rate, depth)
            if error < best[0]:
                best = (error, rate, depth, rounds)
    _, rate, depth, rounds = best
    return _boosting(depth, rounds, rate).fit(features, target).predict


def _fit_forest(features: np.ndarray, target: np.ndarray, seed: int) -> Predictor:
    """A random forest of ``_FOREST_TREES`` trees."""
    model = RandomForestRegressor(
        n_estimators=_FOREST_TREES,
        max_features=1.0,
        min_samples_split=_FOREST_MIN_SPLIT,
        random_state=seed,
    )
    return model.fit(features, target).predict


def _fit_linear(features: np.ndarray, target: np.ndarray) -> Predictor:
    """Ordinary least squares with an intercept."""
    design = np.column_stack([np.ones(len(target)), features])
    coef = np.linalg.lstsq(design, target, rcond=None)[0]
    return lambda new: coef[0] + new @ coef[1:]


class _Additive:
    """A fitted additive model ``c + sum_j f_j(x_j)``, through the identity or the log link."""

    def __init__(self, coef: np.ndarray, bases: list[SmoothBasis], *, log: bool) -> None:
        self._coef, self._bases, self._log = coef, bases, log
        self._starts = np.cumsum([1] + [b.X.shape[1] for b in bases])

    def term(self, j: int, column: np.ndarray) -> np.ndarray:
        """Term ``j`` of the linear predictor at the values ``column`` of its predictor."""
        coef = self._coef[self._starts[j] : self._starts[j + 1]]
        return self._bases[j].design(column) @ coef

    def __call__(self, features: np.ndarray) -> np.ndarray:
        eta = self._coef[0] + sum(self.term(j, features[:, j]) for j in range(len(self._bases)))
        return np.exp(eta) if self._log else eta


def _additive_bases(features: np.ndarray, share: int = 1) -> list[SmoothBasis] | None:
    """One thin plate regression spline basis per predictor, of ``floor((N - 1) / (share d))``
    functions for ``N`` rows and ``d`` predictors, at most the predictor's distinct values and
    :data:`~andrey.fcm.gam.MAX_KNOTS`; ``None`` where a predictor gets fewer than 3."""
    rows, d = features.shape
    k = (rows - 1) // (share * d)
    bases = []
    for column in features.T:
        rank = min(k, np.unique(column).size, MAX_KNOTS)
        if rank < 3:
            return None
        bases.append(tp_basis(column, rank))
    return bases


def _fit_additive(features: np.ndarray, target: np.ndarray, share: int = 1) -> Predictor:
    """An additive model of penalized thin plate regression splines, ``share`` as for
    :func:`_additive_bases`, smoothed by GCV; the least-squares line where a predictor has too few
    rows or values for a smooth, or the smoothing search fails."""
    bases = _additive_bases(features, share)
    if bases is None:
        return _fit_linear(features, target)
    try:
        fit = fit_additive(target, bases)
    except (np.linalg.LinAlgError, FloatingPointError):
        return _fit_linear(features, target)
    return _Additive(fit.coef, bases, log=False)


def _fit_additive_log(features: np.ndarray, target: np.ndarray) -> Predictor:
    """An additive model of a positive ``target`` through the log link, with half the basis
    functions of a mean fit, ``floor((N - 1) / (2 d))``, as the PCM authors' code: the penalized
    gamma deviance, smoothed by the GCV score of the deviance; :func:`_fit_additive` with the same
    bases where a value is not positive or the fit has no minimum."""
    bases = _additive_bases(features, 2)
    if bases is None or not np.all(target > 0):
        return _fit_additive(features, target, 2)
    # The exponential family's deviance is the gamma family's at unit shape, and the gamma shape
    # scales the deviance without moving its minimum or the GCV score's.
    terms = [cpcm._Term(b.X, b.S, b.root.shape[0]) for b in bases]
    try:
        (eta,) = cpcm.fit(target, terms, cpcm.FAMILIES["exponential"])
    except ValueError:
        return _fit_additive(features, target, 2)
    design = np.column_stack([np.ones(target.size), *(b.X for b in bases)])
    coef = np.linalg.lstsq(design, eta, rcond=None)[0]  # the design has full column rank
    return _Additive(coef, bases, log=True)


def _canonical_columns(arr: np.ndarray) -> np.ndarray:
    """Each column of ``arr`` standardized, rounded to ``_DECIMALS`` places, and signed.

    Mean and standard deviation sum sorted values, independent of row order. Between a column and
    its negation, the one with larger sorted values at the first difference is kept; equal sorted
    values preserve the sign.
    """
    ordered = np.sort(arr, axis=0)
    with np.errstate(over="ignore", under="ignore"):  # either one raises below
        mean = ordered.mean(axis=0)
        std = np.sqrt(np.mean((ordered - mean) ** 2, axis=0))
    if not np.isfinite(std).all():
        raise ValueError("data values too large to standardize; rescale the columns")
    std[np.ptp(arr, axis=0) == 0] = np.inf  # identical values; their std is rounding, not 0
    if (std == 0).any():
        raise ValueError("data values too small to standardize; rescale the columns")
    z = np.round((arr - mean) / std, _DECIMALS)
    for j in range(z.shape[1]):
        low = np.sort(z[:, j])
        flipped = -low[::-1]
        differ = np.flatnonzero(low != flipped)
        if differ.size and flipped[differ[0]] > low[differ[0]]:
            z[:, j] = -z[:, j]
    return z


def _rounded(target: np.ndarray) -> np.ndarray:
    """``target`` rounded to ``_DECIMALS`` places relative to its largest absolute value.

    Trees often have several splits that divide the rows alike. The last bits of the target decide
    between them, and those of a target computed from other fits differ between systems; rounding
    absorbs nearly all such differences. The scale is a power of two, so scaling is exact.
    """
    exponent = int(np.frexp(np.abs(target).max())[1])
    return np.ldexp(np.round(np.ldexp(target, -exponent), _DECIMALS), exponent)


class _RegressionTest:
    """The data layout and the regressions the three tests share."""

    pin_blas = True  # read by pins_blas: the skeleton scans run it on one BLAS thread
    regressions = REGRESSIONS
    #: How ``"boosting"`` tunes its trees: the GCM authors' cross-validation.
    _fit_boosting = staticmethod(_fit_boosting)

    @staticmethod
    def least_rows(size: int, **options: object) -> int:
        """The fewest rows a query given ``size`` conditioning variables is tested on: ``4``, the
        rows each column needs to be standardized and regressed."""
        return 4

    def __init__(
        self, data: np.ndarray, *, regression: str, seed: int | None, name: str, min_rows: int = 4
    ) -> None:
        if regression not in self.regressions:
            raise ValueError(f"regression must be one of {self.regressions}, got {regression!r}")
        arr = stats.checked_matrix(data, f"run a {name} test", min_rows=min_rows)
        self._data = _canonical_columns(arr)
        self._n = arr.shape[0]
        self._regression = regression
        self._seed = resolve_seed(seed)
        self._layouts: dict[tuple[int, ...], tuple[np.ndarray, list[int]]] = {}
        self._residuals: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}

    def __call__(self, x: int, y: int, condition_set: Iterable[int] = ()) -> float:
        """Return the p-value for ``x`` independent of ``y`` given ``condition_set``."""
        return self._statistic_pvalue(x, y, condition_set)[1]

    def statistic_pvalues(
        self, x: np.ndarray, y: np.ndarray, conditions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The statistics and p-values of many queries, one per row.

        ``x`` and ``y`` are ``(N,)`` int arrays and ``conditions`` the ``(N, m)`` int array of
        conditioning sets.
        """
        return per_query(self._statistic_pvalue, x, y, conditions)

    def _statistic_pvalue(
        self, x: int, y: int, condition_set: Iterable[int]
    ) -> tuple[float, float]:
        """The statistic and p-value of one query."""
        x_int, y_int, cond = _canonical(x, y, condition_set)
        if not (np.ptp(self._data[:, x_int]) > 0.0 and np.ptp(self._data[:, y_int]) > 0.0):
            return 0.0, 1.0  # a constant variable: no variation to depend on
        return self._answer(x_int, y_int, cond)

    def _answer(self, x: int, y: int, cond: list[int]) -> tuple[float, float]:
        raise NotImplementedError

    def _layout(self, columns: Iterable[int]) -> tuple[np.ndarray, list[int]]:
        """The row order and the column order in which a fit reads a block of columns.

        Columns follow :func:`~andrey.core.ties.tie_ranks` within the block; rows follow
        lexicographic order in that column order, so the layout depends only on the block's values.
        """
        key = tuple(sorted(set(columns)))
        layout = self._layouts.get(key)
        if layout is None:
            cols = [key[i] for i in np.argsort(tie_ranks(self._data[:, key]), kind="stable")]
            layout = (np.lexsort(self._data[:, cols].T[::-1]), cols)
            self._layouts[key] = layout
        return layout

    def _full_residual(self, column: int, cond: list[int]) -> np.ndarray:
        """``column`` minus its regression on ``cond`` over every row, in the data's row order.

        The fit reads the layout of ``column`` and ``cond``, and the residual is kept for later
        queries.
        """
        key = (column, tuple(cond))
        residual = self._residuals.get(key)
        if residual is None:
            rows, cols = self._layout([column, *cond])
            block = self._data[rows]
            features = [c for c in cols if c != column]
            residual = np.empty(self._n)
            residual[rows] = self._residual(block[:, column], block[:, features])
            self._residuals[key] = residual
        return residual

    def _fit(
        self, features: np.ndarray, target: np.ndarray, *, computed: bool = False
    ) -> Predictor:
        """The regression of ``target`` on ``features``; no features gives the mean.

        Boosted trees read a ``computed`` target, one made from other fits, rounded.
        """
        m = len(target)
        if features.shape[1] == 0 or m < 4:
            return _constant(float(np.mean(target)))
        if self._regression == "linear":
            return _fit_linear(features, target)
        if self._regression == "additive":
            return _fit_additive(features, target)
        if self._regression == "forest":
            return _fit_forest(features, target, self._seed % 2**32)
        if computed:
            target = _rounded(target)
        n_folds = min(_BOOST_FOLDS, m)
        perm = np.random.default_rng([self._seed, m]).permutation(m)
        return self._fit_boosting(features, target, (np.arange(m) % n_folds)[perm])

    def _residual(
        self, target: np.ndarray, features: np.ndarray, *, computed: bool = False
    ) -> np.ndarray:
        """``target`` minus its in-sample regression on ``features``."""
        return target - self._fit(features, target, computed=computed)(features)


def _normalized_mean(products: np.ndarray) -> float:
    """``sqrt(n)`` times the mean of ``products`` over their standard deviation.

    Standard deviation divides by ``n``. Constant products give ``nan`` when zero, with no
    covariance to detect, and signed infinity otherwise, for noiseless covariance.
    """
    mean = float(np.mean(products))
    var = float(np.mean(products * products)) - mean * mean
    if not var > 1e-300:
        return float("nan") if mean == 0.0 else math.copysign(math.inf, mean)
    return float(np.sqrt(products.size) * mean / np.sqrt(var))


def _gcm_answer(rx: np.ndarray, ry: np.ndarray) -> tuple[float, float]:
    """The GCM statistic of the residuals ``rx`` and ``ry``, with its two-sided normal p-value."""
    statistic = _normalized_mean(rx * ry)
    if np.isnan(statistic):
        return 0.0, 1.0  # a constant product: no covariance to detect
    return statistic, float(2.0 * ndtr(-abs(statistic)))


class GCM(_RegressionTest):
    """The generalized covariance measure (GCM): the normalized covariance of two residuals.

    Each query regresses ``x`` and ``y`` on the conditioning set and tests whether their residual
    products have zero mean, as when ``x`` and ``y`` are conditionally independent and the
    regressions are accurate enough.

    Parameters
    ----------
    data : ndarray of shape (n_samples, n_variables)
        Observed data, one row per sample. Each column is standardized to unit variance.
    regression : {"boosting", "forest", "linear"}, default="boosting"
        The regression of each variable on the conditioning set. ``"boosting"`` uses boosted trees
        with depth (1, 3, 4, 5, or 6) and rounds (up to 50, learning rate 0.3) minimizing 10-fold
        cross-validated error, the authors' default grid; unpenalized leaf values, unlike their
        shrinkage, can leave smaller residuals. ``"forest"`` uses a random forest of 500 trees;
        ``"linear"`` uses ordinary least squares. ``"boosting"`` favors conditional means it can
        learn from the data, nonlinear and of several variables; it gives up time, 51 boosted fits
        per regression. ``"linear"`` favors time, one fit; it gives up the level where a nonlinear
        conditional mean leaves a covariance in the residuals, which then reads as dependence (see
        Limitations). ``"forest"`` favors nonlinear means without tuning; it gives up time, 500
        trees per regression. The three were not measured against each other.
    seed : int or None, default=None
        Seed for the cross-validation folds of ``"boosting"`` and the trees of ``"forest"``.
        ``None`` uses ``ANDREY_SEED``, or ``0`` when it is unset.

    Raises
    ------
    ValueError
        If ``data`` is not 2-D, has fewer than 4 rows, contains NaN or infinity, or has values too
        large or too small to standardize, or ``regression`` is not one of the choices.

    Notes
    -----
    **When to use.** For continuous data whose variables depend on the conditioning set through a
    regression the chosen method can learn, such as a smooth nonlinear function plus noise, at
    hundreds to thousands of rows [1]_. The test keeps its level whenever the product of the two
    regressions' errors shrinks faster than one over the number of rows, whatever the noise's
    distribution [1]_. It detects a conditional covariance of ``x`` and ``y``; a dependence that
    leaves their conditional covariance zero at every value of the conditioning set is the target
    of ``"wgcm"``. Against ``"kci"``, which is far faster, it has more power in most of the designs
    measured, and ``"kci"`` rejects true independences more often than its level in some of them.

    **How it works.** For a conditioning set ``z``, ``x`` and ``y`` are each regressed on ``z`` and
    ``R_i`` is the product of their residuals at row ``i``. The statistic is ``sqrt(n)`` times the
    mean of ``R`` over its standard deviation (dividing by ``n``), and the p-value is twice the
    standard normal tail beyond its absolute value [1]_. An empty conditioning set uses ``x`` and
    ``y`` minus their means. A residual depends only on the variable and the conditioning set, so
    it is kept on the test object and reused by every later query on the same pair of them. Each
    column is standardized and rounded to 9 decimal places, and the folds are formed and trees
    fitted over the rows in lexicographic order of the variable and the conditioning set alone, so
    the p-value does not change with the row or column order, with columns outside the query, or
    with a column's units or sign. The exceptions: a change of units that moves a value across the
    rounding, and a sign flip of a column whose sorted values equal their negation's, such as a
    balanced ``-1``/``1`` column, which no value of the column orients.
    Products that are all zero give the statistic ``0`` and the p-value ``1``; products that are
    one nonzero constant, a covariance without noise, give an infinite statistic and the p-value
    ``0``.

    **Limitations.** Its level depends on the regressions: a conditional mean the regression cannot
    learn, such as a joint function of several variables of ``z`` under ``"linear"``, leaves a
    covariance in the residuals and reads as dependence. With ``"boosting"`` at a few hundred rows
    it rejects a true independence more often than its level when ``z`` holds one variable, as the
    boosted tests in the weighted GCM's paper do [2]_, and holds the level with ten conditioning
    variables. It tests a covariance: with an empty conditioning set it is a test of correlation,
    and a dependence without one, such as ``y = x**2`` or ``y = cos(x)`` for a symmetric ``x``, goes
    unseen. The test is experimental for this reason: on data where each child depends on its
    parents through a cosine, :func:`~andrey.pc` with it made as many errors as the empty graph; use
    ``"pcm"`` or ``"kci"`` there. The `0.20.0 release card
    <https://andrey.abel.ai/docs/benchmarks/0.20.0.html#the-gcm-wgcm-and-pcm-tests>`__ has the
    numbers.

    References
    ----------
    .. [1] Shah, R. D., and Peters, J. (2020). The hardness of conditional independence testing and
       the generalised covariance measure. Annals of Statistics 48(3), 1514-1538.
       https://doi.org/10.1214/19-AOS1857
    .. [2] Scheidegger, C., Hoerrmann, J., and Buehlmann, P. (2022). The weighted generalised
       covariance measure. Journal of Machine Learning Research 23(273), 1-68.
       https://jmlr.org/papers/v23/21-1328.html
    """

    def __init__(
        self, data: np.ndarray, *, regression: str = "boosting", seed: int | None = None
    ) -> None:
        super().__init__(data, regression=regression, seed=seed, name="GCM")

    def _answer(self, x: int, y: int, cond: list[int]) -> tuple[float, float]:
        return _gcm_pair(self, x, y, cond)


def _gcm_pair(test: _RegressionTest, x: int, y: int, cond: list[int]) -> tuple[float, float]:
    """The GCM answer of a query from residuals over every row, in the query's row order."""
    rows, _ = test._layout([x, y, *cond])
    return _gcm_answer(test._full_residual(x, cond)[rows], test._full_residual(y, cond)[rows])


# The weighted GCM as its paper runs it: 30% of the rows estimate the weight function, the fixed
# weights are the signs of each conditioning variable about its 7 octiles plus a constant, and the
# multiplier null has 499 bootstrap samples.
WGCM_VARIANTS: tuple[str, ...] = ("est", "fix")
_WEIGHT_FRACTION = 0.3
_FIXED_WEIGHTS = 7
_MULTIPLIER_SAMPLES = 499


class WGCM(_RegressionTest):
    """The weighted generalized covariance measure (wGCM): the GCM of weighted residual products.

    Multiplying the GCM's residual products by a function of the conditioning set before testing
    their mean detects conditional covariance of ``x`` and ``y`` that changes sign and averages to
    zero.

    Parameters
    ----------
    data : ndarray of shape (n_samples, n_variables)
        Observed data, one row per sample. Each column is standardized to unit variance.
    variant : {"est", "fix"}, default="est"
        ``"est"`` estimates one weight function on 30% of the rows and tests on the rest; ``"fix"``
        tests 7 fixed weights per conditioning variable, each a sign along one variable, on every
        row and takes the largest statistic. ``"est"`` favors a learned weight whose number does not
        grow with the conditioning set; it gives up 30% of the rows, time, and, where measured,
        power. ``"fix"`` favors every row, half the time, power, and a steadier level; it gives up a
        learned weight. On the same 200 generated datasets of each of the 7 alternative cells of
        [1]_ (example 7, 1D, and 10D.Add, at 200 and 400 rows), with ``"boosting"`` tuned as in
        :class:`~andrey.core.ci_regression.GCM`, ``"fix"`` rejected at 0.05 in 21 to 96.5% against
        10.5 to 60.5%, more often in all 7, and in all 7 too at critical values from each variant's
        results on datasets generated under the null (15 to 95% against 10.5 to 52.5%); power on
        paired datasets was not measured under shipped tuning. With shipped ``"boosting"`` on the 12
        null designs of Limitations, ``"est"`` rejected true independence at 0.05 in 4 to 13% by
        design against 4 to 8.6%, and queries at 200 to 400 rows took 21 to 26 s against 11 to 15 s.
    regression : {"boosting", "forest", "linear"}, default="boosting"
        The regression of each variable, and of the products of residuals, on the conditioning set.
        ``"boosting"`` is boosted regression trees whose learning rate (0.1, 0.2, 0.3, or 0.5),
        depth (1 to 7), and number of rounds (up to 500) minimize the 10-fold cross-validated error
        averaged over the folds, stopped 10 rounds after its best, the wGCM authors' current
        default; the trees' leaf values carry no penalty, where the authors' boosting shrinks them,
        and the trees search every split point exactly, where the authors' boosting grows them on
        histogram bins of each feature.
        ``"forest"`` and ``"linear"`` are as for :class:`~andrey.core.ci_regression.GCM`, with
        the same character, except that ``"boosting"`` fits 281 boosted models per regression.
        The three were not measured against each other.
    seed : int or None, default=None
        Seed for the sample split of ``"est"``, the multiplier bootstrap of ``"fix"``, the
        cross-validation folds of ``"boosting"``, and the trees of ``"forest"``. ``None`` uses
        ``ANDREY_SEED``, or ``0`` when it is unset.

    Raises
    ------
    ValueError
        If ``data`` is not 2-D, has fewer than 17 rows (4 for ``"fix"``), contains NaN or
        infinity, or has values too large or too small to standardize, or ``variant`` or
        ``regression`` is not one of the choices.

    Notes
    -----
    **When to use.** For continuous data where ``x`` and ``y`` may depend on each other given the
    conditioning set with a conditional covariance that changes sign, which the GCM does not
    detect, at hundreds to thousands of rows [1]_. Where the dependence is a covariance of one sign,
    or the interaction is weak, ``"gcm"`` has as much power and takes a fraction of the time; where
    the covariance changes sign, ``"wgcm"`` has more power. ``"est"`` favors power under a sign
    change; it gives up time and, in some designs, power to ``"fix"`` and ``"gcm"``.

    **How it works.** For a conditioning set ``z``, the residuals of ``x`` and ``y`` on ``z`` give
    the products ``R_i`` as for the GCM [2]_. ``"est"`` (Method 1 of [1]_) splits the rows at
    random, 30% to estimate and 70% to test. On the first part it regresses the products on ``z``
    and takes that fit as the weight ``w(z)``; on the second part, with residuals from regressions
    on that part, the statistic is the GCM statistic of ``R_i w(z_i)``, and the p-value is the
    standard normal tail above it, one-sided because the weight points the covariance up.
    ``"fix"`` takes the constant weight and the signs of each variable of ``z`` about its
    empirical 1/8, ..., 7/8 quantiles, normalizes each weighted product by its standard
    deviation, and the statistic is ``sqrt(n)`` times the largest absolute mean; its p-value is
    ``(b + 1) / 500``, where ``b`` of 499 Gaussian multiplier bootstrap replicates of the same
    maximum over the centered columns, whose covariance is the products' sample correlation, are at
    least as large [1]_. An empty conditioning set has no weight to estimate, and both variants give
    the GCM's p-value of ``x`` and ``y`` minus their means. The statistic reported for ``"est"`` is
    the statistic or ``0``, whichever is larger, so a larger statistic always means a smaller
    p-value. The weight of ``"est"`` is the fitted value, as in the authors' code; the paper takes
    its sign. The multiplier bootstrap samples of ``"fix"`` use the centered columns, as in the
    paper; the authors' code leaves them uncentered. ``"boosting"`` fits the weight to the products
    rounded to nine places of their largest value, so that differences in the last digits between
    systems rarely decide between equally good splits. The split and the multipliers are set by
    ``seed`` over the rows in lexicographic order of the query's own columns, so they do not depend
    on other columns.

    **Limitations.** ``"est"`` tests on 70% of the rows, and its p-value changes with the seed. With
    ``"boosting"`` a query takes several times as long as the GCM's, and ``"est"`` runs several
    regressions per query. ``"fix"`` spreads its maximum over more weights as the conditioning set
    grows, and with many conditioning variables it rejects more often than ``"est"`` (see
    ``variant``). With ``"boosting"`` at a few hundred rows both variants reject a true independence
    more often than the level when ``z`` holds one variable, as the paper's own boosted tests do
    [1]_, and hold it with ten conditioning variables; on harder nulls of [2]_ ``"est"`` rejects
    more often still. With an empty conditioning set it is the GCM, a test of correlation, so it
    misses a dependence between uncorrelated variables, and :func:`~andrey.pc` with it removes such
    an edge at its first step; use ``"pcm"`` or ``"kci"`` there. The `0.20.0 release card
    <https://andrey.abel.ai/docs/benchmarks/0.20.0.html#the-gcm-wgcm-and-pcm-tests>`__ has the
    numbers.

    References
    ----------
    .. [1] Scheidegger, C., Hoerrmann, J., and Buehlmann, P. (2022). The weighted generalised
       covariance measure. Journal of Machine Learning Research 23(273), 1-68.
       https://jmlr.org/papers/v23/21-1328.html
    .. [2] Shah, R. D., and Peters, J. (2020). The hardness of conditional independence testing and
       the generalised covariance measure. Annals of Statistics 48(3), 1514-1538.
       https://doi.org/10.1214/19-AOS1857
    """

    @staticmethod
    def least_rows(size: int, *, variant: object = "est", **options: object) -> int:
        """The fewest rows a query given ``size`` conditioning variables is tested on: ``17`` for
        ``variant="est"``, whose 30% part then holds the 6 rows a forest splits, else ``4``."""
        return 17 if variant == "est" else 4

    #: How ``"boosting"`` tunes its trees: the wGCM authors' cross-validation.
    _fit_boosting = staticmethod(_fit_boosting_mean_cv)

    def __init__(
        self,
        data: np.ndarray,
        *,
        variant: str = "est",
        regression: str = "boosting",
        seed: int | None = None,
    ) -> None:
        if variant not in WGCM_VARIANTS:
            raise ValueError(f"variant must be one of {WGCM_VARIANTS}, got {variant!r}")
        min_rows = self.least_rows(0, variant=variant)
        super().__init__(data, regression=regression, seed=seed, name="wGCM", min_rows=min_rows)
        self._variant = variant
        n = self._n
        n_estimate = int(np.ceil(_WEIGHT_FRACTION * n))
        perm = np.random.default_rng([self._seed, n, 1]).permutation(n)
        # The positions of the two parts in a query's row order.
        self._parts = (np.sort(perm[:n_estimate]), np.sort(perm[n_estimate:]))
        self._multipliers: np.ndarray | None = None

    def _answer(self, x: int, y: int, cond: list[int]) -> tuple[float, float]:
        if not cond:
            return _gcm_pair(self, x, y, cond)
        rows, cols = self._layout([x, y, *cond])
        block, features = self._data[rows], [c for c in cols if c not in (x, y)]
        if self._variant == "fix":
            products = (self._full_residual(x, cond) * self._full_residual(y, cond))[rows]
            return _fixed_answer(products, block[:, features], self._sample_multipliers())
        estimate, test = (block[part] for part in self._parts)

        def products(rows: np.ndarray) -> np.ndarray:
            z = rows[:, features]
            return self._residual(rows[:, x], z) * self._residual(rows[:, y], z)

        fit = self._fit(estimate[:, features], products(estimate), computed=True)
        weight = fit(test[:, features])
        return _estimated_answer(products(test), weight)

    def _sample_multipliers(self) -> np.ndarray:
        """The ``(n, 499)`` standard normal multipliers by position in a query's row order."""
        if self._multipliers is None:
            rng = np.random.default_rng([self._seed, self._n, 3])
            self._multipliers = rng.standard_normal((self._n, _MULTIPLIER_SAMPLES))
        return self._multipliers


def _estimated_answer(products: np.ndarray, weight: np.ndarray) -> tuple[float, float]:
    """The one-sided statistic and p-value of ``products`` weighted by ``weight``."""
    statistic = _normalized_mean(products * weight)
    if np.isnan(statistic):
        return 0.0, 1.0
    return max(statistic, 0.0), float(ndtr(-statistic))


def _fixed_answer(
    products: np.ndarray, z: np.ndarray, multipliers: np.ndarray
) -> tuple[float, float]:
    """The maximum statistic of ``products`` under the fixed sign weights of ``z``, and its
    multiplier p-value over the columns of ``multipliers``."""
    n = len(products)
    levels = np.quantile(z, np.arange(1, _FIXED_WEIGHTS + 1) / (_FIXED_WEIGHTS + 1), axis=0)
    weights = np.column_stack(
        [np.ones(n), *(np.sign(z[:, j, None] - levels[None, :, j]) for j in range(z.shape[1]))]
    )
    weighted = products[:, None] * weights
    std = weighted.std(axis=0)
    keep = std > 1e-300
    if (~keep & (weighted.mean(axis=0) != 0.0)).any():
        return math.inf, 1.0 / (multipliers.shape[1] + 1)  # a covariance without noise
    if not keep.any():
        return 0.0, 1.0
    normalized = weighted[:, keep] / std[keep]
    root_n = np.sqrt(n)
    means = normalized.mean(axis=0)
    statistic = float(root_n * np.abs(means).max())
    # Centered columns give the bootstrap samples the sample correlation of the weighted products as
    # their covariance, the null of the paper's maximum.
    maxima = np.abs((normalized - means).T @ multipliers).max(axis=0) / root_n
    exceed = np.count_nonzero(maxima >= statistic)
    return statistic, (exceed + 1) / (multipliers.shape[1] + 1)


# The PCM as its paper recommends it: 6 sample splits, their statistics averaged. The smallest
# conditional variance is 0.01 of the standardized response, the authors' code's floor, which keeps
# the projection finite where the variance fit is zero.
_PCM_SPLITS = 6
_VARIANCE_FLOOR = 0.01


class PCM(_RegressionTest):
    """The projected covariance measure (PCM): whether one variable improves the prediction of
    another given the conditioning set.

    One half of the rows learns how ``y`` depends on ``x`` beyond the conditioning set, as a
    function of both; the other half tests the covariance of that function with ``y``, both after
    regressing out the conditioning set. The statistic is averaged over several random splits.

    Parameters
    ----------
    data : ndarray of shape (n_samples, n_variables)
        Observed data, one row per sample. Each column is standardized to unit variance.
    regression : {"additive", "forest", "boosting", "linear"}, default="additive"
        The regressions of the test. ``"additive"`` fits an additive model, one penalized thin
        plate regression spline [2]_ per predictor with ``floor((N - 1) / d)`` basis functions for
        ``N`` rows and ``d`` predictors, its smoothing chosen by generalized cross-validation [3]_,
        and fits the conditional variance through the log link with half as many basis functions,
        the regressions of the paper's additive settings [1]_ (Section 6.1) as the authors' code
        fits them; it holds the level where the conditional means are sums of smooth functions of
        one variable each and fits only the additive part of an interaction. ``"forest"`` is a
        random forest of 500 trees that tries every predictor at each split and leaves nodes of 5
        rows or fewer unsplit, as the authors' code does for its random-forest experiments; it
        learns interactions and loses the level where a conditional mean on ``z`` is hard to learn
        from a few hundred rows (see Limitations). ``"linear"`` is as for
        :class:`~andrey.core.ci_regression.GCM`, and so is ``"boosting"``, with which the test
        rejects true independence too often in the measured designs. ``"additive"`` favors the
        level where the conditional means are additive; it gives up time as the rows grow.
        ``"forest"`` favors the level where the means have interactions and there are many rows; it
        gives up the level where the means are additive, and time at a few hundred rows.
        ``"linear"`` favors time; it gives up the level wherever the means are not linear.
    n_splits : int, default=6
        The number of random sample splits whose statistics are averaged, at least ``1``. Six favors
        the level; it gives up time, and power on a pure interaction at a few hundred rows. One
        split is the reverse.
    seed : int or None, default=None
        Seed for the sample splits, the cross-validation folds of ``"boosting"``, and the trees of
        ``"forest"``. ``None`` uses ``ANDREY_SEED``, or ``0`` when it is unset.

    Raises
    ------
    ValueError
        If ``data`` is not 2-D, has fewer than 12 rows, contains NaN or infinity, or has values too
        large or too small to standardize, ``regression`` is not one of the choices, or
        ``n_splits`` is below 1.

    Notes
    -----
    **When to use.** For continuous data at a few hundred rows where, with the default additive
    regression, the conditional mean of each variable is a sum of smooth functions of one
    variable each: of ``z`` for both variables, and of ``x`` and ``z`` for the response [1]_. It
    tests conditional mean independence, which conditional independence implies, and keeps its
    level whenever the regressions on the conditioning set are accurate enough, whatever the
    regression that learns the dependence [1]_. An interaction, such as a product of two
    variables, is outside the additive model: in the mean given ``z`` it can break the level, and
    between ``x`` and ``z`` the test sees only its additive part.

    **How it works.** Of a query's two variables, the one with the larger
    :func:`~andrey.core.ties.tie_ranks` rank within the query's columns is the response ``y`` and
    the other the predictor ``x``, so the direction depends on the values of those columns and not
    on the column order, the argument order, or the other columns.
    Each split puts half of the rows, at random, in the first part [1]_ (Algorithm 1). On the first
    part, ``y`` is regressed on ``(x, z)`` to give ``g``; ``g~`` is the part of ``g`` that ``x``
    carries, the ``x`` term of an additive ``g`` and ``g`` itself under the other regressions;
    ``g`` is regressed on ``z`` to give ``m``, and ``h = g~ - m`` takes the sign of the mean of
    ``(y - g + h) h``. The squared residuals of ``g`` are regressed on ``(x, z)``, through the log
    link under ``"additive"`` (the penalized gamma deviance, smoothed by the generalized
    cross-validation score of the deviance), and the fit's positive part, plus the smallest
    constant ``c`` that brings the mean of the squared residuals over it to at most 1, is the
    conditional variance ``v``, at least 0.01. On the second part, ``f = h / v`` and ``y`` are
    each regressed on ``z``, and the statistic is the GCM statistic of the products of their
    residuals. ``"boosting"`` is fit to ``g``, the squared residuals, and ``f`` rounded to nine
    places of their largest value, so that differences in the last digits between systems rarely
    decide between equally good splits.
    The ``n_splits`` statistics are averaged and the p-value is the standard normal tail
    above the average, the one-sided test of Algorithm 1DR with its threshold at the normal
    quantile [1]_. The reported statistic is the average or ``0``, whichever is larger. A split
    whose products are all zero adds ``0``, and one whose products are one nonzero constant an
    infinity of its sign. The splits come from ``seed`` over the rows in lexicographic order
    of the query's own columns, so they do not depend on other columns. An additive fit with fewer
    than 3 basis functions for some predictor, too few rows or distinct values, is the
    least-squares line, as is one whose smoothing search fails; a variance fit through the log link
    without a minimum, or with a squared residual of 0, uses the identity link with the same basis.

    These measurements use the paper's ``y`` as response, as the paper does; the rank rule selects
    it in about half the generated datasets on those designs, and the reverse direction was not
    measured. Where the paper and authors' code differ, Andrey uses:

    - ``m`` regresses ``g``, as in the authors' code; the paper regresses ``g~``, which in the
      measurements had more power in the paper's first setting at 250 rows (71.6% against 54.8%)
      and almost none in its third at 500 (1.0% against 13.4%), below the authors' code (7.6%).
    - The variance fit has half the basis functions of the mean fits, as in the authors' code; the
      paper's full basis changed 28 of 4,500 decisions and took about 2.5 times as long.
    - The variance adds ``c`` to the fit's positive part, as in the paper; the authors' code adds
      it first, the same for a forest, whose fit is never negative, and less powerful with least
      squares.
    - The standard deviation divides by the second part's row count ``m``, as in the paper; the
      authors' code's ``m - 1`` shrinks each split's statistic by the factor ``sqrt((m - 1) / m)``,
      which in the measurements turned a few rejections near the level into acceptances and
      changed no other decision.

    **Limitations.** On the paper's main null design the default holds its level, and on its
    alternatives its power is at least that of the authors' code on the same data. On a null whose
    conditional means hold an interaction, no regression measured holds the level at a few hundred
    rows; ``regression="forest"`` with many more rows does. The tree regressions fail the main null
    design, where ``x`` nearly copies the conditional mean of ``y`` on ``z``. A query takes seconds
    at a few hundred rows and minutes at a thousand, so a PC search with it is slow. The test sees a
    dependence of the mean of ``y`` on ``x``; one that changes only the spread of ``y`` goes unseen,
    as does a dependence of the mean of ``x`` on ``y`` that leaves the mean of ``y`` unchanged.
    Which variable is the response follows a rule on the data, not the causal question, so swapping
    the roles can change the answer. The `0.20.0 release card
    <https://andrey.abel.ai/docs/benchmarks/0.20.0.html#the-gcm-wgcm-and-pcm-tests>`__ has the
    numbers.

    References
    ----------
    .. [1] Lundborg, A. R., Kim, I., Shah, R. D., and Samworth, R. J. (2024). The projected
       covariance measure for assumption-lean variable significance testing. Annals of Statistics
       52(6), 2851-2878. https://doi.org/10.1214/24-AOS2447
    .. [2] Wood, S. N. (2003). Thin plate regression splines. Journal of the Royal Statistical
       Society: Series B 65(1), 95-114. https://doi.org/10.1111/1467-9868.00374
    .. [3] Wood, S. N. (2004). Stable and efficient multiple smoothing parameter estimation for
       generalized additive models. Journal of the American Statistical Association 99(467),
       673-686. https://doi.org/10.1198/016214504000000980
    """

    regressions = ("additive", *REGRESSIONS)

    @staticmethod
    def least_rows(size: int, **options: object) -> int:
        """The fewest rows a query given ``size`` conditioning variables is tested on: ``12``, so
        each half of a split holds the 6 rows a forest splits and the learned function can
        vary."""
        return 2 * _FOREST_MIN_SPLIT

    def __init__(
        self,
        data: np.ndarray,
        *,
        regression: str = "additive",
        n_splits: int = _PCM_SPLITS,
        seed: int | None = None,
    ) -> None:
        if isinstance(n_splits, bool) or not isinstance(n_splits, int | np.integer) or n_splits < 1:
            raise ValueError(f"n_splits must be a whole number of at least 1, got {n_splits!r}")
        super().__init__(
            data, regression=regression, seed=seed, name="PCM", min_rows=self.least_rows(0)
        )
        n = self._n
        rng = np.random.default_rng([self._seed, n, 2])
        # The positions of each split's two halves in a query's row order.
        self._splits = []
        for _ in range(int(n_splits)):
            perm = rng.permutation(n)
            self._splits.append((np.sort(perm[: n // 2]), np.sort(perm[n // 2 :])))

    def _answer(self, x: int, y: int, cond: list[int]) -> tuple[float, float]:
        rows, cols = self._layout([x, y, *cond])
        block, features = self._data[rows], [c for c in cols if c not in (x, y)]
        response = max(x, y, key=cols.index)  # the later of the two in the block's order
        predictor = x + y - response
        mean = float(
            np.mean(
                [
                    self._split_statistic(block, split, response, predictor, features)
                    for split in self._splits
                ]
            )
        )
        if np.isnan(mean):  # splits of opposite noiseless signs: no direction to report
            mean = 0.0
        return max(mean, 0.0), float(ndtr(-mean))

    def _split_statistic(
        self,
        block: np.ndarray,
        split: tuple[np.ndarray, np.ndarray],
        response: int,
        predictor: int,
        features: list[int],
    ) -> float:
        """The statistic of one sample split of ``block``, ``response`` regressed on ``predictor``
        and the conditioning ``features``."""
        learn, test = split
        y = block[:, response]
        xz = block[:, [predictor, *features]]
        z = block[:, features]
        g = self._fit(xz[learn], y[learn])
        g_learn = g(xz[learn])
        g_tilde = g.term if isinstance(g, _Additive) else None
        gt_learn = g_learn if g_tilde is None else g_tilde(0, xz[learn, 0])
        m = self._fit(z[learn], g_learn, computed=True)
        m_learn = m(z[learn])
        h_learn = gt_learn - m_learn
        sign = -1.0 if np.mean((y[learn] - g_learn + h_learn) * h_learn) < 0 else 1.0
        squares = (y[learn] - g_learn) ** 2
        if self._regression == "additive":
            v = _fit_additive_log(xz[learn], squares)
        else:
            v = self._fit(xz[learn], squares, computed=True)
        shift = _variance_shift(squares, np.maximum(v(xz[learn]), 0.0))
        variance = _conditional_variance(v(xz[test]), shift)
        gt_test = g(xz[test]) if g_tilde is None else g_tilde(0, xz[test, 0])
        f = sign * (gt_test - m(z[test])) / variance
        residual_f = self._residual(f, z[test], computed=True)
        statistic = _normalized_mean(self._residual(y[test], z[test]) * residual_f)
        return 0.0 if np.isnan(statistic) else statistic


def _conditional_variance(fitted: np.ndarray, shift: float) -> np.ndarray:
    """The PCM's conditional variance: the positive part of ``fitted`` plus ``shift``, at least
    ``_VARIANCE_FLOOR``."""
    return np.maximum(np.maximum(fitted, 0.0) + shift, _VARIANCE_FLOOR)


def _variance_shift(squares: np.ndarray, fitted: np.ndarray) -> float:
    """The smallest ``c >= 0`` with ``mean(squares / (fitted + c)) <= 1``."""

    def excess(c: float) -> float:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(squares > 0, squares / (fitted + c), 0.0)
        return float(np.mean(ratio)) - 1.0

    if excess(0.0) <= 0:
        return 0.0
    high = max(float(np.mean(squares)), 1e-12)
    while excess(high) > 0:
        high *= 2.0
    low = high
    while excess(low) <= 0:
        low /= 2.0
    return float(brentq(excess, low, high, xtol=1e-14, rtol=1e-14))
