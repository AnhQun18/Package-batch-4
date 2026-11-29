"""Stability-aware hyperparameter search that works on any binary-classification dataset.

This module has no project-specific imports: it needs only pandas, numpy, scikit-learn, optuna and the booster you use.

``StableTuner`` runs an Optuna study (random or TPE, resumable from SQLite) and then picks a trial
that is good **and** stable, instead of simply the top score:

* every trial is scored on ``val`` as a whole and on groups of ``val`` (time periods, regions, or
  random parts), and the spread of the group scores is stored with the trial;
* ``select`` drops unstable trials (spread far above the median) and near-duplicate trials;
* ``pick`` returns the simplest trial (fewest trees) within one standard error of the best.

The tuner does not know how a model is fitted or scored: it receives two functions, the way a
blender receives its loss function::

    fit_fn(params)  -> model
    score_fn(model) -> (value, attrs)   # value = selection metric, attrs = extra trial columns

``make_booster_fns`` builds those two functions for LightGBM / XGBoost / CatBoost from plain
``train`` / ``val`` DataFrames, so another dataset only has to name its columns::

    fit_fn, score_fn = make_booster_fns(train, val, target_col="churned", model="lightgbm")
    tuner = StableTuner(DEFAULT_SPACES["lightgbm"], metric="roc_auc", n_trials=50)
    table = tuner.run(fit_fn, score_fn)
    params = tuner.params_of(tuner.pick(table))

A trial fits on ``train``, early-stops on ``val`` and is scored on ``val``; no test data is used.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

# (kind, low, high): "int", "float" or "log" (log-uniform float)
Space = Mapping[str, tuple[str, float, float]]

HIGHER_IS_BETTER: dict[str, bool] = {
    "roc_auc": True,
    "pr_auc": True,
    "precision_top": True,
    "lift_top": True,
    "log_loss": False,
    "brier": False,
}
SAMPLERS: tuple[str, ...] = ("random", "tpe")
SPACE_KINDS: tuple[str, ...] = ("int", "float", "log")
BOOSTERS: tuple[str, ...] = ("lightgbm", "xgboost", "catboost")
DEVICES: tuple[str, ...] = ("cpu", "gpu")
WARM_START_KEY = "warm_start"
METRIC_KEY = "selection_metric"

DEFAULT_SPACES: dict[str, dict[str, tuple[str, float, float]]] = {
    "lightgbm": {
        "num_leaves": ("int", 8, 128),
        "learning_rate": ("log", 0.02, 0.2),
        "min_child_samples": ("int", 20, 500),
        "subsample": ("float", 0.5, 1.0),
        "colsample_bytree": ("float", 0.5, 1.0),
        "reg_lambda": ("log", 1e-3, 50.0),
    },
    "xgboost": {
        "max_depth": ("int", 3, 10),
        "learning_rate": ("log", 0.02, 0.2),
        "min_child_weight": ("log", 0.5, 50.0),
        "subsample": ("float", 0.5, 1.0),
        "colsample_bytree": ("float", 0.5, 1.0),
        "reg_lambda": ("log", 0.1, 50.0),
    },
    "catboost": {
        "depth": ("int", 4, 10),
        "learning_rate": ("log", 0.02, 0.2),
        "l2_leaf_reg": ("log", 1.0, 50.0),
        "rsm": ("float", 0.5, 1.0),
        "random_strength": ("float", 0.1, 5.0),
    },
}


class TunerError(ValueError):
    """Raised when a search is configured or used incorrectly."""


def _optuna() -> Any:
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise TunerError("optuna is required: pip install optuna") from exc
    return optuna


def _is_complete(trial: Any) -> bool:
    return trial.state.name == "COMPLETE"


# =========================================================================== tuner
class StableTuner:
    """Optuna search plus stability-aware trial selection.

    Parameters
    ----------
    space:
        ``{name: (kind, low, high)}`` with kind ``"int"``, ``"float"`` or ``"log"``.
    metric:
        Name of the selection metric (stored on the study; a study cannot change metric).
    higher_is_better:
        Direction of ``metric``.
    n_trials:
        Target number of trials of this study's own sampler (warm-start copies do not count).
        A study that already has them runs nothing.
    seed:
        Sampler seed. A resumed study uses ``seed + trials already done`` so it never replays
        the draws it already made.
    sampler:
        ``"random"`` or ``"tpe"``.
    storage, study_name:
        Optuna storage URL (e.g. ``"sqlite:///tune.db"``) and study name. With ``storage=None``
        the study lives in memory only.
    n_startup_trials:
        TPE random start-up trials.
    k, instability_factor, rel_tol:
        Selection settings used by ``select`` (see there).
    std_col, n_groups_col, complexity_col, time_col:
        Trial columns holding the group score spread, the number of groups, the model size
        (fewer is simpler) and the fit time. ``score_fn`` must return the first three in ``attrs``.
    """

    def __init__(
        self,
        space: Space,
        *,
        metric: str,
        higher_is_better: bool = True,
        n_trials: int,
        seed: int = 42,
        sampler: str = "random",
        storage: str | None = None,
        study_name: str | None = None,
        n_startup_trials: int = 10,
        k: int = 5,
        instability_factor: float = 2.0,
        rel_tol: float = 0.05,
        std_col: str = "score_std",
        n_groups_col: str = "n_groups",
        complexity_col: str = "best_iteration",
        time_col: str = "fit_seconds",
    ) -> None:
        if not space:
            raise TunerError("space must not be empty")
        for name, spec in space.items():
            if len(spec) != 3 or spec[0] not in SPACE_KINDS:
                raise TunerError(f"{name}: expected (kind, low, high) with kind in {SPACE_KINDS}")
            if not spec[1] <= spec[2]:
                raise TunerError(f"{name}: low must be <= high")
        if not isinstance(metric, str) or not metric.strip():
            raise TunerError("metric must be a non-empty string")
        if n_trials < 1:
            raise TunerError("n_trials must be >= 1")
        if sampler not in SAMPLERS:
            raise TunerError(f"sampler must be one of {SAMPLERS}")
        if k < 1 or instability_factor <= 0 or rel_tol < 0:
            raise TunerError("k must be >= 1, instability_factor > 0 and rel_tol >= 0")

        self.space = dict(space)
        self.metric = metric
        self.higher_is_better = bool(higher_is_better)
        self.n_trials = int(n_trials)
        self.seed = int(seed)
        self.sampler = sampler
        self.storage = storage
        self.study_name = study_name
        self.n_startup_trials = int(n_startup_trials)
        self.k = int(k)
        self.instability_factor = float(instability_factor)
        self.rel_tol = float(rel_tol)
        self.std_col = std_col
        self.n_groups_col = n_groups_col
        self.complexity_col = complexity_col
        self.time_col = time_col

        self.study: Any = None
        self.n_new = 0
        self.seconds = 0.0

    # ------------------------------------------------------------------ study
    @property
    def direction(self) -> str:
        return "maximize" if self.higher_is_better else "minimize"

    def open(self) -> Any:
        """Create the study, or load it if ``storage`` already has one with this name."""
        if self.study is not None:
            return self.study
        optuna = _optuna()
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            direction=self.direction,
            sampler=optuna.samplers.RandomSampler(seed=self.seed),
            load_if_exists=self.storage is not None,
        )
        previous = study.user_attrs.get(METRIC_KEY)
        if previous not in (None, self.metric):
            raise TunerError(
                f"Study {self.study_name} was run with metric {previous!r}, not {self.metric!r}"
            )
        self.study = study
        return study

    def set_info(self, info: Mapping[str, Any]) -> None:
        """Store descriptive key/value pairs on the study (dataset name, feature hash, ...)."""
        study = self.open()
        for key, value in info.items():
            study.set_user_attr(key, value)

    def own_trials(self) -> list[Any]:
        """Completed trials made by this study's sampler (warm-start copies excluded)."""
        trials = self.open().trials
        return [t for t in trials if _is_complete(t) and not t.user_attrs.get(WARM_START_KEY)]

    @property
    def n_warm_start(self) -> int:
        return sum(1 for t in self.open().trials if t.user_attrs.get(WARM_START_KEY))

    @property
    def n_stale_running(self) -> int:
        """Trials left RUNNING by an interrupted session; they are ignored."""
        return sum(1 for t in self.open().trials if t.state.name == "RUNNING")

    def warm_start_from(self, source_study_name: str) -> int:
        """Copy the completed trials of another study in ``storage`` once (flagged ``warm_start``).

        Used to start TPE from the history of a random study. Returns how many trials were copied
        (0 when this study already holds copies).
        """
        optuna = _optuna()
        study = self.open()
        try:
            source = optuna.load_study(study_name=source_study_name, storage=self.storage)
        except KeyError as exc:
            raise TunerError(
                f"No study {source_study_name} in storage; run the random study first"
            ) from exc
        if any(t.user_attrs.get(WARM_START_KEY) for t in study.trials):
            return 0
        copies = [
            optuna.trial.create_trial(
                params=t.params,
                distributions=t.distributions,
                value=t.value,
                user_attrs={**t.user_attrs, WARM_START_KEY: True},
                state=optuna.trial.TrialState.COMPLETE,
            )
            for t in source.trials
            if _is_complete(t)
        ]
        study.add_trials(copies)
        return len(copies)

    # ----------------------------------------------------------------- search
    def suggest(self, trial: Any) -> dict[str, Any]:
        """Draw one parameter set from ``space`` (in its declared order)."""
        params: dict[str, Any] = {}
        for name, (kind, low, high) in self.space.items():
            if kind == "int":
                params[name] = trial.suggest_int(name, int(low), int(high))
            elif kind == "log":
                params[name] = trial.suggest_float(name, low, high, log=True)
            else:
                params[name] = trial.suggest_float(name, low, high)
        return params

    def run(
        self,
        fit_fn: Callable[[dict[str, Any]], Any],
        score_fn: Callable[[Any], tuple[float, Mapping[str, Any]]],
        *,
        callback: Callable[[Any, Any], None] | None = None,
    ) -> pd.DataFrame:
        """Run the trials still missing and return every completed trial (see ``table``).

        ``fit_fn(params)`` fits a model; ``score_fn(model)`` returns ``(value, attrs)``. ``attrs``
        become trial columns next to ``fit_seconds``, which the tuner measures itself.
        """
        optuna = _optuna()
        study = self.open()
        study.set_user_attr(METRIC_KEY, self.metric)
        done = len(self.own_trials())
        self.n_new = max(0, self.n_trials - done)
        t_start = time.perf_counter()
        if self.n_new:
            offset = self.seed + done  # a resumed session must not replay its earlier draws
            study.sampler = (
                optuna.samplers.RandomSampler(seed=offset)
                if self.sampler == "random"
                else optuna.samplers.TPESampler(seed=offset, n_startup_trials=self.n_startup_trials)
            )

            def objective(trial: Any) -> float:
                params = self.suggest(trial)
                t_fit = time.perf_counter()
                model = fit_fn(params)
                fit_seconds = time.perf_counter() - t_fit
                value, attrs = score_fn(model)
                trial.set_user_attr(self.time_col, round(fit_seconds, 3))
                for key, attr in attrs.items():
                    trial.set_user_attr(key, attr)
                return float(value)

            study.optimize(
                objective,
                n_trials=self.n_new,
                callbacks=[callback] if callback else None,
                catch=(),
            )
        self.seconds = round(time.perf_counter() - t_start, 3)
        return self.table()

    def table(self) -> pd.DataFrame:
        """Completed trials, best first (ties: lower trial number), with a ``rank`` column.

        Columns: ``trial``, ``rank``, ``value``, the parameters, the ``attrs`` and ``warm_start``.
        """
        rows = []
        for trial in self.open().trials:
            if not _is_complete(trial):
                continue
            row = {"trial": trial.number, "value": trial.value}
            row.update(trial.params)
            row.update(trial.user_attrs)
            rows.append(row)
        if not rows:
            return pd.DataFrame()
        table = pd.DataFrame(rows)
        if WARM_START_KEY not in table:
            table[WARM_START_KEY] = False
        table[WARM_START_KEY] = table[WARM_START_KEY].fillna(False).astype(bool)
        table = table.sort_values(
            ["value", "trial"],
            ascending=[not self.higher_is_better, True],
            kind="mergesort",
            ignore_index=True,
        )
        table.insert(1, "rank", np.arange(1, len(table) + 1))
        return table

    # -------------------------------------------------------------- selection
    def select(self, table: pd.DataFrame) -> pd.DataFrame:
        """All trials ordered by score (ties: fewer trees), each with a ``status`` and ``reason``.

        * ``unstable``  : spread above ``instability_factor`` x the median spread;
        * ``duplicate`` : every parameter within ``rel_tol`` (relative) of an already kept trial;
        * ``kept``      : one of the top ``k`` remaining trials (``kept_rank`` 1..k);
        * ``beyond_k``  : not reached because ``k`` trials were already kept.
        Works on any trial table that has ``value``, ``std_col`` and ``complexity_col``.
        """
        if table.empty:
            return table.assign(status=pd.Series(dtype=str), reason=pd.Series(dtype=str))
        ordered = table.sort_values(
            ["value", self.complexity_col],
            ascending=[not self.higher_is_better, True],
            kind="mergesort",
        )
        status = pd.Series("beyond_k", index=ordered.index, dtype=object)
        reason = pd.Series("", index=ordered.index, dtype=object)
        kept_rank = pd.Series(pd.NA, index=ordered.index, dtype="Int64")

        std = ordered[self.std_col].astype("float64")
        median = std.median()
        unstable = pd.Series(False, index=ordered.index)
        if pd.notna(median) and median > 0:
            limit = self.instability_factor * median
            unstable = std > limit
            status[unstable] = "unstable"
            reason[unstable] = [f"spread {s:.4g} > {limit:.4g}" for s in std[unstable]]

        names = [n for n in self.space if n in ordered.columns]
        kept: list[Any] = []
        for index, row in ordered[~unstable].iterrows():
            if len(kept) == self.k:
                break
            twin = next(
                (
                    other
                    for other in kept
                    if all(
                        abs(float(row[n]) - float(ordered.at[other, n]))
                        <= self.rel_tol
                        * max(abs(float(row[n])), abs(float(ordered.at[other, n])), 1e-12)
                        for n in names
                    )
                ),
                None,
            )
            if twin is None:
                kept.append(index)
                status[index] = "kept"
                kept_rank[index] = len(kept)
            else:
                status[index] = "duplicate"
                reason[index] = f"close to trial {ordered.at[twin, 'trial']}" if "trial" in ordered else "duplicate"
        return ordered.assign(status=status, reason=reason, kept_rank=kept_rank)

    def pick(self, table: pd.DataFrame) -> pd.Series:
        """Simplest trial (smallest ``complexity_col``) within one standard error of the best.

        The standard error is the best trial's ``std_col`` / sqrt(``n_groups_col``); without spread
        information the best trial itself is returned.
        """
        if table.empty:
            raise TunerError("trial table is empty")
        ordered = table.sort_values("value", ascending=not self.higher_is_better, kind="mergesort")
        best = ordered.iloc[0]
        std, n = best.get(self.std_col), best.get(self.n_groups_col)
        if std is None or pd.isna(std) or not n:
            return best
        margin = float(std) / math.sqrt(float(n))
        if self.higher_is_better:
            close = ordered[ordered["value"] >= best["value"] - margin]
        else:
            close = ordered[ordered["value"] <= best["value"] + margin]
        keys = [c for c in (self.complexity_col, self.time_col) if c in close.columns]
        return close.sort_values(keys, kind="mergesort").iloc[0]

    def params_of(self, row: pd.Series) -> dict[str, Any]:
        """Parameters of one trial row, cast to ``int`` / ``float`` as declared in ``space``."""
        return {
            name: int(row[name]) if kind == "int" else float(row[name])
            for name, (kind, _, _) in self.space.items()
        }


# ======================================================================= metrics
def _precision_top(y: np.ndarray, p: np.ndarray, top_fraction: float) -> float:
    k = max(1, math.ceil(top_fraction * len(y)))
    return float(y[np.argsort(-p, kind="mergesort")[:k]].mean())


def binary_metrics(y: Any, p: Any, top_fraction: float = 0.1) -> dict[str, float]:
    """ROC-AUC, PR-AUC, log loss, Brier, Precision@top and Lift@top of scores ``p`` for labels ``y``.

    Undefined values (e.g. ROC-AUC with one class) are NaN.
    """
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        log_loss,
        roc_auc_score,
    )

    y = np.asarray(y, dtype="int64")
    p = np.asarray(p, dtype="float64")
    both = 0 < int(y.sum()) < len(y)
    precision = _precision_top(y, p, top_fraction)
    base = float(y.mean())
    return {
        "roc_auc": float(roc_auc_score(y, p)) if both else math.nan,
        "pr_auc": float(average_precision_score(y, p)) if y.any() else math.nan,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "precision_top": precision,
        "lift_top": precision / base if base > 0 else math.nan,
    }


def _finite(value: float) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None


# ================================================================ booster helpers
def _import(name: str) -> Any:
    try:
        return __import__(name)
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise TunerError(f"{name} is required: pip install {name}") from exc


def _prepare(x: pd.DataFrame, model: str) -> tuple[pd.DataFrame, list[str]]:
    """Booster-ready copy of ``x``: text/bool columns become categoricals / ints."""
    out = x.copy()
    for col in out.columns:
        if pd.api.types.is_bool_dtype(out[col]):
            out[col] = out[col].astype("int8")
        elif pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].astype("category")
    cats = [c for c in out.columns if isinstance(out[c].dtype, pd.CategoricalDtype)]
    if model == "catboost":
        for col in cats:
            out[col] = out[col].astype("object").where(out[col].notna(), "__missing__").astype(str)
    return out, cats


def _group_ids(val: pd.DataFrame, group_col: str | None, n_groups: int, seed: int) -> np.ndarray:
    if group_col is not None:
        return val[group_col].to_numpy()
    order = np.random.default_rng(seed).permutation(len(val))
    ids = np.empty(len(val), dtype="int64")
    ids[order] = np.arange(len(val)) % n_groups
    return ids


def make_booster_fns(
    train: pd.DataFrame,
    val: pd.DataFrame,
    *,
    target_col: str,
    model: str,
    metric: str = "roc_auc",
    feature_cols: Sequence[str] | None = None,
    exclude_cols: Sequence[str] = (),
    group_col: str | None = None,
    n_groups: int = 5,
    top_fraction: float = 0.1,
    n_estimators: int = 2000,
    early_stopping_rounds: int = 50,
    device: str = "cpu",
    n_jobs: int = 1,
    seed: int = 42,
) -> tuple[Callable[[dict[str, Any]], Any], Callable[[Any], tuple[float, dict[str, Any]]]]:
    """``(fit_fn, score_fn)`` for ``StableTuner`` from plain ``train`` / ``val`` DataFrames.

    * ``fit_fn(params)`` fits ``model`` ("lightgbm", "xgboost" or "catboost") on ``train`` with
      ``params`` on top of the fixed settings, early-stopping on ``val``.
    * ``score_fn(fitted)`` returns ``(val metric, attrs)``; ``attrs`` holds ``best_iteration``,
      ``score_std`` / ``n_groups`` (spread of ``metric`` across the groups of ``val``) and
      ``val_<name>`` for every metric of ``binary_metrics``.

    Groups are the values of ``group_col`` (e.g. a time period) or, without it, ``n_groups``
    random parts of ``val``. Features are ``feature_cols`` or every column except the target,
    ``group_col`` and ``exclude_cols``. Text and bool columns are handled as categoricals / ints.
    """
    if model not in BOOSTERS:
        raise TunerError(f"model must be one of {BOOSTERS}")
    if metric not in HIGHER_IS_BETTER:
        raise TunerError(f"metric must be one of {tuple(HIGHER_IS_BETTER)}")
    if device not in DEVICES:
        raise TunerError(f"device must be one of {DEVICES}")
    if n_groups < 2:
        raise TunerError("n_groups must be >= 2")
    for name, frame in (("train", train), ("val", val)):
        if frame.empty:
            raise TunerError(f"{name} is empty")
        if target_col not in frame.columns:
            raise TunerError(f"{name} has no column {target_col!r}")
        if not frame[target_col].isin((0, 1)).all():
            raise TunerError(f"{name}[{target_col!r}] must only hold 0 and 1")
        if frame[target_col].nunique() < 2:
            raise TunerError(f"{name} needs both classes")
    if group_col is not None and group_col not in val.columns:
        raise TunerError(f"val has no column {group_col!r}")

    skip = {target_col, *exclude_cols} | ({group_col} if group_col else set())
    features = list(feature_cols) if feature_cols is not None else [c for c in train.columns if c not in skip]
    missing = [c for c in features if c not in train.columns or c not in val.columns]
    if not features or missing:
        raise TunerError(f"feature columns missing from train/val: {missing or 'none selected'}")

    x_train, cats = _prepare(train[features], model)
    x_val, _ = _prepare(val[features], model)
    y_train = train[target_col].to_numpy(dtype="int64")
    y_val = val[target_col].to_numpy(dtype="int64")
    groups = _group_ids(val, group_col, n_groups, seed)
    gpu = device == "gpu"

    def fit_fn(params: dict[str, Any]) -> Any:
        if model == "lightgbm":
            lgb = _import("lightgbm")
            clf = lgb.LGBMClassifier(
                n_estimators=n_estimators, subsample_freq=1, random_state=seed, n_jobs=n_jobs,
                deterministic=True, verbose=-1, device_type="gpu" if gpu else "cpu", **params,
            )
            clf.fit(x_train, y_train, eval_X=x_val, eval_y=y_val, eval_metric="binary_logloss",
                    callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
            clf.tuner_best_iteration = int(clf.best_iteration_ or n_estimators)
        elif model == "xgboost":
            xgb = _import("xgboost")
            clf = xgb.XGBClassifier(
                n_estimators=n_estimators, random_state=seed, n_jobs=n_jobs, tree_method="hist",
                enable_categorical=True, eval_metric="logloss", device="cuda" if gpu else "cpu",
                early_stopping_rounds=early_stopping_rounds, verbosity=0, **params,
            )
            clf.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
            clf.tuner_best_iteration = int(clf.best_iteration) + 1
        else:
            cb = _import("catboost")
            clf = cb.CatBoostClassifier(
                iterations=n_estimators, random_seed=seed, thread_count=n_jobs,
                loss_function="Logloss", od_type="Iter", od_wait=early_stopping_rounds,
                use_best_model=True, cat_features=cats, allow_writing_files=False, verbose=False,
                task_type="GPU" if gpu else "CPU", **params,
            )
            clf.fit(x_train, y_train, eval_set=(x_val, y_val))
            clf.tuner_best_iteration = int(clf.get_best_iteration()) + 1
        return clf

    def predict(clf: Any) -> np.ndarray:
        if model == "lightgbm":
            return clf.predict_proba(x_val, num_iteration=clf.tuner_best_iteration)[:, 1]
        if model == "xgboost":
            return clf.predict_proba(x_val, iteration_range=(0, clf.tuner_best_iteration))[:, 1]
        return clf.predict_proba(x_val)[:, 1]

    def score_fn(clf: Any) -> tuple[float, dict[str, Any]]:
        p = predict(clf)
        overall = binary_metrics(y_val, p, top_fraction)
        per_group = [
            binary_metrics(y_val[groups == g], p[groups == g], top_fraction)[metric]
            for g in pd.unique(groups)
        ]
        per_group = [v for v in per_group if not math.isnan(v)]
        attrs: dict[str, Any] = {
            "best_iteration": clf.tuner_best_iteration,
            "n_groups": len(per_group),
            "score_std": _finite(float(np.std(per_group, ddof=1))) if len(per_group) > 1 else None,
        }
        attrs.update({f"val_{name}": _finite(value) for name, value in overall.items()})
        return overall[metric], attrs

    return fit_fn, score_fn
