from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from neer_match import similarity_map as _sim
from neer_match.similarity_map import SimilarityMap
from neer_match_utilities.custom_similarities import CustomSimilarities
# Monkey-patch once, globally. Saved models were trained on the rescaled fuzz
# similarities, so predicting with a loaded one must not depend on the caller
# remembering to call CustomSimilarities() first.
CustomSimilarities()
from neer_match_utilities.similarity_features import SimilarityFeatures
from neer_match_utilities.blocking import candidate_pairs
from neer_match_utilities.thresholds import check_tuning, tune_threshold as _tune_threshold
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from scipy import stats
from scipy.linalg import qr
from scipy.special import expit
from sklearn.base import ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)

import warnings


@contextmanager
def _numerical_warnings_silenced():
    """
    Silence what fitting and scoring the statsmodels baselines routinely emits:
    ConvergenceWarning from the regularized fallback, and RuntimeWarning for
    overflow and division in the likelihood.

    These filters used to be set at import, which silenced every RuntimeWarning
    in the caller's own code as well. They now apply only within the methods
    decorated with this.
    """
    with warnings.catch_warnings(), np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def classification_metrics(y_true: np.ndarray, y_hat: np.ndarray) -> dict:
    """
    Confusion counts and scores of binary predictions.

    Shared by the baseline models' ``evaluate`` and by
    :class:`~neer_match_utilities.baseline_training.BaselineTrainingPipe`, which
    collects the predictions block by block rather than from one frame.

    Returns a dict:

    - TP, FP, TN, FN (integers)
    - Accuracy, Recall, Precision, F1, MCC (floats)
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()

    acc = accuracy_score(y_true, y_hat)
    prec = precision_score(y_true, y_hat, zero_division=0)
    rec = recall_score(y_true, y_hat, zero_division=0)
    f1 = f1_score(y_true, y_hat, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_hat) if tp + fp + tn + fn > 0 else 0.0

    return {
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "Accuracy": float(acc),
        "Recall": float(rec),
        "Precision": float(prec),
        "F1": float(f1),
        "MCC": float(mcc),
    }


def best_threshold_from_proba(
    y_true: np.ndarray,
    proba: np.ndarray,
    metric: str = "mcc",
    thresholds: np.ndarray | None = None,
    *,
    beta: float = 1.0,
    min_precision: float | None = None,
    min_recall: float | None = None,
) -> tuple[float, dict]:
    """
    The threshold that maximises ``metric`` on predicted probabilities, for any
    baseline model, with :func:`classification_metrics` at it.

    ``metric``, ``beta``, ``min_precision`` and ``min_recall`` are those of
    :func:`~neer_match_utilities.thresholds.tune_threshold`: 'mcc', 'f1',
    'fbeta' (``beta`` below 1 favours precision, above 1 recall), 'precision'
    (needs ``min_recall``) or 'recall' (needs ``min_precision``). 'mcc' and
    'f1' without a floor are computed as up to version 1.2.16, so that
    thresholds tuned before are found again. The thresholds tried are 0.01 to
    0.99 in steps of 0.01 unless given; of equally good ones the lowest wins.
    """
    metric = metric.lower()
    check_tuning(metric, beta, min_precision, min_recall)
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba)
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    if metric in ("mcc", "f1") and min_precision is None and min_recall is None:
        best_t, best_score, best_stats = 0.5, -np.inf, None
        for t in thresholds:
            y_hat = (proba >= t).astype(int)
            if metric == "f1":
                score = f1_score(y_true, y_hat, zero_division=0)
            else:
                score = matthews_corrcoef(y_true, y_hat)
            if score > best_score:
                best_score = score
                best_t = float(t)
                best_stats = classification_metrics(y_true, y_hat)
        return best_t, best_stats

    best_t, _ = _tune_threshold(
        y_true, proba, metric, thresholds,
        beta=beta, min_precision=min_precision, min_recall=min_recall,
    )
    return best_t, classification_metrics(y_true, (proba >= best_t).astype(int))


def _linearly_independent(X: pd.DataFrame) -> list[str]:
    """
    The columns of ``X`` that are not linear combinations of the others and an intercept.

    Similarity features can depend on each other exactly. On one-word values,
    ``token_sort_ratio`` and ``token_set_ratio`` are the same number, and on initials
    every string similarity only tells whether two values are equal. With such columns
    the matrix that statsmodels inverts is singular, and whether a fit fails then
    depends on rounding. A dependent column carries nothing that the columns it is
    made of do not, so dropping it leaves the fitted probabilities unchanged.

    The columns are centered, so that combinations involving the intercept are found
    too, and scaled to unit length. In a QR decomposition taken in column order, a
    column's diagonal entry of R is the length of what it adds to the columns before
    it; columns that add no more than rounding error are dropped. Of columns that
    depend on each other, the first is therefore kept, and columns that differ from
    a combination of others in even a few rows are kept as well. ``X`` must not
    contain constant columns. The kept columns keep their order.
    """
    n_rows, n_columns = X.shape
    if n_columns < 2 or n_rows <= n_columns:
        return list(X.columns)  # too few rows to tell; leave it to statsmodels

    A = X.to_numpy(dtype=float)
    if not np.isfinite(A).all():
        return list(X.columns)  # leave missing values for statsmodels to report

    A = A - A.mean(axis=0)
    A /= np.linalg.norm(A, axis=0)

    # mode="raw" keeps Q in compact form, so no second matrix of A's size is built
    _, R = qr(A, mode="raw", overwrite_a=True, check_finite=False)
    added = np.abs(np.diag(R))
    tolerance = n_rows * np.finfo(float).eps  # the columns have unit length

    return [X.columns[i] for i in np.flatnonzero(added > tolerance)]


def _drop_dependent_columns(X: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """``X`` without the columns :func:`_linearly_independent` finds dependent, reported."""
    independent = _linearly_independent(X)
    if len(independent) < X.shape[1]:
        dropped = [c for c in X.columns if c not in set(independent)]
        print(
            f"[{model_name}] Dropped {len(dropped)} feature(s) that are linear "
            f"combinations of others: {dropped}"
        )
        X = X[independent]
    return X


class SuggestMixin:
    """
    Adds a NeerMatch-like .suggest(left, right, count, verbose) API to baseline models.

    Requires:

    - self.predict_proba(df_pairs) implemented
    - self.similarity_map set to a SimilarityMap (or dict) describing features to compute
    """

    similarity_map: SimilarityMap | dict | None = None  # dynamically attached by loader

    def _resolve_threshold(self, threshold: float | None) -> float:
        """
        The threshold ``evaluate`` applies: the one passed, else the one tuned
        and saved with the model (``best_threshold_``), else 0.5.
        """
        if threshold is not None:
            return float(threshold)
        tuned = getattr(self, "best_threshold_", None)
        return 0.5 if tuned is None else float(tuned)

    def suggest(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        *,
        count: int = 10,
        verbose: int = 0,
        left_id_col: str | None = None,
        right_id_col: str | None = None,
        pairs_per_chunk: int = 250_000,
        blocking=None,
    ) -> pd.DataFrame:
        """
        Return top-k candidate matches per left record (like neer_match DL models).

        Output columns:
          - left: integer row index into `left` (0..len(left)-1)
          - right: integer row index into `right` (0..len(right)-1)
          - prediction: match probability

        Pairs are scored in blocks of whole left rows, at most ``pairs_per_chunk``
        pairs (but at least one left row) at a time, so memory does not grow with
        ``len(left) * len(right)``. The result does not depend on the block size,
        up to floating-point rounding of the probabilities.

        With ``blocking`` (see :mod:`neer_match_utilities.blocking`), only the
        candidate pairs are scored, and the top-k come from them; a left record
        without candidates gets no suggestion.
        """
        if self.similarity_map is None:
            raise ValueError(
                "Baseline model has no similarity_map attached. "
                "Load it via ModelBaseline.load(...) or pass similarity_map when saving."
            )

        # normalize similarity map to SimilarityMap object
        smap = self.similarity_map
        if isinstance(smap, dict):
            smap = SimilarityMap(smap)
        elif not isinstance(smap, SimilarityMap):
            raise TypeError("similarity_map must be a dict or SimilarityMap")

        # We want neer_match-like indices: 0..n-1
        left_tmp = left.reset_index(drop=True).copy()
        right_tmp = right.reset_index(drop=True).copy()

        # pick ID cols (internal)
        # If user provides real IDs, keep them; otherwise use row index ids.
        if left_id_col is None:
            left_tmp["_row_id"] = np.arange(len(left_tmp), dtype=int)
            left_id_col = "_row_id"
        if right_id_col is None:
            right_tmp["_row_id"] = np.arange(len(right_tmp), dtype=int)
            right_id_col = "_row_id"

        feats = SimilarityFeatures(similarity_map=smap)

        empty_matches = pd.DataFrame({"left": [], "right": []})

        pairs = feats.pairs(
            left=left_tmp,
            right=right_tmp,
            matches=empty_matches,
            left_id_col=left_id_col,
            right_id_col=right_id_col,
            match_col="match",
            matches_id_left="left",
            matches_id_right="right",
            matches_are_indices=False,
            candidates=candidate_pairs(left_tmp, right_tmp, blocking),
        )

        # Identify the output ID columns produced by SimilarityFeatures
        # It may suffix _left/_right if names collide.
        if left_id_col == right_id_col:
            out_left = f"{left_id_col}_left"
            out_right = f"{right_id_col}_right"
        else:
            out_left = left_id_col
            out_right = right_id_col

        def top_k(out):
            # Top-k per left. The sort is stable, so ties keep the pair order.
            out = out.sort_values(["left", "prediction"], ascending=[True, False])
            return out.groupby("left", as_index=False).head(count)

        # Keep each block's top-k only. The top-k of all pairs is among them, and
        # repeating the selection over the kept rows finds it, ties included.
        kept = []
        for df_pairs in pairs.chunks(pairs_per_chunk):
            if len(df_pairs) == 0:
                continue
            df_pairs["prediction"] = self.predict_proba(df_pairs)
            kept.append(top_k(
                df_pairs[[out_left, out_right, "prediction"]].rename(
                    columns={out_left: "left", out_right: "right"}
                )
            ))

        if not kept:  # the blocking left no candidate pair
            return pd.DataFrame({"left": [], "right": [], "prediction": []})
        out = top_k(pd.concat(kept)).reset_index(drop=True)

        if verbose:
            print(f"[baseline.suggest] left={len(left_tmp)} right={len(right_tmp)} pairs={len(pairs)}")

        return out


class StatsmodelsInferenceMixin:
    """
    Keeps a fitted model usable without its statsmodels ``Results`` object.

    Two problems motivate this. First, a ``Results`` object holds a reference to its ``Model``,
    and thereby to ``endog`` / ``exog`` -- the full training data. Pickling it stores the entire
    design matrix, which in entity matching is the complete left x right cross join. Second, a
    pickled ``Results`` contains pandas objects (``params`` is a Series, ``normalized_cov_params``
    a DataFrame), and pandas pickles are not portable across pandas versions -- an archive
    written under one version can be unreadable under another.

    :meth:`capture_inference` therefore extracts everything needed for later use -- the
    coefficient vector, the parameter names and the regression table -- into plain Python and
    numpy types. :meth:`neer_match_utilities.baseline_io.ModelBaseline` stores those in
    ``meta.pkl``, and a model reconstructed from them alone can still predict, score and report
    its summary. The statsmodels pickle is then an optional extra rather than a dependency.

    ``predict_proba`` still delegates to the ``Results`` object whenever one is present, so
    behavior is unchanged for freshly fitted models and for archives that load cleanly. The
    pandas-free path engages only when the result is unavailable.
    """

    summary_text_: str | None = None
    coef_table_: pd.DataFrame | None = None
    params_: np.ndarray | None = None
    param_names_: list[str] | None = None

    def _check_fitted(self):
        if self.result is None and self.params_ is None:
            raise RuntimeError(
                f"{type(self).__name__} is not fitted yet. Call `fit()` first."
            )

    # The threshold tuned by `best_threshold` or by BaselineTrainingPipe
    # (tune_threshold="all"); None if none was tuned. Saved with the model.
    best_threshold_: float | None = None

    def best_threshold(
        self,
        df_val: pd.DataFrame,
        match_col: str = "match",
        feature_prefix: str = "col_",
        metric: str = "mcc",
        thresholds: np.ndarray | None = None,
        store_threshold: bool = True,
        *,
        beta: float = 1.0,
        min_precision: float | None = None,
        min_recall: float | None = None,
    ) -> tuple[float, dict]:
        r"""
        Find the classification threshold that maximizes a metric on validation data.

        Parameters
        ----------
        df_val : pd.DataFrame
            Validation DataFrame produced by SimilarityFeatures.pairwise_similarity_dataframe().
        match_col : str, default "match"
            Target column.
        feature_prefix : str, default "col\_"
            Feature column prefix.
        metric : {"mcc","f1","fbeta","precision","recall"}, default "mcc"
            Metric to maximize (see :func:`best_threshold_from_proba`).
        thresholds : np.ndarray or None
            Threshold grid. If None, uses np.linspace(0.01, 0.99, 99).
        store_threshold : bool, default True
            If True, also store the chosen threshold on the model as
            ``best_threshold_``: ``evaluate`` then applies it unless another is
            passed, and ``ModelBaseline.save`` saves it with the model.
        beta : float, default 1.0
            Weight of recall against precision for ``metric="fbeta"``.
        min_precision, min_recall : float or None
            Only thresholds that reach them are considered. ``metric="recall"``
            needs ``min_precision`` and ``metric="precision"`` ``min_recall``.

        Returns
        -------
        best_t : float
            Threshold achieving the best metric on df_val.
        best_stats : dict
            Evaluation dict (TP/FP/TN/FN/Accuracy/Recall/Precision/F1/MCC) at best_t.
        """
        self._check_fitted()
        y_true = df_val[match_col].to_numpy().astype(int)
        proba = self.predict_proba(df_val, feature_prefix=feature_prefix)
        best_t, best_stats = best_threshold_from_proba(
            y_true, proba, metric=metric, thresholds=thresholds,
            beta=beta, min_precision=min_precision, min_recall=min_recall,
        )
        if store_threshold:
            self.best_threshold_ = best_t
        return best_t, best_stats

    def _reset_captured(self) -> None:
        """Discard artifacts of a previous fit, so a refit cannot be saved with stale ones."""
        self.params_ = None
        self.param_names_ = None
        self.coef_table_ = None
        self.summary_text_ = None

    @staticmethod
    def _link(z: np.ndarray) -> np.ndarray:
        """Map the linear predictor to a probability. Implemented per model."""
        raise NotImplementedError

    def _exog_names(self) -> list[str]:
        names = getattr(self.result.params, "index", None)
        if names is None:
            names = getattr(self.result.model, "exog_names", [])
        return [str(n) for n in names]

    def _build_coef_table(self) -> pd.DataFrame:
        res = self.result
        ci = np.asarray(res.conf_int(), dtype=float)
        return pd.DataFrame(
            {
                "coef": np.asarray(res.params, dtype=float),
                "std_err": np.asarray(res.bse, dtype=float),
                "z": np.asarray(res.tvalues, dtype=float),
                "p_value": np.asarray(res.pvalues, dtype=float),
                "ci_lower": ci[:, 0],
                "ci_upper": ci[:, 1],
            },
            index=self._exog_names(),
        )

    @_numerical_warnings_silenced()
    def capture_inference(self) -> None:
        """
        Extract the fitted model into plain types, while the training data is still attached.

        Stores the coefficient vector, the parameter names and the regression table. These are
        what :class:`~neer_match_utilities.baseline_io.ModelBaseline` writes to ``meta.pkl``,
        and what a reloaded model falls back on when the statsmodels pickle is unavailable.
        """
        if self.params_ is not None:
            return
        if self.result is None:
            raise RuntimeError(
                f"{type(self).__name__} is not fitted yet. Call `fit()` first."
            )

        self.param_names_ = self._exog_names()
        self.params_ = np.asarray(self.result.params, dtype=float)

        try:
            self.coef_table_ = self._build_coef_table()
        except Exception as exc:
            warnings.warn(f"Could not capture the coefficient table before saving: {exc}")

        try:
            self.summary_text_ = str(self.result.summary())
        except Exception:
            # Penalized fits cannot always render a summary. The coefficient
            # table captured above is the durable artifact in that case.
            self.summary_text_ = None

    def _linear_predictor(self, df: pd.DataFrame) -> np.ndarray:
        """
        Build the design matrix in *coefficient order* and return ``X @ params``.

        Columns are selected by the stored parameter names rather than by re-deriving them
        from ``feature_cols``, so the column order cannot drift out of step with the
        coefficients.
        """
        if self.params_ is None or not self.param_names_:
            raise RuntimeError(
                f"{type(self).__name__} has neither a statsmodels result nor stored "
                "coefficients; it cannot predict."
            )

        missing = [n for n in self.param_names_ if n != "const" and n not in df.columns]
        if missing:
            raise KeyError(
                f"Input is missing {len(missing)} feature column(s) required by the model, "
                f"e.g. {missing[:3]}"
            )

        columns = [
            np.ones(len(df), dtype=float)
            if name == "const"
            else df[name].to_numpy(dtype=float)
            for name in self.param_names_
        ]
        return np.column_stack(columns) @ self.params_

    @_numerical_warnings_silenced()
    def predict_proba(
        self,
        df: pd.DataFrame,
        feature_prefix: str = "col_",
    ) -> np.ndarray:
        """
        Predict match probabilities.

        Delegates to the statsmodels result when one is present. Otherwise applies the model's
        link function to the linear predictor built from the stored coefficients, which gives
        the same answer without requiring the pickled result.
        """
        self._check_fitted()

        if self.result is not None:
            # An empty feature_cols means one of two things. A model whose training
            # data had no feature that varies has only its intercept: it uses no
            # column. A model loaded from an archive that did not store
            # feature_cols has more coefficients, and takes the frame's feature
            # columns. Taking them for the former too gave the design matrix more
            # columns than the model has coefficients.
            feature_cols = self.feature_cols
            if not feature_cols and np.size(self.result.params) > 1:
                feature_cols = sorted(c for c in df.columns if c.startswith(feature_prefix))
            X_sm = sm.add_constant(df[feature_cols], has_constant="add")
            return np.asarray(self.result.predict(X_sm))

        return np.asarray(self._link(self._linear_predictor(df)), dtype=float)

    @_numerical_warnings_silenced()
    def coefficients(self) -> pd.DataFrame:
        """Coefficients, standard errors, z-statistics, p-values and confidence intervals."""
        self._check_fitted()

        if self.coef_table_ is not None:
            return self.coef_table_.copy()
        if self.result is not None:
            return self._build_coef_table()

        # Coefficients recovered without their standard errors (e.g. by the archive
        # migration tool). Report what is known rather than failing.
        return pd.DataFrame({"coef": self.params_}, index=self.param_names_)

    @_numerical_warnings_silenced()
    def summary(self):
        """
        The regression table.

        Returns the live statsmodels ``Summary`` while the result still carries its data, and
        the summary captured at save time once it does not.
        """
        self._check_fitted()

        if self.result is not None:
            try:
                return self.result.summary()
            except Exception:
                pass  # data was stripped; fall through to the captured artifacts

        if self.summary_text_ is not None:
            return self.summary_text_
        return self.coefficients()


@dataclass
class LogitMatchingModel(SuggestMixin, StatsmodelsInferenceMixin):
    """
    Logistic regression baseline on similarity features using statsmodels.

    This class is designed as an alternative to the DL/NS models in `neer_match`,
    using statsmodels' Logit on top of the similarity features produced by
    `SimilarityFeatures`.

    It supports:
    - evaluation with TP, FP, TN, FN, Accuracy, Recall, Precision, F1, MCC,
    - full inference via `summary()`.
    """

    result: sm.discrete.discrete_model.BinaryResultsWrapper | None = field(
        default=None, init=False
    )
    feature_cols: list[str] = field(default_factory=list, init=False)

    @_numerical_warnings_silenced()
    def fit(
        self,
        df: pd.DataFrame,
        match_col: str = "match",
        feature_prefix: str = "col_",
    ) -> "LogitMatchingModel":
        r"""
        Fit logistic regression on a pairwise similarity DataFrame.

        Constant features, and features that are linear combinations of others,
        are left out of the fit (the latter with a printed note). Neither adds
        information, and both would make the matrix statsmodels inverts singular.
        ``feature_cols`` lists the features the model uses. If no feature varies,
        it is empty and the model has only its intercept: it gives every pair
        the same probability, about the share of matches in ``df``.

        Parameters
        ----------
        df : pd.DataFrame
            (Possibly subsampled) DataFrame produced by
            SimilarityFeatures.pairwise_similarity_dataframe().
        match_col : str, default "match"
            Name of the binary target column.
        feature_prefix : str, default "col\_"
            Prefix of feature columns (similarity features).
        """
        if match_col not in df.columns:
            raise KeyError(f"Match column '{match_col}' not found in df.columns")

        self._reset_captured()

        # 1. Select feature columns
        feature_cols = sorted([c for c in df.columns if c.startswith(feature_prefix)])
        X = df[feature_cols]
        y = df[match_col].to_numpy().astype(int)

        # 2. Drop constant (zero-variance) columns – they cause singularities and add no info
        std = X.std(ddof=0)
        nonconstant_cols = std[std > 0].index.tolist()
        if len(nonconstant_cols) < len(feature_cols):
            # Optional: you could log / print which columns were dropped
            # dropped = sorted(set(feature_cols) - set(nonconstant_cols))
            # print(f"Dropping constant features: {dropped}")
            X = X[nonconstant_cols]
            feature_cols = nonconstant_cols

        # 3. Drop columns that are linear combinations of others: they make the
        #    Hessian singular and add no information
        X = _drop_dependent_columns(X, "LogitMatchingModel")
        feature_cols = list(X.columns)
        if not feature_cols:
            print(
                "[LogitMatchingModel] No feature varies in the training data; the model "
                "has only its intercept and gives every pair the same probability."
            )

        self.feature_cols = feature_cols

        # 4. Add constant for intercept term
        X_sm = sm.add_constant(X, has_constant="add")

        # 5. Fit classical MLE logit, with regularized fallback
        model = sm.Logit(y, X_sm)

        try:
            # Try unpenalized MLE first
            self.result = model.fit(disp=0)
        except np.linalg.LinAlgError:
            # If Hessian is singular (separation / collinearity), try progressively stronger regularization
            for alpha in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
                try:
                    self.result = model.fit_regularized(
                        alpha=alpha,
                        L1_wt=0.0,    # 0 → pure L2 (ridge)
                        maxiter=1000,
                        disp=0
                    )
                    if self.result is not None:
                        print(f"[LogitMatchingModel] Used regularization alpha={alpha} due to singular matrix")
                        break
                except (np.linalg.LinAlgError, ValueError):
                    continue
            else:
                raise RuntimeError(
                    "Could not fit logit model even with strong regularization. Possible causes:\n"
                    "  - Perfect separation: One or more features perfectly predict matches\n"
                    "  - Multicollinearity: Features are linear combinations of each other\n"
                    "Try: (1) More aggressive feature selection, (2) Remove problematic features, "
                    "(3) Increase training data size"
                )

        return self

    @staticmethod
    def _link(z: np.ndarray) -> np.ndarray:
        """Logistic CDF, matching ``sm.Logit.predict``."""
        return expit(z)

    def evaluate(
        self,
        df: pd.DataFrame,
        match_col: str = "match",
        feature_prefix: str = "col_",
        threshold: float | None = None,
    ) -> dict:
        if match_col not in df.columns:
            raise KeyError(f"Match column '{match_col}' not found in DataFrame.")

        self._check_fitted()

        y_true = df[match_col].to_numpy().astype(int)
        proba = self.predict_proba(df, feature_prefix=feature_prefix)
        y_hat = (proba >= self._resolve_threshold(threshold)).astype(int)

        return classification_metrics(y_true, y_hat)


@dataclass
class ProbitMatchingModel(SuggestMixin, StatsmodelsInferenceMixin):
    """
    Probit regression baseline on similarity features using statsmodels.

    Same interface as LogitMatchingModel, but using a normal CDF link.
    """

    result: sm.discrete.discrete_model.BinaryResultsWrapper | None = field(
        default=None, init=False
    )
    feature_cols: list[str] = field(default_factory=list, init=False)

    @_numerical_warnings_silenced()
    def fit(
        self,
        df: pd.DataFrame,
        match_col: str = "match",
        feature_prefix: str = "col_",
    ) -> "ProbitMatchingModel":
        r"""
        Fit probit regression on a pairwise similarity DataFrame.

        Constant features, and features that are linear combinations of others,
        are left out of the fit (the latter with a printed note). Neither adds
        information, and both would make the matrix statsmodels inverts singular.
        ``feature_cols`` lists the features the model uses. If no feature varies,
        it is empty and the model has only its intercept: it gives every pair
        the same probability, about the share of matches in ``df``.

        Parameters
        ----------
        df : pd.DataFrame
            (Possibly subsampled) DataFrame produced by
            SimilarityFeatures.pairwise_similarity_dataframe().
        match_col : str, default "match"
            Name of the binary target column.
        feature_prefix : str, default "col\_"
            Prefix of feature columns (similarity features).
        """
        if match_col not in df.columns:
            raise KeyError(f"Match column '{match_col}' not found in df.columns")

        self._reset_captured()

        # 1. Select feature columns
        feature_cols = sorted([c for c in df.columns if c.startswith(feature_prefix)])
        X = df[feature_cols]
        y = df[match_col].to_numpy().astype(int)

        # 2. Drop constant (zero-variance) columns
        std = X.std(ddof=0)
        nonconstant_cols = std[std > 0].index.tolist()
        if len(nonconstant_cols) < len(feature_cols):
            X = X[nonconstant_cols]
            feature_cols = nonconstant_cols

        # 3. Drop columns that are linear combinations of others: they make the
        #    Hessian singular and add no information
        X = _drop_dependent_columns(X, "ProbitMatchingModel")
        feature_cols = list(X.columns)
        if not feature_cols:
            print(
                "[ProbitMatchingModel] No feature varies in the training data; the model "
                "has only its intercept and gives every pair the same probability."
            )

        self.feature_cols = feature_cols

        # 4. Add constant for intercept term
        X_sm = sm.add_constant(X, has_constant="add")

        # 5. Probit with ridge regularization (helps with separation)
        model = sm.Probit(y, X_sm)

        # Try progressively stronger regularization until fitting succeeds
        for alpha in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]:
            try:
                self.result = model.fit_regularized(
                    alpha=alpha,
                    L1_wt=0.0,    # 0 → pure L2 (ridge)
                    maxiter=1000,
                    disp=0
                )
                if self.result is not None:
                    if alpha > 1e-4:  # Only print if we needed stronger regularization
                        print(f"[ProbitMatchingModel] Used regularization alpha={alpha} due to singular matrix")
                    break
            except (np.linalg.LinAlgError, ValueError):
                continue
        else:
            raise RuntimeError(
                "Could not fit probit model even with strong regularization. Possible causes:\n"
                "  - Perfect separation: One or more features perfectly predict matches\n"
                "  - Multicollinearity: Features are linear combinations of each other\n"
                "Try: (1) More aggressive feature selection, (2) Remove problematic features, "
                "(3) Increase training data size"
            )

        return self

    @staticmethod
    def _link(z: np.ndarray) -> np.ndarray:
        """Standard normal CDF, matching ``sm.Probit.predict``."""
        return stats.norm.cdf(z)

    def evaluate(
        self,
        df: pd.DataFrame,
        match_col: str = "match",
        feature_prefix: str = "col_",
        threshold: float | None = None,
    ) -> dict:
        if match_col not in df.columns:
            raise KeyError(f"Match column '{match_col}' not found in DataFrame.")

        self._check_fitted()

        y_true = df[match_col].to_numpy().astype(int)
        proba = self.predict_proba(df, feature_prefix=feature_prefix)
        y_hat = (proba >= self._resolve_threshold(threshold)).astype(int)

        return classification_metrics(y_true, y_hat)


@dataclass
class GradientBoostingModel(SuggestMixin):
    """
    Gradient boosting baseline on similarity features using scikit-learn.

    Designed as an alternative to the DL/NS models in `neer_match`, using
    scikit-learn's HistGradientBoostingClassifier on top of similarity features
    produced by `SimilarityFeatures`.

    It supports:
    - evaluation with TP, FP, TN, FN, Accuracy, Recall, Precision, F1, MCC,
    - a simple `summary()` reporting feature importances, where the classifier
      has them.

    Notes
    -----
    - Unlike Logit/Probit, this model has no statistical inference (SE/p-values).
    - Works well with nonlinearities and interactions in similarity features.
    - Up to version 1.2.5 the default was GradientBoostingClassifier, with the
      same 300 rounds, learning rate and depth. Its Newton step for a leaf
      divides by the sum of p(1 - p) over the pairs in it. With matches as rare
      as among all record pairs, the probabilities soon come close to 0 or 1,
      and where matches and non-matches with the same similarities share a
      leaf, that sum is close to zero: the leaf values, and the training loss,
      grow without bound (to 1e+79 in tests on real data), and the predictions
      collapse to 0 and 1. HistGradientBoostingClassifier does not split where
      a leaf's hessian sum would fall below ``min_hessian_to_split``, and is
      tens of times faster. Pass ``model=GradientBoostingClassifier(...)`` for
      the earlier classifier; models saved with it still load.
    - Its ``l2_regularization`` of 1 (version 1.2.7; 0 in 1.2.6) adds 1 to the
      hessian sum each leaf value is divided by, as XGBoost's default
      ``lambda`` does. Without it, leaves just above ``min_hessian_to_split``
      still took huge steps on some splits, so that the training loss rose
      again after a hundred rounds and the fit ended worse than it had been
      (training F1 0.21 where 0.99 with it).
    """

    model: ClassifierMixin = field(
        default_factory=lambda: HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_depth=3,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )
    )

    feature_cols: list[str] = field(default_factory=list, init=False)
    best_threshold_: float | None = field(default=None, init=False)

    def fit(
        self,
        df: pd.DataFrame,
        match_col: str = "match",
        feature_prefix: str = "col_",
        use_class_weight: bool = False,
    ) -> "GradientBoostingModel":
        r"""
        Fit gradient boosting on a pairwise similarity DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            (Possibly subsampled) DataFrame produced by
            SimilarityFeatures.pairwise_similarity_dataframe().
        match_col : str, default "match"
            Name of the binary target column.
        feature_prefix : str, default "col\_"
            Prefix of feature columns (similarity features).
        use_class_weight : bool, default False
            If True, uses inverse-frequency sample weights to upweight matches.
            Useful if you fit on a very imbalanced dataset.
        """
        if match_col not in df.columns:
            raise KeyError(f"Match column '{match_col}' not found in df.columns")

        # 1. Select feature columns
        feature_cols = sorted([c for c in df.columns if c.startswith(feature_prefix)])
        if not feature_cols:
            raise ValueError(f"No feature columns starting with {feature_prefix!r} found.")

        X = df[feature_cols]
        y = df[match_col].to_numpy().astype(int)

        # 2. Drop constant (zero-variance) columns
        std = X.std(ddof=0)
        nonconstant_cols = std[std > 0].index.tolist()
        if len(nonconstant_cols) < len(feature_cols):
            X = X[nonconstant_cols]
            feature_cols = nonconstant_cols

        self.feature_cols = feature_cols

        # 3. Optional class weighting via sample weights
        sample_weight = None
        if use_class_weight:
            # inverse frequency weights (balanced)
            n_pos = int((y == 1).sum())
            n_neg = int((y == 0).sum())
            if n_pos == 0 or n_neg == 0:
                sample_weight = None
            else:
                w_pos = n_neg / (n_pos + n_neg)
                w_neg = n_pos / (n_pos + n_neg)
                sample_weight = np.where(y == 1, w_pos, w_neg)

        # 4. Fit
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def _check_fitted(self):
        try:
            check_is_fitted(self.model)
        except NotFittedError:
            raise RuntimeError("GradientBoostingModel is not fitted yet. Call `fit()` first.") from None

    def predict_proba(
        self,
        df: pd.DataFrame,
        feature_prefix: str = "col_",
    ) -> np.ndarray:
        """
        Predict match probabilities for a pairwise similarity DataFrame.

        Returns the probability for the positive class (match = 1).
        """
        self._check_fitted()

        feature_cols = self.feature_cols or sorted([c for c in df.columns if c.startswith(feature_prefix)])
        X = df[feature_cols]
        proba = self.model.predict_proba(X)[:, 1]
        return np.asarray(proba)

    def evaluate(
        self,
        df: pd.DataFrame,
        match_col: str = "match",
        feature_prefix: str = "col_",
        threshold: float | None = None,
    ) -> dict:
        """
        Evaluate the model on a pairwise similarity DataFrame.

        A pair counts as a match from ``threshold`` on; without one, from the
        threshold tuned and saved with the model (``best_threshold_``), and
        from 0.5 if there is none.

        Returns a dict:

        - TP, FP, TN, FN (integers)
        - Accuracy, Recall, Precision, F1, MCC (floats)
        """
        if match_col not in df.columns:
            raise KeyError(f"Match column '{match_col}' not found in DataFrame.")

        self._check_fitted()

        y_true = df[match_col].to_numpy().astype(int)
        proba = self.predict_proba(df, feature_prefix=feature_prefix)
        y_hat = (proba >= self._resolve_threshold(threshold)).astype(int)

        return classification_metrics(y_true, y_hat)

    def summary(self, top_k: int = 20) -> pd.DataFrame:
        """
        Return a simple "summary" as a DataFrame of feature importances.

        Parameters
        ----------
        top_k : int, default 20
            Number of most important features to return.

        Returns
        -------
        pd.DataFrame
            Columns: feature, importance
        """
        self._check_fitted()

        importances = getattr(self.model, "feature_importances_", None)
        if importances is None:
            raise RuntimeError(
                f"{type(self.model).__name__} has no impurity-based feature importances; "
                "sklearn.inspection.permutation_importance computes importances on data."
            )

        df_imp = pd.DataFrame(
            {"feature": self.feature_cols, "importance": importances}
        ).sort_values("importance", ascending=False)

        return df_imp.head(top_k).reset_index(drop=True)

    def best_threshold(
        self,
        df_val: pd.DataFrame,
        match_col: str = "match",
        feature_prefix: str = "col_",
        metric: str = "mcc",
        thresholds: np.ndarray | None = None,
        store_threshold: bool = True,
        *,
        store_treshold: bool | None = None,
        beta: float = 1.0,
        min_precision: float | None = None,
        min_recall: float | None = None,
    ) -> tuple[float, dict]:
        r"""
        Find the classification threshold that maximizes a metric on validation data.

        Parameters
        ----------
        df_val : pd.DataFrame
            Validation DataFrame produced by SimilarityFeatures.pairwise_similarity_dataframe().
        match_col : str, default "match"
            Target column.
        feature_prefix : str, default "col\_"
            Feature column prefix.
        metric : {"mcc","f1","fbeta","precision","recall"}, default "mcc"
            Metric to maximize (see :func:`best_threshold_from_proba`).
        thresholds : np.ndarray or None
            Threshold grid. If None, uses np.linspace(0.01, 0.99, 99).
        store_threshold : bool, default True
            If True, also store the chosen threshold on the model as
            ``best_threshold_``, which ``ModelBaseline.save`` saves with it.
        store_treshold : bool or None
            Deprecated misspelling of ``store_threshold``, still accepted with a
            FutureWarning.
        beta : float, default 1.0
            Weight of recall against precision for ``metric="fbeta"``: below 1
            favours precision, above 1 recall.
        min_precision, min_recall : float or None
            Only thresholds that reach them are considered. ``metric="recall"``
            needs ``min_precision`` and ``metric="precision"`` ``min_recall``.

        Returns
        -------
        best_t : float
            Threshold achieving the best metric on df_val.
        best_stats : dict
            Evaluation dict (TP/FP/TN/FN/Accuracy/Recall/Precision/F1/MCC) at best_t.
        """
        if store_treshold is not None:
            warnings.warn(
                "`store_treshold` is deprecated and will be removed in a future "
                "release; use `store_threshold` instead.",
                FutureWarning,
                stacklevel=2,
            )
            store_threshold = store_treshold

        self._check_fitted()

        y_true = df_val[match_col].to_numpy().astype(int)
        proba = self.predict_proba(df_val, feature_prefix=feature_prefix)

        return self._best_threshold_from_proba(
            y_true, proba, metric=metric, thresholds=thresholds, store_threshold=store_threshold,
            beta=beta, min_precision=min_precision, min_recall=min_recall,
        )

    def _best_threshold_from_proba(
        self,
        y_true: np.ndarray,
        proba: np.ndarray,
        metric: str = "mcc",
        thresholds: np.ndarray | None = None,
        store_threshold: bool = True,
        *,
        beta: float = 1.0,
        min_precision: float | None = None,
        min_recall: float | None = None,
    ) -> tuple[float, dict]:
        """`best_threshold` on predictions already made, e.g. block by block."""
        if thresholds is None:
            thresholds = np.linspace(0.01, 0.99, 99)
        best_t, best_stats = best_threshold_from_proba(
            y_true, proba, metric=metric, thresholds=thresholds,
            beta=beta, min_precision=min_precision, min_recall=min_recall,
        )
        if store_threshold and len(thresholds):
            self.best_threshold_ = best_t
        return best_t, best_stats
