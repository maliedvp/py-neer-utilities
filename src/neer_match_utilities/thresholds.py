"""
Classification thresholds for match probabilities.

Scores at a threshold and the choice of the threshold that maximises a metric,
on all record pairs of a split at once. The deep learning pipeline uses them to
score its validation pairs after every epoch, to choose each stage's best epoch
and to tune the threshold of its final model; the baseline pipeline tunes the
thresholds of logit, probit and gradient boosting with them.

The metrics a threshold can be tuned on (``THRESHOLD_METRICS``):

- ``"mcc"`` and ``"f1"`` weigh a false positive and a false negative alike.
- ``"fbeta"`` weighs them by ``beta``: F-beta is the weighted harmonic mean of
  precision and recall in which recall counts ``beta`` times as much as
  precision. With ``beta=0.5`` precision counts twice as much (false positives
  are the costlier error), with ``beta=2`` recall does; ``beta=1`` is F1.
- ``"precision"`` takes the most precise threshold among those that keep the
  recall at ``min_recall`` or above, and ``"recall"`` the threshold with the
  highest recall among those that keep the precision at ``min_precision`` or
  above. Each needs its floor: without one, the highest threshold would be the
  most precise and the lowest the one with the highest recall.

``min_precision`` and ``min_recall`` can be given with any metric; the
threshold is then chosen among those that meet them.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# The thresholds tried, as GradientBoostingModel tunes its own
THRESHOLD_GRID = np.linspace(0.01, 0.99, 99)

# The metrics the deep learning pipeline tunes on (it names its scores after them)
TUNE_METRICS = ("mcc", "f1")
# The metrics tune_threshold, tune_threshold_blocked and the baseline pipeline tune on
THRESHOLD_METRICS = ("mcc", "f1", "fbeta", "precision", "recall")


def pair_labels(matches: pd.DataFrame, n_left: int, n_right: int) -> np.ndarray:
    """
    Labels of all ``n_left * n_right`` record pairs, in the order
    ``DLMatchingModel.predict`` scores them: left record by left record.

    ``matches`` holds the row positions of the matched pairs in its first two
    columns, left and right, as neer-match reads them.
    """
    labels = np.zeros(n_left * n_right, dtype=np.int8)
    left = matches.iloc[:, 0].to_numpy(dtype=np.int64)
    right = matches.iloc[:, 1].to_numpy(dtype=np.int64)
    labels[left * n_right + right] = 1
    return labels


def _counts(labels: np.ndarray, probabilities: np.ndarray, thresholds: np.ndarray):
    """TP, FP, TN, FN at each threshold, a pair counting as a match at p >= t."""
    # In float32, as neer-match compares predictions with its threshold
    p = np.asarray(probabilities, dtype=np.float32).ravel()
    t = np.asarray(thresholds, dtype=np.float32)
    labels = np.asarray(labels).ravel().astype(bool)
    pos, neg = np.sort(p[labels]), np.sort(p[~labels])
    tp = len(pos) - np.searchsorted(pos, t, side="left")
    fp = len(neg) - np.searchsorted(neg, t, side="left")
    return tp, fp, len(neg) - fp, len(pos) - tp


def _rates(tp, fp, tn, fn) -> dict:
    """Rates of confusion counts; 0 where a ratio is undefined, as in scikit-learn."""
    tp, fp, tn, fn = (np.asarray(x, dtype=float) for x in (tp, fp, tn, fn))
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(denominator > 0, (tp * tn - fp * fn) / denominator, 0.0)
        accuracy = (tp + tn) / (tp + fp + tn + fn)
    return {"Accuracy": accuracy, "Recall": recall, "Precision": precision, "F1": f1, "MCC": mcc}


def check_tuning(
    metric: str,
    beta: float = 1.0,
    min_precision: float | None = None,
    min_recall: float | None = None,
) -> None:
    """Raise ValueError unless the arguments describe a metric a threshold can be tuned on."""
    if metric not in THRESHOLD_METRICS:
        raise ValueError(f"metric must be one of {THRESHOLD_METRICS}, not {metric!r}.")
    if not (isinstance(beta, (int, float)) and np.isfinite(beta) and beta > 0):
        raise ValueError(f"beta must be a number above 0, not {beta!r}.")
    if beta != 1 and metric != "fbeta":
        raise ValueError(f"beta is the weight of metric='fbeta'; it has no meaning for {metric!r}.")
    for name, floor in (("min_precision", min_precision), ("min_recall", min_recall)):
        if floor is not None and not 0 < floor <= 1:
            raise ValueError(f"{name} must lie in (0, 1], not {floor!r}.")
    if metric == "precision" and min_recall is None:
        raise ValueError(
            "metric='precision' needs min_recall, the smallest recall allowed: "
            "without it the highest threshold is the most precise."
        )
    if metric == "recall" and min_precision is None:
        raise ValueError(
            "metric='recall' needs min_precision, the smallest precision allowed: "
            "without it the lowest threshold has the highest recall."
        )


def _best_index(
    tp,
    fp,
    tn,
    fn,
    metric: str = "mcc",
    beta: float = 1.0,
    min_precision: float | None = None,
    min_recall: float | None = None,
) -> int:
    """
    The position of the best threshold, from the confusion counts at each.

    Among the thresholds that meet ``min_precision`` and ``min_recall``, the one
    with the highest ``metric``. Ties go to the higher recall for 'precision'
    and to the higher precision for 'recall', then to the lowest threshold
    (the first position). If no threshold meets the floors, a warning is given
    and the threshold that comes closest to them is taken.
    """
    check_tuning(metric, beta, min_precision, min_recall)
    rates = _rates(tp, fp, tn, fn)
    precision, recall = rates["Precision"], rates["Recall"]
    tie = None
    if metric == "fbeta":
        tp_, fp_, fn_ = (np.asarray(x, dtype=float) for x in (tp, fp, fn))
        b2 = float(beta) ** 2
        denominator = (1 + b2) * tp_ + b2 * fn_ + fp_
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.where(denominator > 0, (1 + b2) * tp_ / denominator, 0.0)
    elif metric == "precision":
        values, tie = precision, recall
    elif metric == "recall":
        values, tie = recall, precision
    else:
        values = rates[metric.upper()]

    floors = [(rate, floor, name) for rate, floor, name in
              ((precision, min_precision, "precision"), (recall, min_recall, "recall")) if floor is not None]
    if floors:
        allowed = np.ones(len(values), dtype=bool)
        for rate, floor, _ in floors:
            allowed &= rate >= floor
        if allowed.any():
            values = np.where(allowed, values, -np.inf)
        else:
            wanted = " and ".join(f"a {name} of {floor}" for _, floor, name in floors)
            warnings.warn(
                f"No threshold reaches {wanted}; the threshold that comes closest is used.",
                UserWarning,
                stacklevel=3,
            )
            tie = values
            values = np.min([rate / floor for rate, floor, _ in floors], axis=0)

    best = np.flatnonzero(values == np.max(values))
    if tie is not None and len(best) > 1:
        best = best[tie[best] == np.max(tie[best])]
    return int(best[0])


def non_match_weight(labels: np.ndarray, match_share: float) -> float:
    """
    The weight that gives the non-matches among ``labels`` the share of
    matches ``match_share``: with it, the pairs count as if matches made up
    that share of them.

    Paired record by record, a split of n records with one match each has a
    share of about 1/n, so that a small validation split holds a far larger
    share of matches than the training or test pairs. A threshold chosen on it
    then lets through more false positives than it seemed to.
    """
    share = float(np.mean(labels))
    if not (0.0 < share < 1.0 and 0.0 < match_share < 1.0):
        return 1.0
    return (share / (1.0 - share)) * ((1.0 - match_share) / match_share)


def scores_at(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float, non_match_weight: float = 1.0
) -> dict:
    """
    TP, FP, TN, FN, Accuracy, Recall, Precision, F1 and MCC at one threshold.
    Precision, Recall, F1 and MCC are 0 where they are undefined. The rates
    count every non-match ``non_match_weight`` times; the counts are as they
    are.
    """
    tp, fp, tn, fn = (int(x[0]) for x in _counts(labels, probabilities, [threshold]))
    w = float(non_match_weight)
    rates = {name: float(value) for name, value in _rates(tp, fp * w, tn * w, fn).items()}
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn, **rates}


def tune_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    metric: str = "mcc",
    thresholds: np.ndarray | None = None,
    match_share: float | None = None,
    *,
    beta: float = 1.0,
    min_precision: float | None = None,
    min_recall: float | None = None,
) -> tuple[float, dict]:
    """
    The threshold that maximises ``metric``, with the scores at it.

    ``metric`` is one of ``THRESHOLD_METRICS``: 'mcc', 'f1', 'fbeta' (with
    ``beta``: below 1 favours precision, above 1 recall), 'precision' (needs
    ``min_recall``) or 'recall' (needs ``min_precision``). With
    ``min_precision`` or ``min_recall``, only the thresholds that reach them
    are considered, whatever the metric; if none does, a warning is given and
    the threshold that comes closest is returned.

    The thresholds tried are ``THRESHOLD_GRID``, 0.01 to 0.99 in steps of 0.01,
    unless given. Of equally good thresholds the lowest wins, as in
    ``GradientBoostingModel``'s tuning; for 'precision' the one with the
    higher recall first, and for 'recall' the one with the higher precision.
    With ``match_share``, the non-matches are weighted as if matches made up
    that share of the pairs (see ``non_match_weight``), both in choosing the
    threshold and in the rates returned; the counts are as they are.

    Examples
    --------
    >>> tune_threshold(labels, p, metric="fbeta", beta=0.5)        # false positives cost more
    >>> tune_threshold(labels, p, metric="recall", min_precision=0.99)
    >>> tune_threshold(labels, p, metric="f1", min_precision=0.95)
    """
    check_tuning(metric, beta, min_precision, min_recall)
    grid = THRESHOLD_GRID if thresholds is None else np.asarray(thresholds, dtype=float)
    w = 1.0 if match_share is None else non_match_weight(labels, match_share)
    tp, fp, tn, fn = _counts(labels, probabilities, grid)
    best = float(grid[_best_index(tp, fp * w, tn * w, fn, metric, beta, min_precision, min_recall)])
    return best, scores_at(labels, probabilities, best, non_match_weight=w)
