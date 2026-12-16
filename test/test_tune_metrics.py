"""Threshold tuning on F-beta, precision and recall, for logit, probit and gradient boosting (1.2.17)."""
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import fbeta_score, precision_score, recall_score

from neer_match_utilities.baseline_io import ModelBaseline
from neer_match_utilities.baseline_models import (
    GradientBoostingModel,
    LogitMatchingModel,
    best_threshold_from_proba,
)
from neer_match_utilities.baseline_training import BaselineTrainingPipe
from neer_match_utilities.blocking import Blocking, tune_threshold_blocked
from neer_match_utilities.thresholds import THRESHOLD_GRID, THRESHOLD_METRICS, tune_threshold

SMAP = {"name": ["levenshtein", "jaro_winkler"]}
GRID = np.asarray(THRESHOLD_GRID, dtype=np.float32)


def sample(seed=0, n=2000, share=0.1):
    rng = np.random.default_rng(seed)
    labels = rng.random(n) < share
    proba = np.clip(labels * 0.3 + rng.random(n) ** 2 * 0.7, 0, 1).astype(np.float32)
    return labels, proba


def rates(labels, proba):
    """Precision and recall at each threshold of the grid, by scikit-learn."""
    hats = [proba >= t for t in GRID]
    return (np.array([precision_score(labels, h, zero_division=0) for h in hats]),
            np.array([recall_score(labels, h, zero_division=0) for h in hats]))


def make_data(n=30, seed=0):
    """Right row j is an edited copy of left row order[j]; a third of the names are close to another."""
    rng = np.random.default_rng(seed)
    names = ["".join(rng.choice(list("abcdefgh"), 6)) for _ in range(n)]
    for i in range(0, n - 1, 3):          # confusable pairs, so that the threshold matters
        names[i + 1] = names[i][:-2] + "xy"
    order = rng.permutation(n)
    left = pd.DataFrame({"id": [f"L{i}" for i in range(n)], "name": names, "const": 1})
    right = pd.DataFrame({"id": [f"R{i}" for i in range(n)],
                          "name": [names[i][:-1] + "q" for i in order], "const": 1})
    return left, right, pd.DataFrame({"left": order, "right": np.arange(n)})


def pipe(tmp_path, name, model_kind="logit", **kwargs):
    kwargs.setdefault("validation_data", make_data(seed=1))
    p = BaselineTrainingPipe(
        model_name=name, similarity_map=SMAP, training_data=make_data(seed=0),
        testing_data=make_data(seed=2), model_kind=model_kind, base_dir=tmp_path, **kwargs,
    )
    p.execute()
    return p


# --- the metrics ---------------------------------------------------------------------

@pytest.mark.parametrize("beta", [0.25, 0.5, 1.0, 2.0, 4.0])
def test_fbeta_is_scikit_learns(beta):
    labels, proba = sample()
    scores = np.array([fbeta_score(labels, proba >= t, beta=beta, zero_division=0) for t in GRID])
    t, stats = tune_threshold(labels, proba, metric="fbeta", beta=beta)
    # the grid's best score (two thresholds may differ in the last bits only)
    assert scores[np.argmin(np.abs(GRID - t))] == pytest.approx(scores.max())
    assert stats["Precision"] == pytest.approx(precision_score(labels, proba >= np.float32(t)))


def test_fbeta_with_beta_1_is_f1():
    labels, proba = sample(1)
    assert tune_threshold(labels, proba, metric="fbeta")[0] == tune_threshold(labels, proba, metric="f1")[0]


def test_a_smaller_beta_buys_precision_with_recall():
    labels, proba = sample(2)
    (t_p, s_p), (t_r, s_r) = (tune_threshold(labels, proba, metric="fbeta", beta=b) for b in (0.25, 4.0))
    assert t_p > t_r
    assert s_p["Precision"] > s_r["Precision"] and s_p["Recall"] < s_r["Recall"]


def test_precision_keeps_the_recall_floor():
    labels, proba = sample(3)
    precision, recall = rates(labels, proba)
    t, stats = tune_threshold(labels, proba, metric="precision", min_recall=0.8)
    assert stats["Recall"] >= 0.8
    assert stats["Precision"] == pytest.approx(precision[recall >= 0.8].max())
    # of equally precise thresholds, the one with the highest recall
    assert stats["Recall"] == pytest.approx(recall[(recall >= 0.8) & np.isclose(precision, stats["Precision"])].max())


def test_recall_keeps_the_precision_floor():
    labels, proba = sample(4)
    precision, recall = rates(labels, proba)
    t, stats = tune_threshold(labels, proba, metric="recall", min_precision=0.9)
    assert stats["Precision"] >= 0.9
    assert stats["Recall"] == pytest.approx(recall[precision >= 0.9].max())
    assert stats["Precision"] == pytest.approx(precision[(precision >= 0.9) & np.isclose(recall, stats["Recall"])].max())


def test_floors_apply_to_every_metric():
    labels, proba = sample(5)
    free = tune_threshold(labels, proba, metric="f1")[1]
    floor = min(0.99, free["Precision"] + 0.05)
    t, stats = tune_threshold(labels, proba, metric="f1", min_precision=floor)
    assert stats["Precision"] >= floor > free["Precision"] and stats["F1"] <= free["F1"]
    # a floor that the free optimum meets changes nothing
    assert tune_threshold(labels, proba, metric="mcc", min_recall=0.01) == tune_threshold(labels, proba, metric="mcc")


def test_floors_out_of_reach_warn_and_come_closest():
    labels = np.array([1, 0, 1, 0, 1, 0, 0, 0], dtype=bool)
    proba = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    with pytest.warns(UserWarning, match="No threshold reaches"):
        t, stats = tune_threshold(labels, proba, metric="recall", min_precision=0.999, min_recall=0.999)
    # the top three pairs: precision and recall 2/3, the largest smaller one of the two
    # (the top one alone: recall 1/3; all matches: precision 0.6)
    assert stats["Precision"] == pytest.approx(2 / 3) and stats["Recall"] == pytest.approx(2 / 3)
    # the precision alone can be reached, by the top pair
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        t, stats = tune_threshold(labels, proba, metric="recall", min_precision=0.999)
    assert stats["Precision"] == 1.0 and stats["Recall"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("kwargs, message", [
    (dict(metric="auc"), "one of"),
    (dict(metric="precision"), "needs min_recall"),
    (dict(metric="recall"), "needs min_precision"),
    (dict(metric="fbeta", beta=0), "above 0"),
    (dict(metric="f1", beta=0.5), "fbeta"),
    (dict(metric="mcc", min_precision=1.2), r"\(0, 1\]"),
])
def test_arguments_are_checked(kwargs, message):
    labels, proba = sample()
    for tune in (tune_threshold, lambda *a, **k: tune_threshold_blocked(*a, n_pairs=len(labels),
                                                                           n_matches=int(labels.sum()), **k)):
        with pytest.raises(ValueError, match=message):
            tune(labels, proba, **kwargs)


def test_mcc_and_f1_are_unchanged():
    """As 1.2.16 chose them: the first maximum of the rate."""
    from neer_match_utilities.thresholds import _counts, _rates

    for seed in range(5):
        labels, proba = sample(seed)
        for metric in ("mcc", "f1"):
            values = _rates(*_counts(labels, proba, THRESHOLD_GRID))[metric.upper()]
            assert tune_threshold(labels, proba, metric=metric)[0] == float(THRESHOLD_GRID[int(np.argmax(values))])


@pytest.mark.parametrize("kwargs", [
    dict(metric="fbeta", beta=0.5), dict(metric="precision", min_recall=0.7),
    dict(metric="recall", min_precision=0.9), dict(metric="f1", min_precision=0.9),
])
def test_blocked_tuning_counts_the_excluded_matches(kwargs):
    labels, proba = sample(6)
    n_matches = int(labels.sum())
    # every pair a candidate: tune_threshold
    t, stats = tune_threshold_blocked(labels, proba, n_pairs=len(labels), n_matches=n_matches, **kwargs)
    t0, stats0 = tune_threshold(labels, proba, **kwargs)
    assert t == t0 and stats["Precision"] == pytest.approx(stats0["Precision"])
    # 50 more matches outside the candidates: missed at every threshold
    t, stats = tune_threshold_blocked(labels, proba, n_pairs=len(labels) + 500, n_matches=n_matches + 50, **kwargs)
    assert stats["FN"] >= 50 and stats["Recall"] <= n_matches / (n_matches + 50)
    assert stats["BlockingRecall"] == pytest.approx(n_matches / (n_matches + 50))


# --- the models ------------------------------------------------------------------------

def test_best_threshold_from_proba_takes_every_metric():
    labels, proba = sample(7)
    assert set(THRESHOLD_METRICS) == {"mcc", "f1", "fbeta", "precision", "recall"}
    for kwargs in (dict(metric="fbeta", beta=0.5), dict(metric="precision", min_recall=0.8),
                   dict(metric="recall", min_precision=0.9)):
        t, stats = best_threshold_from_proba(labels, proba, **kwargs)
        assert t == tune_threshold(labels, proba, **kwargs)[0]
        assert stats["TP"] == int((labels & (proba >= t)).sum())


def test_logit_and_gradient_boosting_tune_and_store():
    rng = np.random.default_rng(0)
    match = np.array([0, 0, 0, 1] * 50)
    df = pd.DataFrame({"col_a": match + rng.normal(0, 0.6, 200), "match": match})
    gb = GradientBoostingModel()
    gb.model.set_params(max_iter=10)
    for model in (LogitMatchingModel().fit(df), gb.fit(df)):
        assert model.best_threshold_ is None
        t_r, s_r = model.best_threshold(df, metric="fbeta", beta=3.0, store_threshold=False)
        assert model.best_threshold_ is None
        t_p, s_p = model.best_threshold(df, metric="fbeta", beta=0.3)
        assert model.best_threshold_ == t_p >= t_r
        assert s_p["Precision"] >= s_r["Precision"]
        # evaluate applies the stored threshold
        assert model.evaluate(df) == model.evaluate(df, threshold=t_p)


# --- the pipe --------------------------------------------------------------------------

@pytest.mark.parametrize("model_kind", ["logit", "probit"])
def test_true_leaves_logit_and_probit_untuned(tmp_path, model_kind):
    """tune_threshold=True tunes gradient boosting only, as up to 1.2.16."""
    p = pipe(tmp_path, f"untuned_{model_kind}", model_kind, tune_threshold=True, threshold=0.4)
    assert p.best_threshold_ == 0.4 and p.metrics_val_ is None
    assert p.model_.best_threshold_ is None
    assert ModelBaseline.load(tmp_path / f"untuned_{model_kind}").best_threshold_ is None
    # and needs no validation data
    pipe(tmp_path, f"no_val_{model_kind}", model_kind, validation_data=None)


@pytest.mark.parametrize("model_kind", ["logit", "probit", "gb"])
@pytest.mark.parametrize("blocking", [None, Blocking(exact=["const"])])
def test_all_tunes_every_model_on_every_metric(tmp_path, model_kind, blocking):
    name = f"{model_kind}_{blocking is not None}"
    precise = pipe(tmp_path, name + "_p", model_kind, tune_threshold="all", tune_metric="fbeta",
                   tune_beta=0.2, blocking=blocking)
    greedy = pipe(tmp_path, name + "_r", model_kind, tune_threshold="all", tune_metric="fbeta",
                  tune_beta=5.0, blocking=blocking)
    assert precise.best_threshold_ >= greedy.best_threshold_
    assert precise.metrics_val_["Precision"] >= greedy.metrics_val_["Precision"]
    assert precise.metrics_val_["Recall"] <= greedy.metrics_val_["Recall"]
    # saved with the model, and applied by the reloaded one
    loaded = ModelBaseline.load(tmp_path / (name + "_p"))
    assert loaded.best_threshold_ == precise.best_threshold_ == precise.model_.best_threshold_
    perf = pd.read_csv(tmp_path / (name + "_p") / "performance.csv")
    assert perf["threshold"].iloc[0] == pytest.approx(precise.best_threshold_)

    floor = pipe(tmp_path, name + "_f", model_kind, tune_threshold="all", tune_metric="recall",
                 tune_min_precision=greedy.metrics_val_["Precision"], blocking=blocking)
    assert floor.metrics_val_["Precision"] >= greedy.metrics_val_["Precision"]
    assert floor.metrics_val_["Recall"] >= greedy.metrics_val_["Recall"]


def test_gradient_boosting_default_is_unchanged(tmp_path):
    """True and "all" are the same for gradient boosting; mcc is tuned as before."""
    a = pipe(tmp_path, "gb_true", "gb")
    b = pipe(tmp_path, "gb_all", "gb", tune_threshold="all")
    assert a.best_threshold_ == b.best_threshold_ == a.model_.best_threshold_
    left, right, matches = make_data(seed=1)
    from neer_match.similarity_map import SimilarityMap
    from neer_match_utilities.similarity_features import SimilarityFeatures

    val = SimilarityFeatures(SimilarityMap(SMAP)).pairwise_similarity_dataframe(
        left, right, matches, left_id_col="id", right_id_col="id")
    assert a.model_.best_threshold(val, store_threshold=False)[0] == a.best_threshold_


def test_pipe_checks_before_fitting(tmp_path):
    with pytest.raises(ValueError, match="requires validation_data"):
        pipe(tmp_path, "a", "logit", tune_threshold="all", validation_data=None)
    with pytest.raises(ValueError, match="needs min_recall"):
        pipe(tmp_path, "b", "logit", tune_threshold="all", tune_metric="precision")
    with pytest.raises(ValueError, match='True, False or "all"'):
        pipe(tmp_path, "c", "logit", tune_threshold="logit")
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()
    # an untuned model does not look at the tuning arguments
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        pipe(tmp_path, "d", "logit", tune_metric="precision")
