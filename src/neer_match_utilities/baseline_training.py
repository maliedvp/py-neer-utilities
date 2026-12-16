from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from neer_match.similarity_map import SimilarityMap

from neer_match_utilities.similarity_features import (
    SimilarityFeatures,
    SimilarityPairs,
    subsample_non_match_positions,
)
from neer_match_utilities.baseline_models import (
    LogitMatchingModel,
    ProbitMatchingModel,
    GradientBoostingModel,
    best_threshold_from_proba,
    classification_metrics,
)
from neer_match_utilities.baseline_io import ModelBaseline
from neer_match_utilities.blocking import (
    BlockingLike,
    blocked_metrics,
    candidate_pairs,
    tune_threshold_blocked,
)
from neer_match_utilities.thresholds import check_tuning
from neer_match_utilities.training import Training  # for performance_statistics_export


BaselineKind = Literal["logit", "probit", "gb"]


@dataclass
class BaselineTrainingPipe:
    """
    Orchestrates training + evaluation + export for baseline (non-DL) models:
    - LogitMatchingModel (statsmodels)
    - ProbitMatchingModel (statsmodels)
    - GradientBoostingModel (sklearn)

    Pipeline steps
    --------------
    1) Set up the pairwise similarity features for train/val/test
    2) Subsample non-matches for fitting (optional), choosing the pairs before
       computing their features
    3) Fit selected baseline model
    4) Choose threshold (optional; recommended for GB), see "Threshold" below
    5) Save model via ModelBaseline.save(...)
    6) Evaluate on full train + test, together with the reloaded model for the
       sanity check
    7) Export performance.csv + similarity_map.dill via Training.performance_statistics_export(...)

    Similarity features are computed in blocks of at most ``pairs_per_chunk``
    pairs and discarded once scored, so memory does not grow with the number of
    pairs. Only the labels and predictions of all pairs are kept, a few bytes
    each. The fitted model does not depend on ``pairs_per_chunk``. Logit and
    probit probabilities come from matrix products, whose rounding can differ in
    the last bits between block sizes, so a pair scored within about 1e-15 of
    the threshold could be classified differently.

    With ``blocking`` (a :class:`~neer_match_utilities.blocking.Blocking` or a
    function, see :mod:`neer_match_utilities.blocking`), each split keeps only
    its candidate pairs: the non-matches for fitting come from them, and only
    they are scored. A true match outside the candidates counts as a false
    negative and the other pairs outside as true negatives, so the metrics, and
    the tuned threshold, describe blocking and model together on all pairs. The
    metrics then also report ``Pairs``, ``Candidates`` and ``BlockingRecall``.

    Threshold
    ---------
    ``threshold`` (0.5) is applied unless a threshold is tuned on
    ``validation_data``:

    - ``tune_threshold=True`` (default) tunes the threshold of gradient
      boosting only; logit and probit keep ``threshold``, as up to version
      1.2.16.
    - ``tune_threshold="all"`` tunes it for logit and probit too. The tuned
      threshold is saved with the model (``best_threshold_``), so that
      ``evaluate``, ``ModelBaseline.load`` and ``GenerateID`` apply it.
    - ``tune_threshold=False`` tunes none.

    ``tune_metric`` is the metric the tuned threshold maximises on the
    validation pairs (see :mod:`neer_match_utilities.thresholds`):

    - ``"mcc"`` (default) and ``"f1"`` weigh a false positive and a false
      negative alike.
    - ``"fbeta"`` with ``tune_beta``: recall counts ``tune_beta`` times as much
      as precision. ``tune_beta=0.5`` when a false match is the costlier
      error, ``tune_beta=2`` when a missed match is.
    - ``"precision"`` with ``tune_min_recall``: the most precise threshold that
      keeps the recall at ``tune_min_recall`` or above.
    - ``"recall"`` with ``tune_min_precision``: the highest recall with a
      precision of ``tune_min_precision`` or above.

    ``tune_min_precision`` and ``tune_min_recall`` can be combined with any
    metric (e.g. the best F1 among the thresholds with a precision of 0.99).
    If no threshold reaches them, a warning is given and the closest one is
    used. The scores at the tuned threshold on the validation pairs are in
    ``metrics_val_``.

    >>> BaselineTrainingPipe(..., model_kind="logit", validation_data=val,
    ...                      tune_threshold="all", tune_metric="fbeta", tune_beta=0.5)
    """

    model_name: str
    similarity_map: dict | SimilarityMap

    # data
    training_data: Any  # (left_train, right_train, matches_train) or {"left":..,"right":..,"matches":..}
    testing_data: Any
    validation_data: Any | None = None

    # id columns
    id_left_col: str = "id"
    id_right_col: str = "id"

    # how to interpret matches df
    matches_id_left: str = "left"
    matches_id_right: str = "right"
    matches_are_indices: bool = True

    # model config
    model_kind: BaselineKind = "gb"

    # sampling
    mismatch_share_fit: float = 1.0
    random_state: int = 42
    shuffle_fit: bool = True

    # thresholding
    threshold: float = 0.5
    tune_threshold: bool | Literal["all"] = True  # True: gradient boosting only; "all": logit and probit too
    tune_metric: Literal["mcc", "f1", "fbeta", "precision", "recall"] = "mcc"

    # export
    base_dir: Path | None = None
    export_model: bool = True
    export_stats: bool = True
    reload_sanity_check: bool = True
    # last, so that existing positional arguments keep their meaning
    overwrite: bool = False  # replace a model already saved under model_name
    pairs_per_chunk: int = 250_000  # pairs whose features are held in memory at once
    blocking: BlockingLike = None  # candidate pairs only (see neer_match_utilities.blocking)
    tune_beta: float = 1.0  # tune_metric="fbeta": weight of recall against precision
    tune_min_precision: float | None = None  # tuned threshold: smallest precision allowed
    tune_min_recall: float | None = None  # tuned threshold: smallest recall allowed

    # internals (filled during execute)
    model_: Any = field(default=None, init=False)
    best_threshold_: float | None = field(default=None, init=False)
    metrics_train_: dict | None = field(default=None, init=False)
    metrics_test_: dict | None = field(default=None, init=False)
    metrics_val_: dict | None = field(default=None, init=False)

    # ---------------------------
    # Helpers
    # ---------------------------
    @staticmethod
    def _unpack_split(obj):
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj["left"], obj["right"], obj["matches"]
        left, right, matches = obj
        return left, right, matches

    def _smap(self) -> SimilarityMap:
        if isinstance(self.similarity_map, SimilarityMap):
            return self.similarity_map
        if isinstance(self.similarity_map, dict):
            return SimilarityMap(self.similarity_map)
        raise TypeError("similarity_map must be a dict or a SimilarityMap instance")

    def _make_model(self):
        if self.model_kind == "logit":
            return LogitMatchingModel()
        if self.model_kind == "probit":
            return ProbitMatchingModel()
        if self.model_kind == "gb":
            return GradientBoostingModel()
        raise ValueError(f"Unknown model_kind: {self.model_kind!r}")

    def _tunes(self) -> bool:
        """Whether this model's threshold is tuned on the validation data."""
        if isinstance(self.tune_threshold, str):
            if self.tune_threshold != "all":
                raise ValueError(f'tune_threshold must be True, False or "all", not {self.tune_threshold!r}.')
            return True
        return bool(self.tune_threshold) and self.model_kind == "gb"

    def _resolve_base_dir(self) -> Path:
        return Path.cwd() if self.base_dir is None else Path(self.base_dir)

    # ---------------------------
    # Main entry point
    # ---------------------------
    def execute(self) -> Any:
        base_dir = self._resolve_base_dir()

        # Fail now rather than at step 6, after the features have been built
        model_dir = base_dir / self.model_name / "model"
        if self.export_model and not self.overwrite and model_dir.exists():
            raise FileExistsError(
                f"Directory '{model_dir}' already exists. Pass overwrite=True to "
                "replace the saved model, or choose a different model_name."
            )

        tunes = self._tunes()
        if tunes and self.validation_data is None:
            if self.model_kind == "gb":
                raise ValueError("tune_threshold=True requires validation_data for GradientBoostingModel.")
            raise ValueError('tune_threshold="all" requires validation_data.')
        tuning = dict(beta=self.tune_beta, min_precision=self.tune_min_precision, min_recall=self.tune_min_recall)
        if tunes:
            # Fail now rather than after the fit
            check_tuning(str(self.tune_metric).lower(), **tuning)

        smap = self._smap()

        left_train, right_train, matches_train = self._unpack_split(self.training_data)
        left_test, right_test, matches_test = self._unpack_split(self.testing_data)
        unpacked_val = self._unpack_split(self.validation_data)
        left_val = right_val = matches_val = None
        if unpacked_val is not None:
            left_val, right_val, matches_val = unpacked_val

        # 1) Set up similarity features. Nothing is computed per pair yet.
        feats = SimilarityFeatures(similarity_map=smap)
        pair_args = dict(
            left_id_col=self.id_left_col,
            right_id_col=self.id_right_col,
            match_col="match",
            matches_id_left=self.matches_id_left,
            matches_id_right=self.matches_id_right,
            matches_are_indices=self.matches_are_indices,
        )

        def split_pairs(left, right, matches):
            return feats.pairs(
                left, right, matches, candidates=candidate_pairs(left, right, self.blocking), **pair_args
            )

        train_pairs = split_pairs(left_train, right_train, matches_train)
        test_pairs = split_pairs(left_test, right_test, matches_test)

        val_pairs = None
        if left_val is not None:
            val_pairs = split_pairs(left_val, right_val, matches_val)

        if train_pairs.blocked and len(train_pairs) == 0:
            raise ValueError("The blocking leaves no candidate pair in the training data.")

        # 2) Subsample for fitting. The pairs are chosen from the match column
        #    alone, exactly as subsample_non_matches would choose them from the
        #    full frame, and only the chosen ones get their features computed.
        positions = subsample_non_match_positions(
            train_pairs.match_flags(self.pairs_per_chunk),
            mismatch_share=self.mismatch_share_fit,
            random_state=self.random_state,
            shuffle=self.shuffle_fit,
        )
        df_fit = train_pairs.rows(positions)

        # 3) Fit model
        model = self._make_model()
        model.fit(df_fit, match_col="match")
        del df_fit

        # suggest() needs the similarity map. ModelBaseline.load attaches it to a
        # reloaded model; attach it here too, so the returned model can suggest.
        model.similarity_map = smap

        # 4) Threshold selection
        chosen_t = float(self.threshold)

        if tunes:
            y_val, proba_val = self._labels_and_probabilities(model, val_pairs)
            if val_pairs.blocked:
                best_t, val_stats = tune_threshold_blocked(
                    y_val, proba_val, val_pairs.n_all, val_pairs.n_matches,
                    metric=str(self.tune_metric).lower(), **tuning,
                )
            else:
                best_t, val_stats = best_threshold_from_proba(
                    y_val, proba_val, metric=self.tune_metric, **tuning
                )
            # store in-model + in-pipe
            self.best_threshold_ = float(best_t)
            chosen_t = float(best_t)
            self.metrics_val_ = val_stats
        else:
            self.best_threshold_ = chosen_t

        # Gradient boosting keeps the threshold it was trained with, tuned or
        # not, as before. Logit and probit keep one only if it was tuned: an
        # untuned model has none, and GenerateID then uses its own default.
        if self.model_kind == "gb" or tunes:
            model.best_threshold_ = chosen_t

        # 5) Save model
        if self.export_model:
            ModelBaseline.save(
                model=model,
                target_directory=base_dir,
                name=self.model_name,
                similarity_map=smap,  # store instructions
                overwrite=self.overwrite,
            )

        # 6) Evaluate. For the reload sanity check, the saved model is loaded
        #    first and scored in the same pass, so that the features of every
        #    pair are computed only once.
        models, thresholds = [model], [chosen_t]
        if self.reload_sanity_check and self.export_model:
            loaded = ModelBaseline.load(base_dir / self.model_name)

            # Ensure we use the same threshold
            t_reload = chosen_t
            if getattr(loaded, "best_threshold_", None) is not None:
                t_reload = float(loaded.best_threshold_)

            models.append(loaded)
            thresholds.append(t_reload)

        metrics_train, *reloaded_train = self._evaluate(models, thresholds, train_pairs)
        metrics_test, *reloaded_test = self._evaluate(models, thresholds, test_pairs)

        self.model_ = model
        self.metrics_train_ = metrics_train
        self.metrics_test_ = metrics_test

        # 7) Export performance + similarity map
        if self.export_stats:
            training_util = Training(
                similarity_map=smap.instructions,
                df_left=left_train,
                df_right=right_train,
                id_left=self.id_left_col,
                id_right=self.id_right_col,
            )
            training_util.performance_statistics_export(
                model=model,
                model_name=self.model_name,
                target_directory=base_dir,
                # with the threshold the predictions were made at, as the
                # deep learning pipeline writes it
                evaluation_train={**metrics_train, "threshold": chosen_t},
                evaluation_test={**metrics_test, "threshold": chosen_t},
                # The model was already written in step 5. Saving it again here would
                # overwrite that meta.pkl with one built from a different call.
                export_model=False,
            )

        # 8) Optional reload sanity check
        if reloaded_train:
            if reloaded_train[0] != metrics_train:
                raise AssertionError("Train metrics changed after reload!")
            if reloaded_test[0] != metrics_test:
                raise AssertionError("Test metrics changed after reload!")

        return model

    def _labels_and_probabilities(self, model, pairs: SimilarityPairs) -> tuple[np.ndarray, np.ndarray]:
        """Match labels and predicted probabilities of all pairs, scored block by block."""
        labels, probabilities = [np.empty(0, dtype=int)], [np.empty(0)]
        for chunk in pairs.chunks(self.pairs_per_chunk):
            if len(chunk) == 0:
                continue
            labels.append(chunk["match"].to_numpy().astype(int))
            probabilities.append(model.predict_proba(chunk))
        return np.concatenate(labels), np.concatenate(probabilities)

    def _evaluate(self, models: list, thresholds: list[float], pairs: SimilarityPairs) -> list[dict]:
        """
        `evaluate` of each model on all pairs, scored block by block.

        Per pair, only the label and each model's 0/1 prediction are kept. With
        candidates, the pairs outside them count as predicted non-matches.
        """
        labels = [np.empty(0, dtype=np.int8)]
        predictions = [[np.empty(0, dtype=np.int8)] for _ in models]
        for chunk in pairs.chunks(self.pairs_per_chunk):
            if len(chunk) == 0:
                continue
            labels.append(chunk["match"].to_numpy().astype(np.int8))
            for model, threshold, kept in zip(models, thresholds, predictions):
                kept.append((model.predict_proba(chunk) >= threshold).astype(np.int8))

        y_true = np.concatenate(labels)
        if pairs.blocked:
            return [
                blocked_metrics(y_true, np.concatenate(kept), pairs.n_all, pairs.n_matches)
                for kept in predictions
            ]
        return [classification_metrics(y_true, np.concatenate(kept)) for kept in predictions]
