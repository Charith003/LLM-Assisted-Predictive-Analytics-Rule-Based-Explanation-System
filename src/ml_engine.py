"""
Stage 2 Advanced Machine Learning Engine for Slope Failure Prediction.

Project: LLM-Assisted Predictive Analytics & Rule-Based Explanation System for Slope Failure

Architectural Safeguards & Invariants:
1. Cross-Validation Preprocessing Isolation (Zero Leakage):
   - Preprocessing (imputation, scaling, encoding, domain feature engineering) is fitted
     strictly inside each CV training fold. Validation-fold observations are never seen by transformers.
2. Training-Only Probability Calibration:
   - Base models are probability-calibrated using out-of-fold predictions on the training
     split (or prefit on a dedicated train-calibration split), keeping the validation split
     strictly isolated for decision threshold tuning.
3. Calibration Quality Evaluation:
   - Evaluated using Brier score and reliability curves.
4. Comprehensive Metric Suite:
   - Accuracy, Precision, Recall, Specificity, F1-score, F-beta (beta=2.0), ROC-AUC, PR-AUC,
     Confusion Matrix, and Brier score.
5. Final Holdout Isolation:
   - Winning model selected exclusively using validation F-beta at optimal threshold.
   - Final test holdout is evaluated once on the selected model and Dummy baseline for reporting.
   - Exploratory evaluations on holdout are strictly isolated.
6. Technical Explainability:
   - Inherent global feature importance (coefficients or tree importances).
   - Permutation feature importance on the validation set.
   - Local explanations computing actual model-specific marginal contributions (linear log-odds
     contributions or tree path contributions) rather than statistical z-score deviations.
   - Explicit disclaimer that feature importances identify predictive correlations, not causal mechanisms.
"""

import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

# Add root directory for imports
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.config import FBETA_BETA, RANDOM_STATE
from src.data.loader import DataLoader
from src.data.preprocessing import PreprocessingPipeline


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    beta: float = FBETA_BETA,
) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics.
    Metrics: Accuracy, Precision, Recall, Specificity, F1, F-beta (beta=2.0),
    ROC-AUC, PR-AUC, Brier score, and Confusion Matrix.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    fb = float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0))

    metrics: Dict[str, Any] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1_score": round(f1, 4),
        "fbeta_score": round(fb, 4),
        "confusion_matrix": cm.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if y_proba is not None:
        try:
            metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_proba)), 4)
        except Exception:
            metrics["roc_auc"] = None

        try:
            metrics["pr_auc"] = round(float(average_precision_score(y_true, y_proba)), 4)
        except Exception:
            metrics["pr_auc"] = None

        try:
            metrics["brier_score"] = round(float(brier_score_loss(y_true, y_proba)), 4)
        except Exception:
            metrics["brier_score"] = None
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
        metrics["brier_score"] = None

    return metrics


def optimize_threshold(
    y_val: np.ndarray,
    y_val_proba: np.ndarray,
    beta: float = FBETA_BETA,
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Find the optimal classification threshold that maximizes F-beta on validation data."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 91)

    best_thresh = 0.5
    best_fb = -1.0

    for th in thresholds:
        preds = (y_val_proba >= th).astype(int)
        score = fbeta_score(y_val, preds, beta=beta, zero_division=0)
        if score > best_fb:
            best_fb = score
            best_thresh = float(th)

    return round(best_thresh, 4), round(float(best_fb), 4)


class _RawFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible wrapper around PreprocessingPipeline so that
    CalibratedClassifierCV fits imputation, scaling, encoding, and feature
    engineering strictly inside each internal CV training fold.
    """

    def __init__(
        self,
        task: str = "slope_failure",
        random_state: int = RANDOM_STATE,
        engineer_features: bool = True,
    ):
        self.task = task
        self.random_state = random_state
        self.engineer_features = engineer_features

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        self.pipeline_ = PreprocessingPipeline(
            task=self.task,
            random_state=self.random_state,
            engineer_features=self.engineer_features,
        )
        X_work = X.copy()
        if self.pipeline_.engineer_features:
            from src.data.preprocessing import create_engineered_features
            X_work = create_engineered_features(X_work)

        missing = set(self.pipeline_.feature_columns) - set(X_work.columns)
        if missing:
            raise ValueError(f"Input missing required features: {sorted(missing)}")

        self.pipeline_._build_and_fit_transformer(X_work[self.pipeline_.feature_columns])
        self.pipeline_.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.pipeline_.transform(X)


def _compute_single_tree_path_contributions(
    tree_estimator: DecisionTreeClassifier,
    row_values: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """
    Compute exact Saabas (tree-path) feature contributions for a single
    DecisionTreeClassifier instance.

    At each split along the root-to-leaf decision path, the change in
    class-1 node probability p(child) - p(parent) is attributed to the
    splitting feature. Satisfies local accuracy:
    base_value + sum(contributions) == leaf_class1_probability.
    """
    tree_ = tree_estimator.tree_
    if hasattr(tree_estimator, "feature_names_in_"):
        x_2d = pd.DataFrame([row_values], columns=tree_estimator.feature_names_in_)
    else:
        x_2d = row_values.reshape(1, -1)
    node_indicator = tree_estimator.decision_path(x_2d)
    path = node_indicator.indices

    def _node_prob(node_id: int) -> float:
        vals = tree_.value[node_id][0]
        total = float(np.sum(vals))
        return float(vals[1] / total) if total > 0 else 0.0

    base_value = _node_prob(0)
    contributions = np.zeros(row_values.shape[0], dtype=float)

    for i in range(len(path) - 1):
        parent = int(path[i])
        child = int(path[i + 1])
        feat_idx = int(tree_.feature[parent])
        if feat_idx >= 0:
            contributions[feat_idx] += _node_prob(child) - _node_prob(parent)

    return base_value, contributions


class MLEngine:
    """
    Leakage-safe Machine Learning Engine implementing:
    - Preprocessing fitted inside CV folds and train partitions only.
    - Out-of-fold training probability calibration.
    - Threshold tuning on validation partition only.
    - Strict holdout test partition protection.
    - True mathematical feature contribution explainability.
    """

    def __init__(
        self,
        task: str = "slope_failure",
        random_state: int = RANDOM_STATE,
        beta: float = FBETA_BETA,
        n_splits: int = 5,
        models_dir: Optional[Union[str, Path]] = None,
        results_dir: Optional[Union[str, Path]] = None,
    ):
        self.task = task
        self.random_state = random_state
        self.beta = beta
        self.n_splits = n_splits
        self.models_dir = Path(models_dir) if models_dir else ROOT_DIR / "models"
        self.results_dir = Path(results_dir) if results_dir else ROOT_DIR / "results"

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.pipeline: Optional[PreprocessingPipeline] = None
        self.feature_names: List[str] = []

        # Partitions
        self.raw_train_df: Optional[pd.DataFrame] = None
        self.raw_val_df: Optional[pd.DataFrame] = None
        self.raw_test_df: Optional[pd.DataFrame] = None

        self.X_train: Optional[pd.DataFrame] = None
        self.X_val: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_val: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None

        # Model registries
        self.candidate_configs: Dict[str, Dict[str, Any]] = {}
        self.cv_results: Dict[str, Dict[str, Any]] = {}
        self.trained_models: Dict[str, Any] = {}
        self.calibrated_models: Dict[str, Any] = {}
        self.calibration_diagnostics: Dict[str, Dict[str, Any]] = {}
        self.optimal_thresholds: Dict[str, float] = {}
        self.validation_metrics: Dict[str, Dict[str, Any]] = {}
        self.test_metrics: Dict[str, Dict[str, Any]] = {}

        self.best_model_name: Optional[str] = None
        self._holdout_evaluated: bool = False

    def initialize_candidate_models(self) -> Dict[str, Dict[str, Any]]:
        """Define candidate models along with hyperparameter search grids."""
        candidates = {
            "Logistic Regression": {
                "estimator": LogisticRegression(
                    random_state=self.random_state,
                    max_iter=1000,
                    class_weight="balanced",
                ),
                "param_grid": [
                    {"C": 0.01, "solver": "lbfgs"},
                    {"C": 0.1, "solver": "lbfgs"},
                    {"C": 1.0, "solver": "lbfgs"},
                    {"C": 5.0, "solver": "lbfgs"},
                ],
            },
            "CART": {
                "estimator": DecisionTreeClassifier(
                    random_state=self.random_state,
                    class_weight="balanced",
                ),
                "param_grid": [
                    {"max_depth": 5, "min_samples_split": 10, "min_samples_leaf": 5},
                    {"max_depth": 8, "min_samples_split": 10, "min_samples_leaf": 5},
                    {"max_depth": 12, "min_samples_split": 15, "min_samples_leaf": 5},
                ],
            },
            "Random Forest": {
                "estimator": RandomForestClassifier(
                    random_state=self.random_state,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
                "param_grid": [
                    {"n_estimators": 50, "max_depth": 8, "min_samples_leaf": 4},
                    {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 4},
                    {"n_estimators": 150, "max_depth": 15, "min_samples_leaf": 2},
                ],
            },
            "HistGradientBoosting": {
                "estimator": HistGradientBoostingClassifier(
                    random_state=self.random_state,
                    class_weight="balanced",
                ),
                "param_grid": [
                    {"learning_rate": 0.05, "max_iter": 100, "max_leaf_nodes": 31},
                    {"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31},
                    {"learning_rate": 0.1, "max_iter": 150, "max_leaf_nodes": 63},
                ],
            },
            "Gradient Boosting": {
                "estimator": GradientBoostingClassifier(
                    random_state=self.random_state,
                ),
                "param_grid": [
                    {"n_estimators": 50, "learning_rate": 0.05, "max_depth": 3},
                    {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 4},
                    {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 5},
                ],
            },
        }

        self.candidate_configs = candidates
        return candidates

    def prepare_data(
        self,
        raw_df: pd.DataFrame,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Split raw data into Train, Validation, and Test partitions and fit
        leakage-free preprocessing on train partition only.
        Also retains raw partition slices for fold-level leakage-free cross-validation.
        """
        self.pipeline = PreprocessingPipeline(
            task=self.task,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_state=self.random_state,
            engineer_features=True,
        )

        (
            self.X_train,
            self.X_val,
            self.X_test,
            self.y_train,
            self.y_val,
            self.y_test,
        ) = self.pipeline.fit_transform_split(raw_df)

        self.feature_names = list(self.pipeline.feature_names_out)

        # Store the exact un-preprocessed raw slices corresponding to partitions
        self.raw_train_df = raw_df.loc[self.X_train.index].copy()
        self.raw_val_df = raw_df.loc[self.X_val.index].copy()
        self.raw_test_df = raw_df.loc[self.X_test.index].copy()

        return (
            self.X_train,
            self.X_val,
            self.X_test,
            self.y_train,
            self.y_val,
            self.y_test,
        )

    def cross_validate_and_tune(
        self,
        model_names: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Perform Stratified 5-Fold Cross Validation strictly on the training partition.
        LEAKAGE-FREE GUARANTEE:
        In each fold, preprocessing transformers (imputation, scaling, encoding)
        are fitted solely on the training fold's data. The validation fold is
        transformed without refitting.
        """
        if self.raw_train_df is None or self.y_train is None:
            raise ValueError("Data not prepared. Call prepare_data() first.")

        if not self.candidate_configs:
            self.initialize_candidate_models()

        if model_names is None:
            model_names = list(self.candidate_configs.keys())

        cv = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        train_indices = np.arange(len(self.raw_train_df))
        raw_train_records = self.raw_train_df.reset_index(drop=True)
        y_train_arr = self.y_train.values

        self.cv_results = {}

        for name in model_names:
            if name not in self.candidate_configs:
                continue

            config = self.candidate_configs[name]
            base_estimator = config["estimator"]
            param_grid = config["param_grid"]

            best_params = None
            best_cv_fbeta = -1.0
            best_fold_scores: List[float] = []

            for params in param_grid:
                fold_scores = []
                for tr_idx, val_idx in cv.split(train_indices, y_train_arr):
                    # 1. Isolate fold raw slices
                    fold_raw_tr = raw_train_records.iloc[tr_idx]
                    fold_raw_val = raw_train_records.iloc[val_idx]

                    # 2. Fit fold-specific preprocessing pipeline strictly on fold_raw_tr
                    fold_pipe = PreprocessingPipeline(
                        task=self.task,
                        random_state=self.random_state,
                        engineer_features=True,
                    )
                    fold_X_tr, fold_y_tr = fold_pipe.fit_transform_data(fold_raw_tr)
                    fold_X_val = fold_pipe.transform(fold_raw_val)
                    fold_y_val = fold_raw_val[self.task].astype(int)

                    # 3. Fit candidate model on fold_X_tr
                    fold_est = clone(base_estimator)
                    fold_est.set_params(**params)
                    fold_est.fit(fold_X_tr, fold_y_tr)

                    # 4. Score on fold_X_val
                    fold_preds = fold_est.predict(fold_X_val)
                    fb = fbeta_score(fold_y_val, fold_preds, beta=self.beta, zero_division=0)
                    fold_scores.append(float(fb))

                mean_fb = float(np.mean(fold_scores))
                if mean_fb > best_cv_fbeta:
                    best_cv_fbeta = mean_fb
                    best_params = params
                    best_fold_scores = fold_scores

            # Fit best estimator on the entire training set (X_train preprocessed on train_df)
            final_estimator = clone(base_estimator)
            if best_params:
                final_estimator.set_params(**best_params)
            final_estimator.fit(self.X_train, self.y_train)

            self.trained_models[name] = final_estimator
            self.cv_results[name] = {
                "best_params": best_params,
                "mean_cv_fbeta": round(best_cv_fbeta, 4),
                "cv_fbeta_std": round(float(np.std(best_fold_scores)), 4),
                "fold_scores": [round(s, 4) for s in best_fold_scores],
            }

        return self.cv_results

    def calibrate_and_tune_thresholds(
        self,
        model_names: Optional[List[str]] = None,
        method: str = "sigmoid",
    ) -> Dict[str, Dict[str, Any]]:
        """
        Calibrate probabilities using training-only data with fold-level preprocessing,
        then optimize thresholds strictly on the separate validation partition.

        CALIBRATION & THRESHOLD SEPARATION GUARANTEE:
        - CalibratedClassifierCV wraps a full sklearn Pipeline
          [_RawFeaturePreprocessor -> clone(base_model)] and fits on raw_train_df.
          Inside every calibration fold, imputation, scaling, encoding, and engineered
          features are fitted strictly on that fold's training observations, and the
          held-out calibration fold is transformed without refitting.
        - Validation observations are NEVER used to fit the probability calibrator.
        - Decision thresholds are optimized across [0.05, 0.95] strictly on (raw_val_df, y_val).
        - Calibration quality is diagnosed using Brier score and reliability curves.
        """
        if self.raw_val_df is None or self.y_val is None or self.raw_train_df is None or self.y_train is None:
            raise ValueError("Train/Validation partitions not available.")

        if model_names is None:
            model_names = list(self.trained_models.keys())

        raw_feature_cols = list(self.pipeline.feature_columns[: len(self.pipeline.feature_columns) - (6 if self.pipeline.engineer_features else 0)])
        # Pass raw_train_df / raw_val_df (non-target columns only) to the Pipeline
        raw_input_cols = [c for c in self.raw_train_df.columns if c not in {self.pipeline.target_column, "slope_failure", "vibration_risk", "ppv_mm_s"}]

        for name in model_names:
            base_model = self.trained_models[name]

            # 1. Fit probability calibrator strictly on raw training data using fold-isolated Pipeline
            try:
                full_pipe = Pipeline([
                    ("prep", _RawFeaturePreprocessor(
                        task=self.task,
                        random_state=self.random_state,
                        engineer_features=True,
                    )),
                    ("clf", clone(base_model)),
                ])
                calibrated = CalibratedClassifierCV(
                    estimator=full_pipe,
                    method=method,
                    cv=StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state),
                )
                calibrated.fit(self.raw_train_df[raw_input_cols], self.y_train)
                self.calibrated_models[name] = calibrated
                eval_model = calibrated
                y_val_proba = eval_model.predict_proba(self.raw_val_df[raw_input_cols])[:, 1]
            except Exception:
                self.calibrated_models[name] = base_model
                eval_model = base_model
                if hasattr(eval_model, "predict_proba"):
                    y_val_proba = eval_model.predict_proba(self.X_val)[:, 1]
                else:
                    y_val_proba = eval_model.predict(self.X_val).astype(float)

            # Compute Brier score
            brier = float(brier_score_loss(self.y_val, y_val_proba))

            # Reliability curve
            prob_true, prob_pred = calibration_curve(self.y_val, y_val_proba, n_bins=10)
            self.calibration_diagnostics[name] = {
                "method": method,
                "strategy": "Training-only out-of-fold CV with fold-isolated preprocessing",
                "limitations": (
                    "Platt/sigmoid calibration assumes a parametric logistic mapping on uncalibrated "
                    "scores and is fitted on synthetic training data; it does not guarantee calibrated "
                    "field probabilities on real geotechnical sites."
                ),
                "brier_score": round(brier, 4),
                "prob_true": [round(float(p), 4) for p in prob_true],
                "prob_pred": [round(float(p), 4) for p in prob_pred],
            }

            # 3. Decision threshold tuning strictly on validation partition
            opt_thresh, opt_fb = optimize_threshold(
                self.y_val.values, y_val_proba, beta=self.beta
            )
            self.optimal_thresholds[name] = opt_thresh

            # 4. Compute comprehensive validation metrics
            val_preds_opt = (y_val_proba >= opt_thresh).astype(int)
            val_metrics = compute_metrics(
                self.y_val.values, val_preds_opt, y_val_proba, beta=self.beta
            )
            val_metrics["optimal_threshold"] = opt_thresh
            val_metrics["fbeta_at_opt_thresh"] = opt_fb
            val_metrics["brier_score"] = round(brier, 4)

            self.validation_metrics[name] = val_metrics

        return self.validation_metrics

    def select_best_model(self) -> Tuple[str, Any, float]:
        """
        Select the winning model exclusively by validation F-beta at the optimal threshold.
        Test-set metrics are completely unaccessed.
        """
        if not self.validation_metrics:
            raise ValueError("Validation metrics not available. Call calibrate_and_tune_thresholds() first.")

        best_name = max(
            self.validation_metrics,
            key=lambda m: self.validation_metrics[m]["fbeta_score"],
        )
        self.best_model_name = best_name
        best_model = self.calibrated_models.get(best_name, self.trained_models[best_name])
        best_fbeta = self.validation_metrics[best_name]["fbeta_score"]

        return best_name, best_model, best_fbeta

    def evaluate_on_test_holdout(self) -> Dict[str, Dict[str, Any]]:
        """
        Perform a single final evaluation on the isolated test holdout partition (X_test, y_test).
        Uses the trained & calibrated model and validation-selected decision threshold.

        HOLDOUT PROTECTION:
        - Strictly evaluates ONLY the validation-selected winning model and the Dummy baseline.
        - Candidate-model overrides and repeated exploratory holdout evaluations are prohibited.
        """
        if getattr(self, "_holdout_evaluated", False):
            raise RuntimeError(
                "Final holdout evaluation has already been executed for this MLEngine instance. "
                "Repeated holdout evaluation is prohibited."
            )

        if self.X_test is None or self.y_test is None:
            raise ValueError("Test holdout partition not available.")

        if not self.best_model_name:
            self.select_best_model()

        if self.best_model_name not in self.trained_models:
            raise ValueError(
                f"Validation-selected model '{self.best_model_name}' does not exist in trained_models."
            )

        models_to_eval = [self.best_model_name]

        # Baseline Dummy Classifier for benchmark comparison
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(self.X_train, self.y_train)
        dummy_preds = dummy.predict(self.X_test)
        self.test_metrics = {
            "Dummy Baseline": compute_metrics(
                self.y_test.values, dummy_preds, None, beta=self.beta
            )
        }
        self.test_metrics["Dummy Baseline"]["optimal_threshold"] = 0.5

        raw_input_cols = [c for c in self.raw_test_df.columns if c not in {self.pipeline.target_column, "slope_failure", "vibration_risk", "ppv_mm_s"}]

        for name in models_to_eval:
            model = self.calibrated_models.get(name, self.trained_models[name])
            opt_thresh = self.optimal_thresholds.get(name, 0.5)

            if isinstance(model, CalibratedClassifierCV):
                y_test_proba = model.predict_proba(self.raw_test_df[raw_input_cols])[:, 1]
            elif hasattr(model, "predict_proba"):
                y_test_proba = model.predict_proba(self.X_test)[:, 1]
            else:
                y_test_proba = model.predict(self.X_test).astype(float)

            test_preds = (y_test_proba >= opt_thresh).astype(int)
            metrics = compute_metrics(
                self.y_test.values, test_preds, y_test_proba, beta=self.beta
            )
            metrics["optimal_threshold"] = opt_thresh

            # Store downsampled ROC curve for final reporting without recalculating on dashboard requests
            try:
                fpr, tpr, _ = roc_curve(self.y_test.values, y_test_proba)
                step = max(1, len(fpr) // 100)
                metrics["roc_curve"] = {
                    "fpr": [round(float(v), 4) for v in fpr[::step]],
                    "tpr": [round(float(v), 4) for v in tpr[::step]],
                    "auc": metrics.get("roc_auc"),
                }
            except Exception:
                metrics["roc_curve"] = None

            self.test_metrics[name] = metrics

        self._holdout_evaluated = True
        return self.test_metrics

    def explain_global_importance(
        self,
        model_name: Optional[str] = None,
        n_repeats: int = 5,
    ) -> Dict[str, Any]:
        """
        Compute global feature importance:
        1. Inherent model importance (tree feature_importances_ or linear coef_ magnitude)
        2. Permutation feature importance on the validation partition (never test set)
        """
        if model_name is None:
            if not self.best_model_name:
                self.select_best_model()
            model_name = self.best_model_name

        raw_model = self.trained_models[model_name]
        calibrated_model = self.calibrated_models.get(model_name, raw_model)

        # 1. Inherent importance
        inherent_imp = {}
        if hasattr(raw_model, "feature_importances_"):
            vals = raw_model.feature_importances_
            inherent_imp = {
                name: round(float(v), 5)
                for name, v in sorted(zip(self.feature_names, vals), key=lambda x: x[1], reverse=True)
            }
        elif hasattr(raw_model, "coef_"):
            vals = np.abs(raw_model.coef_[0])
            inherent_imp = {
                name: round(float(v), 5)
                for name, v in sorted(zip(self.feature_names, vals), key=lambda x: x[1], reverse=True)
            }

        # 2. Permutation importance evaluated strictly on VALIDATION partition
        perm_res = permutation_importance(
            raw_model,
            self.X_val,
            self.y_val,
            n_repeats=n_repeats,
            random_state=self.random_state,
            scoring="recall",
        )
        perm_imp = {
            name: {
                "mean": round(float(m), 5),
                "std": round(float(s), 5),
            }
            for name, m, s in sorted(
                zip(self.feature_names, perm_res.importances_mean, perm_res.importances_std),
                key=lambda x: x[1],
                reverse=True,
            )
        }

        return {
            "model_name": model_name,
            "inherent_importance": inherent_imp,
            "permutation_importance_val": perm_imp,
            "disclaimer": (
                "Feature importance reflects statistical association within this dataset "
                "and does not establish physical geotechnical causation."
            ),
        }

    def explain_instance(
        self,
        instance_idx: int = 0,
        model_name: Optional[str] = None,
        partition: str = "val",
        raw_input: Optional[Union[pd.DataFrame, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Generate technically sound localized explanations based on actual model-specific
        mathematical methods, restricted strictly to validation observations or fresh
        user-provided inputs (test partition access is prohibited):
        - Logistic Regression: computes base-model log-odds contributions (w_i * x_i),
          explicitly reports the intercept, base-model log-odds, base-model probability,
          and calibrated probability (without equating log-odds to calibrated probability deltas).
        - Decision Tree / Random Forest: computes exact Saabas tree-path probability
          contributions using decision_path() and node probabilities.
        - Other tree ensembles (e.g. HistGradientBoosting / GradientBoosting without SHAP):
          returns global feature importance without inventing local directional contributions.
        """
        if partition != "val":
            raise ValueError(
                f"Interactive explanations cannot access partition '{partition}'. "
                "Only 'val' or fresh user-provided inputs (raw_input) are permitted."
            )

        if model_name is None:
            if not self.best_model_name:
                self.select_best_model()
            model_name = self.best_model_name

        raw_model = self.trained_models[model_name]
        calibrated_model = self.calibrated_models.get(model_name, raw_model)
        thresh = self.optimal_thresholds.get(model_name, 0.5)

        if raw_input is not None:
            if isinstance(raw_input, dict):
                raw_row_df = pd.DataFrame([raw_input])
            elif isinstance(raw_input, pd.DataFrame):
                raw_row_df = raw_input.iloc[[0]].copy()
            else:
                raise TypeError("raw_input must be a dict or pandas DataFrame.")

            if self.pipeline is None or not self.pipeline.is_fitted_:
                raise RuntimeError("Preprocessing pipeline must be fitted before explaining fresh inputs.")

            transformed_df = self.pipeline.transform(raw_row_df)
            row = transformed_df.iloc[0]
            row_df = row.to_frame().T

            if isinstance(calibrated_model, CalibratedClassifierCV):
                raw_input_cols = [c for c in raw_row_df.columns if c not in {self.pipeline.target_column, "slope_failure", "vibration_risk", "ppv_mm_s"}]
                proba = float(calibrated_model.predict_proba(raw_row_df[raw_input_cols])[0][1])
            elif hasattr(calibrated_model, "predict_proba"):
                proba = float(calibrated_model.predict_proba(row_df)[0][1])
            else:
                proba = 0.5

            effective_partition = "fresh_input"
            actual = None
            actual_label = None
        else:
            if self.X_val is None or self.y_val is None:
                raise ValueError("Validation partition not available.")

            row = self.X_val.iloc[instance_idx]
            row_df = row.to_frame().T

            if isinstance(calibrated_model, CalibratedClassifierCV) and self.raw_val_df is not None:
                raw_input_cols = [c for c in self.raw_val_df.columns if c not in {self.pipeline.target_column, "slope_failure", "vibration_risk", "ppv_mm_s"}]
                raw_row_df = self.raw_val_df.iloc[[instance_idx]][raw_input_cols]
                proba = float(calibrated_model.predict_proba(raw_row_df)[0][1])
            elif hasattr(calibrated_model, "predict_proba"):
                proba = float(calibrated_model.predict_proba(row_df)[0][1])
            else:
                proba = 0.5

            effective_partition = "val"
            actual = int(self.y_val.iloc[instance_idx])
            actual_label = "FAILURE" if actual == 1 else "SAFE"

        pred = 1 if proba >= thresh else 0

        result: Dict[str, Any] = {
            "model_name": model_name,
            "partition": effective_partition,
            "instance_idx": instance_idx if raw_input is None else None,
            "predicted_class": pred,
            "predicted_label": "FAILURE" if pred == 1 else "SAFE",
            "actual_class": actual,
            "actual_label": actual_label,
            "failure_probability": round(proba, 4),
            "calibrated_probability": round(proba, 4),
            "decision_threshold": thresh,
            "disclaimer": (
                "Feature contributions represent the mathematical impact of inputs on the "
                "base model decision function and do not constitute physical causal proof."
            ),
        }

        if hasattr(raw_model, "coef_"):
            # Logistic Regression: exact base-model log-odds contributions (w_i * x_i)
            weights = raw_model.coef_[0]
            intercept = float(raw_model.intercept_[0]) if hasattr(raw_model, "intercept_") else 0.0
            feature_contributions = weights * row.values
            base_log_odds = float(intercept + np.sum(feature_contributions))
            base_prob = float(1.0 / (1.0 + np.exp(-np.clip(base_log_odds, -500, 500))))

            contributions = []
            for feat, val, weight, contrib in zip(self.feature_names, row.values, weights, feature_contributions):
                contributions.append({
                    "feature": feat,
                    "value": round(float(val), 4),
                    "coefficient": round(float(weight), 4),
                    "model_contribution": round(float(contrib), 4),
                    "contribution_unit": "base_model_log_odds",
                    "direction": "INCREASES_LOG_ODDS" if contrib > 0 else "DECREASES_LOG_ODDS",
                })
            contributions = sorted(contributions, key=lambda x: abs(x["model_contribution"]), reverse=True)[:5]

            result["explanation_method"] = "linear_log_odds_contributions"
            result["intercept"] = round(intercept, 4)
            result["base_model_log_odds"] = round(base_log_odds, 4)
            result["base_model_probability"] = round(base_prob, 4)
            result["top_model_contributions"] = contributions
            result["calibration_note"] = (
                "Contributions are additive terms in the base Logistic Regression log-odds "
                "(log_odds = intercept + sum(w_i * x_i)). They do not directly equal changes "
                "in the calibrated failure probability."
            )
        elif isinstance(raw_model, DecisionTreeClassifier):
            base_val, contribs = _compute_single_tree_path_contributions(raw_model, row.values)
            contributions = []
            for feat, val, contrib in zip(self.feature_names, row.values, contribs):
                contributions.append({
                    "feature": feat,
                    "value": round(float(val), 4),
                    "model_contribution": round(float(contrib), 4),
                    "contribution_unit": "tree_path_probability_delta",
                    "direction": "INCREASES_FAILURE_RISK" if contrib > 0 else "DECREASES_FAILURE_RISK",
                })
            contributions = sorted(contributions, key=lambda x: abs(x["model_contribution"]), reverse=True)[:5]

            result["explanation_method"] = "exact_tree_path_saabas"
            result["base_value"] = round(float(base_val), 4)
            result["base_model_probability"] = round(float(base_val + np.sum(contribs)), 4)
            result["top_model_contributions"] = contributions
        elif isinstance(raw_model, RandomForestClassifier):
            base_vals = []
            all_contribs = np.zeros(len(self.feature_names), dtype=float)
            for est in raw_model.estimators_:
                b_val, c_arr = _compute_single_tree_path_contributions(est, row.values)
                base_vals.append(b_val)
                all_contribs += c_arr
            n_trees = max(1, len(raw_model.estimators_))
            mean_base = float(np.mean(base_vals))
            mean_contribs = all_contribs / n_trees

            contributions = []
            for feat, val, contrib in zip(self.feature_names, row.values, mean_contribs):
                contributions.append({
                    "feature": feat,
                    "value": round(float(val), 4),
                    "model_contribution": round(float(contrib), 4),
                    "contribution_unit": "forest_path_probability_delta",
                    "direction": "INCREASES_FAILURE_RISK" if contrib > 0 else "DECREASES_FAILURE_RISK",
                })
            contributions = sorted(contributions, key=lambda x: abs(x["model_contribution"]), reverse=True)[:5]

            result["explanation_method"] = "exact_tree_path_saabas"
            result["base_value"] = round(mean_base, 4)
            result["base_model_probability"] = round(float(mean_base + np.sum(mean_contribs)), 4)
            result["top_model_contributions"] = contributions
        elif hasattr(raw_model, "feature_importances_") or (self.X_val is not None and self.y_val is not None):
            # Fallback for gradient-boosted tree ensembles when SHAP is unavailable:
            # return global feature importance without inventing local directional contributions.
            if hasattr(raw_model, "feature_importances_"):
                imp_values = raw_model.feature_importances_
            else:
                perm_res = permutation_importance(
                    raw_model,
                    self.X_val,
                    self.y_val,
                    n_repeats=2,
                    random_state=self.random_state,
                    scoring="recall",
                )
                imp_values = perm_res.importances_mean

            global_imp = [
                {"feature": feat, "global_importance": round(float(imp), 5)}
                for feat, imp in sorted(
                    zip(self.feature_names, imp_values),
                    key=lambda x: x[1],
                    reverse=True,
                )[:5]
            ]
            result["explanation_method"] = "global_feature_importance_fallback"
            result["top_model_contributions"] = []
            result["global_feature_importance"] = global_imp
            result["note"] = (
                "Local tree-path contributions are not available for this ensemble without SHAP; "
                "returning global feature importances without invented local directional effects."
            )
        else:
            result["explanation_method"] = "unavailable"
            result["top_model_contributions"] = []

        return result

    def save_artifacts(
        self,
        model_filename: str = "best_model_bundle.pkl",
        results_filename: str = "evaluation_summary.json",
    ) -> Dict[str, Path]:
        """Serialize trained pipeline, calibrated models, thresholds, partition metadata, and metrics."""
        if not self.best_model_name:
            self.select_best_model()

        partition_metadata = {
            "task": self.task,
            "target_column": self.pipeline.target_column,
            "raw_feature_columns": list(self.pipeline.feature_columns),
            "feature_names": list(self.feature_names),
            "train_indices": list(self.X_train.index),
            "val_indices": list(self.X_val.index),
            "test_indices": list(self.X_test.index),
        }

        import joblib
        import sklearn

        environment_metadata = {
            "python_version": sys.version.split()[0],
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "joblib_version": joblib.__version__,
        }

        bundle = {
            "stage": "Stage 2 ML Engine",
            "environment_metadata": environment_metadata,
            "best_model_name": self.best_model_name,
            "pipeline": self.pipeline,
            "feature_names": self.feature_names,
            "partition_metadata": partition_metadata,
            "trained_models": self.trained_models,
            "calibrated_models": self.calibrated_models,
            "optimal_thresholds": self.optimal_thresholds,
            "cv_results": self.cv_results,
            "calibration_diagnostics": self.calibration_diagnostics,
            "validation_metrics": self.validation_metrics,
            "test_metrics": self.test_metrics,
        }

        bundle_path = self.models_dir / model_filename
        with open(bundle_path, "wb") as f:
            pickle.dump(bundle, f)

        summary = {
            "environment_metadata": environment_metadata,
            "best_model_name": self.best_model_name,
            "optimal_threshold": self.optimal_thresholds.get(self.best_model_name, 0.5),
            "cv_results": self.cv_results,
            "calibration_diagnostics": self.calibration_diagnostics,
            "validation_metrics": self.validation_metrics,
            "test_metrics": self.test_metrics,
        }

        results_path = self.results_dir / results_filename
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return {"bundle_path": bundle_path, "results_path": results_path}

    @classmethod
    def load_bundle(cls, bundle_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Load a serialized model bundle with strict schema, partition-metadata,
        model-reference, and scikit-learn version compatibility validation.
        """
        import sklearn

        bundle_path = Path(bundle_path)
        if not bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {bundle_path}")

        try:
            with open(bundle_path, "rb") as f:
                bundle = pickle.load(f)
        except (AttributeError, ModuleNotFoundError, pickle.UnpicklingError, EOFError, TypeError) as exc:
            raise ValueError(
                f"Incompatible or corrupted model artifact ({type(exc).__name__}: {exc}). "
                f"Current runtime: Python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}. "
                "Install pinned requirements (scikit-learn==1.4.2) or regenerate the bundle via "
                "'python scripts/run_stage2_training.py'."
            ) from exc

        if not isinstance(bundle, dict):
            raise ValueError("Corrupt or incompatible bundle: root object must be a dictionary.")

        required_keys = [
            "best_model_name",
            "pipeline",
            "calibrated_models",
            "optimal_thresholds",
            "feature_names",
            "partition_metadata",
        ]
        for k in required_keys:
            if k not in bundle:
                raise ValueError(f"Corrupt or incompatible bundle: missing '{k}'")

        env_meta = bundle.get("environment_metadata")
        if isinstance(env_meta, dict) and "scikit_learn_version" in env_meta:
            saved_sk = env_meta["scikit_learn_version"]
            if saved_sk != sklearn.__version__:
                raise ValueError(
                    f"Model artifact scikit-learn version mismatch: saved with {saved_sk}, "
                    f"but running {sklearn.__version__}. Regenerate via 'python scripts/run_stage2_training.py' "
                    f"or use scikit-learn=={saved_sk}."
                )

        best_name = bundle["best_model_name"]
        if not best_name or best_name not in bundle["calibrated_models"]:
            raise ValueError(
                f"Corrupt or incompatible bundle: best_model_name '{best_name}' missing from calibrated_models."
            )
        if best_name not in bundle["optimal_thresholds"]:
            raise ValueError(
                f"Corrupt or incompatible bundle: best_model_name '{best_name}' missing from optimal_thresholds."
            )

        pipeline = bundle["pipeline"]
        if not getattr(pipeline, "is_fitted_", False):
            raise ValueError("Corrupt or incompatible bundle: saved preprocessing pipeline is not fitted.")
        if list(pipeline.feature_names_out) != list(bundle["feature_names"]):
            raise ValueError("Corrupt or incompatible bundle: pipeline feature_names_out mismatch.")

        meta = bundle["partition_metadata"]
        for mk in ["task", "target_column", "feature_names", "train_indices", "val_indices", "test_indices"]:
            if mk not in meta:
                raise ValueError(f"Corrupt or incompatible partition_metadata: missing '{mk}'")

        return bundle
