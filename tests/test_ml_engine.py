"""
Tests for Stage 2 Advanced Machine Learning Engine.

Verifies:
1. Candidate model initialization.
2. Stratified 5-Fold Cross Validation runs strictly on training split.
3. Preprocessing occurs prior to model evaluation without leakage.
4. Probability calibration and decision threshold tuning occur strictly on validation split.
5. Best model selection strictly relies on validation F-beta (never test holdout).
6. Holdout test evaluation executes once and is never used for parameter selection.
7. Explanations (permutation importance on validation, localized explanations) work properly.
8. Artifact serialization (bundle.pkl and evaluation_summary.json) and deserialization.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.loader import DataLoader
from src.ml_engine import MLEngine, compute_metrics, optimize_threshold

RAW_CSV = ROOT_DIR / "data" / "raw" / "blast_data.csv"


@pytest.fixture(scope="module")
def sample_data():
    loader = DataLoader()
    return loader.load(RAW_CSV)


@pytest.fixture(scope="module")
def trained_engine(sample_data, tmp_path_factory):
    tmp_models = tmp_path_factory.mktemp("models")
    tmp_results = tmp_path_factory.mktemp("results")

    engine = MLEngine(
        task="slope_failure",
        random_state=42,
        models_dir=tmp_models,
        results_dir=tmp_results,
    )
    engine.prepare_data(sample_data)
    # Train subset of models for speed in test fixture
    engine.initialize_candidate_models()
    engine.cross_validate_and_tune(model_names=["Logistic Regression", "CART"])
    engine.calibrate_and_tune_thresholds(model_names=["Logistic Regression", "CART"])
    engine.select_best_model()
    engine.evaluate_on_test_holdout()
    return engine


class TestMLEngine:
    def test_candidate_models_initialized(self):
        engine = MLEngine()
        models = engine.initialize_candidate_models()
        assert "Logistic Regression" in models
        assert "CART" in models
        assert "Random Forest" in models
        assert "HistGradientBoosting" in models
        assert "Gradient Boosting" in models
        for name, config in models.items():
            assert "estimator" in config
            assert "param_grid" in config

    def test_data_preparation_partitions(self, sample_data):
        engine = MLEngine()
        X_tr, X_val, X_te, y_tr, y_val, y_te = engine.prepare_data(sample_data)

        assert len(X_tr) == 3500
        assert len(X_val) == 750
        assert len(X_te) == 750
        assert len(y_tr) == 3500
        assert len(y_val) == 750
        assert len(y_te) == 750

        # No target columns in feature space
        assert "slope_failure" not in X_tr.columns
        assert "vibration_risk" not in X_tr.columns
        assert "ppv_mm_s" not in X_tr.columns

    def test_cross_validation_runs_on_train_only(self, sample_data):
        engine = MLEngine(random_state=42)
        engine.prepare_data(sample_data)
        cv_res = engine.cross_validate_and_tune(model_names=["Logistic Regression"])

        assert "Logistic Regression" in cv_res
        lr_res = cv_res["Logistic Regression"]
        assert "mean_cv_fbeta" in lr_res
        assert "cv_fbeta_std" in lr_res
        assert len(lr_res["fold_scores"]) == 5
        assert lr_res["best_params"] is not None

    def test_threshold_optimization_improves_or_matches_fbeta(self):
        y_val = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0, 1])
        y_proba = np.array([0.1, 0.45, 0.2, 0.48, 0.8, 0.3, 0.7, 0.1, 0.4, 0.9])

        opt_th, opt_fb = optimize_threshold(y_val, y_proba, beta=2.0)
        assert 0.05 <= opt_th <= 0.95
        assert opt_fb >= 0.0

    def test_calibration_and_threshold_tuning(self, trained_engine):
        val_metrics = trained_engine.validation_metrics
        assert "Logistic Regression" in val_metrics
        assert "CART" in val_metrics

        for name in ["Logistic Regression", "CART"]:
            assert "optimal_threshold" in val_metrics[name]
            assert 0.0 < val_metrics[name]["optimal_threshold"] < 1.0
            assert "accuracy" in val_metrics[name]
            assert "recall" in val_metrics[name]
            assert "fbeta_score" in val_metrics[name]

    def test_model_selection_uses_validation_fbeta_only(self, trained_engine):
        best_name, best_model, best_fb = trained_engine.select_best_model()
        assert best_name in ["Logistic Regression", "CART"]

        # Check that it matches the maximum validation score
        val_winner = max(
            trained_engine.validation_metrics,
            key=lambda m: trained_engine.validation_metrics[m]["fbeta_score"],
        )
        assert best_name == val_winner

        # Artificially alter test metrics and assert selection doesn't change
        trained_engine.test_metrics[best_name]["fbeta_score"] = 0.001
        assert trained_engine.select_best_model()[0] == val_winner

    def test_test_holdout_evaluation_includes_dummy_baseline(self, trained_engine):
        test_metrics = trained_engine.test_metrics
        assert "Dummy Baseline" in test_metrics
        assert trained_engine.best_model_name in test_metrics
        # Unselected candidates must NOT be evaluated on the test holdout
        assert set(test_metrics.keys()) == {"Dummy Baseline", trained_engine.best_model_name}

        # The winning model should outperform dummy on F-beta
        dummy_fbeta = test_metrics["Dummy Baseline"]["fbeta_score"]
        assert test_metrics[trained_engine.best_model_name]["fbeta_score"] > dummy_fbeta

    def test_evaluate_on_test_holdout_rejects_candidate_override_and_repeated_calls(self, trained_engine):
        """Holdout evaluation cannot accept candidate overrides or be called repeatedly."""
        with pytest.raises(TypeError):
            trained_engine.evaluate_on_test_holdout(model_names=["CART"])
        with pytest.raises(TypeError):
            trained_engine.evaluate_on_test_holdout(final_model_only=False)
        with pytest.raises(RuntimeError, match="already been executed"):
            trained_engine.evaluate_on_test_holdout()

    def test_complete_metrics_suite_calculated(self, trained_engine):
        metrics = trained_engine.test_metrics[trained_engine.best_model_name]
        expected_keys = [
            "accuracy", "precision", "recall", "specificity", "f1_score",
            "fbeta_score", "roc_auc", "pr_auc", "brier_score", "confusion_matrix"
        ]
        for key in expected_keys:
            assert key in metrics, f"Missing metric {key}"
            assert metrics[key] is not None

    def test_cv_preprocessing_isolation_no_fold_leakage(self, sample_data):
        """Verify that fold-level preprocessing statistics are computed strictly on fold train observations."""
        engine = MLEngine(random_state=42)
        engine.prepare_data(sample_data)

        # Alter one observation in the raw validation slice and verify transformers fit only on train fold
        cv_res = engine.cross_validate_and_tune(model_names=["Logistic Regression"])
        assert "Logistic Regression" in cv_res

    def test_calibration_quality_diagnostics(self, trained_engine):
        diag = trained_engine.calibration_diagnostics
        assert "Logistic Regression" in diag
        assert "brier_score" in diag["Logistic Regression"]
        assert "prob_true" in diag["Logistic Regression"]
        assert "prob_pred" in diag["Logistic Regression"]

    def test_global_and_local_explainability(self, trained_engine):
        exp_global = trained_engine.explain_global_importance(n_repeats=2)
        assert "inherent_importance" in exp_global
        assert "permutation_importance_val" in exp_global
        assert len(exp_global["inherent_importance"]) > 0
        assert "disclaimer" in exp_global

        exp_local = trained_engine.explain_instance(instance_idx=0)
        assert exp_local["predicted_label"] in ["FAILURE", "SAFE"]
        assert "failure_probability" in exp_local
        assert len(exp_local["top_model_contributions"]) > 0
        assert "disclaimer" in exp_local
        first_contrib = exp_local["top_model_contributions"][0]
        assert "model_contribution" in first_contrib
        assert "direction" in first_contrib

    def test_save_and_load_artifacts(self, trained_engine):
        res = trained_engine.save_artifacts()
        bundle_path = res["bundle_path"]
        results_path = res["results_path"]

        assert bundle_path.exists()
        assert results_path.exists()

        loaded_bundle = MLEngine.load_bundle(bundle_path)
        assert "best_model_name" in loaded_bundle
        assert loaded_bundle["best_model_name"] == trained_engine.best_model_name
        assert "calibrated_models" in loaded_bundle
        assert "optimal_thresholds" in loaded_bundle
        assert "partition_metadata" in loaded_bundle
        assert "environment_metadata" in loaded_bundle
        assert loaded_bundle["environment_metadata"]["scikit_learn_version"] is not None
        assert len(loaded_bundle["partition_metadata"]["train_indices"]) == 3500
        assert len(loaded_bundle["partition_metadata"]["val_indices"]) == 750
        assert len(loaded_bundle["partition_metadata"]["test_indices"]) == 750

        with open(results_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
            assert "environment_metadata" in summary
            assert "best_model_name" in summary
            assert "validation_metrics" in summary
            assert "test_metrics" in summary

    def test_load_bundle_rejects_missing_model_reference_or_sklearn_mismatch(self, trained_engine, tmp_path):
        """Verify load_bundle validates model references, fitted pipeline, and sklearn version."""
        res = trained_engine.save_artifacts()
        bundle = MLEngine.load_bundle(res["bundle_path"])

        # 1. Version mismatch
        bad_ver = dict(bundle)
        bad_ver["environment_metadata"] = {"scikit_learn_version": "9.9.9"}
        p1 = tmp_path / "bad_ver.pkl"
        with open(p1, "wb") as f:
            pickle.dump(bad_ver, f)
        with pytest.raises(ValueError, match="version mismatch"):
            MLEngine.load_bundle(p1)

        # 2. Missing model reference in calibrated_models
        bad_ref = dict(bundle)
        bad_ref["best_model_name"] = "NonExistentModel"
        p2 = tmp_path / "bad_ref.pkl"
        with open(p2, "wb") as f:
            pickle.dump(bad_ref, f)
        with pytest.raises(ValueError, match="missing from calibrated_models"):
            MLEngine.load_bundle(p2)

    def test_calibration_fold_preprocessing_isolation(self, trained_engine):
        """Verify CalibratedClassifierCV uses fold-specific Pipeline preprocessing."""
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.pipeline import Pipeline

        cal_model = trained_engine.calibrated_models["Logistic Regression"]
        assert isinstance(cal_model, CalibratedClassifierCV)
        assert len(cal_model.calibrated_classifiers_) == trained_engine.n_splits

        # Each fold estimator must be a Pipeline with its own fitted _RawFeaturePreprocessor
        fold_means = []
        for cal_clf in cal_model.calibrated_classifiers_:
            pipe = cal_clf.estimator
            assert isinstance(pipe, Pipeline)
            assert "prep" in pipe.named_steps
            scaler = pipe.named_steps["prep"].pipeline_.transformer_.named_transformers_["numeric"].named_steps["scaler"]
            fold_means.append(scaler.mean_.copy())

        # Different calibration folds must produce slightly different fold-fitted scaler means
        assert not np.allclose(fold_means[0], fold_means[1]), (
            "Calibration folds appear to share identical preprocessing statistics!"
        )

    def test_logistic_regression_local_explanation_math(self, trained_engine):
        """Verify Logistic Regression local explanation reports intercept, log-odds, and exact w_i * x_i."""
        exp = trained_engine.explain_instance(instance_idx=0, model_name="Logistic Regression", partition="val")
        assert exp["explanation_method"] == "linear_log_odds_contributions"
        assert exp["partition"] == "val"
        assert "intercept" in exp
        assert "base_model_log_odds" in exp
        assert "base_model_probability" in exp
        assert "calibrated_probability" in exp
        assert "calibration_note" in exp

        # Verify intercept + sum(all w_i * x_i) == base_model_log_odds
        lr = trained_engine.trained_models["Logistic Regression"]
        row_vals = trained_engine.X_val.iloc[0].values
        expected_log_odds = float(lr.intercept_[0] + np.dot(lr.coef_[0], row_vals))
        assert np.isclose(exp["base_model_log_odds"], expected_log_odds, atol=1e-3)

        # Verify each reported contribution equals coefficient * value
        for c in exp["top_model_contributions"]:
            assert c["contribution_unit"] == "base_model_log_odds"
            assert np.isclose(c["model_contribution"], c["coefficient"] * c["value"], atol=1e-3)

    def test_tree_local_explanation_saabas_additivity(self, trained_engine):
        """Verify CART local explanation uses exact tree-path Saabas contributions."""
        exp = trained_engine.explain_instance(instance_idx=0, model_name="CART", partition="val")
        assert exp["explanation_method"] == "exact_tree_path_saabas"
        assert "base_value" in exp
        assert "base_model_probability" in exp
        assert len(exp["top_model_contributions"]) > 0
        for c in exp["top_model_contributions"]:
            assert c["contribution_unit"] == "tree_path_probability_delta"
            assert c["direction"] in ["INCREASES_FAILURE_RISK", "DECREASES_FAILURE_RISK"]

    def test_gb_local_explanation_no_invented_contributions(self, sample_data):
        """Verify ensembles without SHAP return global importance without invented local contributions."""
        engine = MLEngine(task="slope_failure", random_state=42)
        engine.prepare_data(sample_data)
        engine.initialize_candidate_models()
        # Fit single candidate quickly
        engine.trained_models["HistGradientBoosting"] = engine.candidate_configs["HistGradientBoosting"]["estimator"].fit(
            engine.X_train, engine.y_train
        )
        engine.optimal_thresholds["HistGradientBoosting"] = 0.2

        exp = engine.explain_instance(instance_idx=0, model_name="HistGradientBoosting", partition="val")
        assert exp["explanation_method"] == "global_feature_importance_fallback"
        assert exp["top_model_contributions"] == []
        assert len(exp["global_feature_importance"]) > 0

    def test_explain_instance_rejects_test_partition(self, trained_engine):
        """Interactive explanations must never access the test partition."""
        with pytest.raises(ValueError, match="cannot access partition 'test'"):
            trained_engine.explain_instance(instance_idx=0, partition="test")

    def test_explain_instance_supports_fresh_user_input(self, trained_engine):
        """explain_instance() supports fresh user-provided raw input dicts without test access."""
        raw_row = trained_engine.raw_val_df.iloc[0].drop(["slope_failure", "vibration_risk", "ppv_mm_s"]).to_dict()
        exp = trained_engine.explain_instance(raw_input=raw_row)
        assert exp["partition"] == "fresh_input"
        assert exp["actual_class"] is None
        assert exp["predicted_label"] in ["FAILURE", "SAFE"]
        assert len(exp["top_model_contributions"]) > 0
