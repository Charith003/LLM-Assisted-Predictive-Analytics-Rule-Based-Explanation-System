"""
Integration Tests: Dashboard & Web Server Endpoints
===================================================
Tests for the dashboard training workflow in app.py.

Verifies:
  - api_train() uses PreprocessingPipeline
  - Legacy DataPreprocessor is NOT called during training
  - Train, validation, and test partitions are disjoint
  - Feature columns do not contain target columns
  - Model selection is conducted exclusively via validation F-beta (no test leakage)
  - Changing test-set scores does not change the selected model
  - Dashboard metric selection uses the stored validation-selected model
  - Feature importance uses the validation-selected model
  - LLM explanations use the same validation-selected model
  - Existing model training endpoints continue working
  - Dashboard metrics are JSON-serializable
  - Prediction explanations use matching feature names
"""

import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

import sys
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app
from src.data.preprocessing import PreprocessingPipeline
from src.data_preprocessing import DataPreprocessor

RAW_CSV = PROJECT_ROOT / "data" / "raw" / "blast_data.csv"


@pytest.fixture(autouse=True)
def setup_app_state(tmp_path, monkeypatch):
    """Ensure app.STATE points to the raw dataset and is reset between tests."""
    monkeypatch.setattr(app, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(app, "RESULTS_DIR", tmp_path)
    app.STATE["data_path"] = RAW_CSV
    app.STATE["trained"] = False
    app.STATE["models"] = {}
    app.STATE["results"] = {}
    app.STATE["val_results"] = {}
    app.STATE["optimal_thresholds"] = {}
    app.STATE["best_model_name"] = None
    app.STATE["llm_rules"] = None
    app.STATE["X_train"] = None
    app.STATE["X_val"] = None
    app.STATE["X_test"] = None
    app.STATE["y_train"] = None
    app.STATE["y_val"] = None
    app.STATE["y_test"] = None
    app.STATE["raw_train_df"] = None
    app.STATE["raw_val_df"] = None
    app.STATE["partition_metadata"] = None
    app.STATE["feature_names"] = []
    app.STATE["pipeline"] = None
    app.STATE["preprocessor"] = None
    app.STATE["stage2_bundle"] = None
    app.STATE["stage2_active"] = False


class TestDashboardIntegration:
    """Integration test suite for the dashboard training pipeline."""

    def test_api_train_uses_new_pipeline(self):
        """api_train() must use Stage 2 MLEngine and PreprocessingPipeline."""
        payload = json.dumps({"models": ["Logistic Regression"]})
        resp = app.api_train(payload)

        assert resp["ok"] is True
        assert "Stage 2 MLEngine" in resp["message"]
        assert app.STATE["stage2_active"] is True
        assert isinstance(app.STATE["pipeline"], PreprocessingPipeline)
        assert isinstance(app.STATE["preprocessor"], PreprocessingPipeline)
        assert app.STATE["pipeline"].is_fitted_ is True

    def test_no_legacy_preprocessing_path_used(self, monkeypatch):
        """Verify DataPreprocessor.full_pipeline is never called during training."""
        called = False

        def mock_full_pipeline(*args, **kwargs):
            nonlocal called
            called = True
            raise RuntimeError("Legacy DataPreprocessor.full_pipeline should not be called!")

        monkeypatch.setattr(DataPreprocessor, "full_pipeline", mock_full_pipeline)

        payload = json.dumps({"models": ["CART"]})
        resp = app.api_train(payload)

        assert resp["ok"] is True
        assert called is False, "Legacy DataPreprocessor was invoked during api_train!"

    def test_train_val_test_partitions_remain_separate(self):
        """Train, validation, and test sets must have strictly disjoint indices, with test holdout protected."""
        payload = json.dumps({"models": ["Logistic Regression"]})
        app.api_train(payload)

        meta = app.STATE["partition_metadata"]
        assert meta is not None
        assert app.STATE["X_train"] is not None
        assert app.STATE["X_val"] is not None
        assert app.STATE["X_test"] is None
        assert app.STATE["y_test"] is None

        idx_train = set(meta["train_indices"])
        idx_val = set(meta["val_indices"])
        idx_test = set(meta["test_indices"])

        assert idx_train.isdisjoint(idx_val), "Train and validation sets share sample indices!"
        assert idx_train.isdisjoint(idx_test), "Train and test sets share sample indices!"
        assert idx_val.isdisjoint(idx_test), "Validation and test sets share sample indices!"
        assert len(idx_train) + len(idx_val) + len(idx_test) == 5000

    def test_feature_columns_do_not_contain_target_columns(self):
        """Neither X_train, X_val, nor feature_names should contain any target column."""
        payload = json.dumps({"models": ["CART"]})
        app.api_train(payload)

        targets_to_check = ["slope_failure", "vibration_risk", "ppv_mm_s"]

        for target in targets_to_check:
            assert target not in app.STATE["feature_names"]
            assert target not in app.STATE["X_train"].columns
            assert target not in app.STATE["X_val"].columns
        assert app.STATE["X_test"] is None

    def test_model_selection_via_validation_partition(self):
        """Model selection chooses the best model according exclusively to validation partition."""
        payload = json.dumps({"models": ["Logistic Regression", "CART", "Random Forest"]})
        resp = app.api_train(payload)

        assert resp["ok"] is True
        assert "best_model" in resp
        best_model = resp["best_model"]

        val_results = app.STATE["val_results"]
        expected_best = max(val_results, key=lambda m: val_results[m]["fbeta_score"])
        assert best_model == expected_best
        assert app.STATE["best_model_name"] == expected_best

    def test_changing_test_set_scores_does_not_change_selected_model(self):
        """Altering test-set scores must NEVER change the validation-selected best model."""
        payload = json.dumps({"models": ["Logistic Regression", "CART", "Random Forest"]})
        app.api_train(payload)

        orig_best = app.STATE["best_model_name"]
        val_winner = max(app.STATE["val_results"], key=lambda m: app.STATE["val_results"][m]["fbeta_score"])
        assert orig_best == val_winner

        # Other candidate models must NOT be evaluated on the test holdout
        other_models = [m for m in ["Logistic Regression", "CART", "Random Forest"] if m != orig_best]
        for other in other_models:
            assert other not in app.STATE["results"]

        # Artificially inflate Dummy Baseline test score to perfection
        app.STATE["results"]["Dummy Baseline"]["fbeta_score"] = 1.0
        app.STATE["results"]["Dummy Baseline"]["accuracy"] = 1.0

        # Verify that STATE["best_model_name"] remains the validation winner
        assert app.STATE["best_model_name"] == orig_best

        # Verify api_dashboard() reports metrics for the validation winner
        dash = app.api_dashboard()
        assert f"({orig_best})" in dash["metrics"][0]["label"]

        # Verify get_feature_data() uses the validation winner
        feat_data = app.get_feature_data()
        assert feat_data["model"] == orig_best

        # Verify api_llm_insights() uses the validation winner
        insights = app.api_llm_insights()
        assert insights["ok"] is True

    def test_api_train_does_not_evaluate_all_candidates_on_test_set(self):
        """api_train() evaluates all candidates on validation, but ONLY the winner + Dummy Baseline on test."""
        payload = json.dumps({"models": ["Logistic Regression", "CART", "Random Forest"]})
        resp = app.api_train(payload)
        assert resp["ok"] is True

        assert set(app.STATE["val_results"].keys()) == {"Logistic Regression", "CART", "Random Forest"}
        assert set(app.STATE["results"].keys()) == {"Dummy Baseline", app.STATE["best_model_name"]}
        assert set(resp["results"].keys()) == {"Dummy Baseline", resp["best_model"]}

    def test_dashboard_metric_selection_uses_stored_validation_model(self):
        """api_dashboard() uses the stored STATE['best_model_name'] and rejects unevaluated models."""
        payload = json.dumps({"models": ["Logistic Regression", "CART", "Random Forest"]})
        app.api_train(payload)

        orig_best = app.STATE["best_model_name"]
        dash = app.api_dashboard()
        assert dash["ok"] is True
        assert f"({orig_best})" in dash["metrics"][0]["label"]
        expected_acc = f"{app.STATE['results'][orig_best]['accuracy']:.3f}"
        assert dash["metrics"][0]["value"] == expected_acc

        # If best_model_name is pointed to an unevaluated candidate, api_dashboard returns an error
        other = [m for m in ["Logistic Regression", "CART", "Random Forest"] if m != orig_best][0]
        app.STATE["best_model_name"] = other
        err_dash = app.api_dashboard()
        assert err_dash["ok"] is False

    def test_feature_importance_uses_validation_selected_model(self):
        """get_feature_data() uses the stored STATE['best_model_name']."""
        payload = json.dumps({"models": ["Logistic Regression", "Random Forest"]})
        app.api_train(payload)

        # Force best_model_name to Random Forest
        app.STATE["best_model_name"] = "Random Forest"
        feat_data = app.get_feature_data()
        assert feat_data["model"] == "Random Forest"
        assert len(feat_data["names"]) <= 10
        assert len(feat_data["values"]) <= 10

    def test_llm_explanations_use_validation_selected_model(self):
        """api_llm_insights() prediction explanation uses STATE['best_model_name']."""
        payload = json.dumps({"models": ["Logistic Regression", "CART"]})
        app.api_train(payload)

        app.STATE["best_model_name"] = "Logistic Regression"
        insights = app.api_llm_insights()
        assert insights["ok"] is True
        assert "explanation" in insights
        assert insights["explanation"]["prediction"] in ["FAILURE", "SAFE"]

    def test_dashboard_endpoint_after_training(self):
        """api_dashboard() must return complete, serialized metrics and charts."""
        payload = json.dumps({"models": ["Logistic Regression", "Random Forest"]})
        app.api_train(payload)

        dash = app.api_dashboard()
        assert dash["ok"] is True
        assert "metrics" in dash
        assert len(dash["metrics"]) == 4
        assert "chart_labels" in dash
        assert "chart_data" in dash
        assert app.STATE["best_model_name"] in dash["chart_data"]
        assert "Dummy Baseline" in dash["chart_data"]
        assert isinstance(dash["cm_chart"], str)

        # Ensure fully JSON serializable
        serialized = json.dumps(dash)
        assert len(serialized) > 0

    def test_comparison_endpoint_after_training(self):
        """api_comparison() returns valid ROC curves and feature importance data."""
        payload = json.dumps({"models": ["Logistic Regression", "CART", "Random Forest"]})
        app.api_train(payload)

        comp = app.api_comparison()
        assert comp["ok"] is True
        assert "roc_data" in comp
        assert "feat_data" in comp

        feat_data = comp["feat_data"]
        assert "names" in feat_data
        assert "values" in feat_data
        assert len(feat_data["names"]) <= 10

        # Ensure every feature in importance list matches transformed feature names
        for feat_name in feat_data["names"]:
            assert feat_name in app.STATE["feature_names"]

        # Ensure JSON serializable
        serialized = json.dumps(comp)
        assert len(serialized) > 0

    def test_llm_insights_uses_matching_feature_names(self):
        """api_llm_insights() generates rules and explanations with matching features."""
        payload = json.dumps({"models": ["Random Forest"]})
        app.api_train(payload)

        insights = app.api_llm_insights()
        assert insights["ok"] is True
        assert "rules" in insights
        assert "tree_text" in insights
        assert "tree_accuracy" in insights
        assert "explanation" in insights

        explanation = insights["explanation"]
        assert "prediction" in explanation
        assert "confidence" in explanation
        assert "risk_factors" in explanation
        assert len(explanation["risk_factors"]) > 0

        # Features checked in explanation must exist in the pipeline feature names
        for factor in explanation["risk_factors"]:
            assert factor["feature"] in app.STATE["feature_names"]

        # Ensure JSON serializable
        serialized = json.dumps(insights)
        assert len(serialized) > 0

    def test_api_train_validation_error_handling(self):
        """api_train() gracefully rejects requests with no dataset or empty models."""
        app.STATE["data_path"] = None
        resp1 = app.api_train(json.dumps({"models": ["CART"]}))
        assert resp1["ok"] is False
        assert "Upload a dataset first" in resp1["message"]

        app.STATE["data_path"] = RAW_CSV
        resp2 = app.api_train(json.dumps({"models": []}))
        assert resp2["ok"] is False
        assert "Select at least one model" in resp2["message"]

    def test_missing_best_model_name_does_not_trigger_test_set_fallback(self):
        """Missing STATE['best_model_name'] must return clear error and never fall back to test-set scores."""
        payload = json.dumps({"models": ["Logistic Regression", "CART", "Random Forest"]})
        app.api_train(payload)

        # Clear best_model_name
        app.STATE["best_model_name"] = None

        # Verify api_dashboard() returns error
        dash = app.api_dashboard()
        assert dash["ok"] is False
        assert "No validation-selected model found" in dash["message"]

        # Verify get_feature_data() returns error dict
        feat_data = app.get_feature_data()
        assert feat_data["model"] is None
        assert "No validation-selected model found" in feat_data["error"]

        # Verify api_comparison() returns error
        comp = app.api_comparison()
        assert comp["ok"] is False
        assert "No validation-selected model found" in comp["message"]

        # Verify api_llm_insights() returns error
        insights = app.api_llm_insights()
        assert insights["ok"] is False
        assert "No validation-selected model found" in insights["message"]

    def test_invalid_best_model_name_returns_clear_error(self):
        """If STATE['best_model_name'] points to a nonexistent model, all consumers return clear errors."""
        payload = json.dumps({"models": ["Logistic Regression", "CART"]})
        app.api_train(payload)

        # Set to an invalid model name
        app.STATE["best_model_name"] = "NonExistentModel_XYZ"

        # Verify api_dashboard()
        dash = app.api_dashboard()
        assert dash["ok"] is False
        assert "does not exist in the trained model registry" in dash["message"]
        assert "NonExistentModel_XYZ" in dash["message"]

        # Verify get_feature_data()
        feat_data = app.get_feature_data()
        assert feat_data["model"] is None
        assert "does not exist in the trained model registry" in feat_data["error"]

        # Verify api_comparison()
        comp = app.api_comparison()
        assert comp["ok"] is False
        assert "does not exist in the trained model registry" in comp["message"]

        # Verify api_llm_insights()
        insights = app.api_llm_insights()
        assert insights["ok"] is False
        assert "does not exist in the trained model registry" in insights["message"]

    def test_app_loads_stage2_bundle_and_uses_optimal_threshold(self):
        """Verify that app.py loads Stage 2 bundle and uses its model, pipeline, and threshold."""
        bundle_path = PROJECT_ROOT / "models" / "best_model_bundle.pkl"
        assert bundle_path.exists(), "Stage 2 bundle must exist"

        loaded = app.load_stage2_bundle_into_state(bundle_path)
        assert loaded is True
        assert app.STATE["stage2_active"] is True
        assert app.STATE["trained"] is True
        assert app.STATE["best_model_name"] is not None
        assert app.STATE["best_model_name"] in app.STATE["models"]
        assert app.STATE["best_model_name"] in app.STATE["optimal_thresholds"]

        # Check dashboard endpoint returns metrics for Stage 2 model
        dash = app.api_dashboard()
        assert dash["ok"] is True
        assert f"({app.STATE['best_model_name']})" in dash["metrics"][0]["label"]

        # Check feature importance returns matching feature names
        feat_data = app.get_feature_data()
        assert feat_data["model"] == app.STATE["best_model_name"]
        assert len(feat_data["names"]) > 0
        for name in feat_data["names"]:
            assert name in app.STATE["feature_names"]

        # Check LLM insights returns valid explanation using the Stage 2 model & threshold
        insights = app.api_llm_insights()
        assert insights["ok"] is True
        assert "explanation" in insights
        assert insights["explanation"]["prediction"] in ["FAILURE", "SAFE"]

    def test_app_handles_corrupt_stage2_bundle_safely(self, tmp_path):
        """Verify that app safely handles corrupted bundle files without crashing."""
        corrupt_file = tmp_path / "corrupt_bundle.pkl"
        corrupt_file.write_text("NOT A PICKLE FILE")

        # Must not raise an uncaught exception
        res = app.load_stage2_bundle_into_state(corrupt_file)
        assert res is False

    def test_bundle_loading_does_not_refit_preprocessing(self, monkeypatch):
        """Verify load_stage2_bundle_into_state() uses transform() only and never refits preprocessing."""
        from src.data.preprocessing import PreprocessingPipeline

        bundle_path = PROJECT_ROOT / "models" / "best_model_bundle.pkl"
        assert bundle_path.exists()

        def _forbid_refit(*args, **kwargs):
            raise AssertionError("Preprocessing must NOT be refitted during Stage 2 bundle loading!")

        monkeypatch.setattr(PreprocessingPipeline, "fit_transform_split", _forbid_refit)
        monkeypatch.setattr(PreprocessingPipeline, "_build_and_fit_transformer", _forbid_refit)

        loaded = app.load_stage2_bundle_into_state(bundle_path)
        assert loaded is True
        assert app.STATE["stage2_active"] is True
        assert app.STATE["X_val"] is not None
        assert app.STATE["X_test"] is None
        assert app.STATE["y_test"] is None

    def test_dashboard_and_comparison_do_not_access_test_labels(self):
        """Verify dashboard, comparison/ROC, and LLM insights work with X_test/y_test = None."""
        bundle_path = PROJECT_ROOT / "models" / "best_model_bundle.pkl"
        assert app.load_stage2_bundle_into_state(bundle_path) is True

        # Explicitly guarantee test holdout is not exposed in STATE
        assert app.STATE["X_test"] is None
        assert app.STATE["y_test"] is None

        dash = app.api_dashboard()
        assert dash["ok"] is True

        comp = app.api_comparison()
        assert comp["ok"] is True
        assert len(comp["roc_data"]) > 0
        # Stored final test ROC is served from artifact without recalculating
        assert comp["final_test_roc"] is not None

        insights = app.api_llm_insights()
        assert insights["ok"] is True
        assert insights["explanation"]["prediction"] in ["FAILURE", "SAFE"]

    def test_bundle_loading_rejects_missing_metadata(self, tmp_path):
        """Verify bundle missing partition_metadata is rejected cleanly without refitting."""
        import pickle

        bad_bundle = {
            "best_model_name": "Logistic Regression",
            "pipeline": app.STATE.get("pipeline"),
            "calibrated_models": {},
            "optimal_thresholds": {},
            "feature_names": [],
            # Missing partition_metadata
        }
        bad_path = tmp_path / "missing_meta_bundle.pkl"
        with open(bad_path, "wb") as f:
            pickle.dump(bad_bundle, f)

        assert app.load_stage2_bundle_into_state(bad_path) is False
        assert app.STATE["stage2_active"] is False

    def test_upload_data_multipart_without_cgi(self, tmp_path, monkeypatch):
        """Verify api_upload_data parses multipart CSV uploads without the deprecated cgi module."""
        import io
        from types import SimpleNamespace

        app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        assert "import cgi" not in app_src

        boundary = "----TestBoundary123"
        csv_content = b"burden_m,spacing_m\n1.5,1.8\n"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="csvfile"; filename="test.csv"\r\n'
            f"Content-Type: text/csv\r\n\r\n"
        ).encode("utf-8") + csv_content + f"\r\n--{boundary}--\r\n".encode("utf-8")

        fake_handler = SimpleNamespace(
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
            rfile=io.BytesIO(body),
        )
        monkeypatch.setattr(app, "RAW_DATA_DIR", tmp_path)
        res = app.api_upload_data(fake_handler)
        assert res["ok"] is True
        assert (tmp_path / "blast_data.csv").read_bytes() == csv_content
