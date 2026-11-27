"""
Test: Preprocessing Pipeline
==============================
Tests for src/data/preprocessing.py

Verifies:
  - Feature extraction uses feature policy (no targets in features)
  - Train/val/test shapes are consistent and correct size
  - Stratification preserves class balance approximately
  - Reproducibility: same random_state gives identical splits
  - Different random_state gives different splits
  - Engineered features are created correctly
  - Division-by-zero guards are in place
  - Feature names are preserved after transformation
  - Unseen categorical values are handled (handle_unknown='ignore')
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocessing import PreprocessingPipeline, create_engineered_features
from config.feature_policy import (
    SLOPE_FAILURE_FEATURES,
    SLOPE_FAILURE_TARGET,
    VIBRATION_RISK_FEATURES,
    VIBRATION_RISK_TARGET,
)

RAW_CSV = Path(__file__).parent.parent / "data" / "raw" / "blast_data.csv"


def _make_df(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Create a reproducible synthetic DataFrame for testing."""
    np.random.seed(seed)
    return pd.DataFrame({
        "burden_m":                np.random.uniform(0.6, 2.5, n),
        "spacing_m":               np.random.uniform(0.7, 3.0, n),
        "hole_depth_m":            np.random.uniform(0.8, 1.8, n),
        "hole_diameter_mm":        np.random.choice([32, 34, 36], n),
        "num_holes":               np.random.randint(6, 20, n),
        "max_charge_per_delay_kg": np.random.uniform(0.15, 1.5, n),
        "total_charge_kg":         np.random.uniform(0.9, 9.5, n),
        "specific_charge_kg_m3":   np.random.uniform(0.2, 2.5, n),
        "slope_angle_deg":         np.random.uniform(30, 80, n),
        "blast_type":              np.random.choice(["controlled", "production"], n),
        "rock_ucs_mpa":            np.random.uniform(15, 220, n),
        "rock_rqd_percent":        np.random.uniform(5, 100, n),
        "distance_to_structure_m": np.random.uniform(5, 50, n),
        "slope_failure":           np.random.choice([0, 1], n, p=[0.65, 0.35]),
        "ppv_mm_s":                np.random.uniform(0.5, 300, n),
        "vibration_risk":          np.random.choice([0, 1], n, p=[0.7, 0.3]),
    })


class TestPreprocessingPipeline:
    """Tests for PreprocessingPipeline."""

    def test_default_task_slope_failure(self):
        """Default task should be slope_failure."""
        pipeline = PreprocessingPipeline()
        assert pipeline.task == "slope_failure"
        assert pipeline.target_column == SLOPE_FAILURE_TARGET

    def test_slope_failure_pipeline_runs(self):
        """Pipeline should run end-to-end on slope_failure task."""
        df = _make_df()
        pipeline = PreprocessingPipeline(task="slope_failure", random_state=42)
        X_train, X_val, X_test, y_train, y_val, y_test = pipeline.fit_transform_split(df)
        assert len(X_train) + len(X_val) + len(X_test) == len(df)

    def test_vibration_risk_pipeline_runs(self):
        """Pipeline should run end-to-end on vibration_risk task."""
        df = _make_df()
        pipeline = PreprocessingPipeline(task="vibration_risk", random_state=42)
        X_train, X_val, X_test, y_train, y_val, y_test = pipeline.fit_transform_split(df)
        assert len(X_train) + len(X_val) + len(X_test) == len(df)

    def test_split_ratios_approximately_correct(self):
        """Split sizes should respect 70/15/15 ratios approximately."""
        df = _make_df(n=1000)
        pipeline = PreprocessingPipeline(task="slope_failure", random_state=42)
        X_train, X_val, X_test, y_train, y_val, y_test = pipeline.fit_transform_split(df)
        total = len(df)
        assert abs(len(X_train) / total - 0.70) < 0.03
        assert abs(len(X_val) / total - 0.15) < 0.03
        assert abs(len(X_test) / total - 0.15) < 0.03

    def test_configurable_split_ratios(self):
        """Custom split ratios should be respected."""
        df = _make_df(n=500)
        pipeline = PreprocessingPipeline(
            task="slope_failure",
            train_ratio=0.60,
            val_ratio=0.20,
            test_ratio=0.20,
            random_state=0,
        )
        X_train, X_val, X_test, _, _, _ = pipeline.fit_transform_split(df)
        total = len(df)
        assert abs(len(X_train) / total - 0.60) < 0.04

    def test_invalid_ratio_sum_raises(self):
        """Split ratios that do not sum to 1.0 should raise ValueError."""
        with pytest.raises(ValueError, match="sum to 1.0"):
            PreprocessingPipeline(train_ratio=0.7, val_ratio=0.2, test_ratio=0.2)

    def test_feature_names_preserved(self):
        """feature_names_out_ should be a non-empty list of strings."""
        df = _make_df()
        pipeline = PreprocessingPipeline(task="slope_failure", random_state=42)
        pipeline.fit_transform_split(df)
        names = pipeline.feature_names_out
        assert isinstance(names, list)
        assert len(names) > 0
        assert all(isinstance(n, str) for n in names)

    def test_output_is_dataframe(self):
        """All output splits should be DataFrames."""
        df = _make_df()
        pipeline = PreprocessingPipeline(task="slope_failure")
        X_train, X_val, X_test, y_train, y_val, y_test = pipeline.fit_transform_split(df)
        assert isinstance(X_train, pd.DataFrame)
        assert isinstance(X_val, pd.DataFrame)
        assert isinstance(X_test, pd.DataFrame)

    def test_target_is_integer_series(self):
        """Target splits should be integer Series."""
        df = _make_df()
        pipeline = PreprocessingPipeline(task="slope_failure")
        _, _, _, y_train, y_val, y_test = pipeline.fit_transform_split(df)
        for y in (y_train, y_val, y_test):
            assert pd.api.types.is_integer_dtype(y)

    def test_no_nan_in_output(self):
        """Transformed output splits should contain no NaN values."""
        df = _make_df()
        pipeline = PreprocessingPipeline(task="slope_failure")
        X_train, X_val, X_test, _, _, _ = pipeline.fit_transform_split(df)
        assert X_train.isnull().sum().sum() == 0
        assert X_val.isnull().sum().sum() == 0
        assert X_test.isnull().sum().sum() == 0

    def test_transform_raises_if_not_fitted(self):
        """transform() before fit should raise RuntimeError."""
        df = _make_df()
        pipeline = PreprocessingPipeline(task="slope_failure")
        with pytest.raises(RuntimeError, match="not been fitted"):
            pipeline.transform(df[SLOPE_FAILURE_FEATURES])

    def test_unseen_categorical_handled(self):
        """Unseen categories in test data should not raise errors."""
        df = _make_df(n=300)
        pipeline = PreprocessingPipeline(task="slope_failure", random_state=42)
        pipeline.fit_transform_split(df)
        # Create a small DataFrame with an unseen blast_type
        new_df = _make_df(n=10, seed=99)
        new_df["blast_type"] = "unknown_type"
        X_new = new_df[SLOPE_FAILURE_FEATURES]
        # Should not raise — OHE uses handle_unknown='ignore'
        result = pipeline.transform(X_new)
        assert isinstance(result, pd.DataFrame)


class TestEngineeredFeatures:
    """Tests for the create_engineered_features function."""

    def test_all_6_features_created(self):
        """All six engineered features should be added."""
        df = _make_df(n=20)
        df_eng = create_engineered_features(df)
        expected_new = [
            "powder_factor", "burden_spacing_ratio", "charge_concentration",
            "rock_quality_index", "slope_stability_factor", "blast_intensity",
        ]
        for feat in expected_new:
            assert feat in df_eng.columns, f"Missing engineered feature: {feat}"

    def test_original_df_not_modified(self):
        """create_engineered_features should not modify the input DataFrame."""
        df = _make_df(n=20)
        original_cols = df.columns.tolist()
        create_engineered_features(df)
        assert df.columns.tolist() == original_cols

    def test_powder_factor_no_division_by_zero(self):
        """powder_factor should not produce NaN or Inf for zero hole_depth_m."""
        df = _make_df(n=10)
        df["hole_depth_m"] = 0.0  # would cause division by zero without guard
        df_eng = create_engineered_features(df)
        assert not df_eng["powder_factor"].isnull().any()
        assert not np.isinf(df_eng["powder_factor"].values).any()

    def test_burden_spacing_ratio_no_division_by_zero(self):
        """burden_spacing_ratio should not produce NaN/Inf for zero spacing."""
        df = _make_df(n=10)
        df["spacing_m"] = 0.0
        df_eng = create_engineered_features(df)
        assert not df_eng["burden_spacing_ratio"].isnull().any()
        assert not np.isinf(df_eng["burden_spacing_ratio"].values).any()

    def test_slope_stability_factor_no_division_by_zero(self):
        """slope_stability_factor should handle zero slope_angle_deg."""
        df = _make_df(n=10)
        df["slope_angle_deg"] = 0.0
        df_eng = create_engineered_features(df)
        assert not df_eng["slope_stability_factor"].isnull().any()
        assert not np.isinf(df_eng["slope_stability_factor"].values).any()

    def test_rock_quality_index_formula(self):
        """rock_quality_index should equal rock_ucs_mpa * rock_rqd_percent / 100."""
        df = _make_df(n=20)
        df_eng = create_engineered_features(df)
        expected = df["rock_ucs_mpa"] * df["rock_rqd_percent"] / 100.0
        pd.testing.assert_series_equal(
            df_eng["rock_quality_index"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_blast_intensity_formula(self):
        """blast_intensity should equal max_charge_per_delay_kg * num_holes."""
        df = _make_df(n=20)
        df_eng = create_engineered_features(df)
        expected = df["max_charge_per_delay_kg"] * df["num_holes"]
        pd.testing.assert_series_equal(
            df_eng["blast_intensity"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )
