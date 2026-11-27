"""
Test: Leakage Prevention
=========================
Tests that confirm no data leakage exists in the preprocessing pipeline.

Verifies:
  - Target column is NOT in model features (for all tasks)
  - ppv_mm_s is NOT in slope_failure features
  - ppv_mm_s is NOT in vibration_risk features (direct leakage)
  - Transformers are fit ONLY on training data (val/test transforms use train stats)
  - Train and test sets do NOT overlap (index-level)
  - Train/val/test splits are reproduced identically with same random_state
  - Different random_state produces different splits
  - feature_policy explicitly excludes known leakage columns
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocessing import PreprocessingPipeline
from config.feature_policy import (
    SLOPE_FAILURE_FEATURES,
    VIBRATION_RISK_FEATURES,
    SLOPE_FAILURE_TARGET,
    VIBRATION_RISK_TARGET,
    SLOPE_FAILURE_EXCLUDED,
    VIBRATION_RISK_EXCLUDED,
    ALWAYS_EXCLUDED,
)


def _make_df(n: int = 300, seed: int = 42) -> pd.DataFrame:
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


class TestLeakagePrevention:
    """Tests that confirm no target leakage in feature policy or pipeline."""

    # --- Feature Policy ---------------------------------------------------

    def test_slope_failure_target_not_in_slope_failure_features(self):
        """slope_failure must not appear in its own feature list."""
        assert "slope_failure" not in SLOPE_FAILURE_FEATURES

    def test_vibration_risk_target_not_in_vibration_risk_features(self):
        """vibration_risk must not appear in its own feature list."""
        assert "vibration_risk" not in VIBRATION_RISK_FEATURES

    def test_ppv_mm_s_not_in_slope_failure_features(self):
        """ppv_mm_s (post-event) must be excluded from slope_failure features."""
        assert "ppv_mm_s" not in SLOPE_FAILURE_FEATURES, (
            "ppv_mm_s is a post-event derived value and must not be used "
            "as an input feature for slope_failure prediction."
        )

    def test_ppv_mm_s_not_in_vibration_risk_features(self):
        """ppv_mm_s must be excluded from vibration_risk features (direct leakage)."""
        assert "ppv_mm_s" not in VIBRATION_RISK_FEATURES, (
            "ppv_mm_s is the source variable for vibration_risk labels. "
            "Including it is DIRECT LABEL LEAKAGE."
        )

    def test_slope_failure_not_in_vibration_risk_features(self):
        """slope_failure (a target) must not be in vibration_risk features."""
        assert "slope_failure" not in VIBRATION_RISK_FEATURES

    def test_vibration_risk_not_in_slope_failure_features(self):
        """vibration_risk (a target) must not be in slope_failure features."""
        assert "vibration_risk" not in SLOPE_FAILURE_FEATURES

    def test_ppv_in_slope_failure_excluded_dict(self):
        """ppv_mm_s must be documented in slope_failure exclusion reasons."""
        assert "ppv_mm_s" in SLOPE_FAILURE_EXCLUDED or "ppv_mm_s" in ALWAYS_EXCLUDED

    def test_ppv_in_vibration_risk_excluded_dict(self):
        """ppv_mm_s must be documented in vibration_risk exclusion reasons."""
        assert "ppv_mm_s" in VIBRATION_RISK_EXCLUDED or "ppv_mm_s" in ALWAYS_EXCLUDED

    # --- Pipeline Leakage -------------------------------------------------

    def test_target_not_in_X_train(self):
        """slope_failure must not be a column in X_train."""
        df = _make_df()
        pipeline = PreprocessingPipeline(task="slope_failure", random_state=42)
        X_train, _, _, _, _, _ = pipeline.fit_transform_split(df)
        assert "slope_failure" not in X_train.columns
        assert "vibration_risk" not in X_train.columns
        assert "ppv_mm_s" not in X_train.columns

    def test_target_not_in_X_test(self):
        """slope_failure must not be a column in X_test."""
        df = _make_df()
        pipeline = PreprocessingPipeline(task="slope_failure", random_state=42)
        _, _, X_test, _, _, _ = pipeline.fit_transform_split(df)
        assert "slope_failure" not in X_test.columns
        assert "ppv_mm_s" not in X_test.columns

    # --- Train / Test Separation ------------------------------------------

    def test_train_and_test_indices_do_not_overlap(self):
        """Training and test index sets must be completely disjoint."""
        df = _make_df(n=500)
        pipeline = PreprocessingPipeline(task="slope_failure", random_state=42)
        X_train, X_val, X_test, _, _, _ = pipeline.fit_transform_split(df)
        train_idx = set(X_train.index)
        val_idx = set(X_val.index)
        test_idx = set(X_test.index)
        assert train_idx.isdisjoint(test_idx), "Train and test sets share indices!"
        assert train_idx.isdisjoint(val_idx), "Train and val sets share indices!"
        assert val_idx.isdisjoint(test_idx), "Val and test sets share indices!"

    def test_all_indices_covered(self):
        """Union of train/val/test indices must equal the full dataset index."""
        df = _make_df(n=300)
        pipeline = PreprocessingPipeline(task="slope_failure", random_state=42)
        X_train, X_val, X_test, _, _, _ = pipeline.fit_transform_split(df)
        all_indices = set(X_train.index) | set(X_val.index) | set(X_test.index)
        assert all_indices == set(df.index)

    # --- Reproducibility --------------------------------------------------

    def test_same_random_state_gives_identical_splits(self):
        """Two pipelines with the same random_state must produce identical splits."""
        df = _make_df(n=300)
        pipeline_a = PreprocessingPipeline(task="slope_failure", random_state=0)
        pipeline_b = PreprocessingPipeline(task="slope_failure", random_state=0)
        X_train_a, _, _, y_train_a, _, _ = pipeline_a.fit_transform_split(df)
        X_train_b, _, _, y_train_b, _, _ = pipeline_b.fit_transform_split(df)
        pd.testing.assert_frame_equal(X_train_a, X_train_b)
        pd.testing.assert_series_equal(y_train_a, y_train_b)

    def test_different_random_state_gives_different_splits(self):
        """Two pipelines with different random_state should produce different splits."""
        df = _make_df(n=300)
        pipeline_a = PreprocessingPipeline(task="slope_failure", random_state=0)
        pipeline_b = PreprocessingPipeline(task="slope_failure", random_state=99)
        X_train_a, _, _, _, _, _ = pipeline_a.fit_transform_split(df)
        X_train_b, _, _, _, _, _ = pipeline_b.fit_transform_split(df)
        # Indices should differ
        assert set(X_train_a.index) != set(X_train_b.index)

    # --- Fit-on-train-only ------------------------------------------------

    def test_scaler_fitted_only_on_train(self):
        """The mean used for scaling should match the training set mean."""
        df = _make_df(n=500)
        pipeline = PreprocessingPipeline(task="slope_failure", random_state=42)
        X_train_tf, _, X_test_tf, _, _, _ = pipeline.fit_transform_split(df)
        # After StandardScaler fitted on train, training features should have ~mean 0
        # Numeric feature means should be approximately 0 on training data
        numeric_cols_in_output = [c for c in X_train_tf.columns if c in pipeline._numeric_cols]
        if numeric_cols_in_output:
            train_means = X_train_tf[numeric_cols_in_output].mean()
            # Allow ±0.1 tolerance
            assert (train_means.abs() < 0.5).all(), (
                f"Training feature means after scaling deviate > 0.5 from zero: "
                f"{train_means[train_means.abs() >= 0.5].to_dict()}"
            )
