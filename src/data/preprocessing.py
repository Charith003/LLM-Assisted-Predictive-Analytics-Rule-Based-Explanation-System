"""
Leakage-Free Preprocessing Pipeline
=====================================
LLM-Assisted Predictive Analytics & Rule-Based Explanation System for Slope Failure

Refactored preprocessing pipeline that:
  1. Separates targets from features using the explicit feature policy.
  2. Integrates domain feature engineering with division-by-zero guards.
  3. Splits data BEFORE fitting any transformers (train/val/test).
  4. Fits imputers, encoders, and scalers on TRAINING data only.
  5. Transforms validation and test sets without refitting.
  6. Uses stratified splitting for binary classification targets.
  7. Makes random_state and split ratios configurable.
  8. Preserves feature names throughout for explainability.

NOTE: The original DataPreprocessor in src/data_preprocessing.py is preserved
for backward compatibility with legacy scripts. This module provides the primary
leakage-free implementation for model training, testing, and dashboard serving.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

DEFAULT_TRAIN_RATIO: float = 0.70
DEFAULT_VAL_RATIO: float = 0.15
DEFAULT_TEST_RATIO: float = 0.15
DEFAULT_RANDOM_STATE: int = 42

# ---------------------------------------------------------------------------
# Engineered feature names & specifications
# ---------------------------------------------------------------------------

ENGINEERED_FEATURE_NAMES: List[str] = [
    "powder_factor",
    "burden_spacing_ratio",
    "charge_concentration",
    "rock_quality_index",
    "slope_stability_factor",
    "blast_intensity",
]


def create_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add domain-knowledge engineered features to a DataFrame.

    This function computes 6 deterministic engineering indicators based on
    pre-blast geometrical and geomechanical parameters.
    No target columns are used (preventing target leakage).
    Division operations are guarded with `.abs().clip(lower=1e-6)`.

    Features added
    --------------
    powder_factor
        total_charge_kg / (hole_depth_m * num_holes)
        Charge per unit drilling length (kg/m). Primary energy indicator.
        Division-by-zero guard: denominator clipped to >= 1e-6.

    burden_spacing_ratio
        burden_m / spacing_m
        Geometric efficiency of the blast pattern. Optimal ~0.8–1.2.
        Division-by-zero guard: spacing_m clipped to >= 1e-6.

    charge_concentration
        max_charge_per_delay_kg / hole_depth_m
        Linear charge density (kg/m). Controls near-field vibration.
        Division-by-zero guard: hole_depth_m clipped to >= 1e-6.

    rock_quality_index
        rock_ucs_mpa * rock_rqd_percent / 100.0
        Combined rock mass strength indicator (UCS scaled by RQD).

    slope_stability_factor
        rock_rqd_percent / slope_angle_deg
        Heuristic ratio of rock competence to slope steepness.
        Division-by-zero guard: slope_angle_deg clipped to >= 1e-6.
        CAUTION: This is a simplified heuristic ratio, NOT a formal geomechanical
        factor of safety.

    blast_intensity
        max_charge_per_delay_kg * num_holes
        Proxy for total instantaneous energy per delay round.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame. NOT modified in-place; a copy is returned.

    Returns
    -------
    pd.DataFrame
        DataFrame with the 6 engineered feature columns added/updated.
    """
    df = df.copy()

    # 1. Powder factor (charge per drilled hole length)
    if "total_charge_kg" in df.columns and "hole_depth_m" in df.columns and "num_holes" in df.columns:
        depth = df["hole_depth_m"].abs().clip(lower=1e-6)
        holes = df["num_holes"].abs().clip(lower=1)
        denom = (depth * holes).clip(lower=1e-6)
        df["powder_factor"] = (df["total_charge_kg"] / denom).replace([np.inf, -np.inf], np.nan)

    # 2. Burden to spacing ratio
    if "burden_m" in df.columns and "spacing_m" in df.columns:
        spacing = df["spacing_m"].abs().clip(lower=1e-6)
        df["burden_spacing_ratio"] = (df["burden_m"] / spacing).replace([np.inf, -np.inf], np.nan)

    # 3. Charge concentration (linear charge density)
    if "max_charge_per_delay_kg" in df.columns and "hole_depth_m" in df.columns:
        depth = df["hole_depth_m"].abs().clip(lower=1e-6)
        df["charge_concentration"] = (df["max_charge_per_delay_kg"] / depth).replace([np.inf, -np.inf], np.nan)

    # 4. Rock quality index
    if "rock_ucs_mpa" in df.columns and "rock_rqd_percent" in df.columns:
        df["rock_quality_index"] = (df["rock_ucs_mpa"] * df["rock_rqd_percent"] / 100.0)

    # 5. Slope stability factor
    if "slope_angle_deg" in df.columns and "rock_rqd_percent" in df.columns:
        angle = df["slope_angle_deg"].abs().clip(lower=1e-6)
        df["slope_stability_factor"] = (df["rock_rqd_percent"] / angle).replace([np.inf, -np.inf], np.nan)

    # 6. Blast intensity
    if "max_charge_per_delay_kg" in df.columns and "num_holes" in df.columns:
        df["blast_intensity"] = df["max_charge_per_delay_kg"] * df["num_holes"]

    logger.debug("create_engineered_features completed.")
    return df


class PreprocessingPipeline:
    """
    Leakage-free preprocessing pipeline for blast-dataset modelling.

    Parameters
    ----------
    task : str
        Prediction task: 'slope_failure' or 'vibration_risk'.
    train_ratio : float
        Fraction of data for training (default 0.70).
    val_ratio : float
        Fraction of data for validation (default 0.15).
    test_ratio : float
        Fraction of data for testing (default 0.15).
    random_state : int
        Random seed for reproducibility (default 42).
    engineer_features : bool
        Whether to generate domain engineered features (default True).

    Attributes
    ----------
    transformer_ : sklearn ColumnTransformer
        Fitted preprocessing transformer (available after fit()).
    feature_names_out_ : list of str
        Feature names after transformation (available after fit()).
    is_fitted_ : bool
        Whether the pipeline has been fitted.
    """

    def __init__(
        self,
        task: str = "slope_failure",
        train_ratio: float = DEFAULT_TRAIN_RATIO,
        val_ratio: float = DEFAULT_VAL_RATIO,
        test_ratio: float = DEFAULT_TEST_RATIO,
        random_state: int = DEFAULT_RANDOM_STATE,
        engineer_features: bool = True,
    ) -> None:
        if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must sum to 1.0, "
                f"got {train_ratio + val_ratio + test_ratio:.4f}"
            )

        from config.feature_policy import get_allowed_features, get_target_column

        self.task = task
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_state = random_state
        self.engineer_features = engineer_features

        base_features = list(get_allowed_features(task))
        if self.engineer_features:
            self.feature_columns: List[str] = base_features + list(ENGINEERED_FEATURE_NAMES)
        else:
            self.feature_columns: List[str] = base_features

        self.target_column: str = get_target_column(task)

        self.transformer_: Optional[ColumnTransformer] = None
        self.feature_names_out_: Optional[List[str]] = None
        self.is_fitted_: bool = False

        self._numeric_cols: List[str] = []
        self._categorical_cols: List[str] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform_split(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Split data, fit transformers on TRAIN only, and transform all splits.

        Parameters
        ----------
        df : pd.DataFrame
            Full raw dataset. NOT modified in place.

        Returns
        -------
        X_train, X_val, X_test : pd.DataFrame
        y_train, y_val, y_test : pd.Series (integer dtype)

        Notes
        -----
        - All sklearn transformers are fit exclusively on X_train.
        - Validation and test sets are transformed with the trained pipeline.
        - Stratified splitting is used to preserve class balance.
        """
        # Feature engineering applied before extraction
        if self.engineer_features:
            df = create_engineered_features(df)

        X, y = self._extract_features_and_target(df)
        X_train, X_val, X_test, y_train, y_val, y_test = self._split(X, y)
        self._build_and_fit_transformer(X_train)
        X_train_tf = self._transform(X_train)
        X_val_tf = self._transform(X_val)
        X_test_tf = self._transform(X_test)
        self.is_fitted_ = True

        logger.info(
            "Pipeline fitted for task='%s'. Train=%d, Val=%d, Test=%d",
            self.task, len(X_train_tf), len(X_val_tf), len(X_test_tf),
        )
        return X_train_tf, X_val_tf, X_test_tf, y_train, y_val, y_test

    def fit_transform_data(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit preprocessing pipeline on a single partition (e.g. CV train fold)
        and return the transformed features and target series.
        """
        if self.engineer_features:
            df = create_engineered_features(df)

        X, y = self._extract_features_and_target(df)
        self._build_and_fit_transformer(X)
        X_tf = self._transform(X)
        self.is_fitted_ = True
        return X_tf, y

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using the already-fitted transformer.

        Parameters
        ----------
        X : pd.DataFrame
            New data with input features.

        Returns
        -------
        pd.DataFrame
            Transformed features with names matching feature_names_out_.

        Raises
        ------
        RuntimeError
            If the pipeline has not been fitted yet.
        """
        if not self.is_fitted_:
            raise RuntimeError(
                "Pipeline has not been fitted. Call fit_transform_split() first."
            )

        X = X.copy()
        if self.engineer_features:
            X = create_engineered_features(X)

        missing = set(self.feature_columns) - set(X.columns)
        if missing:
            raise ValueError(
                f"Input missing required features: {sorted(missing)}"
            )

        X = X[self.feature_columns]
        return self._transform(X)

    @property
    def feature_names_out(self) -> List[str]:
        """Feature names after transformation."""
        if self.feature_names_out_ is None:
            raise RuntimeError("Pipeline not yet fitted.")
        return self.feature_names_out_

    # ------------------------------------------------------------------
    # Private methods
    # ------------------------------------------------------------------

    def _extract_features_and_target(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Separate features from target using the feature policy."""
        if self.target_column not in df.columns:
            raise ValueError(
                f"Target column '{self.target_column}' not found in dataset."
            )

        missing_features = set(self.feature_columns) - set(df.columns)
        if missing_features:
            raise ValueError(
                f"Feature columns missing from dataset: {sorted(missing_features)}"
            )

        if self.target_column in self.feature_columns:
            raise ValueError(
                f"Target column '{self.target_column}' found in feature list. "
                "This is a critical leakage error."
            )

        X = df[self.feature_columns].copy()
        y = df[self.target_column].copy().astype(int)

        logger.info(
            "Extracted %d features and target '%s' (%d samples).",
            len(self.feature_columns), self.target_column, len(X),
        )
        return X, y

    def _split(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Stratified three-way split: train / val / test.
        """
        temp_ratio = self.val_ratio + self.test_ratio
        val_relative = self.val_ratio / temp_ratio

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            test_size=temp_ratio,
            random_state=self.random_state,
            stratify=y,
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=1.0 - val_relative,
            random_state=self.random_state,
            stratify=y_temp,
        )

        logger.info(
            "Split: train=%d, val=%d, test=%d (%.0f/%.0f/%.0f)",
            len(X_train), len(X_val), len(X_test),
            self.train_ratio * 100, self.val_ratio * 100, self.test_ratio * 100,
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    def _build_and_fit_transformer(self, X_train: pd.DataFrame) -> None:
        """
        Build a ColumnTransformer and fit it exclusively on training data.
        """
        self._numeric_cols = (
            X_train.select_dtypes(include=[np.number]).columns.tolist()
        )
        self._categorical_cols = (
            X_train.select_dtypes(include=["object", "category"]).columns.tolist()
        )

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )),
        ])

        transformers = []
        if self._numeric_cols:
            transformers.append(("numeric", numeric_pipeline, self._numeric_cols))
        if self._categorical_cols:
            transformers.append(("categorical", categorical_pipeline, self._categorical_cols))

        self.transformer_ = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

        # FIT on training data ONLY
        self.transformer_.fit(X_train)

        # Collect feature names after transformation
        self.feature_names_out_ = self._get_feature_names()

        logger.info(
            "Transformer fitted. Numeric features: %d, Categorical features: %d. "
            "Total output features: %d",
            len(self._numeric_cols),
            len(self._categorical_cols),
            len(self.feature_names_out_),
        )

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted transformer to a dataset split."""
        if self.transformer_ is None:
            raise RuntimeError("Transformer not built yet.")
        arr = self.transformer_.transform(X)
        return pd.DataFrame(arr, columns=self.feature_names_out_, index=X.index)

    def _get_feature_names(self) -> List[str]:
        """Extract feature names from the fitted ColumnTransformer."""
        names: List[str] = []
        if self.transformer_ is None:
            return names

        for name, transformer, columns in self.transformer_.transformers_:
            if name == "remainder":
                continue
            if hasattr(transformer, "get_feature_names_out"):
                try:
                    names.extend(transformer.get_feature_names_out(columns))
                    continue
                except Exception:
                    pass
            if isinstance(columns, list):
                names.extend(columns)
            else:
                names.append(str(columns))
        return names
