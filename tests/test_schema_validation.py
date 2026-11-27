"""
Test: Schema Validation
========================
Tests for src/data/validator.py schema-level checks.

Verifies:
  - Valid dataset passes all checks (no errors)
  - Invalid target values are caught
  - Unexpected categories are detected
  - Required column structure is validated
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.validator import DataValidator, ValidationReport

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

RAW_CSV = Path(__file__).parent.parent / "data" / "raw" / "blast_data.csv"


def _make_valid_df(n: int = 50) -> pd.DataFrame:
    np.random.seed(0)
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
        "slope_failure":           np.random.choice([0, 1], n),
        "ppv_mm_s":                np.random.uniform(0.5, 300, n),
        "vibration_risk":          np.random.choice([0, 1], n),
    })


class TestSchemaValidation:
    """Schema-level validation tests."""

    def test_valid_df_has_no_errors(self):
        """A correctly formed DataFrame should produce no ERROR-level issues."""
        df = _make_valid_df()
        validator = DataValidator()
        report = validator.validate(df)
        assert report.is_valid, f"Errors: {[i.details for i in report.errors]}"

    def test_invalid_slope_failure_value(self):
        """Non-binary values in slope_failure should produce an ERROR."""
        df = _make_valid_df()
        df.loc[0, "slope_failure"] = 2  # invalid
        validator = DataValidator()
        report = validator.validate(df)
        error_checks = [i.check for i in report.errors]
        assert "target_binary_encoding" in error_checks

    def test_invalid_vibration_risk_value(self):
        """Non-binary values in vibration_risk should produce an ERROR."""
        df = _make_valid_df()
        df.loc[5, "vibration_risk"] = -1  # invalid
        validator = DataValidator()
        report = validator.validate(df)
        error_checks = [i.check for i in report.errors]
        assert "target_binary_encoding" in error_checks

    def test_invalid_blast_type_category(self):
        """Unknown blast_type value should produce an ERROR."""
        df = _make_valid_df()
        df.loc[3, "blast_type"] = "unknown_type"
        validator = DataValidator()
        report = validator.validate(df)
        error_checks = [i.check for i in report.errors]
        assert "valid_categories" in error_checks

    def test_valid_blast_types_accepted(self):
        """'controlled' and 'production' should both be accepted."""
        df = _make_valid_df()
        df["blast_type"] = "controlled"
        validator = DataValidator()
        report = validator.validate(df)
        cat_errors = [i for i in report.errors if i.check == "valid_categories" and i.column == "blast_type"]
        assert len(cat_errors) == 0

    def test_rqd_above_100_is_invalid(self):
        """rock_rqd_percent > 100 should be flagged as out-of-range."""
        df = _make_valid_df()
        df.loc[0, "rock_rqd_percent"] = 105.0
        validator = DataValidator()
        report = validator.validate(df)
        range_errors = [i for i in report.errors if i.check == "valid_range" and i.column == "rock_rqd_percent"]
        assert len(range_errors) == 1

    def test_slope_angle_above_90_is_invalid(self):
        """slope_angle_deg > 90 should be flagged."""
        df = _make_valid_df()
        df.loc[0, "slope_angle_deg"] = 95.0
        validator = DataValidator()
        report = validator.validate(df)
        range_errors = [i for i in report.errors if i.check == "valid_range" and i.column == "slope_angle_deg"]
        assert len(range_errors) == 1

    def test_negative_hole_diameter_is_invalid(self):
        """Negative hole_diameter_mm should be flagged."""
        df = _make_valid_df()
        df.loc[2, "hole_diameter_mm"] = -5
        validator = DataValidator()
        report = validator.validate(df)
        range_errors = [i for i in report.errors if i.check == "valid_range" and i.column == "hole_diameter_mm"]
        assert len(range_errors) == 1

    def test_report_is_valid_property(self):
        """is_valid should be True iff there are zero ERROR-level issues."""
        df = _make_valid_df()
        validator = DataValidator()
        report = validator.validate(df)
        assert report.is_valid == (len(report.errors) == 0)

    def test_report_contains_target_info(self):
        """Report should include INFO about target columns."""
        df = _make_valid_df()
        validator = DataValidator()
        report = validator.validate(df)
        info_checks = [i.check for i in report.infos]
        assert "target_binary_encoding" in info_checks

    def test_real_csv_passes_validation(self):
        """The real blast_data.csv should pass schema validation."""
        if not RAW_CSV.exists():
            pytest.skip("blast_data.csv not found")
        from src.data.loader import DataLoader
        loader = DataLoader()
        df = loader.load(RAW_CSV)
        validator = DataValidator()
        report = validator.validate(df)
        assert report.is_valid, f"Validation errors on real CSV: {[i.details for i in report.errors]}"
