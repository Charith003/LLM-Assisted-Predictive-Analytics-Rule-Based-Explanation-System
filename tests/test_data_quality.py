"""
Test: Data Quality
==================
Tests for src/data/validator.py quality checks.

Verifies:
  - Missing value detection
  - Duplicate record detection
  - Infinite value detection
  - Low-variance column detection
  - Report serialisation
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.validator import DataValidator

RAW_CSV = Path(__file__).parent.parent / "data" / "raw" / "blast_data.csv"


def _make_valid_df(n: int = 50) -> pd.DataFrame:
    np.random.seed(1)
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


class TestDataQuality:
    """Data quality validation tests."""

    def test_no_missing_values_detected_on_clean_data(self):
        """Clean DataFrame should report zero missing values."""
        df = _make_valid_df()
        validator = DataValidator()
        report = validator.validate(df)
        missing_infos = [i for i in report.infos if i.check == "missing_values"]
        assert len(missing_infos) == 1
        assert missing_infos[0].count == 0

    def test_missing_values_detected(self):
        """NaN values should be caught and reported as errors."""
        df = _make_valid_df()
        df.loc[0, "burden_m"] = np.nan
        df.loc[1, "rock_ucs_mpa"] = np.nan
        validator = DataValidator()
        report = validator.validate(df)
        missing_errors = [i for i in report.errors if i.check == "missing_values"]
        assert len(missing_errors) >= 2  # one per column with NaN

    def test_missing_value_count_is_accurate(self):
        """The count of missing rows per column should be exact."""
        df = _make_valid_df()
        df.loc[[0, 1, 2], "burden_m"] = np.nan
        validator = DataValidator()
        report = validator.validate(df)
        burden_errors = [i for i in report.errors if i.check == "missing_values" and i.column == "burden_m"]
        assert len(burden_errors) == 1
        assert burden_errors[0].count == 3

    def test_no_duplicates_on_clean_data(self):
        """Clean DataFrame should report zero duplicate rows."""
        df = _make_valid_df()
        validator = DataValidator()
        report = validator.validate(df)
        dup_infos = [i for i in report.infos if i.check == "duplicate_rows"]
        assert len(dup_infos) == 1
        assert dup_infos[0].count == 0

    def test_duplicates_detected(self):
        """Duplicate rows should trigger a WARNING."""
        df = _make_valid_df()
        df_dup = pd.concat([df, df.iloc[:5]], ignore_index=True)
        validator = DataValidator()
        report = validator.validate(df_dup)
        dup_warnings = [i for i in report.warnings if i.check == "duplicate_rows"]
        assert len(dup_warnings) == 1
        assert dup_warnings[0].count == 5

    def test_infinite_values_detected(self):
        """Infinite values in numeric columns should trigger ERRORs."""
        df = _make_valid_df()
        df.loc[0, "ppv_mm_s"] = np.inf
        validator = DataValidator()
        report = validator.validate(df)
        inf_errors = [i for i in report.errors if i.check == "infinite_values"]
        assert len(inf_errors) >= 1

    def test_no_infinite_values_on_clean_data(self):
        """Clean data should produce zero infinite-value errors."""
        df = _make_valid_df()
        validator = DataValidator()
        report = validator.validate(df)
        inf_errors = [i for i in report.errors if i.check == "infinite_values"]
        assert len(inf_errors) == 0

    def test_zero_variance_column_flagged(self):
        """A constant numeric column should produce a low_variance WARNING."""
        df = _make_valid_df()
        df["rock_ucs_mpa"] = 100.0  # constant
        validator = DataValidator()
        report = validator.validate(df)
        lv_warnings = [i for i in report.warnings if i.check == "low_variance" and i.column == "rock_ucs_mpa"]
        assert len(lv_warnings) == 1

    def test_report_text_generation(self):
        """as_text() should return a non-empty string."""
        df = _make_valid_df()
        validator = DataValidator()
        report = validator.validate(df)
        text = report.as_text()
        assert isinstance(text, str)
        assert len(text) > 50

    def test_report_save_creates_file(self, tmp_path):
        """save() should write a file at the given path."""
        df = _make_valid_df()
        validator = DataValidator()
        report = validator.validate(df)
        dest = tmp_path / "subdir" / "report.txt"
        report.save(dest)
        assert dest.exists()
        content = dest.read_text(encoding="utf-8")
        assert "DATA QUALITY" in content

    def test_report_to_dict(self):
        """to_dict() should return a JSON-serialisable dictionary."""
        df = _make_valid_df()
        validator = DataValidator()
        report = validator.validate(df)
        d = report.to_dict()
        assert isinstance(d, dict)
        assert "is_valid" in d
        assert "issues" in d
        import json
        json.dumps(d)  # should not raise

    def test_real_csv_no_missing_values(self):
        """The bundled CSV should contain no missing values."""
        if not RAW_CSV.exists():
            pytest.skip("blast_data.csv not found")
        from src.data.loader import DataLoader
        df = DataLoader().load(RAW_CSV)
        validator = DataValidator()
        report = validator.validate(df)
        missing_errors = [i for i in report.errors if i.check == "missing_values"]
        assert len(missing_errors) == 0

    def test_real_csv_no_duplicates(self):
        """The bundled CSV should contain no duplicate rows."""
        if not RAW_CSV.exists():
            pytest.skip("blast_data.csv not found")
        from src.data.loader import DataLoader
        df = DataLoader().load(RAW_CSV)
        validator = DataValidator()
        report = validator.validate(df)
        dup_warnings = [i for i in report.warnings if i.check == "duplicate_rows"]
        assert len(dup_warnings) == 0
