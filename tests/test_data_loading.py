"""
Test: Data Loading
==================
Tests for src/data/loader.py

Verifies:
  - Valid dataset loading succeeds
  - Missing required columns raises DataLoadError
  - Non-existent file raises DataLoadError
  - Non-CSV file raises DataLoadError
  - Empty file raises DataLoadError
  - Unexpected extra columns generate a warning
  - Returned DataFrame is unmodified (shape, dtypes)
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest

# Allow running tests from project root
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import DataLoader, DataLoadError, REQUIRED_COLUMNS

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

RAW_CSV = Path(__file__).parent.parent / "data" / "raw" / "blast_data.csv"


def _make_valid_df() -> pd.DataFrame:
    """Return a minimal valid DataFrame with all required columns."""
    n = 10
    data = {
        "burden_m":                [1.5] * n,
        "spacing_m":               [1.8] * n,
        "hole_depth_m":            [1.4] * n,
        "hole_diameter_mm":        [34] * n,
        "num_holes":               [10] * n,
        "max_charge_per_delay_kg": [0.4] * n,
        "total_charge_kg":         [4.0] * n,
        "specific_charge_kg_m3":   [0.8] * n,
        "slope_angle_deg":         [55.0] * n,
        "blast_type":              ["controlled"] * n,
        "rock_ucs_mpa":            [120.0] * n,
        "rock_rqd_percent":        [65.0] * n,
        "distance_to_structure_m": [25.0] * n,
        "slope_failure":           [0] * n,
        "ppv_mm_s":                [20.0] * n,
        "vibration_risk":          [0] * n,
    }
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDataLoader:
    """Tests for the DataLoader class."""

    def test_load_real_csv_succeeds(self):
        """The real blast_data.csv should load without errors."""
        if not RAW_CSV.exists():
            pytest.skip("blast_data.csv not found — skipping real file test")
        loader = DataLoader()
        df = loader.load(RAW_CSV)
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert all(col in df.columns for col in REQUIRED_COLUMNS)

    def test_load_valid_temp_csv(self, tmp_path):
        """A valid synthetic CSV should load successfully."""
        df_orig = _make_valid_df()
        csv_path = tmp_path / "valid.csv"
        df_orig.to_csv(csv_path, index=False)
        loader = DataLoader()
        df_loaded = loader.load(csv_path)
        assert len(df_loaded) == len(df_orig)
        assert set(df_loaded.columns) == set(df_orig.columns)

    def test_load_returns_unmodified_data(self, tmp_path):
        """Loaded DataFrame should have the same values as the saved CSV."""
        df_orig = _make_valid_df()
        csv_path = tmp_path / "valid.csv"
        df_orig.to_csv(csv_path, index=False)
        loader = DataLoader()
        df_loaded = loader.load(csv_path)
        # Check numeric columns match
        pd.testing.assert_frame_equal(
            df_loaded[["burden_m", "slope_failure"]].reset_index(drop=True),
            df_orig[["burden_m", "slope_failure"]].reset_index(drop=True),
        )

    def test_nonexistent_file_raises(self, tmp_path):
        """A file that does not exist should raise DataLoadError."""
        loader = DataLoader()
        with pytest.raises(DataLoadError, match="not found"):
            loader.load(tmp_path / "nonexistent.csv")

    def test_non_csv_extension_raises(self, tmp_path):
        """A file with a non-CSV extension should raise DataLoadError."""
        f = tmp_path / "data.xlsx"
        f.write_text("dummy")
        loader = DataLoader()
        with pytest.raises(DataLoadError):
            loader.load(f)

    def test_missing_required_column_raises(self, tmp_path):
        """Missing required column should raise DataLoadError."""
        df = _make_valid_df().drop(columns=["slope_failure"])
        csv_path = tmp_path / "missing_col.csv"
        df.to_csv(csv_path, index=False)
        loader = DataLoader()
        with pytest.raises(DataLoadError, match="Missing required columns"):
            loader.load(csv_path)

    def test_multiple_missing_columns_raises(self, tmp_path):
        """Multiple missing columns should all be reported."""
        df = _make_valid_df().drop(columns=["slope_failure", "vibration_risk"])
        csv_path = tmp_path / "missing_cols.csv"
        df.to_csv(csv_path, index=False)
        loader = DataLoader()
        with pytest.raises(DataLoadError, match="Missing required columns"):
            loader.load(csv_path)

    def test_empty_csv_raises(self, tmp_path):
        """An empty CSV (header only) should raise DataLoadError."""
        csv_path = tmp_path / "empty.csv"
        csv_path.write_text(",".join(REQUIRED_COLUMNS) + "\n")
        loader = DataLoader()
        with pytest.raises(DataLoadError):
            loader.load(csv_path)

    def test_unexpected_columns_allowed(self, tmp_path, caplog):
        """Extra columns beyond the schema should load but log a warning."""
        df = _make_valid_df()
        df["extra_column"] = 999
        csv_path = tmp_path / "extra_col.csv"
        df.to_csv(csv_path, index=False)
        loader = DataLoader()
        with caplog.at_level(logging.WARNING, logger="src.data.loader"):
            df_loaded = loader.load(csv_path)
        assert "extra_column" in df_loaded.columns
        assert any("unexpected" in msg.lower() for msg in caplog.messages)

    def test_real_csv_has_5000_rows(self):
        """The bundled synthetic dataset should have exactly 5000 records."""
        if not RAW_CSV.exists():
            pytest.skip("blast_data.csv not found")
        loader = DataLoader()
        df = loader.load(RAW_CSV)
        assert len(df) == 5000, f"Expected 5000 rows, got {len(df)}"

    def test_real_csv_column_count(self):
        """The bundled synthetic dataset should have exactly 16 columns."""
        if not RAW_CSV.exists():
            pytest.skip("blast_data.csv not found")
        loader = DataLoader()
        df = loader.load(RAW_CSV)
        assert len(df.columns) == 16, f"Expected 16 columns, got {len(df.columns)}"
