"""
Data Loader
===========
LLM-Assisted Predictive Analytics & Rule-Based Explanation System for Slope Failure

Loads a blast dataset CSV file, performs structural checks (file existence,
readability, column presence), and returns a validated DataFrame.

This module only checks structure. For full data-quality validation see validator.py.

Usage::

    from src.data.loader import DataLoader
    loader = DataLoader()
    df = loader.load("data/raw/blast_data.csv")

"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Expected schema
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS: List[str] = [
    "burden_m",
    "spacing_m",
    "hole_depth_m",
    "hole_diameter_mm",
    "num_holes",
    "max_charge_per_delay_kg",
    "total_charge_kg",
    "specific_charge_kg_m3",
    "slope_angle_deg",
    "blast_type",
    "rock_ucs_mpa",
    "rock_rqd_percent",
    "distance_to_structure_m",
    "slope_failure",
    "ppv_mm_s",
    "vibration_risk",
]

TARGET_COLUMNS: List[str] = ["slope_failure", "vibration_risk"]


class DataLoadError(Exception):
    """Raised when a dataset cannot be loaded or is structurally invalid."""


class DataLoader:
    """
    Loads a blast-dataset CSV file with structural integrity checks.

    Parameters
    ----------
    required_columns : list of str, optional
        Override the default required column list.

    Attributes
    ----------
    required_columns : list of str
        Column names that must be present.
    """

    def __init__(
        self,
        required_columns: Optional[List[str]] = None,
    ) -> None:
        self.required_columns: List[str] = (
            required_columns if required_columns is not None else REQUIRED_COLUMNS
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, filepath: str | Path) -> pd.DataFrame:
        """
        Load a CSV dataset and perform structural checks.

        Parameters
        ----------
        filepath : str or Path
            Path to the CSV file.

        Returns
        -------
        pd.DataFrame
            Raw DataFrame exactly as read from disk. No values are modified.

        Raises
        ------
        DataLoadError
            If the file does not exist, is not readable, or is missing
            required columns.
        """
        path = Path(filepath)
        self._check_file_exists(path)
        df = self._read_csv(path)
        self._check_required_columns(df)
        self._warn_unexpected_columns(df)
        logger.info(
            "Loaded dataset: %s — %d rows × %d columns",
            path.name,
            len(df),
            len(df.columns),
        )
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_file_exists(self, path: Path) -> None:
        """Raise DataLoadError if the path does not point to a readable file."""
        if not path.exists():
            raise DataLoadError(f"Dataset file not found: {path}")
        if not path.is_file():
            raise DataLoadError(f"Path is not a file: {path}")
        if path.suffix.lower() not in {".csv"}:
            raise DataLoadError(
                f"Expected a .csv file, got '{path.suffix}': {path}"
            )

    def _read_csv(self, path: Path) -> pd.DataFrame:
        """Read CSV; raise DataLoadError on parse errors."""
        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError as exc:
            raise DataLoadError(f"Dataset file is empty: {path}") from exc
        except pd.errors.ParserError as exc:
            raise DataLoadError(
                f"Failed to parse CSV at {path}: {exc}"
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise DataLoadError(
                f"Unexpected error reading {path}: {exc}"
            ) from exc

        if df.empty:
            raise DataLoadError(f"Dataset loaded 0 rows from {path}")

        return df

    def _check_required_columns(self, df: pd.DataFrame) -> None:
        """Raise DataLoadError if any required columns are missing."""
        missing = set(self.required_columns) - set(df.columns)
        if missing:
            raise DataLoadError(
                f"Missing required columns: {sorted(missing)}"
            )

    def _warn_unexpected_columns(self, df: pd.DataFrame) -> None:
        """Log a warning for any columns that were not expected."""
        unexpected = set(df.columns) - set(self.required_columns)
        if unexpected:
            logger.warning(
                "Dataset contains unexpected columns (not in schema): %s",
                sorted(unexpected),
            )
