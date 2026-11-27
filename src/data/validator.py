"""
Data Validation Engine
======================
LLM-Assisted Predictive Analytics & Rule-Based Explanation System for Slope Failure

Validates a loaded DataFrame against configurable rules and produces a
human-readable data-quality report.

IMPORTANT: This module never modifies the original CSV or the input DataFrame.
All changes are reported, not applied.

Usage::

    from src.data.loader import DataLoader
    from src.data.validator import DataValidator
    loader = DataLoader()
    df = loader.load("data/raw/blast_data.csv")
    validator = DataValidator()
    report = validator.validate(df)
    report.print_summary()
    report.save("reports/data_quality/validation_report.txt")

"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default validation rules
# ---------------------------------------------------------------------------

DEFAULT_VALID_RANGES: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    # (min_inclusive, max_inclusive) — None means no bound
    "burden_m":                (0.0, None),
    "spacing_m":               (0.0, None),
    "hole_depth_m":            (0.0, None),
    "hole_diameter_mm":        (0.0, None),
    "num_holes":               (1, None),
    "max_charge_per_delay_kg": (0.0, None),
    "total_charge_kg":         (0.0, None),
    "specific_charge_kg_m3":   (0.0, None),
    "slope_angle_deg":         (0.0, 90.0),
    "rock_ucs_mpa":            (0.0, None),
    "rock_rqd_percent":        (0.0, 100.0),
    "distance_to_structure_m": (0.0, None),
    "ppv_mm_s":                (0.0, None),
}

DEFAULT_VALID_CATEGORIES: Dict[str, List[Any]] = {
    "blast_type": ["controlled", "production"],
}

DEFAULT_TARGET_BINARY_COLUMNS: List[str] = ["slope_failure", "vibration_risk"]

DEFAULT_NUMERIC_COLUMNS: List[str] = [
    "burden_m", "spacing_m", "hole_depth_m", "hole_diameter_mm", "num_holes",
    "max_charge_per_delay_kg", "total_charge_kg", "specific_charge_kg_m3",
    "slope_angle_deg", "rock_ucs_mpa", "rock_rqd_percent",
    "distance_to_structure_m", "ppv_mm_s", "slope_failure", "vibration_risk",
]

DEFAULT_INTEGER_COLUMNS: List[str] = [
    "hole_diameter_mm", "num_holes", "slope_failure", "vibration_risk",
]


# ---------------------------------------------------------------------------
# Validation result containers
# ---------------------------------------------------------------------------

@dataclass
class ValidationIssue:
    """A single data-quality issue found during validation."""
    severity: str          # 'ERROR' | 'WARNING' | 'INFO'
    check: str             # Name of the check
    column: Optional[str]  # Column name or None for dataset-level checks
    count: int             # Number of affected rows (0 for dataset-level)
    details: str           # Human-readable description


@dataclass
class ValidationReport:
    """
    Container for all validation findings.

    Attributes
    ----------
    dataset_name : str
    num_rows : int
    num_columns : int
    issues : list of ValidationIssue
    validated_at : str  ISO-format timestamp (UTC)
    """
    dataset_name: str
    num_rows: int
    num_columns: int
    issues: List[ValidationIssue] = field(default_factory=list)
    validated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def errors(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == "ERROR"]

    @property
    def warnings(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == "WARNING"]

    @property
    def infos(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == "INFO"]

    @property
    def is_valid(self) -> bool:
        """True if no ERROR-level issues were found."""
        return len(self.errors) == 0

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def as_text(self) -> str:
        """Return the full validation report as a formatted string."""
        lines = []
        sep = "=" * 70
        lines.append(sep)
        lines.append(
            "DATA QUALITY VALIDATION REPORT\n"
            "LLM-Assisted Predictive Analytics & Rule-Based Explanation System\n"
            "for Slope Failure"
        )
        lines.append(sep)
        lines.append(f"Dataset       : {self.dataset_name}")
        lines.append(f"Rows          : {self.num_rows:,}")
        lines.append(f"Columns       : {self.num_columns}")
        lines.append(f"Validated at  : {self.validated_at}")
        lines.append(
            f"Status        : {'✓ VALID (no errors)' if self.is_valid else '✗ INVALID — see errors below'}"
        )
        lines.append(
            f"Errors: {len(self.errors)} | Warnings: {len(self.warnings)} | Info: {len(self.infos)}"
        )
        lines.append("")

        for severity, label in [("ERROR", "ERRORS"), ("WARNING", "WARNINGS"), ("INFO", "INFO")]:
            subset = [i for i in self.issues if i.severity == severity]
            if not subset:
                continue
            lines.append(f"── {label} ({len(subset)}) " + "─" * max(0, 60 - len(label) - 7))
            for issue in subset:
                col_part = f" [{issue.column}]" if issue.column else ""
                count_part = f" ({issue.count:,} rows)" if issue.count > 0 else ""
                lines.append(f"  [{severity}]{col_part}{count_part}")
                lines.append(f"    Check   : {issue.check}")
                lines.append(f"    Details : {issue.details}")
                lines.append("")

        lines.append(sep)
        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print the validation report to stdout."""
        print(self.as_text())

    def save(self, path: str | Path) -> None:
        """
        Save the text report to a file.

        Parameters
        ----------
        path : str or Path
            Destination file path. Parent directories are created automatically.
        """
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(self.as_text(), encoding="utf-8")
        logger.info("Validation report saved to %s", dest)

    def to_dict(self) -> Dict:
        """Return report as a JSON-serialisable dictionary."""
        return {
            "dataset_name": self.dataset_name,
            "num_rows": self.num_rows,
            "num_columns": self.num_columns,
            "validated_at": self.validated_at,
            "is_valid": self.is_valid,
            "summary": {
                "errors": len(self.errors),
                "warnings": len(self.warnings),
                "info": len(self.infos),
            },
            "issues": [
                {
                    "severity": i.severity,
                    "check": i.check,
                    "column": i.column,
                    "count": i.count,
                    "details": i.details,
                }
                for i in self.issues
            ],
        }

    def save_json(self, path: str | Path) -> None:
        """Save report as JSON."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Validation JSON saved to %s", dest)


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------


class DataValidator:
    """
    Validates a blast DataFrame against configurable schema and quality rules.

    IMPORTANT: This class never modifies the input DataFrame.

    Parameters
    ----------
    valid_ranges : dict, optional
        {column: (min, max)} overrides for numeric range checks.
    valid_categories : dict, optional
        {column: [allowed_values]} overrides for categorical checks.
    target_binary_columns : list, optional
        Columns expected to be binary (0/1 only).
    numeric_columns : list, optional
        Columns expected to be numeric.
    integer_columns : list, optional
        Columns expected to contain integer-compatible values.
    """

    def __init__(
        self,
        valid_ranges: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
        valid_categories: Optional[Dict[str, List[Any]]] = None,
        target_binary_columns: Optional[List[str]] = None,
        numeric_columns: Optional[List[str]] = None,
        integer_columns: Optional[List[str]] = None,
    ) -> None:
        self.valid_ranges = valid_ranges or DEFAULT_VALID_RANGES
        self.valid_categories = valid_categories or DEFAULT_VALID_CATEGORIES
        self.target_binary_columns = (
            target_binary_columns or DEFAULT_TARGET_BINARY_COLUMNS
        )
        self.numeric_columns = numeric_columns or DEFAULT_NUMERIC_COLUMNS
        self.integer_columns = integer_columns or DEFAULT_INTEGER_COLUMNS

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(
        self,
        df: pd.DataFrame,
        dataset_name: str = "blast_data",
    ) -> ValidationReport:
        """
        Run all validation checks and return a ValidationReport.

        Parameters
        ----------
        df : pd.DataFrame
            The loaded dataset. This DataFrame is never modified.
        dataset_name : str
            Label used in the report header.

        Returns
        -------
        ValidationReport
        """
        report = ValidationReport(
            dataset_name=dataset_name,
            num_rows=len(df),
            num_columns=len(df.columns),
        )

        self._check_missing_values(df, report)
        self._check_duplicate_rows(df, report)
        self._check_infinite_values(df, report)
        self._check_numeric_dtypes(df, report)
        self._check_integer_values(df, report)
        self._check_target_binary_encoding(df, report)
        self._check_valid_ranges(df, report)
        self._check_valid_categories(df, report)
        self._check_feature_target_overlap(df, report)
        self._check_low_variance(df, report)

        return report

    # ------------------------------------------------------------------
    # Individual checks (each appends issues to report)
    # ------------------------------------------------------------------

    def _check_missing_values(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        total_missing = int(df.isnull().sum().sum())
        if total_missing == 0:
            report.issues.append(ValidationIssue(
                severity="INFO",
                check="missing_values",
                column=None,
                count=0,
                details="No missing values found in any column.",
            ))
        else:
            for col in df.columns:
                n_miss = int(df[col].isnull().sum())
                if n_miss > 0:
                    pct = 100 * n_miss / len(df)
                    report.issues.append(ValidationIssue(
                        severity="ERROR",
                        check="missing_values",
                        column=col,
                        count=n_miss,
                        details=(
                            f"{n_miss} missing values ({pct:.1f}% of rows). "
                            "Imputation required before modelling."
                        ),
                    ))

    def _check_duplicate_rows(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        n_dups = int(df.duplicated().sum())
        if n_dups == 0:
            report.issues.append(ValidationIssue(
                severity="INFO",
                check="duplicate_rows",
                column=None,
                count=0,
                details="No exact duplicate rows found.",
            ))
        else:
            report.issues.append(ValidationIssue(
                severity="WARNING",
                check="duplicate_rows",
                column=None,
                count=n_dups,
                details=(
                    f"{n_dups} exact duplicate rows detected. "
                    "Consider de-duplication before modelling."
                ),
            ))

    def _check_infinite_values(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        numeric_df = df.select_dtypes(include=[np.number])
        total_inf = int(np.isinf(numeric_df.values).sum())
        if total_inf == 0:
            report.issues.append(ValidationIssue(
                severity="INFO",
                check="infinite_values",
                column=None,
                count=0,
                details="No infinite values found in numeric columns.",
            ))
        else:
            for col in numeric_df.columns:
                n_inf = int(np.isinf(numeric_df[col].values).sum())
                if n_inf > 0:
                    report.issues.append(ValidationIssue(
                        severity="ERROR",
                        check="infinite_values",
                        column=col,
                        count=n_inf,
                        details=(
                            f"{n_inf} infinite values in column '{col}'. "
                            "StandardScaler and tree models will fail on infinite values."
                        ),
                    ))

    def _check_numeric_dtypes(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        for col in self.numeric_columns:
            if col not in df.columns:
                continue
            if not pd.api.types.is_numeric_dtype(df[col]):
                report.issues.append(ValidationIssue(
                    severity="ERROR",
                    check="numeric_dtype",
                    column=col,
                    count=0,
                    details=(
                        f"Column '{col}' expected numeric dtype, "
                        f"got '{df[col].dtype}'."
                    ),
                ))

    def _check_integer_values(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        for col in self.integer_columns:
            if col not in df.columns:
                continue
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
            non_int_mask = df[col].dropna() % 1 != 0
            n_non_int = int(non_int_mask.sum())
            if n_non_int > 0:
                report.issues.append(ValidationIssue(
                    severity="WARNING",
                    check="integer_values",
                    column=col,
                    count=n_non_int,
                    details=(
                        f"{n_non_int} non-integer values found in column "
                        f"'{col}', which is expected to contain integers."
                    ),
                ))

    def _check_target_binary_encoding(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        for col in self.target_binary_columns:
            if col not in df.columns:
                continue
            unique_vals = set(df[col].dropna().unique())
            if not unique_vals.issubset({0, 1}):
                bad_vals = unique_vals - {0, 1}
                report.issues.append(ValidationIssue(
                    severity="ERROR",
                    check="target_binary_encoding",
                    column=col,
                    count=int(df[col].isin(list(bad_vals)).sum()),
                    details=(
                        f"Binary target column '{col}' contains unexpected "
                        f"values: {bad_vals}. Expected only {{0, 1}}."
                    ),
                ))
            else:
                n_pos = int((df[col] == 1).sum())
                n_neg = int((df[col] == 0).sum())
                pct_pos = 100 * n_pos / len(df)
                report.issues.append(ValidationIssue(
                    severity="INFO",
                    check="target_binary_encoding",
                    column=col,
                    count=0,
                    details=(
                        f"Binary encoding valid (0/1). "
                        f"Class distribution: 0={n_neg:,} ({100-pct_pos:.1f}%), "
                        f"1={n_pos:,} ({pct_pos:.1f}%)."
                    ),
                ))

    def _check_valid_ranges(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        for col, (lo, hi) in self.valid_ranges.items():
            if col not in df.columns:
                continue
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
            series = df[col].dropna()
            mask = pd.Series([False] * len(series), index=series.index)
            if lo is not None:
                mask = mask | (series < lo)
            if hi is not None:
                mask = mask | (series > hi)
            n_bad = int(mask.sum())
            if n_bad > 0:
                bounds_str = f"[{lo}, {hi}]"
                actual_min = float(series.min())
                actual_max = float(series.max())
                report.issues.append(ValidationIssue(
                    severity="ERROR",
                    check="valid_range",
                    column=col,
                    count=n_bad,
                    details=(
                        f"{n_bad} values outside expected range {bounds_str}. "
                        f"Observed range: [{actual_min:.4f}, {actual_max:.4f}]."
                    ),
                ))
            else:
                report.issues.append(ValidationIssue(
                    severity="INFO",
                    check="valid_range",
                    column=col,
                    count=0,
                    details=(
                        f"All values within expected range [{lo}, {hi}]. "
                        f"Observed: [{float(series.min()):.4f}, {float(series.max()):.4f}]."
                    ),
                ))

    def _check_valid_categories(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        for col, allowed in self.valid_categories.items():
            if col not in df.columns:
                continue
            invalid_mask = ~df[col].isin(allowed) & df[col].notna()
            n_bad = int(invalid_mask.sum())
            if n_bad > 0:
                bad_vals = sorted(df.loc[invalid_mask, col].unique().tolist())
                report.issues.append(ValidationIssue(
                    severity="ERROR",
                    check="valid_categories",
                    column=col,
                    count=n_bad,
                    details=(
                        f"{n_bad} rows contain unexpected categories: {bad_vals}. "
                        f"Allowed values: {allowed}."
                    ),
                ))
            else:
                dist = df[col].value_counts().to_dict()
                report.issues.append(ValidationIssue(
                    severity="INFO",
                    check="valid_categories",
                    column=col,
                    count=0,
                    details=(
                        f"All categories valid. Distribution: {dist}."
                    ),
                ))

    def _check_feature_target_overlap(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        targets_present = [t for t in ["slope_failure", "vibration_risk"] if t in df.columns]
        report.issues.append(ValidationIssue(
            severity="INFO",
            check="feature_target_separation",
            column=None,
            count=0,
            details=(
                f"Target columns present: {targets_present}. "
                "Ensure these are excluded from model input features. "
                "See config/feature_policy.py for the per-task feature policy."
            ),
        ))

    def _check_low_variance(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        numeric_df = df.select_dtypes(include=[np.number])
        for col in numeric_df.columns:
            if col in self.target_binary_columns:
                continue
            finite_mask = np.isfinite(numeric_df[col])
            finite_vals = numeric_df.loc[finite_mask, col]
            if len(finite_vals) > 1:
                std = float(finite_vals.std())
                if std == 0:
                    report.issues.append(ValidationIssue(
                        severity="WARNING",
                        check="low_variance",
                        column=col,
                        count=0,
                        details=(
                            f"Column '{col}' has zero variance (constant value). "
                            "This feature will contribute nothing to the model."
                        ),
                    ))
