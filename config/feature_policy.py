"""
Feature Policy Configuration
==============================
LLM-Assisted Predictive Analytics & Rule-Based Explanation System for Slope Failure

This module defines which input features are ALLOWED for each prediction task
and documents the rationale for exclusions.

IMPORTANT: Do not automatically use all columns as model inputs.
Review the exclusion rationale before changing any policy.
"""

from typing import Dict, List, FrozenSet

# ---------------------------------------------------------------------------
# Common exclusions (apply to ALL prediction tasks)
# ---------------------------------------------------------------------------
# These columns must never appear as model input features.

ALWAYS_EXCLUDED: Dict[str, str] = {
    "slope_failure": "PRIMARY TARGET — must never be an input feature",
    "vibration_risk": "SECONDARY TARGET — must never be an input feature",
    "ppv_mm_s": (
        "POST-EVENT / DERIVED column. PPV is computed from distance and charge "
        "parameters AFTER the blast. It is used to generate vibration_risk labels. "
        "Including it as a feature for vibration_risk prediction is DIRECT LABEL LEAKAGE. "
        "Including it as a feature for slope_failure prediction may constitute "
        "post-event information leakage (PPV can only be measured after blasting)."
    ),
}

# ---------------------------------------------------------------------------
# Domain-knowledge engineered features (applied pre-split, verified physically)
# ---------------------------------------------------------------------------
ENGINEERED_FEATURES: List[str] = [
    "powder_factor",
    "burden_spacing_ratio",
    "charge_concentration",
    "rock_quality_index",
    "slope_stability_factor",
    "blast_intensity",
]

# ---------------------------------------------------------------------------
# Task 1: Slope Failure Prediction
# ---------------------------------------------------------------------------
# Input features permitted for predicting slope_failure (binary 0/1).
# Target: slope_failure
#
# Exclusion rationale for each removed column:
#   - slope_failure:  it IS the target
#   - vibration_risk: secondary target; derived from ppv_mm_s which is post-event
#   - ppv_mm_s:       post-event derived value (see ALWAYS_EXCLUDED)
#   - distance_to_structure_m:
#       Included with CAUTION flag. Distance affects PPV but does not directly
#       cause slope failure. It may be a valid pre-blast design parameter.
#       Flag is noted in documentation; it is kept here but excluded in a
#       strict-leakage variant.

SLOPE_FAILURE_FEATURES: List[str] = [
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
    # distance_to_structure_m: a blast design parameter known before blasting;
    # retained but should be reviewed if model is generalised to new sites.
    "distance_to_structure_m",
]

SLOPE_FAILURE_TARGET: str = "slope_failure"

SLOPE_FAILURE_EXCLUDED: Dict[str, str] = {
    "slope_failure": "TARGET VARIABLE",
    "vibration_risk": "Secondary target — not a valid input feature",
    "ppv_mm_s": "Post-event derived value — excluded to prevent leakage",
}

# ---------------------------------------------------------------------------
# Task 2: Vibration Risk Prediction
# ---------------------------------------------------------------------------
# Input features permitted for predicting vibration_risk (binary 0/1).
# Target: vibration_risk
#
# Exclusion rationale:
#   - ppv_mm_s:               DIRECT LABEL LEAKAGE — vibration_risk := (ppv > 50)
#   - slope_failure:          PRIMARY TARGET — not a valid input for this task
#   - vibration_risk:         it IS the target
#   - distance_to_structure_m:
#       CAUTION: distance is a direct input to the PPV formula used to generate
#       vibration_risk labels. Including it may constitute indirect leakage
#       in this synthetic dataset context.
#       It is EXCLUDED from vibration risk prediction by default for this reason.
#       In real data where distance is measured independently of PPV sensors,
#       this exclusion should be reconsidered.

VIBRATION_RISK_FEATURES: List[str] = [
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
    # distance_to_structure_m excluded: contributes to PPV formula
    # which generated vibration_risk labels — indirect synthetic leakage.
]

VIBRATION_RISK_TARGET: str = "vibration_risk"

VIBRATION_RISK_EXCLUDED: Dict[str, str] = {
    "ppv_mm_s": "DIRECT LABEL LEAKAGE — vibration_risk is derived from ppv_mm_s",
    "slope_failure": "Primary target for slope failure task — not a valid input here",
    "vibration_risk": "TARGET VARIABLE",
    "distance_to_structure_m": (
        "Indirect leakage risk: distance is a direct input to the PPV formula "
        "that generated vibration_risk labels in this synthetic dataset."
    ),
}

# ---------------------------------------------------------------------------
# Policy lookup helpers
# ---------------------------------------------------------------------------

TASK_POLICIES: Dict[str, Dict] = {
    "slope_failure": {
        "features": SLOPE_FAILURE_FEATURES,
        "target": SLOPE_FAILURE_TARGET,
        "excluded": SLOPE_FAILURE_EXCLUDED,
        "description": "Predict binary slope failure outcome from pre-blast parameters.",
    },
    "vibration_risk": {
        "features": VIBRATION_RISK_FEATURES,
        "target": VIBRATION_RISK_TARGET,
        "excluded": VIBRATION_RISK_EXCLUDED,
        "description": "Predict binary vibration risk class from blast design parameters.",
    },
}


def get_policy(task: str) -> Dict:
    """
    Return the feature policy for a given prediction task.

    Args:
        task: One of 'slope_failure' or 'vibration_risk'.

    Returns:
        Dict with keys: features, target, excluded, description.

    Raises:
        ValueError: If the task name is not recognised.
    """
    if task not in TASK_POLICIES:
        raise ValueError(
            f"Unknown prediction task '{task}'. "
            f"Valid tasks: {list(TASK_POLICIES.keys())}"
        )
    return TASK_POLICIES[task]


def get_allowed_features(task: str, include_engineered: bool = False) -> List[str]:
    """
    Return the list of allowed input feature names for a task.

    Args:
        task: Prediction task name ('slope_failure' or 'vibration_risk').
        include_engineered: If True, appends the domain engineered features.
    """
    base = list(get_policy(task)["features"])
    if include_engineered:
        base.extend(ENGINEERED_FEATURES)
    return base


def get_target_column(task: str) -> str:
    """Return the target column name for a task."""
    return get_policy(task)["target"]


def get_excluded_columns(task: str) -> Dict[str, str]:
    """Return dict of {column: exclusion_reason} for a task."""
    return get_policy(task)["excluded"]
