"""
Stage 3 Deterministic Rule-Based Explanation Engine.

Project: LLM-Assisted Predictive Analytics & Rule-Based Explanation System for Slope Failure

Design Principles:
1. Rules are explicit, deterministic, and testable.
2. Validated schema/domain rules (grounded in config/config.py and src/data/validator.py)
   are strictly distinguished from illustrative prototype rules and prototype-derived indicators.
3. Missing, non-finite, non-integer (for integer fields), or out-of-range measurements
   are safely detected and reported.
4. Display risk categories (LOW_RISK / ELEVATED_RISK / HIGH_RISK) are explicitly
   distinguished from the model's validation-selected binary classification threshold.
5. Never claims physical causation based on ML feature importance.
6. Completely independent of LLM availability.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from src.data.validator import (
    DEFAULT_INTEGER_COLUMNS,
    DEFAULT_VALID_CATEGORIES,
    DEFAULT_VALID_RANGES,
)

REQUIRED_RAW_INPUT_FIELDS: List[str] = [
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
]

INTEGER_INPUT_FIELDS = set(DEFAULT_INTEGER_COLUMNS) & set(REQUIRED_RAW_INPUT_FIELDS)


def _safe_float(value: Any) -> Optional[float]:
    """Convert value to finite float, returning None if missing, boolean, NaN, or infinite."""
    if value is None or isinstance(value, bool):
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return fval


def validate_raw_inputs(raw_input: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate all 13 required input fields against DEFAULT_VALID_RANGES,
    DEFAULT_VALID_CATEGORIES, and integer-field constraints.

    Returns a dictionary with:
    - valid: bool
    - missing_measurements: list[str]
    - invalid_measurements: list[dict]
    - cleaned_row: dict (only populated with valid parsed values)
    """
    missing_fields: List[str] = []
    invalid_fields: List[Dict[str, Any]] = []
    cleaned_row: Dict[str, Any] = {}

    for field in REQUIRED_RAW_INPUT_FIELDS:
        if field not in raw_input or raw_input[field] is None or raw_input[field] == "":
            missing_fields.append(field)
            continue

        if field == "blast_type":
            if not isinstance(raw_input[field], str):
                invalid_fields.append({
                    "field": field,
                    "value": str(raw_input[field]),
                    "reason": f"Must be a string in {DEFAULT_VALID_CATEGORIES['blast_type']}",
                })
                continue
            btype = raw_input[field].strip().lower()
            allowed = DEFAULT_VALID_CATEGORIES["blast_type"]
            if btype not in allowed:
                invalid_fields.append({
                    "field": field,
                    "value": btype[:32],
                    "reason": f"Unsupported blast_type; must be one of {allowed}",
                })
                continue
            cleaned_row[field] = btype
            continue

        val = _safe_float(raw_input[field])
        if val is None:
            invalid_fields.append({
                "field": field,
                "value": str(raw_input[field])[:32],
                "reason": "Value must be a finite number",
            })
            continue

        if field in INTEGER_INPUT_FIELDS and not val.is_integer():
            invalid_fields.append({
                "field": field,
                "value": val,
                "reason": f"Field '{field}' must be an integer value",
            })
            continue

        bounds = DEFAULT_VALID_RANGES.get(field)
        if bounds is not None:
            min_v, max_v = bounds
            if min_v is not None and val < min_v:
                invalid_fields.append({
                    "field": field,
                    "value": val,
                    "reason": f"Below minimum valid bound ({min_v})",
                })
                continue
            if max_v is not None and val > max_v:
                invalid_fields.append({
                    "field": field,
                    "value": val,
                    "reason": f"Exceeds maximum valid bound ({max_v})",
                })
                continue

        cleaned_row[field] = int(val) if field in INTEGER_INPUT_FIELDS else val

    return {
        "valid": len(missing_fields) == 0 and len(invalid_fields) == 0,
        "missing_measurements": missing_fields,
        "invalid_measurements": invalid_fields,
        "cleaned_row": cleaned_row,
    }


class RuleEngine:
    """
    Deterministic rule-based explanation engine that interprets ML predictions,
    validates input measurements, evaluates explicit domain/prototype rules,
    and produces structured warning and uncertainty metadata.
    """

    def evaluate(
        self,
        raw_input: Dict[str, Any],
        predicted_probability: float,
        decision_threshold: float,
        predicted_class: int,
        model_explanation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate deterministic rules against raw inputs and ML output."""
        validation = validate_raw_inputs(raw_input)
        missing_fields = validation["missing_measurements"]
        invalid_fields = validation["invalid_measurements"]
        cleaned_row = validation["cleaned_row"]
        numeric_vals: Dict[str, float] = {
            k: float(v) for k, v in cleaned_row.items() if k != "blast_type"
        }

        # 1. Compute prototype-derived indicators safely with explicit formulas/units
        prototype_indicators = self._compute_prototype_indicators(numeric_vals)

        # 2. Interpret ML probability vs. validation threshold and display risk grouping
        prob = max(0.0, min(1.0, float(predicted_probability)))
        thresh = max(0.0, min(1.0, float(decision_threshold)))
        margin = round(prob - thresh, 4)

        if predicted_class == 1:
            risk_category = "HIGH_RISK" if prob >= 0.5 else "ELEVATED_RISK"
            predicted_label = "FAILURE"
        else:
            risk_category = "LOW_RISK"
            predicted_label = "SAFE"

        risk_category_note = (
            f"Binary classification ({predicted_label}) is determined solely by the validation-selected "
            f"F-beta threshold ({thresh:.4f}). Display risk categories (LOW_RISK < {thresh:.4f}; "
            f"ELEVATED_RISK in [{thresh:.4f}, 0.50); HIGH_RISK >= 0.50) are illustrative presentation "
            "groupings only and NOT validated geotechnical thresholds."
        )

        triggered_rules: List[Dict[str, Any]] = []
        warning_indicators: List[str] = []

        # Rule A: Decision threshold rule (VALIDATED_DOMAIN - model operating point)
        if predicted_class == 1:
            triggered_rules.append({
                "rule_id": "MODEL_THRESHOLD_EXCEEDED",
                "rule_type": "VALIDATED_DOMAIN",
                "severity": "HIGH" if prob >= 0.5 else "WARNING",
                "condition": f"calibrated_probability ({prob:.4f}) >= validation_threshold ({thresh:.4f})",
                "reason": (
                    f"Calibrated failure probability ({prob:.4f}) meets or exceeds the "
                    f"validation-selected F-beta (beta=2.0) threshold ({thresh:.4f}), classifying "
                    "this event as FAILURE to prioritize recall."
                ),
            })
            warning_indicators.append(
                f"Predicted failure probability ({prob:.1%}) exceeds decision threshold ({thresh:.1%})."
            )
        else:
            triggered_rules.append({
                "rule_id": "MODEL_THRESHOLD_BELOW",
                "rule_type": "VALIDATED_DOMAIN",
                "severity": "INFO",
                "condition": f"calibrated_probability ({prob:.4f}) < validation_threshold ({thresh:.4f})",
                "reason": (
                    f"Calibrated failure probability ({prob:.4f}) is below the validation-selected "
                    f"threshold ({thresh:.4f}), classifying this event as SAFE."
                ),
            })

        # Rule B: Data completeness & validity rule (VALIDATED_DOMAIN)
        if missing_fields or invalid_fields:
            triggered_rules.append({
                "rule_id": "INPUT_DATA_QUALITY_ISSUE",
                "rule_type": "VALIDATED_DOMAIN",
                "severity": "WARNING",
                "condition": f"missing={len(missing_fields)}, invalid={len(invalid_fields)}",
                "reason": (
                    "One or more required blast/geotechnical measurements are missing or outside "
                    "valid schema bounds; model confidence and rule checks may be degraded."
                ),
            })
            if missing_fields:
                warning_indicators.append(f"Missing measurements: {', '.join(missing_fields)}")
            if invalid_fields:
                bad_names = [item["field"] for item in invalid_fields]
                warning_indicators.append(f"Out-of-range/invalid measurements: {', '.join(bad_names)}")

        # Rule C: Blast geometry pattern check (consistent [0.8, 1.2] illustrative range)
        bs_entry = prototype_indicators.get("prototype_burden_spacing_ratio")
        bs_ratio = bs_entry["value"] if bs_entry else None
        if bs_ratio is not None and (bs_ratio < 0.8 or bs_ratio > 1.2):
            triggered_rules.append({
                "rule_id": "PROTO_BURDEN_SPACING_RATIO_OUTSIDE_TYPICAL",
                "rule_type": "ILLUSTRATIVE_PROTOTYPE",
                "severity": "WARNING",
                "condition": f"prototype_burden_spacing_ratio ({bs_ratio:.3f}) outside [0.8, 1.2]",
                "reason": (
                    f"Illustrative prototype indicator: burden-to-spacing ratio ({bs_ratio:.3f}) "
                    "lies outside the [0.8, 1.2] illustrative pattern range."
                ),
            })
            warning_indicators.append(
                f"Illustrative pattern check: burden/spacing ratio ({bs_ratio:.2f}) outside [0.8, 1.2]."
            )

        # Rule D: Illustrative prototype risk rules
        slope_deg = numeric_vals.get("slope_angle_deg")
        rqd_pct = numeric_vals.get("rock_rqd_percent")
        if slope_deg is not None and rqd_pct is not None and slope_deg >= 60.0 and rqd_pct <= 40.0:
            triggered_rules.append({
                "rule_id": "PROTO_STEEP_SLOPE_LOW_RQD",
                "rule_type": "ILLUSTRATIVE_PROTOTYPE",
                "severity": "HIGH",
                "condition": f"slope_angle_deg ({slope_deg:.1f}) >= 60.0 AND rock_rqd_percent ({rqd_pct:.1f}) <= 40.0",
                "reason": (
                    "Illustrative prototype indicator: steep slope angle combined with low Rock "
                    "Quality Designation (RQD) in the synthetic training distribution."
                ),
            })
            warning_indicators.append(
                f"Illustrative steep-slope + low-RQD condition ({slope_deg:.1f} deg, {rqd_pct:.1f}% RQD)."
            )

        spec_charge = numeric_vals.get("specific_charge_kg_m3")
        if spec_charge is not None and spec_charge >= 1.0:
            triggered_rules.append({
                "rule_id": "PROTO_ELEVATED_SPECIFIC_CHARGE",
                "rule_type": "ILLUSTRATIVE_PROTOTYPE",
                "severity": "WARNING",
                "condition": f"specific_charge_kg_m3 ({spec_charge:.3f}) >= 1.0",
                "reason": (
                    "Illustrative prototype indicator: specific charge >= 1.0 kg/m3 represents "
                    "elevated explosive energy per unit rock volume."
                ),
            })
            warning_indicators.append(f"Illustrative elevated specific charge ({spec_charge:.2f} kg/m3).")

        btype = cleaned_row.get("blast_type", "")
        max_delay = numeric_vals.get("max_charge_per_delay_kg")
        if btype == "production" and max_delay is not None and max_delay >= 10.0:
            triggered_rules.append({
                "rule_id": "PROTO_PRODUCTION_HIGH_DELAY_CHARGE",
                "rule_type": "ILLUSTRATIVE_PROTOTYPE",
                "severity": "WARNING",
                "condition": f"blast_type == 'production' AND max_charge_per_delay_kg ({max_delay:.2f}) >= 10.0",
                "reason": (
                    "Illustrative prototype indicator: production blast with max charge per delay >= 10.0 kg."
                ),
            })
            warning_indicators.append(
                f"Illustrative production blast with high delay charge ({max_delay:.1f} kg)."
            )

        dist_struct = numeric_vals.get("distance_to_structure_m")
        if dist_struct is not None and dist_struct <= 50.0:
            triggered_rules.append({
                "rule_id": "PROTO_NEAR_STRUCTURE_PROXIMITY",
                "rule_type": "ILLUSTRATIVE_PROTOTYPE",
                "severity": "WARNING",
                "condition": f"distance_to_structure_m ({dist_struct:.1f}) <= 50.0",
                "reason": (
                    "Illustrative prototype indicator: blast distance to structure <= 50.0 m."
                ),
            })
            warning_indicators.append(f"Illustrative close structure proximity ({dist_struct:.1f} m).")

        # 3. Important contributing factors from ML explanation (no causal claims)
        important_factors: List[Dict[str, Any]] = []
        if model_explanation:
            for item in model_explanation.get("top_model_contributions", []):
                important_factors.append({
                    "feature": item.get("feature"),
                    "value": item.get("value"),
                    "model_contribution": item.get("model_contribution"),
                    "contribution_unit": item.get("contribution_unit"),
                    "direction": item.get("direction"),
                })

        # 4. Uncertainty metadata
        near_boundary = abs(margin) <= 0.05
        uncertainty_reasons: List[str] = [
            "Model trained on synthetic data (src/utils.py); predictions do not establish real-world geotechnical validity."
        ]
        if near_boundary:
            uncertainty_reasons.append(
                f"Probability ({prob:.4f}) is within 0.05 of the decision threshold ({thresh:.4f})."
            )
        if missing_fields or invalid_fields:
            uncertainty_reasons.append(
                "Input data contains missing or invalid measurements that reduce reliability."
            )

        uncertainty_level = (
            "HIGH" if (missing_fields or invalid_fields or near_boundary) else "MODERATE"
        )

        # 5. Deterministic explanation summary
        proto_count = sum(1 for r in triggered_rules if r["rule_type"] == "ILLUSTRATIVE_PROTOTYPE")
        summary = (
            f"Classified as {predicted_label} (display grouping: {risk_category}) with calibrated "
            f"failure probability {prob:.4f} against validation threshold {thresh:.4f} (margin {margin:+.4f}). "
            f"Evaluated {len(triggered_rules)} deterministic rule(s) ({proto_count} illustrative prototype)."
        )

        return {
            "predicted_risk_category": risk_category,
            "risk_category_note": risk_category_note,
            "predicted_label": predicted_label,
            "predicted_failure_probability": round(prob, 4),
            "applied_decision_threshold": round(thresh, 4),
            "threshold_margin": margin,
            "triggered_rules": triggered_rules,
            "important_contributing_factors": important_factors,
            "warning_indicators": warning_indicators,
            "missing_measurements": missing_fields,
            "invalid_measurements": invalid_fields,
            "prototype_derived_indicators": prototype_indicators,
            "explanation_summary": summary,
            "uncertainty_information": {
                "uncertainty_level": uncertainty_level,
                "near_decision_boundary": near_boundary,
                "reasons": uncertainty_reasons,
            },
            "non_causation_disclaimer": (
                "Rule indicators, prototype-derived ratios, and ML feature contributions reflect "
                "statistical patterns in the synthetic prototype dataset and do not establish physical "
                "geotechnical causation."
            ),
        }

    def _compute_prototype_indicators(self, vals: Dict[str, float]) -> Dict[str, Dict[str, Any]]:
        """
        Compute experimental prototype-derived pre-blast indicators with explicit
        formulas, units, and PROTOTYPE_DERIVED labels.
        """
        out: Dict[str, Dict[str, Any]] = {}

        if {"total_charge_kg", "hole_depth_m", "num_holes"}.issubset(vals):
            denom = max(abs(vals["hole_depth_m"] * vals["num_holes"]), 1e-6)
            out["prototype_charge_per_drilling_length_kg_m"] = {
                "status": "PROTOTYPE_DERIVED",
                "value": round(vals["total_charge_kg"] / denom, 4),
                "unit": "kg/m",
                "formula": "total_charge_kg / (hole_depth_m * num_holes)",
                "note": "Experimental charge per unit drilling length (kg/m); NOT a conventional volumetric powder factor (kg/m3).",
            }

        if {"burden_m", "spacing_m"}.issubset(vals):
            denom = max(abs(vals["spacing_m"]), 1e-6)
            out["prototype_burden_spacing_ratio"] = {
                "status": "PROTOTYPE_DERIVED",
                "value": round(vals["burden_m"] / denom, 4),
                "unit": "dimensionless",
                "formula": "burden_m / spacing_m",
                "note": "Experimental geometric pattern ratio.",
            }

        if {"max_charge_per_delay_kg", "hole_depth_m"}.issubset(vals):
            denom = max(abs(vals["hole_depth_m"]), 1e-6)
            out["prototype_linear_charge_density_kg_m"] = {
                "status": "PROTOTYPE_DERIVED",
                "value": round(vals["max_charge_per_delay_kg"] / denom, 4),
                "unit": "kg/m",
                "formula": "max_charge_per_delay_kg / hole_depth_m",
                "note": "Experimental linear charge concentration per hole depth.",
            }

        if {"rock_ucs_mpa", "rock_rqd_percent"}.issubset(vals):
            out["prototype_ucs_rqd_index_mpa"] = {
                "status": "PROTOTYPE_DERIVED",
                "value": round(vals["rock_ucs_mpa"] * vals["rock_rqd_percent"] / 100.0, 4),
                "unit": "MPa",
                "formula": "rock_ucs_mpa * rock_rqd_percent / 100.0",
                "note": "Experimental composite rock-strength indicator; unvalidated heuristic.",
            }

        if {"rock_rqd_percent", "slope_angle_deg"}.issubset(vals):
            denom = max(abs(vals["slope_angle_deg"]), 1e-6)
            out["prototype_rqd_slope_ratio_pct_per_deg"] = {
                "status": "PROTOTYPE_DERIVED",
                "value": round(vals["rock_rqd_percent"] / denom, 4),
                "unit": "%/deg",
                "formula": "rock_rqd_percent / slope_angle_deg",
                "note": "Experimental heuristic ratio; NOT a geomechanical factor of safety.",
            }

        if {"max_charge_per_delay_kg", "num_holes"}.issubset(vals):
            out["prototype_instantaneous_charge_proxy_kg"] = {
                "status": "PROTOTYPE_DERIVED",
                "value": round(vals["max_charge_per_delay_kg"] * vals["num_holes"], 4),
                "unit": "kg",
                "formula": "max_charge_per_delay_kg * num_holes",
                "note": "Experimental delay-round energy proxy; not a validated blast energy standard.",
            }

        return out


def evaluate_slope_failure_rules(
    raw_input: Dict[str, Any],
    predicted_probability: float,
    decision_threshold: float,
    predicted_class: int,
    model_explanation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Convenience wrapper around RuleEngine.evaluate()."""
    return RuleEngine().evaluate(
        raw_input=raw_input,
        predicted_probability=predicted_probability,
        decision_threshold=decision_threshold,
        predicted_class=predicted_class,
        model_explanation=model_explanation,
    )
