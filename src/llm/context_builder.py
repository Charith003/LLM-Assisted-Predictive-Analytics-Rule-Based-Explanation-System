"""
Structured Context Builder for Stage 3 LLM Explanations.

Project: LLM-Assisted Predictive Analytics & Rule-Based Explanation System for Slope Failure

Responsibilities:
1. Assemble a clean, self-contained JSON context from ML outputs, rule-engine
   findings, model-specific explanations, sanitized input features, model
   limitations, and dataset provenance.
2. Validate categorical inputs (blast_type) against DEFAULT_VALID_CATEGORIES.
3. Escape literal context delimiters in string inputs to prevent prompt-delimiter breakout.
4. Never generate or modify ML predictions, probabilities, or thresholds.
5. Never include raw training or test datasets, test observations, or test labels.
"""

from __future__ import annotations

from typing import Any, Dict, List

from src.data.validator import DEFAULT_VALID_CATEGORIES

ALLOWED_CONTEXT_INPUT_FIELDS: List[str] = [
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

DEFAULT_DATASET_PROVENANCE: Dict[str, Any] = {
    "dataset_type": "SYNTHETIC",
    "records": 5000,
    "generator": "src/utils.py -> create_sample_dataset()",
    "known_limitations": (
        "Dataset is programmatically generated using random sampling and a heuristic formula. "
        "It does not represent real field measurements from any mine or railway slope."
    ),
}

DEFAULT_MODEL_LIMITATIONS: List[str] = [
    "Trained on synthetic data only; not validated against real-world geotechnical field observations.",
    "Probability calibration (Platt/sigmoid scaling) is fitted on synthetic training folds.",
    "Feature contributions reflect mathematical behavior on the model decision boundary, not physical causation.",
    "Prototype-derived indicators are experimental heuristics, not certified engineering factors of safety.",
    "Research prototype only; not a certified geotechnical safety assessment tool.",
]


def _sanitize_value(val: Any) -> Any:
    """
    Sanitize user-supplied values: strip non-printable control characters,
    escape angle-bracket delimiters, and cap string length.
    """
    if isinstance(val, str):
        cleaned = "".join(ch for ch in val if ch.isprintable())
        cleaned = cleaned.replace("<", "&lt;").replace(">", "&gt;")
        return cleaned[:64]
    return val


class ContextBuilder:
    """Build structured, leakage-free context payloads for Stage 3 LLM explanations."""

    def build(
        self,
        model_name: str,
        predicted_class: int,
        predicted_label: str,
        calibrated_probability: float,
        decision_threshold: float,
        rule_engine_result: Dict[str, Any],
        model_explanation: Dict[str, Any],
        raw_input: Dict[str, Any],
        model_limitations: List[str] | None = None,
        dataset_provenance: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """
        Assemble the structured context dictionary without altering ML outputs
        or exposing any training/test dataset rows.
        """
        if "blast_type" in raw_input and raw_input["blast_type"] is not None:
            if not isinstance(raw_input["blast_type"], str):
                raise ValueError("Unsupported blast_type: must be a string.")
            btype = raw_input["blast_type"].strip().lower()
            allowed = DEFAULT_VALID_CATEGORIES["blast_type"]
            if btype not in allowed:
                raise ValueError(f"Unsupported blast_type '{btype[:32]}'; must be one of {allowed}.")

        sanitized_inputs = {
            k: _sanitize_value(
                raw_input[k].strip().lower() if k == "blast_type" and isinstance(raw_input[k], str) else raw_input[k]
            )
            for k in ALLOWED_CONTEXT_INPUT_FIELDS
            if k in raw_input
        }

        ml_summary = {
            "selected_model_name": str(model_name),
            "predicted_class": int(predicted_class),
            "predicted_label": str(predicted_label),
            "calibrated_failure_probability": round(float(calibrated_probability), 4),
            "validation_decision_threshold": round(float(decision_threshold), 4),
            "explanation_method": model_explanation.get("explanation_method", "unavailable"),
            "top_model_contributions": model_explanation.get("top_model_contributions", []),
            "global_feature_importance": model_explanation.get("global_feature_importance", []),
        }
        if "intercept" in model_explanation:
            ml_summary["intercept"] = model_explanation["intercept"]
        if "base_model_log_odds" in model_explanation:
            ml_summary["base_model_log_odds"] = model_explanation["base_model_log_odds"]
        if "calibration_note" in model_explanation:
            ml_summary["calibration_note"] = model_explanation["calibration_note"]

        return {
            "ml_prediction": ml_summary,
            "rule_engine_assessment": {
                "predicted_risk_category": rule_engine_result.get("predicted_risk_category"),
                "risk_category_note": rule_engine_result.get("risk_category_note"),
                "triggered_rules": rule_engine_result.get("triggered_rules", []),
                "warning_indicators": rule_engine_result.get("warning_indicators", []),
                "missing_measurements": rule_engine_result.get("missing_measurements", []),
                "invalid_measurements": rule_engine_result.get("invalid_measurements", []),
                "prototype_derived_indicators": rule_engine_result.get("prototype_derived_indicators", {}),
                "uncertainty_information": rule_engine_result.get("uncertainty_information", {}),
            },
            "input_feature_values": sanitized_inputs,
            "model_limitations": list(model_limitations or DEFAULT_MODEL_LIMITATIONS),
            "dataset_provenance": dict(dataset_provenance or DEFAULT_DATASET_PROVENANCE),
        }
