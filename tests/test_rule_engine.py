"""
Tests for Stage 3 Deterministic Rule-Based Explanation Engine.

Covers:
1. Valid input rule evaluation (FAILURE vs SAFE).
2. Missing input values detection.
3. Invalid / out-of-range / NaN / infinite measurements.
4. Boundary conditions near decision threshold.
5. Multiple triggered illustrative prototype rules.
6. Explicit distinction between VALIDATED_DOMAIN and ILLUSTRATIVE_PROTOTYPE rules.
7. Deterministic repeatability.
"""

import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explanation.rule_engine import RuleEngine


def _valid_sample():
    return {
        "burden_m": 1.5,
        "spacing_m": 1.8,
        "hole_depth_m": 2.5,
        "hole_diameter_mm": 38,
        "num_holes": 18,
        "max_charge_per_delay_kg": 6.0,
        "total_charge_kg": 30.0,
        "specific_charge_kg_m3": 0.6,
        "slope_angle_deg": 45.0,
        "blast_type": "controlled",
        "rock_ucs_mpa": 70.0,
        "rock_rqd_percent": 75.0,
        "distance_to_structure_m": 120.0,
    }


class TestRuleEngine:
    def test_valid_safe_input_rules(self):
        engine = RuleEngine()
        res = engine.evaluate(
            raw_input=_valid_sample(),
            predicted_probability=0.08,
            decision_threshold=0.16,
            predicted_class=0,
        )
        assert res["predicted_label"] == "SAFE"
        assert res["predicted_risk_category"] == "LOW_RISK"
        assert res["missing_measurements"] == []
        assert res["invalid_measurements"] == []
        rule_ids = [r["rule_id"] for r in res["triggered_rules"]]
        assert "MODEL_THRESHOLD_BELOW" in rule_ids

    def test_missing_input_values_detected(self):
        sample = _valid_sample()
        del sample["rock_rqd_percent"]
        sample["burden_m"] = None

        res = RuleEngine().evaluate(sample, 0.30, 0.16, 1)
        assert "rock_rqd_percent" in res["missing_measurements"]
        assert "burden_m" in res["missing_measurements"]
        rule_ids = [r["rule_id"] for r in res["triggered_rules"]]
        assert "INPUT_DATA_QUALITY_ISSUE" in rule_ids
        assert res["uncertainty_information"]["uncertainty_level"] == "HIGH"

    def test_invalid_measurements_detected(self):
        sample = _valid_sample()
        sample["slope_angle_deg"] = 110.0  # > 90
        sample["rock_rqd_percent"] = -5.0  # < 0
        sample["blast_type"] = "nuclear"   # invalid category
        sample["spacing_m"] = float("nan") # non-finite

        res = RuleEngine().evaluate(sample, 0.25, 0.16, 1)
        bad_fields = {item["field"] for item in res["invalid_measurements"]}
        assert {"slope_angle_deg", "rock_rqd_percent", "blast_type", "spacing_m"}.issubset(bad_fields)
        assert res["uncertainty_information"]["uncertainty_level"] == "HIGH"

    def test_boundary_condition_near_threshold(self):
        res = RuleEngine().evaluate(
            raw_input=_valid_sample(),
            predicted_probability=0.18,
            decision_threshold=0.16,
            predicted_class=1,
        )
        assert res["predicted_risk_category"] == "ELEVATED_RISK"
        assert res["uncertainty_information"]["near_decision_boundary"] is True
        assert res["uncertainty_information"]["uncertainty_level"] == "HIGH"

    def test_multiple_illustrative_prototype_rules_triggered(self):
        sample = _valid_sample()
        sample.update({
            "burden_m": 2.5,
            "spacing_m": 1.5,  # ratio = 1.667 > 1.2
            "slope_angle_deg": 65.0,
            "rock_rqd_percent": 30.0,
            "specific_charge_kg_m3": 1.25,
            "blast_type": "production",
            "max_charge_per_delay_kg": 15.0,
            "distance_to_structure_m": 35.0,
        })
        res = RuleEngine().evaluate(sample, 0.72, 0.16, 1)
        assert res["predicted_risk_category"] == "HIGH_RISK"
        rule_map = {r["rule_id"]: r["rule_type"] for r in res["triggered_rules"]}

        assert rule_map["MODEL_THRESHOLD_EXCEEDED"] == "VALIDATED_DOMAIN"
        assert rule_map["PROTO_BURDEN_SPACING_RATIO_OUTSIDE_TYPICAL"] == "ILLUSTRATIVE_PROTOTYPE"
        assert rule_map["PROTO_STEEP_SLOPE_LOW_RQD"] == "ILLUSTRATIVE_PROTOTYPE"
        assert rule_map["PROTO_ELEVATED_SPECIFIC_CHARGE"] == "ILLUSTRATIVE_PROTOTYPE"
        assert rule_map["PROTO_PRODUCTION_HIGH_DELAY_CHARGE"] == "ILLUSTRATIVE_PROTOTYPE"
        assert rule_map["PROTO_NEAR_STRUCTURE_PROXIMITY"] == "ILLUSTRATIVE_PROTOTYPE"

    def test_deterministic_output(self):
        sample = _valid_sample()
        engine = RuleEngine()
        r1 = engine.evaluate(sample, 0.42, 0.16, 1)
        r2 = engine.evaluate(sample, 0.42, 0.16, 1)
        assert r1 == r2

    def test_integer_field_validation(self):
        from src.explanation.rule_engine import validate_raw_inputs

        sample = _valid_sample()
        sample["num_holes"] = 18.5
        sample["hole_diameter_mm"] = 38.25
        res = validate_raw_inputs(sample)
        assert res["valid"] is False
        bad = {item["field"] for item in res["invalid_measurements"]}
        assert bad == {"num_holes", "hole_diameter_mm"}

    def test_boundary_values_for_all_fields(self):
        from src.explanation.rule_engine import validate_raw_inputs

        # Valid lower/upper boundaries
        boundary_ok = _valid_sample()
        boundary_ok.update({
            "burden_m": 0.0,
            "spacing_m": 0.0,
            "hole_depth_m": 0.0,
            "hole_diameter_mm": 0,
            "num_holes": 1,
            "max_charge_per_delay_kg": 0.0,
            "total_charge_kg": 0.0,
            "specific_charge_kg_m3": 0.0,
            "slope_angle_deg": 90.0,
            "rock_ucs_mpa": 0.0,
            "rock_rqd_percent": 100.0,
            "distance_to_structure_m": 0.0,
            "blast_type": "controlled",
        })
        assert validate_raw_inputs(boundary_ok)["valid"] is True

        # Negative values rejected for every numeric field
        for field in [
            "burden_m", "spacing_m", "hole_depth_m", "hole_diameter_mm",
            "max_charge_per_delay_kg", "total_charge_kg", "specific_charge_kg_m3",
            "slope_angle_deg", "rock_ucs_mpa", "rock_rqd_percent", "distance_to_structure_m",
        ]:
            bad = _valid_sample()
            bad[field] = -0.1 if field != "hole_diameter_mm" else -1
            assert validate_raw_inputs(bad)["valid"] is False, f"Expected negative {field} to fail"

        # Upper-bounded fields & num_holes=0
        for field, bad_val in [("num_holes", 0), ("slope_angle_deg", 90.1), ("rock_rqd_percent", 100.1)]:
            bad = _valid_sample()
            bad[field] = bad_val
            assert validate_raw_inputs(bad)["valid"] is False

    def test_prototype_derived_indicators_naming_units_and_ratio_consistency(self):
        sample = _valid_sample()
        sample["burden_m"] = 0.9
        sample["spacing_m"] = 1.5  # ratio = 0.6 < 0.8
        res = RuleEngine().evaluate(sample, 0.40, 0.16, 1)

        inds = res["prototype_derived_indicators"]
        assert "prototype_charge_per_drilling_length_kg_m" in inds
        assert "prototype_rqd_slope_ratio_pct_per_deg" in inds
        for name, entry in inds.items():
            assert entry["status"] == "PROTOTYPE_DERIVED"
            assert "unit" in entry and "formula" in entry and "note" in entry

        assert "NOT a conventional volumetric powder factor" in inds["prototype_charge_per_drilling_length_kg_m"]["note"]
        assert "NOT a geomechanical factor of safety" in inds["prototype_rqd_slope_ratio_pct_per_deg"]["note"]

        ratio_rule = next(r for r in res["triggered_rules"] if r["rule_id"] == "PROTO_BURDEN_SPACING_RATIO_OUTSIDE_TYPICAL")
        assert "[0.8, 1.2]" in ratio_rule["condition"]
        assert "[0.8, 1.2]" in ratio_rule["reason"]

    def test_risk_category_clarification(self):
        res = RuleEngine().evaluate(_valid_sample(), 0.25, 0.16, 1)
        assert res["predicted_label"] == "FAILURE"
        assert res["predicted_risk_category"] == "ELEVATED_RISK"
        assert "illustrative presentation groupings only" in res["risk_category_note"]
        assert "NOT validated geotechnical thresholds" in res["risk_category_note"]
