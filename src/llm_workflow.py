"""
LLM-Assisted Workflow (Local / No API Key)

Simulates an LLM-driven pipeline using domain-knowledge templates,
decision-tree rule extraction, and structured explanation generation.
This mirrors what a real LLM would produce when prompted with
blast-engineering context — but runs entirely offline.
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from typing import List, Dict
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config.config import *


# ── 1. LLM-Inspired Feature Suggestions ───────────────────────────────────
# These are the features an LLM (GPT-4) suggests when prompted with:
#   "Given a blast dataset with columns [...], suggest engineered features
#    based on mining engineering and rock mechanics principles."

FEATURE_SUGGESTIONS = [
    {
        "name": "powder_factor",
        "formula": "total_charge_kg / (hole_depth_m * num_holes)",
        "rationale": "Charge per unit drilling length — primary energy indicator. "
                     "Higher powder factor increases fragmentation but also vibration risk.",
        "source": "Jimeno et al., Drilling and Blasting of Rocks"
    },
    {
        "name": "burden_spacing_ratio",
        "formula": "burden_m / spacing_m",
        "rationale": "Geometric efficiency of the blast pattern. Optimal ratio ~0.8–1.2. "
                     "Deviation causes uneven energy distribution and flyrock risk.",
        "source": "IS 4081 — Indian Standard for blast design"
    },
    {
        "name": "charge_concentration",
        "formula": "max_charge_per_delay_kg / hole_depth_m",
        "rationale": "Linear charge density (kg/m). Controls near-field vibration intensity. "
                     "DGMS limits are based on this parameter.",
        "source": "DGMS Technical Circular 7/1997"
    },
    {
        "name": "rock_quality_index",
        "formula": "rock_ucs_mpa * rock_rqd_percent / 100",
        "rationale": "Combined rock mass strength. Low UCS with low RQD indicates highly "
                     "fractured weak rock — most susceptible to blast-induced failure.",
        "source": "Bieniawski RMR classification system"
    },
    {
        "name": "slope_stability_factor",
        "formula": "rock_rqd_percent / slope_angle_deg",
        "rationale": "Ratio of rock competence to slope steepness. Values < 1.0 indicate "
                     "the slope angle exceeds what the rock quality can safely support.",
        "source": "Hoek-Brown slope stability criteria"
    },
    {
        "name": "blast_intensity",
        "formula": "max_charge_per_delay_kg * num_holes",
        "rationale": "Total energy released per round. High blast intensity in weak rock "
                     "or near structures increases failure and vibration risk.",
        "source": "Siskind et al., USBM RI 8507"
    },
]


def get_feature_suggestions() -> List[Dict]:
    """Return LLM-style feature engineering suggestions."""
    return FEATURE_SUGGESTIONS


def format_feature_prompt() -> str:
    """Return the prompt that would be sent to an LLM for feature engineering."""
    return (
        "You are an expert in mining engineering and rock mechanics.\n"
        "Given a blast dataset for railway slope excavation with columns:\n"
        f"  {', '.join(FEATURE_COLUMNS)}\n\n"
        "Suggest 5-6 engineered features based on domain knowledge that would\n"
        "improve prediction of blast-induced slope failure. For each feature,\n"
        "provide: name, formula, engineering rationale, and literature source."
    )


# ── 2. Decision-Tree Rule Extraction ──────────────────────────────────────

def extract_rules_from_tree(X_train, y_train, feature_names,
                            max_depth=4, min_samples_leaf=30) -> Dict:
    """
    Train a shallow interpretable CART tree and extract human-readable rules.
    This mirrors what an LLM does when asked to "extract decision rules"
    from data — but uses actual data-driven splits.
    """
    tree = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight='balanced',
        random_state=RANDOM_STATE
    )
    tree.fit(X_train, y_train)

    # Sklearn text export
    tree_text = export_text(tree, feature_names=list(feature_names), decimals=3)

    # Convert to IF-THEN rules
    rules = _tree_to_rules(tree, feature_names)

    # Feature importance from the rule tree
    imp = tree.feature_importances_
    top_features = sorted(
        zip(feature_names, imp), key=lambda x: -x[1]
    )[:6]

    return {
        "tree_text": tree_text,
        "rules": rules,
        "top_features": top_features,
        "tree_accuracy": float(tree.score(X_train, y_train)),
    }


def _tree_to_rules(tree, feature_names, max_rules=8) -> List[Dict]:
    """Walk the tree and extract leaf-path rules as IF-THEN statements."""
    tree_ = tree.tree_
    names = list(feature_names)
    rules = []

    def recurse(node, conditions):
        if tree_.feature[node] == -2:  # leaf
            counts = tree_.value[node][0]
            total = counts.sum()
            pred = int(np.argmax(counts))
            conf = counts[pred] / total
            if conf > 0.55 and total >= 10:
                label = "FAILURE" if pred == 1 else "SAFE"
                rules.append({
                    "conditions": list(conditions),
                    "prediction": label,
                    "confidence": round(float(conf), 3),
                    "samples": int(total),
                })
            return

        feat = names[tree_.feature[node]]
        thresh = round(float(tree_.threshold[node]), 3)

        recurse(tree_.children_left[node],
                conditions + [f"{feat} ≤ {thresh}"])
        recurse(tree_.children_right[node],
                conditions + [f"{feat} > {thresh}"])

    recurse(0, [])
    rules.sort(key=lambda r: -r["confidence"])
    return rules[:max_rules]


# ── 3. Prediction Explanation Generator ───────────────────────────────────

# Domain knowledge templates — what an LLM would say for each risk factor
_EXPLANATIONS = {
    "specific_charge_kg_m3": (
        "Specific charge of {val:.2f} kg/m³ is {level}. "
        "Values above 1.0 kg/m³ indicate aggressive blasting that increases "
        "ground vibration and slope destabilisation risk."
    ),
    "slope_angle_deg": (
        "Slope angle of {val:.1f}° is {level}. "
        "Steeper slopes (>60°) have reduced factor of safety and are more "
        "susceptible to blast-induced wedge or planar failures."
    ),
    "rock_rqd_percent": (
        "Rock RQD of {val:.1f}% indicates {level} rock mass quality. "
        "Low RQD (<50%) means highly fractured rock with pre-existing "
        "discontinuities that propagate under blast loading."
    ),
    "rock_ucs_mpa": (
        "Rock UCS of {val:.1f} MPa indicates {level} intact strength. "
        "Weak rock (UCS < 60 MPa) requires reduced charge to prevent "
        "excessive damage beyond the designed excavation line."
    ),
    "burden_m": (
        "Burden of {val:.2f} m is {level}. "
        "Tight burden (<1.2 m) causes excessive confinement and higher "
        "ground vibration; wide burden (>2.0 m) causes poor fragmentation."
    ),
    "max_charge_per_delay_kg": (
        "Maximum charge per delay of {val:.3f} kg is {level}. "
        "This is the primary parameter controlling PPV per DGMS norms. "
        "Reducing charge per delay is the most effective vibration control measure."
    ),
}

_THRESHOLDS = {
    "specific_charge_kg_m3": [(0.6, "low"), (1.0, "moderate"), (999, "high")],
    "slope_angle_deg": [(45, "gentle"), (60, "moderate"), (999, "steep")],
    "rock_rqd_percent": [(40, "poor"), (65, "fair"), (999, "good")],
    "rock_ucs_mpa": [(60, "weak"), (120, "moderate"), (999, "strong")],
    "burden_m": [(1.2, "tight"), (1.8, "optimal"), (999, "wide")],
    "max_charge_per_delay_kg": [(0.3, "low"), (0.7, "moderate"), (999, "high")],
}


def explain_prediction(row: dict, prediction: str, confidence: float) -> Dict:
    """
    Generate a structured, LLM-style explanation for a single prediction.
    Returns risk factors, explanation text, and recommendations.
    """
    factors = []
    recommendations = []

    for feat, template in _EXPLANATIONS.items():
        if feat not in row:
            continue
        val = float(row[feat])
        level = "unknown"
        for thresh, lbl in _THRESHOLDS.get(feat, []):
            if val <= thresh:
                level = lbl
                break
        factors.append({
            "feature": feat,
            "value": round(val, 3),
            "level": level,
            "explanation": template.format(val=val, level=level),
        })

    # Generate recommendations for failure predictions
    if prediction == "FAILURE":
        if row.get("max_charge_per_delay_kg", 0) > 0.5:
            recommendations.append(
                "Reduce maximum charge per delay — most effective PPV control measure."
            )
        if row.get("slope_angle_deg", 0) > 60:
            recommendations.append(
                "Consider slope angle reduction or install rock bolts for reinforcement."
            )
        if row.get("rock_rqd_percent", 100) < 50:
            recommendations.append(
                "Use controlled blasting (pre-splitting / trim blasting) in weak rock zones."
            )
        if row.get("burden_m", 2) < 1.2:
            recommendations.append(
                "Increase burden to reduce confinement and ground vibration."
            )
        if not recommendations:
            recommendations.append(
                "Review overall blast design — multiple marginal risk factors combine to elevate failure probability."
            )

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "risk_factors": factors,
        "recommendations": recommendations,
        "summary": (
            f"Prediction: {prediction} (confidence {confidence:.1%}). "
            f"Identified {len(factors)} risk factors and {len(recommendations)} recommendations."
        ),
    }


# ── 4. Full LLM Workflow Summary ──────────────────────────────────────────

def get_workflow_summary() -> Dict:
    """Return a description of the LLM-assisted workflow for documentation."""
    return {
        "title": "LLM-Assisted BISF Prediction Workflow",
        "steps": [
            {
                "step": 1,
                "name": "LLM-Driven Feature Engineering",
                "description": (
                    "Domain-knowledge prompts are used to generate engineered features. "
                    "An LLM (or its offline equivalent) is queried with dataset schema and "
                    "mining engineering context to suggest features like powder_factor, "
                    "burden_spacing_ratio, charge_concentration, rock_quality_index, "
                    "slope_stability_factor, and blast_intensity."
                ),
                "prompt": format_feature_prompt(),
                "output": f"{len(FEATURE_SUGGESTIONS)} engineered features",
            },
            {
                "step": 2,
                "name": "Rule Extraction via Interpretable Trees",
                "description": (
                    "A shallow decision tree (max_depth=4) is trained to extract "
                    "human-readable IF-THEN rules. This mirrors LLM-based rule extraction "
                    "but is grounded in actual data splits."
                ),
                "output": "Up to 8 interpretable decision rules",
            },
            {
                "step": 3,
                "name": "Prediction Explanation Generation",
                "description": (
                    "For each prediction, domain-knowledge templates generate structured "
                    "explanations covering risk factors, severity levels, and actionable "
                    "recommendations — similar to LLM chain-of-thought reasoning."
                ),
                "output": "Per-prediction risk analysis with recommendations",
            },
        ],
    }
