#!/usr/bin/env python3
"""
BISF Prediction System — Web Server
Serves static SPA frontend + JSON API endpoints.
Run:  python3 app.py
"""

import http.server
import json
import sys
import webbrowser
import urllib.parse
import warnings
from email.parser import BytesParser
from email.policy import default
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings('ignore')

sys.path.append(str(Path(__file__).parent / "src"))
sys.path.append(str(Path(__file__).parent))

from config.config import *
from src.utils import create_sample_dataset, calculate_ppv
from src.data.loader import DataLoader
from src.data.preprocessing import PreprocessingPipeline
from src.ml_engine import MLEngine, _compute_single_tree_path_contributions
from src.explanation.rule_engine import (
    RuleEngine,
    REQUIRED_RAW_INPUT_FIELDS,
    validate_raw_inputs,
)
from src.llm import ContextBuilder, LLMService
from src.llm_workflow import (
    get_feature_suggestions, extract_rules_from_tree,
    explain_prediction, get_workflow_summary, format_feature_prompt
)

import io
import base64
import os
import threading
import time
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

STATIC_DIR = Path(__file__).parent / "static"
MODELS_DIR = Path(__file__).parent / "models"
RESULTS_DIR = Path(__file__).parent / "results"
HOST = os.environ.get("APP_HOST", "127.0.0.1").strip() or "127.0.0.1"
PORT = int(os.environ.get("APP_PORT", "8080"))
MAX_JSON_BODY_BYTES = int(os.environ.get("MAX_REQUEST_BODY_BYTES", "65536"))
MAX_UPLOAD_BODY_BYTES = int(os.environ.get("MAX_UPLOAD_BODY_BYTES", str(10 * 1024 * 1024)))
RISK_RATE_LIMIT_MAX = int(os.environ.get("RISK_RATE_LIMIT_MAX", "30"))
RISK_RATE_LIMIT_WINDOW_SEC = float(os.environ.get("RISK_RATE_LIMIT_WINDOW_SEC", "60"))
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 30, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict = {}
        self._lock = threading.Lock()

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits.setdefault(client_key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True


RISK_RATE_LIMITER = SlidingWindowRateLimiter(
    max_requests=RISK_RATE_LIMIT_MAX,
    window_seconds=RISK_RATE_LIMIT_WINDOW_SEC,
)


def is_authorized_for_risk_assessment(headers) -> bool:
    """
    Require an API token when bound publicly (non-loopback) or when APP_API_TOKEN is set.
    Localhost development without APP_API_TOKEN remains accessible locally.
    """
    configured_token = os.environ.get("APP_API_TOKEN", "").strip()
    is_public_bind = HOST not in LOOPBACK_HOSTS

    if not configured_token:
        return not is_public_bind

    provided = ""
    if headers:
        provided = headers.get("X-API-Key", "").strip()
        if not provided:
            auth_hdr = headers.get("Authorization", "").strip()
            if auth_hdr.lower().startswith("bearer "):
                provided = auth_hdr[7:].strip()

    return bool(provided) and provided == configured_token

# ── Global state ───────────────────────────────────────────────────────────
STATE = {
    "models": {},
    "results": {},
    "val_results": {},
    "optimal_thresholds": {},
    "best_model_name": None,
    "feature_names": [],
    "X_train": None,
    "X_val": None,
    "X_test": None,
    "y_train": None,
    "y_val": None,
    "y_test": None,
    "raw_train_df": None,
    "raw_val_df": None,
    "partition_metadata": None,
    "pipeline": None,
    "preprocessor": None,
    "data_path": None,
    "trained": False,
    "llm_rules": None,
    "stage2_bundle": None,
    "stage2_active": False,
}

# ── Safe Stage 2 Bundle Loader ─────────────────────────────────────────────
def load_stage2_bundle_into_state(bundle_path: Path = None) -> bool:
    """
    Safely load a Stage 2 MLEngine bundle into STATE without refitting preprocessing.
    Reconstructs train/validation partitions using saved partition_metadata and
    transforms them using the already-fitted pipeline.transform().
    Returns True if successfully loaded, False otherwise.
    Never crashes or silently refits if bundle/metadata is missing or incompatible.
    """
    if bundle_path is None:
        bundle_path = MODELS_DIR / "best_model_bundle.pkl"

    if not bundle_path.exists():
        return False

    try:
        bundle = MLEngine.load_bundle(bundle_path)
        best_name = bundle["best_model_name"]
        pipeline = bundle["pipeline"]
        calibrated_models = bundle["calibrated_models"]
        optimal_thresholds = bundle["optimal_thresholds"]
        val_metrics = bundle.get("validation_metrics", {})
        test_metrics = bundle.get("test_metrics", {})
        feature_names = list(bundle["feature_names"])
        meta = bundle["partition_metadata"]

        if not getattr(pipeline, "is_fitted_", False):
            raise ValueError("Saved preprocessing pipeline is not fitted; refusing to refit on startup.")

        raw_csv = RAW_DATA_DIR / "blast_data.csv"
        if not raw_csv.exists():
            raise FileNotFoundError(f"Dataset not found for partition reconstruction: {raw_csv}")

        loader = DataLoader()
        raw_df = loader.load(raw_csv)

        target_col = meta["target_column"]
        if target_col not in raw_df.columns:
            raise ValueError(f"Target column '{target_col}' missing from dataset.")

        train_idx = meta["train_indices"]
        val_idx = meta["val_indices"]
        if not set(train_idx).issubset(raw_df.index) or not set(val_idx).issubset(raw_df.index):
            raise ValueError("Saved partition indices are incompatible with current dataset.")

        raw_train_df = raw_df.loc[train_idx].copy()
        raw_val_df = raw_df.loc[val_idx].copy()

        # Transform using the already-fitted pipeline ONLY (never refit)
        X_tr = pipeline.transform(raw_train_df)
        X_val = pipeline.transform(raw_val_df)

        if list(X_val.columns) != feature_names:
            raise ValueError("Transformed feature names/order do not match saved bundle feature_names.")

        y_tr = raw_train_df[target_col].astype(int)
        y_val = raw_val_df[target_col].astype(int)

        STATE["models"] = calibrated_models
        STATE["results"] = test_metrics
        STATE["val_results"] = val_metrics
        STATE["optimal_thresholds"] = optimal_thresholds
        STATE["best_model_name"] = best_name
        STATE["feature_names"] = feature_names
        STATE["pipeline"] = pipeline
        STATE["preprocessor"] = pipeline
        STATE["partition_metadata"] = meta
        STATE["raw_train_df"] = raw_train_df
        STATE["raw_val_df"] = raw_val_df
        STATE["X_train"] = X_tr
        STATE["X_val"] = X_val
        STATE["y_train"] = y_tr
        STATE["y_val"] = y_val
        # Protect test holdout from interactive dashboard endpoints
        STATE["X_test"] = None
        STATE["y_test"] = None
        STATE["data_path"] = raw_csv
        STATE["trained"] = True
        STATE["stage2_bundle"] = bundle
        STATE["stage2_active"] = True

        print(f"✓ Loaded Stage 2 Model Bundle successfully: Best={best_name} (Thresh={optimal_thresholds.get(best_name, 0.5)})")
        return True
    except Exception as exc:
        print(f"Warning: Failed to load Stage 2 bundle ({exc}). Operating without Stage 2 bundle.")
        STATE["stage2_active"] = False
        return False

# Attempt automatic load on server startup
load_stage2_bundle_into_state()

MIME_TYPES = {
    ".html": "text/html",
    ".css": "text/css",
    ".js": "application/javascript",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".json": "application/json",
}


# ── Confusion matrix chart (matplotlib heatmap) ───────────────────────────
def make_cm_chart():
    if not STATE["results"]:
        return ""
    n = len(STATE["results"])
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4))
    if n == 1:
        axes = [axes]
    for i, (name, r) in enumerate(STATE["results"].items()):
        cm = np.array([[r['tn'], r['fp']], [r['fn'], r['tp']]])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                    xticklabels=['No Fail', 'Fail'], yticklabels=['No Fail', 'Fail'])
        axes[i].set_title(name, fontsize=10)
        axes[i].set_ylabel('Actual')
        axes[i].set_xlabel('Predicted')
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


# ── Chart data helpers ─────────────────────────────────────────────────────
def get_validation_selected_model():
    """
    Retrieve the model selected strictly via validation F-beta score.
    Raises ValueError if missing, invalid, or not in the trained registry.
    Never falls back to test-set metrics.
    """
    best_name = STATE.get("best_model_name")
    if not best_name:
        raise ValueError("No validation-selected model found in state. Train models first.")
    models_registry = STATE.get("models", {})
    if best_name not in models_registry:
        raise ValueError(
            f"Validation-selected model '{best_name}' does not exist in the trained model registry. "
            f"Available models: {list(models_registry.keys())}"
        )
    return best_name, models_registry[best_name]


def get_roc_data():
    """
    Compute candidate-model ROC curve points strictly on the VALIDATION partition.
    Never accesses test holdout observations or labels.
    """
    from sklearn.metrics import roc_curve, roc_auc_score
    from sklearn.calibration import CalibratedClassifierCV

    if STATE.get("X_val") is None or STATE.get("y_val") is None:
        return {}

    roc = {}
    raw_val_df = STATE.get("raw_val_df")
    raw_input_cols = None
    if raw_val_df is not None:
        raw_input_cols = [
            c for c in raw_val_df.columns
            if c not in {"slope_failure", "vibration_risk", "ppv_mm_s"}
        ]

    for name, model in STATE["models"].items():
        if hasattr(model, 'predict_proba'):
            if isinstance(model, CalibratedClassifierCV) and raw_val_df is not None:
                yp = model.predict_proba(raw_val_df[raw_input_cols])[:, 1]
            else:
                yp = model.predict_proba(STATE["X_val"])[:, 1]
            fpr, tpr, _ = roc_curve(STATE["y_val"], yp)
            auc = roc_auc_score(STATE["y_val"], yp)
            # Downsample to ~100 points for JSON size
            step = max(1, len(fpr) // 100)
            roc[name] = {
                "fpr": [round(float(v), 4) for v in fpr[::step]],
                "tpr": [round(float(v), 4) for v in tpr[::step]],
                "auc": round(float(auc), 4),
            }
    return roc


def get_feature_data():
    """Get top-10 feature importances for the validation-selected best model."""
    try:
        best, model = get_validation_selected_model()
    except ValueError as exc:
        return {"model": None, "names": [], "values": [], "error": str(exc)}

    # Prefer uncalibrated trained_model from Stage 2 bundle if available
    bundle = STATE.get("stage2_bundle")
    if STATE.get("stage2_active") and bundle and best in bundle.get("trained_models", {}):
        base = bundle["trained_models"][best]
    else:
        # Unpack base estimator if wrapped in CalibratedClassifierCV / Pipeline
        base = getattr(model, "estimator", model)
        if hasattr(model, 'calibrated_classifiers_') and len(model.calibrated_classifiers_) > 0:
            base = getattr(model.calibrated_classifiers_[0], "estimator", base)
        if hasattr(base, "named_steps") and "clf" in base.named_steps:
            base = base.named_steps["clf"]

    if hasattr(base, 'feature_importances_'):
        imp = base.feature_importances_
    elif hasattr(base, 'coef_'):
        imp = np.abs(base.coef_[0])
    elif hasattr(model, 'feature_importances_'):
        imp = model.feature_importances_
    elif hasattr(model, 'coef_'):
        imp = np.abs(model.coef_[0])
    else:
        return {"model": best, "names": [], "values": []}
    idx = np.argsort(imp)[-10:]
    return {
        "model": best,
        "names": [STATE["feature_names"][i] for i in idx],
        "values": [round(float(imp[i]), 5) for i in idx],
    }


# ── API handlers ───────────────────────────────────────────────────────────
def _parse_multipart_csvfile(content_type: str, raw_body: bytes):
    """Parse 'csvfile' from multipart/form-data without the deprecated cgi module (Python 3.10-3.13+)."""
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = BytesParser(policy=default).parsebytes(header_bytes + raw_body)
    if not msg.is_multipart():
        return None
    for part in msg.iter_parts():
        if part.get_param("name", header="content-disposition") == "csvfile":
            payload = part.get_payload(decode=True)
            if payload is not None:
                return payload
    return None


def api_upload_data(handler):
    content_type = handler.headers.get('Content-Type', '')
    if 'multipart/form-data' not in content_type:
        return {"ok": False, "message": "Invalid upload"}

    try:
        length = int(handler.headers.get('Content-Length', 0))
    except (TypeError, ValueError):
        return {"ok": False, "message": "Invalid Content-Length"}
    if length <= 0 or length > MAX_UPLOAD_BODY_BYTES:
        return {"ok": False, "message": "Invalid or oversized upload"}

    raw_body = handler.rfile.read(length)
    csv_bytes = _parse_multipart_csvfile(content_type, raw_body)
    if not csv_bytes:
        return {"ok": False, "message": "No file received"}

    path = RAW_DATA_DIR / "blast_data.csv"
    path.write_bytes(csv_bytes)
    STATE["data_path"] = path
    print(f"✓ Uploaded dataset → {path}")
    return {"ok": True, "message": f"Dataset uploaded ({path.name})"}


def api_train(body):
    if not STATE["data_path"]:
        return {"ok": False, "message": "Upload a dataset first"}

    data = json.loads(body)
    selected = data.get("models", [])
    if not selected:
        return {"ok": False, "message": "Select at least one model"}

    # Load dataset using structural loader
    loader = DataLoader()
    raw_df = loader.load(STATE["data_path"])

    # Unified Stage 2 MLEngine workflow:
    # 1. Stratified train/val/test split + train-only preprocessing
    # 2. Stratified 5-fold CV on train partition with fold-specific preprocessing
    # 3. Training-only fold-specific probability calibration
    # 4. Validation-only threshold tuning & model selection (by F-beta)
    # 5. Single holdout evaluation strictly on the selected winner + Dummy baseline
    # 6. Persist model bundle and evaluation summary
    engine = MLEngine(
        task="slope_failure",
        random_state=RANDOM_STATE,
        models_dir=MODELS_DIR,
        results_dir=RESULTS_DIR,
    )
    engine.prepare_data(raw_df)
    engine.initialize_candidate_models()

    valid_selected = [m for m in selected if m in engine.candidate_configs]
    if not valid_selected:
        return {"ok": False, "message": f"No valid models in selection: {selected}"}

    engine.cross_validate_and_tune(model_names=valid_selected)
    engine.calibrate_and_tune_thresholds(model_names=valid_selected)
    best_model, _, _ = engine.select_best_model()
    engine.evaluate_on_test_holdout()
    saved = engine.save_artifacts()
    bundle = MLEngine.load_bundle(saved["bundle_path"])

    STATE["models"] = engine.calibrated_models
    STATE["results"] = engine.test_metrics
    STATE["val_results"] = engine.validation_metrics
    STATE["optimal_thresholds"] = engine.optimal_thresholds
    STATE["best_model_name"] = best_model
    STATE["feature_names"] = list(engine.feature_names)
    STATE["pipeline"] = engine.pipeline
    STATE["preprocessor"] = engine.pipeline
    STATE["partition_metadata"] = bundle["partition_metadata"]
    STATE["raw_train_df"] = engine.raw_train_df
    STATE["raw_val_df"] = engine.raw_val_df
    STATE["X_train"] = engine.X_train
    STATE["X_val"] = engine.X_val
    STATE["y_train"] = engine.y_train
    STATE["y_val"] = engine.y_val
    # Protect test holdout from interactive dashboard/explanation endpoints
    STATE["X_test"] = None
    STATE["y_test"] = None
    STATE["llm_rules"] = None
    STATE["stage2_bundle"] = bundle
    STATE["stage2_active"] = True
    STATE["trained"] = True

    print(f"✓ Trained {len(valid_selected)} models via Stage 2 MLEngine; selected={best_model}")

    # Serialize final holdout results (only Dummy Baseline and validation-selected winner)
    results_json = {}
    for name, r in STATE["results"].items():
        results_json[name] = {k: v for k, v in r.items() if isinstance(v, (int, float))}

    val_results_json = {}
    for name, r in STATE["val_results"].items():
        val_results_json[name] = {k: v for k, v in r.items() if isinstance(v, (int, float))}

    return {
        "ok": True,
        "message": f"Trained {len(valid_selected)} models via Stage 2 MLEngine (selected: {best_model})",
        "results": results_json,
        "val_results": val_results_json,
        "best_model": best_model,
        "optimal_threshold": engine.optimal_thresholds.get(best_model, 0.5),
    }


def api_dashboard():
    if not STATE["trained"]:
        return {"ok": False, "message": "Train models first"}

    try:
        best_name, _ = get_validation_selected_model()
    except ValueError as exc:
        return {"ok": False, "message": str(exc)}

    if best_name not in STATE.get("results", {}):
        return {"ok": False, "message": f"Results for validation-selected model '{best_name}' not found."}

    best = STATE["results"][best_name]

    # Metrics bar chart data
    metric_keys = ['accuracy', 'precision', 'recall', 'specificity', 'f1_score', 'fbeta_score']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'Specificity', 'F1', 'F-beta']
    chart_data = {}
    for name, r in STATE["results"].items():
        chart_data[name] = [round(r[m], 4) for m in metric_keys]

    return {
        "ok": True,
        "metrics": [
            {"label": f"Accuracy ({best_name})", "value": f"{best['accuracy']:.3f}"},
            {"label": f"Recall ({best_name})", "value": f"{best['recall']:.3f}"},
            {"label": f"Specificity ({best_name})", "value": f"{best['specificity']:.3f}"},
            {"label": f"F-beta ({best_name})", "value": f"{best['fbeta_score']:.3f}"},
        ],
        "chart_labels": metric_labels,
        "chart_data": chart_data,
        "cm_chart": make_cm_chart(),
    }


def api_comparison():
    if not STATE["trained"]:
        return {"ok": False, "message": "Train models first"}
    feat_data = get_feature_data()
    if feat_data.get("error"):
        return {"ok": False, "message": feat_data["error"]}

    # Serve stored final holdout ROC info (if available) without recalculating on X_test
    best_name = STATE.get("best_model_name")
    final_test_roc = None
    if best_name and best_name in STATE.get("results", {}):
        final_test_roc = STATE["results"][best_name].get("roc_curve")

    return {
        "ok": True,
        "roc_data": get_roc_data(),
        "final_test_roc": final_test_roc,
        "feat_data": feat_data,
    }


def api_llm_insights():
    if not STATE["trained"]:
        return {"ok": False, "message": "Train models first"}

    try:
        best_name, best_model = get_validation_selected_model()
    except ValueError as exc:
        return {"ok": False, "message": str(exc)}

    # 1. Feature suggestions
    suggestions = get_feature_suggestions()

    # 2. Rule extraction
    if STATE["llm_rules"] is None:
        STATE["llm_rules"] = extract_rules_from_tree(
            STATE["X_train"], STATE["y_train"], STATE["feature_names"]
        )

    # 3. Sample explanation (strictly from VALIDATION partition, never X_test)
    if STATE.get("X_val") is None or len(STATE["X_val"]) == 0:
        return {"ok": False, "message": "Validation partition not available for sample explanation."}

    from sklearn.calibration import CalibratedClassifierCV

    sample = STATE["X_val"].iloc[0]
    if isinstance(best_model, CalibratedClassifierCV) and STATE.get("raw_val_df") is not None:
        raw_val_df = STATE["raw_val_df"]
        raw_input_cols = [
            c for c in raw_val_df.columns
            if c not in {"slope_failure", "vibration_risk", "ppv_mm_s"}
        ]
        proba = best_model.predict_proba(raw_val_df.iloc[[0]][raw_input_cols])[0]
    else:
        sample_df = sample.to_frame().T
        proba = best_model.predict_proba(sample_df)[0]

    thresh = STATE.get("optimal_thresholds", {}).get(best_name, 0.5)
    p_fail = float(proba[1])
    pred = 1 if p_fail >= thresh else 0
    conf = p_fail if pred == 1 else (1.0 - p_fail)
    row_dict = dict(zip(STATE["feature_names"], sample.values))
    explanation = explain_prediction(
        row_dict, "FAILURE" if pred == 1 else "SAFE", conf
    )

    # 4. Workflow summary
    workflow = get_workflow_summary()

    return {
        "ok": True,
        "suggestions": suggestions,
        "rules": STATE["llm_rules"]["rules"],
        "tree_text": STATE["llm_rules"]["tree_text"],
        "tree_accuracy": STATE["llm_rules"]["tree_accuracy"],
        "top_features": STATE["llm_rules"]["top_features"],
        "explanation": explanation,
        "workflow": workflow,
        "prompt": format_feature_prompt(),
    }


def _explain_transformed_row(best_name, best_model, transformed_df, proba, thresh):
    """Generate model-specific local explanation for a transformed 1-row DataFrame."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    bundle = STATE.get("stage2_bundle")
    if STATE.get("stage2_active") and bundle and best_name in bundle.get("trained_models", {}):
        raw_model = bundle["trained_models"][best_name]
    else:
        raw_model = getattr(best_model, "estimator", best_model)
        if hasattr(best_model, "calibrated_classifiers_") and len(best_model.calibrated_classifiers_) > 0:
            raw_model = getattr(best_model.calibrated_classifiers_[0], "estimator", raw_model)
        if hasattr(raw_model, "named_steps") and "clf" in raw_model.named_steps:
            raw_model = raw_model.named_steps["clf"]

    feature_names = list(transformed_df.columns)
    row = transformed_df.iloc[0]
    pred = 1 if proba >= thresh else 0

    out = {
        "model_name": best_name,
        "partition": "fresh_input",
        "predicted_class": pred,
        "predicted_label": "FAILURE" if pred == 1 else "SAFE",
        "failure_probability": round(float(proba), 4),
        "calibrated_probability": round(float(proba), 4),
        "decision_threshold": round(float(thresh), 4),
        "disclaimer": (
            "Feature contributions represent the mathematical impact of inputs on the "
            "base model decision function and do not constitute physical causal proof."
        ),
    }

    if hasattr(raw_model, "coef_"):
        weights = raw_model.coef_[0]
        intercept = float(raw_model.intercept_[0]) if hasattr(raw_model, "intercept_") else 0.0
        contribs = weights * row.values
        base_log_odds = float(intercept + np.sum(contribs))
        base_prob = float(1.0 / (1.0 + np.exp(-np.clip(base_log_odds, -500, 500))))
        items = []
        for feat, val, w, c in zip(feature_names, row.values, weights, contribs):
            items.append({
                "feature": feat,
                "value": round(float(val), 4),
                "coefficient": round(float(w), 4),
                "model_contribution": round(float(c), 4),
                "contribution_unit": "base_model_log_odds",
                "direction": "INCREASES_LOG_ODDS" if c > 0 else "DECREASES_LOG_ODDS",
            })
        out["explanation_method"] = "linear_log_odds_contributions"
        out["intercept"] = round(intercept, 4)
        out["base_model_log_odds"] = round(base_log_odds, 4)
        out["base_model_probability"] = round(base_prob, 4)
        out["top_model_contributions"] = sorted(items, key=lambda x: abs(x["model_contribution"]), reverse=True)[:5]
    elif isinstance(raw_model, DecisionTreeClassifier):
        base_val, contribs = _compute_single_tree_path_contributions(raw_model, row.values)
        items = [
            {
                "feature": feat,
                "value": round(float(val), 4),
                "model_contribution": round(float(c), 4),
                "contribution_unit": "tree_path_probability_delta",
                "direction": "INCREASES_FAILURE_RISK" if c > 0 else "DECREASES_FAILURE_RISK",
            }
            for feat, val, c in zip(feature_names, row.values, contribs)
        ]
        out["explanation_method"] = "exact_tree_path_saabas"
        out["base_value"] = round(float(base_val), 4)
        out["base_model_probability"] = round(float(base_val + np.sum(contribs)), 4)
        out["top_model_contributions"] = sorted(items, key=lambda x: abs(x["model_contribution"]), reverse=True)[:5]
    elif isinstance(raw_model, RandomForestClassifier):
        base_vals = []
        all_contribs = np.zeros(len(feature_names), dtype=float)
        for est in raw_model.estimators_:
            b_val, c_arr = _compute_single_tree_path_contributions(est, row.values)
            base_vals.append(b_val)
            all_contribs += c_arr
        n_trees = max(1, len(raw_model.estimators_))
        mean_base = float(np.mean(base_vals))
        mean_contribs = all_contribs / n_trees
        items = [
            {
                "feature": feat,
                "value": round(float(val), 4),
                "model_contribution": round(float(c), 4),
                "contribution_unit": "forest_path_probability_delta",
                "direction": "INCREASES_FAILURE_RISK" if c > 0 else "DECREASES_FAILURE_RISK",
            }
            for feat, val, c in zip(feature_names, row.values, mean_contribs)
        ]
        out["explanation_method"] = "exact_tree_path_saabas"
        out["base_value"] = round(mean_base, 4)
        out["base_model_probability"] = round(float(mean_base + np.sum(mean_contribs)), 4)
        out["top_model_contributions"] = sorted(items, key=lambda x: abs(x["model_contribution"]), reverse=True)[:5]
    elif hasattr(raw_model, "feature_importances_"):
        out["explanation_method"] = "global_feature_importance_fallback"
        out["top_model_contributions"] = []
        out["global_feature_importance"] = [
            {"feature": f, "global_importance": round(float(imp), 5)}
            for f, imp in sorted(zip(feature_names, raw_model.feature_importances_), key=lambda x: x[1], reverse=True)[:5]
        ]
    else:
        out["explanation_method"] = "unavailable"
        out["top_model_contributions"] = []

    return out


def api_risk_assessment(body: str, llm_service: LLMService = None):
    """
    Stage 3 Unified Risk Assessment Endpoint:
    User Input -> Preprocessing -> ML Prediction -> Model Explanation ->
    Rule Engine -> Context Builder -> LLM Service -> Final Risk Explanation.
    """
    if not STATE.get("trained") or STATE.get("pipeline") is None:
        return {"ok": False, "message": "No trained model or preprocessing pipeline available. Train or load Stage 2 bundle first."}

    try:
        best_name, best_model = get_validation_selected_model()
    except ValueError as exc:
        return {"ok": False, "message": str(exc)}

    try:
        payload = json.loads(body) if isinstance(body, str) else body
    except (json.JSONDecodeError, TypeError):
        return {"ok": False, "message": "Invalid JSON request body."}

    if not isinstance(payload, dict):
        return {"ok": False, "message": "Request body must be a JSON object."}

    raw_input = payload.get("inputs", payload)
    if not isinstance(raw_input, dict):
        return {"ok": False, "message": "Input measurements must be a JSON object."}

    # Enforce complete input validation (missing, non-finite, integer constraints,
    # DEFAULT_VALID_RANGES, DEFAULT_VALID_CATEGORIES) BEFORE preprocessing, ML, or LLM.
    validation = validate_raw_inputs(raw_input)
    if not validation["valid"]:
        parts = []
        if validation["missing_measurements"]:
            parts.append(f"Missing: {', '.join(validation['missing_measurements'])}")
        if validation["invalid_measurements"]:
            bad_desc = ", ".join(
                f"{item['field']} ({item['reason']})" for item in validation["invalid_measurements"]
            )
            parts.append(f"Invalid: {bad_desc}")
        return {
            "ok": False,
            "message": "Input validation failed. " + " | ".join(parts),
            "missing_measurements": validation["missing_measurements"],
            "invalid_measurements": validation["invalid_measurements"],
        }

    raw_row = validation["cleaned_row"]

    raw_df = pd.DataFrame([raw_row])
    pipeline = STATE["pipeline"]
    if not getattr(pipeline, "is_fitted_", False):
        return {"ok": False, "message": "Saved preprocessing pipeline is not fitted."}

    try:
        transformed_df = pipeline.transform(raw_df)
    except Exception as exc:
        return {"ok": False, "message": f"Preprocessing failed: {exc}"}

    # 3-4. ML prediction + validation-selected threshold
    from sklearn.calibration import CalibratedClassifierCV
    if isinstance(best_model, CalibratedClassifierCV):
        proba = float(best_model.predict_proba(raw_df)[0][1])
    else:
        proba = float(best_model.predict_proba(transformed_df)[0][1])

    thresh = float(STATE.get("optimal_thresholds", {}).get(best_name, 0.5))
    pred_class = 1 if proba >= thresh else 0
    pred_label = "FAILURE" if pred_class == 1 else "SAFE"

    # 5. Model-specific local explanation
    model_explanation = _explain_transformed_row(best_name, best_model, transformed_df, proba, thresh)

    # 6. Deterministic rule engine
    rule_result = RuleEngine().evaluate(
        raw_input=raw_row,
        predicted_probability=proba,
        decision_threshold=thresh,
        predicted_class=pred_class,
        model_explanation=model_explanation,
    )

    # 7. Structured context builder
    context = ContextBuilder().build(
        model_name=best_name,
        predicted_class=pred_class,
        predicted_label=pred_label,
        calibrated_probability=proba,
        decision_threshold=thresh,
        rule_engine_result=rule_result,
        model_explanation=model_explanation,
        raw_input=raw_row,
    )

    # 8-9. LLM explanation with deterministic fallback
    service = llm_service or LLMService()
    llm_result = service.generate_explanation(context)

    return {
        "ok": True,
        "prediction": {
            "model_name": best_name,
            "predicted_class": pred_class,
            "predicted_label": pred_label,
            "risk_category": rule_result["predicted_risk_category"],
            "calibrated_failure_probability": round(proba, 4),
            "decision_threshold": round(thresh, 4),
            "threshold_margin": rule_result["threshold_margin"],
        },
        "model_explanation": model_explanation,
        "rule_engine": rule_result,
        "llm_explanation": llm_result,
        "context_summary": {
            "dataset_type": context["dataset_provenance"]["dataset_type"],
            "model_limitations": context["model_limitations"],
        },
    }


# ── HTTP Handler ───────────────────────────────────────────────────────────
class Handler(http.server.BaseHTTPRequestHandler):

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path

        # API routes
        if path == "/api/dashboard":
            return self._json_response(api_dashboard())
        if path == "/api/comparison":
            return self._json_response(api_comparison())
        if path == "/api/llm_insights":
            return self._json_response(api_llm_insights())

        # Serve static files
        if path == "/":
            path = "/static/index.html"

        if path.startswith("/static/"):
            rel_path = urllib.parse.unquote(path[len("/static/"):])
            static_root = STATIC_DIR.resolve()
            file_path = (static_root / rel_path).resolve()
            if file_path.is_relative_to(static_root) and file_path.is_file():
                ext = file_path.suffix
                mime = MIME_TYPES.get(ext, "application/octet-stream")
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.end_headers()
                self.wfile.write(file_path.read_bytes())
                return

        self.send_response(404)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(b"404 Not Found")

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path

        try:
            length = int(self.headers.get('Content-Length', 0))
        except (TypeError, ValueError):
            return self._json_response({"ok": False, "message": "Invalid Content-Length header."}, code=400)

        if length < 0:
            return self._json_response({"ok": False, "message": "Invalid Content-Length header."}, code=400)

        if path == "/api/upload_data":
            if length > MAX_UPLOAD_BODY_BYTES:
                return self._json_response({"ok": False, "message": "Upload exceeds maximum allowed size."}, code=413)
            result = api_upload_data(self)
            return self._json_response(result)

        if length > MAX_JSON_BODY_BYTES:
            return self._json_response(
                {"ok": False, "message": f"Request body exceeds max size ({MAX_JSON_BODY_BYTES} bytes)."},
                code=413,
            )

        if path == "/api/train":
            body = self.rfile.read(length).decode("utf-8", errors="replace")
            result = api_train(body)
            return self._json_response(result)

        if path in ("/api/risk-assessment", "/api/risk_assessment"):
            if not is_authorized_for_risk_assessment(self.headers):
                return self._json_response(
                    {"ok": False, "message": "Unauthorized: valid API token required for risk assessment."},
                    code=403,
                )
            client_ip = self.client_address[0] if self.client_address else "unknown"
            if not RISK_RATE_LIMITER.allow(client_ip):
                return self._json_response(
                    {"ok": False, "message": "Rate limit exceeded for risk assessment. Please try again later."},
                    code=429,
                )
            body = self.rfile.read(length).decode("utf-8", errors="replace")
            result = api_risk_assessment(body)
            return self._json_response(result)

        self._json_response({"ok": False, "message": "Unknown endpoint"}, code=404)

    def _json_response(self, data, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, fmt, *args):
        pass


# ── Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if HOST not in LOOPBACK_HOSTS and not os.environ.get("APP_API_TOKEN", "").strip():
        raise RuntimeError(
            "Refusing to bind publicly without APP_API_TOKEN configured. "
            "Set APP_API_TOKEN or bind to 127.0.0.1 for local development."
        )
    server = http.server.HTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print(f"\n{'='*50}")
    print(f"  BISF Prediction System")
    print(f"  Running at: {url}")
    print(f"  Press Ctrl+C to stop")
    print(f"{'='*50}\n")
    if HOST in LOOPBACK_HOSTS:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()
