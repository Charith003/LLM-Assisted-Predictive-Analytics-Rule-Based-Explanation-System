"""
Full Stage 2 ML pipeline execution script.
Trains all candidate models with leakage-free cross-validation,
calibrates on training folds, optimizes thresholds on validation partition,
selects the best model, evaluates the winning model on test holdout,
computes explainability, and saves artifacts to models/ and results/.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loader import DataLoader
from src.ml_engine import MLEngine


def main():
    print("=" * 75)
    print("Stage 2: Full Training, Cross-Validation, Calibration & Holdout Evaluation")
    print("=" * 75)

    raw_path = ROOT / "data" / "raw" / "blast_data.csv"
    loader = DataLoader()
    raw_df = loader.load(raw_path)

    engine = MLEngine(task="slope_failure", random_state=42)
    engine.prepare_data(raw_df)
    engine.initialize_candidate_models()

    print("\n1. Leakage-Free Stratified 5-Fold CV on Training Partition (3,500 samples)...")
    print("   (Preprocessing pipeline fitted strictly inside each training fold)")
    cv_res = engine.cross_validate_and_tune()
    for name, r in cv_res.items():
        print(f"  - {name:22s} | Mean CV F-beta: {r['mean_cv_fbeta']:.4f} (+/- {r['cv_fbeta_std']:.4f}) | Best: {r['best_params']}")

    print("\n2. Probability Calibration (Train-Fold CV) & Threshold Tuning on Validation Partition (750 samples)...")
    val_res = engine.calibrate_and_tune_thresholds()
    for name, r in val_res.items():
        print(f"  - {name:22s} | Opt Thresh: {r['optimal_threshold']:.4f} | Val F-beta: {r['fbeta_score']:.4f} | Val Rec: {r['recall']:.4f} | Brier: {r['brier_score']:.4f} | PR-AUC: {r.get('pr_auc', 'N/A')}")

    best_name, best_model, best_fb = engine.select_best_model()
    print(f"\n>>> Selected Winning Model (via Validation F-beta): {best_name} (F-beta={best_fb:.4f}) <<<")

    print("\n3. Protected Holdout Evaluation on Test Partition (750 samples)...")
    print("   (Evaluating strictly the validation-selected winning model vs. Dummy baseline)")
    test_res = engine.evaluate_on_test_holdout()
    for name, r in test_res.items():
        print(f"  - {name:22s} | Test Acc: {r['accuracy']:.4f} | Test F-beta: {r['fbeta_score']:.4f} | Test Rec: {r['recall']:.4f} | Test Spec: {r['specificity']:.4f} | ROC-AUC: {r.get('roc_auc', 'N/A')} | PR-AUC: {r.get('pr_auc', 'N/A')} | Brier: {r.get('brier_score', 'N/A')}")

    print("\n4. Feature Importance & Local Explanations...")
    exp = engine.explain_global_importance(n_repeats=5)
    print("  Top Inherent Features:")
    for feat, val in list(exp["inherent_importance"].items())[:5]:
        print(f"    * {feat}: {val:.4f}")

    print("  Top Permutation Features (Val partition):")
    for feat, val in list(exp["permutation_importance_val"].items())[:5]:
        print(f"    * {feat}: {val['mean']:.4f} (+/- {val['std']:.4f})")

    instance_exp = engine.explain_instance(instance_idx=0)
    print(f"\n  Sample Local Explanation (Instance 0):")
    print(f"    * Actual: {instance_exp['actual_label']} | Predicted: {instance_exp['predicted_label']} (Prob: {instance_exp['failure_probability']:.4f})")
    print("    * Top Model Contributions (Mathematical Impact):")
    for f in instance_exp["top_model_contributions"]:
        print(f"      - {f['feature']}: value={f['value']}, contribution={f['model_contribution']} ({f['direction']})")

    print("\n5. Serializing Artifacts...")
    saved = engine.save_artifacts()
    print(f"  - Model Bundle: {saved['bundle_path']}")
    print(f"  - Results Summary: {saved['results_path']}")
    print("=" * 75)
    print("Stage 2 Training & Evaluation Successfully Completed!")


if __name__ == "__main__":
    main()
