import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
import json
from typing import Dict, Any, List, Tuple
from sklearn.metrics import confusion_matrix, classification_report

def save_model(model, filepath: Path):
    """Save trained model to disk."""
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")

def load_model(filepath: Path):
    """Load trained model from disk."""
    return joblib.load(filepath)

def save_results(results: Dict[str, Any], filepath: Path):
    """Save results dictionary as JSON."""
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {filepath}")

def plot_confusion_matrix(y_true, y_pred, labels=None, save_path=None):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels or ['No Failure', 'Failure'],
                yticklabels=labels or ['No Failure', 'Failure'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_feature_importance(feature_names: List[str], importances: np.ndarray, 
                           title: str = "Feature Importance", save_path=None):
    """Plot feature importance."""
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.title(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_model_comparison(results_dict: Dict[str, Dict[str, float]], 
                         metric: str = 'accuracy', save_path=None):
    """Compare multiple models on a specific metric."""
    models = list(results_dict.keys())
    values = [results_dict[model][metric] for model in models]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    plt.ylabel(metric.capitalize())
    plt.title(f'Model Comparison - {metric.capitalize()}')
    plt.ylim([0, 1.0])
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def generate_classification_report_dict(y_true, y_pred, target_names=None):
    """Generate classification report as dictionary."""
    return classification_report(y_true, y_pred, target_names=target_names, output_dict=True)

def calculate_ppv(distance: float, charge: float, k: float = 500, alpha: float = 1.6) -> float:
    """
    Calculate Peak Particle Velocity using empirical formula.
    PPV = K * (D / sqrt(Q))^(-alpha)
    
    Args:
        distance: Distance from blast (m)
        charge: Maximum charge per delay (kg)
        k: Site constant
        alpha: Attenuation factor
    
    Returns:
        PPV in mm/s
    """
    if charge <= 0 or distance <= 0:
        return 0.0
    scaled_distance = distance / np.sqrt(charge)
    ppv = k * (scaled_distance ** (-alpha))
    return ppv

def create_sample_dataset(n_samples: int = 800, save_path: Path = None) -> pd.DataFrame:
    """
    Create realistic blast dataset modelled on published Konkan Railway
    shallow jackhammer blasting data and rock-mechanics literature.

    Ranges & correlations are based on:
      - 34 mm diameter shallow holes, 1.0-1.8 m depth
      - Typical Deccan-trap basalt / laterite parameters
      - DGMS PPV safety norms for railways (50 mm/s at <20 Hz)
    """
    np.random.seed(42)
    n = n_samples

    # ── Rock mass classes (3 realistic site zones) ─────────────────────
    # Good basalt | Weathered basalt | Laterite / weak zone
    rock_class = np.random.choice([0, 1, 2], n, p=[0.35, 0.40, 0.25])

    rock_ucs = np.where(
        rock_class == 0, np.random.normal(160, 20, n),   # strong basalt
        np.where(rock_class == 1, np.random.normal(90, 15, n),  # weathered
                 np.random.normal(45, 10, n)))            # laterite
    rock_ucs = np.clip(rock_ucs, 15, 220)

    rock_rqd = np.where(
        rock_class == 0, np.random.normal(82, 8, n),
        np.where(rock_class == 1, np.random.normal(55, 12, n),
                 np.random.normal(32, 10, n)))
    rock_rqd = np.clip(rock_rqd, 5, 100)

    # ── Blast geometry (correlated with rock quality) ──────────────────
    # Weaker rock → smaller burden/spacing to control fragmentation
    burden = np.where(
        rock_class == 0, np.random.normal(1.8, 0.25, n),
        np.where(rock_class == 1, np.random.normal(1.4, 0.20, n),
                 np.random.normal(1.1, 0.15, n)))
    burden = np.clip(burden, 0.6, 2.5)

    # Spacing ≈ 1.1–1.3 × burden (standard practice)
    spacing = burden * np.random.uniform(1.05, 1.35, n)
    spacing = np.clip(spacing, 0.7, 3.0)

    hole_depth = np.random.normal(1.4, 0.25, n)  # shallow jackhammer
    hole_depth = np.clip(hole_depth, 0.8, 1.8)

    hole_diameter = np.random.choice([32, 34, 36], n, p=[0.15, 0.70, 0.15])

    num_holes = np.random.randint(6, 20, n)

    # ── Charge parameters (physically consistent) ──────────────────────
    # Charge per hole ≈ 0.15–0.50 kg for 34 mm shallow holes
    charge_per_hole = np.random.uniform(0.15, 0.50, n)
    # Max charge per delay = 1–3 holes firing on same delay
    holes_per_delay = np.random.choice([1, 2, 3], n, p=[0.50, 0.35, 0.15])
    max_charge_per_delay = charge_per_hole * holes_per_delay
    max_charge_per_delay = np.round(max_charge_per_delay, 3)

    total_charge = charge_per_hole * num_holes
    total_charge = np.round(total_charge, 2)

    # Specific charge = total charge / rock volume per round
    # Volume = burden × spacing × depth (single-row bench volume)
    volume_per_round = burden * spacing * hole_depth
    specific_charge = total_charge / volume_per_round
    specific_charge = np.clip(np.round(specific_charge, 3), 0.20, 2.50)

    # ── Site conditions ────────────────────────────────────────────────
    slope_angle = np.where(
        rock_class == 0, np.random.normal(55, 8, n),
        np.where(rock_class == 1, np.random.normal(50, 10, n),
                 np.random.normal(62, 9, n)))  # weak rock often steeper cuts
    slope_angle = np.clip(slope_angle, 30, 80)

    blast_type = np.where(
        np.random.random(n) < 0.6, 'controlled', 'production')

    # Distance to nearest structure (track, building)
    # Railway blasting is close-proximity: typically 5–50 m
    distance = np.random.uniform(5, 50, n)
    distance = np.round(distance, 1)

    # ── PPV calculation (DGMS empirical: PPV = K*(SD)^-α ) ────────────
    # Higher K for close-proximity shallow blasting in fractured rock
    k_site = np.where(rock_class == 0, 700, np.where(rock_class == 1, 1100, 1500))
    alpha_site = np.where(rock_class == 0, 1.2, np.where(rock_class == 1, 1.35, 1.5))
    scaled_dist = distance / np.sqrt(max_charge_per_delay + 1e-9)
    ppv = k_site * (scaled_dist ** (-alpha_site))
    ppv = np.round(np.clip(ppv, 0.5, 300), 2)

    vibration_risk = (ppv > 50.0).astype(int)

    # ── Slope failure label (multi-factor, realistic) ──────────────────
    # Failure probability driven by a logistic combination of risk factors
    # Higher → more likely to fail
    risk_score = (
        0.35 * (specific_charge - 0.3) / 1.5          # high energy
        + 0.20 * (slope_angle - 30) / 50               # steep slope
        + 0.25 * (1 - rock_rqd / 100)                  # poor rock
        + 0.10 * (max_charge_per_delay / 1.5)           # high charge/delay
        + 0.10 * (1 - burden / 2.5)                     # tight burden
        + 0.08 * (ppv / 50)                             # high vibration
        - 0.15 * np.where(blast_type == 'controlled', 1, 0)  # controlled helps
    )
    # Add noise — enough to prevent trivial separability
    risk_score += np.random.normal(0, 0.12, n)

    # Moderate sigmoid so the decision boundary has realistic overlap
    failure_prob = 1 / (1 + np.exp(-7 * (risk_score - 0.55)))
    slope_failure = (np.random.random(n) < failure_prob).astype(int)

    # ── Assemble DataFrame ─────────────────────────────────────────────
    df = pd.DataFrame({
        'burden_m':                np.round(burden, 2),
        'spacing_m':               np.round(spacing, 2),
        'hole_depth_m':            np.round(hole_depth, 2),
        'hole_diameter_mm':        hole_diameter,
        'num_holes':               num_holes,
        'max_charge_per_delay_kg': max_charge_per_delay,
        'total_charge_kg':         total_charge,
        'specific_charge_kg_m3':   specific_charge,
        'slope_angle_deg':         np.round(slope_angle, 1),
        'blast_type':              blast_type,
        'rock_ucs_mpa':            np.round(rock_ucs, 1),
        'rock_rqd_percent':        np.round(rock_rqd, 1),
        'distance_to_structure_m': distance,
        'slope_failure':           slope_failure,
        'ppv_mm_s':                ppv,
        'vibration_risk':          vibration_risk,
    })

    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Dataset saved to {save_path}  ({len(df)} samples, "
              f"failure rate {df['slope_failure'].mean():.1%})")

    return df

def print_dataset_summary(df: pd.DataFrame):
    """Print summary statistics of the dataset."""
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    print(f"Total samples: {len(df)}")
    print(f"Features: {df.shape[1]}")
    print(f"\nTarget distribution:")
    print(df['slope_failure'].value_counts())
    print(f"\nFailure rate: {df['slope_failure'].mean():.2%}")
    
    if 'vibration_risk' in df.columns:
        print(f"\nVibration risk distribution:")
        print(df['vibration_risk'].value_counts())
        print(f"High vibration rate: {df['vibration_risk'].mean():.2%}")
    
    print("\nFeature statistics:")
    print(df.describe())
    print("="*60 + "\n")
