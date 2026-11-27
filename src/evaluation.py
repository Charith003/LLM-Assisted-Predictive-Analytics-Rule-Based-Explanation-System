import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    fbeta_score, roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import sys
from pathlib import Path
from typing import Dict, Any

sys.path.append(str(Path(__file__).parent.parent))
from config.config import *

class ModelEvaluator:
    """Comprehensive model evaluation and comparison."""
    
    def __init__(self):
        self.results = {}
    
    def evaluate(self, y_true, y_pred, y_pred_proba=None, model_name: str = "Model") -> Dict[str, float]:
        """Evaluate model performance with comprehensive metrics."""
        
        results = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'specificity': self._calculate_specificity(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'fbeta_score': fbeta_score(y_true, y_pred, beta=FBETA_BETA, zero_division=0),
        }
        
        if y_pred_proba is not None:
            results['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        results['confusion_matrix'] = cm.tolist()
        results['tn'] = int(cm[0, 0])
        results['fp'] = int(cm[0, 1])
        results['fn'] = int(cm[1, 0])
        results['tp'] = int(cm[1, 1])
        
        self.results[model_name] = results
        
        print(f"\n{'='*60}")
        print(f"{model_name} - EVALUATION RESULTS")
        print(f"{'='*60}")
        print(f"Accuracy:     {results['accuracy']:.4f}")
        print(f"Precision:    {results['precision']:.4f}")
        print(f"Recall:       {results['recall']:.4f}")
        print(f"Specificity:  {results['specificity']:.4f}")
        print(f"F1 Score:     {results['f1_score']:.4f}")
        print(f"F{FBETA_BETA} Score:    {results['fbeta_score']:.4f}")
        if 'roc_auc' in results:
            print(f"ROC-AUC:      {results['roc_auc']:.4f}")
        print(f"\nConfusion Matrix:")
        print(f"  TN: {results['tn']:4d}  |  FP: {results['fp']:4d}")
        print(f"  FN: {results['fn']:4d}  |  TP: {results['tp']:4d}")
        print(f"{'='*60}\n")
        
        return results
    
    def _calculate_specificity(self, y_true, y_pred):
        """Calculate specificity (True Negative Rate)."""
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    def compare_models(self, results_dict: Dict[str, Dict[str, float]] = None) -> pd.DataFrame:
        """Compare multiple models across all metrics."""
        
        if results_dict is None:
            results_dict = self.results
        
        if not results_dict:
            print("No results to compare")
            return None
        
        # Create comparison DataFrame
        comparison_data = []
        for model_name, metrics in results_dict.items():
            row = {'Model': model_name}
            row.update({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
            comparison_data.append(row)
        
        df_comparison = pd.DataFrame(comparison_data)
        
        # Sort by F-beta score
        df_comparison = df_comparison.sort_values('fbeta_score', ascending=False)
        
        print("\n" + "="*80)
        print("MODEL COMPARISON")
        print("="*80)
        print(df_comparison.to_string(index=False))
        print("="*80 + "\n")
        
        return df_comparison
    
    def plot_roc_curves(self, models_data: Dict[str, tuple], save_path: Path = None):
        """
        Plot ROC curves for multiple models.
        
        Args:
            models_data: Dict of {model_name: (y_true, y_pred_proba)}
        """
        plt.figure(figsize=(10, 8))
        
        for model_name, (y_true, y_pred_proba) in models_data.items():
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            auc = roc_auc_score(y_true, y_pred_proba)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Model Comparison', fontsize=14)
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to {save_path}")
        
        plt.show()
    
    def plot_precision_recall_curves(self, models_data: Dict[str, tuple], save_path: Path = None):
        """Plot Precision-Recall curves for multiple models."""
        plt.figure(figsize=(10, 8))
        
        for model_name, (y_true, y_pred_proba) in models_data.items():
            precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
            plt.plot(recall, precision, label=model_name, linewidth=2)
        
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves - Model Comparison', fontsize=14)
        plt.legend(loc='best', fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PR curves saved to {save_path}")
        
        plt.show()
    
    def plot_confusion_matrices(self, models_data: Dict[str, tuple], save_path: Path = None):
        """Plot confusion matrices for multiple models."""
        n_models = len(models_data)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, (y_true, y_pred)) in enumerate(models_data.items()):
            cm = confusion_matrix(y_true, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       xticklabels=['No Failure', 'Failure'],
                       yticklabels=['No Failure', 'Failure'])
            axes[idx].set_ylabel('Actual')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_title(f'{model_name}')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrices saved to {save_path}")
        
        plt.show()
    
    def plot_metric_comparison(self, results_dict: Dict[str, Dict[str, float]] = None, 
                              metrics: list = None, save_path: Path = None):
        """Plot bar chart comparing models across multiple metrics."""
        
        if results_dict is None:
            results_dict = self.results
        
        if metrics is None:
            metrics = ['accuracy', 'precision', 'recall', 'specificity', 'f1_score', 'fbeta_score']
        
        models = list(results_dict.keys())
        n_metrics = len(metrics)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics):
            values = [results_dict[model].get(metric, 0) for model in models]
            axes[idx].bar(models, values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(models)])
            axes[idx].set_ylabel(metric.replace('_', ' ').title())
            axes[idx].set_ylim([0, 1.0])
            axes[idx].tick_params(axis='x', rotation=45)
            
            # Add value labels
            for i, v in enumerate(values):
                axes[idx].text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')
        
        # Hide unused subplots
        for idx in range(n_metrics, len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('Model Performance Comparison', fontsize=16, y=1.00)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Metric comparison saved to {save_path}")
        
        plt.show()
    
    def generate_report(self, save_path: Path = None) -> str:
        """Generate comprehensive evaluation report."""
        
        report = []
        report.append("="*80)
        report.append("BLAST-INDUCED SLOPE FAILURE PREDICTION - EVALUATION REPORT")
        report.append("="*80)
        report.append("")
        
        for model_name, results in self.results.items():
            report.append(f"\n{model_name}")
            report.append("-" * len(model_name))
            
            for metric, value in results.items():
                if isinstance(value, (int, float)) and metric != 'confusion_matrix':
                    report.append(f"  {metric.replace('_', ' ').title():20s}: {value:.4f}")
            
            if 'confusion_matrix' in results:
                cm = results['confusion_matrix']
                report.append(f"\n  Confusion Matrix:")
                report.append(f"    TN: {cm[0][0]:4d}  |  FP: {cm[0][1]:4d}")
                report.append(f"    FN: {cm[1][0]:4d}  |  TP: {cm[1][1]:4d}")
        
        report.append("\n" + "="*80)
        
        # Best model
        if self.results:
            best_model = max(self.results, key=lambda x: self.results[x].get('fbeta_score', 0))
            report.append(f"\nBest Model (by F-beta score): {best_model}")
            report.append(f"F-beta Score: {self.results[best_model]['fbeta_score']:.4f}")
        
        report.append("\n" + "="*80)
        
        report_text = "\n".join(report)
        print(report_text)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"\nReport saved to {save_path}")
        
        return report_text

if __name__ == "__main__":
    # Example usage
    from baseline_models import BaselineModels
    from data_preprocessing import DataPreprocessor
    from utils import create_sample_dataset
    
    # Create and preprocess data
    sample_data_path = RAW_DATA_DIR / "blast_data.csv"
    if not sample_data_path.exists():
        create_sample_dataset(n_samples=800, save_path=sample_data_path)
    
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test, feature_names = preprocessor.full_pipeline(sample_data_path)
    
    # Train baseline models
    baseline = BaselineModels()
    models, _ = baseline.train_and_evaluate_all(X_train, X_test, y_train, y_test, feature_names)
    
    # Evaluate with ModelEvaluator
    evaluator = ModelEvaluator()
    
    for model_name, model in models.items():
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        evaluator.evaluate(y_test, y_pred, y_pred_proba, model_name)
    
    # Compare models
    comparison_df = evaluator.compare_models()
    
    # Generate report
    report_path = RESULTS_DIR / "evaluation_report.txt"
    evaluator.generate_report(save_path=report_path)
