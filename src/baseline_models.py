import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, fbeta_score, roc_auc_score
from sklearn.model_selection import cross_val_score
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config.config import *

class BaselineModels:
    """Traditional ML models for BISF prediction."""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        
    def initialize_models(self):
        """Initialize baseline models."""
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=RANDOM_STATE,
                max_iter=1000,
                class_weight='balanced'
            ),
            'CART': DecisionTreeClassifier(
                random_state=RANDOM_STATE,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight='balanced',
                n_jobs=-1
            )
        }
        print(f"Initialized {len(self.models)} baseline models")
        
    def train_model(self, model_name: str, X_train, y_train):
        """Train a single model."""
        print(f"\nTraining {model_name}...")
        model = self.models[model_name]
        model.fit(X_train, y_train)
        print(f"{model_name} training complete")
        return model
    
    def evaluate_model(self, model_name: str, model, X_test, y_test):
        """Evaluate model performance."""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'specificity': self._calculate_specificity(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'fbeta_score': fbeta_score(y_test, y_pred, beta=FBETA_BETA, zero_division=0),
        }
        
        if y_pred_proba is not None:
            results['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
        
        self.results[model_name] = results
        
        print(f"\n{model_name} Results:")
        print("-" * 40)
        for metric, value in results.items():
            print(f"{metric.capitalize()}: {value:.4f}")
        
        return results
    
    def _calculate_specificity(self, y_true, y_pred):
        """Calculate specificity (True Negative Rate)."""
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    def cross_validate(self, model_name: str, X, y, cv: int = CV_FOLDS):
        """Perform cross-validation."""
        model = self.models[model_name]
        scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
        
        print(f"\n{model_name} Cross-Validation:")
        print(f"Mean Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        return scores
    
    def get_feature_importance(self, model_name: str, feature_names):
        """Extract feature importance from tree-based models."""
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print(f"\n{model_name} - Top 10 Important Features:")
            print(feature_importance_df.head(10))
            
            return feature_importance_df
        elif hasattr(model, 'coef_'):
            # For logistic regression
            importances = np.abs(model.coef_[0])
            feature_importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print(f"\n{model_name} - Top 10 Important Features:")
            print(feature_importance_df.head(10))
            
            return feature_importance_df
        else:
            print(f"{model_name} does not support feature importance")
            return None
    
    def train_and_evaluate_all(self, X_train, X_test, y_train, y_test, feature_names):
        """Train and evaluate all baseline models."""
        print("\n" + "="*60)
        print("BASELINE MODELS TRAINING & EVALUATION")
        print("="*60)
        
        self.initialize_models()
        
        for model_name in self.models.keys():
            # Train
            self.train_model(model_name, X_train, y_train)
            
            # Evaluate
            self.evaluate_model(model_name, self.models[model_name], X_test, y_test)
            
            # Feature importance
            self.get_feature_importance(model_name, feature_names)
            
            # Cross-validation
            X_combined = np.vstack([X_train, X_test])
            y_combined = np.hstack([y_train, y_test])
            self.cross_validate(model_name, X_combined, y_combined)
        
        print("\n" + "="*60)
        print("BASELINE MODELS COMPLETE")
        print("="*60 + "\n")
        
        return self.models, self.results
    
    def get_best_model(self, metric: str = 'accuracy'):
        """Get the best performing model based on a metric."""
        if not self.results:
            print("No results available. Train models first.")
            return None
        
        best_model_name = max(self.results, key=lambda x: self.results[x].get(metric, 0))
        best_score = self.results[best_model_name][metric]
        
        print(f"\nBest model by {metric}: {best_model_name} ({best_score:.4f})")
        
        return best_model_name, self.models[best_model_name]

if __name__ == "__main__":
    from data_preprocessing import DataPreprocessor
    from utils import create_sample_dataset, save_model
    
    # Create sample data
    sample_data_path = RAW_DATA_DIR / "blast_data.csv"
    if not sample_data_path.exists():
        create_sample_dataset(n_samples=800, save_path=sample_data_path)
    
    # Preprocess data
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test, feature_names = preprocessor.full_pipeline(sample_data_path)
    
    # Train and evaluate baseline models
    baseline = BaselineModels()
    models, results = baseline.train_and_evaluate_all(X_train, X_test, y_train, y_test, feature_names)
    
    # Save best model
    best_model_name, best_model = baseline.get_best_model(metric='fbeta_score')
    save_model(best_model, MODELS_DIR / f"best_baseline_{best_model_name.replace(' ', '_').lower()}.pkl")
