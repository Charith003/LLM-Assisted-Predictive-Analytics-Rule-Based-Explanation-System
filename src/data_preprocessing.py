import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config.config import *

class DataPreprocessor:
    """Handle data loading, cleaning, and preprocessing."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def load_data(self, filepath: Path) -> pd.DataFrame:
        """Load dataset from CSV."""
        df = pd.read_csv(filepath)
        print(f"Loaded {len(df)} samples from {filepath}")
        return df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset."""
        print(f"Missing values before: {df.isnull().sum().sum()}")
        
        # Fill numerical columns with median
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if df[col].isnull().any():
                df[col].fillna(df[col].median(), inplace=True)
        
        # Fill categorical columns with mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().any():
                df[col].fillna(df[col].mode()[0], inplace=True)
        
        print(f"Missing values after: {df.isnull().sum().sum()}")
        return df
    
    def encode_categorical(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical variables."""
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col not in [TARGET_COLUMN, VIBRATION_TARGET]:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col])
                else:
                    if col in self.label_encoders:
                        df[col] = self.label_encoders[col].transform(df[col])
        
        return df
    
    def create_engineered_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create engineered features based on domain knowledge."""
        # Powder factor (specific charge)
        if 'total_charge_kg' in df.columns and 'hole_depth_m' in df.columns:
            df['powder_factor'] = df['total_charge_kg'] / (df['hole_depth_m'] * df['num_holes'])
        
        # Burden to spacing ratio
        if 'burden_m' in df.columns and 'spacing_m' in df.columns:
            df['burden_spacing_ratio'] = df['burden_m'] / (df['spacing_m'] + 1e-6)
        
        # Charge concentration
        if 'max_charge_per_delay_kg' in df.columns and 'hole_depth_m' in df.columns:
            df['charge_concentration'] = df['max_charge_per_delay_kg'] / (df['hole_depth_m'] + 1e-6)
        
        # Rock quality index
        if 'rock_ucs_mpa' in df.columns and 'rock_rqd_percent' in df.columns:
            df['rock_quality_index'] = df['rock_ucs_mpa'] * df['rock_rqd_percent'] / 100
        
        # Slope stability factor
        if 'slope_angle_deg' in df.columns and 'rock_rqd_percent' in df.columns:
            df['slope_stability_factor'] = df['rock_rqd_percent'] / (df['slope_angle_deg'] + 1e-6)
        
        # Blast intensity
        if 'max_charge_per_delay_kg' in df.columns and 'num_holes' in df.columns:
            df['blast_intensity'] = df['max_charge_per_delay_kg'] * df['num_holes']
        
        print(f"Created {6} engineered features")
        return df
    
    def prepare_features(self, df: pd.DataFrame, target_col: str = TARGET_COLUMN, 
                        scale: bool = True, fit: bool = True) -> tuple:
        """Prepare features and target for modeling."""
        # Separate features and target
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset")
        
        y = df[target_col].values
        
        # Drop target and non-feature columns
        drop_cols = [TARGET_COLUMN, VIBRATION_TARGET, 'ppv_mm_s', 'distance_to_structure_m']
        drop_cols = [col for col in drop_cols if col in df.columns]
        
        X = df.drop(columns=drop_cols, errors='ignore')
        
        self.feature_names = X.columns.tolist()
        
        # Scale features
        if scale:
            if fit:
                X_scaled = self.scaler.fit_transform(X)
            else:
                X_scaled = self.scaler.transform(X)
            X = pd.DataFrame(X_scaled, columns=self.feature_names)
        
        print(f"Prepared {X.shape[1]} features for {len(X)} samples")
        print(f"Target distribution: {np.bincount(y)}")
        
        return X, y
    
    def split_data(self, X, y, test_size: float = TEST_SIZE, 
                   random_state: int = RANDOM_STATE):
        """Split data into train and test sets."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Train set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        return X_train, X_test, y_train, y_test
    
    def full_pipeline(self, filepath: Path, target_col: str = TARGET_COLUMN):
        """Execute complete preprocessing pipeline."""
        print("\n" + "="*60)
        print("DATA PREPROCESSING PIPELINE")
        print("="*60 + "\n")
        
        # Load data
        df = self.load_data(filepath)
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Encode categorical variables
        df = self.encode_categorical(df, fit=True)
        
        # Create engineered features
        df = self.create_engineered_features(df)
        
        # Prepare features
        X, y = self.prepare_features(df, target_col=target_col, scale=True, fit=True)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETE")
        print("="*60 + "\n")
        
        return X_train, X_test, y_train, y_test, self.feature_names

if __name__ == "__main__":
    # Test preprocessing
    from utils import create_sample_dataset
    
    # Create sample data
    sample_data_path = RAW_DATA_DIR / "blast_data.csv"
    create_sample_dataset(n_samples=800, save_path=sample_data_path)
    
    # Run preprocessing
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test, feature_names = preprocessor.full_pipeline(sample_data_path)
    
    print(f"\nFeature names: {feature_names}")
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train distribution: {np.bincount(y_train)}")
