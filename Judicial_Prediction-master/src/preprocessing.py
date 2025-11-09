import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import re
import joblib
import os

class JudicialDataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = []
        
    def load_data(self, file_path):
        """Load dataset from CSV file"""
        try:
            df = pd.read_csv(file_path)
            print(f"Data loaded successfully. Shape: {df.shape}")
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def clean_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.strip()
    
    def preprocess_data(self, df, target_column='outcome'):
        """Main preprocessing function"""
        print("Starting data preprocessing...")
        
        # Handle missing values
        df = df.dropna(subset=[target_column])
        
        # Clean text columns
        text_columns = df.select_dtypes(include=['object']).columns
        for col in text_columns:
            if col != target_column:
                df[col] = df[col].apply(self.clean_text)
        
        # Fill remaining missing values
        df = df.fillna(0)
        
        # Encode categorical variables
        categorical_cols = df.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col != target_column]
        
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        
        # Prepare features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Encode target variable
        if y.dtype == 'object':
            target_le = LabelEncoder()
            y = target_le.fit_transform(y)
            self.label_encoders['target'] = target_le
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        self.feature_columns = X.columns.tolist()
        
        print(f"Preprocessing completed. Features: {len(self.feature_columns)}")
        return X_scaled, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    
    def save_preprocessor(self, path='models/preprocessor.pkl'):
        """Save preprocessor objects"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        preprocessor_data = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }
        joblib.dump(preprocessor_data, path)
        print(f"Preprocessor saved to {path}")

def main():
    # Initialize preprocessor
    preprocessor = JudicialDataPreprocessor()
    
    # Load your dataset
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'judicial_case_duration_outcome.csv')
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        return
    
    df = preprocessor.load_data(data_path)
    if df is None:
        return
    
    # Select relevant features for prediction
    feature_columns = [
        'duration_days', 'state', 'urban_rural', 'court_level', 'case_type', 
        'case_subtype', 'bench_size', 'judge_experience_years', 'workload_index',
        'num_hearings', 'num_adjournments', 'num_witnesses', 'num_documents',
        'representation_plaintiff', 'representation_defendant', 'legal_aid',
        'evidence_strength_score', 'legal_complexity_score', 'media_coverage_score',
        'backlog_level', 'language', 'prior_appeals', 'mediation_attempted',
        'mediation_success', 'bail_granted', 'lawyer_exp_plaintiff', 
        'lawyer_exp_defendant', 'criminal_or_other'
    ]
    
    # Keep only relevant columns
    available_cols = [col for col in feature_columns if col in df.columns]
    df_filtered = df[available_cols + ['outcome']].copy()
    
    print(f"Using {len(available_cols)} features for prediction")
    
    # Preprocess data
    X, y = preprocessor.preprocess_data(df_filtered, target_column='outcome')
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    
    # Save processed data
    os.makedirs('data/processed', exist_ok=True)
    X_train.to_csv('data/processed/X_train.csv', index=False)
    X_test.to_csv('data/processed/X_test.csv', index=False)
    pd.Series(y_train).to_csv('data/processed/y_train.csv', index=False)
    pd.Series(y_test).to_csv('data/processed/y_test.csv', index=False)
    
    # Save preprocessor
    preprocessor.save_preprocessor()
    
    print("Data preprocessing completed successfully!")
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Unique outcomes: {df['outcome'].unique()}")

if __name__ == "__main__":
    main()