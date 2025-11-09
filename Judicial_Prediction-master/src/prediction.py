import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

class JudicialPredictor:
    def __init__(self):
        self.outcome_model = None
        self.duration_model = None
        self.preprocessor_data = None
        self.load_models_and_preprocessor()
    
    def load_models_and_preprocessor(self):
        """Load trained models and preprocessor"""
        try:
            # Load outcome prediction model
            if os.path.exists('models/outcome_model.pkl'):
                self.outcome_model = joblib.load('models/outcome_model.pkl')
                print("Outcome model loaded successfully")
            
            # Load duration prediction model
            if os.path.exists('models/duration_model.pkl'):
                self.duration_model = joblib.load('models/duration_model.pkl')
                print("Duration model loaded successfully")
            
            # Load preprocessor data
            if os.path.exists('models/preprocessor.pkl'):
                self.preprocessor_data = joblib.load('models/preprocessor.pkl')
                print("Preprocessor loaded successfully")
            
            # If models don't exist, train them
            if self.outcome_model is None or self.duration_model is None:
                self.train_models()
                
        except Exception as e:
            print(f"Error loading models/preprocessor: {e}")
            print("Training new models...")
            self.train_models()
    
    def train_models(self):
        """Train both outcome and duration prediction models"""
        try:
            # Load data
            data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'judicial_case_duration_outcome.csv')
            df = pd.read_csv(data_path)
            
            # Prepare features (excluding target variables)
            feature_columns = [col for col in df.columns if col not in 
                             ['case_id', 'filing_date', 'decision_date', 'outcome', 'duration_days', 
                              'appeal_outcome', 'enforcement_time_days']]
            
            X = df[feature_columns].copy()
            y_outcome = df['outcome']
            y_duration = df['duration_days']
            
            # Preprocessing
            label_encoders = {}
            categorical_columns = X.select_dtypes(include=['object']).columns
            
            for col in categorical_columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                label_encoders[col] = le
            
            # Encode outcome for classification
            outcome_encoder = LabelEncoder()
            y_outcome_encoded = outcome_encoder.fit_transform(y_outcome)
            label_encoders['outcome'] = outcome_encoder
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Split data
            X_train, X_test, y_outcome_train, y_outcome_test, y_duration_train, y_duration_test = train_test_split(
                X_scaled, y_outcome_encoded, y_duration, test_size=0.2, random_state=42)
            
            # Train outcome model (classification)
            from sklearn.ensemble import RandomForestClassifier
            self.outcome_model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.outcome_model.fit(X_train, y_outcome_train)
            
            # Train duration model (regression)
            self.duration_model = RandomForestRegressor(n_estimators=100, random_state=42)
            self.duration_model.fit(X_train, y_duration_train)
            
            # Save models and preprocessor
            os.makedirs('models', exist_ok=True)
            joblib.dump(self.outcome_model, 'models/outcome_model.pkl')
            joblib.dump(self.duration_model, 'models/duration_model.pkl')
            
            # Save preprocessor data
            self.preprocessor_data = {
                'label_encoders': label_encoders,
                'scaler': scaler,
                'feature_columns': feature_columns
            }
            joblib.dump(self.preprocessor_data, 'models/preprocessor.pkl')
            
            # Evaluate models
            outcome_pred = self.outcome_model.predict(X_test)
            duration_pred = self.duration_model.predict(X_test)
            
            from sklearn.metrics import accuracy_score, classification_report
            outcome_accuracy = accuracy_score(y_outcome_test, outcome_pred)
            duration_mae = mean_absolute_error(y_duration_test, duration_pred)
            duration_r2 = r2_score(y_duration_test, duration_pred)
            
            print(f"Outcome Model Accuracy: {outcome_accuracy:.4f}")
            print(f"Duration Model MAE: {duration_mae:.2f} days")
            print(f"Duration Model R²: {duration_r2:.4f}")
            
        except Exception as e:
            print(f"Error training models: {e}")
            raise
    
    def preprocess_input(self, input_data):
        """Preprocess input data for prediction"""
        if self.preprocessor_data is None:
            raise ValueError("Preprocessor not loaded")
        
        # Convert to DataFrame if it's a dictionary
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        else:
            df = input_data.copy()
        
        # Apply same preprocessing as training data
        label_encoders = self.preprocessor_data['label_encoders']
        scaler = self.preprocessor_data['scaler']
        feature_columns = self.preprocessor_data['feature_columns']
        
        # Handle categorical encoding
        for col, encoder in label_encoders.items():
            if col != 'target' and col in df.columns:
                # Handle unseen categories
                try:
                    df[col] = encoder.transform(df[col].astype(str))
                except ValueError:
                    # If unseen category, use most frequent class
                    df[col] = encoder.transform([encoder.classes_[0]])[0]
        
        # Ensure all feature columns are present
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        # Select and order columns as in training
        df = df[feature_columns]
        
        # Scale features
        df_scaled = scaler.transform(df)
        
        return df_scaled
    
    def predict(self, input_data):
        """Make predictions for both outcome and duration"""
        if self.outcome_model is None or self.duration_model is None:
            raise ValueError("Models not loaded")
        
        # Preprocess input
        processed_data = self.preprocess_input(input_data)
        
        # Predict outcome
        outcome_prediction = self.outcome_model.predict(processed_data)
        outcome_proba = self.outcome_model.predict_proba(processed_data)
        
        # Predict duration
        duration_prediction = self.duration_model.predict(processed_data)
        
        # Convert back to original labels for outcome
        outcome_encoder = self.preprocessor_data['label_encoders']['outcome']
        outcome_labels = outcome_encoder.inverse_transform(outcome_prediction)
        
        return {
            'outcome': {
                'prediction': outcome_labels[0] if len(outcome_labels) == 1 else outcome_labels,
                'probability': outcome_proba[0] if len(outcome_proba) == 1 else outcome_proba,
                'confidence': np.max(outcome_proba[0]) if len(outcome_proba) == 1 else np.max(outcome_proba, axis=1)
            },
            'duration': {
                'prediction': int(duration_prediction[0]) if len(duration_prediction) == 1 else duration_prediction.astype(int),
                'prediction_years': round((duration_prediction[0] if len(duration_prediction) == 1 else duration_prediction[0]) / 365.25, 2)
            }
        }
    
    def get_feature_importance(self):
        """Get feature importance from both models"""
        feature_names = self.preprocessor_data['feature_columns']
        
        importance_data = {}
        
        if hasattr(self.outcome_model, 'feature_importances_'):
            outcome_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': self.outcome_model.feature_importances_
            }).sort_values('importance', ascending=False)
            importance_data['outcome'] = outcome_importance
        
        if hasattr(self.duration_model, 'feature_importances_'):
            duration_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': self.duration_model.feature_importances_
            }).sort_values('importance', ascending=False)
            importance_data['duration'] = duration_importance
        
        return importance_data if importance_data else None

def create_sample_input():
    """Create sample input for testing based on your dataset"""
    sample_input = {
        'state': 'Delhi',
        'district': 'Urban-1',
        'urban_rural': 'Urban',
        'court_level': 'District',
        'case_type': 'Civil',
        'case_subtype': 'Property',
        'judge_id': 'J1001',
        'bench_size': 1,
        'judge_experience_years': 15,
        'workload_index': 45,
        'num_hearings': 5,
        'num_adjournments': 2,
        'num_witnesses': 3,
        'num_documents': 15,
        'representation_plaintiff': 1,
        'representation_defendant': 1,
        'legal_aid': 0,
        'evidence_strength_score': 0.7,
        'legal_complexity_score': 0.5,
        'media_coverage_score': 0.2,
        'backlog_level': 'Medium',
        'language': 'English',
        'prior_appeals': 0,
        'mediation_attempted': 0,
        'mediation_success': 0,
        'sections_invoked': 'CPC 124',
        'bail_granted': 0,
        'fine_amount': 0,
        'compensation_amount': 35000,
        'injunction_granted': 0,
        'precedent_cited': 0,
        'lawyer_exp_plaintiff': 10,
        'lawyer_exp_defendant': 8,
        'appeal_filed': 0,
        'costs_awarded': 0,
        'criminal_or_other': 'Civil/Other'
    }
    return sample_input

def main():
    # Test the predictor
    predictor = JudicialPredictor()
    
    if predictor.outcome_model is None or predictor.duration_model is None:
        print("Models not available")
        return
    
    # Test with sample input
    sample_input = create_sample_input()
    print("Sample input:", sample_input)
    
    try:
        result = predictor.predict(sample_input)
        print(f"\nOutcome Prediction: {result['outcome']['prediction']}")
        print(f"Outcome Confidence: {result['outcome']['confidence']:.4f}")
        print(f"Duration Prediction: {result['duration']['prediction']} days ({result['duration']['prediction_years']} years)")
        
        # Show feature importance
        importance = predictor.get_feature_importance()
        if importance is not None:
            print("\nTop 5 Most Important Features for Outcome:")
            if 'outcome' in importance:
                print(importance['outcome'].head())
            print("\nTop 5 Most Important Features for Duration:")
            if 'duration' in importance:
                print(importance['duration'].head())
        
    except Exception as e:
        print(f"Error making prediction: {e}")

if __name__ == "__main__":
    main()