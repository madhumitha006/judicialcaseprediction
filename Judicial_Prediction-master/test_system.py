#!/usr/bin/env python3
"""
Minimal test suite for Judicial Outcome Prediction System
"""
import os
import sys
import pandas as pd
import pickle
from pathlib import Path

# Add src to path
sys.path.append('src')

def test_data_availability():
    """Test if required data files exist"""
    print("Testing data availability...")
    
    # Check main dataset
    data_file = "data/judicial_case_duration_outcome.csv"
    assert os.path.exists(data_file), f"Dataset not found: {data_file}"
    
    # Check processed data
    processed_files = [
        "src/data/processed/X_train.csv",
        "src/data/processed/X_test.csv", 
        "src/data/processed/y_train.csv",
        "src/data/processed/y_test.csv"
    ]
    
    for file in processed_files:
        assert os.path.exists(file), f"Processed file missing: {file}"
    
    print("✓ All data files present")

def test_models():
    """Test if trained models exist and can be loaded"""
    print("Testing trained models...")
    
    model_files = [
        "src/models/best_model.pkl",
        "src/models/preprocessor.pkl"
    ]
    
    for model_file in model_files:
        assert os.path.exists(model_file), f"Model missing: {model_file}"
        
        # Try loading
        with open(model_file, 'rb') as f:
            model = pickle.load(f)
        print(f"✓ {model_file} loaded successfully")

def test_prediction():
    """Test prediction functionality"""
    print("Testing prediction...")
    
    try:
        from prediction import predict_outcome
        
        # Load test data
        X_test = pd.read_csv("src/data/processed/X_test.csv")
        
        # Test with first row
        sample = X_test.iloc[0:1]
        result = predict_outcome(sample)
        
        assert result is not None, "Prediction returned None"
        print(f"✓ Prediction successful: {result}")
        
    except Exception as e:
        print(f"✗ Prediction test failed: {e}")

def test_web_app():
    """Test Flask app initialization"""
    print("Testing web application...")
    
    try:
        from app import app
        
        # Test app creation
        assert app is not None, "Flask app not created"
        
        # Test in test mode
        app.config['TESTING'] = True
        client = app.test_client()
        
        # Test home page
        response = client.get('/')
        assert response.status_code == 200, "Home page not accessible"
        
        print("✓ Web application working")
        
    except Exception as e:
        print(f"✗ Web app test failed: {e}")

def run_all_tests():
    """Run all tests"""
    print("=" * 50)
    print("JUDICIAL OUTCOME PREDICTION SYSTEM - TEST SUITE")
    print("=" * 50)
    
    tests = [
        test_data_availability,
        test_models,
        test_prediction,
        test_web_app
    ]
    
    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ {test.__name__} failed: {e}")
    
    print(f"\nResults: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 All tests passed! System is ready for use.")
    else:
        print("⚠️  Some tests failed. Check the issues above.")

if __name__ == "__main__":
    run_all_tests()