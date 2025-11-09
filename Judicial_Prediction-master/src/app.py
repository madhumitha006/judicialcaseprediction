from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from prediction import JudicialPredictor
import os
import json

app = Flask(__name__, template_folder='../templates', static_folder='../static')

# Initialize predictor
predictor = JudicialPredictor()

@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Prediction page"""
    if request.method == 'POST':
        try:
            # Get form data
            form_data = request.form.to_dict()
            
            # Convert numeric fields
            numeric_fields = ['judge_experience_years', 'num_hearings', 'num_adjournments',
                            'num_witnesses', 'num_documents', 'bench_size', 'workload_index',
                            'evidence_strength_score', 'legal_complexity_score', 'media_coverage_score',
                            'lawyer_exp_plaintiff', 'lawyer_exp_defendant', 'representation_plaintiff',
                            'representation_defendant', 'legal_aid', 'prior_appeals', 'mediation_attempted',
                            'mediation_success', 'bail_granted', 'fine_amount', 'compensation_amount',
                            'injunction_granted', 'precedent_cited', 'appeal_filed', 'costs_awarded']
            
            for field in numeric_fields:
                if field in form_data and form_data[field]:
                    form_data[field] = float(form_data[field]) if '.' in str(form_data[field]) else int(form_data[field])
                elif field in form_data:
                    form_data[field] = 0
            
            # Make prediction
            result = predictor.predict(form_data)
            
            return render_template('predict.html', 
                                 outcome_prediction=result['outcome']['prediction'],
                                 outcome_confidence=f"{result['outcome']['confidence']:.2%}",
                                 duration_prediction=result['duration']['prediction'],
                                 duration_years=result['duration']['prediction_years'],
                                 input_data=form_data)
        
        except Exception as e:
            return render_template('predict.html', error=str(e))
    
    return render_template('predict.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.json
        result = predictor.predict(data)
        
        return jsonify({
            'success': True,
            'outcome': {
                'prediction': result['outcome']['prediction'],
                'confidence': float(result['outcome']['confidence']),
                'probabilities': result['outcome']['probability'].tolist()
            },
            'duration': {
                'prediction_days': int(result['duration']['prediction']),
                'prediction_years': float(result['duration']['prediction_years'])
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/feature_importance')
def feature_importance():
    """Feature importance page"""
    try:
        importance = predictor.get_feature_importance()
        if importance is not None:
            # Convert to format suitable for charts
            features = importance['feature'].tolist()
            values = importance['importance'].tolist()
            
            return render_template('feature_importance.html', 
                                 features=features, 
                                 values=values)
        else:
            return render_template('feature_importance.html', 
                                 error="Feature importance not available for this model")
    
    except Exception as e:
        return render_template('feature_importance.html', error=str(e))

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

if __name__ == '__main__':
    # Check if models exist
    models_exist = (os.path.exists('models/outcome_model.pkl') and 
                   os.path.exists('models/duration_model.pkl') and 
                   os.path.exists('models/preprocessor.pkl'))
    
    if not models_exist:
        print("Training models... This may take a few minutes.")
        # The predictor will automatically train models if they don't exist
    
    app.run(debug=True, host='0.0.0.0', port=5000)