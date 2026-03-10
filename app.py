from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os
from pathlib import Path

app = Flask(__name__)
CORS(app)

# Load model and scaler
MODEL_PATH = os.path.join(os.path.dirname(__file__), './data/cardio_model.pkl')
SCALER_PATH = os.path.join(os.path.dirname(__file__), './data/scaler.pkl')

# Check if model files exist
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
if not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(f"Scaler not found at {SCALER_PATH}")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Model metadata from notebook 05
MODEL_METRICS = {
    'accuracy': 0.7339,
    'f1_score': 0.7126,
    'roc_auc': 0.7989,
    'precision': 0.7089,
    'recall': 0.7164,
    'model_type': 'Logistic Regression',
    'parameters': {
        'C': 1.0,
        'random_state': 900,
        'max_iter': 100000,
        'solver': 'lbfgs'
    }
}

# Feature names that the model expects (after BMI calculation)
# Feature names that the model expects (MUST match training data order!)
# Order from cardio_processed.csv: age, gender, bmi, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active
MODEL_FEATURE_NAMES = [
    'age', 'gender', 'bmi', 'ap_hi', 'ap_lo', 'cholesterol', 
    'gluc', 'smoke', 'alco', 'active'
]

# Input features that the frontend will send
INPUT_FEATURES = [
    'age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
    'cholesterol', 'gluc', 'smoke', 'alco', 'active'
]

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'message': 'CardioPredict API is running'}), 200

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get model performance metrics and information"""
    return jsonify({
        'model': MODEL_METRICS['model_type'],
        'metrics': {
            'accuracy': MODEL_METRICS['accuracy'],
            'f1_score': MODEL_METRICS['f1_score'],
            'roc_auc': MODEL_METRICS['roc_auc'],
            'precision': MODEL_METRICS['precision'],
            'recall': MODEL_METRICS['recall']
        },
        'parameters': MODEL_METRICS['parameters']
    }), 200

@app.route('/api/predict', methods=['POST'])
def predict():
    """Make a prediction based on patient data"""
    try:
        data = request.get_json()
        
        # Validate input
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Create DataFrame with the input data
        input_df = pd.DataFrame([data])
        
        # Ensure all input features are present
        for feature in INPUT_FEATURES:
            if feature not in input_df.columns:
                return jsonify({'error': f'Missing feature: {feature}'}), 400
        
        # Calculate BMI from height and weight
        input_df['bmi'] = input_df['weight'] / ((input_df['height'] / 100) ** 2)
        
        # Select only the model features (drop height and weight, keep bmi)
        input_df = input_df[MODEL_FEATURE_NAMES]
        
        # Convert to appropriate data types
        input_df = input_df.astype(float)
        
        # Scale the input
        input_scaled = scaler.transform(input_df)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        # Risk assessment
        risk_score = float(probability[1])
        
        if risk_score < 0.3:
            risk_level = 'Low'
            risk_color = '#10b981'  # Green
        elif risk_score < 0.6:
            risk_level = 'Moderate'
            risk_color = '#f59e0b'  # Amber
        else:
            risk_level = 'High'
            risk_color = '#ef4444'  # Red
        
        return jsonify({
            'prediction': int(prediction),
            'risk_score': risk_score,
            'risk_level': risk_level,
            'risk_color': risk_color,
            'probability_no_disease': float(probability[0]),
            'probability_disease': float(probability[1]),
            'message': 'High risk of cardiovascular disease' if prediction == 1 else 'Low risk of cardiovascular disease'
        }), 200
        
    except ValueError as e:
        return jsonify({'error': f'Invalid data format: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    """Make predictions for multiple patients"""
    try:
        data = request.get_json()
        
        if not isinstance(data, list) or len(data) == 0:
            return jsonify({'error': 'Expected a list of patient data'}), 400
        
        results = []
        
        for patient_data in data:
            input_df = pd.DataFrame([patient_data])
            
            # Calculate BMI
            input_df['bmi'] = input_df['weight'] / ((input_df['height'] / 100) ** 2)
            
            # Select model features
            input_df = input_df[MODEL_FEATURE_NAMES]
            input_df = input_df.astype(float)
            
            input_scaled = scaler.transform(input_df)
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]
            
            risk_score = float(probability[1])
            
            if risk_score < 0.3:
                risk_level = 'Low'
            elif risk_score < 0.6:
                risk_level = 'Moderate'
            else:
                risk_level = 'High'
            
            results.append({
                'prediction': int(prediction),
                'risk_score': risk_score,
                'risk_level': risk_level
            })
        
        return jsonify({'predictions': results}), 200
        
    except Exception as e:
        return jsonify({'error': f'Batch prediction failed: {str(e)}'}), 500

@app.route('/api/feature-info', methods=['GET'])
def feature_info():
    """Get information about features and their expected ranges"""
    return jsonify({
        'input_features': INPUT_FEATURES,
        'model_features': MODEL_FEATURE_NAMES,
        'note': 'BMI is calculated from height and weight before prediction',
        'feature_descriptions': {
            'age': {'unit': 'years', 'min': 30, 'max': 65},
            'gender': {'type': 'categorical', 'values': [0, 1], 'description': '0=Female, 1=Male'},
            'height': {'unit': 'cm', 'min': 140, 'max': 210, 'note': 'Used to calculate BMI'},
            'weight': {'unit': 'kg', 'min': 40, 'max': 150, 'note': 'Used to calculate BMI'},
            'ap_hi': {'unit': 'mmHg (systolic)', 'min': 90, 'max': 200},
            'ap_lo': {'unit': 'mmHg (diastolic)', 'min': 50, 'max': 110},
            'cholesterol': {'type': 'categorical', 'values': [0, 1, 2], 'description': '0=Normal, 1=Above Normal, 2=Well Above Normal'},
            'gluc': {'type': 'categorical', 'values': [0, 1, 2], 'description': '0=Normal, 1=Above Normal, 2=Well Above Normal'},
            'smoke': {'type': 'binary', 'values': [0, 1], 'description': '0=No, 1=Yes'},
            'alco': {'type': 'binary', 'values': [0, 1], 'description': '0=No, 1=Yes'},
            'active': {'type': 'binary', 'values': [0, 1], 'description': '0=Not Active, 1=Active'},
            'bmi': {'unit': 'kg/m²', 'calculated': True, 'formula': 'weight / (height/100)²'}
        }
        }
    ), 200

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
