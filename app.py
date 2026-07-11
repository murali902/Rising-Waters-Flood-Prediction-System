import os
import json
import pickle
import datetime
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'models', 'scaler.pkl')
HISTORY_FILE = os.path.join(BASE_DIR, 'predictions_history.json')

# Global variables for model and scaler
model = None
scaler = None

def load_ml_components():
    global model, scaler
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)
            print("ML model and scaler loaded successfully.")
        except Exception as e:
            print(f"Error loading ML components: {e}")
    else:
        print("ML components not found. Please run train.py first.")

# Initial load
load_ml_components()

def read_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error reading history: {e}")
            return []
    return []

def write_history(history):
    try:
        with open(HISTORY_FILE, 'w') as f:
            json.dump(history, f, indent=4)
    except Exception as e:
        print(f"Error writing history: {e}")

@app.route('/')
def home():
    # Load ML components on request if not already loaded
    if model is None or scaler is None:
        load_ml_components()
        
    history = read_history()
    
    # Calculate some summary stats for the dashboard
    total_predictions = len(history)
    high_risk_count = sum(1 for item in history if item.get('risk_level') in ['High', 'Severe'])
    avg_probability = np.mean([item.get('probability', 0) for item in history]) if history else 0.0
    
    stats = {
        'total_predictions': total_predictions,
        'high_risk_count': high_risk_count,
        'avg_probability': f"{avg_probability:.1f}%",
        'model_status': 'Ready' if model is not None else 'Not Trained'
    }
    
    return render_template('index.html', stats=stats, history=history[:10]) # Send recent 10 items

@app.route('/predict', methods=['POST'])
def predict():
    global model, scaler
    if model is None or scaler is None:
        load_ml_components()
        if model is None or scaler is None:
            return jsonify({'success': False, 'error': 'Model is not trained or loaded. Please run train.py first.'}), 500
            
    try:
        # Extract features from form/JSON
        data = request.get_json() if request.is_json else request.form.to_dict()
        
        # Parse inputs
        annual_rainfall = float(data.get('AnnualRainfall', 2000))
        monsoon_rainfall = float(data.get('MonsoonRainfall', 1200))
        cloud_visibility = float(data.get('CloudVisibility', 5.0))
        wet_days = int(data.get('WetDays', 45))
        previous_floods = int(data.get('PreviousFloods', 1))
        river_level = float(data.get('RiverLevel', 2.0))
        drainage_efficiency = float(data.get('DrainageEfficiency', 6.0))
        region = data.get('Region', 'Generic Region')
        
        # Prepare input array
        input_data = np.array([[
            annual_rainfall, monsoon_rainfall, cloud_visibility,
            wet_days, previous_floods, river_level, drainage_efficiency
        ]])
        
        # Scale and Predict
        input_scaled = scaler.transform(input_data)
        prediction = int(model.predict(input_scaled)[0])
        probabilities = model.predict_proba(input_scaled)[0]
        probability = float(probabilities[1]) * 100  # Probability of flood (class 1)
        
        # Determine Risk Level and Color Code
        if probability < 25.0:
            risk_level = 'Low'
            risk_color = '#10B981' # green
        elif probability < 50.0:
            risk_level = 'Moderate'
            risk_color = '#F59E0B' # yellow/amber
        elif probability < 75.0:
            risk_level = 'High'
            risk_color = '#EF4444' # red
        else:
            risk_level = 'Severe'
            risk_color = '#7F1D1D' # dark red / maroon
            
        result = {
            'prediction': prediction,
            'probability': round(probability, 2),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'message': 'High probability of flooding detected! Issue evacuation advisories or relocate resources.' if prediction == 1 else 'Flood risk is minimal. Normal monitoring recommended.'
        }
        
        # Save to history
        history_item = {
            'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'region': region,
            'annual_rainfall': annual_rainfall,
            'monsoon_rainfall': monsoon_rainfall,
            'cloud_visibility': cloud_visibility,
            'wet_days': wet_days,
            'previous_floods': previous_floods,
            'river_level': river_level,
            'drainage_efficiency': drainage_efficiency,
            'probability': round(probability, 2),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'prediction_label': 'Flood' if prediction == 1 else 'No Flood'
        }
        
        history = read_history()
        history.insert(0, history_item) # Add to the beginning
        write_history(history)
        
        return jsonify({'success': True, 'result': result})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/history', methods=['GET'])
def get_history():
    return jsonify(read_history())

@app.route('/api/history/clear', methods=['POST'])
def clear_history():
    write_history([])
    return jsonify({'success': True, 'message': 'History cleared successfully.'})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
