import os
import io
import joblib
import numpy as np
import tifffile as tiff
from flask import Flask, render_template, request, jsonify

# Import logic from your model_utils.py
from model_utils import process_satellite_image, calculate_ladi_category

app = Flask(__name__)

# --- CONFIGURATION ---
# Increase max upload size to 64MB for multiple TIFF files
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Pathing to models
CLF_PATH = os.path.join(BASE_DIR, 'models', 'rf_water_mask.pkl')
REG_PATH = os.path.join(BASE_DIR, 'models', 'rf_ladi_forecaster.pkl')

def load_models():
    """Load models with explicit binary handling for Python 3.14 stability."""
    try:
        if not os.path.exists(CLF_PATH) or not os.path.exists(REG_PATH):
            print(f"CRITICAL: Model files missing in {BASE_DIR}/models/")
            return None, None
        
        with open(CLF_PATH, 'rb') as f:
            mask_model = joblib.load(f)
        with open(REG_PATH, 'rb') as f:
            forecast_model = joblib.load(f)
            
        print("--- SUCCESS: Models Loaded Successfully ---")
        return mask_model, forecast_model
    except Exception as e:
        print(f"CRITICAL: Failed to load models: {e}")
        return None, None

# Initialize Global Models
rf_mask, rf_forecast = load_models()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # 1. Check if models are actually loaded
    if rf_mask is None or rf_forecast is None:
        return jsonify({'error': 'Server Error: Models failed to load at startup.'}), 500

    # 2. Extract files from request
    files = request.files.getlist('file')
    if not files or files[0].filename == '':
        return jsonify({'error': 'No files provided.'}), 400

    try:
        areas_history = []
        
        # 3. Process each image dynamically
        for file_storage in files:
            # We pass the file_storage object to model_utils
            area = process_satellite_image(file_storage, rf_mask)
            areas_history.append(area)

        # 4. Prepare features for LADI Forecasting
        # The model expects a sequence (e.g., last 3 months)
        if len(areas_history) >= 3:
            # Use last 3 calculated areas
            input_features = np.array([areas_history[-3:]])
        else:
            # Pad if less than 3 images provided
            val = areas_history[-1]
            input_features = np.array([[val, val, val]])

        # 5. Predict LADI and Categorize
        prediction = rf_forecast.predict(input_features)
        predicted_ladi = float(prediction[0])
        severity = calculate_ladi_category(predicted_ladi)

        return jsonify({
            'current_area': round(areas_history[-1], 2),
            'predicted_ladi': round(predicted_ladi, 4),
            'severity': severity,
            'history': [round(a, 2) for a in areas_history]
        })

    except Exception as e:
        print(f"Error during processing: {e}")
        return jsonify({'error': f"Internal Processing Error: {str(e)}"}), 500

if __name__ == '__main__':
    # Ensure uploads directory exists
    os.makedirs(os.path.join(BASE_DIR, 'uploads'), exist_ok=True)
    # Use host='0.0.0.0' to ensure local network access if needed
    app.run(debug=True, port=5000)