import os
import logging
import warnings
import threading
import time
warnings.filterwarnings("ignore")

import joblib
import requests
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, render_template, jsonify, Response, request
from datetime import datetime

# TensorFlow (optional)
try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    tf = None

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

# Flask App - with explicit template folder
template_folder = os.path.join(os.path.dirname(__file__), 'templates')
app = Flask(__name__, template_folder=template_folder)

# Disable caching for all responses
@app.after_request
def set_cache_headers(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RF_MODEL_PATH = os.path.join(BASE_DIR, "../saved_models/pollution_rf_model.pkl")
DT_MODEL_PATH = os.path.join(BASE_DIR, "../saved_models/pollution_dt_model.pkl")
ANN_MODEL_PATH = os.path.join(BASE_DIR, "../saved_models/pollution_dl_model.h5")
CNN_MODEL_PATH = os.path.join(BASE_DIR, "../saved_models/pollution_cnn_model.pth")
SCALER_PATH = os.path.join(BASE_DIR, "../dataset/pollution_scaler.pkl")

# ThingSpeak
THINGSPEAK_CHANNEL_ID = "3271363"
THINGSPEAK_READ_API_KEY = "ULW161C8U1H3LA5T"
THINGSPEAK_URL = f"https://api.thingspeak.com/channels/{THINGSPEAK_CHANNEL_ID}/feeds/last.json?api_key={THINGSPEAK_READ_API_KEY}"

THRESHOLDS = {"Dust": 3000, "NO2": 150, "CO2": 100, "CH4": 300}

# Models - Initialize as None
rf_model = None
dt_model = None
ann_model = None
cnn_model = None
scaler = None

# CNN Model Class - Matches training architecture exactly
class CNNPollutionClassifier(nn.Module):
    def __init__(self, input_channels=1, num_classes=4):
        super(CNNPollutionClassifier, self).__init__()
        
        # Conv block 1: Conv1d(1→16, kernel=2)
        self.conv1 = nn.Conv1d(input_channels, 16, kernel_size=2, stride=1, padding=1)
        self.bn1 = nn.BatchNorm1d(16)
        self.dropout1 = nn.Dropout(0.3)
        
        # Conv block 2: Conv1d(16→32, kernel=2)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=2, stride=1, padding=1)
        self.bn2 = nn.BatchNorm1d(32)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(0.3)
        
        # Fully connected layers
        # Input: [batch, 1, 4]
        # After Conv1: [batch, 16, 5]
        # After Conv2: [batch, 32, 6]
        # After MaxPool: [batch, 32, 3]
        # After Flatten: [batch, 96]
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(96, 64)  # Linear(96→64)
        self.bn3 = nn.BatchNorm1d(64)
        self.dropout3 = nn.Dropout(0.4)
        
        self.fc2 = nn.Linear(64, 32)  # Linear(64→32)
        self.bn4 = nn.BatchNorm1d(32)
        self.dropout4 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(32, num_classes)  # Linear(32→4)

    def forward(self, x):
        # Conv block 1
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.dropout1(x)
        
        # Conv block 2
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout2(x)
        
        # Flatten and fully connected
        x = self.flatten(x)
        x = torch.relu(self.bn3(self.fc1(x)))
        x = self.dropout3(x)
        
        x = torch.relu(self.bn4(self.fc2(x)))
        x = self.dropout4(x)
        
        return self.fc3(x)

# Background Model Loading
def load_models_async():
    """Load models in background thread to avoid blocking server startup"""
    global rf_model, dt_model, ann_model, cnn_model, scaler
    
    # Load Random Forest
    if os.path.exists(RF_MODEL_PATH):
        try:
            rf_model = joblib.load(RF_MODEL_PATH)
            logger.info("✓ Random Forest model loaded")
        except Exception as e:
            logger.error(f"✗ Failed to load RF model: {e}")
    
    # Load Decision Tree
    if os.path.exists(DT_MODEL_PATH):
        try:
            dt_model = joblib.load(DT_MODEL_PATH)
            logger.info("✓ Decision Tree model loaded")
        except Exception as e:
            logger.error(f"✗ Failed to load DT model: {e}")
    
    # Load Scaler (needed for ANN and CNN)
    if os.path.exists(SCALER_PATH):
        try:
            scaler = joblib.load(SCALER_PATH)
            logger.info("✓ Scaler loaded")
        except Exception as e:
            logger.error(f"✗ Failed to load scaler: {e}")
    
    # Load ANN (TensorFlow) - slower loading
    if TENSORFLOW_AVAILABLE and os.path.exists(ANN_MODEL_PATH):
        try:
            logger.info("Loading ANN model (this may take a moment)...")
            ann_model = tf.keras.models.load_model(ANN_MODEL_PATH)
            logger.info("✓ ANN model loaded")
        except Exception as e:
            logger.error(f"✗ Failed to load ANN model: {e}")
    
    # Load CNN (PyTorch)
    if os.path.exists(CNN_MODEL_PATH):
        try:
            cnn_model = CNNPollutionClassifier(input_channels=1, num_classes=4)
            checkpoint = torch.load(CNN_MODEL_PATH, map_location=torch.device('cpu'))
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                cnn_model.load_state_dict(checkpoint['model_state_dict'])
            else:
                cnn_model.load_state_dict(checkpoint)
            cnn_model.eval()
            logger.info("✓ CNN model loaded")
        except Exception as e:
            logger.error(f"✗ Failed to load CNN model: {e}")
            cnn_model = None
    
    logger.info("=" * 60)
    logger.info("All models loaded. Dashboard is ready!")
    logger.info("=" * 60)

# Start loading models in background thread
logger.info("Starting Flask server...")
logger.info("Loading models in background...")
model_thread = threading.Thread(target=load_models_async, daemon=True)
model_thread.start()

# Prediction Functions
def predict_rf(dust, no2, co2, ch4):
    if rf_model is None:
        return "Unknown", 0.0
    try:
        raw = np.array([[dust, no2, co2, ch4]], dtype=np.float32)
        pred = rf_model.predict(raw)[0]
        proba = rf_model.predict_proba(raw)[0]
        prediction = "Normal" if pred == 1 else "Abnormal"
        confidence = round(max(proba) * 100, 2)
        return prediction, confidence
    except Exception as e:
        logger.error(f"RF prediction error: {e}")
        return "Error", 0.0

def predict_dt(dust, no2, co2, ch4):
    if dt_model is None:
        return "Unknown", 0.0
    try:
        features = np.array([[dust, no2, co2, ch4]], dtype=np.float32)
        prediction = dt_model.predict(features)[0]
        confidence = max(dt_model.predict_proba(features)[0]) * 100
        
        pred_label = "Normal" if prediction == 1 else "Abnormal"
        confidence = round(confidence, 2)
        return pred_label, confidence
    except Exception as e:
        logger.error(f"DT prediction error: {e}")
        return "Error", 0.0

def predict_ann(dust, no2, co2, ch4):
    if ann_model is None or scaler is None:
        return "Unknown", 0.0
    try:
        raw = np.array([[dust, no2, co2, ch4]], dtype=np.float32)
        scaled = scaler.transform(raw)
        prob = float(ann_model.predict(scaled, verbose=0)[0][0])
        prediction = "Normal" if prob >= 0.5 else "Abnormal"
        confidence = round(prob * 100 if prob >= 0.5 else (1 - prob) * 100, 2)
        return prediction, confidence
    except Exception as e:
        logger.error(f"ANN prediction error: {e}")
        return "Error", 0.0

def predict_cnn(dust, no2, co2, ch4):
    if cnn_model is None or scaler is None:
        return "Unknown", 0.0
    try:
        # Prepare input: scale features
        raw = np.array([[dust, no2, co2, ch4]], dtype=np.float32)
        scaled = scaler.transform(raw)
        
        # Convert to tensor and reshape to (batch=1, channels=1, features=4)
        tensor_input = torch.from_numpy(scaled).float().reshape(1, 1, 4)
        
        # Get model predictions
        with torch.no_grad():
            logits = cnn_model(tensor_input)
            # logits shape: [1, 4] (batch_size=1, num_classes=4)
            probabilities = torch.softmax(logits, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = float(probabilities[0, predicted_class].cpu().numpy()) * 100
        
        # Map class indices to Normal/Abnormal
        # Assuming classes: 0=Normal, 1=Normal, 2=Abnormal, 3=Abnormal
        prediction = "Normal" if predicted_class in [0, 1] else "Abnormal"
        confidence = round(confidence, 2)
        
        return prediction, confidence
    except Exception as e:
        logger.error(f"CNN prediction error: {e}")
        return "Error", 0.0

def predict_all_models(dust, no2, co2, ch4):
    """Get predictions from all four models"""
    rf_pred, rf_conf = predict_rf(dust, no2, co2, ch4)
    dt_pred, dt_conf = predict_dt(dust, no2, co2, ch4)
    ann_pred, ann_conf = predict_ann(dust, no2, co2, ch4)
    cnn_pred, cnn_conf = predict_cnn(dust, no2, co2, ch4)
    
    # Majority voting for overall status
    votes = []
    if rf_pred in ["Normal", "Abnormal"]:
        votes.append(rf_pred)
    if dt_pred in ["Normal", "Abnormal"]:
        votes.append(dt_pred)
    if ann_pred in ["Normal", "Abnormal"]:
        votes.append(ann_pred)
    if cnn_pred in ["Normal", "Abnormal"]:
        votes.append(cnn_pred)
    
    if votes:
        overall_status = max(set(votes), key=votes.count)
    else:
        overall_status = "Abnormal" if (dust >= 3000 or no2 >= 150 or co2 >= 100 or ch4 >= 300) else "Normal"
    
    # Average confidence
    confs = [c for c in [rf_conf, dt_conf, ann_conf, cnn_conf] if c > 0]
    avg_confidence = round(sum(confs) / len(confs), 2) if confs else 0.0
    
    return {
        "overall_status": overall_status,
        "average_confidence": avg_confidence,
        "RandomForest_prediction": rf_pred,
        "RandomForest_confidence": rf_conf,
        "DecisionTree_prediction": dt_pred,
        "DecisionTree_confidence": dt_conf,
        "ANN_prediction": ann_pred,
        "ANN_confidence": ann_conf,
        "CNN_prediction": cnn_pred,
        "CNN_confidence": cnn_conf,
    }

# Fetch sensor data
def fetch_thingspeak_data():
    try:
        response = requests.get(THINGSPEAK_URL, timeout=3)
        response.raise_for_status()
        feed = response.json()
        return {
            "Dust": float(feed.get("field1") or 0),
            "NO2": float(feed.get("field2") or 0),
            "CO2": float(feed.get("field3") or 0),
            "CH4": float(feed.get("field4") or 0),
        }
    except Exception as e:
        logger.warning(f"ThingSpeak fetch failed: {e}, using demo data")
        return None

# Routes
@app.route("/")
def index():
    import time
    # Add timestamp to force cache bust on every page load
    timestamp = int(time.time())
    return render_template("index.html", cache_bust=timestamp)

@app.route("/api/test")
def api_test():
    """Simple test endpoint to verify API is working"""
    return jsonify({"status": "ok", "timestamp": datetime.now().isoformat()})

@app.route("/api/data")
def api_data():
    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        sensor_data = fetch_thingspeak_data()
        
        if sensor_data is None:
            import random
            sensor_data = {
                "Dust": round(random.uniform(500, 4500), 2),
                "NO2": round(random.uniform(20, 250), 2),
                "CO2": round(random.uniform(10, 180), 2),
                "CH4": round(random.uniform(50, 500), 2),
            }
            source = "demo"
        else:
            source = "thingspeak"
        
        # Get all predictions
        predictions = predict_all_models(sensor_data["Dust"], sensor_data["NO2"], sensor_data["CO2"], sensor_data["CH4"])
        
        # Build sensors array
        sensors = [
            {"name": name, "value": value, "threshold": THRESHOLDS[name], "exceeded": value >= THRESHOLDS[name]}
            for name, value in sensor_data.items()
        ]
        
        # Response with ALL model predictions
        response = {
            "overall_status": predictions["overall_status"],
            "average_confidence": predictions["average_confidence"],
            "sensors": sensors,
            "timestamp": timestamp,
            "source": source,
            "RandomForest_prediction": predictions["RandomForest_prediction"],
            "RandomForest_confidence": predictions["RandomForest_confidence"],
            "ANN_prediction": predictions["ANN_prediction"],
            "ANN_confidence": predictions["ANN_confidence"],
            "CNN_prediction": predictions["CNN_prediction"],
            "CNN_confidence": predictions["CNN_confidence"],
            "DecisionTree_prediction": predictions["DecisionTree_prediction"],
            "DecisionTree_confidence": predictions["DecisionTree_confidence"],
            "models_loaded": {
                "RandomForest": rf_model is not None,
                "DecisionTree": dt_model is not None,
                "ANN": ann_model is not None,
                "CNN": cnn_model is not None,
            }
        }
        logger.info(f"API Response: {timestamp} | Dust={sensor_data['Dust']}, NO2={sensor_data['NO2']}, CO2={sensor_data['CO2']}, CH4={sensor_data['CH4']} | Status={predictions['overall_status']}")
        return jsonify(response)
    except Exception as e:
        logger.error(f"API Error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Custom prediction endpoint for user-provided values"""
    try:
        data = request.get_json()
        dust = float(data.get("dust", 0))
        no2 = float(data.get("no2", 0))
        co2 = float(data.get("co2", 0))
        ch4 = float(data.get("ch4", 0))
        
        # Get all predictions
        predictions = predict_all_models(dust, no2, co2, ch4)
        
        # Build sensors array
        sensors = [
            {"name": "Dust", "value": dust, "threshold": THRESHOLDS["Dust"], "exceeded": dust >= THRESHOLDS["Dust"]},
            {"name": "NO2", "value": no2, "threshold": THRESHOLDS["NO2"], "exceeded": no2 >= THRESHOLDS["NO2"]},
            {"name": "CO2", "value": co2, "threshold": THRESHOLDS["CO2"], "exceeded": co2 >= THRESHOLDS["CO2"]},
            {"name": "CH4", "value": ch4, "threshold": THRESHOLDS["CH4"], "exceeded": ch4 >= THRESHOLDS["CH4"]},
        ]
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        response = {
            "overall_status": predictions["overall_status"],
            "average_confidence": predictions["average_confidence"],
            "sensors": sensors,
            "timestamp": timestamp,
            "source": "custom",
            "RandomForest_prediction": predictions["RandomForest_prediction"],
            "RandomForest_confidence": predictions["RandomForest_confidence"],
            "ANN_prediction": predictions["ANN_prediction"],
            "ANN_confidence": predictions["ANN_confidence"],
            "CNN_prediction": predictions["CNN_prediction"],
            "CNN_confidence": predictions["CNN_confidence"],
            "DecisionTree_prediction": predictions["DecisionTree_prediction"],
            "DecisionTree_confidence": predictions["DecisionTree_confidence"],
            "models_loaded": {
                "RandomForest": rf_model is not None,
                "DecisionTree": dt_model is not None,
                "ANN": ann_model is not None,
                "CNN": cnn_model is not None,
            }
        }
        logger.info(f"Custom Prediction: {timestamp} | Dust={dust}, NO2={no2}, CO2={co2}, CH4={ch4} | Status={predictions['overall_status']}")
        return jsonify(response)
    except Exception as e:
        logger.error(f"Predict API Error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 400

@app.route("/api/lcd-status")
def lcd_status():
    """Compact endpoint for ESP32 LCD display"""
    try:
        sensor_data = fetch_thingspeak_data()
        
        if sensor_data is None:
            import random
            sensor_data = {
                "Dust": round(random.uniform(500, 4500), 2),
                "NO2": round(random.uniform(20, 250), 2),
                "CO2": round(random.uniform(10, 180), 2),
                "CH4": round(random.uniform(50, 500), 2),
            }
        
        # Get predictions
        predictions = predict_all_models(sensor_data["Dust"], sensor_data["NO2"], sensor_data["CO2"], sensor_data["CH4"])
        
        # Compact response for LCD (minimal JSON)
        response = {
            "status": predictions["overall_status"][0],  # "N" for Normal, "A" for Abnormal
            "conf": round(predictions["average_confidence"]),  # 0-100%
            "dust": int(sensor_data["Dust"]),
            "no2": int(sensor_data["NO2"]),
            "co2": int(sensor_data["CO2"]),
            "ch4": int(sensor_data["CH4"]),
            "ts": datetime.now().strftime("%H:%M:%S")
        }
        return jsonify(response)
    except Exception as e:
        logger.error(f"LCD Status Error: {e}")
        return jsonify({"status": "E", "conf": 0}), 500

if __name__ == "__main__":
    logger.info("Starting Multi-Model Ensemble Dashboard")
    logger.info("Models: RF=%s, DT=%s, ANN=%s, CNN=%s", "YES" if rf_model else "NO", "YES" if dt_model else "NO", "YES" if ann_model else "NO", "YES" if cnn_model else "NO")
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)
