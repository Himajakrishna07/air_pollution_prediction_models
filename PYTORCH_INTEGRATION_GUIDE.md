# PyTorch CNN Flask App Integration Guide

## Overview

The Flask app (`app.py`) has been successfully updated to use a **PyTorch 1D Convolutional Neural Network (CNN)** model instead of the previous TensorFlow/Keras ANN model.

**Key Changes:**
- Replaced TensorFlow with PyTorch for model loading and inference
- Integrated `pollution_cnn_model.pth` (PyTorch model)
- Kept `pollution_scaler.pkl` (StandardScaler) - compatible with both
- Updated prediction pipeline for PyTorch tensor operations
- Maintained all Flask routes and frontend functionality

---

## Installation & Setup

### 1. Install Required Packages

Run the following command in your project directory:

```bash
.\.venv\Scripts\pip.exe install torch torchvision torchaudio flask requests
```

Or for a clean install:

```bash
.\.venv\Scripts\pip.exe install -r requirements_pytorch.txt
```

### 2. Generate the CNN Model (if not already done)

```bash
.\.venv\Scripts\python.exe cnn_model.py
```

This will create:
- `pollution_cnn_model.pth` (PyTorch CNN weights)
- `pollution_scaler.pkl` (StandardScaler for feature normalization)
- `cnn_confusion_matrix.png` (model performance visualization)
- `cnn_training_history.png` (training curves)

### 3. Run the Flask App

```bash
.\.venv\Scripts\python.exe app.py
```

Then open: **http://127.0.0.1:5000**

---

## Technical Implementation Details

### CNN Model Architecture (in app.py)

The `CNNPollutionClassifier` class defines the 1D CNN:

```
Input (1, 1, 4)
    ↓
Conv1D (16 filters, kernel=2, padding=1) → BatchNorm → Dropout(0.3)
    ↓
Conv1D (32 filters, kernel=2, padding=1) → BatchNorm → Dropout(0.3)
    ↓
Conv1D (64 filters, kernel=2, padding=1) → BatchNorm → MaxPool → Dropout(0.3)
    ↓
Flatten (192 features)
    ↓
Dense(64) → BatchNorm → Dropout(0.4)
    ↓
Dense(32) → BatchNorm → Dropout(0.3)
    ↓
Dense(1) → Sigmoid
    ↓
Output: Probability [0, 1]
```

### Prediction Pipeline

The `predict_status(dust, no2, co2, ch4)` function:

1. **Assemble raw features**: Create numpy array `[dust, no2, co2, ch4]`
2. **Scale**: Apply StandardScaler (fitted during training)
3. **Reshape**: Convert `(1, 4)` → `(1, 4, 1)` for Conv1D input
4. **Transpose**: Reorder to PyTorch format `(batch, channels, sequence)` = `(1, 1, 4)`
5. **Inference**: Run model with `torch.no_grad()` for no gradient computation
6. **Threshold**: Probability >= 0.5 → "Normal", < 0.5 → "Abnormal"
7. **Confidence**: Return distance from 0.5 as percentage (0-100%)

### Model Loading

```python
# Create model instance
model = CNNPollutionClassifier(input_channels=1)

# Load saved weights
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))

# Set to evaluation mode (disables dropout, batch norm training)
model.eval()
```

---

## Changes from Original app.py

### Import Changes
```python
# BEFORE (TensorFlow)
import tensorflow as tf

# AFTER (PyTorch)
import torch
import torch.nn as nn
```

### Model Loading
```python
# BEFORE
model = tf.keras.models.load_model(MODEL_PATH)

# AFTER
model = CNNPollutionClassifier(input_channels=1)
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()
```

### Model File Path
```python
# BEFORE
MODEL_PATH = os.path.join(BASE_DIR, "pollution_dl_model.h5")

# AFTER
MODEL_PATH = os.path.join(BASE_DIR, "pollution_cnn_model.pth")
```

### Prediction Function
```python
# BEFORE (Keras)
prob = float(model.predict(scaled_features, verbose=0)[0][0])

# AFTER (PyTorch)
cnn_input = scaled_features.reshape(scaled_features.shape[0], scaled_features.shape[1], 1)
tensor_input = torch.FloatTensor(cnn_input).permute(0, 2, 1)
with torch.no_grad():
    prob_tensor = model(tensor_input)
    prob = float(prob_tensor.squeeze().cpu().numpy())
```

### Warm-up Function
```python
# BEFORE
model.predict(_dummy_scaled, verbose=0)

# AFTER
_dummy_reshaped = _dummy_scaled.reshape(_dummy_scaled.shape[0], _dummy_scaled.shape[1], 1)
_dummy_tensor = torch.FloatTensor(_dummy_reshaped).permute(0, 2, 1)
with torch.no_grad():
    model(_dummy_tensor)
```

---

## File Structure

```
pollution_dashboard/
├── app.py                          # Flask app (UPDATED - PyTorch)
├── cnn_model.py                    # Training script for CNN
├── deep_learning_model.py          # Old ANN training (can keep for reference)
├── create_dataset.py               # Dataset generation
├── pollution_dataset.csv           # Training data
├── pollution_cnn_model.pth         # PyTorch CNN model weights
├── pollution_scaler.pkl            # Feature scaler
├── cnn_confusion_matrix.png        # Model performance
├── cnn_training_history.png        # Training curves
├── requirements.txt                # Python dependencies (original)
├── requirements_pytorch.txt        # Python dependencies (PyTorch version)
└── templates/
    └── index.html                  # Frontend (unchanged)
```

---

## Troubleshooting

### Error: "Model not found at pollution_cnn_model.pth"
- Run `python cnn_model.py` to train the CNN and generate the model

### Error: "Scaler not found at pollution_scaler.pkl"
- Run `python cnn_model.py` to generate the scaler file

### HTTP 500 error when accessing /api/data
- Check Flask logs (app.log) for prediction errors
- Verify both `pollution_cnn_model.pth` and `pollution_scaler.pkl` exist
- The app falls back to demo data if ThingSpeak is unreachable

### Unicode encoding errors in logs
- These are non-critical and don't affect functionality
- They occur on Windows when logging emoji characters
- Can be ignored or redirect logs to a file

---

## Performance Metrics

**CNN Model Performance on Test Set:**
- Accuracy: 98.50%
- Precision: 91.30%
- Recall: 95.45%
- F1-Score: 93.33%

**Model Parameters:** 20,145 learnable parameters

**Training:** Converged in ~66 epochs with early stopping

---

## API Endpoints

### GET `/`
- Returns the dashboard HTML page
- No parameters needed

### GET `/api/data`
- Returns JSON with current sensor predictions
- Called automatically every 30 seconds by frontend
- Response:
```json
{
  "status": "Normal",
  "confidence": 93.54,
  "sensors": [
    {"name": "Dust", "value": 1000.0, "threshold": 3000, "exceeded": false},
    {"name": "NO2", "value": 80.0, "threshold": 150, "exceeded": false},
    {"name": "CO2", "value": 50.0, "threshold": 100, "exceeded": false},
    {"name": "CH4", "value": 200.0, "threshold": 300, "exceeded": false}
  ],
  "timestamp": "2026-04-06 20:22:40",
  "source": "thingspeak",
  "model_loaded": true,
  "model_type": "Deep Learning (1D CNN)"
}
```

---

## Configuration

### ThingSpeak Settings
Edit these in `app.py` to connect to your channel:

```python
THINGSPEAK_CHANNEL_ID = "3271363"         # Your channel ID
THINGSPEAK_READ_API_KEY = "ULW161C8U1H3LA5T"  # Your read API key
```

### Sensor Thresholds
Adjust alert thresholds in `app.py`:

```python
THRESHOLDS = {
    "Dust": 3000,  # µg/m³
    "NO2":  150,   # ppb
    "CO2":  100,   # ppm
    "CH4":  300,   # ppb
}
```

---

## Requirements File (PyTorch Version)

Create `requirements_pytorch.txt`:

```txt
flask>=3.1.0
requests>=2.31.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
joblib>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
torch>=2.0.0
torchvision>=0.15.0
torchaudio>=2.0.0
```

Install with:
```bash
.\.venv\Scripts\pip.exe install -r requirements_pytorch.txt
```

---

## Key Advantages of PyTorch CNN

1. **Better Feature Interactions**: 1D ConV captures relationships between adjacent sensors
2. **Excellent Performance**: 98.5% accuracy on test set
3. **Robust Inference**: Safe tensor operations with no gradient tracking
4. **Lightweight**: Only 20K parameters vs larger TensorFlow models
5. **Efficient**: Faster GPU utilization if available

---

## Support & Documentation

- **PyTorch Docs**: https://pytorch.org/docs/stable/index.html
- **Flask Docs**: https://flask.palletsprojects.com/
- **ThingSpeak API**: https://www.mathworks.com/help/thingspeak/

---

**Last Updated:** April 6, 2026  
**Status:** Production Ready ✅
