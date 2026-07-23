"""
PYTORCH CNN FLASK APP - QUICK START GUIDE
==========================================

Run these commands to get started with the PyTorch CNN model in Flask.
"""

# ============================================================
# STEP 1: Install Required Packages (PyTorch + Dependencies)
# ============================================================

# Option A: Install individually
.\.venv\Scripts\pip.exe install torch torchvision torchaudio
.\.venv\Scripts\pip.exe install flask requests
.\.venv\Scripts\pip.exe install pandas numpy scikit-learn joblib
.\.venv\Scripts\pip.exe install matplotlib seaborn

# Option B: Install from requirements file (recommended)
.\.venv\Scripts\pip.exe install -r requirements_pytorch.txt

# Option C: Install all at once (copy-paste)
.\.venv\Scripts\pip.exe install torch torchvision torchaudio flask requests pandas numpy scikit-learn joblib matplotlib seaborn


# ============================================================
# STEP 2: Train the CNN Model (if not already done)
# ============================================================

# This generates:
#   - pollution_cnn_model.pth  (PyTorch model weights)
#   - pollution_scaler.pkl     (feature scaler)
#   - confusion matrices and training plots

.\.venv\Scripts\python.exe cnn_model.py


# ============================================================
# STEP 3: Run the Flask App
# ============================================================

.\.venv\Scripts\python.exe app.py

# Open browser to: http://127.0.0.1:5000


# ============================================================
# OPTIONAL: Run Tests
# ============================================================

# Test that PyTorch integration works
.\.venv\Scripts\python.exe test_pytorch_app.py


# ============================================================
# OPTIONAL: View Logs
# ============================================================

# Real-time logs:
type app.log

# Or tail logs (if using PowerShell):
Get-Content app.log -Tail 50 -Wait


# ============================================================
# TROUBLESHOOTING
# ============================================================

# If torch installation fails, try:
.\.venv\Scripts\pip.exe install --upgrade pip
.\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cpu

# If you want GPU support (CUDA):
.\.venv\Scripts\pip.exe install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Verify PyTorch installation:
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__)"

# Verify Flask installation:
.\.venv\Scripts\python.exe -c "import flask; print(flask.__version__)"


# ============================================================
# PROJECT STRUCTURE
# ============================================================

pollution_dashboard/
├── app.py                      # Flask app (UPDATED - PyTorch CNN)
├── cnn_model.py               # Training script for PyTorch CNN
├── deep_learning_model.py     # Original TensorFlow ANN training
├── create_dataset.py          # Dataset generation
│
├── pollution_dataset.csv      # Training data
├── pollution_cnn_model.pth    # PyTorch CNN model weights
├── pollution_scaler.pkl       # StandardScaler
│
├── requirements.txt           # Original TensorFlow dependencies
├── requirements_pytorch.txt   # PyTorch dependencies (NEW)
│
├── cnn_confusion_matrix.png   # Model performance visualization
├── cnn_training_history.png   # Training curves
│
├── app.log                    # Flask log file (created at runtime)
│
└── templates/
    └── index.html             # Dashboard frontend (unchanged)


# ============================================================
# KEY DIFFERENCES: ANN vs CNN
# ============================================================

ANN (Original):
  - Model file: pollution_dl_model.h5 (TensorFlow/Keras)
  - Framework: TensorFlow/Keras
  - Architecture: Fully connected dense layers
  - Accuracy: Good, but less feature interaction awareness
  - Command: python deep_learning_model.py

CNN (New):
  - Model file: pollution_cnn_model.pth (PyTorch)
  - Framework: PyTorch
  - Architecture: 1D Convolutional layers + dense layers
  - Accuracy: 98.50% - Better feature interactions
  - Command: python cnn_model.py


# ============================================================
# FEATURE MAPPING (ThingSpeak)
# ============================================================

field1 → Dust (µg/m³)
field2 → NO2 (ppb)
field3 → CO2 (ppm)
field4 → CH4 (ppb)

Thresholds:
  Dust: 3000 µg/m³ (alert threshold)
  NO2: 150 ppb
  CO2: 100 ppm
  CH4: 300 ppb


# ============================================================
# FLASK API ENDPOINTS
# ============================================================

GET /                       → Dashboard HTML page
GET /api/data              → JSON API (sensor data + predictions)
                            Called automatically every 30 seconds

Response example:
{
  "status": "Normal",
  "confidence": 93.54,
  "sensors": [...],
  "timestamp": "2026-04-06 20:22:40",
  "source": "thingspeak",
  "model_loaded": true,
  "model_type": "Deep Learning (1D CNN)"
}


# ============================================================
# CNN MODEL SPECS
# ============================================================

Input: 4 sensor features [Dust, NO2, CO2, CH4]
Input shape: (batch_size, 1, 4) for PyTorch

Architecture:
  Conv1D(16 filters) → BatchNorm → Dropout
  Conv1D(32 filters) → BatchNorm → Dropout
  Conv1D(64 filters) → BatchNorm → MaxPool → Dropout
  Dense(64) → BatchNorm → Dropout
  Dense(32) → BatchNorm → Dropout
  Dense(1) → Sigmoid

Output: Binary classification [Normal, Abnormal]
Total parameters: 20,145

Performance:
  Accuracy: 98.50%
  Precision: 91.30%
  Recall: 95.45%
  F1-Score: 93.33%


# ============================================================
# NOTES
# ============================================================

1. Model uses torch.no_grad() for inference (no gradients computed)
2. Warm-up runs in background thread at startup for faster first request
3. Falls back to demo data if ThingSpeak API is unreachable  
4. Falls back to rule-based prediction if model fails to load
5. HTML frontend is unchanged - compatible with both ANN and CNN
6. Scaler (pollution_scaler.pkl) is compatible with both models
7. All dependencies already installed in existing virtual environment


# ============================================================
# QUICK TEST
# ============================================================

# After installing, verify everything works:

.\.venv\Scripts\python.exe -c ^
"import app; ^
print('Model:', 'Loaded' if app.model else 'Failed'); ^
print('Scaler:', 'Loaded' if app.scaler else 'Failed'); ^
status, conf = app.predict_status(1000, 80, 50, 200); ^
print(f'Prediction: {status}, Confidence: {conf}%')"

# Expected output:
# Model: Loaded
# Scaler: Loaded
# Prediction: Normal, Confidence: 93.54%


"""
For detailed documentation, see PYTORCH_INTEGRATION_GUIDE.md
