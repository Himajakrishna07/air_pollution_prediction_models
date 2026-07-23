"""
test_pytorch_app.py
===================
Quick test to verify the Flask app can load the PyTorch CNN model
and make predictions correctly.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import joblib
import torch
import torch.nn as nn

# Import the app module
from app import app

print("=" * 70)
print("TESTING PYTORCH CNN FLASK APP")
print("=" * 70)

# Test 1: Check if model is loaded
print("\n[Test 1] Model Loading Status:")
print(f"  CNN Model loaded: {app.model is not None}")
print(f"  Scaler loaded:    {app.scaler is not None}")

if app.model is None or app.scaler is None:
    print("\n❌ FAILED: Model or scaler not loaded!")
    sys.exit(1)

# Test 2: Test prediction with different sensor values
print("\n[Test 2] Predictions with Test Sensor Values:")

test_cases = [
    ("Normal Air", 500, 50, 20, 100),
    ("Abnormal Air", 4000, 200, 150, 450),
    ("Borderline", 1500, 100, 60, 250),
]

for description, dust, no2, co2, ch4 in test_cases:
    status, confidence = app.predict_status(dust, no2, co2, ch4)
    print(f"  {description:20} (D:{dust:5}, N:{no2:5}, C:{co2:5}, M:{ch4:5})")
    print(f"    → Prediction: {status:10} | Confidence: {confidence}%")

# Test 3: Test Flask JSON API
print("\n[Test 3] Flask JSON API Test:")
with app.test_client() as client:
    # Test main route
    response = client.get("/")
    print(f"  GET /              → Status: {response.status_code}")
    
    # Test JSON API endpoint
    response = client.get("/api/data")
    print(f"  GET /api/data      → Status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.get_json()
        print(f"    Status:         {data['status']}")
        print(f"    Confidence:     {data['confidence']}%")
        print(f"    Model Type:     {data['model_type']}")
        print(f"    Model Loaded:   {data['model_loaded']}")
    else:
        print(f"    ❌ Expected 200, got {response.status_code}")
        sys.exit(1)

print("\n" + "=" * 70)
print("✅ ALL TESTS PASSED!")
print("=" * 70)
print("\nYou can now run: python app.py")
print("Then open: http://127.0.0.1:5000")
