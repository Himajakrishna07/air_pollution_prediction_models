"""
random_forest_model.py
======================
Trains a Random Forest classifier for 4-class pollution classification.

Dataset: pollution_dataset.csv
Features: Dust, NO2, CO2, CH4
Target: Pollution_Status (4 classes: Dust_pollution, NO2_pollution, CO2_pollution, CH4_pollution)

Pipeline:
  1. Load dataset
  2. Encode labels with LabelEncoder
  3. Print class distribution
  4. Train/test split (80/20, stratify)
  5. Train RandomForestClassifier
  6. Evaluate: accuracy, precision, recall, F1-score
  7. Generate 4x4 confusion matrix
  8. Save model and plots

Run: python random_forest_model.py
"""

import os
import logging
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "../dataset/pollution_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "../saved_models/pollution_rf_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "../dataset/pollution_scaler.pkl")  # Though RF doesn't need scaling, for consistency
RF_CM_PATH = os.path.join(BASE_DIR, "../confusion_matrices/rf_confusion_matrix.png")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at '{DATA_PATH}'.\n"
        "Please run 'python create_dataset.py' first."
    )

logger.info("Loading dataset from: %s", DATA_PATH)
df = pd.read_csv(DATA_PATH)
logger.info("Dataset shape: %s", df.shape)

FEATURES = ["Dust", "NO2", "CO2", "CH4"]
TARGET = "Pollution_Status"

X = df[FEATURES].values
y_raw = df[TARGET].values

# Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(y_raw)

print("Class distribution:")
print(df[TARGET].value_counts())
print("Classes:", encoder.classes_)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
logger.info("Training samples: %d | Test samples: %d", len(X_train), len(X_test))

# Train Random Forest
logger.info("Training RandomForestClassifier …")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42
)
model.fit(X_train, y_train)
logger.info("Training complete.")

# Predict
y_pred = model.predict(X_test)

# Evaluate
rf_accuracy = accuracy_score(y_test, y_pred)
rf_precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rf_recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
rf_f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print("\n" + "=" * 60)
print("  RANDOM FOREST – 4-CLASS POLLUTION CLASSIFICATION")
print("=" * 60)
print(f"  Accuracy  : {rf_accuracy * 100:.2f} %")
print(f"  Precision : {rf_precision * 100:.2f} %")
print(f"  Recall    : {rf_recall * 100:.2f} %")
print(f"  F1-Score  : {rf_f1 * 100:.2f} %")
print("=" * 60)
print("\nDetailed Classification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_,
))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(encoder.classes_)))
np.save(os.path.join(BASE_DIR, "../confusion_matrices/rf_confusion_matrix.npy"), cm)
class_names = encoder.classes_

plt.figure(figsize=(8, 7))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
)
plt.title("Random Forest")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(RF_CM_PATH, dpi=150)
plt.close()
logger.info("RF Confusion matrix saved → %s", RF_CM_PATH)

# Save model
joblib.dump(model, MODEL_PATH)
logger.info("Model saved → %s", MODEL_PATH)

print(f"\n✅ Model saved → {MODEL_PATH}")
print(f"✅ Confusion matrix → {RF_CM_PATH}")