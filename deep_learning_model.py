"""
deep_learning_model.py
========================
Trains a Deep Learning Multi-Layer Perceptron (MLP) for 4-class pollution classification.

Dataset: pollution_dataset.csv
Features: Dust, NO2, CO2, CH4
Target: Pollution_Status (4 classes: Dust_pollution, NO2_pollution, CO2_pollution, CH4_pollution)

Pipeline:
  1. Load dataset
  2. Encode labels with LabelEncoder
  3. Print class distribution
  4. Train/test split (80/20, stratify)
  5. Feature scaling
  6. Build MLP with 4-class output
  7. Train with early stopping
  8. Evaluate: accuracy, precision, recall, F1-score
  9. Generate 4x4 confusion matrix
  10. Save model and scaler

Run: python deep_learning_model.py
"""

# ===========================================================
# 0. Imports
# ===========================================================
import os
import logging
import warnings
warnings.filterwarnings("ignore")   # suppress verbose TF / sklearn warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")               # non-interactive backend (safe for all OSes)
import matplotlib.pyplot as plt
import seaborn as sns

# --- scikit-learn ---
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# --- TensorFlow / Keras ---
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

# ===========================================================
# 1. Logging Setup
# ===========================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# Fix random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ===========================================================
# 2. Absolute Paths
# ===========================================================
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_PATH    = os.path.join(BASE_DIR, "../dataset/pollution_dataset.csv")
MODEL_PATH   = os.path.join(BASE_DIR, "../saved_models/pollution_dl_model.h5")
SCALER_PATH  = os.path.join(BASE_DIR, "../dataset/pollution_scaler.pkl")
DL_CM_PATH   = os.path.join(BASE_DIR, "../confusion_matrices/dl_confusion_matrix.png")
HISTORY_PATH = os.path.join(BASE_DIR, "../visualizations/dl_training_history.png")

# ===========================================================
# 3. Load Dataset
# ===========================================================
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at '{DATA_PATH}'.\n"
        "Please run 'python create_dataset.py' first."
    )

logger.info("Loading dataset from: %s", DATA_PATH)
df = pd.read_csv(DATA_PATH)
logger.info("Dataset shape: %s", df.shape)

# Feature columns and target
FEATURES = ["Dust", "NO2", "CO2", "CH4"]
TARGET   = "Pollution_Status"

X = df[FEATURES].values
y_raw = df[TARGET].values

# ===========================================================
# 4. Encode Labels
# ===========================================================
encoder = LabelEncoder()
y = encoder.fit_transform(y_raw)

print("Class distribution:")
print(df[TARGET].value_counts())
print("Classes:", encoder.classes_)

# ===========================================================
# 5. Train / Test Split  (80 % / 20 %)
# ===========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
logger.info("Training samples: %d | Test samples: %d", len(X_train), len(X_test))

# ===========================================================
# 6. Feature Scaling
# ===========================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

joblib.dump(scaler, SCALER_PATH)
logger.info("Scaler saved → %s", SCALER_PATH)

# ===========================================================
# 7. Build the MLP Neural Network
# ===========================================================
def build_mlp(input_dim: int) -> Sequential:
    """
    Creates a Multi-Layer Perceptron for 4-class classification:
      - Input layer
      - Hidden layers with ReLU, BatchNorm, Dropout
      - Output layer: 4 neurons, Softmax
    """
    model = Sequential(name="MLP_4Class_PollutionClassifier")
    # ---- Hidden Layer 0 ----
    model.add(Dense(128, activation="relu", input_dim=input_dim,
                    name="hidden_0"))
    model.add(BatchNormalization(name="batchnorm_0"))
    model.add(Dropout(0.3, name="dropout_0"))
    
    # ---- Hidden Layer 1 ----
    model.add(Dense(64, activation="relu", name="hidden_1"))
    model.add(BatchNormalization(name="batchnorm_1"))
    model.add(Dropout(0.3, name="dropout_1"))

    # ---- Hidden Layer 2 ----
    model.add(Dense(32, activation="relu", name="hidden_2"))
    model.add(BatchNormalization(name="batchnorm_2"))
    model.add(Dropout(0.2, name="dropout_2"))

    # ---- Output Layer ----
    model.add(Dense(4, activation="softmax", name="output"))

    # ---- Compile ----
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

model = build_mlp(input_dim=X_train_scaled.shape[1])
model.summary()

# ===========================================================
# 8. Train the Model
# ===========================================================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    filepath=MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

logger.info("Training MLP neural network …")
history = model.fit(
    X_train_scaled, y_train,
    epochs=150,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop, checkpoint],
    verbose=1
)
logger.info("Training complete.  Best model saved → %s", MODEL_PATH)

# ===========================================================
# 9. Evaluate on Test Set
# ===========================================================
best_model = tf.keras.models.load_model(MODEL_PATH)

y_prob = best_model.predict(X_test_scaled)
y_pred = np.argmax(y_prob, axis=1)

dl_accuracy  = accuracy_score(y_test, y_pred)
dl_precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
dl_recall    = recall_score(y_test, y_pred, average='weighted', zero_division=0)
dl_f1        = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print("\n" + "=" * 60)
print("  DEEP LEARNING (MLP) – 4-CLASS POLLUTION CLASSIFICATION")
print("=" * 60)
print(f"  Accuracy  : {dl_accuracy * 100:.2f} %")
print(f"  Precision : {dl_precision * 100:.2f} %")
print(f"  Recall    : {dl_recall * 100:.2f} %")
print(f"  F1-Score  : {dl_f1 * 100:.2f} %")
print("=" * 60)
print("\nDetailed Classification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_,
))

# ===========================================================
# 10. Confusion Matrix for DL
# ===========================================================
cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(encoder.classes_)))
np.save(os.path.join(BASE_DIR, "../confusion_matrices/ann_confusion_matrix.npy"), cm)
class_names = encoder.classes_

plt.figure(figsize=(8, 7))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names, yticklabels=class_names
)
plt.title("ANN")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(DL_CM_PATH, dpi=150)
plt.close()
logger.info("DL Confusion matrix saved → %s", DL_CM_PATH)

# ===========================================================
# 11. Training History Plot
# ===========================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Accuracy curve
axes[0].plot(history.history["accuracy"],     label="Train Acc",  linewidth=2)
axes[0].plot(history.history["val_accuracy"], label="Val Acc",    linewidth=2, linestyle="--")
axes[0].set_title("Model Accuracy Over Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss curve
axes[1].plot(history.history["loss"],     label="Train Loss",  linewidth=2)
axes[1].plot(history.history["val_loss"], label="Val Loss",    linewidth=2, linestyle="--")
axes[1].set_title("Model Loss Over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle("Deep Learning (MLP) Training History – 4-Class", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(HISTORY_PATH, dpi=150)
plt.close()
logger.info("Training history plot saved → %s", HISTORY_PATH)

# ===========================================================
# 12. Final Summary
# ===========================================================
print("=" * 60)
print("  OUTPUT FILES")
print("=" * 60)
print(f"  ✅ DL Model     → {MODEL_PATH}")
print(f"  ✅ Scaler       → {SCALER_PATH}")
print(f"  ✅ DL Conf Mat  → {DL_CM_PATH}")
print(f"  ✅ Train History → {HISTORY_PATH}")
print("=" * 60)
print("\n🚀  Next step: python app.py  →  open http://127.0.0.1:5000\n")
