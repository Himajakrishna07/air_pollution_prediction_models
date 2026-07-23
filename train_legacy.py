"""
train.py
=========
Trains a Random Forest classifier on the pollution dataset.

Steps:
  1. Load pollution_dataset.csv
  2. Split into train/test sets (80/20)
  3. Train RandomForestClassifier
  4. Print accuracy and classification report
  5. Plot & save confusion matrix
  6. Plot & save feature importance
  7. Save trained model as pollution_random_forest_model.pkl

Run AFTER create_dataset.py:
  python train.py
"""

import os
import logging
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# -------------------------------------------------
# Logging Setup
# -------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# -------------------------------------------------
# Absolute paths
# -------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "pollution_dataset.csv")
MODEL_PATH  = os.path.join(BASE_DIR, "pollution_random_forest_model.pkl")
CM_PATH     = os.path.join(BASE_DIR, "confusion_matrix.png")
FI_PATH     = os.path.join(BASE_DIR, "feature_importance.png")

# -------------------------------------------------
# 1. Load dataset
# -------------------------------------------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at '{DATA_PATH}'.\n"
        "Please run 'python create_dataset.py' first."
    )

logger.info("Loading dataset from: %s", DATA_PATH)
df = pd.read_csv(DATA_PATH)
logger.info("Dataset shape: %s", df.shape)

# Features and target
FEATURES = ["Dust", "NO2", "CO2", "CH4"]
TARGET   = "Pollution_Status"

X = df[FEATURES]
y = df[TARGET]

# -------------------------------------------------
# 2. Train / Test Split (80 % / 20 %)
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
logger.info("Training samples: %d | Test samples: %d", len(X_train), len(X_test))

# -------------------------------------------------
# 3. Train Random Forest
# -------------------------------------------------
logger.info("Training RandomForestClassifier …")
clf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,       # use all CPU cores
)
clf.fit(X_train, y_train)
logger.info("Training complete.")

# -------------------------------------------------
# 4. Evaluate
# -------------------------------------------------
y_pred   = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print(f"  MODEL ACCURACY : {accuracy * 100:.2f}%")
print("=" * 50)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -------------------------------------------------
# 5. Confusion Matrix
# -------------------------------------------------
labels = sorted(y.unique())
cm     = confusion_matrix(y_test, y_pred, labels=labels)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
)
plt.title("Confusion Matrix – Random Forest")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(CM_PATH, dpi=150)
plt.close()
logger.info("Confusion matrix saved → %s", CM_PATH)

# -------------------------------------------------
# 6. Feature Importance
# -------------------------------------------------
importances = clf.feature_importances_
fi_df = pd.DataFrame({"Feature": FEATURES, "Importance": importances})
fi_df = fi_df.sort_values("Importance", ascending=False)

plt.figure(figsize=(7, 4))
sns.barplot(data=fi_df, x="Importance", y="Feature", palette="viridis")
plt.title("Feature Importance – Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Sensor")
plt.tight_layout()
plt.savefig(FI_PATH, dpi=150)
plt.close()
logger.info("Feature importance chart saved → %s", FI_PATH)

print("\nFeature Importances:")
print(fi_df.to_string(index=False))

# -------------------------------------------------
# 7. Save model
# -------------------------------------------------
joblib.dump(clf, MODEL_PATH)
logger.info("Model saved → %s", MODEL_PATH)
print(f"\n✅ Model saved → {MODEL_PATH}")
print(f"✅ Confusion matrix → {CM_PATH}")
print(f"✅ Feature importance → {FI_PATH}")
