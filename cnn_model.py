"""
cnn_model.py
=============
Trains a 4-class 1D CNN classifier on pollution status using PyTorch.

The dataset uses four pollution types:
  - Dust_pollution
  - NO2_pollution
  - CO2_pollution
  - CH4_pollution

The model uses CrossEntropyLoss and a 4-way output.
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

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

np.random.seed(42)
torch.manual_seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "../dataset/pollution_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "../saved_models/pollution_cnn_model.pth")
SCALER_PATH = os.path.join(BASE_DIR, "../dataset/pollution_scaler.pkl")
CNN_CM_PATH = os.path.join(BASE_DIR, "../confusion_matrices/cnn_confusion_matrix.png")
HISTORY_PATH = os.path.join(BASE_DIR, "../visualizations/cnn_training_history.png")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at '{DATA_PATH}'.\n"
        "Please run 'python create_dataset.py' first."
    )

logger.info("Loading dataset from: %s", DATA_PATH)
df = pd.read_csv(DATA_PATH)
logger.info("Dataset shape: %s", df.shape)

print("Unique labels:", df["Pollution_Status"].unique())
print(df["Pollution_Status"].value_counts())

FEATURES = ["Dust", "NO2", "CO2", "CH4"]
TARGET = "Pollution_Status"

label_enc = LabelEncoder()
y = label_enc.fit_transform(df[TARGET].values)

logger.info("Label mapping: %s", dict(zip(label_enc.classes_, label_enc.transform(label_enc.classes_))))
logger.info("Class distribution: %s", dict(df[TARGET].value_counts()))

X = df[FEATURES].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
logger.info("Training samples: %d | Test samples: %d", len(X_train), len(X_test))

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, SCALER_PATH)
logger.info("Scaler saved → %s", SCALER_PATH)

X_train_cnn = X_train_scaled.reshape(-1, 1, len(FEATURES))
X_test_cnn = X_test_scaled.reshape(-1, 1, len(FEATURES))
logger.info("Reshaped for CNN - Train: %s | Test: %s", X_train_cnn.shape, X_test_cnn.shape)

class CNNPollutionClassifier(nn.Module):
    def __init__(self, input_channels=1, num_classes=4):
        super(CNNPollutionClassifier, self).__init__()

        self.conv1 = nn.Conv1d(input_channels, 16, kernel_size=2, stride=1, padding=1)
        self.bn1 = nn.BatchNorm1d(16)
        self.dropout1 = nn.Dropout(0.3)

        self.conv2 = nn.Conv1d(16, 32, kernel_size=2, stride=1, padding=1)
        self.bn2 = nn.BatchNorm1d(32)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(0.3)

        self.flatten = nn.Flatten()
        # After Conv1d(1→16, kernel=2, stride=1, padding=1): [batch, 16, 5]
        # After Conv1d(16→32, kernel=2, stride=1, padding=1): [batch, 32, 6]
        # After MaxPool1d(kernel=2, stride=2): [batch, 32, 3]
        # After Flatten: [batch, 96]
        self.fc1 = nn.Linear(96, 64)  # Fixed: was Linear(64, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.dropout3 = nn.Dropout(0.4)

        self.fc2 = nn.Linear(64, 32)
        self.bn4 = nn.BatchNorm1d(32)
        self.dropout4 = nn.Dropout(0.3)

        self.fc3 = nn.Linear(32, num_classes)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.dropout1(x)

        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout2(x)

        x = self.flatten(x)
        x = torch.relu(self.bn3(self.fc1(x)))
        x = self.dropout3(x)

        x = torch.relu(self.bn4(self.fc2(x)))
        x = self.dropout4(x)

        return self.fc3(x)

model = CNNPollutionClassifier(input_channels=1, num_classes=len(label_enc.classes_))

print("CNN Model Architecture:")
print(model)
print(f"Input shape: {X_train_cnn.shape}")
print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")

X_train_tensor = torch.FloatTensor(X_train_cnn)
X_test_tensor = torch.FloatTensor(X_test_cnn)

y_train_tensor = torch.LongTensor(y_train)
y_test_tensor = torch.LongTensor(y_test)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

best_val_loss = float('inf')
patience = 15
patience_counter = 0
best_model_state = None

logger.info("Training 1D CNN neural network …")

num_epochs = 150
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

for epoch in range(num_epochs):
    model.train()
    epoch_train_loss = 0.0
    correct_train = 0
    total_train = 0

    for inputs, labels in train_loader:
        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        epoch_train_loss += loss.item()
        predicted = logits.argmax(dim=1)
        correct_train += (predicted == labels).sum().item()
        total_train += labels.size(0)

    model.eval()
    with torch.no_grad():
        val_logits = model(X_test_tensor)
        val_loss = criterion(val_logits, y_test_tensor)
        val_predicted = val_logits.argmax(dim=1)
        correct_val = (val_predicted == y_test_tensor).sum().item()
        total_val = y_test_tensor.size(0)

    train_losses.append(epoch_train_loss / len(train_loader))
    val_losses.append(val_loss.item())
    train_accuracies.append(correct_train / total_train)
    val_accuracies.append(correct_val / total_val)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_losses[-1]:.4f}, "
              f"Val Loss: {val_losses[-1]:.4f}, Train Acc: {train_accuracies[-1]:.4f}, "
              f"Val Acc: {val_accuracies[-1]:.4f}")

    if val_loss.item() < best_val_loss:
        best_val_loss = val_loss.item()
        patience_counter = 0
        best_model_state = model.state_dict()
        torch.save(best_model_state, MODEL_PATH)
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

logger.info("Training complete. Best model saved → %s", MODEL_PATH)

model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

with torch.no_grad():
    test_logits = model(X_test_tensor)
    y_prob = torch.softmax(test_logits, dim=1).cpu().numpy()

y_pred = np.argmax(y_prob, axis=1)

cnn_accuracy = accuracy_score(y_test, y_pred)
cnn_precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
cnn_recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
cnn_f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print("\n" + "=" * 60)
print("  MULTI-CLASS CNN POLLUTION STATUS RESULTS")
print("=" * 60)
print(f"  Accuracy  : {cnn_accuracy * 100:.2f} %")
print(f"  Precision : {cnn_precision * 100:.2f} %")
print(f"  Recall    : {cnn_recall * 100:.2f} %")
print(f"  F1-Score  : {cnn_f1 * 100:.2f} %")
print("=" * 60)
print("\nDetailed Classification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=label_enc.classes_,
))

labels_sorted = list(range(len(label_enc.classes_)))
cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
np.save(os.path.join(BASE_DIR, "../confusion_matrices/cnn_confusion_matrix.npy"), cm)
class_names = label_enc.classes_

plt.figure(figsize=(8, 7))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
)
plt.title("CNN")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(CNN_CM_PATH, dpi=150)
plt.close()
logger.info("CNN Confusion matrix saved → %s", CNN_CM_PATH)

print("\nPer-Class Accuracy:")
for class_name, correct_count, total_count in zip(class_names, np.diag(cm), cm.sum(axis=1)):
    print(f"  {class_name}: {correct_count / total_count * 100:.2f} %")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(train_accuracies, label="Train Acc", linewidth=2)
axes[0].plot(val_accuracies, label="Val Acc", linewidth=2, linestyle="--")
axes[0].set_title("Model Accuracy Over Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(train_losses, label="Train Loss", linewidth=2)
axes[1].plot(val_losses, label="Val Loss", linewidth=2, linestyle="--")
axes[1].set_title("Model Loss Over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle("Convolutional Neural Network (CNN) Training History", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(HISTORY_PATH, dpi=150)
plt.close()
logger.info("Training history plot saved → %s", HISTORY_PATH)

print("=" * 60)
print("  OUTPUT FILES")
print("=" * 60)
print(f"  ✅ CNN Model     → {MODEL_PATH}")
print(f"  ✅ Scaler        → {SCALER_PATH}")
print(f"  ✅ CNN Conf Mat  → {CNN_CM_PATH}")
print(f"  ✅ Train History → {HISTORY_PATH}")
print("=" * 60)
