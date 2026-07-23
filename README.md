# Pollution Classification Dashboard

A comprehensive machine learning project implementing multiple classification models (Decision Tree, Random Forest, ANN, and CNN) for air pollution status prediction.

## Project Structure

```
pollution_dashboard/
│
├── dataset/                          # Dataset and preprocessing
│   ├── create_dataset.py             # Generate synthetic pollution dataset
│   ├── pollution_dataset.csv         # Training dataset (1000 rows)
│   └── pollution_scaler.pkl          # Feature scaling for ANN/CNN
│
├── models/                           # Model training scripts
│   ├── decision_tree_model.py        # Decision Tree classifier (4-class)
│   ├── random_forest_model.py        # Random Forest classifier (200 trees)
│   ├── deep_learning_model.py        # ANN/MLP with Keras (128-64-32 layers)
│   └── cnn_model.py                  # CNN with PyTorch (1D convolutional)
│
├── saved_models/                     # Trained model files
│   ├── pollution_dt_model.pkl        # Decision Tree model
│   ├── pollution_rf_model.pkl        # Random Forest model
│   ├── pollution_dl_model.h5         # ANN/MLP model (Keras)
│   └── pollution_cnn_model.pth       # CNN model (PyTorch)
│
├── confusion_matrices/               # Evaluation matrices and visualizations
│   ├── dt_confusion_matrix.npy       # DT confusion matrix (4×4)
│   ├── rf_confusion_matrix.npy       # RF confusion matrix (4×4)
│   ├── ann_confusion_matrix.npy      # ANN confusion matrix (4×4)
│   ├── cnn_confusion_matrix.npy      # CNN confusion matrix (4×4)
│   ├── dt_confusion_matrix.png       # DT heatmap visualization
│   ├── rf_confusion_matrix.png       # RF heatmap visualization
│   ├── dl_confusion_matrix.png       # ANN heatmap visualization
│   └── cnn_confusion_matrix.png      # CNN heatmap visualization
│
├── visualizations/                   # Output charts and plots
│   ├── model_comparison_chart.png    # Grouped bar chart (all metrics, all models)
│   ├── all_models_comparison_chart.png
│   ├── feature_importance.png        # Random Forest feature importance
│   ├── cnn_training_history.png      # CNN loss/accuracy curves
│   └── dl_training_history.png       # ANN loss/accuracy curves
│
├── comparison/                       # Model comparison analysis
│   └── model_comparison.py           # Compare metrics across all models
│
├── app/                              # Flask web application
│   ├── app.py                        # Flask server (port 5000)
│   └── templates/
│       └── index.html                # Web interface for predictions
│
├── docs/                             # Documentation
│   ├── MULTI_MODEL_IMPLEMENTATION.md # Model implementation details
│   ├── DEPLOYMENT_SUMMARY.md         # Deployment guide
│   ├── PYTORCH_INTEGRATION_GUIDE.md  # PyTorch setup instructions
│   ├── QUICK_START_PYTORCH.md        # Quick start guide
│   └── VERIFICATION_COMPLETE.md      # Verification checklist
│
├── tests/                            # Test scripts
│   ├── test_api.py                   # Test API endpoints
│   └── test_pytorch_app.py           # Test PyTorch CNN integration
│
├── config/                           # Configuration and dependencies
│   ├── requirements.txt              # TensorFlow/scikit-learn dependencies
│   └── requirements_pytorch.txt      # PyTorch dependencies
│
└── README.md                          # This file
```

## Pollution Classes

The model classifies air pollution into 4 categories:
- **Dust_pollution**: Dust levels ≥ 3000 ppm
- **NO2_pollution**: NO₂ levels ≥ 150 ppb
- **CO2_pollution**: CO₂ levels ≥ 100 ppm
- **CH4_pollution**: CH₄ levels ≥ 300 ppm

## Quick Start

### 1. Install Dependencies

```bash
# For scikit-learn and TensorFlow models
pip install -r config/requirements.txt

# For PyTorch CNN model
pip install -r config/requirements_pytorch.txt
```

### 2. Generate Dataset

```bash
python dataset/create_dataset.py
```

### 3. Train All Models

```bash
# Decision Tree
python models/decision_tree_model.py

# Random Forest
python models/random_forest_model.py

# ANN (Deep Learning)
python models/deep_learning_model.py

# CNN (PyTorch)
python models/cnn_model.py
```

### 4. Compare Model Performance

```bash
python comparison/model_comparison.py
```

Output: `visualizations/model_comparison_chart.png` with metrics for all 4 models.

### 5. Run Web Application

```bash
python app/app.py
```

Then open: **http://127.0.0.1:5000**

## Model Specifications

### Decision Tree
- **Criterion**: Gini
- **Max Depth**: 6
- **Output**: 4-class predictions

### Random Forest
- **Estimators**: 200 trees
- **Max Depth**: None (unlimited)
- **Output**: 4-class predictions with confidence scores

### ANN (Multi-Layer Perceptron)
- **Architecture**: 128 → 64 → 32 → 4 neurons
- **Activation**: ReLU (hidden), Softmax (output)
- **Loss**: Sparse Categorical Crossentropy
- **Dropout**: 0.2-0.3 for regularization
- **Optimizer**: Adam (lr=0.001)
- **Batch Size**: 32, Epochs: 150 (with early stopping)

### CNN (1D Convolutional)
- **Architecture**:
  - Conv1D(1 → 16, kernel=2) + BatchNorm + Dropout(0.3)
  - Conv1D(16 → 32, kernel=2) + BatchNorm + Dropout(0.3)
  - Conv1D(32 → 64, kernel=2) + BatchNorm + MaxPool(2)
  - Dense: 192 → 64 → 32 → 4 neurons
- **Loss**: Cross-Entropy Loss
- **Optimizer**: Adam (lr=0.001)
- **Framework**: PyTorch

## Metrics

All models are evaluated on:
- **Accuracy**: Overall correctness
- **Precision**: True positive / (true positive + false positive) — macro average
- **Recall**: True positive / (true positive + false negative) — macro average
- **F1-score**: Harmonic mean of precision and recall — macro average

Confusion matrices are saved as `.npy` files for reproducibility.

## Testing

```bash
# Test API endpoints
python tests/test_api.py

# Test PyTorch CNN integration
python tests/test_pytorch_app.py
```

## Feature Inputs

The model expects 4 sensor measurements:
- **Dust**: Particulate matter concentration (ppm)
- **NO₂**: Nitrogen dioxide concentration (ppb)
- **CO₂**: Carbon dioxide concentration (ppm)
- **CH₄**: Methane concentration (ppm)

## Output Files

- `.npy` files: Serialized confusion matrices (for comparison)
- `.png` files: Heatmap visualizations and training history plots
- `.pkl` files: Scikit-learn/joblib model persistence
- `.h5` files: Keras model persistence
- `.pth` files: PyTorch model persistence

## Notes

- All models use **stratified train/test split** (80/20) for balanced class representation
- Features are **standardized** using StandardScaler for ANN/CNN
- Decision Tree and Random Forest don't require feature scaling
- CNN includes feature reshaping for 1D convolution input
- Early stopping is applied to ANN to prevent overfitting

## Author

Final Year ML/DL Project

## License

Open source for educational and research purposes.
