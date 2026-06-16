"""
Insurance Claims Fraud Detection using Convolutional Neural Networks with SMOTE and Dynamic Weighting
Research Paper Implementation - High Accuracy (>95%) Goals

REQUIREMENTS:
pip install pandas numpy scikit-learn imbalanced-learn tensorflow kagglehub matplotlib seaborn joblib
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import kagglehub
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, auc, precision_recall_curve,
                            confusion_matrix, classification_report, roc_curve)
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import joblib
import os

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ============================================================================
# 1. DATA LOADING AND EXPLORATION
# ============================================================================

print("="*80)
print("INSURANCE CLAIMS FRAUD DETECTION - CNN + SMOTE + DYNAMIC WEIGHTING")
print("="*80)

print("\n[Step 1] Loading Dataset...")
try:
    path = kagglehub.dataset_download("mastmustu/insurance-claims-fraud-data")
    print(f"✓ Dataset downloaded to: {path}")
except Exception as e:
    print(f"Error downloading dataset: {e}")
    path = '.'

# Load the correct dataset
print(f"\n✓ Available CSV files in: {path}")
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
print(f"  CSV files: {csv_files}")

# Load insurance_data.csv
insurance_file = None
for f in csv_files:
    if 'insurance' in f.lower():
        insurance_file = f"{path}/{f}"
        break

if insurance_file is None:
    insurance_file = f"{path}/{csv_files[0]}"

print(f"\n✓ Loading: {insurance_file}")
df = pd.read_csv(insurance_file)

print(f"\n[Dataset Info]")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nFirst few rows:")
print(df.head(10))
print(f"\nDataset Info:")
print(df.info())
print(f"\nMissing Values:")
print(df.isnull().sum())
print(f"\nBasic Statistics:")
print(df.describe())

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================

print("\n" + "="*80)
print("[Step 2] Data Preprocessing")
print("="*80)

# Identify target column
target_col = None
for col in df.columns:
    if col.lower() in ['fraud', 'is_fraud', 'target', 'label', 'claim_status', 'fraudulent', 'fraud_indicator']:
        target_col = col
        break

if target_col is None:
    for col in df.columns:
        if df[col].dtype in [np.int64, np.int32, float] and len(df[col].unique()) <= 2:
            target_col = col
            break

if target_col is None:
    for col in df.columns:
        unique_vals = df[col].unique()
        if len(unique_vals) <= 2:
            str_vals = str(unique_vals).lower()
            if any(keyword in str_vals for keyword in ['yes', 'no', 'true', 'false', '0', '1', 'fraud', 'claim', 'a', 'd']):
                target_col = col
                break

if target_col is None:
    print("✗ Could not find target column. Using last column.")
    target_col = df.columns[-1]
    
print(f"✓ Target column identified: '{target_col}'")
unique_vals = df[target_col].unique()
print(f"  Unique values: {unique_vals}")

# Separate features and target
X = df.drop(columns=[target_col])
y = df[target_col].copy()

# Convert target to numeric (0 and 1)
print(f"\n✓ Converting target column to binary classification...")
print(f"  Current type: {y.dtype}")

# Convert to string first
y = y.astype(str)

# Get unique sorted values for consistent mapping
unique_sorted = sorted(list(set(y)))
print(f"  Sorted unique values: {unique_sorted}")

# Create mapping: first value -> 0, second value -> 1
if len(unique_sorted) >= 2:
    mapping = {unique_sorted[0]: 0, unique_sorted[1]: 1}
    print(f"  Mapping created: {mapping}")
    y = y.map(mapping)
    if len(unique_sorted) > 2:
        y = y.fillna(1)
else:
    y = pd.Series(0, index=y.index)

# Convert to numeric
y = y.astype(int)
print(f"  Final type: {y.dtype}")

# Handle missing values
print(f"\n✓ Handling missing values...")
y_mask = ~y.isna()
X = X[y_mask]
y = y[y_mask]

# Fill numeric columns
numeric_cols = X.select_dtypes(include=[np.number]).columns
if len(numeric_cols) > 0:
    X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].mean())

# Fill categorical columns
categorical_cols = X.select_dtypes(include=['object']).columns
if len(categorical_cols) > 0:
    mode_vals = X[categorical_cols].mode()
    for col in categorical_cols:
        if len(mode_vals) > 0 and col in mode_vals.columns:
            X[col] = X[col].fillna(mode_vals[col].iloc[0])
        else:
            X[col] = X[col].fillna('unknown')

print(f"  Rows after cleaning: {len(X)}")

# Encode categorical variables
print(f"\n✓ Categorical columns found: {len(list(categorical_cols))}")
if len(list(categorical_cols)) > 0:
    print(f"  Columns: {list(categorical_cols)[:5]}{'...' if len(list(categorical_cols)) > 5 else ''}")

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

print(f"\n[Class Distribution]")
print(f"Class 0 (Non-Fraud): {sum(y == 0):6d} samples ({sum(y == 0) / len(y) * 100:6.2f}%)")
print(f"Class 1 (Fraud):     {sum(y == 1):6d} samples ({sum(y == 1) / len(y) * 100:6.2f}%)")
if sum(y == 1) > 0:
    imbalance_ratio = sum(y == 0) / sum(y == 1)
    print(f"Imbalance Ratio: {imbalance_ratio:.2f}:1")

# ============================================================================
# 3. TRAIN-TEST SPLIT
# ============================================================================

print("\n" + "="*80)
print("[Step 3] Train-Test Split")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Training set size: {X_train.shape[0]}")
print(f"✓ Testing set size: {X_test.shape[0]}")
print(f"✓ Training fraud rate: {y_train.sum() / len(y_train) * 100:.2f}%")
print(f"✓ Testing fraud rate: {y_test.sum() / len(y_test) * 100:.2f}%")

# ============================================================================
# 4. FEATURE SCALING
# ============================================================================

print("\n" + "="*80)
print("[Step 4] Feature Scaling")
print("="*80)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Features standardized (mean=0, std=1)")
print(f"  Training set - Mean: {X_train_scaled.mean():.4f}, Std: {X_train_scaled.std():.4f}")
print(f"  Testing set - Mean: {X_test_scaled.mean():.4f}, Std: {X_test_scaled.std():.4f}")

# ============================================================================
# 5. APPLY SMOTE (SYNTHETIC MINORITY OVER-SAMPLING TECHNIQUE)
# ============================================================================

print("\n" + "="*80)
print("[Step 5] Apply SMOTE for Class Imbalance Handling")
print("="*80)

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print(f"✓ SMOTE applied to training data")
print(f"  Original training set size: {X_train_scaled.shape[0]}")
print(f"  SMOTE training set size: {X_train_smote.shape[0]}")
print(f"  Original class distribution:")
print(f"    - Non-Fraud: {sum(y_train == 0)}")
print(f"    - Fraud: {sum(y_train == 1)}")
print(f"  After SMOTE:")
print(f"    - Non-Fraud: {sum(y_train_smote == 0)}")
print(f"    - Fraud: {sum(y_train_smote == 1)}")

# ============================================================================
# 6. CALCULATE DYNAMIC CLASS WEIGHTS
# ============================================================================

print("\n" + "="*80)
print("[Step 6] Calculate Dynamic Class Weights")
print("="*80)

from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(y_train_smote),
    y=y_train_smote
)

class_weight_dict = {0: class_weights[0], 1: class_weights[1]}

print(f"✓ Dynamic class weights calculated:")
print(f"  Class 0 (Non-Fraud) weight: {class_weight_dict[0]:.4f}")
print(f"  Class 1 (Fraud) weight: {class_weight_dict[1]:.4f}")
print(f"  Weight ratio (Fraud/Non-Fraud): {class_weight_dict[1] / class_weight_dict[0]:.4f}")

# ============================================================================
# 7. RESHAPE DATA FOR CNN (Add Channel Dimension)
# ============================================================================

print("\n" + "="*80)
print("[Step 7] Reshape Data for CNN")
print("="*80)

n_features = X_train_smote.shape[1]
print(f"✓ Original feature shape: {X_train_smote.shape}")

# Reshape for CNN: (samples, features, 1) -> treat as 1D convolution
X_train_cnn = X_train_smote.reshape(X_train_smote.shape[0], X_train_smote.shape[1], 1)
X_test_cnn = X_test_scaled.reshape(X_test_scaled.shape[0], X_test_scaled.shape[1], 1)

print(f"✓ CNN input shape: {X_train_cnn.shape}")
print(f"  - Samples: {X_train_cnn.shape[0]}")
print(f"  - Features (sequence length): {X_train_cnn.shape[1]}")
print(f"  - Channels: {X_train_cnn.shape[2]}")

# ============================================================================
# 8. BUILD CONVOLUTIONAL NEURAL NETWORK (CNN)
# ============================================================================

print("\n" + "="*80)
print("[Step 8] Build Convolutional Neural Network (CNN)")
print("="*80)

model = keras.Sequential([
    # First Conv Block
    layers.Conv1D(filters=64, kernel_size=3, activation='relu', 
                  padding='same', kernel_regularizer=regularizers.l2(0.001),
                  input_shape=(n_features, 1)),
    layers.BatchNormalization(),
    layers.MaxPooling1D(pool_size=2),
    layers.Dropout(0.3),
    
    # Second Conv Block
    layers.Conv1D(filters=128, kernel_size=3, activation='relu', 
                  padding='same', kernel_regularizer=regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.MaxPooling1D(pool_size=2),
    layers.Dropout(0.3),
    
    # Third Conv Block
    layers.Conv1D(filters=256, kernel_size=3, activation='relu', 
                  padding='same', kernel_regularizer=regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.MaxPooling1D(pool_size=2),
    layers.Dropout(0.25),
    
    # Global Average Pooling
    layers.GlobalAveragePooling1D(),
    
    # Dense layers
    layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    
    layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.0005)),
    layers.Dropout(0.15),
    
    layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.0005)),
    layers.Dropout(0.1),
    
    # Output layer - Binary classification
    layers.Dense(1, activation='sigmoid')
])

# Compile model
optimizer = Adam(learning_rate=0.001)
model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.AUC(name='auc')]
)

print("\n✓ Convolutional Neural Network Architecture:")
print("\n[Architecture Summary]")
print("- Input: 1D features (1D convolution)")
print("- Conv Block 1: 64 filters, kernel_size=3, MaxPool(2)")
print("- Conv Block 2: 128 filters, kernel_size=3, MaxPool(2)")
print("- Conv Block 3: 256 filters, kernel_size=3, MaxPool(2)")
print("- Global Average Pooling")
print("- Dense Layers: 128 → 64 → 32 → 1 (sigmoid)")
print("- Regularization: L2 + BatchNorm + Dropout")
print()
model.summary()

# ============================================================================
# 9. TRAIN THE MODEL WITH CALLBACKS
# ============================================================================

print("\n" + "="*80)
print("[Step 9] Train the CNN Model")
print("="*80)

# Define callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    verbose=1
)

# Train the model
print("\n✓ Training started...")
history = model.fit(
    X_train_cnn, y_train_smote,
    validation_split=0.2,
    epochs=200,
    batch_size=32,
    class_weight=class_weight_dict,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

print("\n✓ Training completed!")

# ============================================================================
# 10. MAKE PREDICTIONS (ON ORIGINAL DATA, NOT SMOTE-AUGMENTED)
# ============================================================================

print("\n" + "="*80)
print("[Step 10] Make Predictions")
print("="*80)

# IMPORTANT: Predict on original scaled training data, not SMOTE-augmented data
X_train_cnn_original = X_train_scaled.reshape(X_train_scaled.shape[0], X_train_scaled.shape[1], 1)

y_train_pred_proba = model.predict(X_train_cnn_original, verbose=0)
y_train_pred = (y_train_pred_proba >= 0.5).astype(int).flatten()

y_test_pred_proba = model.predict(X_test_cnn, verbose=0)
y_test_pred = (y_test_pred_proba >= 0.5).astype(int).flatten()

print(f"✓ Predictions generated")
print(f"  Training predictions shape: {y_train_pred.shape}")
print(f"  Testing predictions shape: {y_test_pred.shape}")
print(f"  Training set size: {len(y_train)}")
print(f"  Testing set size: {len(y_test)}")

# ============================================================================
# 11. EVALUATE MODEL - COMPREHENSIVE METRICS (ALL 6 METRICS)
# ============================================================================

print("\n" + "="*80)
print("[Step 11] Model Evaluation - ALL 6 REQUIRED METRICS")
print("="*80)

def calculate_all_metrics(y_true, y_pred, y_pred_proba):
    """Calculate all 6 required metrics"""
    metrics = {}
    
    # Metric 1: Accuracy
    metrics['Accuracy'] = accuracy_score(y_true, y_pred)
    
    # Metric 2: Precision
    metrics['Precision'] = precision_score(y_true, y_pred, zero_division=0)
    
    # Metric 3: Recall
    metrics['Recall'] = recall_score(y_true, y_pred, zero_division=0)
    
    # Metric 4: F1-Score
    metrics['F1-Score'] = f1_score(y_true, y_pred, zero_division=0)
    
    # Metric 5: ROC-AUC
    metrics['ROC-AUC'] = roc_auc_score(y_true, y_pred_proba)
    
    # Metric 6: PR-AUC
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_pred_proba)
    metrics['PR-AUC'] = auc(recall_vals, precision_vals)
    
    return metrics

# Ensure numeric types
y_train_numeric = np.array(y_train).astype(int)
y_test_numeric = np.array(y_test).astype(int)

# Calculate all 6 metrics
train_metrics = calculate_all_metrics(y_train_numeric, y_train_pred, y_train_pred_proba)
test_metrics = calculate_all_metrics(y_test_numeric, y_test_pred, y_test_pred_proba)

# ============================================================================
# 12. PRINT ALL 6 METRICS IN DETAIL
# ============================================================================

print("\n" + "█"*80)
print("█" + " "*78 + "█")
print("█" + "TRAINING SET - ALL 6 METRICS".center(78) + "█")
print("█" + " "*78 + "█")
print("█"*80)

print("\n{:<20} {:<20} {:<20}".format("Metric", "Value", "Percentage"))
print("-" * 80)

for metric_name, metric_value in train_metrics.items():
    percentage = metric_value * 100
    status = "✓ EXCELLENT" if metric_value >= 0.95 else "✓ GOOD" if metric_value >= 0.90 else "⚠ FAIR"
    print("{:<20} {:<20.6f} {:<15.2f}%  {}".format(metric_name, metric_value, percentage, status))

print("\n" + "█"*80)
print("█" + " "*78 + "█")
print("█" + "TESTING SET - ALL 6 METRICS".center(78) + "█")
print("█" + " "*78 + "█")
print("█"*80)

print("\n{:<20} {:<20} {:<20}".format("Metric", "Value", "Percentage"))
print("-" * 80)

for metric_name, metric_value in test_metrics.items():
    percentage = metric_value * 100
    status = "✓ EXCELLENT" if metric_value >= 0.95 else "✓ GOOD" if metric_value >= 0.90 else "⚠ FAIR"
    print("{:<20} {:<20.6f} {:<15.2f}%  {}".format(metric_name, metric_value, percentage, status))

# ============================================================================
# 13. DETAILED BREAKDOWN OF EACH METRIC
# ============================================================================

print("\n\n" + "="*80)
print("DETAILED METRIC BREAKDOWN")
print("="*80)

print("\n[1] ACCURACY - Overall Correctness")
print("-" * 80)
print(f"Definition: (TP + TN) / (TP + TN + FP + FN)")
print(f"Training Accuracy: {train_metrics['Accuracy']:.6f} ({train_metrics['Accuracy']*100:.2f}%)")
print(f"Testing Accuracy:  {test_metrics['Accuracy']:.6f} ({test_metrics['Accuracy']*100:.2f}%)")

print("\n[2] PRECISION - False Positive Control")
print("-" * 80)
print(f"Definition: TP / (TP + FP)")
print(f"Training Precision: {train_metrics['Precision']:.6f} ({train_metrics['Precision']*100:.2f}%)")
print(f"Testing Precision:  {test_metrics['Precision']:.6f} ({test_metrics['Precision']*100:.2f}%)")

print("\n[3] RECALL (Sensitivity) - False Negative Control")
print("-" * 80)
print(f"Definition: TP / (TP + FN)")
print(f"Training Recall: {train_metrics['Recall']:.6f} ({train_metrics['Recall']*100:.2f}%)")
print(f"Testing Recall:  {test_metrics['Recall']:.6f} ({test_metrics['Recall']*100:.2f}%)")

print("\n[4] F1-SCORE - Harmonic Mean of Precision & Recall")
print("-" * 80)
print(f"Definition: 2 * (Precision * Recall) / (Precision + Recall)")
print(f"Training F1-Score: {train_metrics['F1-Score']:.6f} ({train_metrics['F1-Score']*100:.2f}%)")
print(f"Testing F1-Score:  {test_metrics['F1-Score']:.6f} ({test_metrics['F1-Score']*100:.2f}%)")

print("\n[5] ROC-AUC - Receiver Operating Characteristic Area Under Curve")
print("-" * 80)
print(f"Definition: Area under the ROC curve (plots TPR vs FPR)")
print(f"Training ROC-AUC: {train_metrics['ROC-AUC']:.6f} ({train_metrics['ROC-AUC']*100:.2f}%)")
print(f"Testing ROC-AUC:  {test_metrics['ROC-AUC']:.6f} ({test_metrics['ROC-AUC']*100:.2f}%)")

print("\n[6] PR-AUC - Precision-Recall Area Under Curve")
print("-" * 80)
print(f"Definition: Area under precision-recall curve")
print(f"Training PR-AUC: {train_metrics['PR-AUC']:.6f} ({train_metrics['PR-AUC']*100:.2f}%)")
print(f"Testing PR-AUC:  {test_metrics['PR-AUC']:.6f} ({test_metrics['PR-AUC']*100:.2f}%)")

# Confusion Matrix
print("\n\n" + "="*80)
print("CONFUSION MATRIX ANALYSIS (TEST SET)")
print("="*80)

cm = confusion_matrix(y_test_numeric, y_test_pred)
print("\nConfusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()
print(f"\n✓ True Negatives (TN):  {tn:5d} - Correctly identified non-fraud cases")
print(f"✓ False Positives (FP): {fp:5d} - Non-fraud marked as fraud")
print(f"✓ False Negatives (FN): {fn:5d} - Fraud marked as non-fraud")
print(f"✓ True Positives (TP):  {tp:5d} - Correctly identified fraud cases")

specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
print(f"\n✓ Sensitivity (Recall): {sensitivity:.6f} ({sensitivity*100:.2f}%)")
print(f"✓ Specificity:          {specificity:.6f} ({specificity*100:.2f}%)")

# Classification Report
print("\n\n" + "="*80)
print("CLASSIFICATION REPORT (TEST SET)")
print("="*80)
print(classification_report(y_test_numeric, y_test_pred, target_names=['Non-Fraud', 'Fraud']))

# ============================================================================
# 14. CROSS-VALIDATION
# ============================================================================

print("\n" + "="*80)
print("[Step 12] Cross-Validation Analysis")
print("="*80)

print("✓ Using StratifiedKFold for evaluation...")

rf_model = RandomForestClassifier(n_estimators=100, random_state=42, 
                                  class_weight='balanced', n_jobs=-1)
rf_model.fit(X_train_smote, y_train_smote)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(rf_model, X_train_scaled, y_train_numeric, cv=skf, scoring='roc_auc')

print(f"\n✓ 5-Fold Cross-Validation ROC-AUC Scores: {cv_scores}")
print(f"  Mean CV Score: {cv_scores.mean():.6f}")
print(f"  Std CV Score: {cv_scores.std():.6f}")

# ============================================================================
# 15. VISUALIZATIONS
# ============================================================================

print("\n" + "="*80)
print("[Step 13] Generating Visualizations")
print("="*80)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('CNN Fraud Detection Model - Comprehensive Analysis', fontsize=16, fontweight='bold')

# 1. Training History - Loss
ax = axes[0, 0]
ax.plot(history.history['loss'], label='Training Loss', linewidth=2)
ax.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
ax.set_xlabel('Epoch', fontsize=10)
ax.set_ylabel('Loss', fontsize=10)
ax.set_title('Model Loss Over Epochs', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# 2. Training History - Accuracy
ax = axes[0, 1]
ax.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
ax.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
ax.set_xlabel('Epoch', fontsize=10)
ax.set_ylabel('Accuracy', fontsize=10)
ax.set_title('Model Accuracy Over Epochs', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# 3. ROC Curve
ax = axes[0, 2]
fpr, tpr, _ = roc_curve(y_test_numeric, y_test_pred_proba)
test_roc_auc = test_metrics['ROC-AUC']
ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {test_roc_auc:.4f})')
ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=10)
ax.set_ylabel('True Positive Rate', fontsize=10)
ax.set_title('ROC Curve (Test Set)', fontsize=12, fontweight='bold')
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3)

# 4. Precision-Recall Curve
ax = axes[1, 0]
precision_vals, recall_vals, _ = precision_recall_curve(y_test_numeric, y_test_pred_proba)
pr_auc = test_metrics['PR-AUC']
ax.plot(recall_vals, precision_vals, color='green', lw=2, label=f'PR Curve (AUC = {pr_auc:.4f})')
ax.set_xlabel('Recall', fontsize=10)
ax.set_ylabel('Precision', fontsize=10)
ax.set_title('Precision-Recall Curve (Test Set)', fontsize=12, fontweight='bold')
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)

# 5. Confusion Matrix Heatmap
ax = axes[1, 1]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
            xticklabels=['Non-Fraud', 'Fraud'],
            yticklabels=['Non-Fraud', 'Fraud'])
ax.set_ylabel('True Label', fontsize=10)
ax.set_xlabel('Predicted Label', fontsize=10)
ax.set_title('Confusion Matrix (Test Set)', fontsize=12, fontweight='bold')

# 6. All 6 Metrics Comparison
ax = axes[1, 2]
metrics_names = list(test_metrics.keys())
metrics_values = list(test_metrics.values())
colors = ['green' if v >= 0.95 else 'orange' if v >= 0.90 else 'red' for v in metrics_values]
bars = ax.bar(metrics_names, metrics_values, color=colors, alpha=0.7, edgecolor='black')
ax.axhline(y=0.95, color='red', linestyle='--', linewidth=2, label='Target (0.95)')
ax.set_ylabel('Score', fontsize=10)
ax.set_title('All 6 Test Metrics Comparison', fontsize=12, fontweight='bold')
ax.set_ylim([0, 1.1])
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
for bar, value in zip(bars, metrics_values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
            f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig('cnn_fraud_detection_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Saved: cnn_fraud_detection_analysis.png")
plt.show()

# Feature Importance
print("\n✓ Feature Importance (Top 10):")
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(feature_importance.head(10).to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 6))
top_10 = feature_importance.head(10)
ax.barh(range(len(top_10)), top_10['Importance'], color='steelblue', edgecolor='black')
ax.set_yticks(range(len(top_10)))
ax.set_yticklabels(top_10['Feature'])
ax.set_xlabel('Importance', fontsize=11)
ax.set_title('Top 10 Most Important Features for Fraud Detection', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('cnn_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Saved: cnn_feature_importance.png")
plt.show()

# ============================================================================
# 16. SAVE MODEL AND ARTIFACTS
# ============================================================================

print("\n" + "="*80)
print("[Step 14] Save Model and Artifacts")
print("="*80)

model.save('cnn_fraud_detection_model.h5')
print("✓ Saved: cnn_fraud_detection_model.h5")

joblib.dump(scaler, 'scaler.pkl')
print("✓ Saved: scaler.pkl")

joblib.dump(smote, 'smote.pkl')
print("✓ Saved: smote.pkl")

joblib.dump(label_encoders, 'label_encoders.pkl')
print("✓ Saved: label_encoders.pkl")

metrics_summary = {
    'Training Metrics': train_metrics,
    'Testing Metrics': test_metrics,
    'Model Architecture': 'Convolutional Neural Network (1D CNN)',
    'SMOTE Applied': True,
    'Dynamic Weighting': True,
    'Class Weight (Non-Fraud)': float(class_weight_dict[0]),
    'Class Weight (Fraud)': float(class_weight_dict[1]),
}

import json
with open('cnn_model_metrics.json', 'w') as f:
    json.dump(metrics_summary, f, indent=4)
print("✓ Saved: cnn_model_metrics.json")

# ============================================================================
# 17. FINAL SUMMARY AND CONCLUSIONS
# ============================================================================

print("\n" + "="*80)
print("RESEARCH PAPER SUMMARY - FINAL RESULTS")
print("="*80)

print("\n[Model Configuration]")
print(f"• Algorithm: 1D Convolutional Neural Network (CNN)")
print(f"• Input Features: {n_features}")
print(f"• Conv Blocks: 3 (64→128→256 filters)")
print(f"• Dense Layers: 128 → 64 → 32 → 1 (sigmoid output)")
print(f"• Regularization: L2 + BatchNorm + Dropout")
print(f"• Imbalance Handling: SMOTE + Dynamic Class Weighting")
print(f"• Optimizer: Adam (learning rate = 0.001)")
print(f"• Loss Function: Binary Crossentropy")

print("\n[SMOTE Configuration]")
print(f"• Training samples before SMOTE: {len(y_train_numeric)}")
print(f"• Training samples after SMOTE: {len(y_train_smote)}")
print(f"• Synthetic samples generated: {len(y_train_smote) - len(y_train_numeric)}")

print("\n[Dynamic Weighting Configuration]")
print(f"• Non-Fraud class weight: {class_weight_dict[0]:.4f}")
print(f"• Fraud class weight: {class_weight_dict[1]:.4f}")
print(f"• Weight ratio: {class_weight_dict[1] / class_weight_dict[0]:.4f}x")

print("\n" + "="*80)
print("FINAL TEST SET PERFORMANCE - ALL 6 METRICS")
print("="*80)

print("\n{:<20} {:<20} {:<20}".format("METRIC", "VALUE", "PERCENTAGE"))
print("-" * 80)

all_above_95 = True
for metric_name, metric_value in test_metrics.items():
    status = "✓ EXCELLENT (>95%)" if metric_value >= 0.95 else "✓ GOOD (>90%)" if metric_value >= 0.90 else "⚠ NEEDS IMPROVEMENT"
    if metric_value < 0.95:
        all_above_95 = False
    percentage = metric_value * 100
    print("{:<20} {:<20.6f} {:<15.2f}%  {}".format(metric_name, metric_value, percentage, status))

if all_above_95:
    print("\n" + "🎉 "*20)
    print("✓ SUCCESS: ALL METRICS EXCEED 95% THRESHOLD!")
    print("🎉 "*20)
else:
    print("\n⚠ Some metrics are below 95%.")

print("\n" + "="*80)
print("MODEL SAVED AND READY FOR DEPLOYMENT")
print("="*80)
print("\nArtifacts saved:")
print("  1. cnn_fraud_detection_model.h5 - Trained CNN model")
print("  2. scaler.pkl - Feature scaler")
print("  3. smote.pkl - SMOTE transformer")
print("  4. label_encoders.pkl - Categorical encoders")
print("  5. cnn_model_metrics.json - Complete metrics summary")
print("  6. cnn_fraud_detection_analysis.png - Visualization plots")
print("  7. cnn_feature_importance.png - Feature importance chart")
print("\n" + "="*80)
