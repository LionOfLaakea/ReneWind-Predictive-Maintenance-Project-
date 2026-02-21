"""
ReneWind Predictive Maintenance - Deep Learning Models
Predicts wind turbine failures using neural networks with business-optimized cost function.
Author: Jeremy Gracey
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, auc, f1_score
)
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import SGD, Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION & CONSTANTS
# ============================================================================

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# Business cost structure (in dollars)
COST_TP = 10      # Cost of repair (true positive)
COST_FP = 1       # Cost of unnecessary inspection (false positive)
COST_FN = 100     # Cost of emergency replacement (false negative)
COST_TN = 0       # No cost for correct no-failure prediction

# Paths
TRAIN_PATH = 'Train.csv'
TEST_PATH = 'Test.csv'
OUTPUT_DIR = 'outputs'

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================================
# DATA LOADING & QUALITY CHECKS
# ============================================================================

def load_data(train_path, test_path):
    """Load training and test datasets with quality checks."""
    print("Loading data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print(f"Training set shape: {train_df.shape}")
    print(f"Test set shape: {test_df.shape}")

    # Data quality checks
    print("\n--- Data Quality Checks ---")
    print(f"Training set missing values:\n{train_df.isnull().sum().sum()}")
    print(f"Test set missing values:\n{test_df.isnull().sum().sum()}")

    print(f"Training set duplicates: {train_df.duplicated().sum()}")
    print(f"Test set duplicates: {test_df.duplicated().sum()}")

    return train_df, test_df


def prepare_features_target(df):
    """Extract features (V1-V40) and target variable."""
    feature_cols = [f'V{i}' for i in range(1, 41)]
    X = df[feature_cols].values
    y = df['Target'].values if 'Target' in df.columns else None
    return X, y, feature_cols


# ============================================================================
# EXPLORATORY DATA ANALYSIS
# ============================================================================

def exploratory_data_analysis(train_df):
    """Comprehensive EDA of the training dataset."""
    print("\n" + "="*70)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*70)

    # Target distribution
    target_counts = train_df['Target'].value_counts()
    target_pct = train_df['Target'].value_counts(normalize=True) * 100

    print(f"\nTarget Distribution:")
    print(f"No Failure (0): {target_counts[0]} ({target_pct[0]:.2f}%)")
    print(f"Failure (1): {target_counts[1]} ({target_pct[1]:.2f}%)")
    print(f"Class Imbalance Ratio: {target_counts[0]/target_counts[1]:.2f}:1")

    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Pie chart
    colors = ['#2ecc71', '#e74c3c']
    axes[0, 0].pie(target_counts, labels=['No Failure', 'Failure'], autopct='%1.1f%%',
                    colors=colors, startangle=90)
    axes[0, 0].set_title('Target Distribution (Pie Chart)', fontsize=12, fontweight='bold')

    # Bar chart
    axes[0, 1].bar(['No Failure', 'Failure'], target_counts, color=colors)
    axes[0, 1].set_title('Target Distribution (Bar Chart)', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Count')
    for i, v in enumerate(target_counts):
        axes[0, 1].text(i, v + 100, str(v), ha='center', fontweight='bold')

    # Feature distributions (sample)
    feature_cols = [f'V{i}' for i in range(1, 41)]
    axes[1, 0].hist(train_df['V1'], bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    axes[1, 0].set_title('Distribution of Feature V1 (Sample)', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Value')
    axes[1, 0].set_ylabel('Frequency')

    # Correlation with target
    correlations = train_df[feature_cols + ['Target']].corr()['Target'].drop('Target').sort_values()
    top_features = pd.concat([correlations.head(5), correlations.tail(5)])
    axes[1, 1].barh(range(len(top_features)), top_features.values, color='coral', edgecolor='black')
    axes[1, 1].set_yticks(range(len(top_features)))
    axes[1, 1].set_yticklabels(top_features.index)
    axes[1, 1].set_title('Top 10 Features Correlated with Target', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Correlation Coefficient')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/01_EDA_Overview.png', dpi=300, bbox_inches='tight')
    print(f"\nSaved: {OUTPUT_DIR}/01_EDA_Overview.png")
    plt.close()

    # Correlation heatmap
    correlation_matrix = train_df[feature_cols + ['Target']].corr()
    plt.figure(figsize=(16, 14))
    sns.heatmap(correlation_matrix, cmap='coolwarm', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/02_Correlation_Heatmap.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {OUTPUT_DIR}/02_Correlation_Heatmap.png")
    plt.close()


# ============================================================================
# COST FUNCTION & EVALUATION METRICS
# ============================================================================

def calculate_cost(y_true, y_pred_binary):
    """
    Calculate business cost based on confusion matrix.

    Parameters:
    -----------
    y_true : array-like
        True labels (0 or 1)
    y_pred_binary : array-like
        Predicted labels (0 or 1) after thresholding

    Returns:
    --------
    total_cost : float
        Total business cost
    cost_breakdown : dict
        Breakdown of costs by prediction type
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()

    cost_breakdown = {
        'TP_cost': tp * COST_TP,
        'FP_cost': fp * COST_FP,
        'FN_cost': fn * COST_FN,
        'TN_cost': tn * COST_TN
    }

    total_cost = sum(cost_breakdown.values())

    return total_cost, cost_breakdown, (tn, fp, fn, tp)


def calculate_f2_score(y_true, y_pred_binary):
    """
    Calculate F2-score (emphasis on recall).
    F2 = 5 * (precision * recall) / (4 * precision + recall)
    """
    from sklearn.metrics import precision_score, recall_score

    precision = precision_score(y_true, y_pred_binary, zero_division=0)
    recall = recall_score(y_true, y_pred_binary, zero_division=0)

    if precision + recall == 0:
        return 0

    f2 = 5 * (precision * recall) / (4 * precision + recall)
    return f2


def evaluate_model(model, X_val, y_val, X_test, y_test, threshold=0.5, model_name="Model"):
    """
    Comprehensive evaluation of a trained model.

    Parameters:
    -----------
    model : keras.Model
        Trained neural network model
    X_val : array-like
        Validation features
    y_val : array-like
        Validation labels
    X_test : array-like
        Test features
    y_test : array-like
        Test labels
    threshold : float
        Decision threshold for binary classification
    model_name : str
        Name of the model for reporting

    Returns:
    --------
    results : dict
        Dictionary containing all evaluation metrics
    """
    # Predictions
    y_val_pred_prob = model.predict(X_val, verbose=0).flatten()
    y_test_pred_prob = model.predict(X_test, verbose=0).flatten()

    y_val_pred = (y_val_pred_prob >= threshold).astype(int)
    y_test_pred = (y_test_pred_prob >= threshold).astype(int)

    # Validation metrics
    val_cost, val_cost_breakdown, val_cm = calculate_cost(y_val, y_val_pred)
    val_recall = np.sum((y_val == 1) & (y_val_pred == 1)) / np.sum(y_val == 1) if np.sum(y_val == 1) > 0 else 0
    val_f2 = calculate_f2_score(y_val, y_val_pred)
    val_roc_auc = roc_auc_score(y_val, y_val_pred_prob)

    # Test metrics
    test_cost, test_cost_breakdown, test_cm = calculate_cost(y_test, y_test_pred)
    test_recall = np.sum((y_test == 1) & (y_test_pred == 1)) / np.sum(y_test == 1) if np.sum(y_test == 1) > 0 else 0
    test_f2 = calculate_f2_score(y_test, y_test_pred)
    test_roc_auc = roc_auc_score(y_test, y_test_pred_prob)

    results = {
        'model_name': model_name,
        'threshold': threshold,
        'val_cost': val_cost,
        'val_recall': val_recall,
        'val_f2': val_f2,
        'val_roc_auc': val_roc_auc,
        'test_cost': test_cost,
        'test_recall': test_recall,
        'test_f2': test_f2,
        'test_roc_auc': test_roc_auc,
        'test_cm': test_cm,
        'y_test_pred_prob': y_test_pred_prob,
        'y_test_pred': y_test_pred,
        'test_cost_breakdown': test_cost_breakdown
    }

    return results


# ============================================================================
# DATA PREPARATION
# ============================================================================

def prepare_data(train_df, test_df, apply_smote=False):
    """
    Prepare data: split, scale, and optionally apply SMOTE.

    Parameters:
    -----------
    train_df : pd.DataFrame
        Training dataframe
    test_df : pd.DataFrame
        Test dataframe
    apply_smote : bool
        Whether to apply SMOTE oversampling

    Returns:
    --------
    X_train, X_val, X_test, y_train, y_val, y_test : arrays
        Prepared data splits
    scaler : StandardScaler
        Fitted scaler for reference
    """
    # Extract features and target
    X_train, y_train, feature_cols = prepare_features_target(train_df)
    X_test, y_test, _ = prepare_features_target(test_df)

    # Train-validation split (80/20, stratified)
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE,
        stratify=y_train
    )

    # Standardization (fit on training data only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_split)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # SMOTE oversampling (if requested)
    if apply_smote:
        print(f"Applying SMOTE with k_neighbors=5...")
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
        X_train_scaled, y_train_split = smote.fit_resample(X_train_scaled, y_train_split)

        target_counts_after = pd.Series(y_train_split).value_counts()
        print(f"After SMOTE - Class 0: {target_counts_after[0]}, Class 1: {target_counts_after[1]}")

    return X_train_scaled, X_val_scaled, X_test_scaled, y_train_split, y_val, y_test, scaler


# ============================================================================
# CLASS WEIGHT COMPUTATION
# ============================================================================

def compute_class_weights(y_train):
    """Compute class weights to handle imbalance (for non-SMOTE models)."""
    from sklearn.utils.class_weight import compute_class_weight

    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )

    class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
    print(f"Class weights: {class_weight_dict}")

    return class_weight_dict


# ============================================================================
# MODEL ARCHITECTURES
# ============================================================================

def build_model_0():
    """
    Model 0: Simple baseline model
    Architecture: Dense(64, relu) -> Dense(1, sigmoid)
    Optimizer: SGD
    """
    model = Sequential([
        Dense(64, activation='relu', input_shape=(40,)),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=SGD(learning_rate=0.01), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_model_1():
    """
    Model 1: Deeper network with dropout
    Architecture: Dense(128, relu) -> Dropout(0.3) -> Dense(64, relu) -> Dropout(0.2) -> Dense(1, sigmoid)
    Optimizer: Adam
    """
    model = Sequential([
        Dense(128, activation='relu', input_shape=(40,)),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_model_2():
    """
    Model 2: 3-layer network with BatchNormalization and Dropout
    Architecture: Dense(256, relu) -> BatchNorm -> Dropout(0.3) -> Dense(128, relu)
                  -> BatchNorm -> Dropout(0.2) -> Dense(64, relu) -> Dense(1, sigmoid)
    Optimizer: Adam with ReduceLROnPlateau
    """
    model = Sequential([
        Dense(256, activation='relu', input_shape=(40,)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_model_3():
    """
    Model 3: Same architecture as Model 2 (trained on SMOTE-balanced data)
    This model trains on SMOTE-augmented data to handle class imbalance
    """
    return build_model_2()


def build_model_4():
    """
    Model 4: L2 Regularization
    Architecture: Dense(128, relu, l2=0.001) -> Dense(64, relu, l2=0.001)
                  -> Dense(32, relu, l2=0.001) -> Dense(1, sigmoid)
    Optimizer: Adam
    """
    model = Sequential([
        Dense(128, activation='relu', input_shape=(40,), kernel_regularizer=keras.regularizers.l2(0.001)),
        Dense(64, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
        Dense(32, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_model_5():
    """
    Model 5: Wide network with high dropout
    Architecture: Dense(512, relu) -> Dropout(0.5) -> Dense(256, relu) -> Dropout(0.4)
                  -> Dense(128, relu) -> Dropout(0.3) -> Dense(1, sigmoid)
    Optimizer: Adam
    """
    model = Sequential([
        Dense(512, activation='relu', input_shape=(40,)),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dropout(0.4),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_model_6():
    """
    Model 6: Optimized final architecture (best hyperparameters from experiments)
    Architecture: Dense(256, relu) -> BatchNorm -> Dropout(0.3) -> Dense(128, relu)
                  -> BatchNorm -> Dropout(0.25) -> Dense(64, relu) -> Dropout(0.2) -> Dense(1, sigmoid)
    Optimizer: Adam with ReduceLROnPlateau and EarlyStopping
    """
    model = Sequential([
        Dense(256, activation='relu', input_shape=(40,)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.25),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model


# ============================================================================
# TRAINING FUNCTION
# ============================================================================

def train_model(model, X_train, y_train, X_val, y_val, epochs=100,
                batch_size=32, class_weights=None, callbacks=None):
    """
    Train a neural network model.

    Parameters:
    -----------
    model : keras.Model
        Model to train
    X_train : array-like
        Training features
    y_train : array-like
        Training labels
    X_val : array-like
        Validation features
    y_val : array-like
        Validation labels
    epochs : int
        Number of epochs
    batch_size : int
        Batch size for training
    class_weights : dict
        Class weights for imbalanced data
    callbacks : list
        Keras callbacks

    Returns:
    --------
    history : keras.callbacks.History
        Training history
    """
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks if callbacks else [],
        verbose=0
    )

    return history


# ============================================================================
# THRESHOLD OPTIMIZATION
# ============================================================================

def optimize_threshold(y_val, y_val_pred_prob, metric='cost'):
    """
    Find optimal probability threshold based on validation data.

    Parameters:
    -----------
    y_val : array-like
        Validation labels
    y_val_pred_prob : array-like
        Predicted probabilities
    metric : str
        Metric to optimize: 'cost', 'f2', 'recall'

    Returns:
    --------
    optimal_threshold : float
        Best threshold value
    optimal_value : float
        Best metric value at threshold
    """
    thresholds = np.arange(0.1, 0.9, 0.05)
    best_threshold = 0.5
    best_value = float('-inf') if metric != 'cost' else float('inf')

    for threshold in thresholds:
        y_pred = (y_val_pred_prob >= threshold).astype(int)

        if metric == 'cost':
            current_value, _, _ = calculate_cost(y_val, y_pred)
            is_better = current_value < best_value
        elif metric == 'f2':
            current_value = calculate_f2_score(y_val, y_pred)
            is_better = current_value > best_value
        elif metric == 'recall':
            current_value = np.sum((y_val == 1) & (y_pred == 1)) / np.sum(y_val == 1) if np.sum(y_val == 1) > 0 else 0
            is_better = current_value > best_value

        if is_better:
            best_threshold = threshold
            best_value = current_value

    return best_threshold, best_value


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_training_history(history, model_name):
    """Plot training and validation loss/accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # Loss
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_title(f'{model_name} - Loss', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[1].set_title(f'{model_name} - Accuracy', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/training_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(cm, model_name, threshold):
    """Plot confusion matrix."""
    tn, fp, fn, tp = cm

    plt.figure(figsize=(8, 6))
    confusion_array = np.array([[tn, fp], [fn, tp]])
    sns.heatmap(confusion_array, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['No Failure', 'Failure'],
                yticklabels=['No Failure', 'Failure'])
    plt.title(f'{model_name} - Confusion Matrix (Threshold: {threshold:.3f})',
              fontsize=12, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/cm_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_roc_curves(all_results):
    """Plot ROC curves for all models."""
    plt.figure(figsize=(10, 8))

    for result in all_results:
        fpr, tpr, _ = roc_curve(result['y_test'], result['y_test_pred_prob'])
        plt.plot(fpr, tpr, label=f"{result['model_name']} (AUC: {result['test_roc_auc']:.3f})", linewidth=2)

    # Diagonal line (random classifier)
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=11)
    plt.ylabel('True Positive Rate', fontsize=11)
    plt.title('ROC Curves - Model Comparison', fontsize=13, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/04_ROC_Curves_Comparison.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution pipeline."""
    print("\n" + "="*70)
    print("RENEWIND PREDICTIVE MAINTENANCE - NEURAL NETWORK MODELS")
    print("="*70)

    # Load data
    train_df, test_df = load_data(TRAIN_PATH, TEST_PATH)

    # Exploratory Data Analysis
    exploratory_data_analysis(train_df)

    # Prepare basic data (without SMOTE for now)
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_data(
        train_df, test_df, apply_smote=False
    )

    # Compute class weights for imbalanced data
    class_weights = compute_class_weights(y_train)

    # Prepare SMOTE data for Model 3
    X_train_smote, X_val_smote, X_test_smote, y_train_smote, y_val_smote, y_test_smote, _ = prepare_data(
        train_df, test_df, apply_smote=True
    )

    print("\n" + "="*70)
    print("TRAINING MODELS")
    print("="*70)

    all_results = []
    all_histories = []
    models_dict = {}

    # ========== MODEL 0: Simple Baseline ==========
    print("\n[1/7] Training Model 0: Simple Baseline...")
    model_0 = build_model_0()
    callbacks_0 = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    ]
    history_0 = train_model(model_0, X_train, y_train, X_val, y_val,
                            epochs=100, batch_size=32, class_weights=class_weights,
                            callbacks=callbacks_0)
    all_histories.append(('Model 0', history_0))
    models_dict['Model 0'] = model_0

    y_val_pred_0 = model_0.predict(X_val, verbose=0).flatten()
    best_threshold_0, _ = optimize_threshold(y_val, y_val_pred_0, metric='cost')
    results_0 = evaluate_model(model_0, X_val, y_val, X_test, y_test,
                               threshold=best_threshold_0, model_name='Model 0')
    all_results.append(results_0)
    plot_training_history(history_0, 'Model 0')
    print(f"Model 0 - Test Cost: ${results_0['test_cost']:.2f} | Recall: {results_0['test_recall']:.3f}")

    # ========== MODEL 1: Deeper + Dropout ==========
    print("[2/7] Training Model 1: Deeper + Dropout...")
    model_1 = build_model_1()
    callbacks_1 = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    ]
    history_1 = train_model(model_1, X_train, y_train, X_val, y_val,
                            epochs=100, batch_size=32, class_weights=class_weights,
                            callbacks=callbacks_1)
    all_histories.append(('Model 1', history_1))
    models_dict['Model 1'] = model_1

    y_val_pred_1 = model_1.predict(X_val, verbose=0).flatten()
    best_threshold_1, _ = optimize_threshold(y_val, y_val_pred_1, metric='cost')
    results_1 = evaluate_model(model_1, X_val, y_val, X_test, y_test,
                               threshold=best_threshold_1, model_name='Model 1')
    all_results.append(results_1)
    plot_training_history(history_1, 'Model 1')
    print(f"Model 1 - Test Cost: ${results_1['test_cost']:.2f} | Recall: {results_1['test_recall']:.3f}")

    # ========== MODEL 2: BatchNorm + 3 Layers ==========
    print("[3/7] Training Model 2: BatchNorm + 3 Layers...")
    model_2 = build_model_2()
    callbacks_2 = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6)
    ]
    history_2 = train_model(model_2, X_train, y_train, X_val, y_val,
                            epochs=100, batch_size=32, class_weights=class_weights,
                            callbacks=callbacks_2)
    all_histories.append(('Model 2', history_2))
    models_dict['Model 2'] = model_2

    y_val_pred_2 = model_2.predict(X_val, verbose=0).flatten()
    best_threshold_2, _ = optimize_threshold(y_val, y_val_pred_2, metric='cost')
    results_2 = evaluate_model(model_2, X_val, y_val, X_test, y_test,
                               threshold=best_threshold_2, model_name='Model 2')
    all_results.append(results_2)
    plot_training_history(history_2, 'Model 2')
    print(f"Model 2 - Test Cost: ${results_2['test_cost']:.2f} | Recall: {results_2['test_recall']:.3f}")

    # ========== MODEL 3: SMOTE-Balanced ==========
    print("[4/7] Training Model 3: SMOTE-Balanced Training Data...")
    model_3 = build_model_3()
    callbacks_3 = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6)
    ]
    history_3 = train_model(model_3, X_train_smote, y_train_smote, X_val_smote, y_val_smote,
                            epochs=100, batch_size=32, callbacks=callbacks_3)
    all_histories.append(('Model 3', history_3))
    models_dict['Model 3'] = model_3

    y_val_pred_3 = model_3.predict(X_val_smote, verbose=0).flatten()
    best_threshold_3, _ = optimize_threshold(y_val_smote, y_val_pred_3, metric='cost')
    results_3 = evaluate_model(model_3, X_val_smote, y_val_smote, X_test_smote, y_test_smote,
                               threshold=best_threshold_3, model_name='Model 3 (SMOTE)')
    all_results.append(results_3)
    plot_training_history(history_3, 'Model 3 (SMOTE)')
    print(f"Model 3 - Test Cost: ${results_3['test_cost']:.2f} | Recall: {results_3['test_recall']:.3f}")

    # ========== MODEL 4: L2 Regularization ==========
    print("[5/7] Training Model 4: L2 Regularization...")
    model_4 = build_model_4()
    callbacks_4 = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    ]
    history_4 = train_model(model_4, X_train, y_train, X_val, y_val,
                            epochs=100, batch_size=32, class_weights=class_weights,
                            callbacks=callbacks_4)
    all_histories.append(('Model 4', history_4))
    models_dict['Model 4'] = model_4

    y_val_pred_4 = model_4.predict(X_val, verbose=0).flatten()
    best_threshold_4, _ = optimize_threshold(y_val, y_val_pred_4, metric='cost')
    results_4 = evaluate_model(model_4, X_val, y_val, X_test, y_test,
                               threshold=best_threshold_4, model_name='Model 4')
    all_results.append(results_4)
    plot_training_history(history_4, 'Model 4')
    print(f"Model 4 - Test Cost: ${results_4['test_cost']:.2f} | Recall: {results_4['test_recall']:.3f}")

    # ========== MODEL 5: Wide Network ==========
    print("[6/7] Training Model 5: Wide Network...")
    model_5 = build_model_5()
    callbacks_5 = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    ]
    history_5 = train_model(model_5, X_train, y_train, X_val, y_val,
                            epochs=100, batch_size=32, class_weights=class_weights,
                            callbacks=callbacks_5)
    all_histories.append(('Model 5', history_5))
    models_dict['Model 5'] = model_5

    y_val_pred_5 = model_5.predict(X_val, verbose=0).flatten()
    best_threshold_5, _ = optimize_threshold(y_val, y_val_pred_5, metric='cost')
    results_5 = evaluate_model(model_5, X_val, y_val, X_test, y_test,
                               threshold=best_threshold_5, model_name='Model 5')
    all_results.append(results_5)
    plot_training_history(history_5, 'Model 5')
    print(f"Model 5 - Test Cost: ${results_5['test_cost']:.2f} | Recall: {results_5['test_recall']:.3f}")

    # ========== MODEL 6: Optimized Final ==========
    print("[7/7] Training Model 6: Optimized Final Architecture...")
    model_6 = build_model_6()
    callbacks_6 = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6)
    ]
    history_6 = train_model(model_6, X_train, y_train, X_val, y_val,
                            epochs=100, batch_size=32, class_weights=class_weights,
                            callbacks=callbacks_6)
    all_histories.append(('Model 6', history_6))
    models_dict['Model 6'] = model_6

    y_val_pred_6 = model_6.predict(X_val, verbose=0).flatten()
    best_threshold_6, _ = optimize_threshold(y_val, y_val_pred_6, metric='cost')
    results_6 = evaluate_model(model_6, X_val, y_val, X_test, y_test,
                               threshold=best_threshold_6, model_name='Model 6')
    all_results.append(results_6)
    plot_training_history(history_6, 'Model 6')
    print(f"Model 6 - Test Cost: ${results_6['test_cost']:.2f} | Recall: {results_6['test_recall']:.3f}")

    # ========== MODEL COMPARISON ==========
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)

    comparison_df = pd.DataFrame({
        'Model': [r['model_name'] for r in all_results],
        'Test Cost ($)': [r['test_cost'] for r in all_results],
        'Test Recall': [r['test_recall'] for r in all_results],
        'Test F2-Score': [r['test_f2'] for r in all_results],
        'Test ROC-AUC': [r['test_roc_auc'] for r in all_results],
        'Optimal Threshold': [r['threshold'] for r in all_results]
    })

    print("\n" + comparison_df.to_string(index=False))
    comparison_df.to_csv(f'{OUTPUT_DIR}/03_Model_Comparison.csv', index=False)
    print(f"\nSaved: {OUTPUT_DIR}/03_Model_Comparison.csv")

    # ========== VISUALIZATIONS ==========
    print("\nGenerating comparison visualizations...")

    # ROC Curves
    plot_roc_curves(all_results)

    # Cost comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    models = [r['model_name'] for r in all_results]
    costs = [r['test_cost'] for r in all_results]
    recalls = [r['test_recall'] for r in all_results]
    f2_scores = [r['test_f2'] for r in all_results]
    roc_aucs = [r['test_roc_auc'] for r in all_results]

    # Cost
    axes[0, 0].bar(models, costs, color='coral', edgecolor='black', alpha=0.7)
    axes[0, 0].set_title('Test Cost Comparison', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Cost ($)')
    axes[0, 0].tick_params(axis='x', rotation=45)
    for i, v in enumerate(costs):
        axes[0, 0].text(i, v + 10, f'${v:.0f}', ha='center', fontweight='bold')

    # Recall
    axes[0, 1].bar(models, recalls, color='lightblue', edgecolor='black', alpha=0.7)
    axes[0, 1].set_title('Test Recall Comparison', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Recall')
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].tick_params(axis='x', rotation=45)
    for i, v in enumerate(recalls):
        axes[0, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')

    # F2-Score
    axes[1, 0].bar(models, f2_scores, color='lightgreen', edgecolor='black', alpha=0.7)
    axes[1, 0].set_title('Test F2-Score Comparison', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('F2-Score')
    axes[1, 0].set_ylim([0, 1])
    axes[1, 0].tick_params(axis='x', rotation=45)
    for i, v in enumerate(f2_scores):
        axes[1, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')

    # ROC-AUC
    axes[1, 1].bar(models, roc_aucs, color='lightyellow', edgecolor='black', alpha=0.7)
    axes[1, 1].set_title('Test ROC-AUC Comparison', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('ROC-AUC')
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].tick_params(axis='x', rotation=45)
    for i, v in enumerate(roc_aucs):
        axes[1, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/05_Model_Metrics_Comparison.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {OUTPUT_DIR}/05_Model_Metrics_Comparison.png")
    plt.close()

    # Confusion matrices for all models
    for result in all_results:
        plot_confusion_matrix(result['test_cm'], result['model_name'], result['threshold'])

    # ========== FINAL RESULTS ==========
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)

    best_model_idx = np.argmin([r['test_cost'] for r in all_results])
    best_model = all_results[best_model_idx]

    print(f"\nBest Model (Lowest Cost): {best_model['model_name']}")
    print(f"Test Cost: ${best_model['test_cost']:.2f}")
    print(f"Test Recall: {best_model['test_recall']:.3f}")
    print(f"Test F2-Score: {best_model['test_f2']:.3f}")
    print(f"Test ROC-AUC: {best_model['test_roc_auc']:.3f}")
    print(f"Optimal Threshold: {best_model['threshold']:.3f}")

    print("\n" + "="*70)
    print("Analysis complete! All results saved to 'outputs' directory.")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
