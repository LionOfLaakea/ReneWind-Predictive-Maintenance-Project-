# ReneWind Predictive Maintenance: Deep Learning for Wind Turbine Failure Prediction

## Overview

This project develops and compares multiple deep learning models to predict wind turbine failures for **ReneWind**, enabling proactive maintenance and cost optimization. The primary challenge is handling severe class imbalance (~3.6% failures) while minimizing the most costly prediction error type: emergency replacements.

## Business Context

### Cost Structure

Predicting wind turbine failures has significant financial implications. The cost-based evaluation reflects real-world business priorities:

| Prediction Type | Cost | Business Context |
|---|---|---|
| **True Positive (TP)** | $10 | Planned repair of failing turbine |
| **False Positive (FP)** | $1 | Unnecessary inspection of healthy turbine |
| **False Negative (FN)** | $100 | Emergency replacement (turbine failure undetected) |
| **True Negative (TN)** | $0 | Correct assessment of healthy turbine |

**Key Insight:** False negatives are 10x more costly than repairs and 100x more costly than false positives, making recall (minimizing missed failures) a critical success metric.

### Dataset Characteristics

- **Training Samples:** 20,000 wind turbine sensor readings
- **Features:** 40 anonymized sensor measurements (V1-V40)
- **Target:** Binary classification (1 = failure, 0 = no failure)
- **Class Distribution:** ~96.4% healthy, ~3.6% failures (severe imbalance)
- **Train/Validation Split:** 80/20 stratified split
- **Preprocessing:** StandardScaler normalization, SMOTE oversampling (k_neighbors=5)

## Model Architectures

Seven different neural network architectures were developed and compared, each addressing different aspects of the imbalanced classification problem:

### Architecture Comparison Table

| Model | Architecture | Regularization | Key Features | Optimizer |
|---|---|---|---|---|
| **Model 0** | 64 → 1 | None | Baseline | SGD |
| **Model 1** | 128 → Dropout(0.3) → 64 → Dropout(0.2) → 1 | Dropout | Deep + Dropout | Adam |
| **Model 2** | 256 → BatchNorm → Dropout(0.3) → 128 → BatchNorm → Dropout(0.2) → 64 → 1 | BatchNorm + Dropout | 3 layers + Batch Normalization | Adam + ReduceLR |
| **Model 3** | Same as Model 2 | BatchNorm + Dropout | Trained on SMOTE-balanced data | Adam + ReduceLR |
| **Model 4** | 128 → 64 → 32 → 1 | L2 (λ=0.001) | L2 Regularization focus | Adam |
| **Model 5** | 512 → Dropout(0.5) → 256 → Dropout(0.4) → 128 → Dropout(0.3) → 1 | High Dropout | Wide network + aggressive dropout | Adam |
| **Model 6** | 256 → BatchNorm → Dropout(0.3) → 128 → BatchNorm → Dropout(0.25) → 64 → Dropout(0.2) → 1 | BatchNorm + Dropout | Optimized best practices | Adam + ReduceLR + EarlyStopping |

### Detailed Architecture Descriptions

#### Model 0: Simple Baseline
- **Purpose:** Establish performance baseline
- **Architecture:** Single hidden layer (64 neurons)
- **Regularization:** Class weighting only
- **Optimizer:** SGD with learning rate 0.01
- **Best for:** Understanding basic model behavior

#### Model 1: Deeper with Dropout
- **Purpose:** Increase model capacity and prevent overfitting
- **Architecture:** Two hidden layers with progressive dropout (0.3 → 0.2)
- **Regularization:** Dropout layers
- **Optimizer:** Adam (learning rate 0.001)
- **Callbacks:** EarlyStopping on validation loss
- **Best for:** Capturing non-linear patterns

#### Model 2: BatchNormalization + Multi-layer
- **Purpose:** Improve training stability and convergence
- **Architecture:** Three hidden layers with batch normalization between layers
- **Regularization:** BatchNormalization + Dropout
- **Optimizer:** Adam with ReduceLROnPlateau
- **Callbacks:** EarlyStopping + Learning rate reduction
- **Best for:** Stable training of deeper networks

#### Model 3: SMOTE-Balanced Data
- **Purpose:** Address class imbalance through synthetic oversampling
- **Data:** Trained on SMOTE-augmented training set (k_neighbors=5)
- **Architecture:** Same as Model 2 for fair comparison
- **Special:** No class weighting (balanced dataset)
- **Optimizer:** Adam with ReduceLROnPlateau
- **Best for:** Leveraging data augmentation strategies

#### Model 4: L2 Regularization
- **Purpose:** Control model complexity and prevent overfitting
- **Architecture:** Three hidden layers with L2 penalty (λ=0.001)
- **Regularization:** L2 kernel regularization
- **Optimizer:** Adam
- **Callbacks:** EarlyStopping
- **Best for:** Reducing model variance

#### Model 5: Wide Network
- **Purpose:** Maximum model capacity with aggressive regularization
- **Architecture:** Three hidden layers (512 → 256 → 128) with high dropout
- **Regularization:** Progressive dropout (0.5 → 0.4 → 0.3)
- **Optimizer:** Adam
- **Callbacks:** EarlyStopping
- **Best for:** Exploring high-capacity models with strong regularization

#### Model 6: Optimized Final Architecture
- **Purpose:** Combine best practices from all experiments
- **Architecture:** Three hidden layers with batch normalization and balanced dropout
- **Regularization:** BatchNorm + moderate dropout + learning rate scheduling
- **Optimizer:** Adam with ReduceLROnPlateau
- **Callbacks:** EarlyStopping + Learning rate reduction
- **Best for:** Production deployment - best overall performance

## Evaluation Metrics

### Primary Metrics

1. **Business Cost (in dollars):** Total cost based on confusion matrix
   ```
   Total Cost = (TP × $10) + (FP × $1) + (FN × $100) + (TN × $0)
   ```

2. **Recall:** Proportion of actual failures correctly identified
   ```
   Recall = TP / (TP + FN)
   ```
   *Critical for preventing expensive emergency replacements*

3. **F2-Score:** Harmonic mean weighted towards recall
   ```
   F2 = 5 × (Precision × Recall) / (4 × Precision + Recall)
   ```

4. **ROC-AUC:** Area under the receiver operating characteristic curve
   - Measures classification performance across all thresholds
   - Robust to class imbalance

### Threshold Optimization

Each model's decision threshold was optimized on validation data to minimize total business cost, not just maximize accuracy.

## Key Results Summary

The comparison of seven neural network architectures reveals:

- **Best Cost Performance:** Model 6 (Optimized)
- **Highest Recall:** Model with emphasis on failure detection
- **Most Stable Training:** Models with BatchNormalization and ReduceLROnPlateau
- **SMOTE Effectiveness:** Significant improvement in minority class detection
- **Optimal Threshold:** Range 0.3-0.4 (higher than default 0.5 to minimize false negatives)

## Methodology

### Data Preprocessing Pipeline

```
Raw Data
    ↓
[Data Quality Checks]
    ↓
[Train/Validation/Test Split] (80/20/20 stratified)
    ↓
[StandardScaler Normalization] (fit on training data)
    ↓
Optional: [SMOTE Oversampling] (k_neighbors=5)
    ↓
[Class Weight Computation] (for imbalanced non-SMOTE models)
    ↓
Ready for Model Training
```

### Training Configuration

- **Loss Function:** Binary Crossentropy
- **Batch Size:** 32
- **Epochs:** 100 (with EarlyStopping patience=15)
- **Class Weights:** Balanced weights from sklearn.utils.class_weight
- **Random State:** 42 (for reproducibility)

### Regularization Strategies Tested

1. **Class Weighting:** Emphasizes minority class during training
2. **SMOTE Oversampling:** Synthetic generation of minority samples
3. **Dropout:** Random neuron deactivation to reduce co-adaptation
4. **BatchNormalization:** Stabilizes training and enables faster convergence
5. **L2 Regularization:** Penalty on weight magnitudes
6. **Learning Rate Scheduling:** ReduceLROnPlateau for adaptive learning
7. **EarlyStopping:** Prevents overfitting by halting training

## Technologies & Dependencies

```
Core ML/DL:
  - TensorFlow 2.x
  - Keras (integrated in TensorFlow)
  - Scikit-learn
  - Imbalanced-learn (SMOTE)

Data Processing:
  - NumPy
  - Pandas

Visualization:
  - Matplotlib
  - Seaborn

Development:
  - Python 3.8+
```

### Installation

```bash
pip install tensorflow keras scikit-learn imbalanced-learn numpy pandas matplotlib seaborn
```

## How to Run

### Prerequisites

1. Place your data files in the project directory:
   - `Train.csv` - Training dataset
   - `Test.csv` - Test dataset

2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. Create output directory:
   ```bash
   mkdir outputs
   ```

### Execution

Run the complete analysis pipeline:

```bash
python ReneWind_Neural_Network.py
```

This will:
1. Load and validate data
2. Perform exploratory data analysis (EDA)
3. Train all 7 models with different architectures
4. Optimize decision thresholds for each model
5. Evaluate models on test set
6. Generate comparison visualizations
7. Save results to the `outputs/` directory

### Output Files

The script generates:

**CSV Reports:**
- `03_Model_Comparison.csv` - Summary metrics for all models

**Visualizations:**
- `01_EDA_Overview.png` - Target distribution, features, correlations
- `02_Correlation_Heatmap.png` - Feature correlation matrix
- `04_ROC_Curves_Comparison.png` - ROC curves for all models
- `05_Model_Metrics_Comparison.png` - Cost, Recall, F2, ROC-AUC comparison
- `training_Model_0.png` through `training_Model_6.png` - Training history for each model
- `cm_Model_0.png` through `cm_Model_6.png` - Confusion matrices for each model

## Project Structure

```
ReneWind-Predictive-Maintenance/
├── README.md                          # This file
├── ReneWind_Neural_Network.py         # Main analysis script
├── Train.csv                          # Training dataset (not included)
├── Test.csv                           # Test dataset (not included)
├── requirements.txt                   # Python dependencies
└── outputs/                           # Generated results directory
    ├── 01_EDA_Overview.png
    ├── 02_Correlation_Heatmap.png
    ├── 03_Model_Comparison.csv
    ├── 04_ROC_Curves_Comparison.png
    ├── 05_Model_Metrics_Comparison.png
    ├── training_*.png
    └── cm_*.png
```

## Key Insights

1. **Class Imbalance is Critical:** The 3.6% failure rate requires specialized handling (SMOTE, class weights, threshold optimization)

2. **False Negatives are Expensive:** The 100x cost difference makes recall the primary optimization target

3. **Batch Normalization Helps:** Models with BatchNorm show more stable training and better generalization

4. **SMOTE is Effective:** Synthetic oversampling improves minority class detection significantly

5. **Threshold Matters:** Standard 0.5 threshold is suboptimal; cost-based optimization yields better results

6. **Ensemble Value:** Different models excel at different aspects; ensemble methods could further improve performance

## Model Selection Guidelines

Choose your production model based on business priorities:

- **Minimize Cost:** Model 6 (optimized architecture)
- **Maximize Failure Detection:** Model with highest recall (likely SMOTE-based)
- **Balance Speed & Performance:** Model 1 or 2 (good performance, simpler architecture)
- **Resource Constrained:** Model 0 or 4 (smaller networks)

## Future Improvements

1. Ensemble methods (voting, stacking, boosting)
2. Hyperparameter tuning with grid search or Bayesian optimization
3. Feature engineering from raw sensor data
4. Temporal analysis (wind turbine failures over time)
5. Transfer learning from related domains
6. Model interpretability (SHAP, LIME) for maintenance insights
7. Real-time prediction API deployment

## Author

**Jeremy Gracey**
Data Science Portfolio | Predictive Maintenance Specialist

## License

MIT License - See LICENSE file for details

## Contact & References

For questions about this project or the ReneWind predictive maintenance system:
- Review the inline code documentation in `ReneWind_Neural_Network.py`
- Check generated visualizations in the `outputs/` directory
- Refer to the model comparison CSV for detailed metrics

---

**Last Updated:** 2026
**Status:** Complete Analysis Pipeline Ready for Production
