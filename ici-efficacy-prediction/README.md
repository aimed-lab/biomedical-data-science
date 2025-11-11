# ICI Efficacy Prediction Agent

An AI-powered agent for predicting immune checkpoint inhibitor (ICI) efficacy in cancer patients based on multi-omics data.

## Overview

This project provides a complete machine learning pipeline for predicting patient responses to immune checkpoint inhibitors (ICIs) using multi-omics data including:

- **Gene expression data** (RNA-seq): PD-1, PD-L1, CTLA-4, and other immune-related genes
- **Immune cell composition**: T cells, B cells, NK cells, macrophages, etc.
- **Tumor mutation data**: Tumor mutation burden (TMB), neoantigens, specific oncogenic mutations
- **Cytokine profiles**: IL-6, TNF-α, IFN-γ, and other cytokines in the tumor microenvironment

## Features

- **Comprehensive Data Preprocessing**: Handles missing values, normalization, and feature selection
- **Multiple ML Models**: Random Forest, Gradient Boosting, XGBoost, LightGBM, SVM, Neural Networks
- **Hyperparameter Tuning**: Automated grid search and random search
- **Model Evaluation**: ROC curves, PR curves, confusion matrices, feature importance
- **Clinical Predictions**: Patient-level predictions with confidence scores
- **Clinical Reports**: Automated generation of clinical interpretation reports

## Project Structure

```
ici-efficacy-prediction/
├── data/                           # Data directory (generated)
│   ├── training/                  # Training datasets
│   └── test/                      # Test datasets
├── models/                        # Saved models directory
├── results/                       # Results and outputs
│   ├── evaluation/               # Evaluation plots and metrics
│   └── predictions.csv           # Patient predictions
├── data_preprocessing.py         # Data preprocessing module
├── model_training.py             # Model training module
├── model_evaluation.py           # Model evaluation module
├── prediction.py                 # Prediction module
├── ici_prediction_agent.py       # Main orchestration module
├── generate_example_data.py      # Example data generator
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### Required packages:
- numpy, pandas, scipy
- scikit-learn
- xgboost, lightgbm (optional, for advanced models)
- matplotlib, seaborn (for visualization)
- joblib (for model persistence)

## Quick Start

### Step 1: Generate Example Data

Generate synthetic multi-omics data for training and testing:

```bash
cd ici-efficacy-prediction
python generate_example_data.py
```

This creates:
- `data/training/` - 200 patient samples for training
- `data/test/` - 50 patient samples for testing

### Step 2: Run the Complete Pipeline

Run the end-to-end pipeline with default settings:

```bash
python ici_prediction_agent.py \
    --train-data data/training \
    --test-data data/test \
    --output-dir results \
    --model-type random_forest
```

### Step 3: View Results

Results are saved in the `results/` directory:
- `trained_model.pkl` - Trained model
- `preprocessor.pkl` - Fitted data preprocessor
- `predictions.csv` - Predictions for test patients
- `evaluation/` - Plots and metrics
- `summary_report.txt` - Summary report

## Usage Examples

### Example 1: Train with Different Models

#### Random Forest (default)
```bash
python ici_prediction_agent.py \
    --train-data data/training \
    --test-data data/test \
    --model-type random_forest
```

#### XGBoost with Hyperparameter Tuning
```bash
python ici_prediction_agent.py \
    --train-data data/training \
    --test-data data/test \
    --model-type xgboost \
    --tune-hyperparams
```

#### Gradient Boosting
```bash
python ici_prediction_agent.py \
    --train-data data/training \
    --test-data data/test \
    --model-type gradient_boosting
```

### Example 2: Use in Python Scripts

```python
from ici_prediction_agent import ICIPredictionAgent

# Create agent
agent = ICIPredictionAgent(output_dir='my_results', random_state=42)

# Run complete pipeline
results = agent.run_complete_pipeline(
    train_data_dir='data/training',
    test_data_dir='data/test',
    model_type='random_forest',
    tune_hyperparams=False
)

# Access results
model = results['model']
metrics = results['metrics']
predictions = results['predictions']

print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
print(f"Accuracy: {metrics['accuracy']:.4f}")
```

### Example 3: Make Predictions on New Patients

```python
from prediction import ICIPredictor
import pandas as pd

# Load trained model and preprocessor
predictor = ICIPredictor()
predictor.load_model('results/trained_model.pkl')
predictor.load_preprocessor('results/preprocessor.pkl')

# Load new patient data
new_patients = pd.read_csv('new_patients.csv')

# Make predictions
predictions = predictor.predict_batch(new_patients)

# Get high confidence predictions
high_conf = predictor.get_high_confidence_predictions(confidence_threshold=0.8)

# Generate individual patient report
patient_result = predictor.predict_single_patient(
    new_patients.iloc[0],
    patient_id='P001'
)

report = predictor.generate_patient_report(
    patient_result,
    patient_clinical_data={
        'age': 65,
        'cancer_type': 'Non-small cell lung cancer',
        'stage': 'IV'
    }
)
print(report)
```

### Example 4: Custom Preprocessing

```python
from data_preprocessing import ICIDataPreprocessor
import pandas as pd

# Initialize preprocessor with custom settings
preprocessor = ICIDataPreprocessor(
    imputation_strategy='knn',  # 'mean', 'median', or 'knn'
    scaling_method='robust',    # 'standard' or 'robust'
    feature_selection_method='mutual_info',  # 'f_classif' or 'mutual_info'
    n_features_to_select=30
)

# Load your data
gene_expr = pd.read_csv('my_gene_expression.csv')
immune_cells = pd.read_csv('my_immune_cells.csv')
labels = pd.read_csv('my_labels.csv')['response'].values

# Integrate and preprocess
X_integrated, sources = preprocessor.integrate_multi_omics_data(
    gene_expr=gene_expr,
    immune_cells=immune_cells
)

X_preprocessed = preprocessor.preprocess_pipeline(
    X_integrated,
    y=labels,
    fit=True
)

# Save preprocessor for later use
preprocessor.save_preprocessor('my_preprocessor.pkl')
```

## Module Documentation

### 1. `data_preprocessing.py`

**Class: `ICIDataPreprocessor`**

Handles all data preprocessing tasks.

**Key methods:**
- `validate_data()`: Validate data quality and structure
- `impute_missing_values()`: Handle missing values (KNN, mean, median)
- `normalize_data()`: Standardize or robust scaling
- `select_features()`: Feature selection (f_classif, mutual_info)
- `integrate_multi_omics_data()`: Integrate multiple data types
- `preprocess_pipeline()`: Complete preprocessing workflow

**Customization:**
```python
preprocessor = ICIDataPreprocessor(
    imputation_strategy='knn',  # How to handle missing values
    scaling_method='standard',  # How to normalize data
    feature_selection_method='mutual_info',  # Feature selection method
    n_features_to_select=50  # Number of features to keep
)
```

### 2. `model_training.py`

**Class: `ICIModelTrainer`**

Handles model training and hyperparameter tuning.

**Supported models:**
- `random_forest`: Random Forest Classifier
- `gradient_boosting`: Gradient Boosting Classifier
- `xgboost`: XGBoost Classifier
- `lightgbm`: LightGBM Classifier
- `logistic_regression`: Logistic Regression
- `svm`: Support Vector Machine
- `neural_network`: Multi-layer Perceptron

**Key methods:**
- `train()`: Train the model
- `train_with_cross_validation()`: Cross-validation
- `tune_hyperparameters()`: Hyperparameter optimization
- `save_model()`: Save trained model
- `load_model()`: Load saved model

**Customization:**
```python
trainer = ICIModelTrainer(
    model_type='random_forest',  # Choose model type
    random_state=42
)

model = trainer.train(
    X_train, y_train,
    tune_hyperparams=True,  # Enable hyperparameter tuning
    method='random',  # 'grid' or 'random' search
    n_iter=20  # Number of iterations for random search
)
```

### 3. `model_evaluation.py`

**Class: `ICIModelEvaluator`**

Comprehensive model evaluation and visualization.

**Key methods:**
- `calculate_metrics()`: Compute all metrics
- `plot_confusion_matrix()`: Confusion matrix visualization
- `plot_roc_curve()`: ROC curve
- `plot_precision_recall_curve()`: PR curve
- `plot_feature_importance()`: Feature importance plot
- `evaluate_model()`: Complete evaluation
- `compare_models()`: Compare multiple models

**Metrics computed:**
- Accuracy, Precision, Recall, F1-Score
- Sensitivity, Specificity
- ROC-AUC, PR-AUC
- Confusion matrix components

### 4. `prediction.py`

**Class: `ICIPredictor`**

Make predictions on new patients.

**Key methods:**
- `predict_single_patient()`: Single patient prediction
- `predict_batch()`: Batch predictions
- `generate_patient_report()`: Clinical report generation
- `get_high_confidence_predictions()`: Filter by confidence
- `get_borderline_predictions()`: Identify uncertain cases

**Recommendation levels:**
- **Probability ≥ 0.7**: STRONGLY RECOMMEND ICI therapy
- **Probability 0.5-0.7**: RECOMMEND ICI therapy
- **Probability 0.3-0.5**: CONSIDER alternatives
- **Probability < 0.3**: NOT RECOMMENDED

### 5. `ici_prediction_agent.py`

**Class: `ICIPredictionAgent`**

Main orchestration module that runs the complete pipeline.

**Key methods:**
- `load_data()`: Load multi-omics data
- `preprocess_data()`: Preprocess data
- `train_model()`: Train model
- `evaluate_model()`: Evaluate model
- `make_predictions()`: Make predictions
- `run_complete_pipeline()`: End-to-end workflow

## Data Format

### Input Data Format

Each data type should be in CSV format with samples as rows and features as columns.

#### Gene Expression Data (`gene_expression.csv`)
```csv
PD1,PDL1,CTLA4,CD8A,...
5.2,6.1,4.8,7.3,...
4.9,5.8,5.1,6.9,...
...
```

#### Immune Cell Composition (`immune_cells.csv`)
```csv
CD8_T_cells,CD4_T_cells,NK_cells,...
0.25,0.30,0.15,...
0.20,0.28,0.18,...
...
```

#### Mutations (`mutations.csv`)
```csv
TMB,Neoantigen_count,TP53_mutation,MSI_status,...
12.5,45,1,0,...
8.3,32,0,1,...
...
```

#### Cytokines (`cytokines.csv`)
```csv
IL6,TNF_alpha,IFN_gamma,...
35.2,28.7,45.1,...
42.1,31.5,38.9,...
...
```

#### Labels (`labels.csv`)
```csv
patient_id,response,response_label
Patient_0001,1,Responder
Patient_0002,0,Non-responder
...
```

### Output Format

#### Predictions (`predictions.csv`)
```csv
patient_id,prediction,prediction_label,responder_probability,confidence,recommendation
Patient_0001,Responder,1,0.85,0.85,STRONGLY RECOMMEND: High likelihood...
Patient_0002,Non-responder,0,0.25,0.75,NOT RECOMMENDED: Low likelihood...
...
```

## Customization for Different Datasets

### 1. Different Cancer Types

The agent can be adapted for different cancer types by:

```python
# Use cancer-specific gene panels
cancer_specific_genes = {
    'lung_cancer': ['EGFR', 'KRAS', 'ALK', 'PD-L1', ...],
    'melanoma': ['BRAF', 'NRAS', 'KIT', 'PD-L1', ...],
    'breast_cancer': ['HER2', 'ER', 'PR', 'PD-L1', ...]
}

# Filter your gene expression data accordingly
gene_expr_filtered = gene_expr[cancer_specific_genes['lung_cancer']]
```

### 2. Different ICI Types

For different ICIs (anti-PD-1, anti-PD-L1, anti-CTLA-4):

```python
# Emphasize specific biomarkers
ici_specific_features = {
    'anti_PD1': ['PD1', 'PDL1', 'CD8_T_cells', 'TMB'],
    'anti_CTLA4': ['CTLA4', 'CD4_T_cells', 'Regulatory_T_cells'],
    'combination': ['PD1', 'PDL1', 'CTLA4', 'CD8_T_cells', 'TMB']
}

# Adjust feature selection
preprocessor.n_features_to_select = len(ici_specific_features['anti_PD1'])
```

### 3. Different Data Sources

Adapt to your data format:

```python
# Example: Load from different file formats
import pandas as pd

# From Excel
gene_expr = pd.read_excel('data.xlsx', sheet_name='GeneExpression')

# From TSV
immune_cells = pd.read_csv('data.tsv', sep='\t')

# From database
import sqlite3
conn = sqlite3.connect('database.db')
mutations = pd.read_sql_query("SELECT * FROM mutations", conn)
```

### 4. Integration with Clinical Data

Add clinical features:

```python
# Load clinical data
clinical_data = pd.read_csv('clinical_features.csv')
# Includes: age, sex, smoking_status, performance_status, etc.

# Integrate with omics data
X_integrated, sources = preprocessor.integrate_multi_omics_data(
    gene_expr=gene_expr,
    immune_cells=immune_cells,
    mutations=mutations,
    cytokines=cytokines
)

# Add clinical features
X_complete = pd.concat([X_integrated, clinical_data], axis=1)
```

## Performance Considerations

### Model Selection Guidelines

| Model Type | Training Time | Prediction Time | Interpretability | Typical AUC |
|------------|--------------|-----------------|------------------|-------------|
| Logistic Regression | Fast | Very Fast | High | 0.70-0.75 |
| Random Forest | Moderate | Fast | Moderate | 0.75-0.85 |
| Gradient Boosting | Slow | Moderate | Low | 0.75-0.85 |
| XGBoost | Moderate | Fast | Low | 0.78-0.88 |
| LightGBM | Fast | Very Fast | Low | 0.78-0.88 |
| SVM | Very Slow | Slow | Low | 0.70-0.80 |
| Neural Network | Slow | Fast | Very Low | 0.75-0.85 |

### Recommendations:
- **For quick prototyping**: Random Forest or LightGBM
- **For best performance**: XGBoost or LightGBM with tuning
- **For interpretability**: Random Forest or Logistic Regression
- **For production**: LightGBM (fast training and prediction)

## Clinical Interpretation

### Understanding Predictions

**Sensitivity (Recall)**
- Percentage of actual responders correctly identified
- High sensitivity minimizes missed treatment opportunities
- Target: ≥ 80% for clinical utility

**Specificity**
- Percentage of non-responders correctly identified
- High specificity avoids unnecessary treatments and side effects
- Target: ≥ 70% for clinical utility

**Precision (PPV)**
- Percentage of predicted responders who actually respond
- Confidence in treatment recommendations
- Target: ≥ 60% for clinical utility

### Clinical Decision Thresholds

Adjust prediction thresholds based on clinical context:

```python
# Conservative (minimize false positives)
conservative_threshold = 0.7
predictions = (y_pred_proba >= conservative_threshold).astype(int)

# Balanced
balanced_threshold = 0.5

# Aggressive (minimize false negatives)
aggressive_threshold = 0.3
```

## Troubleshooting

### Common Issues

**1. ImportError for XGBoost or LightGBM**
```bash
pip install xgboost lightgbm
```

**2. Memory errors with large datasets**
```python
# Reduce number of features
preprocessor.n_features_to_select = 30  # Instead of 50

# Use simpler model
trainer = ICIModelTrainer(model_type='logistic_regression')
```

**3. Low model performance**
- Check class imbalance in training data
- Try different preprocessing strategies
- Increase training data size
- Perform hyperparameter tuning
- Try ensemble of multiple models

**4. Missing data issues**
```python
# Check missing data percentage
missing_pct = data.isnull().sum() / len(data) * 100
print(missing_pct.sort_values(ascending=False))

# Remove features with >50% missing
data = data.loc[:, missing_pct < 50]
```

## Citation

If you use this code in your research, please cite:

```
ICI Efficacy Prediction Agent
Claude AI-Generated Code
2025
```

## License

This project is provided for educational and research purposes.

## Disclaimer

**IMPORTANT**: This tool is for research purposes only and should not be used as the sole basis for clinical decision-making. Predictions should be interpreted by qualified healthcare professionals in conjunction with comprehensive clinical evaluation.

## Contact

For questions or issues, please open an issue on the repository.

---

**Version**: 1.0.0
**Last Updated**: 2025-11-11
**Created by**: Claude AI Agent
