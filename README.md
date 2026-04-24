# Credit Default Risk Prediction

A machine learning framework for predicting credit default risk using a hybrid regression-classification approach. This project focuses on predicting both the probability of loan default and the expected loss, providing financial institutions with a comprehensive credit risk assessment tool.

## 📋 Overview

This project implements a two-phase machine learning pipeline:
1. **Classification Phase**: Predicts the probability of loan default
2. **Regression Phase**: Estimates the Loss Given Default (LGD) for defaulted loans

The final model combines both predictions to calculate Expected Loss (EL = PD × LGD), enabling comprehensive risk assessment.

## 🎯 Key Features

- **Hybrid Approach**: Combines classification and regression models for comprehensive risk assessment
- **Class Imbalance Handling**: Uses SMOTE to balance the dataset
- **Multiple Model Comparison**: Evaluates Logistic Regression, Random Forest, SVM, and MLP
- **Feature Engineering**: Handles missing values, categorical encoding, and data leakage prevention
- **Comprehensive Evaluation**: Uses multiple metrics (Accuracy, F1-Score, AUC, RMSE, R²)

## 📊 Dataset

The project uses the **Lending Club loan data** dataset with ~1 million loan records. The dataset includes:
- Loan characteristics (amount, interest rate, term)
- Borrower information (income, employment, credit history)
- Loan status (default/non-default)

**Note**: The dataset is not included in this repository due to size constraints. Please obtain the dataset separately.

## 🏗️ Project Structure

```
Credit_Default/
├── Code/
│   ├── Model.ipynb          # Main Jupyter notebook with complete pipeline
│   ├── Model.html           # Exported HTML version of the notebook
│   ├── Data_set/            # Dataset directory (not included in repo)
│   └── artifacts/           # Saved models, preprocessors, and metrics
│       ├── *.pkl            # Trained models and preprocessors
│       ├── *.npz            # Sparse feature matrices
│       ├── *.npy            # Target arrays
│       ├── cls_metrics_val.json  # Classification metrics
│       └── expected_loss_test.csv # Expected loss predictions
├── README.md                # This file
└── Report.pdf              # Project report
```

## 🔧 Model Development

### Phase 1: Classification Models

The following models were trained to predict default probability:

- **Logistic Regression** (ElasticNet regularization)
  - Accuracy: 84.4%
  - AUC: 0.766
  - F1-Score: 0.392

- **Random Forest Classifier**
  - Accuracy: 67.1%
  - AUC: 0.757
  - F1-Score: 0.361

- **Support Vector Machine** (Linear, with calibration)
  - Accuracy: 82.5%
  - AUC: 0.767
  - F1-Score: 0.399

- **Multi-Layer Perceptron** (Neural Network)
  - Accuracy: 85.6%
  - AUC: 0.735
  - F1-Score: 0.346

**Best Model**: Logistic Regression was selected for its robust performance and interpretability.

### Phase 2: Regression Models (LGD Estimation)

For estimating Loss Given Default:

- **Linear Regression**
  - RMSE: 4,122
  - R²: 0.727

- **Support Vector Regression** (RBF kernel)
  - RMSE: 4,628
  - R²: 0.655

**Best Model**: Linear Regression was selected for LGD prediction.

## 📈 Results

### Expected Loss Performance

The hybrid model (Logistic Regression + Linear Regression) achieves:

- **R² Score**: 0.023
- **RMSE**: 4,795
- **MAE**: 3,258
- **Portfolio Loss Capture**: The top 10% of loans (by predicted EL) capture 41% of actual portfolio loss

### Key Insights

- The model successfully identifies high-risk loans, with the top decile capturing a significant portion of actual losses
- Logistic Regression provides a good balance between accuracy and interpretability
- The framework offers a scalable solution for financial institutions to assess credit risk

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn joblib scipy
```

### Usage

1. **Prepare the Dataset**
   - Place your dataset in `Code/Data_set/accepted.csv`
   - The notebook expects the Lending Club loan data format

2. **Run the Pipeline**
   - Open `Code/Model.ipynb` in Jupyter Notebook
   - Execute cells sequentially:
     - Data loading and exploration
     - Data cleaning and preprocessing
     - Feature engineering
     - Model training
     - Evaluation and prediction

3. **Access Results**
   - Classification metrics: `Code/artifacts/cls_metrics_val.json`
   - Expected loss predictions: `Code/artifacts/expected_loss_test.csv`
   - Trained models: `Code/artifacts/*.pkl`

## 🔍 Data Preprocessing

The pipeline includes:

1. **Data Cleaning**
   - Handling missing values (median for numeric, mode for categorical)
   - Removing data leakage columns (payment-related features)
   - Feature engineering (credit age, employment length conversion)

2. **Feature Engineering**
   - Numeric features: log transformation + standardization
   - Categorical features: One-Hot Encoding
   - High-cardinality features: Rare category bucketing

3. **Data Splitting**
   - Train: 70%
   - Validation: 15%
   - Test: 15%
   - Stratified splitting to maintain class distribution

4. **Class Imbalance Handling**
   - SMOTE oversampling on training set (minority class = 50%)

## 📝 Model Artifacts

All trained models and preprocessors are saved in the `artifacts/` directory:

- `preprocess.pkl`: Feature preprocessing pipeline
- `logreg.pkl`: Trained Logistic Regression classifier
- `rfc.pkl`: Trained Random Forest classifier
- `svm_lin.pkl`: Trained SVM classifier
- `mlp.pkl`: Trained MLP classifier
- `linreg_lgd.pkl`: Trained Linear Regression for LGD
- `svr_lgd.pkl`: Trained SVR for LGD

## 🎓 Methodology

1. **Problem Formulation**: Binary classification (default/non-default) + Regression (loss amount)
2. **Feature Selection**: Domain knowledge + statistical analysis
3. **Model Selection**: Grid search and cross-validation
4. **Evaluation**: Multiple metrics for comprehensive assessment
5. **Deployment**: Saved models for production use

## 📄 License

This project is for educational purposes.

## 👤 Author

Kakubal Vishwanath Saikrishna

## 🙏 Acknowledgments

- Lending Club for providing the dataset
- Scikit-learn and imbalanced-learn communities for excellent ML libraries

