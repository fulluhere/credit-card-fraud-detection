# Credit Card Fraud Detection System

An end-to-end machine learning project that detects potentially fraudulent credit card transactions using a Random Forest classifier. It includes data preprocessing, model comparison, threshold optimization, SHAP-based explainability, a FastAPI prediction service, and an interactive Streamlit dashboard.


## Live Demo

Try the deployed application:

- **Streamlit Dashboard:** https://blank-app-109jvtycxkgo.streamlit.app/
- **FastAPI Backend:** https://credit-card-fraud-detection-xjux.onrender.com
- **Interactive API Documentation:** https://credit-card-fraud-detection-xjux.onrender.com/docs
- **API Health Check:** https://credit-card-fraud-detection-xjux.onrender.com/health

The Streamlit dashboard communicates with the deployed FastAPI backend to generate fraud predictions and SHAP-based explanations.

**Deployment:**
- Frontend: Streamlit Community Cloud
- Backend: Render

Note: The Render free-tier service may take some time to wake up after a period of inactivity.

## Project Overview

Credit card fraud detection is challenging because fraudulent transactions represent a very small fraction of all transactions. A model that predicts every transaction as legitimate can achieve high accuracy while failing to detect fraud.

This project addresses class imbalance and evaluates models using precision, recall, F1-score, PR-AUC, and ROC-AUC.

**Final model:** Random Forest
**Decision threshold:** 0.2934
**Test precision:** 65%
**Test recall:** 75%
**Test PR-AUC:** 0.7761
**Test ROC-AUC:** 0.9529

## Dataset

The project uses the Credit Card Fraud Detection dataset from Kaggle.

- Original transactions: 284,807
- Original fraudulent transactions: 492
- Input features: 30
- Target column: `Class`

The dataset contains anonymized PCA-transformed features (`V1-V28`), along with `Time` and `Amount`.

Exact duplicate rows were removed before splitting the data, resulting in 283,726 transactions and 473 fraud cases.

### Data Splitting

A chronological split was used to simulate training on earlier transactions and evaluating on later transactions.

| Dataset | Transactions | Fraud cases |
|---|---:|---:|
| Training | 198,608 | 366 |
| Validation | 42,559 | 55 |
| Test | 42,559 | 52 |

The test set was kept separate from model training and threshold selection.

## Machine Learning Workflow

1. **Data preprocessing:** Removed exact duplicate records and created chronological training, validation, and test datasets.
2. **Exploratory data analysis:** Examined class imbalance, transaction amounts, and feature distributions.
3. **Baseline model:** Trained Logistic Regression with class weighting.
4. **Model comparison:** Evaluated Logistic Regression, XGBoost, and Random Forest.
5. **Threshold optimization:** Selected a decision threshold using validation data, targeting at least 85% recall and maximizing precision among qualifying thresholds.
6. **Final evaluation:** Evaluated the selected model on the held-out test dataset.
7. **Explainability:** Used SHAP to inspect global feature importance and individual prediction contributions.

## Model Comparison

Validation results at a 0.5 decision threshold:

| Model | Precision | Recall | F1-score | PR-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 5.02% | 92.73% | 0.095 | 0.8367 |
| XGBoost | 62.67% | 85.45% | 0.723 | 0.8542 |
| Random Forest | 100% | 74.55% | 0.854 | 0.8704 |

The final model was selected using a validation-based threshold comparison with a target recall of at least 85%.

### Selected Threshold

- Model: Random Forest
- Threshold: 0.2934
- Validation precision: 77.05%
- Validation recall: 85.45%
- Validation false positives: 14
- Validation missed frauds: 8

## Final Test Results

The selected model was evaluated on the held-out test set using the validation-selected threshold.

| Metric | Test result |
|---|---:|
| Precision | 65% |
| Recall | 75% |
| F1-score | 0.70 |
| PR-AUC | 0.7761 |
| ROC-AUC | 0.9529 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 42,486 | 21 |
| Actual Fraud | 13 | 39 |

The model detected 39 of the 52 fraudulent transactions in the test set.

Test performance was lower than validation performance, demonstrating the importance of evaluating on unseen data. The relatively small number of fraud cases in the test set also makes the metrics sensitive to individual predictions.

## Model Explainability with SHAP

SHAP (SHapley Additive exPlanations) was integrated to explain model predictions.

The project includes:

- Global SHAP summary plot
- SHAP feature importance plot
- Top five SHAP contributors for each API prediction

The features `V1-V28` are anonymized PCA components. Their importance reflects model behavior and should not be interpreted as direct real-world causes of fraud.

## Application Architecture

```text
              Streamlit Dashboard
                      |
                      | HTTP Request
                      v
                FastAPI Backend
                      |
             ---------------------
             |                   |
        Random Forest         SHAP
          Prediction       Explanation
             |                   |
             ---------------------
                      |
                JSON Response
                      |
                      v
              Streamlit Results
```

## Features

- Fraud probability prediction
- Configurable decision threshold loaded from model metadata
- Sample transactions for demonstration
- SHAP-based prediction explanations
- FastAPI health-check endpoint
- Interactive Streamlit interface

## Tech Stack

- **Language:** Python
- **Machine Learning:** Scikit-learn, XGBoost
- **Explainability:** SHAP
- **Data Processing:** Pandas, NumPy
- **Backend:** FastAPI, Uvicorn
- **Frontend:** Streamlit
- **Model Serialization:** Joblib

## Project Structure

```text
credit-card-fraud-detection/
|
|-- api/
|   |-- __init__.py
|   |-- main.py
|
|-- app/
|   |-- streamlit_app.py
|
|-- data/
|   |-- raw/
|   |   |-- .gitkeep
|   |
|   |-- processed/
|       |-- .gitkeep
|       |-- demo_transactions.json
|       |-- shap_feature_importance.png
|       |-- shap_summary.png
|
|-- models/
|   |-- fraud_detection_model.pkl
|   |-- model_metadata.json
|
|-- notebooks/
|   |-- baseline_model.py
|   |-- compare_models.py
|   |-- eda.py
|   |-- evaluate_model.py
|   |-- random_forest_model.py
|   |-- save_model.py
|   |-- select_demo_transactions.py
|   |-- shap_analysis.py
|   |-- tune_threshold.py
|   |-- xgboost_model.py
|
|-- src/
|   |-- __init__.py
|   |-- preprocess_data.py
|
|-- .gitignore
|-- requirements.txt
|-- README.md
```

## Setup and Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/fulluhere/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the FastAPI backend

```powershell
python -m uvicorn api.main:app --reload
```

- API documentation: http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/health

### 5. Run the Streamlit dashboard

Open a second terminal, activate the virtual environment, and run:

```powershell
python -m streamlit run app/streamlit_app.py
```

Dashboard: http://localhost:8501

The committed model, metadata, and demo transactions allow the application to run without downloading the original training dataset.

## Reproducing Data Preprocessing

To regenerate the training, validation, and test datasets:

1. Download `creditcard.csv` from the Kaggle Credit Card Fraud Detection dataset.
2. Place it inside the `data/` directory.
3. Run:

```powershell
python src/preprocess_data.py
```

This script removes exact duplicate rows, sorts transactions chronologically, and creates the three data splits inside `data/processed/`.

The raw dataset and generated CSV files are excluded from GitHub.

The model-training and evaluation scripts are located in `notebooks/` and use these processed datasets.

## Limitations

- The dataset contains anonymized PCA features, limiting real-world feature interpretation.
- The chronological test set contains only 52 fraud cases, so evaluation metrics have uncertainty.
- The selected validation threshold did not achieve the 85% recall target on the test set.
- This is an educational portfolio prototype, not a production banking or payment-processing system.
- The application uses a static dataset and is not connected to live bank transactions.

## Future Improvements

- Evaluate additional models and calibration methods.
- Perform time-based cross-validation.
- Monitor model performance under changing transaction patterns.
- Improve API deployment and automated testing.
- Explore explainability and monitoring for production-oriented ML workflows.
