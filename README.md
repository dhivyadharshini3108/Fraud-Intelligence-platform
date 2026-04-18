# Financial Fraud Intelligence Platform

> **End-to-end Machine Learning pipeline for Credit Card Fraud Detection with a state-of-the-art Streamlit dashboard.**
> This project demonstrates rigorous Data Engineering, Feature Transformation state-management, Logistic Regression & Decision Trees, leakage-safe Cross-Validation, and real-time Inference validation.

---

## 📌 Project Overview

This platform provides an interactive intelligence dashboard for investigating credit card transaction datasets and dynamically generating predictive models. Unlike simple notebook projects, this platform implements a fully-fledged, production-ready ML architecture inside a Streamlit web interface. 

The tool runs data through a rigorous processing pipeline automatically evaluating accuracy, precision, recall, and ROC-AUC via 5-fold cross-validation. It then allows users to perform safe, real-time predictions on single transactions while precisely replicating the dataset-level statistical properties extracted during training.

## 📊 Dataset

**Credit Card Fraud Detection Dataset 2023**  
Author: Nidula Elgiriyewithana | Source: [Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023)

- **Shape:** 568,630 transactions
- **Features:** `V1–V28` (PCA-anonymized), `Amount`, `Class` (0=legit, 1=fraud)
- **Distribution:** This specific 2023 version of the dataset is **perfectly balanced (~50% fraud)**.
  - *Business Context:* While real-world fraud is highly imbalanced (~0.1%), this synthetic balanced dataset is utilized here to isolate and focus on feature-engineering signal, scale architecture, threshold tuning, and reliable model evaluation mechanics without the distortions of SMOTE/undersampling.

## 🔬 ML Architecture & Pipeline

The pipeline is isolated from the UI layer and guarantees inference consistency:

1. **DATA WRANGLING**
   - Ingests raw CSV, enforces structural validation schemas.
   - Drops generic IDs, handles logical missing value imputations.
2. **EDA STATISTICS**
   - Extracts descriptive statistics, distribution bounds, and pearson correlations.
3. **FEATURE ENGINEERING**
   - Extracts non-linear and scale-invariant features: `log1p(Amount)`, L2 norms, quartile bucketing, interaction features (V1*V2).
   - **State Persistence:** Mean, STD, and bin edges are actively persisted to disk to guarantee 100% mathematical consistency during isolated 1-row inference testing.
4. **MODEL TRAINING**
   - Builds stratified 80/20 train/test splits.
   - Evaluates a Regularized Logistic Regression model and Decision Tree (CART).
   - **Leakage-Safe Validation:** Implements an `sklearn.pipeline.Pipeline` binding the `StandardScaler` perfectly to the models so global data leakage does not contaminate 5-fold cross-validation scores.
5. **EVALUATION & INFERENCE**
   - Visualizes Confusion Matrices, ROC Curves, Feature Importances.
   - Enables safe real-time inference via cached model weights.

## 🚀 Expanded Analyst Architecture

This iteration introduces powerful, advanced workflows to transition from a simple classification problem into a **production Analyst UI**:

- **Explainable AI (SHAP):** Live predictor now natively renders TreeExplainer visualizations showing exact feature contributions to high-risk alerts.
- **XGBoost Ensembling:** XGBoost acts as the primary decision engine alongside Logistic Regression and CART models inside `pipeline.py`.
- **Business Cost Simulators:** Real-time threshold-tuning dashboard allowing operations to perfectly balance False Positives (customer friction) against False Negatives (fraud loss).
- **Batch Evaluation:** Allows massive CSV drops which validate recursively against the established inference endpoints.
- **Analyst CRM:** A full persistent local case-management system letting humans review, triage, and close SHAP-flagged alerts.

```text
fraud_intelligence_platform/
├── app.py                   # Streamlit Entry point
├── requirements.txt         # Includes XGBoost, SHAP
├── README.md
├── src/
│   ├── pipeline.py          # LR, DT, and XGBoost training engines
│   └── styles.py            
├── pages/
│   ├── 01_Overview.py       
│   ├── 02_EDA.py            
│   ├── 03_Models.py         
│   ├── 04_Predictor.py      # Extended with SHAP Waterfalls
│   ├── 05_About.py          
│   ├── 06_Cost_Simulator.py # Dynamic Threshold tuning vs ROI
│   ├── 07_Batch_Scoring.py  # High-volume CSV prediction workflow
│   ├── 08_Case_Management.py# Alert triage UI
│   └── 09_Drift_Monitoring.py# Real-time distributional monitoring
├── tests/
│   └── test_pipeline.py     
├── data/                    
└── models/                  
```

## 💻 How to Run This Project Locally

### 1. Requirements
```bash
pip install -r requirements.txt
```

### 2. Procuring the Dataset
Download the `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023) and place it directly into the `data/` directory (you may need to create this directory).

### 3. Executing the UI
From the project root:
```bash
python -m streamlit run app.py
```

### 4. Running the Pipeline
- Open the resulting `http://localhost:8501` link.
- Navigate to **01_Overview** and click **RUN / REFRESH FULL ML PIPELINE**.
- This will actively engineer features, cross-validate the models against your data, and serialize the models to `./models/`.

## 💼 Business Metrics & Limitations

**Why Precision & Recall Matter:**  
While accuracy is generally high, false positives block legitimate customer payments, causing churn (Precision focus), whereas false negatives represent massive direct monetary loss (Recall focus). The platform extracts multiple predictive models so the business can tune decision thresholds to their specific risk tolerance. 

**Future Improvements:**
- Implement real-world dataset evaluation introducing genuine 99.9% Class 0 skew to highlight precision collapse.
- Introduce dynamic threshold tuning sliders on the Predictor page.
- Add SHAP explainability matrices for granular transaction decisions.
