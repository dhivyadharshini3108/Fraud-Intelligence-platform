"""
Financial Fraud Intelligence Platform
======================================
Pipeline: Data Wrangling -> EDA -> Feature Engineering -> Modeling -> Evaluation
Dataset : Credit Card Fraud Detection Dataset 2023 (Nidula Elgiriyewithana, Kaggle)
"""

import json
import warnings
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, precision_score, recall_score,
    f1_score, accuracy_score, roc_curve, precision_recall_curve,
    average_precision_score,
)
from xgboost import XGBClassifier

# Suppress only specific known-benign warnings; do NOT suppress all warnings globally.
warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")
warnings.filterwarnings("ignore", message=".*valid feature names.*", category=UserWarning)

BASE_DIR  = Path(__file__).resolve().parent.parent
DATA_DIR  = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# ---- artifact filenames -------------------------------------------------------
_LR_PKL      = MODEL_DIR / "logistic_regression.pkl"
_DT_PKL      = MODEL_DIR / "decision_tree.pkl"
_XGB_PKL     = MODEL_DIR / "xgboost.pkl"
_SCALER_PKL  = MODEL_DIR / "scaler.pkl"
_FEAT_PKL    = MODEL_DIR / "feature_cols.pkl"
_FE_STATS    = MODEL_DIR / "feature_eng_stats.pkl"   # NEW: persisted FE statistics
_TEST_DATA   = MODEL_DIR / "test_data.pkl"           # NEW: test set + probs for cost simulator
# ------------------------------------------------------------------------------


# =============================================================================
# 0. DATASET VALIDATION
# =============================================================================
REQUIRED_COLS = {"Class"}
MIN_V_FEATURES = 10
MIN_ROWS = 1000

def validate_dataset(df: pd.DataFrame) -> tuple[bool, str]:
    """
    Validate that df looks like the expected credit-card fraud dataset.
    Returns (ok, error_message). ok=True means the dataset is acceptable.
    """
    if "Class" not in df.columns:
        return False, "Missing required column 'Class'. Please upload the Credit Card Fraud Detection dataset."

    v_features = [c for c in df.columns if c.startswith("V") and c[1:].isdigit()]
    if len(v_features) < MIN_V_FEATURES:
        return False, (
            f"Expected at least {MIN_V_FEATURES} PCA feature columns (V1, V2, ...) "
            f"but only found {len(v_features)}. Wrong dataset?"
        )

    if len(df) < MIN_ROWS:
        return False, f"Dataset has only {len(df)} rows; minimum required is {MIN_ROWS}."

    if df["Class"].nunique() < 2:
        return False, "The 'Class' column has fewer than 2 unique values — cannot train a classifier."

    return True, ""


# =============================================================================
# 1. DATA WRANGLING
# =============================================================================
def load_and_wrangle(path: str) -> pd.DataFrame:
    """
    Ingest raw CSV, clean, and return a wrangled DataFrame.
    Raises ValueError with a clear message if validation fails.
    """
    print("[1/5] DATA WRANGLING ...")
    df = pd.read_csv(path)

    print(f"      Shape        : {df.shape}")
    print(f"      Columns      : {list(df.columns)}")

    # Drop id column if present
    if "id" in df.columns:
        df.drop(columns=["id"], inplace=True)

    null_counts = df.isnull().sum()
    if null_counts.any():
        print(f"      Null counts  :\n{null_counts[null_counts > 0]}")

    # Validate schema before going further
    ok, err = validate_dataset(df)
    if not ok:
        raise ValueError(f"Dataset validation failed: {err}")

    print(f"      Fraud ratio  : {df['Class'].mean() * 100:.4f}%")

    # Drop duplicates
    before = len(df)
    df.drop_duplicates(inplace=True)
    removed = before - len(df)
    if removed:
        print(f"      Duplicates removed : {removed}")

    # Impute remaining nulls with median
    for col in df.select_dtypes(include="number").columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    print("      Wrangling complete.\n")
    return df


# =============================================================================
# 2. EDA STATISTICS
# =============================================================================
def compute_eda_stats(df: pd.DataFrame) -> dict:
    """
    Compute EDA statistics consumed by the dashboard.
    """
    print("[2/5] COMPUTING EDA STATISTICS ...")
    stats: dict = {}

    stats["shape"]       = list(df.shape)
    stats["fraud_count"] = int(df["Class"].sum())
    stats["legit_count"] = int((df["Class"] == 0).sum())
    stats["fraud_pct"]   = round(df["Class"].mean() * 100, 4)
    stats["describe"]    = df.describe().round(4).to_dict()

    feature_cols = [c for c in df.columns if c != "Class"]
    class_means  = df.groupby("Class")[feature_cols].mean()
    stats["class_means"] = class_means.round(4).to_dict()

    amount_col = "Amount" if "Amount" in df.columns else feature_cols[-1]
    stats["amount_col"] = amount_col
    clip_upper = df[amount_col].quantile(0.99)
    hist_vals, hist_edges = np.histogram(df[amount_col].clip(upper=clip_upper), bins=40)
    stats["amount_hist"] = {
        "values": hist_vals.tolist(),
        "edges" : [round(e, 2) for e in hist_edges.tolist()],
    }

    stats["fraud_amount_mean"] = round(df[df["Class"] == 1][amount_col].mean(), 4)
    stats["legit_amount_mean"] = round(df[df["Class"] == 0][amount_col].mean(), 4)

    corr = df.corr(numeric_only=True)["Class"].drop("Class")
    top_corr = corr.abs().nlargest(10)
    stats["top_correlations"] = {
        "features": top_corr.index.tolist(),
        "values"  : corr[top_corr.index].round(4).tolist(),
    }

    print("      EDA stats computed.\n")
    return stats


# =============================================================================
# 3. FEATURE ENGINEERING  (stateful — training path)
# =============================================================================
def engineer_features_train(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Compute engineered features for training.
    Persists the statistics needed for consistent inference to disk.

    Returns (transformed_df, fe_stats).
    """
    print("[3/5] FEATURE ENGINEERING ...")
    df = df.copy()
    feature_cols = [c for c in df.columns if c != "Class"]
    amount_col   = "Amount" if "Amount" in df.columns else feature_cols[-1]

    # --- log transform (stateless, safe for single row)
    df["log_amount"] = np.log1p(df[amount_col].clip(lower=0))

    # --- z-score using TRAINING distribution statistics
    amount_mean = float(df[amount_col].mean())
    amount_std  = float(df[amount_col].std())
    df["amount_zscore"] = (df[amount_col] - amount_mean) / (amount_std + 1e-9)

    # --- quartile bucket using TRAINING quantile boundaries
    _, qcut_bins = pd.qcut(df[amount_col], q=4, labels=False,
                           duplicates="drop", retbins=True)
    qcut_bins[0]  = -np.inf   # open lower boundary
    qcut_bins[-1] =  np.inf   # open upper boundary
    df["amount_bucket"] = pd.cut(df[amount_col], bins=qcut_bins,
                                 labels=False, include_lowest=True)

    # --- interaction features (stateless)
    if "V1" in df.columns and "V2" in df.columns:
        df["V1_V2_interact"] = df["V1"] * df["V2"]
    if "V3" in df.columns and "V4" in df.columns:
        df["V3_V4_interact"] = df["V3"] * df["V4"]

    # --- L2 norm of PCA features (stateless)
    v_cols = [c for c in df.columns if c.startswith("V") and c[1:].isdigit()]
    if v_cols:
        df["v_norm"] = np.linalg.norm(df[v_cols].values, axis=1)

    fe_stats = {
        "amount_col"  : amount_col,
        "amount_mean" : amount_mean,
        "amount_std"  : amount_std,
        "qcut_bins"   : qcut_bins.tolist(),
        "v_cols"      : v_cols,
        "has_v1v2"    : ("V1" in df.columns and "V2" in df.columns),
        "has_v3v4"    : ("V3" in df.columns and "V4" in df.columns),
    }

    # Persist so inference can reproduce the same transformation exactly
    joblib.dump(fe_stats, _FE_STATS)
    print(f"      Feature engineering stats saved -> {_FE_STATS}")
    print("      Feature engineering complete.\n")
    return df, fe_stats


def engineer_features_infer(raw: dict, fe_stats: dict) -> dict:
    """
    Apply the SAME feature transformations used during training to a single
    raw transaction dict.  Uses the persisted fe_stats — no dataset statistics
    are recomputed from the single row.

    Returns an augmented dict ready for scaling + prediction.
    """
    out = dict(raw)
    amount_col  = fe_stats["amount_col"]
    amount_val  = float(raw.get(amount_col, 0.0))

    # log transform
    out["log_amount"] = float(np.log1p(max(amount_val, 0.0)))

    # z-score using TRAINING mean/std
    out["amount_zscore"] = (amount_val - fe_stats["amount_mean"]) / (fe_stats["amount_std"] + 1e-9)

    # quartile bucket using TRAINING bin edges
    bins = fe_stats["qcut_bins"]
    bucket = 0
    for i in range(len(bins) - 1):
        if amount_val <= bins[i + 1]:
            bucket = i
            break
    else:
        bucket = len(bins) - 2
    out["amount_bucket"] = float(bucket)

    # interaction features
    if fe_stats.get("has_v1v2"):
        out["V1_V2_interact"] = float(raw.get("V1", 0.0)) * float(raw.get("V2", 0.0))
    if fe_stats.get("has_v3v4"):
        out["V3_V4_interact"] = float(raw.get("V3", 0.0)) * float(raw.get("V4", 0.0))

    # L2 norm
    v_cols = fe_stats.get("v_cols", [])
    if v_cols:
        v_vals = np.array([float(raw.get(c, 0.0)) for c in v_cols])
        out["v_norm"] = float(np.linalg.norm(v_vals))

    return out


# =============================================================================
# 4. TRAIN MODELS  (leakage-safe CV)
# =============================================================================
def train_models(df: pd.DataFrame) -> dict:
    """
    Train Logistic Regression + Decision Tree with leakage-safe cross-validation.
    Scaler lives inside sklearn Pipeline objects for CV, but a standalone scaler
    is also saved for efficient single-row inference.
    """
    print("[4/5] TRAINING MODELS ...")

    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].fillna(0).values.astype(float)
    y = df["Class"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit a standalone scaler for the final evaluation + inference
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    results: dict = {}

    # ── Logistic Regression
    print("      Training Logistic Regression ...")
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42, C=0.1)
    lr.fit(X_train_sc, y_train)
    results["lr"] = _evaluate(lr, X_test_sc, y_test, "Logistic Regression")

    # ── Decision Tree
    print("      Training Decision Tree (CART) ...")
    dt = DecisionTreeClassifier(max_depth=8, min_samples_leaf=20,
                                class_weight="balanced", random_state=42)
    dt.fit(X_train_sc, y_train)
    results["dt"] = _evaluate(dt, X_test_sc, y_test, "Decision Tree (CART)")

    # ── XGBoost
    print("      Training XGBoost ...")
    sum_wpos = sum(y_train == 0)
    sum_wneg = sum(y_train == 1)
    scale_pos = sum_wpos / (sum_wneg + 1e-9)
    xgb = XGBClassifier(
        n_estimators=150, max_depth=6, learning_rate=0.1, 
        scale_pos_weight=scale_pos, random_state=42, use_label_encoder=False,
        eval_metric="logloss"
    )
    xgb.fit(X_train_sc, y_train)
    results["xgb"] = _evaluate(xgb, X_test_sc, y_test, "XGBoost")
    results["dt"] = _evaluate(dt, X_test_sc, y_test, "Decision Tree (CART)")

    # ── Feature importances (DT)
    importances = pd.Series(dt.feature_importances_, index=feature_cols)
    top_feat = importances.nlargest(15)
    results["feature_importances"] = {
        "features": top_feat.index.tolist(),
        "values"  : top_feat.round(5).tolist(),
    }

    # ── LR Coefficients
    coef_series = pd.Series(np.abs(lr.coef_[0]), index=feature_cols)
    top_coef = coef_series.nlargest(15)
    results["lr_coefficients"] = {
        "features": top_coef.index.tolist(),
        "values"  : top_coef.round(5).tolist(),
    }

    # ── Leakage-safe cross-validation
    print("      Running 5-fold leakage-safe cross-validation ...")
    lr_pipe = Pipeline([("scaler", StandardScaler()),
                        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced",
                                                  random_state=42, C=0.1))])
    dt_pipe = Pipeline([("scaler", StandardScaler()),
                        ("dt", DecisionTreeClassifier(max_depth=8, min_samples_leaf=20,
                                                      class_weight="balanced", random_state=42))])
    xgb_pipe = Pipeline([("scaler", StandardScaler()),
                         ("xgb", XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                                               scale_pos_weight=scale_pos, random_state=42, 
                                               use_label_encoder=False, eval_metric="logloss"))])

    cv_lr = cross_val_score(lr_pipe, X_train, y_train, cv=5, scoring="roc_auc")
    cv_dt = cross_val_score(dt_pipe, X_train, y_train, cv=5, scoring="roc_auc")
    cv_xgb = cross_val_score(xgb_pipe, X_train, y_train, cv=5, scoring="roc_auc")
    results["cv_auc_lr"]  = float(round(cv_lr.mean(), 4))
    results["cv_auc_dt"]  = float(round(cv_dt.mean(), 4))
    results["cv_auc_xgb"] = float(round(cv_xgb.mean(), 4))

    # ── Save artifacts
    joblib.dump(lr,     _LR_PKL)
    joblib.dump(dt,     _DT_PKL)
    joblib.dump(xgb,    _XGB_PKL)
    joblib.dump(scaler, _SCALER_PKL)
    joblib.dump(feature_cols, _FEAT_PKL)
    
    # Save a lightweight subset for Cost Simulator
    test_data = {
        "y_test": y_test,
        "prob_lr": lr.predict_proba(X_test_sc)[:, 1],
        "prob_dt": dt.predict_proba(X_test_sc)[:, 1],
        "prob_xgb": xgb.predict_proba(X_test_sc)[:, 1]
    }
    joblib.dump(test_data, _TEST_DATA)
    
    results["feature_cols"] = feature_cols

    print("      Models saved to ./models/\n")
    return results


def _evaluate(model, X_test, y_test, name: str) -> dict:
    """Compute full evaluation metrics for one already-fitted model."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    pr, rec, _  = precision_recall_curve(y_test, y_prob)

    return {
        "name"         : name,
        "accuracy"     : round(float(accuracy_score(y_test, y_pred)), 4),
        "precision"    : round(float(precision_score(y_test, y_pred)), 4),
        "recall"       : round(float(recall_score(y_test, y_pred)), 4),
        "f1"           : round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc"      : round(float(roc_auc_score(y_test, y_prob)), 4),
        "avg_precision": round(float(average_precision_score(y_test, y_prob)), 4),
        "conf_matrix"  : {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve"    : {
            "fpr": fpr[::10].round(4).tolist(),
            "tpr": tpr[::10].round(4).tolist(),
        },
        "pr_curve": {
            "precision": pr[::10].round(4).tolist(),
            "recall"   : rec[::10].round(4).tolist(),
        },
        "report": classification_report(y_test, y_pred, output_dict=True),
    }


# =============================================================================
# 5. PREDICT SINGLE TRANSACTION  (uses saved FE stats — no feature drift)
# =============================================================================
def load_artifacts() -> tuple:
    """Load model artifacts for inference."""
    lr          = joblib.load(_LR_PKL)
    dt          = joblib.load(_DT_PKL)
    xgb         = joblib.load(_XGB_PKL)
    scaler      = joblib.load(_SCALER_PKL)
    feature_cols = joblib.load(_FEAT_PKL)
    fe_stats    = joblib.load(_FE_STATS)
    return lr, dt, xgb, scaler, feature_cols, fe_stats

def predict_transaction(raw_features: dict, artifacts: tuple) -> dict:
    """
    Predict fraud probability for a single transaction.

    raw_features: dict mapping base feature names (V1..V28, Amount) to values.
    artifacts: tuple of (lr, dt, xgb, scaler, feature_cols, fe_stats)
    Returns a result dict with per-model and ensemble probabilities.
    """
    lr, dt, xgb, scaler, feature_cols, fe_stats = artifacts

    # Apply the same feature engineering that was used during training
    augmented = engineer_features_infer(raw_features, fe_stats)

    # Build the feature row in training column order
    row = np.array([[float(augmented.get(f, 0.0)) for f in feature_cols]])
    row_sc = scaler.transform(row)

    lr_prob  = float(lr.predict_proba(row_sc)[0, 1])
    dt_prob  = float(dt.predict_proba(row_sc)[0, 1])
    xgb_prob = float(xgb.predict_proba(row_sc)[0, 1])
    
    # Let XGBoost weigh slightly higher in the final ensemble
    ensemble = (lr_prob * 0.25) + (dt_prob * 0.25) + (xgb_prob * 0.50)

    return {
        "lr_prob"      : round(lr_prob, 4),
        "dt_prob"      : round(dt_prob, 4),
        "xgb_prob"     : round(xgb_prob, 4),
        "ensemble_prob": round(ensemble, 4),
        "is_fraud"     : bool(ensemble > 0.5),
        "risk_level"   : "HIGH" if ensemble > 0.7 else "MEDIUM" if ensemble > 0.4 else "LOW",
    }


# =============================================================================
# 6. RUN FULL PIPELINE
# =============================================================================
def run_pipeline(csv_path: str) -> dict:
    """
    Execute the full pipeline and save results to pipeline_results.json.
    """
    df                  = load_and_wrangle(csv_path)
    eda_stats           = compute_eda_stats(df)
    df, _fe_stats       = engineer_features_train(df)
    model_stats         = train_models(df)

    combined = {"eda": eda_stats, "models": model_stats}

    results_path = MODEL_DIR / "pipeline_results.json"
    with open(results_path, "w") as f:
        json.dump(combined, f, indent=2)

    print(f"[5/5] Pipeline complete. Results -> {results_path}")
    return combined


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python pipeline.py <path_to_creditcard.csv>")
        sys.exit(1)
    run_pipeline(sys.argv[1])
