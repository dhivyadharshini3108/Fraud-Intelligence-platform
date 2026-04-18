import pytest
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from src.pipeline import validate_dataset, engineer_features_train, engineer_features_infer, predict_transaction

def test_validate_dataset_missing_class():
    df = pd.DataFrame({"V1": [1, 2], "V2": [3, 4]})
    ok, err = validate_dataset(df)
    assert not ok
    assert "Class" in err

def test_validate_dataset_not_enough_v_columns():
    df = pd.DataFrame({"Class": [0, 1], "V1": [1, 2], "Amount": [10, 20]})
    # Mock len to be 1000 for the test, but V cols logic will fail first
    df = pd.concat([df]*500, ignore_index=True)
    ok, err = validate_dataset(df)
    assert not ok
    assert "Expected at least 10" in err

def test_validate_dataset_too_few_rows():
    df = pd.DataFrame({
        "Class": [0, 1],
        "Amount": [10, 20],
        **{f"V{i}": [0.0, 0.0] for i in range(1, 11)}
    })
    ok, err = validate_dataset(df)
    assert not ok
    assert "minimum required is 1000" in err

def test_feature_engineering_consistency():
    # Create synthetic dataset
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "Class": np.random.choice([0, 1], n),
        "Amount": np.random.uniform(1.0, 1000.0, n),
        "V1": np.random.randn(n),
        "V2": np.random.randn(n),
        "V3": np.random.randn(n),
        "V4": np.random.randn(n),
    })

    # Train phase
    df_train, fe_stats = engineer_features_train(df)

    # Inference phase (take 1st row)
    raw_row = df.iloc[0].to_dict()
    augmented_row = engineer_features_infer(raw_row, fe_stats)

    # Assert exactly identical features produced
    assert np.isclose(df_train.iloc[0]["log_amount"], augmented_row["log_amount"])
    assert np.isclose(df_train.iloc[0]["amount_zscore"], augmented_row["amount_zscore"])
    assert df_train.iloc[0]["amount_bucket"] == augmented_row["amount_bucket"]
    assert np.isclose(df_train.iloc[0]["V1_V2_interact"], augmented_row["V1_V2_interact"])
    assert np.isclose(df_train.iloc[0]["v_norm"], augmented_row["v_norm"])

def test_artifact_loading_and_prediction():
    # If the user has already run the pipeline completely, we should test artifacts.
    # We skip cleanly if models/ directory is empty (like in CI environment).
    models_dir = Path(__file__).resolve().parent.parent / "models"
    if not (models_dir / "logistic_regression.pkl").exists():
        pytest.skip("No trained models found on disk. Skipping artifact prediction integration test.")
    
    # Legit Sample
    raw_tx = {
        "V1": -0.2606, "V2": -0.4696, "V3": 2.4962, "V4": -0.0837, 
        "V5": 0.1296, "V6": 0.7328, "V7": 0.5190, "V8": -0.1300, 
        "V9": 0.7271, "V10": 0.6377, "V11": -0.9870, "V12": 0.2934, 
        "V13": -0.9413, "V14": 0.5490, "V15": 1.8048, "V16": 0.2155, 
        "V17": 0.5123, "V18": 0.3336, "V19": 0.1242, "V20": 0.0912, 
        "V21": -0.1105, "V22": 0.2176, "V23": -0.1347, "V24": 0.1659, 
        "V25": 0.1262, "V26": -0.4348, "V27": -0.0812, "V28": -0.1510, 
        "Amount": 17982.10
    }

    lr = joblib.load(models_dir / "logistic_regression.pkl")
    dt = joblib.load(models_dir / "decision_tree.pkl")
    xgb = joblib.load(models_dir / "xgboost.pkl")
    scaler = joblib.load(models_dir / "scaler.pkl")
    feature_cols = joblib.load(models_dir / "feature_cols.pkl")
    fe_stats = joblib.load(models_dir / "feature_eng_stats.pkl")

    artifacts = (lr, dt, xgb, scaler, feature_cols, fe_stats)
    
    res = predict_transaction(raw_tx, artifacts)

    assert "lr_prob" in res
    assert "dt_prob" in res
    assert "xgb_prob" in res
    assert "ensemble_prob" in res
    assert "is_fraud" in res
    assert "risk_level" in res

    # Ensure probabilities are bounded cleanly without NaN
    assert not np.isnan(res["ensemble_prob"])
    assert 0.0 <= res["ensemble_prob"] <= 1.0
