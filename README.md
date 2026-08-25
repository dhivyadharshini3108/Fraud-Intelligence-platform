# Financial Fraud Intelligence Platform

A Streamlit dashboard I built for exploring and detecting credit card fraud — from raw CSV all the way to a live "type in some numbers, get a fraud probability" predictor. The goal wasn't to build something groundbreaking, it was to get the *unglamorous but important* parts of an ML project actually right: consistent feature engineering between training and inference, leakage-safe cross-validation, and a UI that doesn't just show a notebook's output but lets you actually poke at the models.

## What it does

You feed it the [Credit Card Fraud Detection Dataset 2023](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023) (568k transactions, PCA-anonymized features, perfectly balanced classes), and it walks through:

1. **Data wrangling** — schema validation, duplicate removal, null imputation. Nothing fancy, but it checks that what you uploaded actually looks like the right dataset before doing anything else.
2. **EDA** — class balance, amount distributions, correlations with the fraud label — all rendered as interactive Plotly charts in the dashboard rather than static notebook output.
3. **Feature engineering** — log-transformed amount, z-scores, quartile buckets, a couple of PCA-feature interaction terms, and an L2 norm across the `V` columns. The important bit: every statistic used here (means, std devs, bin edges) gets **persisted to disk** after training, so that when you later score a single transaction, it goes through the exact same transformation — no silent mismatch between train-time and inference-time features.
4. **Model training** — Logistic Regression, a Decision Tree, and XGBoost, all trained inside an `sklearn.Pipeline` so the scaler is fit only on training folds during cross-validation (avoids the classic mistake of leaking test-set statistics into your CV score).
5. **Live prediction** — a page where you can punch in (or load a sample) transaction values and get an instant fraud/legit call from the trained models.

## Pages

```
app.py                    # Landing page — pipeline summary once you've trained
pages/
  01_Overview.py           # Run/refresh the full pipeline, see top-line metrics
  02_EDA.py                # Class balance, distributions, correlations
  03_Models.py              # Model comparison — ROC-AUC, confusion matrices, feature importances
  04_Predictor.py            # Live single-transaction prediction
```

That's it — four pages. Simple on purpose.

## Running it

```bash
pip install -r requirements.txt
```

Grab `creditcard.csv` from Kaggle and drop it in a `data/` folder (create it if it doesn't exist), then:

```bash
python -m streamlit run app.py
```

Head to **Overview** and hit **Run / Refresh Full ML Pipeline** — that trains everything and serializes the models + feature-engineering stats into `./models/`. After that, the other pages come alive.

## Why I built it this way

Most fraud-detection portfolio projects I'd seen were a notebook that trains a model once and calls it done. I wanted something closer to how this actually has to work in practice: if you're going to let someone score a *single* transaction in real time, your feature engineering can't secretly depend on statistics from the whole dataset that a lone row doesn't have access to. So `engineer_features_train()` and `engineer_features_infer()` are deliberately split — training computes and saves the stats, inference just *applies* them. It's a small thing, but it's the kind of detail that trips up a lot of "it works on my training data" ML projects.

Same idea behind wrapping the scaler inside `sklearn.Pipeline` for cross-validation — it's an easy corner to cut, and cutting it quietly inflates your CV scores.

## Honest caveats

Right now the platform has four pages and three models (Logistic Regression, Decision Tree, XGBoost) — no SHAP explainability, no cost simulator, no batch scoring, no case management, no drift monitoring. Those are all things I'd like to add (see below), not things that exist yet.

Some other things worth knowing:
- This dataset is a **synthetically balanced** version of credit card fraud (~50/50), not the real-world ~0.1% fraud rate. It's great for isolating model/feature signal without fighting class imbalance, but it means the reported metrics won't directly reflect real-world deployment performance.
- The Decision Tree's feature importances are used for the "top features" view — Logistic Regression coefficients and XGBoost's own importances aren't currently surfaced separately in the UI.
- There's a basic test file (`tests/test_pipeline.py`) covering the pipeline functions, but it's not a full test suite.

## What I'd actually want to add next

- SHAP-based explanations on the predictor page (this is the one from the old README I most want to make real)
- Batch CSV scoring instead of one transaction at a time
- Threshold tuning tied to a simple cost model (false positive vs. false negative cost)
- Basic drift monitoring if the underlying data distribution shifts over time

## Stack

Python, Streamlit, scikit-learn, XGBoost, Plotly, pandas/numpy, joblib for model persistence, pytest for the pipeline tests.
