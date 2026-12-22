# Part B: load saved refund-risk models and predict cleaned orders

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
SEGMENTS_FILE = ROOT / "data/processed/customer_segments.csv"

# the threshold printed by src.train

RISK_THRESHOLD = 0.2


def make_model_input(features, segment_categories):
    """Uses the same numeric feature preparation for training and inference."""
    # Don't leak the target or use customer/order identifiers as predictors
    numeric = features.drop(
        columns=["refund_requested", "order_id", "customer_id", "segment"],
        errors="ignore",
    ).select_dtypes(include=["number", "bool"]).astype(float)

    # Encodes segment labels as nominal categories, not ordered integers
    # Uses fixed category lists so even a single row has every dummy column
    categories = pd.DataFrame({
        "segment": pd.Categorical(features["segment"],
                                  categories=segment_categories),
        "distance_band": pd.Categorical(
            features["distance_band"],
            categories=["Short", "Medium", "Long", "Very Long"],
        ),
    }, index=features.index)
    if categories.isna().any().any():
        raise ValueError("A segment or distance band is missing or invalid.")

    dummies = pd.get_dummies(categories, dtype=float)
    result = pd.concat([numeric, dummies], axis=1)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Model input contains missing or non-finite values.")
    return result


@lru_cache(maxsize=2)
def load_model(version="v2"):
    """Load a trusted local joblib bundle for either model version."""
    if version not in ("v1", "v2"):
        raise ValueError("Version must be v1 or v2.")
    return joblib.load(MODEL_DIR / f"model_{version}.pkl")


@lru_cache(maxsize=1)
def load_segments():
    """Cache the customer-to-segment lookup for repeated predictions."""
    mapping = pd.read_csv(SEGMENTS_FILE)
    return mapping.set_index("customer_id")["segment"]


def prepare_orders(orders, bundle):

    """Rebuild the Part A features and retrieve each customer's segment."""
    # The input is a cleaned order, not an already engineered model row
    
    features = build_features(
        orders.drop(columns=["refund_requested"], errors="ignore")
        .reset_index(drop=True)
    )
    features["segment"] = features["customer_id"].map(load_segments())
    if features["segment"].isna().any():
        raise ValueError("Customer ID not found in customer_segments.csv.")

    matrix = make_model_input(features, bundle["segment_categories"])

    # Verify the feature schema rather than silently filling missing values
    required = bundle["feature_columns"]
    if set(matrix.columns) != set(required):
        raise ValueError("Prediction features do not match the trained model")
    return matrix[required]


def predict_one(order_dict):
    """Return a single cleaned order's probability of a refund request."""
    bundle = load_model("v2")
    matrix = prepare_orders(pd.DataFrame([order_dict]), bundle)
    return float(bundle["model"].predict_proba(matrix)[0, 1])


def predict_batch(input_csv, output_csv):
    """Return in-memory probabilities and flags, and also write a CSV."""
    bundle = load_model("v2")

    if RISK_THRESHOLD != bundle["risk_threshold"]:
        raise ValueError(
            f"Set RISK_THRESHOLD in src/predict.py to "
            f"{bundle['risk_threshold']} (the training result)."
        )

    orders = pd.read_csv(input_csv)
    matrix = prepare_orders(orders, bundle)

    # Vectorized inference; no per-order call to predict_one is needed.
    probabilities = bundle["model"].predict_proba(matrix)[:, 1]
    result = pd.DataFrame({
        "order_id": orders["order_id"],
        "risk_probability": probabilities,
        "flag": probabilities >= RISK_THRESHOLD,
    })
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result
