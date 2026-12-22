import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def orders():
    return pd.read_csv(ROOT / "data/processed/orders_clean.csv").set_index(
        "order_id", drop=False
    )


def lookup(order_id):
    if not isinstance(order_id, str) or not re.fullmatch(r"ORD[0-9]{6}", order_id):
        return {"error": "Order ID must be ORD followed by six digits."}
    if order_id not in orders().index:
        return {"error": f"Order {order_id} was not found."}
    return orders().loc[order_id].to_dict()


def get_order_details(order_id):
    """Return the order and delivery details, or an error."""
    row = lookup(order_id)
    if "error" in row:
        return row
    fields = ["order_id", "city", "payment_mode", "promised_eta_min",
              "actual_delivery_min", "order_value_inr", "membership_level"]
    result = {key: row[key] for key in fields}
    result["delay_min"] = int(row["actual_delivery_min"] - row["promised_eta_min"])
    return result


def check_delay_compensation(order_id):
    """Calculate wallet credit using policy P01."""
    row = lookup(order_id)
    if "error" in row:
        return row
    delay = int(row["actual_delivery_min"] - row["promised_eta_min"])
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "delay_min": delay,
            "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Return the version 2 risk probability and threshold flag."""
    row = lookup(order_id)
    if "error" in row:
        return row
    row.pop("refund_requested", None)
    probability = predict_one(row)
    return {"order_id": order_id, "risk_probability": probability,
            "flag": probability >= RISK_THRESHOLD}


def search_policy(query):
    """Retrieve the three most similar policy sections."""
    return {"results": retrieve(query, k=3)}
