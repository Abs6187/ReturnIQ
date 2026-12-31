"""Feature engineering for ReturnIQ.

Builds the modelling frame from the raw tables and produces the exact feature
matrix used at training and at inference time.
"""
from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import pandas as pd

FEATURES = [
    "basket_value",
    "item_count",
    "total_qty",
    "max_price",
    "min_price",
    "avg_price",
    "avg_discount",
    "max_discount",
    "avg_rating",
    "shipping_fee",
    "is_cod",
    "customer_prior_orders",
    "customer_prior_returns",
    "customer_prior_return_rate",
    "days_since_signup",
    "is_first_order",
    "category_code",
    "order_month",
    "order_dow",
]

NUMERIC_FEATURES = [f for f in FEATURES if f != "category_code"]

CATEGORY_ORDER = ["Apparel", "Footwear", "Electronics", "Home & Kitchen",
                  "Beauty", "Accessories", "Sports", "Toys"]


def data_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")


def load_raw(root: str | None = None) -> Dict[str, pd.DataFrame]:
    root = root or data_dir()
    orders = pd.read_csv(os.path.join(root, "orders.csv"), parse_dates=["order_date"])
    items = pd.read_csv(os.path.join(root, "order_items.csv"))
    returns = pd.read_csv(os.path.join(root, "returns.csv"), parse_dates=["return_date"])
    return {"orders": orders, "items": items, "returns": returns}


def build_training_frame(root: str | None = None) -> pd.DataFrame:
    raw = load_raw(root)
    orders, items, returns = raw["orders"], raw["items"], raw["returns"]

    agg = items.groupby("order_id").agg(
        basket_value=("line_value", "sum"),
        item_count=("product_id", "count"),
        total_qty=("quantity", "sum"),
        max_price=("unit_price", "max"),
        min_price=("unit_price", "min"),
        avg_price=("unit_price", "mean"),
        avg_discount=("discount_pct", "mean"),
        max_discount=("discount_pct", "max"),
        avg_rating=("rating", "mean"),
    ).reset_index()

    dominant = (items.sort_values("line_value", ascending=False)
                     .drop_duplicates("order_id")[["order_id", "category"]])
    agg = agg.merge(dominant, on="order_id", how="left")

    df = orders.merge(agg, on="order_id", how="left").merge(
        returns, on="order_id", how="left")
    df["refund_amount"] = df["refund_amount"].fillna(0.0)
    df["days_to_return"] = (pd.to_datetime(df["return_date"]) - df["order_date"]).dt.days

    df["returned"] = df["days_to_return"].between(0, 30).astype(int)

    # Customer history includes only earlier calendar dates.
    df = df.sort_values(["customer_id", "order_date", "order_id"]).reset_index(drop=True)
    grp = df.groupby("customer_id", sort=False)
    df["customer_prior_orders"] = grp.cumcount() - df.groupby(["customer_id", "order_date"]).cumcount()
    # Count only returns actually observed before this order, not eventual labels
    # from earlier purchases. Strict comparison excludes ambiguous same-day events.
    prior_returns = np.zeros(len(df), dtype=int)
    order_dates = df["order_date"].to_numpy(dtype="datetime64[ns]")
    events = {customer: group.sort_values().to_numpy(dtype="datetime64[ns]")
              for customer, group in df.loc[df["returned"] == 1].groupby("customer_id")["return_date"]}
    for customer, indices in grp.indices.items():
        if customer in events:
            prior_returns[indices] = np.searchsorted(events[customer], order_dates[indices], side="left")
    df["customer_prior_returns"] = prior_returns
    df["customer_prior_return_rate"] = np.where(
        df["customer_prior_orders"] > 0,
        df["customer_prior_returns"] / df["customer_prior_orders"].replace(0, np.nan),
        0.0,
    )
    df["customer_prior_return_rate"] = df["customer_prior_return_rate"].fillna(0.0)
    df["is_first_order"] = (df["customer_prior_orders"] == 0).astype(int)
    df["is_cod"] = (df["payment_method"] == "COD").astype(int)
    df["order_month"] = df["order_date"].dt.month
    df["order_dow"] = df["order_date"].dt.dayofweek
    return df


def split_by_time(df: pd.DataFrame, test_frac: float = 0.20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-time split: the most recent `test_frac` of orders form the test set."""
    df = df.sort_values("order_date").reset_index(drop=True)
    cutoff = df["order_date"].quantile(1 - test_frac)
    # Respect the actual label deadline when an observation policy is supplied.
    deadline = df.get("label_deadline", df["order_date"] + pd.Timedelta(days=30))
    train = df[(df["order_date"] < cutoff) & (deadline < cutoff)].copy()
    test = df[df["order_date"] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("Insufficient dates for the label window and holdout")
    return train, test


def fit_encoders(train: pd.DataFrame) -> Dict[str, Any]:
    category_codes = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    medians = {f: float(train[f].median()) for f in NUMERIC_FEATURES}
    return {
        "category_codes": category_codes,
        "medians": medians,
        "features": FEATURES,
    }


def _encode(df: pd.DataFrame, enc: Dict[str, Any]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for f in NUMERIC_FEATURES:
        out[f] = pd.to_numeric(df.get(f), errors="coerce").fillna(enc["medians"][f])
    cats = df["category"] if "category" in df else pd.Series([None] * len(df), index=df.index)
    out["category_code"] = cats.map(enc["category_codes"]).fillna(-1).astype(int)
    return out[FEATURES]


def transform(df: pd.DataFrame, enc: Dict[str, Any]) -> pd.DataFrame:
    return _encode(df, enc)


def inference_frame(payload: Dict[str, Any], enc: Dict[str, Any]) -> pd.DataFrame:
    """Map an API payload (seller row or UI form) onto the training feature space."""
    med = enc["medians"]

    def num(key, default_key=None):
        value = payload.get(key)
        if value in (None, ""):
            value = payload.get(default_key) if default_key else None
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(med.get(key, 0.0))

    basket = num("basket_value", "transaction_value")
    shipping = num("shipping_fee", "shipping_value")
    item_count = num("item_count")
    max_price = num("max_price")
    min_price = num("min_price")
    avg_price = (num("avg_price") if payload.get("avg_price") is not None else
                 ((max_price + min_price) / 2 if (max_price or min_price) else med["avg_price"]))

    payment = str(payload.get("payment_method", "COD")).upper()
    prior_orders = num("customer_prior_orders", "event_count_purchase")
    prior_returns = num("customer_prior_returns")
    cat = payload.get("category") or payload.get("dominant_category") or "Apparel"
    order_date = pd.Timestamp(payload.get("order_date") or pd.Timestamp.today())

    row = {
        "basket_value": basket,
        "item_count": item_count,
        "total_qty": num("total_qty") if payload.get("total_qty") else max(item_count, 1),
        "max_price": max_price,
        "min_price": min_price,
        "avg_price": avg_price,
        "avg_discount": num("avg_discount", "discount_pct"),
        "max_discount": num("max_discount", "discount_pct"),
        "avg_rating": num("avg_rating", "rating"),
        "shipping_fee": shipping,
        "is_cod": 1 if payment == "COD" else 0,
        "customer_prior_orders": prior_orders,
        "customer_prior_returns": prior_returns,
        "customer_prior_return_rate": (prior_returns / prior_orders) if prior_orders > 0 else 0.0,
        "days_since_signup": num("days_since_signup"),
        "is_first_order": 1 if prior_orders == 0 else 0,
        "category": cat,
        "order_month": order_date.month,
        "order_dow": order_date.dayofweek,
    }
    return _encode(pd.DataFrame([row]), enc)
